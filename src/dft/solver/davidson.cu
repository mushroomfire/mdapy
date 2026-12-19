// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/solver/davidson.h"

#include "dft/core/profile.h"
#include "dft/hamiltonian/gamma.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <initializer_list>
#include <new>
#include <stdexcept>
#include <string>

namespace mdapy::dft {

namespace {

constexpr int kThreads = 256;
constexpr double kDependent = 1e-10;  // overlap eigenvalue of a dropped direction
// the smallest subspace whose eigenvectors the ranks of a band group make in
// parts (set_eigh_parts: negative for this)
constexpr int kPartsFrom = 384;
std::atomic<int> parts_from{-1};
std::atomic<long long> parts_made{0};  // the Rayleigh-Ritz made in parts, of the process

unsigned blocks(std::size_t work) { return static_cast<unsigned>((work + kThreads - 1) / kThreads); }

void copy(Complex* to, const Complex* from, std::size_t count) {
    check_cuda(cudaMemcpy(to, from, count * sizeof(Complex), cudaMemcpyDeviceToDevice), "cudaMemcpy");
}

const Complex kOne = make_cuDoubleComplex(1.0, 0.0);
const Complex kZero = make_cuDoubleComplex(0.0, 0.0);
const Complex kMinus = make_cuDoubleComplex(-1.0, 0.0);

double* real(Complex* p) { return reinterpret_cast<double*>(p); }
const double* real(const Complex* p) { return reinterpret_cast<const double*>(p); }

void copy_bytes(void* to, const void* from, std::size_t bytes) {
    check_cuda(cudaMemcpy(to, from, bytes, cudaMemcpyDeviceToDevice), "cudaMemcpy");
}

void dgemm(Blas& blas, Op ta, Op tb, int m, int n, int k, double alpha,
           const double* a, int lda, const double* b, int ldb, double beta, double* c, int ldc) {
    blas.gemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

// one block per column c: dots[c] = sum a b, real
__global__ void real_column_dots(std::size_t n, const double* a, const double* b, double* dots) {
    const double* x = a + static_cast<std::size_t>(blockIdx.x) * n;
    const double* y = b + static_cast<std::size_t>(blockIdx.x) * n;
    double s = 0.0;
    for (std::size_t g = threadIdx.x; g < n; g += blockDim.x) s += x[g] * y[g];
    __shared__ double partial[kThreads];
    partial[threadIdx.x] = s;
    MDAPY_SYNC_BLOCK();
    for (int k = kThreads / 2; k > 0; k >>= 1) {
        if (static_cast<int>(threadIdx.x) < k) partial[threadIdx.x] += partial[threadIdx.x + k];
        MDAPY_SYNC_BLOCK();
    }
    if (threadIdx.x == 0) dots[blockIdx.x] = partial[0];
}

// R = HX - X diag(e)
__global__ void residual_kernel(std::size_t n, int count, const Complex* x, const Complex* hx,
                                const double* e, Complex* r) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * count) return;
    const double ev = e[i / n];
    r[i] = make_cuDoubleComplex(hx[i].x - ev * x[i].x, hx[i].y - ev * x[i].y);
}

// one block per column c: dots[c] = Re sum conj(a) b
__global__ void column_dots(std::size_t n, const Complex* a, const Complex* b, double* dots) {
    const Complex* x = a + static_cast<std::size_t>(blockIdx.x) * n;
    const Complex* y = b + static_cast<std::size_t>(blockIdx.x) * n;
    double s = 0.0;
    for (std::size_t g = threadIdx.x; g < n; g += blockDim.x) s += x[g].x * y[g].x + x[g].y * y[g].y;
    __shared__ double partial[kThreads];
    partial[threadIdx.x] = s;
    MDAPY_SYNC_BLOCK();
    for (int k = kThreads / 2; k > 0; k >>= 1) {
        if (static_cast<int>(threadIdx.x) < k) partial[threadIdx.x] += partial[threadIdx.x + k];
        MDAPY_SYNC_BLOCK();
    }
    if (threadIdx.x == 0) dots[blockIdx.x] = partial[0];
}

// one block per column c of a (n, columns): norms[c] = sum |a|^2
__global__ void column_norms(std::size_t n, const Complex* a, double* norms) {
    const Complex* column = a + static_cast<std::size_t>(blockIdx.x) * n;
    double s = 0.0;
    for (std::size_t g = threadIdx.x; g < n; g += blockDim.x) s += column[g].x * column[g].x + column[g].y * column[g].y;
    __shared__ double partial[kThreads];
    partial[threadIdx.x] = s;
    MDAPY_SYNC_BLOCK();
    for (int k = kThreads / 2; k > 0; k >>= 1) {
        if (static_cast<int>(threadIdx.x) < k) partial[threadIdx.x] += partial[threadIdx.x + k];
        MDAPY_SYNC_BLOCK();
    }
    if (threadIdx.x == 0) norms[blockIdx.x] = partial[0];
}

// column c of t is column index[c] of r over (H_GG - e[c] S_GG), the difference
// in rydberg x bounded below by the smooth maximum (1 + x + sqrt(1 + (x - 1)^2)) / 2
// of x and 1 (Davidson's preconditioner)
__global__ void precondition_kernel(std::size_t n, int count, const int* index, const double* diagonal,
                                    const double* overlap, const double* e, const Complex* r, Complex* t) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * count) return;
    const std::size_t c = i / n, g = i % n;
    const double x = 2.0 * (diagonal[g] - e[c] * overlap[g]);
    const double k = 2.0 / (1.0 + x + sqrt(1.0 + (x - 1.0) * (x - 1.0)));
    const Complex v = r[static_cast<std::size_t>(index[c]) * n + g];
    t[i] = make_cuDoubleComplex(k * v.x, k * v.y);
}

// column c of out (rows, count) is column index[c] of in (rows, any)
__global__ void gather_columns(std::size_t rows, int count, const int* index, const Complex* in, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= rows * count) return;
    out[i] = in[static_cast<std::size_t>(index[i / rows]) * rows + i % rows];
}

// column c of x times s[c]
__global__ void scale_columns(std::size_t n, int count, const double* s, Complex* x) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * count) return;
    const double f = s[i / n];
    x[i] = make_cuDoubleComplex(f * x[i].x, f * x[i].y);
}

__global__ void scale_real_columns(std::size_t n, int count, const double* s, double* x) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * count) return;
    x[i] *= s[i / n];
}

__global__ void gather_real_columns(std::size_t rows, int count, const int* index, const double* in, double* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= rows * count) return;
    out[i] = in[static_cast<std::size_t>(index[i / rows]) * rows + i % rows];
}

}  // namespace

void set_eigh_parts(int smallest) { parts_from.store(smallest, std::memory_order_relaxed); }

long long eigh_parts_made() { return parts_made.load(std::memory_order_relaxed); }

Davidson::Davidson(Kernels kernels) : blas_(kernels), lapack_(kernels) {}

Davidson::~Davidson() {
    if (transposes_ == nullptr) return;
    static_cast<void>(cudaStreamSynchronize(transposes_));
    for (cudaEvent_t* e : {&start_, &in_[0], &in_[1], &local_[0], &local_[1], &back_[0], &back_[1]})
        if (*e != nullptr) static_cast<void>(cudaEventDestroy(*e));
    static_cast<void>(cudaStreamDestroy(transposes_));
}

// The local potential on whole columns of a band group by NCCL, its
// transposes on a stream of their own: the columns in blocks of a quarter,
// two at a time in whole_ and whole2_, so that the transposes of one block go
// while the FFTs of the other do; this thread's stream waits for the last at
// the end. Every call of NCCL of the solve is on one stream at a time (the
// transposes' here, the thread's elsewhere), as NCCL takes a communicator.
void Davidson::pipelined_local(Hamiltonian& h, const Complex* w, Complex* hw, std::size_t n, std::size_t plane,
                               std::size_t total, std::size_t components, std::size_t columns) {
    if (transposes_ == nullptr) {
        check_cuda(cudaStreamCreateWithFlags(&transposes_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        for (cudaEvent_t* e : {&start_, &in_[0], &in_[1], &local_[0], &local_[1], &back_[0], &back_[1]})
            check_cuda(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "cudaEventCreateWithFlags");
    }
    const std::size_t size = static_cast<std::size_t>(group_->size());
    // blocks of a quarter of the columns, as many of each process, whose two
    // whole columns take at most 256 MiB
    const std::size_t memory = std::max<std::size_t>(size, ((std::size_t{128} << 20) / (total * sizeof(Complex))) * size);
    const std::size_t quarter = ((columns + 3) / 4 + size - 1) / size * size;
    const std::size_t block = std::max(size, std::min(memory, quarter));
    const std::size_t count = (columns + block - 1) / block, widest = group_->rows(std::min(block, columns));
    whole_.reserve(std::max<std::size_t>(total * widest, 1));
    hwhole_.reserve(std::max<std::size_t>(total * widest, 1));
    whole2_.reserve(std::max<std::size_t>(total * widest, 1));
    hwhole2_.reserve(std::max<std::size_t>(total * widest, 1));
    group_->prepare(total * widest * 2);
    Complex* whole[2] = {whole_.data(), whole2_.data()};
    Complex* hwhole[2] = {hwhole_.data(), hwhole2_.data()};
    check_cuda(cudaEventRecord(start_, cudaStreamPerThread), "cudaEventRecord");
    check_cuda(cudaStreamWaitEvent(transposes_, start_, 0), "cudaStreamWaitEvent");
    auto first = [&](std::size_t b) { return b * block; };
    auto these = [&](std::size_t b) { return std::min(block, columns - first(b)); };
    auto in = [&](std::size_t b) {  // block b to whole columns, once the FFTs of b - 2 are done with them
        const std::size_t slot = b % 2;
        if (b >= 2) check_cuda(cudaStreamWaitEvent(transposes_, local_[slot], 0), "cudaStreamWaitEvent");
        group_->to_columns(w + n * first(b), plane, static_cast<int>(these(b)), whole[slot],
                           static_cast<int>(components), transposes_);
        check_cuda(cudaEventRecord(in_[slot], transposes_), "cudaEventRecord");
    };
    auto out = [&](std::size_t b) {  // and back, once its FFTs are done
        const std::size_t slot = b % 2;
        check_cuda(cudaStreamWaitEvent(transposes_, local_[slot], 0), "cudaStreamWaitEvent");
        group_->to_rows(hwhole[slot], plane, static_cast<int>(these(b)), hw + n * first(b),
                        static_cast<int>(components), transposes_);
        check_cuda(cudaEventRecord(back_[slot], transposes_), "cudaEventRecord");
    };
    in(0);
    for (std::size_t b = 0; b < count; ++b) {
        const std::size_t slot = b % 2;
        if (b + 1 < count) in(b + 1);
        check_cuda(cudaStreamWaitEvent(cudaStreamPerThread, in_[slot], 0), "cudaStreamWaitEvent");
        if (b >= 2) check_cuda(cudaStreamWaitEvent(cudaStreamPerThread, back_[slot], 0), "cudaStreamWaitEvent");
        h.apply_local(whole[slot], hwhole[slot], static_cast<int>(group_->rows(these(b))));
        check_cuda(cudaEventRecord(local_[slot], cudaStreamPerThread), "cudaEventRecord");
        out(b);
    }
    // every transpose done before this thread's stream goes on
    for (std::size_t slot = 0; slot < std::min<std::size_t>(count, 2); ++slot)
        check_cuda(cudaStreamWaitEvent(cudaStreamPerThread, back_[slot], 0), "cudaStreamWaitEvent");
}

void Davidson::release() {
    for (DeviceArray<Complex>* a : {&whole_, &hwhole_, &pscratch_, &whole2_, &hwhole2_, &basis_, &hbasis_, &subspace_,
                                    &vectors_, &work_, &residual_, &overlap_, &hsub_, &chol_, &diagonal_r_, &pbasis_,
                                    &pvectors_, &qp_, &picked_})
        a->resize(0);
    for (DeviceArray<double>* a : {&overlap_diagonal_, &sums_, &energies_, &scale_, &diagonal_}) a->resize(0);
    index_.resize(0);
    blas_.release();  // the partial results of split products, as large as the subspace or more
    lapack_.release();
}

void Davidson::eigh(Complex* a, int n, int count) { lapack_.eigh(a, n, eigenvalues_, count); }

void Davidson::eigh_real(double* a, int n, int count) { lapack_.eigh(a, n, eigenvalues_, count); }

void Davidson::ritz(int n, int count) {
    const int smallest = parts_from.load(std::memory_order_relaxed);
    bool parted = false;
    if (shared_ && n >= (smallest >= 0 ? smallest : kPartsFrom)) {
        const int size = group_->size(), rank = group_->rank();
        Lapack::Part part;
        part.first = static_cast<int>(group_->first(static_cast<std::size_t>(count), rank));
        part.columns = static_cast<int>(group_->rows(static_cast<std::size_t>(count), rank));
        part.agree = [this, size, rank](std::uint64_t hash) {
            std::vector<double> all(static_cast<std::size_t>(size), 0.0);
            all[static_cast<std::size_t>(rank)] = static_cast<double>(hash >> 12);  // 52 bits, exact
            group_->sum_host(all.data(), all.size());
            return std::all_of(all.begin(), all.end(), [&](double x) { return x == all[0]; });
        };
        parted = gamma_ ? lapack_.eigh(real(subspace_.data()), n, eigenvalues_, count, part)
                        : lapack_.eigh(subspace_.data(), n, eigenvalues_, count, part);
    } else if (gamma_) {
        eigh_real(real(subspace_.data()), n, count);
    } else {
        eigh(subspace_.data(), n, count);
    }
    if (!shared_) return;
    if (parted) parts_made.fetch_add(1, std::memory_order_relaxed);
    if (parted)  // the parts of every rank, zeros elsewhere: their sum is exact
        sum(subspace_.data(), static_cast<std::size_t>(n), static_cast<std::size_t>(count), static_cast<std::size_t>(n));
    else  // the eigenvectors of rank 0
        share(subspace_.data(), static_cast<std::size_t>(n) * static_cast<std::size_t>(count));
    group_->share_host(eigenvalues_.data(), eigenvalues_.size());
}

Complex* Davidson::projection(Complex* p, std::size_t c) const {
    const std::size_t offset = static_cast<std::size_t>(projectors_) * c;
    return gamma_ ? reinterpret_cast<Complex*>(real(p) + offset) : p + offset;
}

void Davidson::project(Hamiltonian& h, const Complex* w, int m, Complex* p) {
    if (!shared_) {
        h.project(w, m, p);
        return;
    }
    h.project_part(w, m, p);  // of a spinor, the projections of both components
    sum(p, static_cast<std::size_t>(h.projections()), static_cast<std::size_t>(m),
        static_cast<std::size_t>(h.projections()));
}

void Davidson::sum(void* device, std::size_t rows, std::size_t columns, std::size_t ld) const {
    if (shared_) group_->sum(device, rows, columns, ld, element());
}

void Davidson::share(void* device, std::size_t elements) const {
    if (shared_) group_->share(device, elements * element());
}

void Davidson::gram(Hamiltonian* h, const Complex* a, const Complex* pa, int ka, const Complex* b,
                     const Complex* pb, int kb, int rows, Complex* out) {
    MDAPY_SPAN("gram");
    const std::size_t sa = static_cast<std::size_t>(ka), sb = static_cast<std::size_t>(kb);
    if (gamma_) {  // real, over the whole sphere
        double* o = real(out);
        gamma_inner(blas_, static_cast<std::size_t>(rows), a, ka, b, kb, o, ka, 0.0, zero_);
        sum(o, sa, sb, sa);
        if (h == nullptr) return;
        const int np = h->projections();
        qp_.reserve(static_cast<std::size_t>(np) * kb);
        h->overlap_projections(pb, kb, qp_.data());
        dgemm(blas_, Op::T, Op::N, ka, kb, np, 1.0, real(pa), np, real(qp_.data()), np, 1.0, o, ka);
        return;
    }
    // out (ka, kb) = a^H b + pa^H q pb
    blas_.gemm(Op::C, Op::N, ka, kb, rows, kOne, a, rows, b, rows, kZero, out, ka);
    sum(out, sa, sb, sa);
    if (h == nullptr) return;
    const int np = h->projections();
    qp_.reserve(static_cast<std::size_t>(np) * kb);
    h->overlap_projections(pb, kb, qp_.data());
    blas_.gemm(Op::C, Op::N, ka, kb, np, kOne, pa, np, qp_.data(), np, kOne, out, ka);
}

int Davidson::orthonormalize(Hamiltonian* h, const Complex* v, const Complex* pv, int n, Complex* w, Complex* pw,
                             int m, int rows) {
    MDAPY_SPAN("orthonormalize");
    if (m == 0) return 0;
    const bool general = h != nullptr;
    const int np = general ? h->projections() : 0;
    const std::size_t r = static_cast<std::size_t>(rows), p = static_cast<std::size_t>(np);
    overlap_.reserve(static_cast<std::size_t>(std::max(n, m)) * m);
    work_.reserve(std::max(r, p) * m);
    std::vector<double> host(static_cast<std::size_t>(m));
    // unit columns in the metric of S, so that the overlap eigenvalues measure
    // independence: |w|^2 + pw^H q pw
    sums_.reserve(2 * static_cast<std::size_t>(m));
    if (gamma_)
        gamma_dots(r, m, w, w, sums_.data(), zero_);
    else
        column_dots<<<m, kThreads>>>(r, w, w, sums_.data());
    if (general) {
        qp_.reserve(p * m);
        h->overlap_projections(pw, m, qp_.data());
        if (gamma_)
            real_column_dots<<<m, kThreads>>>(p, real(pw), real(qp_.data()), sums_.data() + m);
        else
            column_dots<<<m, kThreads>>>(p, pw, qp_.data(), sums_.data() + m);
    }
    check_cuda(cudaGetLastError(), "the column norms");
    std::vector<double> both(2 * static_cast<std::size_t>(m), 0.0);
    sums_.download(both.data(), general ? both.size() : host.size());
    if (shared_) group_->sum_host(both.data(), static_cast<std::size_t>(m));  // the rows; the projections are whole
    for (int c = 0; c < m; ++c) {
        const double x = both[static_cast<std::size_t>(c)] + (general ? both[static_cast<std::size_t>(m + c)] : 0.0);
        host[static_cast<std::size_t>(c)] = x > 0.0 ? 1.0 / std::sqrt(x) : 0.0;
    }
    scale_.assign(host.data(), host.size());
    scale_columns<<<blocks(r * m), kThreads>>>(r, m, scale_.data(), w);
    if (general && gamma_)
        scale_real_columns<<<blocks(p * m), kThreads>>>(p, m, scale_.data(), real(pw));
    else if (general)
        scale_columns<<<blocks(p * m), kThreads>>>(p, m, scale_.data(), pw);
    check_cuda(cudaGetLastError(), "the unit columns");
    // the projections follow w through the linear steps; recomputed when a
    // step is ill conditioned, as their error grows with it
    bool fresh = false;
    // the second projection on v, unless the first left each unit column at
    // least half its squared norm: what it leaves along v is then of the
    // rounding of the column (Kahan's "twice is enough", Parlett, The
    // Symmetric Eigenvalue Problem, 1980), as of 250 tungsten atoms at Gamma,
    // whose first projections kept 0.40 to 0.89 of the squared norms and left
    // |v^H S w| below 5e-14; the Cholesky QR is done twice regardless
    bool again = true;
    for (int pass = 0; pass < 2; ++pass) {
        const bool onto = n > 0 && (pass == 0 || again);
        if (onto && gamma_) {  // w -= v (v^T S w), real
            gram(h, v, pv, n, w, pw, m, rows, overlap_.data());
            const double* o = real(overlap_.data());
            gamma_combine(blas_, r, v, n, o, n, m, -1.0, 1.0, w);
            if (general) dgemm(blas_, Op::N, Op::N, np, m, n, -1.0, real(pv), np, o, n, 1.0, real(pw), np);
        } else if (onto) {  // w -= v (v^H S w), pw likewise
            gram(h, v, pv, n, w, pw, m, rows, overlap_.data());
            blas_.gemm(Op::N, Op::N, rows, m, n, kMinus, v, rows, overlap_.data(), n, kOne, w, rows);
            if (general)
                blas_.gemm(Op::N, Op::N, np, m, n, kMinus, pv, np, overlap_.data(), n, kOne, pw, np);
        }
        gram(h, w, pw, m, w, pw, m, rows, overlap_.data());
        if (pass == 0 && n > 0) {  // the squared norms the projection left, of rank 0
            std::vector<double> left(static_cast<std::size_t>(m));
            diagonal_r_.reserve(static_cast<std::size_t>(m));
            if (gamma_) {
                blas_.copy(m, real(overlap_.data()), m + 1, real(diagonal_r_.data()), 1);
                check_cuda(cudaMemcpy(left.data(), diagonal_r_.data(), left.size() * sizeof(double),
                                      cudaMemcpyDeviceToHost),
                           "cudaMemcpy");
            } else {
                blas_.copy(m, overlap_.data(), m + 1, diagonal_r_.data(), 1);
                std::vector<Complex> z(static_cast<std::size_t>(m));
                diagonal_r_.download(z.data(), z.size());
                for (std::size_t i = 0; i < z.size(); ++i) left[i] = z[i].x;
            }
            double flag = *std::min_element(left.begin(), left.end()) < 0.5 ? 1.0 : 0.0;
            if (shared_) group_->share_host(&flag, 1);
            again = flag != 0.0;
        }
        // Cholesky QR, w <- w R^-1 with w^H S w = R^H R, while R is well
        // conditioned (its diagonal within 1e-4 of its largest)
        const std::size_t mm = static_cast<std::size_t>(m) * m;
        chol_.reserve(mm);
        copy_bytes(chol_.data(), overlap_.data(), mm * (gamma_ ? sizeof(double) : sizeof(Complex)));
        int info = gamma_ ? lapack_.potrf(real(chol_.data()), m) : lapack_.potrf(chol_.data(), m);
        if (shared_) {  // the factor and its success of rank 0
            share(chol_.data(), mm);
            double flag = info;
            group_->share_host(&flag, 1);
            info = static_cast<int>(flag);
        }
        if (info == 0) {
            diagonal_r_.reserve(static_cast<std::size_t>(m));
            std::vector<double> d(static_cast<std::size_t>(m));
            if (gamma_) {
                blas_.copy(m, real(chol_.data()), m + 1, real(diagonal_r_.data()), 1);
                check_cuda(cudaMemcpy(d.data(), diagonal_r_.data(), d.size() * sizeof(double), cudaMemcpyDeviceToHost),
                           "cudaMemcpy");
            } else {
                blas_.copy(m, chol_.data(), m + 1, diagonal_r_.data(), 1);
                std::vector<Complex> z(static_cast<std::size_t>(m));
                diagonal_r_.download(z.data(), z.size());
                for (std::size_t i = 0; i < z.size(); ++i) d[i] = z[i].x;
            }
            double low = std::abs(d[0]), high = low;
            for (const double x : d) {
                low = std::min(low, std::abs(x));
                high = std::max(high, std::abs(x));
            }
            if (low > 1e-4 * high) {
                // an ill conditioned factor magnifies what is left along v
                if (low < 1e-2 * high) fresh = again = true;
                if (gamma_) {
                    gamma_solve(blas_, r, m, real(chol_.data()), w);
                    if (general) {
                        blas_.trsm(np, m, real(chol_.data()), m, real(pw), np);
                    }
                } else {
                    blas_.trsm(rows, m, chol_.data(), m, w, rows);
                    if (general)
                        blas_.trsm(np, m, chol_.data(), m, pw, np);
                }
                continue;
            }
        }
        // else w <- w Q Lambda^-1/2 over the eigenpairs of w^H S w above
        // kDependent of the largest
        fresh = again = true;
        if (gamma_)
            eigh_real(real(overlap_.data()), m);
        else
            eigh(overlap_.data(), m);
        if (shared_) {
            share(overlap_.data(), static_cast<std::size_t>(m) * m);
            group_->share_host(eigenvalues_.data(), eigenvalues_.size());
        }
        host = eigenvalues_;
        const double largest = std::max(host.back(), 1e-300);
        int first = 0;
        while (first < m && !(host[static_cast<std::size_t>(first)] > kDependent * largest)) ++first;
        const int kept = m - first;
        if (kept == 0) return 0;
        std::vector<double> inverse(static_cast<std::size_t>(kept));
        for (int i = 0; i < kept; ++i)
            inverse[static_cast<std::size_t>(i)] = 1.0 / std::sqrt(host[static_cast<std::size_t>(first + i)]);
        scale_.assign(inverse.data(), inverse.size());
        for (int part = 0; gamma_ && part < (general ? 2 : 1); ++part) {
            const double* q = real(overlap_.data()) + static_cast<std::size_t>(first) * m;
            if (part == 0) {
                gamma_combine(blas_, r, w, m, q, m, kept, 1.0, 0.0, work_.data());
                scale_columns<<<blocks(r * kept), kThreads>>>(r, kept, scale_.data(), work_.data());
                check_cuda(cudaGetLastError(), "the orthonormal columns");
                copy(w, work_.data(), r * kept);
            } else {
                dgemm(blas_, Op::N, Op::N, np, kept, m, 1.0, real(pw), np, q, m, 0.0, real(work_.data()), np);
                scale_real_columns<<<blocks(p * kept), kThreads>>>(p, kept, scale_.data(), real(work_.data()));
                check_cuda(cudaGetLastError(), "the orthonormal columns");
                copy_bytes(pw, work_.data(), p * kept * sizeof(double));
            }
        }
        for (int part = 0; !gamma_ && part < (general ? 2 : 1); ++part) {
            Complex* target = part == 0 ? w : pw;
            const int length = part == 0 ? rows : np;
            const std::size_t l = static_cast<std::size_t>(length);
            blas_.gemm(Op::N, Op::N, length, kept, m, kOne, target, length, overlap_.data() + static_cast<std::size_t>(first) * m, m, kZero, work_.data(), length);
            scale_columns<<<blocks(l * kept), kThreads>>>(l, kept, scale_.data(), work_.data());
            check_cuda(cudaGetLastError(), "the orthonormal columns");
            copy(target, work_.data(), l * kept);
        }
        m = kept;
    }
    if (general && fresh) project(*h, w, m, pw);
    return m;
}

DavidsonResult Davidson::solve(Hamiltonian& h, Complex* psi, int count, std::vector<double>& eigenvalues,
                               double tolerance, int tight, double loose_tolerance, int max_iterations,
                               int largest_basis) {
    std::vector<double> tolerances(static_cast<std::size_t>(std::max(count, 0)));
    for (int b = 0; b < count; ++b) tolerances[static_cast<std::size_t>(b)] = b < tight ? tolerance : loose_tolerance;
    return solve(h, psi, count, eigenvalues, tolerances, max_iterations, largest_basis);
}

DavidsonResult Davidson::solve(Hamiltonian& h, Complex* psi, int count, std::vector<double>& eigenvalues,
                               const std::vector<double>& tolerances, int max_iterations, int largest_basis,
                               int buffer) {
    MDAPY_SPAN("davidson");
    // of a band group, the rows of this process, of each component of a
    // spinor (whose column holds the rows of the first, then of the second)
    const std::size_t total = h.rows(), components = h.spinor() ? 2 : 1, plane = total / components;
    shared_ = group_ != nullptr && group_->shared();
    first_row_ = shared_ ? group_->first(plane) : 0;
    zero_ = first_row_ == 0;
    const int rows = static_cast<int>(shared_ ? components * group_->rows(plane) : total);
    if (count < 1 || static_cast<std::size_t>(count) > total)
        throw std::invalid_argument("from one band to as many as the plane waves");
    if (tolerances.size() != static_cast<std::size_t>(count)) throw std::invalid_argument("a tolerance for each band");
    if (max_iterations < 1) throw std::invalid_argument("max_iterations must be positive");
    if (buffer < 0 || (buffer > 0 && buffer >= count)) throw std::invalid_argument("a buffer below the bands");
    // one Rayleigh-Ritz needs no room to grow
    const int most = static_cast<int>(
        std::min<std::size_t>(max_iterations == 1 ? count : std::max(largest_basis, 2 * count), total));
    const std::size_t n = static_cast<std::size_t>(rows), bands = static_cast<std::size_t>(count);
    // with an overlap, the projections <beta|basis> carry the metric of S and
    // the nonlocal parts of H and S: hbasis holds the local part L basis alone,
    // basis^H H basis = basis^H L basis + pb^H D pb, and the residuals take
    // beta (D - e q) of the projections of the Ritz vectors in one product of
    // the projectors; without, H is applied as it is
    const bool general = h.has_overlap() && h.projections() > 0;
    Hamiltonian* metric = general ? &h : nullptr;
    const int np = general ? h.projections() : 0;
    gamma_ = h.gamma();
    projectors_ = np;
    const std::size_t p = static_cast<std::size_t>(np);
    basis_.reserve(n * most);
    hbasis_.reserve(n * most);
    if (general) {
        pbasis_.reserve(p * most);
        pvectors_.reserve(p * bands);
    }
    vectors_.reserve((general ? 3 : 2) * n * bands);  // X, HX and SX
    residual_.reserve(n * bands);
    subspace_.reserve(static_cast<std::size_t>(most) * most);
    // the diagonals of the rows of this process
    if (shared_ != h.split() || (shared_ && (first_row_ != h.part_first() || n != components * h.part_rows())))
        throw std::logic_error("the solver and the Hamiltonian split the plane waves alike");
    diagonal_.reserve(n);
    h.diagonal(diagonal_.data());
    overlap_diagonal_.reserve(n);
    h.overlap_diagonal(overlap_diagonal_.data());
    Complex* pb = general ? pbasis_.data() : nullptr;
    // H of columns first ... first + m of the basis, their projections at hand
    auto apply = [&](int first, int m) {
        MDAPY_SPAN("apply");
        Complex* w = basis_.data() + n * static_cast<std::size_t>(first);
        Complex* hw = hbasis_.data() + n * static_cast<std::size_t>(first);
        if (shared_ && group_->nccl()) {
            // the projections of the rows first, while the first block is on
            // its way; their sum once the transposes are done
            const std::size_t columns = static_cast<std::size_t>(m);
            Complex* pw = projection(pb, static_cast<std::size_t>(first));
            if (!general) {
                pscratch_.reserve(std::max<std::size_t>(static_cast<std::size_t>(h.projections()) * columns, 1));
                pw = pscratch_.data();
                h.project_part(w, m, pw);
            }
            pipelined_local(h, w, hw, n, plane, total, components, columns);
            if (general) return;
            sum(pw, static_cast<std::size_t>(h.projections()), columns, static_cast<std::size_t>(h.projections()));
            h.add_nonlocal_part(pw, m, hw);
            return;
        }
        if (shared_) {
            // the local potential on whole columns, a share of the m on each
            // process, in blocks whose whole columns on each take 256 MiB at
            // most, and the projectors on the rows of this one
            const std::size_t columns = static_cast<std::size_t>(m), size = static_cast<std::size_t>(group_->size());
            const std::size_t block = std::max<std::size_t>(size, ((std::size_t{256} << 20) / (total * sizeof(Complex))) * size);
            for (std::size_t c = 0; c < columns; c += block) {
                const std::size_t these = std::min(block, columns - c), own = group_->rows(these);
                whole_.reserve(std::max<std::size_t>(total * own, 1));
                hwhole_.reserve(std::max<std::size_t>(total * own, 1));
                group_->to_columns(w + n * c, plane, static_cast<int>(these), whole_.data(), static_cast<int>(components));
                h.apply_local(whole_.data(), hwhole_.data(), static_cast<int>(own));
                group_->to_rows(hwhole_.data(), plane, static_cast<int>(these), hw + n * c, static_cast<int>(components));
            }
            if (general) return;
            pscratch_.reserve(std::max<std::size_t>(static_cast<std::size_t>(h.projections()) * columns, 1));
            Complex* pw = pscratch_.data();
            project(h, w, m, pw);
            h.add_nonlocal_part(pw, m, hw);
            return;
        }
        if (!general) {
            h.apply(w, hw, m);
            return;
        }
        h.apply_local(w, hw, m);
    };
    copy(basis_.data(), psi, n * bands);  // of a band group, the rows of this process
    if (general) project(h, basis_.data(), count, pb);
    // the guess as it is when it is orthonormal already, as the bands of the
    // step before are
    {
        overlap_.reserve(bands * bands);
        if (gamma_ && zero_) gamma_clean(n, count, basis_.data());
        gram(metric, basis_.data(), pb, count, basis_.data(), pb, count, rows, overlap_.data());
        double off = 0.0;
        if (gamma_) {
            std::vector<double> g(bands * bands);
            check_cuda(cudaMemcpy(g.data(), overlap_.data(), g.size() * sizeof(double), cudaMemcpyDeviceToHost),
                       "cudaMemcpy");
            for (std::size_t a = 0; a < bands; ++a)
                for (std::size_t b = 0; b < bands; ++b)
                    off = std::max(off, std::abs(g[a * bands + b] - (a == b ? 1.0 : 0.0)));
        } else {
            std::vector<Complex> g(bands * bands);
            overlap_.download(g.data(), g.size());
            for (std::size_t a = 0; a < bands; ++a)
                for (std::size_t b = 0; b < bands; ++b) {
                    const Complex x = g[a * bands + b];
                    off = std::max(off, std::abs(x.x - (a == b ? 1.0 : 0.0)) + std::abs(x.y));
                }
        }
        if (off > 1e-12) {
            const int independent = orthonormalize(metric, nullptr, nullptr, 0, basis_.data(), pb, count, rows);
            if (independent < count) throw std::invalid_argument("the guess of the bands is linearly dependent");
        }
    }
    int nbase = count;
    apply(0, nbase);
    // basis^H H basis, kept between iterations and grown by the columns of
    // the new vectors (the upper triangle, which the eigensolver reads)
    const std::size_t ld = static_cast<std::size_t>(most);
    hsub_.reserve(ld * ld);
    auto grow = [&](int first, int columns) {
        MDAPY_SPAN("grow");
        const std::size_t height = static_cast<std::size_t>(first + columns), width = static_cast<std::size_t>(columns);
        if (gamma_) {
            double* block = real(hsub_.data()) + ld * static_cast<std::size_t>(first);
            gamma_inner(blas_, n, basis_.data(), first + columns, hbasis_.data() + n * static_cast<std::size_t>(first),
                        columns, block, most, 0.0, zero_);
            sum(block, height, width, ld);
            if (general) {  // + pb^T D pw, the same on every process of a band group
                pscratch_.reserve(std::max<std::size_t>(p * width, 1));
                h.nonlocal_strengths(projection(pb, static_cast<std::size_t>(first)), columns, pscratch_.data());
                dgemm(blas_, Op::T, Op::N, first + columns, columns, np, 1.0, real(pb), np, real(pscratch_.data()), np,
                      1.0, block, most);
            }
            return;
        }
        Complex* block = hsub_.data() + ld * static_cast<std::size_t>(first);
        blas_.gemm(Op::C, Op::N, first + columns, columns, rows, kOne, basis_.data(), rows, hbasis_.data() + n * static_cast<std::size_t>(first), rows, kZero, block, most);
        sum(block, height, width, ld);
        if (general) {  // + pb^H D pw, the same on every process of a band group
            pscratch_.reserve(std::max<std::size_t>(p * width, 1));
            h.nonlocal_strengths(projection(pb, static_cast<std::size_t>(first)), columns, pscratch_.data());
            blas_.gemm(Op::C, Op::N, first + columns, columns, np, kOne, pb, np, pscratch_.data(), np, kOne, block,
                       most);
        }
    };
    grow(0, nbase);
    Complex* x = vectors_.data();
    Complex* hx = vectors_.data() + n * bands;
    Complex* sx = general ? vectors_.data() + 2 * n * bands : x;
    Complex* px = general ? pvectors_.data() : nullptr;
    picked_.reserve(ld * bands);
    DavidsonResult result;
    std::vector<double> lambda, residuals(bands);
    std::vector<char> done(bands, 0);  // converged, not checked again until the end
    std::vector<int> open, column;     // the bands still open; their columns in residual_
    // the residuals of the bands b of `which` into residual_ (column i for
    // which[i]) and their squared norms into residuals[b]; with all, X, HX,
    // SX and the projections of X of every band too
    auto residuals_of = [&](const std::vector<int>& which, bool all) {
        MDAPY_SPAN("residuals");
        const int m = static_cast<int>(which.size());
        if (m == 0) return;
        if (gamma_) {
            const double* yr = real(subspace_.data());
            if (!all) {
                index_.assign(which.data(), which.size());
                gather_real_columns<<<blocks(static_cast<std::size_t>(nbase) * m), kThreads>>>(
                    static_cast<std::size_t>(nbase), m, index_.data(), real(subspace_.data()), real(picked_.data()));
                check_cuda(cudaGetLastError(), "the open eigenvectors");
                yr = real(picked_.data());
            }
            gamma_combine(blas_, n, hbasis_.data(), nbase, yr, nbase, m, 1.0, 0.0, hx);
            gamma_combine(blas_, n, basis_.data(), nbase, yr, nbase, m, 1.0, 0.0, sx);
            if (general) {
                dgemm(blas_, Op::N, Op::N, np, m, nbase, 1.0, real(pb), np, yr, nbase, 0.0, real(px), np);
                if (all) copy(x, sx, n * static_cast<std::size_t>(m));
            }
        } else {
            const Complex* y = subspace_.data();
            if (!all) {
                index_.assign(which.data(), which.size());
                gather_columns<<<blocks(static_cast<std::size_t>(nbase) * m), kThreads>>>(
                    static_cast<std::size_t>(nbase), m, index_.data(), subspace_.data(), picked_.data());
                check_cuda(cudaGetLastError(), "the open eigenvectors");
                y = picked_.data();
            }
            blas_.gemm(Op::N, Op::N, rows, m, nbase, kOne, hbasis_.data(), rows, y, nbase, kZero, hx, rows);
            // S X: X with the overlap of its projections
            blas_.gemm(Op::N, Op::N, rows, m, nbase, kOne, basis_.data(), rows, y, nbase, kZero, sx, rows);
            if (general) {
                blas_.gemm(Op::N, Op::N, np, m, nbase, kOne, pb, np, y, nbase, kZero, px, np);
                if (all) copy(x, sx, n * static_cast<std::size_t>(m));
            }
        }
        std::vector<double> e(static_cast<std::size_t>(m));
        for (int i = 0; i < m; ++i) e[static_cast<std::size_t>(i)] = lambda[static_cast<std::size_t>(which[static_cast<std::size_t>(i)])];
        energies_.assign(e.data(), e.size());
        // (L - e) X, then + beta (D - e q) P of X
        residual_kernel<<<blocks(n * m), kThreads>>>(n, m, sx, hx, energies_.data(), residual_.data());
        check_cuda(cudaGetLastError(), "the residuals");
        if (general) {
            if (shared_)
                h.add_shifted_nonlocal_part(px, m, energies_.data(), residual_.data());
            else
                h.add_shifted_nonlocal(px, m, energies_.data(), residual_.data());
        }
        sums_.reserve(bands);
        if (gamma_)
            gamma_dots(n, m, residual_.data(), residual_.data(), sums_.data(), zero_);
        else
            column_norms<<<m, kThreads>>>(n, residual_.data(), sums_.data());
        check_cuda(cudaGetLastError(), "the residual norms");
        std::vector<double> norms(static_cast<std::size_t>(m));
        sums_.download(norms.data(), norms.size());
        if (shared_) group_->sum_host(norms.data(), norms.size());
        for (int i = 0; i < m; ++i) residuals[static_cast<std::size_t>(which[static_cast<std::size_t>(i)])] = norms[static_cast<std::size_t>(i)];
    };
    auto converged = [&](int b) {
        return std::sqrt(residuals[static_cast<std::size_t>(b)]) < tolerances[static_cast<std::size_t>(b)];
    };
    std::vector<int> every(bands);
    for (int b = 0; b < count; ++b) every[static_cast<std::size_t>(b)] = b;
    // the end, X of the last Rayleigh-Ritz as the bands
    auto finish = [&](bool checked) {
        if (!checked) residuals_of(every, true);
        result.converged = 0;
        result.residual = 0.0;
        for (int b = 0; b < count; ++b) {
            if (b >= count - buffer) {  // free to stay open
                ++result.converged;
                continue;
            }
            result.residual = std::max(result.residual, std::sqrt(residuals[static_cast<std::size_t>(b)]));
            if (converged(b)) ++result.converged;
        }
        copy(psi, x, n * bands);
        eigenvalues.assign(lambda.begin(), lambda.begin() + count);
        return result;
    };
    // whether the bands left open are all of the buffer (open ascending)
    auto buffered = [&](const std::vector<int>& left) { return buffer > 0 && left.front() >= count - buffer; };
    for (int iteration = 1;; ++iteration) {
        result.iterations = iteration;
        // Rayleigh-Ritz: the count lowest eigenpairs of basis^H H basis (of the
        // others the eigenvalues alone)
        const std::size_t element = gamma_ ? sizeof(double) : sizeof(Complex);
        check_cuda(cudaMemcpy2D(subspace_.data(), static_cast<std::size_t>(nbase) * element, hsub_.data(),
                                ld * element, static_cast<std::size_t>(nbase) * element,
                                static_cast<std::size_t>(nbase), cudaMemcpyDeviceToDevice),
                   "cudaMemcpy2D");
        ritz(nbase, count);
        lambda = eigenvalues_;
        open.clear();
        for (int b = 0; b < count; ++b)
            if (!done[static_cast<std::size_t>(b)]) open.push_back(b);
        column.clear();
        bool full = nbase == most || iteration >= max_iterations;
        if (!full) {
            // the residuals of the open bands; a band that converges is not
            // checked again until all have, when all are
            residuals_of(open, false);
            std::vector<int> still;
            for (std::size_t i = 0; i < open.size(); ++i) {
                if (converged(open[i])) {
                    done[static_cast<std::size_t>(open[i])] = 1;
                } else {
                    still.push_back(open[i]);
                    column.push_back(static_cast<int>(i));
                }
            }
            open = still;
            full = open.empty() || buffered(open);
        }
        if (full) {
            // every band, before a restart or the end
            residuals_of(every, true);
            open.clear();
            column.clear();
            for (int b = 0; b < count; ++b) {
                done[static_cast<std::size_t>(b)] = converged(b) ? 1 : 0;
                if (!done[static_cast<std::size_t>(b)]) {
                    open.push_back(b);
                    column.push_back(b);
                }
            }
            if (open.empty() || buffered(open) || iteration >= max_iterations) return finish(true);
            if (nbase == most) {
                // restart from the Ritz vectors, where H is diagonal
                copy(basis_.data(), x, n * bands);
                copy(hbasis_.data(), hx, n * bands);
                if (general) copy_bytes(pb, px, p * bands * (gamma_ ? sizeof(double) : sizeof(Complex)));
                nbase = count;
                if (gamma_) {
                    check_cuda(cudaMemset2D(hsub_.data(), ld * sizeof(double), 0, bands * sizeof(double), bands),
                               "cudaMemset2D");
                    energies_.assign(lambda.data(), bands);
                    blas_.copy(count, energies_.data(), 1, real(hsub_.data()), most + 1);
                } else {
                    check_cuda(cudaMemset2D(hsub_.data(), ld * sizeof(Complex), 0, bands * sizeof(Complex), bands),
                               "cudaMemset2D");
                    std::vector<Complex> diag(bands);
                    for (std::size_t b = 0; b < bands; ++b) diag[b] = make_cuDoubleComplex(lambda[b], 0.0);
                    picked_.assign(diag.data(), bands);
                    blas_.copy(count, picked_.data(), 1, hsub_.data(), most + 1);
                }
            }
        }
        const int add = std::min(static_cast<int>(open.size()), most - nbase);
        if (add == 0) return finish(full);
        // the preconditioned residuals of the open bands
        std::vector<double> band(static_cast<std::size_t>(add));
        for (int i = 0; i < add; ++i)
            band[static_cast<std::size_t>(i)] = lambda[static_cast<std::size_t>(open[static_cast<std::size_t>(i)])];
        scale_.assign(band.data(), band.size());
        index_.assign(column.data(), static_cast<std::size_t>(add));
        Complex* fresh = basis_.data() + n * nbase;
        precondition_kernel<<<blocks(n * add), kThreads>>>(n, add, index_.data(), diagonal_.data(),
                                                          overlap_diagonal_.data(), scale_.data(),
                                                          residual_.data(), fresh);
        check_cuda(cudaGetLastError(), "the preconditioner");
        if (gamma_ && zero_) gamma_clean(n, add, fresh);
        Complex* pfresh = general ? projection(pb, static_cast<std::size_t>(nbase)) : nullptr;
        if (general) project(h, fresh, add, pfresh);
        const int kept = orthonormalize(metric, basis_.data(), pb, nbase, fresh, pfresh, add, rows);
        if (kept == 0) return finish(full);  // nothing new: the basis cannot grow
        apply(nbase, kept);
        grow(nbase, kept);
        nbase += kept;
    }
}

}  // namespace mdapy::dft
