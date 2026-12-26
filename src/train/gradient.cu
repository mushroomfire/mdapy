// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The backend of calculators/mirap_gradient.h on the GPU: a kernel of a thread
// for each item or a block for the team of an atom, and the matrix products of
// cuBLAS, loaded at its first use as the DFT does (dft/core/vendor.h). On the
// default stream of the calling thread, as which this file is compiled
// (--default-stream per-thread).

// first: with HIP it declares the barrier and the atomic sums that the templates
// of mirap_gradient.h call, which the compiler of CUDA knows without a header
#include "dft/core/portable.h"

#include "train/gradient.h"

#include <climits>
#include <new>
#include <stdexcept>
#include <string>

#include "cuda/out_of_memory.h"
#include "dft/core/check.h"
#include "dft/core/device.h"
#include "train/mirap_x.h"

namespace mdapy::train {
namespace {

using dft::check_cuda;

template <class F>
__global__ void run_each(F f, std::int64_t n) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) f(i);
}

template <class Real, class F>
__global__ void run_teams(F f) {
    // one type for every instance: the compiler refuses the name with two
    extern __shared__ double scratch[];
    f(static_cast<std::int64_t>(blockIdx.x),
      calculators::training::Team<Real>{static_cast<int>(threadIdx.x), calculators::training::kTeam,
                                        reinterpret_cast<Real*>(scratch)});
}

class Gpu {
public:
    // the shared memory of a block that every GPU grants a kernel
    static constexpr std::size_t kScratch = 48 * 1024;
    static constexpr bool kParallel = true;  // several teams at once, in any order
    class Memory {
    public:
        void reserve(std::size_t bytes) {
            try {
                data_.reserve((bytes + 7) / 8);
            } catch (const std::bad_alloc&) {  // of the pool, which does not say more
                std::size_t free = 0, total = 0;
                try {
                    const dft::PoolMemory pool = dft::pool_memory();
                    free = pool.free + (pool.reserved - pool.in_use);  // what the pool holds unused
                    total = pool.total;
                } catch (const std::runtime_error&) {
                }
                throw cuda::OutOfMemory(cuda::out_of_memory(bytes, free, total));
            }
        }
        void* address() { return data_.data(); }

    private:
        dft::DeviceArray<double> data_;
    };

    Gpu() {
        check(cublasCreate(&blas_), "cublasCreate");
        check(cublasSetStream(blas_, cudaStreamPerThread), "cublasSetStream");
    }
    ~Gpu() { cublasDestroy(blas_); }
    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;

    // cudaMemcpy, not its Async: it returns once the memory of the host may be
    // used again
    template <class T>
    void upload(T* p, const T* from, std::int64_t n) {
        if (n > 0) check_cuda(cudaMemcpy(p, from, n * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy");
    }
    template <class T>
    void download(const T* p, T* to, std::int64_t n) {
        if (n > 0) check_cuda(cudaMemcpy(to, p, n * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy");
    }
    template <class T>
    void fill_zero(T* p, std::int64_t n) {
        if (n > 0) check_cuda(cudaMemsetAsync(p, 0, n * sizeof(T), cudaStreamPerThread), "cudaMemsetAsync");
    }
    void wait() { check_cuda(cudaStreamSynchronize(cudaStreamPerThread), "cudaStreamSynchronize"); }

    template <class F>
    void each(std::int64_t n, const F& f) {
        static_assert(sizeof(F) + sizeof(n) <= 4096, "the parameters of a kernel");
        constexpr int threads = 128;
        // a launch has at most 2^31 - 1 blocks
        if (n > static_cast<std::int64_t>(INT_MAX) * threads) throw std::runtime_error("too many items");
        if (n < 1) return;
        run_each<F><<<static_cast<unsigned>((n + threads - 1) / threads), threads, 0, cudaStreamPerThread>>>(f, n);
        check_cuda(cudaGetLastError(), "kernel launch");
    }

    template <class Real, class F>
    void teams(std::int64_t n, int scratch, const F& f) {
        static_assert(sizeof(F) <= 4096, "the parameters of a kernel");
        if (n > INT_MAX) throw std::runtime_error("too many items");
        if (n < 1) return;
        const std::size_t bytes = static_cast<std::size_t>(scratch) * sizeof(Real);
        run_teams<Real, F><<<static_cast<unsigned>(n), calculators::training::kTeam, bytes, cudaStreamPerThread>>>(f);
        check_cuda(cudaGetLastError(), "kernel launch");
    }

    // row-major: the transposed product of the column-major matrices
    template <class T>
    void multiply(bool ta, bool tb, std::int64_t rows, std::int64_t columns, std::int64_t depth, const T* a,
                  std::int64_t a_row, const T* b, std::int64_t b_row, T* c, std::int64_t c_row, bool add) {
        multiply_each(1, 0, 0, 0, ta, tb, rows, columns, depth, a, a_row, b, b_row, c, c_row, add);
    }
    template <class T>
    void multiply_each(std::int64_t count, std::int64_t a_step, std::int64_t b_step, std::int64_t c_step, bool ta,
                       bool tb, std::int64_t rows, std::int64_t columns, std::int64_t depth, const T* a,
                       std::int64_t a_row, const T* b, std::int64_t b_row, T* c, std::int64_t c_row, bool add) {
        if (count < 1 || rows < 1 || columns < 1 || depth < 1) return;
        for (const std::int64_t n : {count, rows, columns, depth, a_row, b_row, c_row}) {
            if (n > INT_MAX) throw std::runtime_error("a matrix product beyond 2^31 - 1 rows");
        }
        const T one = 1, factor = add ? 1 : 0;
        const auto op_b = tb ? CUBLAS_OP_T : CUBLAS_OP_N, op_a = ta ? CUBLAS_OP_T : CUBLAS_OP_N;
        const int m = static_cast<int>(columns), n = static_cast<int>(rows), k = static_cast<int>(depth);
        const int lb = static_cast<int>(b_row), la = static_cast<int>(a_row), lc = static_cast<int>(c_row);
        const int batch = static_cast<int>(count);
        cublasStatus_t status;
        if constexpr (std::is_same_v<T, float>) {
            status = count == 1 ? cublasSgemm(blas_, op_b, op_a, m, n, k, &one, b, lb, a, la, &factor, c, lc)
                                : cublasSgemmStridedBatched(blas_, op_b, op_a, m, n, k, &one, b, lb, b_step, a, la,
                                                            a_step, &factor, c, lc, c_step, batch);
        } else {
            status = count == 1 ? cublasDgemm(blas_, op_b, op_a, m, n, k, &one, b, lb, a, la, &factor, c, lc)
                                : cublasDgemmStridedBatched(blas_, op_b, op_a, m, n, k, &one, b, lb, b_step, a, la,
                                                            a_step, &factor, c, lc, c_step, batch);
        }
        check(status, "a matrix product of cuBLAS");
    }

    template <class Real>
    std::unique_ptr<calculators::training::EquivariantTraining<Real>> equivariant(
        const calculators::training::Architecture& a, const calculators::training::Layout& at) {
        MatrixProducts products;
        products.handle = blas_;
        products.sgemm = [](void* handle, int ta, int tb, int m, int n, int k, const float* alpha, const float* a_,
                            int lda, const float* b, int ldb, const float* beta, float* c, int ldc) {
            return static_cast<int>(cublasSgemm(static_cast<cublasHandle_t>(handle), ta ? CUBLAS_OP_T : CUBLAS_OP_N,
                                                tb ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k, alpha, a_, lda, b, ldb, beta,
                                                c, ldc));
        };
        products.dgemm = [](void* handle, int ta, int tb, int m, int n, int k, const double* alpha, const double* a_,
                            int lda, const double* b, int ldb, const double* beta, double* c, int ldc) {
            return static_cast<int>(cublasDgemm(static_cast<cublasHandle_t>(handle), ta ? CUBLAS_OP_T : CUBLAS_OP_N,
                                                tb ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k, alpha, a_, lda, b, ldb, beta,
                                                c, ldc));
        };
        return train::equivariant<Real>(a, at, products);
    }

private:
    static void check(cublasStatus_t status, const char* call) {
        if (status != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error(std::string(call) + " failed: status " +
                                     std::to_string(static_cast<int>(status)));
        }
    }

    cublasHandle_t blas_{};
};

}  // namespace

std::unique_ptr<calculators::training::Session> session(const calculators::training::Architecture& a,
                                                        bool single) {
    if (single) return std::make_unique<calculators::training::Gradient<float, Gpu>>(a);
    return std::make_unique<calculators::training::Gradient<double, Gpu>>(a);
}

std::size_t memory_peak(bool reset) {
    const std::size_t peak = dft::pool_memory().in_use_peak;
    if (reset) dft::reset_pool_peaks();
    return peak;
}

}  // namespace mdapy::train
