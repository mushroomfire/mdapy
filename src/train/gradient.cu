// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The backend of calculators/mirap_gradient.h on the GPU: a kernel of a thread
// for each item or a block for the team of an atom, and the matrix products of
// the DFT (dft/blas/blas.h), MDAPY's own or, where it is installed, those of
// cuBLAS. On the default stream of the calling thread, as which this file is
// compiled (--default-stream per-thread).

// first: with HIP it declares the barrier and the atomic sums that the templates
// of mirap_gradient.h call, which the compiler of CUDA knows without a header
#include "dft/core/portable.h"

#include "train/gradient.h"

#include <climits>
#include <new>
#include <stdexcept>
#include <string>

#include "cuda/out_of_memory.h"
#include "dft/blas/blas.h"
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

    Gpu() = default;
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
        blas_.gemm_batched(tb ? dft::Op::T : dft::Op::N, ta ? dft::Op::T : dft::Op::N, static_cast<int>(columns),
                           static_cast<int>(rows), static_cast<int>(depth), b, static_cast<int>(b_row), b_step, a,
                           static_cast<int>(a_row), a_step, add ? T(1) : T(0), c, static_cast<int>(c_row), c_step,
                           static_cast<int>(count));
    }

    template <class Real>
    std::unique_ptr<calculators::training::EquivariantTraining<Real>> equivariant(
        const calculators::training::Architecture& a, const calculators::training::Layout& at) {
        MatrixProducts products;
        products.handle = &blas_;
        products.sgemm = product<float>;
        products.dgemm = product<double>;
        return train::equivariant<Real>(a, at, products);
    }

private:
    template <class T>
    static int product(void* blas, int ta, int tb, int m, int n, int k, const T* alpha, const T* a, int lda,
                       const T* b, int ldb, const T* beta, T* c, int ldc) {
        static_cast<dft::Blas*>(blas)->gemm(ta ? dft::Op::T : dft::Op::N, tb ? dft::Op::T : dft::Op::N, m, n, k,
                                            *alpha, a, lda, b, ldb, *beta, c, ldc);
        return 0;
    }

    // cuBLAS (hipBLAS with HIP) where it is found, faster at the many small
    // products of a step; the same sums to rounding.
    static dft::Kernels kernels() {
        try {
            dft::vendor::blas();
            return dft::Kernels::Vendor;
        } catch (const std::runtime_error&) {
            return dft::Kernels::Mdapy;
        }
    }

    dft::Blas blas_{kernels()};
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
