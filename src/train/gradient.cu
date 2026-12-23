// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The backend of calculators/mirap_gradient.h on the GPU: a kernel of a thread
// for each item, and the matrix products of cuBLAS, loaded at its first use as
// the DFT does (dft/core/vendor.h). On the default stream of the calling thread.

#include "train/gradient.h"

#include <climits>
#include <stdexcept>
#include <string>

#include "dft/core/portable.h"

#include "dft/core/check.h"
#include "dft/core/device.h"

namespace mdapy::train {
namespace {

using dft::check_cuda;

template <class F>
__global__ void run_each(F f, std::int64_t n) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) f(i);
}

class Gpu {
public:
    template <class T>
    using Array = dft::DeviceArray<T>;

    Gpu() {
        check(cublasCreate(&blas_), "cublasCreate");
        check(cublasSetStream(blas_, cudaStreamPerThread), "cublasSetStream");
    }
    ~Gpu() { cublasDestroy(blas_); }
    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;

    template <class T>
    Array<T> make(std::int64_t n) {
        Array<T> array(static_cast<std::size_t>(n));
        array.zero();
        return array;
    }
    template <class T>
    Array<T> upload(const T* from, std::int64_t n) {
        Array<T> array;
        array.upload(from, static_cast<std::size_t>(n));
        return array;
    }
    void fill_zero(double* p, std::int64_t n) {
        if (n > 0) check_cuda(cudaMemset(p, 0, n * sizeof(double)), "cudaMemset");
    }
    void download(const double* p, double* to, std::int64_t n) {
        if (n > 0) check_cuda(cudaMemcpy(to, p, n * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy");
    }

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

    // row-major: the transposed product of the column-major matrices
    void multiply(bool ta, bool tb, std::int64_t rows, std::int64_t columns, std::int64_t depth,
                  const double* a, std::int64_t a_row, const double* b, std::int64_t b_row, double* c,
                  std::int64_t c_row) {
        if (rows < 1 || columns < 1 || depth < 1) return;
        for (const std::int64_t n : {rows, columns, depth, a_row, b_row, c_row}) {
            if (n > INT_MAX) throw std::runtime_error("a matrix product beyond 2^31 - 1 rows");
        }
        const double one = 1.0;
        check(cublasDgemm(blas_, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N,
                          static_cast<int>(columns), static_cast<int>(rows), static_cast<int>(depth), &one, b,
                          static_cast<int>(b_row), a, static_cast<int>(a_row), &one, c,
                          static_cast<int>(c_row)),
              "cublasDgemm");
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

calculators::training::Outcome gradient(const calculators::training::Architecture& a,
                                        const calculators::training::Numbers& numbers,
                                        const calculators::training::Batch& batch) {
    Gpu gpu;
    return calculators::training::Gradient<double, Gpu>(gpu, a, numbers, batch).run();
}

}  // namespace mdapy::train
