// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/orbital_free/orbital_free.h"

#include "dft/core/portable.h"

#include <algorithm>
#include <array>
#include <vector>

#include "dft/core/check.h"
#include "dft/core/device.h"
#include "dft/core/sums.cuh"
#include "dft/fft/box_fft.h"
#include "dft/orbital_free/solver.h"

namespace mdapy::dft::orbital_free {

namespace {

constexpr unsigned kThreads = 128;    // of a block
constexpr unsigned kRounds = 32;      // items of a thread in a block that sums

template <class Step>
__global__ void MDAPY_BOUNDS(kThreads) run_kernel(std::size_t count, Step step) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < count) step(i, nullptr);
}

// the sums of a block of kThreads kRounds items, whatever the GPU, added up
// by ordered_sums: always the same numbers
template <int Width, class Step>
__global__ void MDAPY_BOUNDS(kThreads) sum_kernel(std::size_t count, Step step, double* __restrict__ partial) {
    __shared__ double part[Width][kThreads];
    const unsigned t = threadIdx.x;
    double local[Width];
    for (int d = 0; d < Width; ++d) local[d] = 0.0;
    std::size_t i = static_cast<std::size_t>(blockIdx.x) * (kThreads * kRounds) + t;
    for (unsigned k = 0; k < kRounds; ++k, i += kThreads)
        if (i < count) step(i, local);
    for (int d = 0; d < Width; ++d) part[d][t] = local[d];
    MDAPY_SYNC_BLOCK();
    for (unsigned s = kThreads / 2; s > 0; s >>= 1) {
        if (t < s)
            for (int d = 0; d < Width; ++d) part[d][t] += part[d][t + s];
        MDAPY_SYNC_BLOCK();
    }
    if (t == 0)
        for (int d = 0; d < Width; ++d) partial[static_cast<std::size_t>(blockIdx.x) * Width + d] = part[d][0];
}

// the least and the largest x^2 of each block
__global__ void MDAPY_BOUNDS(kThreads) extremes_kernel(std::size_t count, const double* __restrict__ x,
                                                       double* __restrict__ partial) {
    __shared__ double part[2][kThreads];
    const unsigned t = threadIdx.x;
    double least = 1e300, most = 0.0;
    std::size_t i = static_cast<std::size_t>(blockIdx.x) * (kThreads * kRounds) + t;
    for (unsigned k = 0; k < kRounds; ++k, i += kThreads)
        if (i < count) {
            least = fmin(least, x[i] * x[i]);
            most = fmax(most, x[i] * x[i]);
        }
    part[0][t] = least;
    part[1][t] = most;
    MDAPY_SYNC_BLOCK();
    for (unsigned s = kThreads / 2; s > 0; s >>= 1) {
        if (t < s) {
            part[0][t] = fmin(part[0][t], part[0][t + s]);
            part[1][t] = fmax(part[1][t], part[1][t + s]);
        }
        MDAPY_SYNC_BLOCK();
    }
    if (t == 0) {
        partial[2 * static_cast<std::size_t>(blockIdx.x)] = part[0][0];
        partial[2 * static_cast<std::size_t>(blockIdx.x) + 1] = part[1][0];
    }
}

class Device {
public:
    template <class T>
    using Array = DeviceArray<T>;

    class Fft {
    public:
        explicit Fft(const std::array<int, 3>& grid) : fft_(grid) {}
        void forward(const double* values, double* spectrum) {
            fft_.forward(values, spectrum, 1);
            ++count_;
        }
        void inverse(double* spectrum, double* values) {
            fft_.inverse(spectrum, values, 1);
            ++count_;
        }
        int count() const { return count_; }

    private:
        BoxFft fft_;
        int count_ = 0;
    };

    template <class Step>
    void run(std::size_t count, const Step& step) {
        if (count == 0) return;
        run_kernel<<<static_cast<unsigned>((count + kThreads - 1) / kThreads), kThreads>>>(count, step);
        check_cuda(cudaGetLastError(), "a kernel of the orbital-free DFT");
    }

    template <int Width, class Step>
    std::array<double, Width> sum(std::size_t count, const Step& step) {
        const int blocks = blocks_of(count);
        partial_.reserve((static_cast<std::size_t>(blocks) + 1) * Width);
        sum_kernel<Width><<<static_cast<unsigned>(blocks), kThreads>>>(count, step, partial_.data());
        check_cuda(cudaGetLastError(), "a sum of the orbital-free DFT");
        std::array<double, Width> out;
        ordered_sums<Width>(blocks, partial_.data(), out.data());
        return out;
    }

    std::array<double, 2> extremes(const double* x, std::size_t count) {
        const int blocks = blocks_of(count);
        partial_.reserve(static_cast<std::size_t>(blocks) * 2);
        extremes_kernel<<<static_cast<unsigned>(blocks), kThreads>>>(count, x, partial_.data());
        check_cuda(cudaGetLastError(), "the extremes of the density");
        std::vector<double> host(static_cast<std::size_t>(blocks) * 2);
        partial_.download(host.data(), host.size());
        std::array<double, 2> out{1e300, 0.0};
        for (std::size_t b = 0; b < host.size(); b += 2) {
            out[0] = std::min(out[0], host[b]);
            out[1] = std::max(out[1], host[b + 1]);
        }
        return out;
    }

private:
    static int blocks_of(std::size_t count) {
        return static_cast<int>((count + kThreads * kRounds - 1) / (kThreads * kRounds));
    }
    DeviceArray<double> partial_;
};

}  // namespace

std::unique_ptr<OrbitalFree> make_orbital_free(const Options& options, const std::vector<Species>& species) {
    if (!BoxFft::supported(options.grid))
        throw std::invalid_argument("the points of the box are products of 2, 3, 5 and 7");
    return std::make_unique<Solver<Device>>(options, species);
}

}  // namespace mdapy::dft::orbital_free
