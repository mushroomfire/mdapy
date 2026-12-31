// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// What the kernels of the multislice methods share beyond the lines of
// fft_lines.cuh: the waves that are kept of a line, and atoms summed on a grid in
// fixed point. Each file has its own (an unnamed namespace), as its kernels do.

#pragma once

#include <cmath>
#include <type_traits>

#include "cuda/fft_lines.cuh"

namespace mdapy::cuda {

namespace {

using namespace fft;

constexpr double kTwoPi = 6.28318530717958647692528676656;

// What the atoms are summed in: fixed point, the same in any order.
template <class R>
using Fixed = std::conditional_t<std::is_same_v<R, float>, int, unsigned long long>;
template <class R>
struct Pair {
    Fixed<R> x, y;
};

// The column of the kept waves 0, ..., reach, -reach, ..., -1 of a component f
// of a line of n, or -1.
__device__ __forceinline__ int column_of(int f, int n, int reach) {
    return f <= reach ? f : f >= n - reach ? f - n + 2 * reach + 1 : -1;
}
__device__ __forceinline__ int wave_of(int column, int reach) {
    return column <= reach ? column : column - (2 * reach + 1);
}

__device__ __forceinline__ void turn(float angle, float& c, float& s) { sincosf(angle, &s, &c); }
__device__ __forceinline__ void turn(double angle, double& c, double& s) { sincos(angle, &s, &c); }
__device__ __forceinline__ void add_to(int* at, double v) {
    atomicAdd(at, static_cast<int>(rint(v)));
}
__device__ __forceinline__ void add_to(unsigned long long* at, double v) {
    atomicAdd(at, static_cast<unsigned long long>(static_cast<long long>(rint(v))));
}
__device__ __forceinline__ float number(int v) { return static_cast<float>(v); }
__device__ __forceinline__ double number(unsigned long long v) {
    return static_cast<double>(static_cast<long long>(v));
}

}  // namespace

}  // namespace mdapy::cuda
