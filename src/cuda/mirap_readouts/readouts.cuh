// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// What the generated readouts (generate.py) are written against: the
// accesses of their code to mdapy's buffers, the head of their kernels, and
// their launches.
//
// A thread per atom, or the warp-partitioned team: a block of kSub sub-teams
// of 32 atoms, a lane each, and kWarps warps for each sub-team. Each warp runs
// its own part of the code (a switch on its index w_), the values the parts
// share in shared memory, entry k of the lane's atom at ZS(k) (32 apart: no
// conflicts of banks). The barriers of the code: MIRAP_GENW_SYNC() the
// block, MIRAP_GENW_BAR() all its threads from inside the parts of the warps
// (a named barrier), MIRAP_PSYNC() the warps of one part in the sub-teams
// (they run the same code, which keeps them together in the instruction
// cache), MIRAP_WBAR() between features (no load is moved across it).
// Lanes past the last atom run the last atom again and store what it does.
// The coefficients of the model travel in the parameters of the kernel
// (Constants), read by the multiply-adds without loads: CUDA 12.1 or later,
// sm_70 or later. From sm_90 on each takes an instruction there too, and a
// kernel that mixes many channels is faster with them in memory (kFar).

#pragma once

#include <cstdint>
#include <cstring>
#include <type_traits>

#include "cuda/device.cuh"
#include "cuda/mirap_readouts/readouts.h"

// (the generated code declares values some parts of it do not read)
#pragma nv_diag_suppress 177

namespace mdapy::cuda::mirap_readouts {

template <int N, bool kFar = false>
struct Constants {
    struct Values {
        float near[N];
        const float* far;
        __device__ __forceinline__ float operator[](int k) const {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            if constexpr (kFar) {
                return __ldg(far + k);
            } else {
                return near[k];
            }
#else
            return near[k];
#endif
        }
    } v;
    Constants(const Args& a, const float* constants) {
        std::memcpy(v.near, constants, sizeof(v.near));
        v.far = a.constants;
    }
};

// mirap's generator: 8 warps for each sub-team; two sub-teams a block
constexpr int kWarps = 8, kSub = 2;
constexpr int kTeamThreads = 32 * kWarps * kSub;
// at most 64 registers (the parts of the code are written for it)
constexpr int kTeamBlocks = 2;
constexpr int kThreadBlock = 128;

// The shared memory of a block of the team of a readout of z entries: its
// entries, then two partial sums of each warp.
constexpr std::size_t team_shared(int z) {
    return sizeof(float) * 32 * kSub * (static_cast<std::size_t>(z) + 2 * kWarps);
}

template <int N, bool F>
bool launch_team(void (*kernel)(Args, Constants<N, F>), const Args& a, const float* constants,
                 std::size_t shared) {
    if (a.n <= 0) return true;
    const Constants<N, F> kc(a, constants);
    MDAPY_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(shared)));
    const auto blocks = static_cast<unsigned>((a.n + 32 * kSub - 1) / (32 * kSub));
    kernel<<<blocks, kTeamThreads, shared>>>(a, kc);
    return true;
}

template <int N, bool F>
bool launch_thread(void (*kernel)(Args, Constants<N, F>), const Args& a, const float* constants) {
    if (a.n <= 0) return true;
    const Constants<N, F> kc(a, constants);
    const auto blocks = static_cast<unsigned>((a.n + kThreadBlock - 1) / kThreadBlock);
    kernel<<<blocks, kThreadBlock>>>(a, kc);
    return true;
}

}  // namespace mdapy::cuda::mirap_readouts

namespace mdapy::cuda::mirap_readouts {

// Row k of rows of pitch numbers (below 2^30) from base on: one multiply-add of
// 32 bits into the 64 of the address.
template <class T>
__device__ __forceinline__ T& row_of(T* base, std::int64_t pitch, int k) {
    const std::uint64_t bytes = static_cast<std::uint64_t>(static_cast<std::uint32_t>(k)) *
                                static_cast<std::uint32_t>(4 * static_cast<std::uint32_t>(pitch));
    if constexpr (std::is_const_v<T>) {
        return *reinterpret_cast<T*>(reinterpret_cast<const char*>(base) + bytes);
    } else {
        return *reinterpret_cast<T*>(reinterpret_cast<char*>(base) + bytes);
    }
}

}  // namespace mdapy::cuda::mirap_readouts

// the accesses of the code, atom ii of the kernel's Args a
#define MIRAP_RAW(k) row_of(raw_, a.n, k)
#define MIRAP_COEF(k) __ldg(a.coef_radial + (k))
#define MIRAP_QSTORE(f, v) row_of(input_, a.pitch, f) = (v)
#define MIRAP_QBAR(f) row_of(bar_, a.pitch, f)
#define MIRAP_ABAR(k, v) row_of(abar_, a.n, k) = (v)
#define MIRAP_RADJ(b, k, v) a.radj[(ii * a.types + (b)) * a.radj_pitch + 1 + (k)] = (v)
#define MIRAP_S0BAR(v)                                                         \
    do {                                                                       \
        const float s0b_ = (v);                                                \
        for (int b_ = 0; b_ < a.types; ++b_) {                                 \
            a.radj[(ii * a.types + b_) * a.radj_pitch] = s0b_;                 \
        }                                                                      \
    } while (0)
#define MIRAP_MBAR(k, v) a.mbar[ii * a.mbar_pitch + (k)] = (v)

// values the code keeps from being moved across (empty asm)
#define MIRAP_OPAQUE(x) asm volatile("" : "+f"(x))
#define MIRAP_GEN_SYNC() ((void)0)

// the first row of each buffer, at the atom
#define MIRAP_ROWS                                                                         \
    const float* const raw_ = a.raw + ii;                                                  \
    const float* const bar_ = a.bar + a.offset * a.pitch + ii;                             \
    float* const input_ = a.input + a.offset * a.pitch + ii;                               \
    float* const abar_ = a.abar + ii;                                                      \
    (void)raw_, (void)bar_, (void)input_, (void)abar_;

#define MIRAP_THREAD_HEAD                                                                  \
    const std::int64_t ii = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; \
    if (ii >= a.n) return;                                                                 \
    MIRAP_ROWS                                                                             \
    const int T = a.types;                                                                 \
    (void)T;

#define MIRAP_TEAM_HEAD(ZN)                                                                \
    extern __shared__ float sc_[];                                                         \
    constexpr int ZN_ = (ZN), ZR_ = ZN_ + 2 * kWarps;                                      \
    const int lane_ = static_cast<int>(threadIdx.x) % 32;                                  \
    const int wi_ = static_cast<int>(threadIdx.x) / 32;                                    \
    const int warp_ = wi_ % kWarps, sub_ = wi_ / kWarps;                                   \
    const std::int64_t iraw_ = (static_cast<std::int64_t>(blockIdx.x) * kSub + sub_) * 32 + lane_; \
    const std::int64_t ii = iraw_ < a.n ? iraw_ : a.n - 1;                                 \
    float* const zs_ = sc_ + sub_ * 32 * ZR_ + lane_;                                      \
    MIRAP_ROWS                                                                             \
    const int T = a.types;                                                                 \
    (void)T;

#define ZS(k) zs_[(k) * 32]
#define ZB(k) zs_[(k) * 32]
#define TS(p) zs_[(ZN_ + (p)) * 32]
// The part of the warp. Keep it an if: as the generator's loop of one trip,
// for (w_ = warp_; w_ < warp_ + 1; ...), the compiler hoists the addresses of
// all the stores of the code ahead of the loop and keeps them in local memory
// (a 64-bit local load before each store: m, l, xl and the message layer
// spilled hundreds of bytes a thread).
#define MIRAP_GENW_FOR if (const int w_ = warp_; true)
#define MIRAP_GENW_SYNC() __syncthreads()
#define MIRAP_WBAR() __syncwarp()
#define MIRAP_GENW_BAR() asm volatile("bar.sync 15, %0;" ::"r"(kTeamThreads) : "memory")
#define MIRAP_PSYNC() asm volatile("bar.sync %0, %1;" ::"r"(warp_ + 1), "r"(32 * kSub) : "memory")
