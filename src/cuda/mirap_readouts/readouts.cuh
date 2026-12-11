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
// sm_70 or later.

#pragma once

#include <cstdint>
#include <cstring>

#include "cuda/device.cuh"
#include "cuda/mirap_readouts/readouts.h"

// (the generated code declares values some parts of it do not read)
#pragma nv_diag_suppress 177

namespace mdapy::cuda::mirap_readouts {

template <int N>
struct Constants {
    float v[N];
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

template <int N>
bool launch_team(void (*kernel)(Args, Constants<N>), const Args& a, const float* constants,
                 std::size_t shared) {
    if (a.n <= 0) return true;
    Constants<N> kc;
    std::memcpy(kc.v, constants, sizeof(kc.v));
    MDAPY_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(shared)));
    const auto blocks = static_cast<unsigned>((a.n + 32 * kSub - 1) / (32 * kSub));
    kernel<<<blocks, kTeamThreads, shared>>>(a, kc);
    return true;
}

template <int N>
bool launch_thread(void (*kernel)(Args, Constants<N>), const Args& a, const float* constants) {
    if (a.n <= 0) return true;
    Constants<N> kc;
    std::memcpy(kc.v, constants, sizeof(kc.v));
    const auto blocks = static_cast<unsigned>((a.n + kThreadBlock - 1) / kThreadBlock);
    kernel<<<blocks, kThreadBlock>>>(a, kc);
    return true;
}

}  // namespace mdapy::cuda::mirap_readouts

// the accesses of the code, atom ii of the kernel's Args a
#define MIRAP_RAW(k) a.raw[static_cast<std::int64_t>(k) * a.n + ii]
#define MIRAP_COEF(k) __ldg(a.coef_radial + (k))
#define MIRAP_QSTORE(f, v) a.input[(a.offset + (f)) * a.pitch + ii] = (v)
#define MIRAP_QBAR(f) a.bar[(a.offset + (f)) * a.pitch + ii]
#define MIRAP_ABAR(k, v) a.abar[static_cast<std::int64_t>(k) * a.n + ii] = (v)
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

#define MIRAP_THREAD_HEAD                                                                  \
    const std::int64_t ii = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; \
    if (ii >= a.n) return;                                                                 \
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
