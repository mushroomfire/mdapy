// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// What the kernels share: device memory, errors, the box on the device, the
// minimum image and sums over the atoms.

#pragma once

#include <algorithm>


#include <cstddef>
#include <cstdint>

#include "cuda/cuda.h"
#include "cuda/portable.cuh"

namespace mdapy::cuda {

// check, allocate and what counts the memory are in memory.cu.
//
// Throws std::runtime_error naming the call when a CUDA call fails, or
// OutOfMemory when it found too little memory on the device, as a kernel may.
void check(cudaError_t error, const char* call);
#define MDAPY_CUDA(call) ::mdapy::cuda::check((call), #call)
// After a kernel launch.
#define MDAPY_LAUNCHED() ::mdapy::cuda::check(cudaGetLastError(), "kernel launch")

// Memory of the device; throws OutOfMemory, with what was asked for and what
// is free, when it has too little. The callers know what would take less.
void* allocate(std::size_t bytes);
// Frees memory of allocate, of as many bytes.
void release(void* data, std::size_t bytes);

// For arrays that only save time, in bytes: what is free on the device, and that
// but for a part that stays so; both within what is left to this process of its
// share (share_memory).
struct FreeMemory {
    std::size_t free, room;
};
FreeMemory free_memory();
// How often share_memory was called: another number, another run.
std::int64_t memory_run();

// Device memory of n elements, freed with the buffer.
template <class T>
class Buffer {
public:
    Buffer() = default;
    explicit Buffer(std::size_t n) { resize(n); }
    ~Buffer() {
        if (data_ != nullptr) {
            release(data_, capacity_ * sizeof(T));
        }
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    // Its contents are lost when the size changes; the memory stays when
    // it holds the new size. A size a little larger than the memory takes a
    // sixteenth more, as atoms arrive a few at a time.
    void resize(std::size_t n) {
        if (n <= capacity_) {
            size_ = n;
            return;
        }
        const std::size_t more = capacity_ + capacity_ / 16;
        const std::size_t room = std::max(n, more);
        if (data_ != nullptr) {
            release(data_, capacity_ * sizeof(T));
        }
        data_ = nullptr;
        size_ = capacity_ = 0;
        if (n > 0) {
            data_ = static_cast<T*>(allocate(room * sizeof(T)));
            size_ = n;
            capacity_ = room;
        }
    }
    // A size of n keeping the contents of the first, with room to grow by
    // half again when the memory is too small.
    void grow(std::size_t n) {
        if (n <= capacity_) {
            size_ = n;
            return;
        }
        const std::size_t room = std::max(n, capacity_ + capacity_ / 2);
        T* more = static_cast<T*>(allocate(room * sizeof(T)));
        if (data_ != nullptr) {
            if (size_ > 0) {
                const cudaError_t copied =
                    cudaMemcpy(more, data_, size_ * sizeof(T), cudaMemcpyDeviceToDevice);
                if (copied != cudaSuccess) {
                    release(more, room * sizeof(T));
                    MDAPY_CUDA(copied);
                }
            }
            release(data_, capacity_ * sizeof(T));
        }
        data_ = more;
        size_ = n;
        capacity_ = room;
    }
    void upload(const T* host, std::size_t n) {
        resize(n);
        if (n > 0) {
            MDAPY_CUDA(cudaMemcpy(data_, host, n * sizeof(T), cudaMemcpyHostToDevice));
        }
    }
    void download(T* host, std::size_t n) const {
        if (n > 0) {
            MDAPY_CUDA(cudaMemcpy(host, data_, n * sizeof(T), cudaMemcpyDeviceToHost));
        }
    }
    void swap(Buffer& other) noexcept {
        T* d = data_;
        data_ = other.data_;
        other.data_ = d;
        const std::size_t s = size_;
        size_ = other.size_;
        other.size_ = s;
        const std::size_t c = capacity_;
        capacity_ = other.capacity_;
        other.capacity_ = c;
    }
    void zero() {
        if (size_ > 0) {
            MDAPY_CUDA(cudaMemset(data_, 0, size_ * sizeof(T)));
        }
    }
    T* data() { return data_; }
    const T* data() const { return data_; }
    std::size_t size() const { return size_; }

private:
    T* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t capacity_ = 0;
};

constexpr int kBlock = 128;

// The blocks of a kernel of a thread for each of n: one without any, whose
// threads find nothing to do, for CUDA launches no kernel of none.
inline unsigned blocks(std::int64_t n) {
    return n > 0 ? static_cast<unsigned>((n + kBlock - 1) / kBlock) : 1u;
}

// The multiprocessors of the device (of the first asked for: a process uses one).
int multiprocessors();

// Four doubles aligned to 32 bytes, read in one load; CUDA 13 deprecates
// its double4, whose alignment depends on the compiler.
struct alignas(32) double4a {
    double x, y, z, w;
};

// Four numbers of a precision: float4 or double4a.
template <class Real>
struct Four;
template <>
struct Four<float> {
    using type = float4;
};
template <>
struct Four<double> {
    using type = double4a;
};
template <class Real>
using Real4 = typename Four<Real>::type;

// The box in a precision: its vectors as rows, their inverse, the periodic
// directions, and whether it is orthogonal, when the minimum image needs no
// fractional coordinates.
template <class Real>
struct DeviceBox {
    Real h[9];
    Real inverse[9];
    Real lo[3];
    int pbc[3];
    int orthogonal;
};

// The box of the host in a precision; throws std::invalid_argument for one
// of no volume.
template <class Real>
DeviceBox<Real> device_box(const Box& box);

// A neighbor in a list: its index in the low bits, the image of the box it
// is reached through in the high ones, from 0 to 26 (see Neighbors::get).
constexpr int kIndexBits = 27;
constexpr std::uint32_t kIndexMask = (1u << kIndexBits) - 1u;

// The steps of the codes of pairs, h_k / n_k, rows, in a precision.
template <class Real>
struct Images {
    Real h[9];
};

// The 27 vectors d . steps of the codes of pairs, d of -1, 0 or 1 along each
// vector, in the shared memory of a block: each pair adds that of its code,
// three additions. Called by every thread of the block, before any returns.
template <class Real>
__device__ inline void fill_steps(const Images<Real>& b, Real* table) {
    if (threadIdx.x < 27) {
        const int code = static_cast<int>(threadIdx.x);
        const int d0 = code % 3 - 1, d1 = (code / 3) % 3 - 1, d2 = code / 9 - 1;
        for (int c = 0; c < 3; ++c) {
            table[3 * code + c] = d0 * b.h[c] + d1 * b.h[3 + c] + d2 * b.h[6 + c];
        }
    }
    MDAPY_SYNC_BLOCK();
}

// x_j - x_i of a pair from l_j - l_i.
template <class Real>
__device__ inline void add_step(const Real* table, std::uint32_t code, Real& x, Real& y,
                                Real& z) {
    const Real* t = table + 3 * code;
    x += t[0];
    y += t[1];
    z += t[2];
}

// Sums of columns: out[k] = sum over i of data[k * n + i] for k < columns,
// on the host, in an order that does not change from run to run.
void sum_columns(const double* data, int columns, std::int64_t n, double* out);
// The sums of the first n of each column of pitch elements.
void sum_columns(const double* data, int columns, std::int64_t n, std::int64_t pitch,
                 double* out);

// The largest of values (n,), NaN if any is NaN.
double largest(const double* values, std::int64_t n);

}  // namespace mdapy::cuda
