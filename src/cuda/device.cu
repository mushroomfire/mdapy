// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cuda/device.cuh"

namespace mdapy::cuda {

namespace {

// The free and the total memory of the device; zeros where it cannot tell.
std::pair<std::size_t, std::size_t> memory() {
    std::size_t free = 0, total = 0;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess) return {0, 0};
    return {free, total};
}

// The bytes of the arrays of this process, how many allocations were refused, the
// most it may hold (refuse_beyond; 0: no bound), its share of the device for what
// saves time (share_memory; 0: all of it), and how often that was set.
std::atomic<std::int64_t> bytes_held{0}, times_refused{0}, bytes_most{0}, bytes_share{0}, runs{0};

// The part of the device that what only saves time leaves free.
std::int64_t spare(std::size_t total) { return static_cast<std::int64_t>(total / 16); }

// The 16 bytes that identify a device: on NVIDIA GPUs a UUID, on AMD GPUs the
// 16 characters of its serial number.
std::string identifier(const char* bytes) {
    std::string text = "GPU-";
    for (int k = 0; k < 16; ++k) {
#ifdef MDAPY_GPU_HIP
        if (bytes[k] == '\0') break;
        text += bytes[k];
#else
        char two[3];
        std::snprintf(two, sizeof(two), "%02x", static_cast<unsigned char>(bytes[k]));
        if (k == 4 || k == 6 || k == 8 || k == 10) text += '-';
        text += two;
#endif
    }
    return text;
}

}  // namespace

void check(cudaError_t error, const char* call) {
    // a failed call leaves its error behind, and the next launch would report it
    if (error != cudaSuccess) static_cast<void>(cudaGetLastError());
    if (error == cudaErrorMemoryAllocation) {  // what the call itself needs on the device
        const auto [free, total] = memory();
        throw OutOfMemory(std::string("the GPU ran out of memory in a call (") + call + ")" +
                          memory_left(free, total));
    }
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(MDAPY_GPU_API ": ") + cudaGetErrorString(error) +
                                 " (" + call + ")");
    }
}

void* allocate(std::size_t bytes) {
    void* data = nullptr;
    const auto more = static_cast<std::int64_t>(bytes);
    const std::int64_t most = bytes_most;
    const cudaError_t error = most > 0 && bytes_held + more > most ? cudaErrorMemoryAllocation
                                                                   : cudaMalloc(&data, bytes);
    if (error == cudaErrorMemoryAllocation) {
        static_cast<void>(cudaGetLastError());  // as in check()
        ++times_refused;
        const auto [free, total] = memory();
        throw OutOfMemory(out_of_memory(bytes, free, total));
    }
    check(error, "cudaMalloc");
    bytes_held += more;
    return data;
}

void release(void* data, std::size_t bytes) {
    cudaFree(data);
    bytes_held -= static_cast<std::int64_t>(bytes);
}

DeviceMemory device_memory() {
    const auto [free, total] = memory();
    return {static_cast<std::int64_t>(free), static_cast<std::int64_t>(total), bytes_held, times_refused};
}

void share_memory(std::int64_t free, std::int64_t held, int processes) {
    std::int64_t share = 0;
    if (processes > 1) {
        // the arrays of the potentials, the neighbor lists and the atoms are all in
        // held; what comes later without being counted, as the memory cuBLAS takes,
        // is seen by the free memory (free_memory)
        const std::int64_t all = free + held - spare(memory().second);
        share = std::max<std::int64_t>(all / processes, 1);
    }
    bytes_share = share;
    ++runs;
}

void refuse_beyond(std::int64_t bytes) { bytes_most = bytes; }

FreeMemory free_memory() {
    std::size_t free = 0, total = 0;
    MDAPY_CUDA(cudaMemGetInfo(&free, &total));
    auto left = static_cast<std::int64_t>(free);
    std::int64_t room = left - spare(total);
    if (const std::int64_t share = bytes_share; share > 0) {
        left = std::min(left, share - bytes_held);
        room = std::min(room, share - bytes_held);
    }
    const auto positive = [](std::int64_t n) { return static_cast<std::size_t>(std::max<std::int64_t>(n, 0)); };
    return {positive(left), positive(room)};
}

std::int64_t memory_run() { return runs; }

DeviceProperties device_properties() {
    int count = 0;
    const cudaError_t error = cudaGetDeviceCount(&count);
    if (error != cudaSuccess || count == 0) {
        throw std::runtime_error(
            std::string("no " MDAPY_GPU_API " device: ") +
            (error != cudaSuccess ? cudaGetErrorString(error) : "none was found"));
    }
    int device = 0;
    MDAPY_CUDA(cudaGetDevice(&device));
    cudaDeviceProp properties{};
    MDAPY_CUDA(cudaGetDeviceProperties(&properties, device));
    DeviceProperties out;
    out.name = properties.name;
    out.uuid = identifier(properties.uuid.bytes);
    out.memory = static_cast<std::int64_t>(properties.totalGlobalMem);
    out.major = properties.major;
    out.minor = properties.minor;
    out.multiprocessors = properties.multiProcessorCount;
    return out;
}

std::string device_name() { return device_properties().name; }

int device_count() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        return 0;
    }
    return count;
}

void use_device(int device) {
    const int count = device_count();
    if (device < 0 || device >= count) {
        throw std::invalid_argument("no " MDAPY_GPU_API " device " + std::to_string(device) +
                                    " of " + std::to_string(count));
    }
    MDAPY_CUDA(cudaSetDevice(device));
}

template <class Real>
DeviceBox<Real> device_box(const Box& box) {
    const double* h = box.h;
    // the inverse by cofactors: inverse[a][k] = cofactor[k][a] / det
    const double c[9] = {
        h[4] * h[8] - h[5] * h[7], h[5] * h[6] - h[3] * h[8], h[3] * h[7] - h[4] * h[6],
        h[2] * h[7] - h[1] * h[8], h[0] * h[8] - h[2] * h[6], h[1] * h[6] - h[0] * h[7],
        h[1] * h[5] - h[2] * h[4], h[2] * h[3] - h[0] * h[5], h[0] * h[4] - h[1] * h[3],
    };
    const double det = h[0] * c[0] + h[1] * c[1] + h[2] * c[2];
    if (!(std::fabs(det) > 0.0) || !std::isfinite(det)) {
        throw std::invalid_argument("the box has no volume");
    }
    DeviceBox<Real> b{};
    bool orthogonal = true;
    for (int a = 0; a < 3; ++a) {
        for (int k = 0; k < 3; ++k) {
            b.h[3 * a + k] = static_cast<Real>(h[3 * a + k]);
            b.inverse[3 * a + k] = static_cast<Real>(c[3 * k + a] / det);
            if (a != k && h[3 * a + k] != 0.0) {
                orthogonal = false;
            }
        }
        b.lo[a] = static_cast<Real>(box.lo[a]);
        b.pbc[a] = box.pbc[a] ? 1 : 0;
    }
    b.orthogonal = orthogonal ? 1 : 0;
    return b;
}

template DeviceBox<float> device_box<float>(const Box&);
template DeviceBox<double> device_box<double>(const Box&);


namespace {

constexpr int kGrid = 256;  // blocks of the first pass of a sum

struct Add {
    __device__ double operator()(double a, double b) const { return a + b; }
    static constexpr double identity = 0.0;
};

struct Largest {
    // NaN wins, so that a position or force gone wrong is seen
    __device__ double operator()(double a, double b) const {
        return (a > b || a != a) ? a : b;
    }
    static constexpr double identity = -std::numeric_limits<double>::infinity();
};

// The reduction of a block, in a fixed order.
template <class Op>
__device__ double block_reduce(double value, double* shared) {
    const Op op;
    shared[threadIdx.x] = value;
    MDAPY_SYNC_BLOCK();
    for (int half = blockDim.x / 2; half > 0; half /= 2) {
        if (threadIdx.x < half) {
            shared[threadIdx.x] = op(shared[threadIdx.x], shared[threadIdx.x + half]);
        }
        MDAPY_SYNC_BLOCK();
    }
    return shared[0];
}

// First pass: block b of column k reduces the elements b * kBlock + t +
// m * kGrid * kBlock of the column into partial[k * kGrid + b].
template <class Op>
__global__ void reduce_first(const double* data, std::int64_t n, std::int64_t pitch,
                             double* partial) {
    __shared__ double shared[kBlock];
    const Op op;
    const double* column = data + static_cast<std::int64_t>(blockIdx.y) * pitch;
    double value = Op::identity;
    const std::int64_t stride = static_cast<std::int64_t>(kGrid) * kBlock;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * kBlock + threadIdx.x; i < n;
         i += stride) {
        value = op(value, column[i]);
    }
    const double total = block_reduce<Op>(value, shared);
    if (threadIdx.x == 0) {
        partial[blockIdx.y * kGrid + blockIdx.x] = total;
    }
}

// Second pass: one block per column reduces its kGrid partial results.
template <class Op>
__global__ void reduce_second(const double* partial, double* out) {
    __shared__ double shared[kBlock];
    const Op op;
    double value = Op::identity;
    for (int b = threadIdx.x; b < kGrid; b += kBlock) {
        value = op(value, partial[blockIdx.x * kGrid + b]);
    }
    const double total = block_reduce<Op>(value, shared);
    if (threadIdx.x == 0) {
        out[blockIdx.x] = total;
    }
}

std::mutex scratch_mutex;

template <class Op>
void reduce(const double* data, int columns, std::int64_t n, std::int64_t pitch, double* out) {
    const std::lock_guard<std::mutex> lock(scratch_mutex);
    static Buffer<double> partial;
    static Buffer<double> result;
    partial.resize(static_cast<std::size_t>(columns) * kGrid);
    if (result.size() < static_cast<std::size_t>(columns)) {
        result.resize(static_cast<std::size_t>(columns));
    }
    reduce_first<Op><<<dim3(kGrid, columns), kBlock>>>(data, n, pitch, partial.data());
    MDAPY_LAUNCHED();
    reduce_second<Op><<<columns, kBlock>>>(partial.data(), result.data());
    MDAPY_LAUNCHED();
    result.download(out, static_cast<std::size_t>(columns));
}

}  // namespace

void sum_columns(const double* data, int columns, std::int64_t n, double* out) {
    reduce<Add>(data, columns, n, n, out);
}

void sum_columns(const double* data, int columns, std::int64_t n, std::int64_t pitch,
                 double* out) {
    reduce<Add>(data, columns, n, pitch, out);
}

double largest(const double* values, std::int64_t n) {
    double out = -std::numeric_limits<double>::infinity();
    reduce<Largest>(values, 1, n, n, &out);
    return out;
}

}  // namespace mdapy::cuda
