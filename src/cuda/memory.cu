// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The errors of the calls and the memory of the Buffers (device.cuh), for the
// potentials and for the training of models (cmake/train.cmake).

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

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
// The allocations so far, and those to refuse, from one to before another (refuse_some).
std::atomic<std::int64_t> allocations{0}, refused_from{0}, refused_to{0};

// The part of the device that what only saves time leaves free.
std::int64_t spare(std::size_t total) { return static_cast<std::int64_t>(total / 16); }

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
    const std::int64_t number = allocations++;
    const bool refused = (number >= refused_from && number < refused_to) || (most > 0 && bytes_held + more > most);
    const cudaError_t error = refused ? cudaErrorMemoryAllocation : cudaMalloc(&data, bytes);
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

void refuse_some(std::int64_t after, std::int64_t count) {
    refused_from = allocations + after;
    refused_to = refused_from + count;
}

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

}  // namespace mdapy::cuda
