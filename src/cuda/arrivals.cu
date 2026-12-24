// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Atoms that arrive and leave between two steps (simulation/_controls.py,
// Deposit): those past a plane found, atoms taken out and others put after
// them, all on the device with what each carries, so that an event does not
// copy the atoms to the host.

#include "cuda/primitives.cuh"
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "cuda/atoms.cuh"

namespace mdapy::cuda {

namespace {

struct Plane {
    double3 normal;
    double offset;
    // How far a position is past it.
    __device__ double past(const double4a& p) const {
        return p.x * normal.x + p.y * normal.y + p.z * normal.z - offset;
    }
};

// Whether the atom at a place is past the plane and moves on along its normal.
struct Beyond {
    const double4a* x;
    const double* v;
    Plane plane;
    __device__ bool operator()(std::int32_t i) const {
        const double* u = v + 3 * static_cast<std::int64_t>(i);
        const double3& n = plane.normal;
        return plane.past(x[i]) > 0.0 && u[0] * n.x + u[1] * n.y + u[2] * n.z > 0.0;
    }
};

// Whether it is closer to the plane than reach.
struct Beside {
    const double4a* x;
    Plane plane;
    double reach;
    __device__ bool operator()(std::int32_t i) const {
        return fabs(plane.past(x[i])) < reach;
    }
};

// The number of the ascending values below one.
__device__ inline std::int32_t below(const std::int32_t* values, std::int32_t count,
                                     std::int32_t one) {
    std::int32_t low = 0, high = count;
    while (low < high) {
        const std::int32_t middle = (low + high) / 2;
        if (values[middle] < one) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    return low;
}

// Whether the atom of the caller at a place is not among the ascending gone.
struct Stays {
    const std::int32_t* original;
    const std::int32_t* gone;
    std::int32_t count;
    __device__ bool operator()(std::int32_t i) const {
        const std::int32_t k = below(gone, count, original[i]);
        return k == count || gone[k] != original[i];
    }
};

// The places that keep, in their order, into a.chosen; their number.
template <class Keep>
std::int64_t choose(Atoms::Impl& a, Keep keep) {
    a.chosen.resize(static_cast<std::size_t>(a.n));
    a.found.resize(1);
    const thrust::counting_iterator<std::int32_t> places(0);
    std::size_t bytes = 0;
    MDAPY_CUDA(cub::DeviceSelect::If(nullptr, bytes, places, a.chosen.data(), a.found.data(),
                                     static_cast<int>(a.n), keep));
    if (a.spare.size() < bytes) a.spare.resize(bytes);
    MDAPY_CUDA(cub::DeviceSelect::If(a.spare.data(), bytes, places, a.chosen.data(),
                                     a.found.data(), static_cast<int>(a.n), keep));
    int found = 0;
    a.found.download(&found, 1);
    return found;
}

// The position and the velocity at each place chosen, and its atom of the
// caller, (count, 7).
__global__ void read_kernel(std::int64_t count, const std::int32_t* chosen, const double4a* x,
                            const double* v, const std::int32_t* original, double* out) {
    const std::int64_t k = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= count) return;
    const std::int64_t i = chosen[k];
    const double4a p = x[i];
    double* row = out + 7 * k;
    row[0] = p.x;
    row[1] = p.y;
    row[2] = p.z;
    for (int c = 0; c < 3; ++c) row[3 + c] = v[3 * i + c];
    row[6] = original[i];
}

template <class T>
__global__ void keep_rows(std::int64_t count, int width, const std::int32_t* chosen, const T* in,
                          T* out) {
    const std::int64_t k = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= count * width) return;
    out[k] = in[static_cast<std::int64_t>(chosen[k / width]) * width + k % width];
}

__global__ void lower_kernel(std::int64_t n, const std::int32_t* gone, std::int32_t count,
                             std::int32_t* original) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) original[i] -= below(gone, count, original[i]);
}

__global__ void widen(std::int64_t n, const std::int32_t* in, std::int64_t* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i];
}

// The atoms of a run that change number: their order explicit, and the index
// by which each draws its noise its own, whatever its place becomes.
void number(Atoms::Impl& a) {
    if (a.owned >= 0) throw std::logic_error("under MPI the atoms come and go by the bricks");
    const auto n = static_cast<std::size_t>(a.n);
    if (a.velocities.size() != 3 * n || a.masses.size() != n) {
        throw std::logic_error("the atoms have no masses or velocities");
    }
    a.ordered();
    if (a.ids.size() != n) {
        a.ids.resize(n);
        widen<<<blocks(a.n), kBlock>>>(a.n, a.original.data(), a.ids.data());
        MDAPY_LAUNCHED();
    }
}

// What each atom keeps when others come and go: f(buffer, width).
template <class F>
void each_kept(Atoms::Impl& a, F&& f) {
    f(a.x, 1);
    f(a.species, 1);
    f(a.images, 1);
    f(a.original, 1);
    f(a.ids, 1);
    f(a.masses, 1);
    f(a.velocities, 3);
    f(a.movable, 1);
    f(a.groups, 1);
    f(a.prescribed, 3);
    f(a.added, 3);
}

// After the number of the atoms changed: the results of the last computation gone.
void renumbered(Atoms::Impl& a, std::int64_t n) {
    a.n = n;
    const auto size = static_cast<std::size_t>(n);
    a.forces.resize(3 * size);
    a.forces.zero();
    a.energies.resize(size);
    a.virials.resize(0);
    a.has_energies = a.has_virials = a.has_atomic_virials = false;
    a.stale = true;
    ++a.version;
    ++a.species_version;
    ++a.layout;
}

}  // namespace

std::vector<double> Atoms::chosen(int which, const double* normal, double offset, double reach) {
    Impl& a = *impl_;
    if (a.velocities.size() != static_cast<std::size_t>(3 * a.n)) {
        throw std::logic_error("the atoms have no velocities");
    }
    a.ordered();
    const Plane plane{make_double3(normal[0], normal[1], normal[2]), offset};
    const std::int64_t count =
        which == 0 ? choose(a, Beyond{a.x.data(), a.velocities.data(), plane})
                   : choose(a, Beside{a.x.data(), plane, reach});
    const auto size = static_cast<std::size_t>(7 * count);
    std::vector<double> rows(size), out(size);
    if (count == 0) return out;
    a.scratch.resize(size);
    read_kernel<<<blocks(count), kBlock>>>(count, a.chosen.data(), a.x.data(),
                                           a.velocities.data(), a.original.data(),
                                           a.scratch.data());
    MDAPY_LAUNCHED();
    a.scratch.download(rows.data(), size);
    // in the order of the caller
    std::vector<std::int64_t> order(static_cast<std::size_t>(count));
    std::iota(order.begin(), order.end(), std::int64_t{0});
    std::sort(order.begin(), order.end(), [&](std::int64_t i, std::int64_t j) {
        return rows[7 * i + 6] < rows[7 * j + 6];
    });
    for (std::int64_t k = 0; k < count; ++k) {
        std::copy_n(rows.data() + 7 * order[k], 7, out.data() + 7 * k);
    }
    return out;
}

void Atoms::erase(const std::int32_t* gone, std::int64_t count) {
    Impl& a = *impl_;
    if (count == 0) return;
    const std::int64_t kept = a.n - count;
    if (kept < 1) throw std::invalid_argument("the GPU needs atoms");
    number(a);
    Buffer<std::int32_t> out;
    out.upload(gone, static_cast<std::size_t>(count));
    const auto less = static_cast<std::int32_t>(count);
    if (choose(a, Stays{a.original.data(), out.data(), less}) != kept) {
        throw std::invalid_argument("the atoms to take out must be ascending indices of atoms");
    }
    each_kept(a, [&](auto& buffer, int width) {
        using T = std::remove_reference_t<decltype(*buffer.data())>;
        if (buffer.size() != static_cast<std::size_t>(a.n * width)) return;  // not set
        const auto size = static_cast<std::size_t>(kept * width);
        a.spare.resize(size * sizeof(T));
        T* rows = reinterpret_cast<T*>(a.spare.data());
        keep_rows<T><<<blocks(kept * width), kBlock>>>(kept, width, a.chosen.data(),
                                                       buffer.data(), rows);
        MDAPY_LAUNCHED();
        buffer.resize(size);  // smaller, in the memory it has
        MDAPY_CUDA(cudaMemcpy(buffer.data(), rows, size * sizeof(T), cudaMemcpyDeviceToDevice));
    });
    lower_kernel<<<blocks(kept), kBlock>>>(kept, out.data(), less, a.original.data());
    MDAPY_LAUNCHED();
    renumbered(a, kept);
}

void Atoms::insert(std::int64_t count, const double* positions, const double* velocities,
                   const double* masses, const std::int32_t* species, std::int64_t first,
                   std::int32_t groups) {
    Impl& a = *impl_;
    if (count == 0) return;
    number(a);
    const auto size = static_cast<std::size_t>(count);
    const auto at = static_cast<std::size_t>(a.n);
    // after those there are, of width values each: values, or value in each
    auto longer = [&](auto& buffer, int width, const auto* values, auto value) {
        using T = std::remove_reference_t<decltype(*buffer.data())>;
        const auto w = static_cast<std::size_t>(width);
        if (buffer.size() != at * w) return;  // not set
        std::vector<T> filled;
        if (values == nullptr) {
            filled.assign(size * w, value);
            values = filled.data();
        }
        buffer.grow((at + size) * w);
        MDAPY_CUDA(cudaMemcpy(buffer.data() + at * w, values, size * w * sizeof(T),
                              cudaMemcpyHostToDevice));
    };
    std::vector<double4a> placed(size);
    std::vector<std::int32_t> order(size);
    std::vector<std::int64_t> ids(size);
    for (std::size_t k = 0; k < size; ++k) {
        placed[k] = double4a{positions[3 * k], positions[3 * k + 1], positions[3 * k + 2],
                             static_cast<double>(species[k])};
        order[k] = static_cast<std::int32_t>(at + k);
        ids[k] = first + static_cast<std::int64_t>(k);
    }
    const double* none = nullptr;
    const std::int32_t* same = nullptr;
    const int3* home = nullptr;
    longer(a.x, 1, placed.data(), double4a{});
    longer(a.species, 1, species, 0);
    longer(a.images, 1, home, make_int3(0, 0, 0));
    longer(a.original, 1, order.data(), 0);
    longer(a.ids, 1, ids.data(), std::int64_t{0});
    longer(a.masses, 1, masses, 0.0);
    longer(a.velocities, 3, velocities, 0.0);
    longer(a.movable, 1, same, 7);
    longer(a.groups, 1, same, groups);
    longer(a.prescribed, 3, none, 0.0);
    longer(a.added, 3, none, 0.0);
    renumbered(a, a.n + count);
}

}  // namespace mdapy::cuda
