// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The atoms sorted into cells, for the potentials that find their pairs
// themselves beyond what a list of the device holds in memory: D3 and the
// measured scattering.

#pragma once

#include "cuda/primitives.cuh"

#include <algorithm>
#include <cmath>

#include "cuda/atoms.cuh"

namespace mdapy::cuda {

namespace {

constexpr int kWarp = 32;

// A buffer of at least size elements, which keeps its memory when smaller
// ones are asked for.
template <class T>
void room(Buffer<T>& buffer, std::size_t size) {
    if (buffer.size() < size) buffer.resize(size + size / 8);
}

__device__ inline double warp_sum(double v) {
    for (int offset = kWarp / 2; offset > 0; offset /= 2) {
        v += MDAPY_SHUFFLE_DOWN(v, offset);
    }
    return v;
}

// The cells: the atoms sorted by them, the position of each from the corner
// of its cell, its fractional coordinates and its cell.
template <class Real>
struct Grid {
    int n[3];
    int pbc[3];
    // the thickness of the box along each vector, and whether the box is
    // orthogonal: the nearest a cell can be to an atom, to pass over it
    Real thick[3];
    int orthogonal;
    Real step[9];  // h_k / n_k, rows
    const int* start;
    const int* end;
    const Real4<Real>* local;  // x, y, z from the corner of the cell, species as w
    const Real4<Real>* frac;   // fractional coordinates in the box
    const int4* cell;          // the cell, its key as w
};

// The cell, the fractional coordinates and the position from the corner of
// the cell of a position: wrapped into the box along the periodic
// directions; along the others an atom outside the box is in the cell at its
// face, its fractional coordinate held there, its position kept.
__device__ inline void place(const double4a& x, const DeviceBox<double>& box, const int* n,
                             int c[3], double s[3], double l[3]) {
    const double r[3] = {x.x - box.lo[0], x.y - box.lo[1], x.z - box.lo[2]};
    double f[3];
    for (int k = 0; k < 3; ++k) {
        double v = r[0] * box.inverse[k] + r[1] * box.inverse[3 + k] + r[2] * box.inverse[6 + k];
        if (box.pbc[k]) v -= floor(v);
        const double held = box.pbc[k] ? v : fmin(fmax(v, 0.0), 1.0);
        int ck = static_cast<int>(floor(held * n[k]));
        ck = min(max(ck, 0), n[k] - 1);
        c[k] = ck;
        s[k] = held;
        f[k] = v - static_cast<double>(ck) / n[k];
    }
    for (int a = 0; a < 3; ++a) {
        l[a] = f[0] * box.h[a] + f[1] * box.h[3 + a] + f[2] * box.h[6 + a];
    }
}

__global__ void bin(std::int64_t n, const double4a* x, DeviceBox<double> box, int3 cells,
                    int* keys, int* order) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int count[3] = {cells.x, cells.y, cells.z};
    int c[3];
    double s[3], l[3];
    place(x[i], box, count, c, s, l);
    keys[i] = c[0] + cells.x * (c[1] + cells.y * c[2]);
    order[i] = static_cast<int>(i);
}

template <class Real>
__global__ void arrange_atoms(std::int64_t n, const double4a* x, DeviceBox<double> box, int3 cells,
                        const int* order, Real4<Real>* local, Real4<Real>* frac, int4* cell) {
    const std::int64_t p = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= n) return;
    const int count[3] = {cells.x, cells.y, cells.z};
    const double4a xi = x[order[p]];
    int c[3];
    double s[3], l[3];
    place(xi, box, count, c, s, l);
    local[p] = Real4<Real>{static_cast<Real>(l[0]), static_cast<Real>(l[1]),
                           static_cast<Real>(l[2]), static_cast<Real>(xi.w)};
    frac[p] = Real4<Real>{static_cast<Real>(s[0]), static_cast<Real>(s[1]),
                          static_cast<Real>(s[2]), Real(0)};
    cell[p] = make_int4(c[0], c[1], c[2], c[0] + cells.x * (c[1] + cells.y * c[2]));
}

__global__ void bounds(std::int64_t n, const int* keys, int* start, int* end) {
    const std::int64_t p = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= n) return;
    const int key = keys[p];
    if (p == 0 || keys[p - 1] != key) start[key] = static_cast<int>(p);
    if (p == n - 1 || keys[p + 1] != key) end[key] = static_cast<int>(p + 1);
}

// The thickness of the box along each vector: its volume over the area of
// the face of the other two.
inline void box_thickness(const Box& box, double out[3], double& volume) {
    const double* h = box.h;
    auto cross = [&](int a, int b, double c[3]) {
        c[0] = h[3 * a + 1] * h[3 * b + 2] - h[3 * a + 2] * h[3 * b + 1];
        c[1] = h[3 * a + 2] * h[3 * b] - h[3 * a] * h[3 * b + 2];
        c[2] = h[3 * a] * h[3 * b + 1] - h[3 * a + 1] * h[3 * b];
    };
    double c[3];
    cross(1, 2, c);
    volume = std::fabs(h[0] * c[0] + h[1] * c[1] + h[2] * c[2]);
    for (int k = 0; k < 3; ++k) {
        cross((k + 1) % 3, (k + 2) % 3, c);
        out[k] = volume / std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
    }
}

// The atoms of the last sort, and its memory.
template <class Real>
class CellSort {
public:
    // The atoms sorted into cells of about the width least, or wider: at least two
    // atoms to a cell on average.
    Grid<Real> sort(Atoms::Impl& a, const Box& box, double least) {
        const std::int64_t n = a.n;
        double volume;
        box_thickness(box, thick_, volume);
        const double width = std::max(least, std::cbrt(2.0 * volume / n));
        int cells[3];
        std::int64_t total = 1;
        for (int k = 0; k < 3; ++k) {
            cells[k] = std::max(1, static_cast<int>(std::floor(thick_[k] / width)));
            total *= cells[k];
        }
        const DeviceBox<double> dbox = device_box<double>(box);
        const int3 grid = make_int3(cells[0], cells[1], cells[2]);
        const auto size = static_cast<std::size_t>(n);
        keys_.resize(size);
        keys_sorted_.resize(size);
        order_.resize(size);
        order_sorted_.resize(size);
        local_.resize(size);
        frac_.resize(size);
        cell_.resize(size);
        start_.resize(static_cast<std::size_t>(total));
        end_.resize(static_cast<std::size_t>(total));
        const double4a* x = a.positions<double>();
        bin<<<blocks(n), kBlock>>>(n, x, dbox, grid, keys_.data(), order_.data());
        MDAPY_LAUNCHED();
        int bits = 1;
        while ((std::int64_t{1} << bits) < total) ++bits;
        std::size_t scratch = 0;
        MDAPY_CUDA(cub::DeviceRadixSort::SortPairs(nullptr, scratch, keys_.data(),
                                                   keys_sorted_.data(), order_.data(),
                                                   order_sorted_.data(), static_cast<int>(n), 0,
                                                   bits));
        if (sort_scratch_.size() < scratch) sort_scratch_.resize(scratch);
        MDAPY_CUDA(cub::DeviceRadixSort::SortPairs(sort_scratch_.data(), scratch, keys_.data(),
                                                   keys_sorted_.data(), order_.data(),
                                                   order_sorted_.data(), static_cast<int>(n), 0,
                                                   bits));
        start_.zero();
        end_.zero();
        bounds<<<blocks(n), kBlock>>>(n, keys_sorted_.data(), start_.data(), end_.data());
        MDAPY_LAUNCHED();
        arrange_atoms<Real><<<blocks(n), kBlock>>>(n, x, dbox, grid, order_sorted_.data(),
                                                   local_.data(), frac_.data(), cell_.data());
        MDAPY_LAUNCHED();
        Grid<Real> g;
        for (int k = 0; k < 3; ++k) {
            g.n[k] = cells[k];
            g.pbc[k] = box.pbc[k] ? 1 : 0;
            for (int c = 0; c < 3; ++c) {
                g.step[3 * k + c] = static_cast<Real>(box.h[3 * k + c] / cells[k]);
            }
        }
        g.start = start_.data();
        g.end = end_.data();
        g.local = local_.data();
        g.frac = frac_.data();
        g.cell = cell_.data();
        for (int k = 0; k < 3; ++k) g.thick[k] = static_cast<Real>(thick_[k]);
        g.orthogonal = dbox.orthogonal;
        return g;
    }

    // The thickness of the box along vector k, and the place among the atoms of
    // each sorted one.
    double thickness(int k) const { return thick_[k]; }
    const int* order() const { return order_sorted_.data(); }

private:
    double thick_[3] = {1.0, 1.0, 1.0};
    Buffer<int> keys_, keys_sorted_, order_, order_sorted_, start_, end_;
    Buffer<unsigned char> sort_scratch_;
    Buffer<Real4<Real>> local_, frac_;
    Buffer<int4> cell_;
};

}  // namespace

}  // namespace mdapy::cuda
