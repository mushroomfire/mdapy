// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The steps of analysis/diffraction_contrast.cpp as kernels: the atoms of a slab on
// the grids of the differences of the beams, a tile of a grid a block, summed in
// fixed point; these to the parts of M, along x, along y with the factors, and back;
// then the waves to the points, times i M there, and back within the discs, twice.

#include "cuda/diffraction_contrast.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "cuda/device.cuh"
#include "cuda/fft_passes.cuh"
#include "cuda/line_kernels.cuh"

namespace mdapy::cuda {

namespace {

using analysis::BeamSample;
using analysis::kMostBeams;

// Points of a tile of the grid at least along each axis.
constexpr int kTile = 16;

struct TileArgs {
    int nx, ny, width, stripes, across, differences;
    int room_x, room_y;  // points that the atoms of a tile reach, at most
    double beta, scale;
};

__device__ __forceinline__ float shape(float z, float beta) {
    return expf(beta * (sqrtf(fmaxf(0.0f, 1.0f - z * z)) - 1.0f));
}
__device__ __forceinline__ double shape(double z, double beta) {
    return exp(beta * (sqrt(fmax(0.0, 1.0 - z * z)) - 1.0));
}

// The atoms of a tile of a slab, those of an element, each times the wave of a
// difference at its place, onto the grid of both.
template <class R>
__global__ void tile_kernel(const TileArgs a, const long long* __restrict__ offsets,
                            const double* __restrict__ places, const int* __restrict__ kinds,
                            const int* __restrict__ steps, Pair<R>* grids) {
    extern __shared__ double aligned_shared[];
    Pair<R>* mine = reinterpret_cast<Pair<R>*>(aligned_shared);
    const int tiles = a.stripes * a.across, tile = blockIdx.x % tiles;
    const int array = blockIdx.x / tiles, element = array / a.differences;
    const int d = array - element * a.differences;
    const long long begin = offsets[tile], end = offsets[tile + 1];
    if (begin == end) return;
    // the first points of the tile
    const int row = tile / a.across, column = tile - row * a.across;
    const int y0 = static_cast<int>((static_cast<long long>(row) * a.ny + a.stripes - 1) / a.stripes);
    const int x0 = static_cast<int>((static_cast<long long>(column) * a.nx + a.across - 1) / a.across);
    const int room = a.room_x * a.room_y;
    for (int i = threadIdx.x; i < room; i += blockDim.x) mine[i].x = mine[i].y = 0;
    MDAPY_SYNC_BLOCK();
    const double half = 0.5 * a.width;
    const R over_half = static_cast<R>(1.0 / half), beta = static_cast<R>(a.beta);
    for (long long w = threadIdx.x; w < (end - begin) * a.width; w += blockDim.x) {
        const long long atom = begin + w / a.width;
        if (kinds[atom] != element) continue;
        const int j = static_cast<int>(w % a.width);
        const double x = places[2 * atom], y = places[2 * atom + 1];
        const double turns = steps[2 * d] * (x / a.nx) + steps[2 * d + 1] * (y / a.ny);
        R re, im;
        turn(static_cast<R>(-kTwoPi * (turns - rint(turns))), re, im);
        const double px = analysis::first_point(x, a.width), py = analysis::first_point(y, a.width);
        const R f = shape(static_cast<R>(py + j - y) * over_half, beta);
        const R first = static_cast<R>(px - x);
        Pair<R>* line = mine + (analysis::wrapped(py, a.ny) - y0 + j) * a.room_x + analysis::wrapped(px, a.nx) - x0;
        for (int i = 0; i < a.width; ++i) {
            const double value = a.scale * f * shape((first + i) * over_half, beta);
            add_to(&line[i].x, value * re);
            add_to(&line[i].y, value * im);
        }
    }
    MDAPY_SYNC_BLOCK();
    Pair<R>* grid = grids + static_cast<long long>(array) * a.nx * a.ny;
    for (int i = threadIdx.x; i < room; i += blockDim.x) {
        const Pair<R> v = mine[i];
        if (v.x == 0 && v.y == 0) continue;
        const int y = (y0 + i / a.room_x) % a.ny, x = (x0 + i % a.room_x) % a.nx;
        Pair<R>* to = grid + static_cast<long long>(y) * a.nx + x;
        atomicAdd(&to->x, v.x);
        atomicAdd(&to->y, v.y);
    }
}

// The grids along x, to the waves of the fields.
template <class R>
__global__ void grids_kernel(const LineArgs l, const int rows, const int reach, const R over_scale,
                             const Cx<R>* __restrict__ roots, const int* __restrict__ places,
                             const Pair<R>* __restrict__ grids, Cx<R>* __restrict__ out) {
    Cx<R>* shared = shared_memory<R>();
    const Rows b(l, rows);
    const Pair<R>* from = grids + b.first * l.n;
    load_rows(shared, l, b, [&](unsigned c, int j) {
        const Pair<R> v = from[c * static_cast<unsigned>(l.n) + j];
        return Cx<R>{over_scale * number(v.x), over_scale * number(v.y)};
    });
    run_passes<R, -1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    const int kept = 2 * reach + 1;
    Cx<R>* to = out + b.first * kept;
    each_of_rows(l, b, [&](unsigned c, int f) {
        const int h = column_of(f, l.n, reach);
        if (h >= 0) to[c * kept + h] = shared[c * b.sc + places[f]];
    });
}

struct FieldArgs {
    int differences, elements, reach_x, reach_y;
};

// Along y, times the factors, the sum over the elements, and back: a field an array.
template <class R>
__global__ void fields_kernel(const LineArgs l, const FieldArgs a, const Cx<R>* __restrict__ roots,
                              const int* __restrict__ places, const Cx<R>* __restrict__ factors,
                              const Cx<R>* __restrict__ atoms, Cx<R>* __restrict__ out) {
    Cx<R>* shared = shared_memory<R>();
    const int kept = 2 * a.reach_x + 1, rows = 2 * a.reach_y + 1;
    const Columns b(l, kept);
    const int field = static_cast<int>(b.array);
    const int d = field < a.differences ? field : field - a.differences + 1;
    Cx<R>* sum = shared + (static_cast<std::size_t>(l.n | 1) << l.log_c);
    each_of_columns(l, b, [&](unsigned c, int j) { sum[(static_cast<unsigned>(j) << l.log_c) + c] = none<R>(); });
    for (int e = 0; e < a.elements; ++e) {
        const Cx<R>* from = atoms + (static_cast<long long>(e) * a.differences + d) * l.n * kept + b.first;
        const Cx<R>* factor = factors + (static_cast<long long>(field) * a.elements + e) * rows * kept + b.first;
        MDAPY_SYNC_BLOCK();
        load_columns(shared, l, b, [&](unsigned c, int j) { return from[static_cast<long long>(j) * kept + c]; });
        run_passes<R, -1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
        each_of_columns(l, b, [&](unsigned c, int f) {
            const int row = column_of(f, l.n, a.reach_y);
            if (row < 0) return;
            const unsigned at = (static_cast<unsigned>(places[f]) << l.log_c) + c;
            sum[at] = add(sum[at], mul(shared[at], factor[static_cast<long long>(row) * kept + c]));
        });
    }
    undo_passes<R, 1, true>(sum, b.shape(l), l.pass, l.passes, roots, b.valid);
    Cx<R>* to = out + b.array * (static_cast<long long>(l.n) * kept) + b.first;
    each_of_columns(l, b, [&](unsigned c, int j) {
        to[static_cast<long long>(j) * kept + c] = sum[(static_cast<unsigned>(j) << l.log_c) + c];
    });
}

// Rows of kept waves to the points along x (Sign 1), or back (Sign -1).
template <class R, int Sign>
__global__ void rows_kernel(const LineArgs l, const int rows, const int reach, const Cx<R>* __restrict__ roots,
                            const int* __restrict__ places, const Cx<R>* __restrict__ in, Cx<R>* __restrict__ out) {
    Cx<R>* shared = shared_memory<R>();
    const Rows b(l, rows);
    const int kept = 2 * reach + 1;
    const Cx<R>* from = in + b.first * (Sign > 0 ? kept : l.n);
    load_rows(shared, l, b, [&](unsigned c, int j) {
        if (Sign < 0) return from[c * static_cast<unsigned>(l.n) + j];
        const int h = column_of(j, l.n, reach);
        return h < 0 ? none<R>() : from[c * static_cast<unsigned>(kept) + h];
    });
    run_passes<R, Sign, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    Cx<R>* to = out + b.first * (Sign > 0 ? l.n : kept);
    each_of_rows(l, b, [&](unsigned c, int x) {
        const Cx<R> value = shared[c * b.sc + places[x]];
        if (Sign > 0) {
            to[c * static_cast<unsigned>(l.n) + x] = value;
        } else {
            const int h = column_of(x, l.n, reach);
            if (h >= 0) to[c * static_cast<unsigned>(kept) + h] = value;
        }
    });
}

struct WaveArgs {
    int reach_x, reach_y;
};

// The spectra of the beams to the points along y.
template <class R>
__global__ void enter_kernel(const LineArgs l, const WaveArgs a, const Cx<R>* __restrict__ roots,
                             const int* __restrict__ places, const Cx<R>* __restrict__ spectra,
                             Cx<R>* __restrict__ out) {
    Cx<R>* shared = shared_memory<R>();
    const int kept = 2 * a.reach_x + 1, rows = 2 * a.reach_y + 1;
    const Columns b(l, kept);
    const Cx<R>* from = spectra + b.array * (static_cast<long long>(rows) * kept) + b.first;
    load_columns(shared, l, b, [&](unsigned c, int j) {
        const int row = column_of(j, l.n, a.reach_y);
        return row < 0 ? none<R>() : from[static_cast<long long>(row) * kept + c];
    });
    run_passes<R, 1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    Cx<R>* to = out + b.array * (static_cast<long long>(l.n) * kept) + b.first;
    each_of_columns(l, b, [&](unsigned c, int j) {
        to[static_cast<long long>(j) * kept + c] = shared[(static_cast<unsigned>(places[j]) << l.log_c) + c];
    });
}

// The waves along y within the discs, over the points of the grid, added to the
// spectra; on: and back to the points along y.
template <class R>
__global__ void leave_kernel(const LineArgs l, const WaveArgs a, const bool on, const R over,
                             const Cx<R>* __restrict__ roots, const int* __restrict__ places,
                             const int* __restrict__ limits, Cx<R>* __restrict__ waves, Cx<R>* __restrict__ spectra) {
    Cx<R>* shared = shared_memory<R>();
    const int kept = 2 * a.reach_x + 1, rows = 2 * a.reach_y + 1;
    const Columns b(l, kept);
    Cx<R>* at = waves + b.array * (static_cast<long long>(l.n) * kept) + b.first;
    load_columns(shared, l, b, [&](unsigned c, int j) { return at[static_cast<long long>(j) * kept + c]; });
    run_passes<R, -1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    Cx<R>* to = spectra + b.array * (static_cast<long long>(rows) * kept) + b.first;
    each_of_columns(l, b, [&](unsigned c, int f) {
        const int row = column_of(f, l.n, a.reach_y), k = f <= l.n - f ? f : l.n - f;
        const int column = b.first + static_cast<int>(c);
        Cx<R>& value = shared[(static_cast<unsigned>(places[f]) << l.log_c) + c];
        if (row < 0 || k > limits[column <= a.reach_x ? column : kept - column]) {
            value = none<R>();
            return;
        }
        value = scaled(over, value);
        Cx<R>& sum = to[static_cast<long long>(row) * kept + c];
        sum = add(sum, value);
    });
    if (!on) return;
    undo_passes<R, 1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    each_of_columns(l, b, [&](unsigned c, int j) {
        at[static_cast<long long>(j) * kept + c] = shared[(static_cast<unsigned>(j) << l.log_c) + c];
    });
}

// At each point the waves of the beams times i M; or, first false, the sum of
// (i M)^(k - 1) / k! of them from k = 2 on.
template <class R, int Most>
__global__ void product_kernel(const long long points, const int beams, const bool first, const int split,
                               const R smallest, const int* __restrict__ pairs, const R* __restrict__ shares,
                               const Cx<R>* __restrict__ fields, Cx<R>* waves) {
    const long long at = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (at >= points) return;
    Cx<R> in[Most], out[Most], sum[Most];
    for (int b = 0; b < beams; ++b) {
        in[b] = waves[b * points + at];
        sum[b] = none<R>();
    }
    R most = 0, left = 1;
    for (int k = first ? 1 : 2;; ++k) {
        R largest = 0;
        for (int a = 0; a < beams; ++a) {
            Cx<R> v = none<R>();
            R size = 0;
            for (int b = 0; b < beams; ++b) {
                const int pair = pairs[a * beams + b];
                int f = (pair < 0 ? -pair : pair) - 1;
                // of the opposite difference: the conjugate, with absorption that of
                // another field
                if (pair < 0) f += split;
                const Cx<R> m = scaled(shares[a] * shares[b], fields[f * points + at]);
                const R im = pair < 0 ? -m.y : m.y;
                v.x -= m.x * in[b].y + im * in[b].x;
                v.y += m.x * in[b].x - im * in[b].y;
                size += fabs(m.x) + fabs(m.y);
            }
            out[a] = v;
            largest = fmax(largest, size);
        }
        const R over = static_cast<R>(1) / static_cast<R>(k);
        for (int b = 0; b < beams; ++b) {
            in[b] = scaled(over, out[b]);
            sum[b] = add(sum[b], in[b]);
        }
        if (first) break;
        most = largest;
        left *= most * over;
        if (!(left > smallest)) break;
    }
    for (int b = 0; b < beams; ++b) waves[b * points + at] = sum[b];
}

// The beams on by half a slab.
template <class R>
__global__ void half_kernel(const long long waves, const Cx<R>* __restrict__ halves, Cx<R>* spectra) {
    const long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (i < waves) spectra[i] = mul(spectra[i], halves[i]);
}

template <class R>
__global__ void factors_kernel(const BeamSample s, Cx<R>* __restrict__ factors) {
    const long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    const long long wide = 2 * s.field_x + 1, high = 2 * s.field_y + 1;
    if (i >= analysis::field_count(s) * static_cast<long long>(s.elements) * wide * high) return;
    const int kind = static_cast<int>(i / (wide * high)), row = static_cast<int>(i / wide % high);
    double re, im;
    analysis::field_factor(s, kind / s.elements, kind % s.elements, wave_of(static_cast<int>(i % wide), s.field_x),
                           wave_of(row, s.field_y), re, im);
    factors[i] = {static_cast<R>(re), static_cast<R>(im)};
}

template <class R>
__global__ void halves_kernel(const BeamSample s, Cx<R>* __restrict__ halves) {
    const long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    const long long wide = 2 * s.reach_x + 1, high = 2 * s.reach_y + 1;
    if (i >= s.beams * wide * high) return;
    const int h = wave_of(static_cast<int>(i % wide), s.reach_x), k = wave_of(static_cast<int>(i / wide % high), s.reach_y);
    halves[i] = none<R>();
    if ((k < 0 ? -k : k) > s.limits[h < 0 ? -h : h]) return;
    double re, im;
    turn(analysis::half_slab_phase(s, static_cast<int>(i / (wide * high)), h, k), re, im);
    halves[i] = {static_cast<R>(re), static_cast<R>(im)};
}

}  // namespace

template <class Real>
struct FewBeams<Real>::State {
    using Complex = Cx<Real>;

    BeamSample sample;  // on the processor: the atoms and the numbers alone
    int fields;
    std::size_t most;
    analysis::AtomOrder order;
    TileArgs tile;
    Buffer<int> limits, steps, pairs, kinds;
    Buffer<Real> shares;
    Buffer<Complex> factors, halves, psi;
    Plan<Real> line_x, line_y;
    Buffer<long long> offsets;
    Buffer<double> places;
    std::vector<double> host_places;
    std::vector<int> host_kinds;
    std::vector<long long> host_offsets;
    Buffer<Pair<Real>> grids;
    Buffer<Complex> atoms, half, field, mixed, waves;

    explicit State(const BeamSample& s)
        : sample(s), fields(analysis::field_count(s)), most(most_shared()),
          order(analysis::atom_order(s, std::max(1, s.ny / std::max(kTile, s.width)),
                                     std::max(1, s.nx / std::max(kTile, s.width)), Control{})),
          line_x(s.nx), line_y(s.ny) {
        if (!line_x.fits(1, most) || !line_y.fits(2, most)) {
            throw std::invalid_argument(
                "the lines of the grid are too long for the memory of a block of this GPU: compute "
                "a narrower sample, in mixed precision, or on the processor");
        }
        limits.upload(s.limits, count(s.reach_x + 1));
        steps.upload(s.steps, 2 * count(s.differences));
        pairs.upload(s.pairs, count(s.beams) * count(s.beams));
        const std::vector<Real> parts(s.shares, s.shares + s.beams);
        shares.upload(parts.data(), parts.size());
        // the tables, and what the kernels make of them
        Buffer<int> field_limits, wave_of_beam;
        Buffer<double> unspread_x, unspread_y, along, phases, absorption;
        field_limits.upload(s.field_limits, count(s.field_x + 1));
        wave_of_beam.upload(s.waves, 2 * count(s.beams));
        unspread_x.upload(s.unspread_x, count(s.field_x + 1));
        unspread_y.upload(s.unspread_y, count(s.field_y + 1));
        along.upload(s.along, count(s.differences));
        const std::size_t table = count(s.elements) * count(s.radii);
        phases.upload(s.phases, table);
        if (s.absorption != nullptr) absorption.upload(s.absorption, table);
        BeamSample there = s;
        there.limits = limits.data();
        there.field_limits = field_limits.data();
        there.unspread_x = unspread_x.data();
        there.unspread_y = unspread_y.data();
        there.waves = wave_of_beam.data();
        there.steps = steps.data();
        there.along = along.data();
        there.phases = phases.data();
        there.absorption = s.absorption != nullptr ? absorption.data() : nullptr;
        factors.resize(count(fields) * count(s.elements) * count(2 * s.field_x + 1) * count(2 * s.field_y + 1));
        factors_kernel<Real><<<blocks(static_cast<std::int64_t>(factors.size())), kBlock>>>(there, factors.data());
        MDAPY_LAUNCHED();
        halves.resize(count(s.beams) * count(2 * s.reach_x + 1) * count(2 * s.reach_y + 1));
        halves_kernel<Real><<<blocks(static_cast<std::int64_t>(halves.size())), kBlock>>>(there, halves.data());
        MDAPY_LAUNCHED();
        wait();
        tile.nx = s.nx;
        tile.ny = s.ny;
        tile.width = s.width;
        tile.stripes = order.stripes;
        tile.across = order.across;
        tile.differences = s.differences;
        tile.room_x = (s.nx + order.across - 1) / order.across + s.width - 1;
        tile.room_y = (s.ny + order.stripes - 1) / order.stripes + s.width - 1;
        tile.beta = s.beta;
        // the atoms that reach a point lie in at most four tiles
        std::int64_t crowd = 1;
        for (std::size_t t = 0; t + 1 < order.offsets.size(); ++t) {
            crowd = std::max(crowd, order.offsets[t + 1] - order.offsets[t]);
        }
        const int bits = sizeof(Real) == 4 ? 30 : 62;
        tile.scale = std::ldexp(1.0, bits - static_cast<int>(std::ceil(std::log2(4.0 * static_cast<double>(crowd)))));
        start();
    }

    static std::size_t count(int n) { return static_cast<std::size_t>(n); }

    void start() {
        psi.resize(halves.size());
        psi.zero();
        const Complex one = {static_cast<Real>(1), static_cast<Real>(0)};
        MDAPY_CUDA(cudaMemcpy(psi.data(), &one, sizeof(Complex), cudaMemcpyHostToDevice));
    }

    // The atoms of slabs in their order, on the device.
    void load(int first, int slabs) {
        const std::int64_t tiles = static_cast<std::int64_t>(order.stripes) * order.across;
        const std::int64_t begin = order.offsets[static_cast<std::size_t>(first * tiles)];
        const std::int64_t end = order.offsets[static_cast<std::size_t>((first + slabs) * tiles)];
        host_offsets.resize(static_cast<std::size_t>(slabs * tiles + 1));
        for (std::size_t t = 0; t < host_offsets.size(); ++t) {
            host_offsets[t] = order.offsets[static_cast<std::size_t>(first * tiles) + t] - begin;
        }
        host_places.resize(2 * static_cast<std::size_t>(end - begin));
        host_kinds.resize(static_cast<std::size_t>(end - begin));
        parallel_for(end - begin, 4096, [&](std::int64_t from, std::int64_t to) {
            for (std::int64_t i = from; i < to; ++i) {
                const std::size_t at = static_cast<std::size_t>(i);
                const std::size_t atom = order.atoms[static_cast<std::size_t>(begin) + at];
                const analysis::PlacedAtom a = analysis::placed(sample, sample.positions + 3 * atom);
                host_places[2 * at] = a.x;
                host_places[2 * at + 1] = a.y;
                host_kinds[at] = sample.kinds[atom];
            }
        });
        offsets.upload(host_offsets.data(), host_offsets.size());
        places.upload(host_places.data(), host_places.size());
        kinds.upload(host_kinds.data(), host_kinds.size());
    }

    // The parts of M at the points, of a slab of those loaded.
    void make_fields(int slab) {
        const int nx = sample.nx, ny = sample.ny, arrays = sample.elements * sample.differences;
        const std::size_t plane = count(nx) * count(ny), wide = count(2 * sample.field_x + 1);
        const int tiles = order.stripes * order.across;
        grids.resize(count(arrays) * plane);
        grids.zero();
        const std::size_t room = count(tile.room_x) * count(tile.room_y) * sizeof(Pair<Real>);
        allow(tile_kernel<Real>, room);
        tile_kernel<Real><<<static_cast<unsigned>(tiles) * static_cast<unsigned>(arrays), kBlock, room>>>(
            tile, offsets.data() + static_cast<std::ptrdiff_t>(slab) * tiles, places.data(), kinds.data(),
            steps.data(), grids.data());
        MDAPY_LAUNCHED();
        Launch launch;
        LineArgs l = line_x.lines(false, 1, arrays, ny, most, launch);
        atoms.resize(count(arrays) * count(ny) * wide);
        run(grids_kernel<Real>, launch, l, ny, sample.field_x, static_cast<Real>(1.0 / tile.scale),
            line_x.roots.data(), line_x.places.data(), grids.data(), atoms.data());
        half.resize(count(fields) * count(ny) * wide);
        const FieldArgs a{sample.differences, sample.elements, sample.field_x, sample.field_y};
        l = line_y.lines(true, 2, fields, static_cast<long long>(wide), most, launch);
        run(fields_kernel<Real>, launch, l, a, line_y.roots.data(), line_y.places.data(), factors.data(),
            atoms.data(), half.data());
        field.resize(count(fields) * plane);
        l = line_x.lines(false, 1, fields, ny, most, launch);
        run(rows_kernel<Real, 1>, launch, l, ny, sample.field_x, line_x.roots.data(), line_x.places.data(),
            half.data(), field.data());
    }

    void multiply(bool first) {
        const int beams = sample.beams, ny = sample.ny;
        const long long points = static_cast<long long>(sample.nx) * ny;
        Launch launch;
        const LineArgs l = line_x.lines(false, 1, beams, ny, most, launch);
        waves.resize(count(beams) * static_cast<std::size_t>(points));
        run(rows_kernel<Real, 1>, launch, l, ny, sample.reach_x, line_x.roots.data(), line_x.places.data(),
            mixed.data(), waves.data());
        const int split = fields > sample.differences ? sample.differences - 1 : 0;
        const Real smallest = static_cast<Real>(sizeof(Real) == 4 ? 1e-8 : 1e-17);
        const auto launched = [&](auto kernel) {
            kernel<<<blocks(points), kBlock>>>(points, beams, first, split, smallest, pairs.data(), shares.data(),
                                               field.data(), waves.data());
            MDAPY_LAUNCHED();
        };
        if (beams <= 4) {
            launched(product_kernel<Real, 4>);
        } else if (beams <= 12) {
            launched(product_kernel<Real, 12>);
        } else {
            launched(product_kernel<Real, kMostBeams>);
        }
        run(rows_kernel<Real, -1>, launch, l, ny, sample.reach_x, line_x.roots.data(), line_x.places.data(),
            waves.data(), mixed.data());
    }

    void onward() {
        half_kernel<Real><<<blocks(static_cast<std::int64_t>(psi.size())), kBlock>>>(
            static_cast<long long>(psi.size()), halves.data(), psi.data());
        MDAPY_LAUNCHED();
    }

    void advance(int first, int slabs) {
        if (first < 0 || slabs < 0 || first + slabs > sample.slabs) {
            throw std::invalid_argument("diffraction contrast: no such slabs");
        }
        load(first, slabs);
        const std::size_t tiles = count(order.stripes) * count(order.across);
        const int beams = sample.beams, kept = 2 * sample.reach_x + 1;
        const WaveArgs a{sample.reach_x, sample.reach_y};
        mixed.resize(count(beams) * count(sample.ny) * count(kept));
        Launch launch;
        const LineArgs l = line_y.lines(true, 1, beams, kept, most, launch);
        const Real over = static_cast<Real>(1.0 / (static_cast<double>(sample.nx) * sample.ny));
        for (int slab = 0; slab < slabs; ++slab) {
            onward();
            if (host_offsets[count(slab + 1) * tiles] > host_offsets[count(slab) * tiles]) {
                make_fields(slab);
                run(enter_kernel<Real>, launch, l, a, line_y.roots.data(), line_y.places.data(), psi.data(),
                    mixed.data());
                for (const bool leading : {true, false}) {
                    multiply(leading);
                    run(leave_kernel<Real>, launch, l, a, leading, over, line_y.roots.data(), line_y.places.data(),
                        limits.data(), mixed.data(), psi.data());
                }
            }
            onward();
        }
        wait();
    }
};

template <class Real>
FewBeams<Real>::FewBeams(const BeamSample& sample) : state_(std::make_unique<State>(sample)) {}

template <class Real>
FewBeams<Real>::~FewBeams() = default;

template <class Real>
std::size_t FewBeams<Real>::beams() const {
    return static_cast<std::size_t>(state_->sample.beams);
}
template <class Real>
std::size_t FewBeams<Real>::rows() const {
    return static_cast<std::size_t>(2 * state_->sample.reach_y + 1);
}
template <class Real>
std::size_t FewBeams<Real>::columns() const {
    return static_cast<std::size_t>(2 * state_->sample.reach_x + 1);
}
template <class Real>
void FewBeams<Real>::start() {
    state_->start();
}
template <class Real>
void FewBeams<Real>::advance(int first, int count) {
    state_->advance(first, count);
}
template <class Real>
void FewBeams<Real>::spectra(std::complex<Real>* out) const {
    state_->psi.download(reinterpret_cast<Cx<Real>*>(out), state_->psi.size());
}

template class FewBeams<float>;
template class FewBeams<double>;

}  // namespace mdapy::cuda
