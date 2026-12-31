// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Every kernel but the spreading of the atoms takes the lines of a block, along x
// or along y, through shared memory: there they are transformed by the passes of
// decimation in frequency, which leave the components in the order of
// fft::places_of, multiplied where they lie, and transformed back by undoing the
// passes, which ends in the natural order. So a step of a wave from plane to
// plane reads and writes it twice, and no order is ever restored.

#include "cuda/multislice.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "cuda/device.cuh"
#include "cuda/fft_passes.cuh"

namespace mdapy::cuda {

namespace {

using namespace fft;

// bytes of shared memory that a block has without asking
#if defined(MDAPY_GPU_HIP)
constexpr std::size_t kShared = 64 * 1024;
#else
constexpr std::size_t kShared = 48 * 1024;
#endif
constexpr double kTwoPi = 6.28318530717958647692528676656;

// What the atoms are summed in: fixed point, the same in any order.
template <class R>
using Fixed = std::conditional_t<std::is_same_v<R, float>, int, unsigned long long>;
template <class R>
struct Pair {
    Fixed<R> x, y;
};

struct LineArgs {
    int n, passes, log_c;  // points of a line, lines of a block as a power of two
    unsigned inv_n;        // ceil(2^32 / n)
    Pass pass[kMaxPasses];
};

// The column of the kept waves 0, ..., reach, -reach, ..., -1 of a component f
// of a line of n, or -1.
__device__ __forceinline__ int column_of(int f, int n, int reach) {
    return f <= reach ? f : f >= n - reach ? f - n + 2 * reach + 1 : -1;
}
__device__ __forceinline__ int wave_of(int column, int reach) {
    return column <= reach ? column : column - (2 * reach + 1);
}

// The lines of the block: neighbours along y of arrays of rows of a line each
// (contiguous in memory, and in shared memory an odd distance apart), or
// neighbouring columns (point j of line c at j C + c).
struct Rows {
    unsigned lines, valid, sc;
    long long first;  // row among all
    __device__ Rows(const LineArgs& a, long long rows) {
        lines = 1u << a.log_c;
        sc = static_cast<unsigned>(a.n) | 1u;
        const long long chunks = (rows + lines - 1) / lines, array = blockIdx.x / chunks;
        const long long row = (blockIdx.x - array * chunks) * lines;
        first = array * rows + row;
        valid = static_cast<unsigned>(rows - row < lines ? rows - row : lines);
    }
    __device__ Lines shape(const LineArgs& a) const {
        return {static_cast<unsigned>(a.n), lines, static_cast<unsigned>(a.log_c), 0u, 1u, sc};
    }
};
struct Columns {
    unsigned lines, valid;
    int first;        // column
    long long array;  // of the arrays one after the other
    __device__ Columns(const LineArgs& a, int columns) {
        lines = 1u << a.log_c;
        const int chunks = static_cast<int>((columns + lines - 1) / lines);
        array = blockIdx.x / chunks;
        first = static_cast<int>((blockIdx.x - array * chunks) * lines);
        valid = static_cast<unsigned>(columns - first) < lines ? columns - first : lines;
    }
    __device__ Lines shape(const LineArgs& a) const {
        return {static_cast<unsigned>(a.n), lines, static_cast<unsigned>(a.log_c), 0u, lines, 1u};
    }
};

template <class R>
__device__ __forceinline__ Cx<R>* shared_memory() {
    extern __shared__ double aligned_shared[];
    return reinterpret_cast<Cx<R>*>(aligned_shared);
}

// load(c, j), the point j of the line c of the block, into shared memory; kAhead
// loads of a thread are on their way at a time.
template <class R, class Load>
__device__ __forceinline__ void load_rows(Cx<R>* shared, const LineArgs& a, const Rows& b,
                                          Load load) {
    const unsigned n = static_cast<unsigned>(a.n), all = b.valid * n;
    for (unsigned e0 = threadIdx.x; e0 < all; e0 += kAhead * blockDim.x) {
        Ahead<R> value;
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const unsigned e = e0 + i * blockDim.x;
            if (e < all) {
                const unsigned c = __umulhi(e, a.inv_n);
                value.put(i, load(c, static_cast<int>(e - c * n)));
            }
        }
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const unsigned e = e0 + i * blockDim.x;
            if (e < all) {
                const unsigned c = __umulhi(e, a.inv_n);
                shared[c * b.sc + (e - c * n)] = value[i];
            }
        }
    }
}
template <class R, class Load>
__device__ __forceinline__ void load_columns(Cx<R>* shared, const LineArgs& a, const Columns& b,
                                             Load load) {
    const unsigned all = static_cast<unsigned>(a.n) << a.log_c, mask = b.lines - 1u;
    if ((threadIdx.x & mask) >= b.valid) return;
    for (unsigned e0 = threadIdx.x; e0 < all; e0 += kAhead * blockDim.x) {
        Ahead<R> value;
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const unsigned e = e0 + i * blockDim.x;
            if (e < all) value.put(i, load(e & mask, static_cast<int>(e >> a.log_c)));
        }
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const unsigned e = e0 + i * blockDim.x;
            if (e < all) shared[e] = value[i];
        }
    }
}

// body(c, j) for each point of each line, once among the threads.
template <class Body>
__device__ __forceinline__ void each_of_rows(const LineArgs& a, const Rows& b, Body body) {
    const unsigned n = static_cast<unsigned>(a.n);
    for (unsigned e = threadIdx.x; e < b.valid * n; e += blockDim.x) {
        const unsigned c = __umulhi(e, a.inv_n);
        body(c, static_cast<int>(e - c * n));
    }
}
template <class Body>
__device__ __forceinline__ void each_of_columns(const LineArgs& a, const Columns& b, Body body) {
    const unsigned mask = b.lines - 1u;
    if ((threadIdx.x & mask) >= b.valid) return;
    for (unsigned e = threadIdx.x; e < static_cast<unsigned>(a.n) << a.log_c; e += blockDim.x) {
        body(e & mask, static_cast<int>(e >> a.log_c));
    }
}

template <class R>
__device__ __forceinline__ Cx<R> none() {
    return {static_cast<R>(0), static_cast<R>(0)};
}
template <class R>
__device__ __forceinline__ Cx<R> scaled(R f, const Cx<R>& v) {
    return {f * v.x, f * v.y};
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

struct SpreadArgs {
    long long first, middle, last;  // atoms of the first plane, then of the second
    int nx, ny, width;              // of the grid
    double finer;                   // its points over those of the places
    double beta, scale;
};

// The atoms onto the grid: the row w % width of each.
template <class R>
__global__ void spread_kernel(const SpreadArgs a, const double* __restrict__ x,
                              const double* __restrict__ y, const double* __restrict__ weights,
                              Pair<R>* grid) {
    const long long w = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (w >= (a.last - a.first) * a.width) return;
    const long long atom = a.first + w / a.width;
    const int row = static_cast<int>(w % a.width);
    const double half = 0.5 * a.width;
    const auto shape = [&](double point, double at) {
        const R z = static_cast<R>((point - at) / half);
        const R beta = static_cast<R>(a.beta), one = 1;
        return exp(beta * (sqrt(fmax(static_cast<R>(0), one - z * z)) - one));
    };
    const auto wrap = [](double point, int n) {
        return static_cast<int>(point - n * floor(point / n)) % n;
    };
    const double ax = a.finer * x[atom], ay = a.finer * y[atom];
    const double py = ceil(ay - half) + row, px = ceil(ax - half);
    const double f = a.scale * weights[atom] * shape(py, ay);
    Pair<R>* line = grid + static_cast<long long>(wrap(py, a.ny)) * a.nx;
    int at = wrap(px, a.nx);
    for (int i = 0; i < a.width; ++i) {
        const double value = f * shape(px + i, ax);
        add_to(atom < a.middle ? &line[at].x : &line[at].y, value);
        if (++at == a.nx) at = 0;
    }
}

struct SliceArgs {
    int nx, ny, reach_x, reach_y, kept;  // kept = 2 reach_x + 1
    int fine_x;                          // the reach of the potentials along x
    int from, to;                        // the planes of the pair that a block makes
    int wide, high;                      // points of the sample, for waves in windows
};

// The largest waves of a part of the potentials, columns = 2 reach_x + 1.
struct PartArgs {
    int reach_x, reach_y, columns;
};

// The lines of the grid of the atoms along x to the waves of the part.
template <class R>
__global__ void atoms_kernel(const LineArgs l, const PartArgs p, const int rows, const R over_scale,
                             const Cx<R>* __restrict__ roots, const int* __restrict__ places,
                             const Pair<R>* __restrict__ grid, Cx<R>* __restrict__ out) {
    Cx<R>* shared = shared_memory<R>();
    const Rows b(l, rows);
    const Pair<R>* from = grid + b.first * l.n;
    load_rows(shared, l, b, [&](unsigned c, int j) {
        const Pair<R> v = from[c * static_cast<unsigned>(l.n) + j];
        return Cx<R>{over_scale * number(v.x), over_scale * number(v.y)};
    });
    run_passes<R, -1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    Cx<R>* to = out + b.first * p.columns;
    each_of_rows(l, b, [&](unsigned c, int f) {
        const int h = column_of(f, l.n, p.reach_x);
        if (h >= 0) to[c * p.columns + h] = shared[c * b.sc + places[f]];
    });
}

// The atoms of an element along y, times its factors, into the waves of the part or
// added to them.
template <class R>
__global__ void weigh_kernel(const LineArgs l, const PartArgs p, const bool add_up,
                             const Cx<R>* __restrict__ roots, const int* __restrict__ places,
                             const int* __restrict__ limits, const R* __restrict__ factors,
                             const Cx<R>* __restrict__ atoms, Cx<R>* __restrict__ out) {
    Cx<R>* shared = shared_memory<R>();
    const Columns b(l, p.columns);
    const Cx<R>* from = atoms + b.first;
    load_columns(shared, l, b, [&](unsigned c, int j) {
        return from[static_cast<long long>(j) * p.columns + c];
    });
    run_passes<R, -1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    each_of_columns(l, b, [&](unsigned c, int f) {
        const int row = column_of(f, l.n, p.reach_y);
        if (row < 0) return;
        const int k = f <= l.n - f ? f : l.n - f, column = b.first + static_cast<int>(c);
        const int h = column <= p.reach_x ? column : p.columns - column;
        Cx<R>& to = out[static_cast<long long>(row) * p.columns + column];
        Cx<R> value = none<R>();
        if (k <= limits[h]) {
            value = scaled(factors[static_cast<long long>(k) * (p.reach_x + 1) + h],
                           shared[(static_cast<unsigned>(places[f]) << l.log_c) + c]);
        }
        to = add_up ? add(to, value) : value;
    });
}

// The potential, back along y: the sum of the atoms of an element times its
// factors, of the waves of the other elements and of those of the slow part, of
// which any may be missing.
template <class R>
__global__ void potential_kernel(const LineArgs l, const PartArgs p, const PartArgs slow,
                                 const Cx<R>* __restrict__ roots, const int* __restrict__ places,
                                 const int* __restrict__ limits, const R* __restrict__ factors,
                                 const Cx<R>* __restrict__ atoms, const Cx<R>* __restrict__ others,
                                 const Cx<R>* __restrict__ slow_waves, Cx<R>* __restrict__ out) {
    Cx<R>* shared = shared_memory<R>();
    const Columns b(l, p.columns);
    if (atoms != nullptr) {
        const Cx<R>* from = atoms + b.first;
        load_columns(shared, l, b, [&](unsigned c, int j) {
            return from[static_cast<long long>(j) * p.columns + c];
        });
        run_passes<R, -1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    }
    each_of_columns(l, b, [&](unsigned c, int f) {
        const int k = f <= l.n - f ? f : l.n - f, column = b.first + static_cast<int>(c);
        const int h = column <= p.reach_x ? column : p.columns - column;
        Cx<R>& at = shared[(static_cast<unsigned>(places[f]) << l.log_c) + c];
        Cx<R> value = none<R>();
        if (k <= limits[h]) {
            if (atoms != nullptr) {
                value = scaled(factors[static_cast<long long>(k) * (p.reach_x + 1) + h], at);
            }
            if (others != nullptr) {
                const long long row = column_of(f, l.n, p.reach_y);
                value = add(value, others[row * p.columns + column]);
            }
            if (slow_waves != nullptr) {
                const long long row = column_of(f, l.n, slow.reach_y);
                const int across = column_of(column, p.columns, slow.reach_x);
                if (row >= 0 && across >= 0) {
                    value = add(value, slow_waves[row * slow.columns + across]);
                }
            }
        }
        at = value;
    });
    undo_passes<R, 1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    Cx<R>* to = out + b.first;
    each_of_columns(l, b, [&](unsigned c, int j) {
        to[static_cast<long long>(j) * p.columns + c] =
            shared[(static_cast<unsigned>(j) << l.log_c) + c];
    });
}

// exp(i phase) of the planes from, ..., to - 1 of the pair, whose phases are the
// real and the imaginary part of the potential, along x and back to the waves.
template <class R>
__global__ void phase_kernel(const LineArgs l, const SliceArgs s, const Cx<R>* __restrict__ roots,
                             const Cx<R>* __restrict__ potential, Cx<R>* __restrict__ out) {
    Cx<R>* shared = shared_memory<R>();
    const Rows b(l, 2LL * s.ny);
    const int columns = 2 * s.fine_x + 1;
    const Cx<R>* from = potential + b.first * columns;
    load_rows(shared, l, b, [&](unsigned c, int j) {
        const int h = column_of(j, l.n, s.fine_x);
        return h < 0 ? none<R>() : from[c * columns + h];
    });
    const Lines lines = b.shape(l);
    run_passes<R, 1, true>(shared, lines, l.pass, l.passes, roots, b.valid);
    Cx<R>* second = shared + static_cast<std::size_t>(b.sc) * b.lines;
    each_of_rows(l, b, [&](unsigned c, int j) {
        const Cx<R> phase = shared[c * b.sc + j];
        turn(s.from == 0 ? phase.x : phase.y, shared[c * b.sc + j].x, shared[c * b.sc + j].y);
        if (s.to - s.from == 2) turn(phase.y, second[c * b.sc + j].x, second[c * b.sc + j].y);
    });
    const long long size = 2LL * s.ny * s.kept;
    for (int p = s.from; p < s.to; ++p) {
        Cx<R>* at = p == s.from ? shared : second;
        undo_passes<R, -1, true>(at, lines, l.pass, l.passes, roots, b.valid);
        Cx<R>* to = out + p * size + b.first * s.kept;
        each_of_rows(l, b, [&](unsigned c, int f) {
            const int h = column_of(f, l.n, s.reach_x);
            if (h >= 0) to[c * s.kept + h] = at[c * b.sc + f];
        });
    }
}

// The waves of these along y within the disc, at every second point.
template <class R>
__global__ void cut_kernel(const LineArgs l, const SliceArgs s, const R scale,
                           const Cx<R>* __restrict__ roots, const int* __restrict__ places,
                           const int* __restrict__ limits, const Cx<R>* __restrict__ phases,
                           Cx<R>* __restrict__ out) {
    Cx<R>* shared = shared_memory<R>();
    const Columns b(l, s.kept);
    const Cx<R>* from = phases + b.array * (2LL * s.ny * s.kept) + b.first;
    load_columns(shared, l, b, [&](unsigned c, int j) {
        return from[static_cast<long long>(j) * s.kept + c];
    });
    run_passes<R, -1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    each_of_columns(l, b, [&](unsigned c, int f) {
        const int k = f <= l.n - f ? f : l.n - f;
        const int column = b.first + static_cast<int>(c);
        const int h = column <= s.reach_x ? column : s.kept - column;
        Cx<R>& value = shared[(static_cast<unsigned>(places[f]) << l.log_c) + c];
        value = k <= limits[h] ? scaled(scale, value) : none<R>();
    });
    undo_passes<R, 1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    Cx<R>* to = out + b.array * (static_cast<long long>(s.ny) * s.kept) + b.first;
    each_of_columns(l, b, [&](unsigned c, int j) {
        if (j % 2 == 0) {
            to[static_cast<long long>(j / 2) * s.kept + c] =
                shared[(static_cast<unsigned>(j) << l.log_c) + c];
        }
    });
}

// The phase shift of each wave of a part of the potentials by an atom of each kind
// from kind on.
template <class R>
__global__ void factors_kernel(const analysis::SliceSample s, const analysis::AtomPart part,
                               const int kind, R* __restrict__ factors) {
    const long long w = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    const long long columns = part.reach_x + 1, size = (part.reach_y + 1) * columns;
    if (w >= size) return;
    for (int e = 0; e < s.elements; ++e) {
        factors[e * size + w] =
            static_cast<R>(atom_phase(s, part, kind + e, static_cast<int>(w / columns),
                                      static_cast<int>(w % columns)));
    }
}

// The propagator of each wave of a grid from a plane to the next, over its ny.
template <class R>
__global__ void propagator_kernel(const analysis::SliceSample s, const SliceArgs g,
                                  Cx<R>* __restrict__ propagator) {
    const long long w = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (w >= static_cast<long long>(2 * g.reach_y + 1) * g.kept) return;
    const double kx = wave_of(static_cast<int>(w % g.kept), g.reach_x) / (s.lx * g.nx / g.wide);
    const double ky = wave_of(static_cast<int>(w / g.kept), g.reach_y) / (s.ly * g.ny / g.high);
    double re, im;
    turn(kTwoPi * s.step * analysis::along_beam(s.wavelength, s.tilt_x, s.tilt_y, kx, ky), re, im);
    propagator[w] = {static_cast<R>(re / g.ny), static_cast<R>(im / g.ny)};
}

// Lines of kept waves to the points along x.
template <class R>
__global__ void points_kernel(const LineArgs l, const SliceArgs s, const Cx<R>* __restrict__ roots,
                              const int* __restrict__ places, const Cx<R>* __restrict__ within,
                              Cx<R>* __restrict__ out) {
    Cx<R>* shared = shared_memory<R>();
    const Rows b(l, s.ny);
    const Cx<R>* from = within + b.first * s.kept;
    load_rows(shared, l, b, [&](unsigned c, int j) {
        const int h = column_of(j, l.n, s.reach_x);
        return h < 0 ? none<R>() : from[c * s.kept + h];
    });
    run_passes<R, 1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    Cx<R>* to = out + b.first * l.n;
    each_of_rows(l, b, [&](unsigned c, int x) {
        to[c * static_cast<unsigned>(l.n) + x] = shared[c * b.sc + places[x]];
    });
}

// The waves through a plane.
template <class R>
__global__ void through_kernel(const LineArgs l, const SliceArgs s, const R over_nx,
                               const Cx<R>* __restrict__ roots, const int* __restrict__ places,
                               const Cx<R>* __restrict__ transmission,
                               const int* __restrict__ corners, Cx<R>* waves) {
    Cx<R>* shared = shared_memory<R>();
    const Rows b(l, s.ny);
    Cx<R>* at = waves + b.first * s.kept;
    load_rows(shared, l, b, [&](unsigned c, int j) {
        const int h = column_of(j, l.n, s.reach_x);
        return h < 0 ? none<R>() : at[c * s.kept + h];
    });
    run_passes<R, 1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    // where the first line of the block and its first point lie on the sample
    const long long wave = b.first / s.ny;
    const unsigned left = static_cast<unsigned>(corners[2 * wave]), wide = static_cast<unsigned>(s.wide);
    const unsigned low = static_cast<unsigned>(corners[2 * wave + 1] + (b.first - wave * s.ny));
    const unsigned high = static_cast<unsigned>(s.high);
    const unsigned n = static_cast<unsigned>(l.n), all = b.valid * n;
    for (unsigned e0 = threadIdx.x; e0 < all; e0 += kAhead * blockDim.x) {
        Ahead<R> value;
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const unsigned e = e0 + i * blockDim.x;
            if (e < all) {
                const unsigned c = __umulhi(e, l.inv_n);
                const unsigned row = low + c, column = left + (e - c * n);
                value.put(i, transmission[static_cast<long long>(row < high ? row : row - high) * wide +
                                          (column < wide ? column : column - wide)]);
            }
        }
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const unsigned e = e0 + i * blockDim.x;
            if (e < all) {
                const unsigned c = __umulhi(e, l.inv_n);
                Cx<R>& wave = shared[c * b.sc + places[e - c * n]];
                wave = mul(wave, scaled(over_nx, value[i]));
            }
        }
    }
    undo_passes<R, -1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    each_of_rows(l, b, [&](unsigned c, int f) {
        const int h = column_of(f, l.n, s.reach_x);
        if (h >= 0) at[c * s.kept + h] = shared[c * b.sc + f];
    });
}

// The waves on to the next plane; without a propagator they stay, cut to the disc.
template <class R>
__global__ void onward_kernel(const LineArgs l, const SliceArgs s, const Cx<R>* __restrict__ roots,
                              const int* __restrict__ places, const int* __restrict__ limits,
                              const Cx<R>* __restrict__ propagator, Cx<R>* waves) {
    Cx<R>* shared = shared_memory<R>();
    const Columns b(l, s.kept);
    Cx<R>* at = waves + b.array * (static_cast<long long>(s.ny) * s.kept) + b.first;
    load_columns(shared, l, b, [&](unsigned c, int j) {
        return at[static_cast<long long>(j) * s.kept + c];
    });
    run_passes<R, -1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    each_of_columns(l, b, [&](unsigned c, int f) {
        const int k = f <= l.n - f ? f : l.n - f;
        const int column = b.first + static_cast<int>(c);
        const int h = column <= s.reach_x ? column : s.kept - column;
        Cx<R>& value = shared[(static_cast<unsigned>(places[f]) << l.log_c) + c];
        if (k <= limits[h]) {
            const long long row = column_of(f, l.n, s.reach_y);
            value = propagator != nullptr ? mul(value, propagator[row * s.kept + column])
                                          : scaled(static_cast<R>(1.0 / l.n), value);
        } else {
            value = none<R>();
        }
    });
    undo_passes<R, 1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    each_of_columns(l, b, [&](unsigned c, int j) {
        at[static_cast<long long>(j) * s.kept + c] =
            shared[(static_cast<unsigned>(j) << l.log_c) + c];
    });
}

// Probes of one spectrum at their places, along y.
template <class R>
__global__ void probes_kernel(const LineArgs l, const SliceArgs s, const Cx<R>* __restrict__ roots,
                              const int* __restrict__ places, const int* __restrict__ limits,
                              const double* __restrict__ at, const Cx<R>* __restrict__ spectrum,
                              Cx<R>* __restrict__ out) {
    Cx<R>* shared = shared_memory<R>();
    const Columns b(l, s.kept);
    const double x = at[2 * b.array] / s.nx, y = at[2 * b.array + 1] / s.ny;
    load_columns(shared, l, b, [&](unsigned c, int j) {
        const int row = column_of(j, l.n, s.reach_y), column = b.first + static_cast<int>(c);
        if (row < 0) return none<R>();
        const int h = wave_of(column, s.reach_x), k = wave_of(row, s.reach_y);
        if ((k < 0 ? -k : k) > limits[h < 0 ? -h : h]) return none<R>();
        const Cx<R> value = spectrum[static_cast<long long>(row) * s.kept + column];
        if (value.x == 0 && value.y == 0) return value;
        double re, im;
        turn(-kTwoPi * (h * x + k * y), re, im);
        return mul(value, Cx<R>{static_cast<R>(re), static_cast<R>(im)});
    });
    run_passes<R, 1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    Cx<R>* to = out + b.array * (static_cast<long long>(s.ny) * s.kept) + b.first;
    each_of_columns(l, b, [&](unsigned c, int j) {
        to[static_cast<long long>(j) * s.kept + c] =
            shared[(static_cast<unsigned>(places[j]) << l.log_c) + c];
    });
}

// The intensities of a wave of spectra times the weights of a detector: a block
// sums a part of them, kPart waves, and the parts are summed in order elsewhere.
constexpr int kPart = 4096;
template <class R>
__global__ void detect_kernel(const long long waves, const long long parts, const int detectors,
                              const double* __restrict__ weights,
                              const Cx<R>* __restrict__ spectra, double* __restrict__ sums) {
    const long long wave = blockIdx.x / parts, part = blockIdx.x - wave * parts;
    const Cx<R>* from = spectra + wave * waves;
    const long long first = part * kPart, last = first + kPart < waves ? first + kPart : waves;
    __shared__ double mine[kBlock];
    for (int d = 0; d < detectors; ++d) {
        double sum = 0.0;
        for (long long k = first + threadIdx.x; k < last; k += blockDim.x) {
            const double w = weights[d * waves + k];
            if (w != 0.0) {
                const double re = from[k].x, im = from[k].y;
                sum += w * (re * re + im * im);
            }
        }
        mine[threadIdx.x] = sum;
        for (unsigned reach = kBlock / 2; reach > 0; reach /= 2) {
            MDAPY_SYNC_BLOCK();
            if (threadIdx.x < reach) mine[threadIdx.x] += mine[threadIdx.x + reach];
        }
        if (threadIdx.x == 0) sums[(wave * parts + part) * detectors + d] = mine[0];
        MDAPY_SYNC_BLOCK();
    }
}

// The waves of the disc of spectra, side by side.
template <class R>
__global__ void keep_kernel(const long long count, const long long waves, const long long disc,
                            const int* __restrict__ places, const Cx<R>* __restrict__ spectra,
                            Cx<R>* __restrict__ out) {
    for (long long i = blockIdx.x * static_cast<long long>(kBlock) + threadIdx.x; i < count * disc;
         i += static_cast<long long>(gridDim.x) * kBlock) {
        const long long wave = i / disc, k = i - wave * disc;
        out[i] = spectra[wave * waves + places[k]];
    }
}

// The sums of the beams of a scan: the waves of the disc in groups of kGroup.
constexpr int kGroup = 16, kSummers = 128;
struct SumArgs {
    long long disc, first, waves;  // the disc, the first wave of these groups, of a spectrum
    int mx, my, nx, ny, detectors;
    long long points;              // of the scan
};

// Along x: a block does a group for a row of beams.
template <class R>
__global__ void beams_x_kernel(const SumArgs a, const int* __restrict__ beam_of,
                               const Cx<R>* __restrict__ amplitudes, const Cx<R>* __restrict__ turns,
                               const Cx<R>* __restrict__ matrix, Cx<R>* __restrict__ half) {
    Cx<R>* shared = shared_memory<R>();
    const int row = blockIdx.x % a.my;
    const long long group = blockIdx.x / a.my, first = a.first + group * kGroup;
    for (int e = threadIdx.x; e < a.mx * kGroup; e += kSummers) {
        const int g = e % kGroup, b = beam_of[row * a.mx + e / kGroup];
        shared[e] = b < 0 || first + g >= a.disc ? none<R>() : mul(matrix[b * a.disc + first + g], amplitudes[b]);
    }
    MDAPY_SYNC_BLOCK();
    Cx<R>* out = half + blockIdx.x * static_cast<long long>(a.nx) * kGroup;
    for (int e = threadIdx.x; e < a.nx * kGroup; e += kSummers) {
        const int g = e % kGroup, x = e / kGroup;
        Cx<R> sum = none<R>();
        for (int h = 0; h < a.mx; ++h) {
            const Cx<R> v = shared[h * kGroup + g], t = turns[x * a.mx + h];
            sum.x += v.x * t.x - v.y * t.y;
            sum.y += v.x * t.y + v.y * t.x;
        }
        out[e] = sum;
    }
}

// Then along y, and what the detectors count of the group: a block does a group
// for a column of the scan.
template <class R>
__global__ void beams_y_kernel(const SumArgs a, const int* __restrict__ places, const int* __restrict__ pixels,
                               const double* __restrict__ weights, const Cx<R>* __restrict__ turns,
                               const Cx<R>* __restrict__ half, double* __restrict__ parts,
                               float* __restrict__ patterns) {
    Cx<R>* shared = shared_memory<R>();
    const int x = blockIdx.x % a.nx;
    const long long group = blockIdx.x / a.nx, first = a.first + group * kGroup;
    for (int e = threadIdx.x; e < a.my * kGroup; e += kSummers) {
        shared[e] = half[((group * a.my + e / kGroup) * a.nx + x) * kGroup + e % kGroup];
    }
    MDAPY_SYNC_BLOCK();
    const int n = a.disc - first < kGroup ? static_cast<int>(a.disc - first) : kGroup;
    for (int y = threadIdx.x; y < a.ny; y += kSummers) {
        double square[kGroup];
        const long long at = static_cast<long long>(y) * a.nx + x;
        for (int g = 0; g < n; ++g) {
            Cx<R> sum = none<R>();
            for (int h = 0; h < a.my; ++h) {
                const Cx<R> v = shared[h * kGroup + g], t = turns[y * a.my + h];
                sum.x += v.x * t.x - v.y * t.y;
                sum.y += v.x * t.y + v.y * t.x;
            }
            const double re = sum.x, im = sum.y;
            square[g] = re * re + im * im;
            if (patterns != nullptr) {
                const int pixel = pixels[places[first + g]];
                if (pixel >= 0) patterns[pixel * a.points + at] = static_cast<float>(square[g]);
            }
        }
        for (int d = 0; d < a.detectors; ++d) {
            double sum = 0.0;
            for (int g = 0; g < n; ++g) sum += weights[d * a.waves + places[first + g]] * square[g];
            parts[(group * a.points + at) * a.detectors + d] = sum;
        }
    }
}

// The groups, in order, added to the signals.
__global__ void groups_kernel(const long long values, const long long groups, const double* __restrict__ parts,
                              double* __restrict__ signals) {
    const long long i = blockIdx.x * static_cast<long long>(kBlock) + threadIdx.x;
    if (i >= values) return;
    double sum = signals[i];
    for (long long g = 0; g < groups; ++g) sum += parts[g * values + i];
    signals[i] = sum;
}

// Spectra to the points along y (Sign 1), or back within the disc, over ny.
template <class R, int Sign>
__global__ void spectra_kernel(const LineArgs l, const SliceArgs s, const Cx<R>* __restrict__ roots,
                               const int* __restrict__ places, const int* __restrict__ limits,
                               const Cx<R>* __restrict__ in, Cx<R>* __restrict__ out) {
    Cx<R>* shared = shared_memory<R>();
    const Columns b(l, s.kept);
    const int rows = 2 * s.reach_y + 1;
    const long long points = static_cast<long long>(s.ny) * s.kept;
    const long long waves = static_cast<long long>(rows) * s.kept;
    const auto inside = [&](unsigned c, int row) {
        const int column = b.first + static_cast<int>(c), k = wave_of(row, s.reach_y);
        return (k < 0 ? -k : k) <= limits[column <= s.reach_x ? column : s.kept - column];
    };
    const Cx<R>* from = in + b.array * (Sign > 0 ? waves : points) + b.first;
    load_columns(shared, l, b, [&](unsigned c, int j) {
        const int row = Sign > 0 ? column_of(j, l.n, s.reach_y) : j;
        if (row < 0 || (Sign > 0 && !inside(c, row))) return none<R>();
        return from[static_cast<long long>(row) * s.kept + c];
    });
    run_passes<R, Sign, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    Cx<R>* to = out + b.array * (Sign > 0 ? points : waves) + b.first;
    const R over = static_cast<R>(1.0 / l.n);
    each_of_columns(l, b, [&](unsigned c, int j) {
        const Cx<R> value = shared[(static_cast<unsigned>(places[j]) << l.log_c) + c];
        const int row = Sign > 0 ? j : column_of(j, l.n, s.reach_y);
        if (row < 0) return;
        to[static_cast<long long>(row) * s.kept + c] =
            Sign > 0 ? value : inside(c, row) ? scaled(over, value) : none<R>();
    });
}

struct LensArgs {
    double lx, ly, wavelength, aperture;
    int terms;
    double weight, defocus, qx, qy;
};

// The waves of a spectrum through the lens, along y.
__global__ void lens_kernel(const LineArgs l, const SliceArgs s, const LensArgs a,
                            const Cx<double>* __restrict__ roots, const int* __restrict__ places,
                            const double* __restrict__ aberrations,
                            const Cx<double>* __restrict__ spectrum, Cx<double>* __restrict__ out) {
    using R = double;
    Cx<R>* shared = shared_memory<R>();
    const Columns b(l, s.kept);
    load_columns(shared, l, b, [&](unsigned c, int j) {
        const int row = column_of(j, l.n, s.reach_y), column = b.first + static_cast<int>(c);
        if (row < 0) return none<R>();
        const double kx = wave_of(column, s.reach_x) / a.lx + a.qx;
        const double ky = wave_of(row, s.reach_y) / a.ly + a.qy;
        if (sqrt(kx * kx + ky * ky) > a.aperture) return none<R>();
        const Cx<R> value = spectrum[static_cast<long long>(row) * s.kept + column];
        if (value.x == 0.0 && value.y == 0.0) return value;
        // as analysis::lens_phase
        const Cx<R> w = {a.wavelength * kx, a.wavelength * ky};
        const double w2 = w.x * w.x + w.y * w.y;
        double sum = 0.5 * a.defocus * w2;
        for (int t = 0; t < a.terms; ++t) {
            const double* term = aberrations + 4 * t;
            const int n = static_cast<int>(term[0]), m = static_cast<int>(term[1]);
            Cx<R> power = {1.0, 0.0};
            if (m > 0) {
                turn(-m * term[3], power.x, power.y);
                for (int i = 0; i < m; ++i) power = mul(power, w);
            }
            double part = term[2] / (n + 1) * power.x;
            for (int i = 0; i < (n + 1 - m) / 2; ++i) part *= w2;
            sum += part;
        }
        Cx<R> phase;
        turn(-kTwoPi / a.wavelength * sum, phase.x, phase.y);
        return mul(value, phase);
    });
    run_passes<R, 1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    Cx<R>* to = out + b.first;
    each_of_columns(l, b, [&](unsigned c, int y) {
        to[static_cast<long long>(y) * s.kept + c] =
            shared[(static_cast<unsigned>(places[y]) << l.log_c) + c];
    });
}

// The intensity of these, along x, times the weight, added to the image.
__global__ void intensity_kernel(const LineArgs l, const SliceArgs s, const double weight,
                                 const Cx<double>* __restrict__ roots,
                                 const int* __restrict__ places,
                                 const Cx<double>* __restrict__ in, double* __restrict__ image) {
    using R = double;
    Cx<R>* shared = shared_memory<R>();
    const Rows b(l, s.ny);
    const Cx<R>* from = in + b.first * s.kept;
    load_rows(shared, l, b, [&](unsigned c, int j) {
        const int h = column_of(j, l.n, s.reach_x);
        return h < 0 ? none<R>() : from[c * s.kept + h];
    });
    run_passes<R, 1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    double* to = image + b.first * l.n;
    each_of_rows(l, b, [&](unsigned c, int x) {
        const Cx<R> v = shared[c * b.sc + places[x]];
        to[c * static_cast<unsigned>(l.n) + x] += weight * (v.x * v.x + v.y * v.y);
    });
}

// The bytes of shared memory that a block of the device can have when it asks.
std::size_t most_shared() {
#if defined(MDAPY_GPU_HIP)
    return kShared;
#else
    int device = 0, bytes = 0;
    MDAPY_CUDA(cudaGetDevice(&device));
    MDAPY_CUDA(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    return std::max(static_cast<std::size_t>(bytes), kShared);
#endif
}

template <class Kernel>
void allow([[maybe_unused]] Kernel kernel, [[maybe_unused]] std::size_t bytes) {
#if !defined(MDAPY_GPU_HIP)
    if (bytes > kShared) {
        MDAPY_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(bytes)));
    }
#endif
}

// How a kernel is launched for lines of n points, arrays of them at a time.
struct Launch {
    unsigned blocks = 0, threads = 0;
    std::size_t shared = 0;
};

// The tables of lines of n points.
template <class R>
struct Plan {
    explicit Plan(int size) : n(size), passes(passes_of(size)) {
        const std::vector<Cx<R>> w = roots_of<R>(n);
        const std::vector<int> p = places_of(n);
        roots.upload(w.data(), w.size());
        places.upload(p.data(), p.size());
    }
    bool fits(int arrays, std::size_t most) const {
        return static_cast<std::size_t>(arrays) * static_cast<std::size_t>(n | 1) * sizeof(Cx<R>) <= most;
    }
    // The lines of a block, whether they are columns, and the launch of a kernel
    // over count arrays of width lines.
    LineArgs lines(bool columns, int arrays, long long count, long long width, std::size_t most,
                   Launch& launch) const {
        const std::size_t line =
            static_cast<std::size_t>(arrays) * static_cast<std::size_t>(n | 1) * sizeof(Cx<R>);
        LineArgs a{};
        a.n = n;
        a.passes = static_cast<int>(passes.size());
        a.inv_n = inverse_of(n);
        std::copy(passes.begin(), passes.end(), a.pass);
        // columns are read a few together, for the memory gives 32 bytes at least
        const int most_log = columns ? (sizeof(R) == 4 ? 4 : 3) : 3;
        const std::size_t wanted = columns ? 32 / sizeof(Cx<R>) : 1;
        while (a.log_c < most_log) {
            const std::size_t lines = std::size_t{2} << a.log_c;
            const std::size_t room = lines <= wanted ? most : kShared;
            if (lines * line > room) break;
            ++a.log_c;
        }
        const std::size_t c = std::size_t{1} << a.log_c;
        launch.shared = c * line;
        launch.threads = c * static_cast<std::size_t>(n) >= 2048 ? 256u : c * static_cast<std::size_t>(n) >= 512 ? 128u : 64u;
        launch.blocks = static_cast<unsigned>(count * ((width + static_cast<long long>(c) - 1) / static_cast<long long>(c)));
        return a;
    }

    int n;
    std::vector<Pass> passes;
    Buffer<Cx<R>> roots;
    Buffer<int> places;
};

// kernel(line, arguments...) by a launch.
template <class Kernel, class... Args>
void run(Kernel kernel, const Launch& launch, Args... arguments) {
    allow(kernel, launch.shared);
    kernel<<<launch.blocks, launch.threads, launch.shared>>>(arguments...);
    MDAPY_LAUNCHED();
}

void wait() { MDAPY_CUDA(cudaStreamSynchronize(nullptr)); }

}  // namespace

template <class Real>
struct Multislice<Real>::State {
    using Complex = Cx<Real>;

    // A part of the potentials.
    struct Part {
        PartArgs shape;
        Buffer<int> limits;
        Buffer<Real> factors;  // elements x (reach_y + 1) x (reach_x + 1)
        std::size_t size() const {
            return static_cast<std::size_t>(shape.reach_y + 1) * static_cast<std::size_t>(shape.reach_x + 1);
        }
    };

    int nx, ny, reach_x, reach_y, kept, planes, elements, width;
    SliceArgs wave;  // the grid of the waves
    double beta, scale;
    std::size_t most;
    std::vector<std::int64_t> offsets;
    Buffer<int> limits;
    Part slow, rest;
    Buffer<double> x, y, weights;
    Buffer<Complex> propagator;
    Plan<Real> line_x, line_y, fine_x, fine_y, wave_x, wave_y;
    Buffer<int> wave_limits, corners;
    int first = 0, loaded = 0;
    Buffer<Pair<Real>> grid;
    Buffer<Complex> atoms, slow_waves, others, potential, phases, within, transmissions;
    std::int64_t count = 0;
    Buffer<Complex> waves;
    mutable Buffer<Complex> passing;
    std::int64_t disc = 0, beams = 0, stops = 0;
    Buffer<int> disc_places;  // of the waves of the disc in a spectrum
    Buffer<Complex> matrix;   // (stops x beams x disc)

    explicit State(const analysis::SliceSample& s)
        : nx(s.nx), ny(s.ny), reach_x(s.reach_x), reach_y(s.reach_y), kept(2 * s.reach_x + 1),
          planes(s.planes), elements(s.elements), width(s.width), beta(s.beta), most(most_shared()),
          offsets(s.offsets, s.offsets + static_cast<std::ptrdiff_t>(s.planes) * 2 * s.elements + 1),
          line_x(s.nx), line_y(s.ny), fine_x(2 * s.nx), fine_y(2 * s.ny), wave_x(s.wave_nx),
          wave_y(s.wave_ny) {
        wave.nx = s.wave_nx;
        wave.ny = s.wave_ny;
        wave.reach_x = s.wave_reach_x;
        wave.reach_y = s.wave_reach_y;
        wave.kept = 2 * s.wave_reach_x + 1;
        wave.wide = nx;
        wave.high = ny;
        if (!fine_x.fits(1, most) || !fine_y.fits(1, most)) {
            throw std::invalid_argument(
                "the lines of the grid are too long for the memory of a block of this GPU: compute "
                "a narrower sample, or with a smaller k_max, in mixed precision, or on the processor");
        }
        limits.upload(s.limits, static_cast<std::size_t>(reach_x + 1));
        const std::size_t disc = static_cast<std::size_t>(2 * wave.reach_y + 1) * static_cast<std::size_t>(wave.kept);
        propagator.resize(disc);
        wave_limits.upload(s.wave_limits, static_cast<std::size_t>(wave.reach_x + 1));
        Buffer<double> phases, tables[4];
        phases.upload(s.phases, static_cast<std::size_t>(2 * elements) * static_cast<std::size_t>(s.radii));
        analysis::SliceSample there = s;
        there.phases = phases.data();
        const auto make = [&](Part& part, const analysis::AtomPart& a, int kind, Buffer<double>* table) {
            part.shape = {a.reach_x, a.reach_y, 2 * a.reach_x + 1};
            part.limits.upload(a.limits, static_cast<std::size_t>(a.reach_x + 1));
            table[0].upload(a.unspread_x, static_cast<std::size_t>(a.reach_x + 1));
            table[1].upload(a.unspread_y, static_cast<std::size_t>(a.reach_y + 1));
            part.factors.resize(static_cast<std::size_t>(elements) * part.size());
            const analysis::AtomPart on{a.reach_x, a.reach_y, part.limits.data(), table[0].data(), table[1].data()};
            factors_kernel<Real><<<blocks(static_cast<long long>(part.size())), kBlock>>>(there, on, kind,
                                                                                          part.factors.data());
            MDAPY_LAUNCHED();
        };
        make(slow, s.slow, 0, tables);
        make(rest, s.rest, elements, tables + 2);
        propagator_kernel<Real><<<blocks(static_cast<long long>(disc)), kBlock>>>(s, wave, propagator.data());
        MDAPY_LAUNCHED();
        wait();
        x.upload(s.x, static_cast<std::size_t>(s.atoms));
        y.upload(s.y, static_cast<std::size_t>(s.atoms));
        weights.upload(s.weights, static_cast<std::size_t>(s.atoms));
        // the sum at a point of the grid is at most the number of atoms in the
        // four cells of the width of the spreading around it
        std::vector<int> cells;
        std::vector<std::size_t> touched;
        const std::size_t across = static_cast<std::size_t>(2 * nx / width + 1);
        cells.assign(across * static_cast<std::size_t>(2 * ny / width + 1), 0);
        int crowd = 1;
        for (std::size_t b = 0; b + 1 < offsets.size(); ++b) {
            touched.clear();
            const int finer = grid_of(static_cast<int>(b % static_cast<std::size_t>(2 * elements)));
            for (std::int64_t i = offsets[b]; i < offsets[b + 1]; ++i) {
                const auto cell = [&](double at, int n) {
                    const double place = at - n * std::floor(at / n);
                    return static_cast<std::size_t>(std::min(place, n - 0.5) / width);
                };
                const std::size_t c = cell(0.5 * finer * s.y[i], finer * ny) * across + cell(0.5 * finer * s.x[i], finer * nx);
                crowd = std::max(crowd, ++cells[c]);
                touched.push_back(c);
            }
            for (const std::size_t c : touched) cells[c] = 0;
        }
        const int bits = sizeof(Real) == 4 ? 30 : 62;
        // eight, not four: a row of cells at the edge of the box may be narrower
        scale = std::ldexp(1.0, bits - static_cast<int>(std::ceil(std::log2(8.0 * crowd))));
    }

    // 1 for the kinds on the grid of the waves, 2 for those on the finer one.
    int grid_of(int kind) const { return kind < elements ? 1 : 2; }
    // Where the atoms of a kind of a plane begin.
    std::int64_t offset(int plane, int kind) const {
        return offsets[static_cast<std::size_t>(plane) * static_cast<std::size_t>(2 * elements) +
                       static_cast<std::size_t>(kind)];
    }
    bool empty(int plane) const { return offset(plane, 0) == offset(plane, 2 * elements); }
    SliceArgs slice() const {
        SliceArgs s{};
        s.nx = nx;
        s.ny = ny;
        s.reach_x = reach_x;
        s.reach_y = reach_y;
        s.kept = kept;
        s.fine_x = rest.shape.reach_x;
        return s;
    }

    // The spectra of the waves, into passing.
    void forward() const {
        passing.resize(static_cast<std::size_t>(count) * static_cast<std::size_t>(2 * wave.reach_y + 1) *
                       static_cast<std::size_t>(wave.kept));
        if (count == 0) return;
        Launch launch;
        const LineArgs l = wave_y.lines(true, 1, count, wave.kept, most, launch);
        run(spectra_kernel<Real, -1>, launch, l, wave, wave_y.roots.data(), wave_y.places.data(),
            wave_limits.data(), waves.data(), passing.data());
    }

    // The atoms of a kind of parts planes from plane on along x, into atoms; false
    // without any.
    bool along_x(int plane, int parts, int kind) {
        std::int64_t count = 0;
        for (int p = plane; p < plane + parts; ++p) count += offset(p, kind + 1) - offset(p, kind);
        if (count == 0) return false;
        const int finer = grid_of(kind);
        const Part& part = finer == 1 ? slow : rest;
        const Plan<Real>& lines = finer == 1 ? line_x : fine_x;
        SpreadArgs a{};
        a.nx = finer * nx;
        a.ny = finer * ny;
        a.width = width;
        a.finer = 0.5 * finer;
        a.beta = beta;
        a.scale = scale;
        grid.resize(static_cast<std::size_t>(a.nx) * static_cast<std::size_t>(a.ny));
        grid.zero();
        for (int p = 0; p < parts; ++p) {
            a.first = offset(plane + p, kind);
            a.last = offset(plane + p, kind + 1);
            a.middle = p == 0 ? a.last : a.first;
            if (a.last == a.first) continue;
            spread_kernel<Real>
                <<<blocks((a.last - a.first) * width), kBlock>>>(a, x.data(), y.data(), weights.data(), grid.data());
            MDAPY_LAUNCHED();
        }
        atoms.resize(static_cast<std::size_t>(a.ny) * static_cast<std::size_t>(part.shape.columns));
        Launch launch;
        const LineArgs l = lines.lines(false, 1, 1, a.ny, most, launch);
        run(atoms_kernel<Real>, launch, l, part.shape, a.ny, static_cast<Real>(1.0 / scale), lines.roots.data(),
            lines.places.data(), grid.data(), atoms.data());
        return true;
    }

    // The atoms of a kind to the waves of its part, added to those there already.
    void weigh(int kind, bool add_up, Buffer<Complex>& waves_of) {
        const Part& part = kind < elements ? slow : rest;
        const Plan<Real>& lines = kind < elements ? line_y : fine_y;
        waves_of.resize(static_cast<std::size_t>(2 * part.shape.reach_y + 1) *
                        static_cast<std::size_t>(part.shape.columns));
        Launch launch;
        const LineArgs l = lines.lines(true, 1, 1, part.shape.columns, most, launch);
        run(weigh_kernel<Real>, launch, l, part.shape, add_up, lines.roots.data(), lines.places.data(),
            part.limits.data(), part.factors.data() + static_cast<std::size_t>(kind % elements) * part.size(),
            atoms.data(), waves_of.data());
    }

    // The transmissions of parts planes from plane on.
    void transmission(int plane, int parts, Complex* out) {
        SliceArgs s = slice();
        const std::size_t lines = 2 * static_cast<std::size_t>(ny);
        potential.resize(lines * static_cast<std::size_t>(rest.shape.columns));
        phases.resize(2 * lines * static_cast<std::size_t>(kept));
        within.resize(lines * static_cast<std::size_t>(kept));
        bool any_slow = false, any_others = false;
        for (int kind = 0; kind < elements; ++kind) {
            if (!along_x(plane, parts, kind)) continue;
            weigh(kind, any_slow, slow_waves);
            any_slow = true;
        }
        // the last element with atoms goes straight into the potential
        int last = -1;
        for (int kind = elements; kind < 2 * elements; ++kind) {
            if (offset(plane, kind + 1) + offset(plane + parts - 1, kind + 1) >
                offset(plane, kind) + offset(plane + parts - 1, kind)) {
                last = kind;
            }
        }
        for (int kind = elements; kind <= last; ++kind) {
            if (!along_x(plane, parts, kind) || kind == last) continue;
            weigh(kind, any_others, others);
            any_others = true;
        }
        Launch launch;
        LineArgs l = fine_y.lines(true, 1, 1, rest.shape.columns, most, launch);
        const Complex* missing = nullptr;
        run(potential_kernel<Real>, launch, l, rest.shape, slow.shape, fine_y.roots.data(), fine_y.places.data(),
            rest.limits.data(),
            rest.factors.data() + static_cast<std::size_t>(std::max(last - elements, 0)) * rest.size(),
            last < 0 ? missing : atoms.data(), any_others ? others.data() : missing,
            any_slow ? slow_waves.data() : missing, potential.data());
        // both planes of the pair in a block, or one after the other
        const int together = parts == 2 && fine_x.fits(2, kShared) ? 2 : 1;
        l = fine_x.lines(false, together, 1, 2LL * ny, most, launch);
        for (int p = 0; p < parts; p += together) {
            s.from = p;
            s.to = p + together;
            run(phase_kernel<Real>, launch, l, s, fine_x.roots.data(), potential.data(), phases.data());
        }
        l = fine_y.lines(true, 1, parts, kept, most, launch);
        run(cut_kernel<Real>, launch, l, s, static_cast<Real>(0.25 / (static_cast<double>(nx) * ny)),
            fine_y.roots.data(), fine_y.places.data(), limits.data(), phases.data(), within.data());
        l = line_x.lines(false, 1, parts, ny, most, launch);
        run(points_kernel<Real>, launch, l, s, line_x.roots.data(), line_x.places.data(), within.data(), out);
    }
};

template <class Real>
Multislice<Real>::Multislice(const analysis::SliceSample& sample) : state_(std::make_unique<State>(sample)) {}

template <class Real>
Multislice<Real>::~Multislice() = default;

template <class Real>
std::int64_t Multislice<Real>::count() const {
    return state_->count;
}
template <class Real>
std::size_t Multislice<Real>::rows() const {
    return static_cast<std::size_t>(2 * state_->wave.reach_y + 1);
}
template <class Real>
std::size_t Multislice<Real>::columns() const {
    return static_cast<std::size_t>(state_->wave.kept);
}

template <class Real>
void Multislice<Real>::load(int first, int count) {
    State& s = *state_;
    if (first < 0 || count < 0 || first + count > s.planes) {
        throw std::invalid_argument("multislice: no such planes");
    }
    const std::size_t plane = static_cast<std::size_t>(s.nx) * static_cast<std::size_t>(s.ny);
    s.loaded = 0;
    s.transmissions.resize(static_cast<std::size_t>(count) * plane);
    for (int p = 0; p < count; p += 2) {
        const int parts = std::min(2, count - p);
        if (s.empty(first + p) && s.empty(first + p + parts - 1)) continue;
        s.transmission(first + p, parts, s.transmissions.data() + static_cast<std::size_t>(p) * plane);
    }
    wait();
    s.first = first;
    s.loaded = count;
}

template <class Real>
void Multislice<Real>::start(std::int64_t count, const std::complex<Real>* spectra) {
    State& s = *state_;
    const std::size_t size = static_cast<std::size_t>(count) * rows() * columns();
    s.passing.upload(reinterpret_cast<const Cx<Real>*>(spectra), size);
    const std::vector<int> corners(static_cast<std::size_t>(2 * count), 0);
    s.corners.upload(corners.data(), corners.size());
    s.count = count;
    s.waves.resize(static_cast<std::size_t>(count) * static_cast<std::size_t>(s.wave.ny) * columns());
    if (count == 0) return;
    Launch launch;
    const LineArgs l = s.wave_y.lines(true, 1, count, s.wave.kept, s.most, launch);
    run(spectra_kernel<Real, 1>, launch, l, s.wave, s.wave_y.roots.data(), s.wave_y.places.data(),
        s.wave_limits.data(), s.passing.data(), s.waves.data());
    wait();
}

template <class Real>
void Multislice<Real>::probes(std::int64_t count, const std::complex<Real>* spectrum, const double* places,
                              const std::int32_t* corners) {
    State& s = *state_;
    s.corners.upload(corners, static_cast<std::size_t>(2 * count));
    s.count = count;
    s.waves.resize(static_cast<std::size_t>(count) * static_cast<std::size_t>(s.wave.ny) * columns());
    if (count == 0) return;
    Buffer<double> at;
    at.upload(places, static_cast<std::size_t>(2 * count));
    Buffer<Cx<Real>> one;
    one.upload(reinterpret_cast<const Cx<Real>*>(spectrum), rows() * columns());
    Launch launch;
    const LineArgs l = s.wave_y.lines(true, 1, count, s.wave.kept, s.most, launch);
    run(probes_kernel<Real>, launch, l, s.wave, s.wave_y.roots.data(), s.wave_y.places.data(),
        s.wave_limits.data(), at.data(), one.data(), s.waves.data());
    wait();
}

template <class Real>
void Multislice<Real>::propagate(int first, int count) {
    State& s = *state_;
    if (first < s.first || count < 0 || first + count > s.first + s.loaded) {
        throw std::invalid_argument("multislice: the planes are not loaded");
    }
    if (s.count == 0) return;
    const std::size_t plane = static_cast<std::size_t>(s.nx) * static_cast<std::size_t>(s.ny);
    Launch rows, columns;
    const LineArgs lx = s.wave_x.lines(false, 1, s.count, s.wave.ny, s.most, rows);
    const LineArgs ly = s.wave_y.lines(true, 1, s.count, s.wave.kept, s.most, columns);
    for (int p = first; p < first + count; ++p) {
        if (!s.empty(p)) {
            run(through_kernel<Real>, rows, lx, s.wave, static_cast<Real>(1.0 / s.wave.nx), s.wave_x.roots.data(),
                s.wave_x.places.data(), s.transmissions.data() + static_cast<std::size_t>(p - s.first) * plane,
                s.corners.data(), s.waves.data());
        }
        run(onward_kernel<Real>, columns, ly, s.wave, s.wave_y.roots.data(), s.wave_y.places.data(),
            s.wave_limits.data(), p + 1 < s.planes ? s.propagator.data() : static_cast<const Cx<Real>*>(nullptr),
            s.waves.data());
    }
    wait();
}

template <class Real>
void Multislice<Real>::spectra(std::complex<Real>* out) const {
    state_->forward();
    state_->passing.download(reinterpret_cast<Cx<Real>*>(out), static_cast<std::size_t>(count()) * rows() * columns());
}

template <class Real>
void Multislice<Real>::detect(std::int64_t detectors, const double* weights, double* out) const {
    const State& s = *state_;
    const long long waves = static_cast<long long>(rows() * columns());
    const long long parts = (waves + kPart - 1) / kPart;
    if (s.count == 0 || detectors == 0) return;
    s.forward();
    Buffer<double> w, sums;
    w.upload(weights, static_cast<std::size_t>(detectors * waves));
    const std::size_t size = static_cast<std::size_t>(s.count * parts * detectors);
    sums.resize(size);
    detect_kernel<Real><<<static_cast<unsigned>(s.count * parts), kBlock>>>(
        waves, parts, static_cast<int>(detectors), w.data(), s.passing.data(), sums.data());
    MDAPY_LAUNCHED();
    std::vector<double> part(size);
    sums.download(part.data(), size);
    std::fill(out, out + s.count * detectors, 0.0);
    for (std::size_t i = 0; i < size; ++i) {
        const std::size_t block = i / static_cast<std::size_t>(detectors), d = i % static_cast<std::size_t>(detectors);
        out[block / static_cast<std::size_t>(parts) * static_cast<std::size_t>(detectors) + d] += part[i];
    }
}

template <class Real>
void Multislice<Real>::hold(std::int64_t beams, std::int64_t stops) {
    State& s = *state_;
    std::vector<int> limits(static_cast<std::size_t>(s.wave.reach_x + 1)), places;
    s.wave_limits.download(limits.data(), limits.size());
    for (int r = 0; r <= 2 * s.wave.reach_y; ++r) {
        for (int c = 0; c < s.wave.kept; ++c) {
            if (std::min(r, 2 * s.wave.reach_y + 1 - r) <= limits[static_cast<std::size_t>(std::min(c, s.wave.kept - c))]) {
                places.push_back(r * s.wave.kept + c);
            }
        }
    }
    s.disc = static_cast<std::int64_t>(places.size());
    s.disc_places.upload(places.data(), places.size());
    s.beams = beams;
    s.stops = stops;
    s.matrix.resize(static_cast<std::size_t>(beams * stops * s.disc));
}

template <class Real>
void Multislice<Real>::keep(std::int64_t stop, std::int64_t first) {
    State& s = *state_;
    if (stop < 0 || stop >= s.stops || first < 0 || first + s.count > s.beams) {
        throw std::invalid_argument("multislice: no room for these beams");
    }
    if (s.count == 0) return;
    s.forward();
    keep_kernel<Real><<<blocks(s.count * s.disc), kBlock>>>(s.count, static_cast<long long>(rows() * columns()), s.disc,
                                                          s.disc_places.data(), s.passing.data(),
                                                          s.matrix.data() + (stop * s.beams + first) * s.disc);
    MDAPY_LAUNCHED();
    wait();
}

template <class Real>
void Multislice<Real>::combine(std::int64_t stop, const analysis::BeamSum& sum, double* signals,
                               float* patterns) const {
    const State& s = *state_;
    if (stop < 0 || stop >= s.stops || sum.beams != s.beams) {
        throw std::invalid_argument("multislice: these beams were not kept");
    }
    SumArgs a{};
    a.disc = s.disc;
    a.waves = static_cast<long long>(rows() * columns());
    a.mx = sum.waves_x;
    a.my = sum.waves_y;
    a.nx = static_cast<int>(sum.nx);
    a.ny = static_cast<int>(sum.ny);
    a.detectors = static_cast<int>(sum.detectors);
    a.points = sum.nx * sum.ny;
    const std::size_t shared = static_cast<std::size_t>(std::max(a.mx, a.my)) * kGroup * sizeof(Cx<Real>);
    if (shared > s.most) {
        throw std::invalid_argument("multislice: the aperture holds too many waves for a block of this GPU");
    }
    const auto table = [](const std::complex<double>* from, std::int64_t n, Buffer<Cx<Real>>& to) {
        std::vector<Cx<Real>> values(static_cast<std::size_t>(n));
        for (std::size_t i = 0; i < values.size(); ++i) {
            values[i] = {static_cast<Real>(from[i].real()), static_cast<Real>(from[i].imag())};
        }
        to.upload(values.data(), values.size());
    };
    std::vector<int> of(static_cast<std::size_t>(a.mx) * static_cast<std::size_t>(a.my), -1);
    for (std::int64_t b = 0; b < sum.beams; ++b) {
        of[static_cast<std::size_t>(sum.rows[b]) * static_cast<std::size_t>(a.mx) +
           static_cast<std::size_t>(sum.columns[b])] = static_cast<int>(b);
    }
    Buffer<int> beam_of, pixels;
    Buffer<Cx<Real>> amplitudes, turns_x, turns_y, half;
    Buffer<double> weights, parts, totals;
    Buffer<float> seen;
    beam_of.upload(of.data(), of.size());
    pixels.upload(sum.places, static_cast<std::size_t>(a.waves));
    table(sum.amplitudes, sum.beams, amplitudes);
    table(sum.along_x, sum.nx * a.mx, turns_x);
    table(sum.along_y, sum.ny * a.my, turns_y);
    weights.upload(sum.weights, static_cast<std::size_t>(a.detectors * a.waves));
    const long long values = a.points * a.detectors;
    totals.resize(static_cast<std::size_t>(values));
    totals.zero();
    seen.resize(static_cast<std::size_t>(sum.kept * a.points));
    seen.zero();
    // so many groups at a time that their sums take 128 MB
    const long long bytes = std::max(static_cast<long long>(a.my) * a.nx * kGroup * static_cast<long long>(sizeof(Cx<Real>)),
                                     values * static_cast<long long>(sizeof(double)));
    const long long groups = (s.disc + kGroup - 1) / kGroup;
    const long long together = std::min(groups, std::max(1LL, (128LL << 20) / std::max(1LL, bytes)));
    half.resize(static_cast<std::size_t>(together * a.my * a.nx * kGroup));
    parts.resize(static_cast<std::size_t>(together * values));
    allow(beams_x_kernel<Real>, shared);
    allow(beams_y_kernel<Real>, shared);
    for (long long g = 0; g < groups; g += together) {
        const long long here = std::min(together, groups - g);
        a.first = g * kGroup;
        beams_x_kernel<Real><<<static_cast<unsigned>(here * a.my), kSummers, shared>>>(
            a, beam_of.data(), amplitudes.data(), turns_x.data(), s.matrix.data() + stop * s.beams * s.disc, half.data());
        MDAPY_LAUNCHED();
        beams_y_kernel<Real><<<static_cast<unsigned>(here * a.nx), kSummers, shared>>>(
            a, s.disc_places.data(), pixels.data(), weights.data(), turns_y.data(), half.data(), parts.data(),
            sum.kept > 0 ? seen.data() : static_cast<float*>(nullptr));
        MDAPY_LAUNCHED();
        groups_kernel<<<blocks(values), kBlock>>>(values, here, parts.data(), totals.data());
        MDAPY_LAUNCHED();
    }
    totals.download(signals, static_cast<std::size_t>(values));
    seen.download(patterns, static_cast<std::size_t>(sum.kept * a.points));
}

template <class Real>
int Multislice<Real>::points_x() const {
    return state_->nx;
}
template <class Real>
int Multislice<Real>::points_y() const {
    return state_->ny;
}

void lens_image(int nx, int ny, int reach_x, int reach_y, const std::complex<double>* spectrum,
                const analysis::LensSample& lens, double* image) {
    const Plan<double> line_x(nx), line_y(ny);
    const std::size_t most = most_shared();
    if (!line_x.fits(1, most) || !line_y.fits(1, most)) {
        throw std::invalid_argument(
            "the lines of the image are too long for the memory of a block of this GPU: compute it on "
            "the processor");
    }
    SliceArgs s{};
    s.nx = nx;
    s.ny = ny;
    s.reach_x = reach_x;
    s.reach_y = reach_y;
    s.kept = 2 * reach_x + 1;
    const std::size_t kept = static_cast<std::size_t>(s.kept);
    const std::size_t points = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    Buffer<Cx<double>> waves, mixed(static_cast<std::size_t>(ny) * kept);
    waves.upload(reinterpret_cast<const Cx<double>*>(spectrum), static_cast<std::size_t>(2 * reach_y + 1) * kept);
    Buffer<double> aberrations, sum;
    aberrations.upload(lens.aberrations, static_cast<std::size_t>(4 * lens.terms));
    sum.resize(points);
    sum.zero();
    LensArgs a{lens.lx, lens.ly, lens.wavelength, lens.aperture, static_cast<int>(lens.terms), 0.0, 0.0, 0.0, 0.0};
    Launch columns, rows;
    const LineArgs ly = line_y.lines(true, 1, 1, s.kept, most, columns);
    const LineArgs lx = line_x.lines(false, 1, 1, ny, most, rows);
    for (std::int64_t p = 0; p < lens.points; ++p) {
        const double* at = lens.illumination + 4 * p;
        a.defocus = at[1];
        a.qx = at[2];
        a.qy = at[3];
        run(lens_kernel, columns, ly, s, a, line_y.roots.data(), line_y.places.data(), aberrations.data(),
            waves.data(), mixed.data());
        run(intensity_kernel, rows, lx, s, at[0], line_x.roots.data(), line_x.places.data(), mixed.data(),
            sum.data());
    }
    sum.download(image, points);
}

template class Multislice<float>;
template class Multislice<double>;

}  // namespace mdapy::cuda
