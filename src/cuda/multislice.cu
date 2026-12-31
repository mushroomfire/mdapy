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
    const double py = ceil(y[atom] - half) + row, px = ceil(x[atom] - half);
    const double f = a.scale * weights[atom] * shape(py, y[atom]);
    Pair<R>* line = grid + static_cast<long long>(wrap(py, a.ny)) * a.nx;
    int at = wrap(px, a.nx);
    for (int i = 0; i < a.width; ++i) {
        const double value = f * shape(px + i, x[atom]);
        add_to(atom < a.middle ? &line[at].x : &line[at].y, value);
        if (++at == a.nx) at = 0;
    }
}

struct SliceArgs {
    int nx, ny, reach_x, reach_y, kept;  // kept = 2 reach_x + 1
    int fine_x, fine_y;                  // reaches of the potentials
    int elements;                        // of the planes of a potential
    int from, to;                        // the planes of the pair that a block makes
    int wide, high;                      // points of the sample, for waves in windows
};

// The lines of the grid of the atoms along x to the waves up to fine_x.
template <class R>
__global__ void atoms_kernel(const LineArgs l, const SliceArgs s, const R over_scale,
                             const Cx<R>* __restrict__ roots, const int* __restrict__ places,
                             const Pair<R>* __restrict__ grid, Cx<R>* __restrict__ out) {
    Cx<R>* shared = shared_memory<R>();
    const Rows b(l, 2LL * s.ny);
    const Pair<R>* from = grid + b.first * l.n;
    load_rows(shared, l, b, [&](unsigned c, int j) {
        const Pair<R> v = from[c * static_cast<unsigned>(l.n) + j];
        return Cx<R>{over_scale * number(v.x), over_scale * number(v.y)};
    });
    run_passes<R, -1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    const int columns = 2 * s.fine_x + 1;
    Cx<R>* to = out + b.first * columns;
    each_of_rows(l, b, [&](unsigned c, int f) {
        const int h = column_of(f, l.n, s.fine_x);
        if (h >= 0) to[c * columns + h] = shared[c * b.sc + places[f]];
    });
}

// The potential: along y, the sum over the elements of their atoms times their
// factors, and back.
template <class R>
__global__ void potential_kernel(const LineArgs l, const SliceArgs s,
                                 const Cx<R>* __restrict__ roots, const int* __restrict__ places,
                                 const int* __restrict__ limits, const int* __restrict__ present,
                                 const R* __restrict__ factors, const Cx<R>* __restrict__ atoms,
                                 Cx<R>* __restrict__ out) {
    Cx<R>* shared = shared_memory<R>();
    const int columns = 2 * s.fine_x + 1, wide = s.fine_x + 1;
    const Columns b(l, columns);
    const long long size = static_cast<long long>(l.n) * columns;
    Cx<R>* sum = s.elements > 1 ? shared + (static_cast<std::size_t>(l.n) << l.log_c) : shared;
    for (int e = 0; e < s.elements; ++e) {
        const Cx<R>* from = atoms + e * size + b.first;
        if (e > 0) MDAPY_SYNC_BLOCK();
        load_columns(shared, l, b, [&](unsigned c, int j) {
            return from[static_cast<long long>(j) * columns + c];
        });
        run_passes<R, -1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
        const R* factor = factors + static_cast<long long>(present[e]) * (s.fine_y + 1) * wide;
        each_of_columns(l, b, [&](unsigned c, int f) {
            const int k = f <= l.n - f ? f : l.n - f;
            const int column = b.first + static_cast<int>(c);
            const int h = column <= s.fine_x ? column : columns - column;
            const unsigned at = (static_cast<unsigned>(places[f]) << l.log_c) + c;
            Cx<R> value = none<R>();
            if (k <= limits[h]) {
                value = scaled(factor[static_cast<long long>(k) * wide + h], shared[at]);
            }
            sum[at] = e == 0 ? value : add(sum[at], value);
        });
    }
    undo_passes<R, 1, true>(sum, b.shape(l), l.pass, l.passes, roots, b.valid);
    Cx<R>* to = out + b.first;
    each_of_columns(l, b, [&](unsigned c, int j) {
        to[static_cast<long long>(j) * columns + c] =
            sum[(static_cast<unsigned>(j) << l.log_c) + c];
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

// The phase shift of each wave of the potentials by an atom of each element.
template <class R>
__global__ void factors_kernel(const analysis::SliceSample s, const int* __restrict__ fine_limits,
                               const double* __restrict__ phases,
                               const double* __restrict__ unspread_x,
                               const double* __restrict__ unspread_y, R* __restrict__ factors) {
    const long long w = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    const long long columns = s.fine_reach_x + 1, size = (s.fine_reach_y + 1) * columns;
    if (w >= size) return;
    for (int e = 0; e < s.elements; ++e) {
        factors[e * size + w] = static_cast<R>(atom_phase(s, fine_limits, phases, unspread_x, unspread_y, e,
                                                          static_cast<int>(w / columns),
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

    int nx, ny, reach_x, reach_y, kept, fine_reach_x, fine_reach_y, planes, elements, width;
    SliceArgs wave;  // the grid of the waves
    double beta, scale;
    std::size_t most;
    std::vector<std::int64_t> offsets;
    Buffer<int> limits, fine_limits, present;
    Buffer<Real> factors;
    Buffer<double> x, y, weights;
    Buffer<Complex> propagator;
    Plan<Real> line_x, line_y, fine_x, fine_y, wave_x, wave_y;
    Buffer<int> wave_limits, corners;
    int first = 0, loaded = 0;
    Buffer<Pair<Real>> grid;
    Buffer<Complex> atoms, potential, phases, within, transmissions;
    std::int64_t count = 0;
    Buffer<Complex> waves;
    mutable Buffer<Complex> passing;

    explicit State(const analysis::SliceSample& s)
        : nx(s.nx), ny(s.ny), reach_x(s.reach_x), reach_y(s.reach_y), kept(2 * s.reach_x + 1),
          fine_reach_x(s.fine_reach_x), fine_reach_y(s.fine_reach_y),
          planes(s.planes), elements(s.elements), width(s.width), beta(s.beta), most(most_shared()),
          offsets(s.offsets, s.offsets + static_cast<std::ptrdiff_t>(s.planes) * s.elements + 1),
          line_x(s.nx), line_y(s.ny), fine_x(2 * s.nx), fine_y(2 * s.ny), wave_x(s.wave_nx),
          wave_y(s.wave_ny) {
        wave.nx = s.wave_nx;
        wave.ny = s.wave_ny;
        wave.reach_x = s.wave_reach_x;
        wave.reach_y = s.wave_reach_y;
        wave.kept = 2 * s.wave_reach_x + 1;
        wave.wide = nx;
        wave.high = ny;
        if (!fine_x.fits(1, most) || !fine_y.fits(elements > 1 ? 2 : 1, most)) {
            throw std::invalid_argument(
                "the lines of the grid are too long for the memory of a block of this GPU: compute "
                "a narrower sample, or with a smaller k_max, in mixed precision, or on the processor");
        }
        limits.upload(s.limits, static_cast<std::size_t>(reach_x + 1));
        fine_limits.upload(s.fine_limits, static_cast<std::size_t>(fine_reach_x + 1));
        const std::size_t fine = static_cast<std::size_t>(fine_reach_y + 1) * static_cast<std::size_t>(fine_reach_x + 1);
        factors.resize(static_cast<std::size_t>(elements) * fine);
        const std::size_t waves = static_cast<std::size_t>(2 * wave.reach_y + 1) * static_cast<std::size_t>(wave.kept);
        propagator.resize(waves);
        wave_limits.upload(s.wave_limits, static_cast<std::size_t>(wave.reach_x + 1));
        Buffer<double> phases, unspread_x, unspread_y;
        phases.upload(s.phases, static_cast<std::size_t>(elements) * static_cast<std::size_t>(s.radii));
        unspread_x.upload(s.unspread_x, static_cast<std::size_t>(fine_reach_x + 1));
        unspread_y.upload(s.unspread_y, static_cast<std::size_t>(fine_reach_y + 1));
        factors_kernel<Real><<<blocks(static_cast<long long>(fine)), kBlock>>>(
            s, fine_limits.data(), phases.data(), unspread_x.data(), unspread_y.data(), factors.data());
        MDAPY_LAUNCHED();
        propagator_kernel<Real><<<blocks(static_cast<long long>(waves)), kBlock>>>(s, wave, propagator.data());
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
            for (std::int64_t i = offsets[b]; i < offsets[b + 1]; ++i) {
                const auto cell = [&](double at, int n) {
                    const double place = at - n * std::floor(at / n);
                    return static_cast<std::size_t>(std::min(place, n - 0.5) / width);
                };
                const std::size_t c = cell(s.y[i], 2 * ny) * across + cell(s.x[i], 2 * nx);
                crowd = std::max(crowd, ++cells[c]);
                touched.push_back(c);
            }
            for (const std::size_t c : touched) cells[c] = 0;
        }
        const int bits = sizeof(Real) == 4 ? 30 : 62;
        // eight, not four: a row of cells at the edge of the box may be narrower
        scale = std::ldexp(1.0, bits - static_cast<int>(std::ceil(std::log2(8.0 * crowd))));
    }

    std::int64_t atoms_of(int plane, int from, int to) const {
        const std::size_t p = static_cast<std::size_t>(plane) * static_cast<std::size_t>(elements);
        return offsets[p + static_cast<std::size_t>(to)] - offsets[p + static_cast<std::size_t>(from)];
    }
    bool empty(int plane) const { return atoms_of(plane, 0, elements) == 0; }
    SliceArgs slice() const {
        SliceArgs s{};
        s.nx = nx;
        s.ny = ny;
        s.reach_x = reach_x;
        s.reach_y = reach_y;
        s.kept = kept;
        s.fine_x = fine_reach_x;
        s.fine_y = fine_reach_y;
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

    // The transmissions of parts planes from plane on; the elements in them are
    // those of present from listed on.
    void transmission(int plane, int parts, std::size_t listed, const std::vector<int>& list, int found,
                      Complex* out) {
        SliceArgs s = slice();
        s.elements = found;
        const std::size_t fine = 4 * static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
        const std::size_t lines = 2 * static_cast<std::size_t>(ny);
        const std::size_t columns = static_cast<std::size_t>(2 * fine_reach_x + 1);
        grid.resize(fine);
        atoms.resize(static_cast<std::size_t>(found) * lines * columns);
        potential.resize(lines * columns);
        phases.resize(2 * lines * static_cast<std::size_t>(kept));
        within.resize(lines * static_cast<std::size_t>(kept));
        Launch launch;
        for (int e = 0; e < found; ++e) {
            grid.zero();
            SpreadArgs a{};
            a.nx = 2 * nx;
            a.ny = 2 * ny;
            a.width = width;
            a.beta = beta;
            a.scale = scale;
            for (int p = 0; p < parts; ++p) {
                const std::size_t block = static_cast<std::size_t>(plane + p) * static_cast<std::size_t>(elements) +
                                          static_cast<std::size_t>(list[listed + static_cast<std::size_t>(e)]);
                a.first = offsets[block];
                a.last = offsets[block + 1];
                a.middle = p == 0 ? a.last : a.first;
                if (a.last == a.first) continue;
                spread_kernel<Real>
                    <<<blocks((a.last - a.first) * width), kBlock>>>(a, x.data(), y.data(), weights.data(), grid.data());
                MDAPY_LAUNCHED();
            }
            const LineArgs l = fine_x.lines(false, 1, 1, 2LL * ny, most, launch);
            run(atoms_kernel<Real>, launch, l, s, static_cast<Real>(1.0 / scale), fine_x.roots.data(),
                fine_x.places.data(), grid.data(), atoms.data() + static_cast<std::size_t>(e) * lines * columns);
        }
        LineArgs l = fine_y.lines(true, found > 1 ? 2 : 1, 1, static_cast<long long>(columns), most, launch);
        run(potential_kernel<Real>, launch, l, s, fine_y.roots.data(), fine_y.places.data(), fine_limits.data(),
            present.data() + listed, factors.data(), atoms.data(), potential.data());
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
    // the elements of each pair of planes
    std::vector<int> list;
    std::vector<std::size_t> starts;
    for (int p = 0; p < count; p += 2) {
        starts.push_back(list.size());
        for (int e = 0; e < s.elements; ++e) {
            if (s.atoms_of(first + p, e, e + 1) + (p + 1 < count ? s.atoms_of(first + p + 1, e, e + 1) : 0) > 0) {
                list.push_back(e);
            }
        }
    }
    starts.push_back(list.size());
    s.present.upload(list.data(), list.size());
    for (int p = 0; p < count; p += 2) {
        const std::size_t pair = static_cast<std::size_t>(p / 2);
        const int found = static_cast<int>(starts[pair + 1] - starts[pair]);
        if (found == 0) continue;
        s.transmission(first + p, std::min(2, count - p), starts[pair], list, found,
                       s.transmissions.data() + static_cast<std::size_t>(p) * plane);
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
