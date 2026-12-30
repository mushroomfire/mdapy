// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The scattering of phonons on the device (cuda/phonons.h). For each
// irreducible point q, a batch of triplets k (q', q'') and a block of modes l
// of q at a time, m and c the modes of q' and q'', all in memory at once:
//
//   weights   of the deltas (k, l, m, c), and which tiles of (m, c) have any
//   tensor    (k, l, C, B): the Fourier sum over the bonds of the constants
//             folded with the modes of q
//   half      (k, l, m, C): tensor times the vectors of q'
//   strength  (k, l, m, c): |half times the vectors of q''|^2, where a weight
//             is not zero, in the memory of tensor
//
// and the sums of strength times weights: the rates, and with the collision
// matrix the coupling of the modes. Every sum has a fixed order, so that a
// result does not change from run to run.
//
// Four phonons, q = q1 + q2 + q3, are three of q2 and q3 for each pair of modes
// (l, m) of q and q1, a lane, with the constants folded with both. In cells of
// one or two atoms a thread does all of one lane by itself.

#include "cuda/phonons.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "analysis/tetrahedron_weight.h"
#include "cuda/device.cuh"
#include "cuda/phonon_products.cuh"

namespace mdapy::cuda {

namespace {

constexpr double kPi = 3.14159265358979323846;
// The bytes for the triplets at once: more does nothing for the speed.
constexpr std::int64_t kMost = std::int64_t{2} << 30;
// The levels of q that a thread weighs in one pass over the tetrahedra.
constexpr int kLevels = 4;

__device__ __forceinline__ std::int64_t thread_index() {
    return static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

unsigned grid_of(std::int64_t threads) {
    const std::int64_t grid = (threads + kBlock - 1) / kBlock;
    if (grid > 0x7fffffff) throw std::invalid_argument("phonon scattering: too many modes");
    return static_cast<unsigned>(std::max<std::int64_t>(grid, 1));
}

// The sum over the threads of a block, for thread 0.
__device__ inline double block_sum(double value, double* shared) {
    shared[threadIdx.x] = value;
    MDAPY_SYNC_BLOCK();
    for (unsigned half = blockDim.x / 2; half > 0; half /= 2) {
        if (threadIdx.x < half) shared[threadIdx.x] += shared[threadIdx.x + half];
        MDAPY_SYNC_BLOCK();
    }
    return shared[0];
}

// A mesh and its phases exp(2 pi i k / period), as Phases of
// analysis/phonon_scattering.cpp.
struct Mesh {
    int counts[3];
    int period;
    __device__ void point(int index, int* g) const {
        g[2] = index % counts[2];
        g[1] = index / counts[2] % counts[1];
        g[0] = index / counts[2] / counts[1];
    }
    __device__ int phase(const int* g, const int* steps) const {
        const std::int64_t k = static_cast<std::int64_t>(g[0]) * steps[0] +
                               static_cast<std::int64_t>(g[1]) * steps[1] +
                               static_cast<std::int64_t>(g[2]) * steps[2];
        return static_cast<int>(k % period);
    }
};

// ---------------------------------------------------------------- weights

// The frequencies (count, points, b) at the star around each point, a
// negative one zero, ahead the steps to it from 0 to counts - 1.
__global__ void star_frequencies(std::int64_t count, int points, int b, Mesh mesh,
                                 const int* ahead, bool back, const int* where,
                                 const double* frequencies, double* out) {
    const std::int64_t i = thread_index();
    if (i >= count * points * b) return;
    const int n = static_cast<int>(i % b), p = static_cast<int>(i / b % points);
    int g[3];
    mesh.point(where[i / b / points], g);
    for (int d = 0; d < 3; ++d) {
        const int step = ahead[3 * p + d];
        g[d] += back ? mesh.counts[d] - step : step;
        g[d] -= g[d] >= mesh.counts[d] ? mesh.counts[d] : 0;
    }
    const std::int64_t at = (static_cast<std::int64_t>(g[0]) * mesh.counts[1] + g[1]) *
                                mesh.counts[2] + g[2];
    const double f = frequencies[at * b + n];
    out[i] = f > 0.0 ? f : 0.0;
}

// The weights of three deltas, a plane each: of w_l - w_m - w_c, of
// w_l + w_m - w_c and of w_l - w_m + w_c, for the modes l of q from first to
// first + wide; columns the number of modes c. Elastic scattering, one column
// of no frequency, has the first alone.
struct Weights {
    std::int64_t count;
    int modes, columns, first, wide;
    int start;             // the first mode of q that scatters
    const double* levels;  // (b)
    const double* one;     // of q', by star_frequencies
    const double* two;     // of q'', null for elastic scattering
    double factor;         // of what is added to:
    double* values;        // (deltas, count, wide, modes, columns)
    std::int64_t plane;    // from one delta to the next
    std::uint8_t* busy;    // of (k, l, tile of m, tile of c), may be null
    int tile, across;      // of busy

    __device__ int deltas() const { return two == nullptr ? 1 : 3; }
    __device__ int begin() const { return start > first ? start : first; }
    __device__ void add(std::int64_t k, int l, int m, int c, int delta, double w) const {
        if (w == 0.0) return;
        const std::int64_t item = k * wide + (l - first);
        values[delta * plane + (item * modes + m) * columns + c] += factor * w;
        if (busy != nullptr) {
            busy[(item * across + m / tile) * across + c / tile] = 1;
        }
    }
};

// Up to kLevels modes of q from level on, whose frequencies the values of one
// delta reach at the star of the modes pair = (k * b + m) * columns + c.
struct Task {
    unsigned pair;
    int what;  // level * 4 + delta
};

// The first of the levels from begin to end that is not below x.
__device__ inline int level_from(const double* levels, int begin, int end, double x) {
    while (begin < end) {
        const int middle = (begin + end) / 2;
        if (levels[middle] < x) {
            begin = middle + 1;
        } else {
            end = middle;
        }
    }
    return begin;
}

// Lists the tasks of tetrahedron_weights, so that every thread there has one.
__global__ void find_tasks(Weights w, int points, Task* tasks, unsigned* found) {
    __shared__ unsigned before[kBlock];
    const std::int64_t i = thread_index();
    const int b = w.modes;
    int from[3] = {0, 0, 0}, to[3] = {0, 0, 0};
    unsigned mine = 0;
    if (i < w.count * b * w.columns) {
        const int c = static_cast<int>(i % w.columns), m = static_cast<int>(i / w.columns % b);
        const std::int64_t k = i / w.columns / b;
        const double* one = w.one + k * points * b + m;
        const double* two = w.two == nullptr ? nullptr : w.two + k * points * b + c;
        double s0 = 1e300, s1 = -1e300, d0 = 1e300, d1 = -1e300;
        for (int p = 0; p < points; ++p) {
            const double f1 = one[p * b], f2 = two == nullptr ? 0.0 : two[p * b];
            s0 = fmin(s0, f1 + f2);
            s1 = fmax(s1, f1 + f2);
            d0 = fmin(d0, f2 - f1);
            d1 = fmax(d1, f2 - f1);
        }
        const double low[3] = {s0, d0, -d1}, high[3] = {s1, d1, -d0};
        for (int delta = 0; delta < w.deltas(); ++delta) {
            from[delta] = level_from(w.levels, w.begin(), w.first + w.wide, low[delta]);
            to[delta] = level_from(w.levels, from[delta], w.first + w.wide, high[delta]);
            mine += (to[delta] - from[delta] + kLevels - 1) / kLevels;
        }
    }
    // the place of each thread after those before it, and of the block
    before[threadIdx.x] = mine;
    MDAPY_SYNC_BLOCK();
    unsigned place = 0;
    for (unsigned j = 0; j < threadIdx.x; ++j) place += before[j];
    unsigned all = 0;
    if (threadIdx.x == kBlock - 1) all = place + mine;
    MDAPY_SYNC_BLOCK();
    if (threadIdx.x == kBlock - 1) before[0] = all > 0 ? atomicAdd(found, all) : 0;
    MDAPY_SYNC_BLOCK();
    place += before[0];
    for (int delta = 0; delta < 3; ++delta) {
        for (int l = from[delta]; l < to[delta]; l += kLevels) {
            tasks[place++] = {static_cast<unsigned>(i), l * 4 + delta};
        }
    }
}

// The weights of a task for each thread, by the tetrahedra, whose corners are
// a byte each.
__global__ void tetrahedron_weights(Weights w, int points, int tetrahedra, const unsigned* corners,
                                    const double* times, double same, const Task* tasks,
                                    unsigned found) {
    extern __shared__ double shared[];
    const std::int64_t i = thread_index();
    if (i >= found) return;
    const Task task = tasks[i];
    const int b = w.modes, first = task.what / 4, delta = task.what % 4;
    const int c = static_cast<int>(task.pair % w.columns);
    const int m = static_cast<int>(task.pair / w.columns % b);
    const std::int64_t k = task.pair / w.columns / b;
    const double* one = w.one + k * points * b + m;
    const double* two = w.two == nullptr ? nullptr : w.two + k * points * b + c;
    const double sign1 = delta == 1 ? -1.0 : 1.0, sign2 = delta == 2 ? -1.0 : 1.0;
    const int threads = static_cast<int>(blockDim.x);
    double* values = shared + threadIdx.x;  // of the points, by threads
    double high = -1e300;
    for (int p = 0; p < points; ++p) {
        const double v = sign1 * one[p * b] + (two == nullptr ? 0.0 : sign2 * two[p * b]);
        values[p * threads] = v;
        high = fmax(high, v);
    }
    const int end = w.first + w.wide;
    double x[kLevels], sum[kLevels];
    double top = -1e300;
#pragma unroll
    for (int j = 0; j < kLevels; ++j) {
        x[j] = 1e300;
        sum[j] = 0.0;
        if (first + j < end && w.levels[first + j] < high) top = x[j] = w.levels[first + j];
    }
    for (int t = 0; t < tetrahedra; ++t) {
        const unsigned at = corners[t];
        const analysis::Corners sorted = analysis::sorted_corners(
            values[(at & 255) * threads], values[(at >> 8 & 255) * threads],
            values[(at >> 16 & 255) * threads], values[(at >> 24) * threads]);
        if (!(sorted.s[3] > x[0]) || sorted.s[0] > top) continue;
#pragma unroll
        for (int j = 0; j < kLevels; ++j) {
            if (x[j] >= sorted.s[0] && x[j] < sorted.s[3]) {
                sum[j] += times[t] * analysis::corner_weight(sorted, x[j], same);
            }
        }
    }
    for (int j = 0; j < kLevels; ++j) w.add(k, first + j, m, c, delta, sum[j]);
}

__global__ void gaussian_weights(Weights w, double sigma) {
    const std::int64_t i = thread_index();
    const int b = w.modes;
    if (i >= w.count * b * w.columns) return;
    const int c = static_cast<int>(i % w.columns), m = static_cast<int>(i / w.columns % b);
    const std::int64_t k = i / w.columns / b;
    const double f1 = w.one[k * b + m], f2 = w.two == nullptr ? 0.0 : w.two[k * b + c];
    const double height = 1.0 / (sigma * sqrt(2.0 * kPi));
    for (int l = w.begin(); l < w.first + w.wide; ++l) {
        for (int delta = 0; delta < w.deltas(); ++delta) {
            const double v = delta == 0 ? f1 + f2 : (delta == 1 ? f2 - f1 : f1 - f2);
            const double z = (w.levels[l] - v) / sigma;
            const double power = 0.5 * z * z;
            if (power > 746.0) continue;  // zero in float64
            w.add(k, l, m, c, delta, height * exp(-power));
        }
    }
}

// Replaces values (planes, count, depth, b, b) by their means over the runs of
// modes of one frequency, those from begins to ends (N, b) at each point: of
// the points rows (null: of the point row) and columns.
struct Means {
    std::int64_t count;
    int planes, depth, modes;
    std::int64_t plane;  // from one to the next
    const int *rows, *columns;
    int row;
    const int *begins, *ends;
    double* values;
    std::uint8_t* busy;
    int tile, across;
};

__global__ void average_runs(Means a) {
    const std::int64_t i = thread_index();
    const int b = a.modes;
    if (i >= a.count * b * b) return;
    const int y = static_cast<int>(i % b), x = static_cast<int>(i / b % b);
    const std::int64_t k = i / b / b;
    const std::int64_t row = static_cast<std::int64_t>(a.rows == nullptr ? a.row : a.rows[k]) * b;
    const std::int64_t column = static_cast<std::int64_t>(a.columns[k]) * b;
    if (a.begins[row + x] != x || a.begins[column + y] != y) return;  // not the first of both
    const int x1 = a.ends[row + x], y1 = a.ends[column + y];
    const int members = (x1 - x) * (y1 - y);
    if (members == 1) return;
    for (int p = 0; p < a.planes; ++p) {
        for (int l = 0; l < a.depth; ++l) {
            double* values = a.values + p * a.plane + (k * a.depth + l) * b * b;
            double sum = 0.0;
            for (int r = x; r < x1; ++r) {
                for (int c = y; c < y1; ++c) sum += values[r * b + c];
            }
            if (sum == 0.0) continue;
            for (int r = x; r < x1; ++r) {
                for (int c = y; c < y1; ++c) {
                    values[r * b + c] = sum / members;
                    if (a.busy != nullptr) {
                        const std::int64_t tiles = (k * a.depth + l) * a.across + r / a.tile;
                        a.busy[tiles * a.across + c / a.tile] = 1;
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------- contractions

// The terms of the constants with a phase of q each, summed over those of one
// bond and one atom a: (groups, 27), the axis of a fastest.
template <class Real>
__global__ void sum_groups(std::int64_t groups, Mesh mesh, int q, const double2* roots,
                           const std::int64_t* starts, const int* steps, const double* values,
                           Complex<Real>* out) {
    const std::int64_t i = thread_index();
    if (i >= groups * 27) return;
    const std::int64_t group = i / 27;
    const int at = static_cast<int>(i % 27), from = at % 3 * 9 + at / 3;
    int g[3];
    mesh.point(q, g);
    double re = 0.0, im = 0.0;
    for (std::int64_t t = starts[group]; t < starts[group + 1]; ++t) {
        const double2 phase = roots[mesh.phase(g, steps + 3 * t)];
        const double value = values[27 * t + from];
        re += phase.x * value;
        im += phase.y * value;
    }
    out[i] = {static_cast<Real>(re), static_cast<Real>(im)};
}

// These with the conjugate vectors of the modes of q from first on: (wide, 9,
// bonds), the 9 axes of c, slower, and of b. Threads side by side share the
// groups.
template <class Real>
__global__ void fold_groups(int wide, int bonds, const std::int64_t* starts, const int* atoms,
                            const Complex<Real>* groups, const Complex<Real>* vectors, int b,
                            Complex<Real>* out) {
    const std::int64_t i = thread_index();
    if (i >= static_cast<std::int64_t>(wide) * 9 * bonds) return;
    const std::int64_t l = i % wide;
    const int axes = static_cast<int>(i / wide % 9), bond = static_cast<int>(i / wide / 9);
    const int gamma = axes / 3, beta = axes % 3;
    Real re = Real(0), im = Real(0);
    for (std::int64_t g = starts[bond]; g < starts[bond + 1]; ++g) {
        for (int alpha = 0; alpha < 3; ++alpha) {
            const Complex<Real> e = vectors[l * b + 3 * atoms[g] + alpha];
            const Complex<Real> v = groups[27 * g + (beta * 3 + gamma) * 3 + alpha];
            re += v.x * e.x + v.y * e.y;
            im += v.y * e.x - v.x * e.y;
        }
    }
    out[(l * 9 + axes) * bonds + bond] = {re, im};
}

// The phases (count, bonds) of the bonds at the points q'.
template <class Real>
__global__ void bond_phases(std::int64_t count, int bonds, Mesh mesh, const int* where,
                            const int* steps, const double2* roots, Complex<Real>* out) {
    const std::int64_t i = thread_index();
    if (i >= count * bonds) return;
    int g[3];
    mesh.point(where[i / bonds], g);
    const double2 phase = roots[mesh.phase(g, steps + 3 * (i % bonds))];
    out[i] = {static_cast<Real>(phase.x), static_cast<Real>(phase.y)};
}

template <class Real>
__global__ void fourier(std::int64_t items, int wide, int b, int bonds, const int* pairs,
                        const Complex<Real>* phases, const Complex<Real>* folded,
                        const int* which, Complex<Real>* tensor) {
    const std::int64_t i = thread_index();
    if (i >= items * b * b) return;
    const std::int64_t item = i / (b * b);
    const int at = static_cast<int>(i % (b * b)), row = at / b, column = at % b;
    const int pair = row / 3 * (b / 3) + column / 3;
    const Complex<Real>* p = phases + item / wide * bonds;
    // of several folded constants, those that the wave vectors take
    const std::int64_t of = which == nullptr ? 0 : which[item / wide];
    const Complex<Real>* f =
        folded + ((of * wide + item % wide) * 9 + row % 3 * 3 + column % 3) * bonds;
    Real re = Real(0), im = Real(0);
    for (int bond = pairs[pair]; bond < pairs[pair + 1]; ++bond) {
        const Complex<Real> x = p[bond], y = f[bond];
        re += x.x * y.x - x.y * y.y;
        im += x.x * y.y + x.y * y.x;
    }
    tensor[i] = {re, im};
}

// half (k l, m, C) from tensor (k l, C, B) and the vectors of q'.
template <class Real>
struct ToHalf {
    int wide, b, tile, across;
    const int* where;  // q'
    const Complex<Real>*tensor, *vectors;
    const std::uint8_t* busy;
    Complex<Real>* half;
    __device__ const Complex<Real>* left(std::int64_t item) const { return tensor + item * b * b; }
    __device__ const Complex<Real>* right(std::int64_t item) const {
        return vectors + static_cast<std::int64_t>(where[item / wide]) * b * b;
    }
    __device__ bool wanted(std::int64_t item, int, int m) const {
        const std::uint8_t* row = busy + (item * across + m / tile) * across;
        for (int t = 0; t < across; ++t) {
            if (row[t]) return true;
        }
        return false;
    }
    __device__ void put(std::int64_t item, int row, int m, Complex<Real> sum) const {
        half[(item * b + m) * b + row] = sum;
    }
};

// The strengths |Phi|^2 / (w' w'') (k l, m, c), zero for modes that do not
// scatter, from half and the vectors of q''.
template <class Real>
struct ToStrength {
    int wide, b, tile, across;
    double live, unit;
    const int *second, *third;
    const double* frequencies;
    const Complex<Real>*half, *vectors;
    const std::uint8_t* busy;
    double* strength;
    __device__ const Complex<Real>* left(std::int64_t item) const { return half + item * b * b; }
    __device__ const Complex<Real>* right(std::int64_t item) const {
        return vectors + static_cast<std::int64_t>(third[item / wide]) * b * b;
    }
    __device__ bool wanted(std::int64_t item, int m, int c) const {
        return busy[(item * across + m / tile) * across + c / tile] != 0;
    }
    __device__ void put(std::int64_t item, int m, int c, Complex<Real> sum) const {
        const std::int64_t k = item / wide;
        const double w1 = frequencies[static_cast<std::int64_t>(second[k]) * b + m];
        const double w2 = frequencies[static_cast<std::int64_t>(third[k]) * b + c];
        const double x = sum.x, y = sum.y;
        strength[(item * b + m) * b + c] =
            w1 > live && w2 > live ? unit * (x * x + y * y) / (w1 * w2) : 0.0;
    }
};

// ------------------------------------------------------------------- sums

// The sums over the modes of q' and q'' of each triplet, temperature and mode
// of q, times over its frequency: (T, wide, count). A block for each.
struct Sums {
    std::int64_t count;
    int wide, first, b;
    std::int64_t points;
    const double *strength, *weights;  // weights by planes
    std::int64_t plane;
    const double *levels, *times, *occupations;
    const int *second, *third;
};

__global__ void sum_rates(Sums s, double* out) {
    __shared__ double shared[kBlock];
    const std::int64_t i = blockIdx.x;
    const std::int64_t k = i % s.count;
    const int l = static_cast<int>(i / s.count % s.wide);
    const std::int64_t t = i / s.count / s.wide;
    const int b = s.b;
    const double* n1 = s.occupations + (t * s.points + s.second[k]) * b;
    const double* n2 = s.occupations + (t * s.points + s.third[k]) * b;
    const std::int64_t start = (k * s.wide + l) * b * b;
    double sum = 0.0;
    for (int e = threadIdx.x; e < b * b; e += kBlock) {
        const double* w = s.weights + start + e;
        const double w0 = w[0], w1 = w[s.plane], w2 = w[2 * s.plane];
        if (w0 + w1 + w2 == 0.0) continue;  // there may be no strength
        const double x = n1[e / b], y = n2[e % b];
        sum += s.strength[start + e] * (w0 * (1.0 + x + y) + (w1 - w2) * (x - y));
    }
    sum = block_sum(sum, shared);
    if (threadIdx.x == 0) out[i] = sum == 0.0 ? 0.0 : sum * s.times[k] / s.levels[s.first + l];
}

// Adds the sums over the last index of values (rows, count) to out, whose
// rows of wide each follow each other by stride.
__global__ void add_sums(std::int64_t count, int wide, std::int64_t stride, const double* values,
                         double* out) {
    __shared__ double shared[kBlock];
    const std::int64_t row = blockIdx.x;
    double sum = 0.0;
    for (std::int64_t k = threadIdx.x; k < count; k += kBlock) sum += values[row * count + k];
    sum = block_sum(sum, shared);
    if (threadIdx.x == 0) out[row / wide * stride + row % wide] += sum;
}

// The coupling (count, T, b, b) of the modes l of q, first, to those of q' and
// of q'', as ScatteringRates.
__global__ void sum_coupling(Sums s, int temperatures, double* to_second, double* to_third) {
    const std::int64_t i = thread_index();
    const int b = s.b;
    if (i >= s.count * temperatures * s.wide * b) return;
    const int x = static_cast<int>(i % b), l = static_cast<int>(i / b % s.wide);
    const int t = static_cast<int>(i / b / s.wide % temperatures);
    const std::int64_t k = i / b / s.wide / temperatures;
    const double* n1 = s.occupations + (t * s.points + s.second[k]) * b;
    const double* n2 = s.occupations + (t * s.points + s.third[k]) * b;
    const std::int64_t start = (k * s.wide + l) * b * b;
    const auto whole = [&](std::int64_t at) {
        const double* w = s.weights + at;
        const double sum = w[0] + w[s.plane] + w[2 * s.plane];
        return sum == 0.0 ? 0.0 : sum * s.strength[at];
    };
    double one = 0.0, two = 0.0;
    for (int y = 0; y < b; ++y) {
        one += whole(start + static_cast<std::int64_t>(x) * b + y) * sqrt(n2[y] * (n2[y] + 1.0));
        two += whole(start + static_cast<std::int64_t>(y) * b + x) * sqrt(n1[y] * (n1[y] + 1.0));
    }
    const double w0 = s.levels[s.first + l];
    const std::int64_t at = ((k * temperatures + t) * b + s.first + l) * b + x;
    to_second[at] = one == 0.0 ? 0.0 : one / w0;
    to_third[at] = two == 0.0 ? 0.0 : two / w0;
}

// The weights (count, b, b) of the modes of q, first, and of each point times
// the strength of the scattering by the variances of the masses.
__global__ void mass_strengths(std::int64_t count, int b, int q, double live, const int* where,
                               const double* frequencies, const Complex<double>* vectors,
                               const double* variances, const double* weights, double* out) {
    const std::int64_t i = thread_index();
    if (i >= count * b * b) return;
    const std::int64_t point = where[i / b / b];
    const int l = static_cast<int>(i / b % b), m = static_cast<int>(i % b);
    double sum = 0.0;
    if (weights[i] != 0.0 && frequencies[point * b + m] > live) {
        const Complex<double>* e = vectors + (static_cast<std::int64_t>(q) * b + l) * b;
        const Complex<double>* f = vectors + (point * b + m) * b;
        for (int atom = 0; atom < b / 3; ++atom) {
            double re = 0.0, im = 0.0;
            for (int x = 3 * atom; x < 3 * atom + 3; ++x) {
                re += e[x].x * f[x].x + e[x].y * f[x].y;
                im += e[x].x * f[x].y - e[x].y * f[x].x;
            }
            sum += variances[atom] * (re * re + im * im);
        }
    }
    out[i] = sum;
}

// The rates (b, count) of the modes of q by each point, and where asked for
// the coupling (count, b, b) in place of the strengths.
__global__ void mass_rates(std::int64_t count, int b, double scale, const int* where,
                           const double* times, const double* levels, const double* frequencies,
                           const double* weights, double* strengths, bool coupled, double* out) {
    const std::int64_t i = thread_index();
    if (i >= count * b) return;
    const int l = static_cast<int>(i / count);
    const std::int64_t k = i % count;
    const double* theirs = frequencies + static_cast<std::int64_t>(where[k]) * b;
    double sum = 0.0;
    for (int m = 0; m < b; ++m) {
        const std::int64_t at = (k * b + l) * b + m;
        const double rate = scale * times[k] * weights[at] * strengths[at];
        sum += rate;
        if (coupled) strengths[at] = levels[l] * rate * theirs[m];
    }
    out[i] = levels[l] * levels[l] * sum;
}

// ----------------------------------------------------------- four phonons

// Cells of so many modes at most have a thread for each lane, and so many
// temperatures are summed by a thread.
constexpr int kSmall = 6, kTemperatures = 8;

// The quadruplets of a batch, count of them, and lanes (l, m), l from first to
// first + wide; as QuarticMesh of analysis/four_phonon.h.
struct FourPhonons {
    std::int64_t count;
    int b, first, wide, q;
    std::int64_t points;
    int temperatures;
    double live, same, sigma, unit;
    const double *changes, *frequencies, *occupations;
    const int *q1, *q2, *q3, *times;
};

// The sum of the products of two rows.
template <class Real>
__device__ __forceinline__ Complex<Real> product(const Complex<Real>* x, const Complex<Real>* y,
                                                 int n) {
    Real re = Real(0), im = Real(0);
    for (int j = 0; j < n; ++j) {
        re += x[j].x * y[j].x - x[j].y * y[j].y;
        im += x[j].x * y[j].y + x[j].y * y[j].x;
    }
    return {re, im};
}

// The squares of the widths, and the energies as of the kernel of the
// processor, of one mode of each wave vector; and from these the factors of the
// occupations.
struct FourModes {
    double wide[4], apart[8];
    __device__ FourModes(const FourPhonons& a, double w0, double w1, double w2, double w3,
                         std::int64_t at1, std::int64_t at2, std::int64_t at3) {
        if (a.changes == nullptr) {
            for (double& x : wide) x = a.sigma * a.sigma;
        } else {
            const double* x = a.changes + 4 * at1;
            const double* y = a.changes + 4 * at2;
            const double* z = a.changes + 4 * at3;
            const double xy = x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
            const double xz = x[0] * z[0] + x[1] * z[1] + x[2] * z[2];
            const double yz = y[0] * z[0] + y[1] * z[1] + y[2] * z[2];
            const double all = x[3] + y[3] + z[3];
            const double square[4] = {all - xy - xz - yz, all + xy + xz - yz, all + xy - xz + yz,
                                      all - xy + xz + yz};
            for (int k = 0; k < 4; ++k) {
                wide[k] = a.sigma * a.sigma + 4.0 / 3.0 * fmax(square[k], 0.0);
            }
        }
        apart[0] = apart[4] = w0 - w1 - w2 - w3;
        apart[1] = w0 + w1 - w2 - w3;
        apart[2] = w0 - w1 + w2 - w3;
        apart[3] = w0 - w1 - w2 + w3;
        apart[5] = w0 - w1 + w2 + w3;
        apart[6] = w0 + w1 - w2 + w3;
        apart[7] = w0 + w1 + w2 - w3;
    }
    __device__ bool within(int k) const {
        return apart[k] * apart[k] < analysis::kReach * analysis::kReach * wide[k % 4];
    }
    __device__ bool near() const {
        bool any = false;
        for (int k = 0; k < 8; ++k) any |= within(k);
        return any;
    }
    __device__ void forward(const FourPhonons& a, std::int64_t k, double w0, double w1, double w2,
                            double w3) {
        const auto alike = [&](double x, double y) { return fabs(x - y) < a.same; };
        const bool one = a.q1[k] == a.q && alike(w1, w0) && alike(w2, w3);
        const bool two = a.q2[k] == a.q && alike(w2, w0) && alike(w3, w1);
        const bool three = a.q3[k] == a.q && alike(w3, w0) && alike(w2, w1);
        if (two || three) apart[1] = 1e150;
        if (one || three) apart[2] = 1e150;
        if (one || two) apart[3] = 1e150;
    }
    __device__ void factors(double* f) const {
        double d[4] = {0.0, 0.0, 0.0, 0.0};
        for (int k = 0; k < 8; ++k) {
            if (k == 4 || !within(k)) continue;
            const double over = 1.0 / wide[k % 4];
            d[k % 4] += 0.3989422804014327 * sqrt(over) * exp(-0.5 * apart[k] * apart[k] * over);
        }
        f[0] = 2.0 * (d[0] + d[1] + d[2] + d[3]);
        f[1] = 0.5 * (d[0] + d[1] - d[2] - d[3]);
        f[2] = 0.5 * (d[0] - d[1] + d[2] - d[3]);
        f[3] = 0.5 * (d[0] - d[1] - d[2] + d[3]);
    }
};

// The fourth order constants with the modes of q from first on, conjugate:
// (wide, triples, 27), the axes of d, c and b, the last fastest.
__global__ void fold_sets(std::int64_t triples, Mesh mesh, int q, int first, int wide, int b,
                          const double2* roots, const std::int64_t* starts, const int* atoms,
                          const int* steps, const double* values, const Complex<double>* vectors,
                          Complex<double>* out) {
    const std::int64_t i = thread_index();
    if (i >= triples * wide * 27) return;
    const int axes = static_cast<int>(i % 27);
    const std::int64_t triple = i / 27 % triples, l = first + i / 27 / triples;
    const int from = (axes % 3 * 3 + axes / 3 % 3) * 3 + axes / 9;
    int g[3];
    mesh.point(q, g);
    double re = 0.0, im = 0.0;
    for (std::int64_t s = starts[triple]; s < starts[triple + 1]; ++s) {
        const double2 phase = roots[mesh.phase(g, steps + 3 * s)];
        const Complex<double>* e = vectors + (static_cast<std::int64_t>(q) * b + l) * b + 3 * atoms[s];
        double x = 0.0, y = 0.0;
        for (int alpha = 0; alpha < 3; ++alpha) {
            const double value = values[81 * s + 27 * alpha + from];
            x += value * e[alpha].x;
            y -= value * e[alpha].y;
        }
        re += phase.x * x - phase.y * y;
        im += phase.x * y + phase.y * x;
    }
    out[i] = {re, im};
}

// These with the modes of each point q1 of firsts and its phases: (firsts,
// lanes, 9, bonds), as fold_groups.
template <class Real>
__global__ void fold_firsts(int firsts, int wide, int b, int bonds, std::int64_t triples,
                            Mesh mesh, const int* where, const double2* roots,
                            const std::int64_t* starts, const int* atoms, const int* steps,
                            const Complex<double>* folded, const Complex<double>* vectors,
                            Complex<Real>* out) {
    const std::int64_t i = thread_index();
    if (i >= static_cast<std::int64_t>(firsts) * wide * b * 9 * bonds) return;
    const int bond = static_cast<int>(i % bonds), axes = static_cast<int>(i / bonds % 9);
    const std::int64_t lane = i / bonds / 9;
    const int m = static_cast<int>(lane % b), l = static_cast<int>(lane / b % wide);
    const int q1 = where[lane / b / wide];
    int g[3];
    mesh.point(q1, g);
    const Complex<double>* e = vectors + (static_cast<std::int64_t>(q1) * b + m) * b;
    double re = 0.0, im = 0.0;
    for (std::int64_t t = starts[bond]; t < starts[bond + 1]; ++t) {
        const double2 phase = roots[mesh.phase(g, steps + 3 * t)];
        const Complex<double>* v = folded + (l * triples + t) * 27 + 3 * axes;
        double x = 0.0, y = 0.0;
        for (int beta = 0; beta < 3; ++beta) {
            const Complex<double> f = e[3 * atoms[t] + beta];
            x += f.x * v[beta].x - f.y * v[beta].y;
            y += f.x * v[beta].y + f.y * v[beta].x;
        }
        re += phase.x * x - phase.y * y;
        im += phase.x * y + phase.y * x;
    }
    out[i] = {static_cast<Real>(re), static_cast<Real>(im)};
}

// Marks the tiles (k, l, m, tile of n, tile of p) of modes n of q2 and p of q3
// that a Gaussian reaches.
__global__ void find_reached(FourPhonons a, int tile, int across, std::uint8_t* busy) {
    const std::int64_t i = thread_index();
    const int b = a.b;
    if (i >= a.count * a.wide * b * b * b) return;
    const int p = static_cast<int>(i % b), n = static_cast<int>(i / b % b);
    const int m = static_cast<int>(i / b / b % b), l = static_cast<int>(i / b / b / b % a.wide);
    const std::int64_t k = i / b / b / b / a.wide;
    const std::int64_t at1 = static_cast<std::int64_t>(a.q1[k]) * b + m;
    const std::int64_t at2 = static_cast<std::int64_t>(a.q2[k]) * b + n;
    const std::int64_t at3 = static_cast<std::int64_t>(a.q3[k]) * b + p;
    const double w0 = a.frequencies[static_cast<std::int64_t>(a.q) * b + a.first + l];
    const double w1 = a.frequencies[at1], w2 = a.frequencies[at2], w3 = a.frequencies[at3];
    if (!(w0 > a.live && w1 > a.live && w2 > a.live && w3 > a.live)) return;
    if (FourModes(a, w0, w1, w2, w3, at1, at2, at3).near()) {
        busy[(((k * a.wide + l) * b + m) * across + n / tile) * across + p / tile] = 1;
    }
}

// The sums (T, wide, count, b) over the modes of q2 and q3 of each lane, a
// thread for each and for kTemperatures: with the strengths (k, l, m, n, p) of
// ToStrength, or for none, of cells of kSmall modes at most, with those that the
// thread computes from the constants of fold_firsts.
template <class Real>
__global__ void sum_four(FourPhonons a, const double* strength, int bonds, const int* pairs,
                         const Complex<Real>* phases, const Complex<Real>* folded,
                         const int* which, const Complex<Real>* vectors, double* out) {
    const std::int64_t i = thread_index();
    const int b = a.b;
    const std::int64_t lanes = static_cast<std::int64_t>(a.wide) * b, items = a.count * lanes;
    const int from = static_cast<int>(i / items) * kTemperatures;
    if (from >= a.temperatures) return;
    const int to = min(from + kTemperatures, a.temperatures);
    const std::int64_t item = i % items, k = item / lanes;
    const int m = static_cast<int>(item % b), l = static_cast<int>(item / b % a.wide);
    const std::int64_t at0 = static_cast<std::int64_t>(a.q) * b + a.first + l;
    const std::int64_t at1 = static_cast<std::int64_t>(a.q1[k]) * b + m;
    const std::int64_t at2 = static_cast<std::int64_t>(a.q2[k]) * b;
    const std::int64_t at3 = static_cast<std::int64_t>(a.q3[k]) * b;
    const double w0 = a.frequencies[at0], w1 = a.frequencies[at1];
    const bool forward = a.q1[k] == a.q || a.q2[k] == a.q || a.q3[k] == a.q;
    double sum[kTemperatures] = {}, first[kTemperatures] = {};
    if (w0 > a.live && w1 > a.live) {
        for (int t = from; t < to; ++t) {
            first[t - from] = a.occupations[t * a.points * b + at1] + 0.5;
        }
        Complex<Real> own[kSmall * kSmall], half[kSmall];
        bool summed = false;
        for (int n = 0; n < b; ++n) {
            const double w2 = a.frequencies[at2 + n];
            if (!(w2 > a.live)) continue;
            bool halved = false;
            for (int p = 0; p < b; ++p) {
                const double w3 = a.frequencies[at3 + p];
                double s = 0.0;
                if (strength != nullptr) {
                    s = strength[(item * b + n) * b + p];
                    if (s == 0.0) continue;
                }
                if (!(w3 > a.live)) continue;
                FourModes modes(a, w0, w1, w2, w3, at1, at2 + n, at3 + p);
                if (forward) modes.forward(a, k, w0, w1, w2, w3);
                if (!modes.near()) continue;
                if (strength == nullptr) {
                    if (!summed) {
                        const Complex<Real>* x = phases + k * bonds;
                        const Complex<Real>* f = folded + (which[k] * lanes + item % lanes) * 9 * bonds;
                        for (int e = 0; e < b * b; ++e) {
                            const int row = e / b, column = e % b;
                            const int pair = row / 3 * (b / 3) + column / 3;
                            const Complex<Real>* y = f + (row % 3 * 3 + column % 3) * bonds;
                            Real re = Real(0), im = Real(0);
                            for (int bond = pairs[pair]; bond < pairs[pair + 1]; ++bond) {
                                re += x[bond].x * y[bond].x - x[bond].y * y[bond].y;
                                im += x[bond].x * y[bond].y + x[bond].y * y[bond].x;
                            }
                            own[e] = {re, im};
                        }
                        summed = true;
                    }
                    if (!halved) {
                        const Complex<Real>* e = vectors + (at2 + n) * b;
                        for (int row = 0; row < b; ++row) half[row] = product(own + row * b, e, b);
                        halved = true;
                    }
                    const Complex<Real> phi = product(half, vectors + (at3 + p) * b, b);
                    const double re = phi.x, im = phi.y;
                    s = a.unit * (re * re + im * im) / (w2 * w3);
                }
                double f[4];
                modes.factors(f);
                for (int t = from; t < to; ++t) {
                    const double one = first[t - from];
                    const double two = a.occupations[t * a.points * b + at2 + n] + 0.5;
                    const double three = a.occupations[t * a.points * b + at3 + p] + 0.5;
                    sum[t - from] +=
                        s * (two * (one * three * f[0] + f[2]) + one * f[1] + three * f[3]);
                }
            }
        }
    }
    for (int t = from; t < to; ++t) {
        const double over = w1 * w0 * (1.0 + 2.0 * a.occupations[t * a.points * b + at0]);
        const double x = sum[t - from];
        out[(static_cast<std::int64_t>(t) * a.wide + l) * a.count * b + k * b + m] =
            x == 0.0 ? 0.0 : x * a.times[k] / over;
    }
}

// ------------------------------------------------------- collision matrix

// Takes the coupling (count, T or 1, b, b) of the modes of a slot to those of
// points away from its rows (T, 3 b, size), averaged over modes of one
// frequency: of the triplets members, from starts[g] to starts[g + 1] those to
// points of the slot others[g], with their factors and rotations (count, 9).
struct Collisions {
    int groups, b, temperatures, own;  // own: of the coupling, T or 1
    int point;                         // of the slot
    std::int64_t size, stride;         // of a row; from a temperature to the next
    const int *members, *starts, *others, *irreducible;
    const double *turns, *coupling;
    const int *begins, *ends;
    double* rows;
};

__global__ void take_coupling(Collisions a) {
    const std::int64_t i = thread_index();
    const int b = a.b;
    if (i >= static_cast<std::int64_t>(a.temperatures) * a.groups * b * b * 3) return;
    const int x = static_cast<int>(i % 3), m = static_cast<int>(i / 3 % b);
    const int l = static_cast<int>(i / 3 / b % b);
    const int g = static_cast<int>(i / 3 / b / b % a.groups);
    const std::int64_t t = i / 3 / b / b / a.groups;
    const std::int64_t here = static_cast<std::int64_t>(a.point) * b;
    const std::int64_t there = static_cast<std::int64_t>(a.irreducible[a.others[g]]) * b;
    const int l0 = a.begins[here + l], l1 = a.ends[here + l];
    const int m0 = a.begins[there + m], m1 = a.ends[there + m];
    double sum[3] = {0.0, 0.0, 0.0};
    for (int at = a.starts[g]; at < a.starts[g + 1]; ++at) {
        const std::int64_t k = a.members[at];
        const double* coupling = a.coupling + (k * a.own + (a.own > 1 ? t : 0)) * b * b;
        double mean = 0.0;
        for (int r = l0; r < l1; ++r) {
            for (int c = m0; c < m1; ++c) mean += coupling[r * b + c];
        }
        for (int y = 0; y < 3; ++y) sum[y] += mean * a.turns[9 * k + 3 * x + y];
    }
    double* row = a.rows + t * a.stride + (3 * l + x) * a.size +
                  (static_cast<std::int64_t>(a.others[g]) * b + m) * 3;
    const int members = (l1 - l0) * (m1 - m0);
    for (int y = 0; y < 3; ++y) row[y] -= sum[y] / members;
}

__global__ void mean_with_transpose(std::int64_t size, std::int64_t from, double* matrix) {
    const std::int64_t j = thread_index(), i = from + blockIdx.y;
    if (j >= i) return;
    double &a = matrix[i * size + j], &b = matrix[j * size + i];
    a = b = 0.5 * (a + b);
}

__global__ void matrix_times(std::int64_t size, const double* matrix, const double* x, double* y) {
    __shared__ double shared[kBlock];
    const double* row = matrix + blockIdx.x * size;
    double sum = 0.0;
    for (std::int64_t j = threadIdx.x; j < size; j += kBlock) sum += row[j] * x[j];
    sum = block_sum(sum, shared);
    if (threadIdx.x == 0) y[blockIdx.x] = sum;
}

std::vector<int> narrow(const std::int64_t* values, std::int64_t n) {
    return std::vector<int>(values, values + n);
}

// The steps of the phases of cells along each component of a point.
std::vector<int> phase_steps(const std::int64_t* cells, std::int64_t count,
                             const std::int64_t* counts, int period) {
    std::vector<int> out(3 * static_cast<std::size_t>(count));
    for (std::size_t i = 0; i < out.size(); ++i) {
        const std::int64_t c = counts[i % 3];
        out[i] = static_cast<int>((cells[i] % c + c) % c * (period / c));
    }
    return out;
}

template <class T>
void send(Buffer<T>& buffer, const std::vector<T>& values) {
    buffer.upload(values.data(), values.size());
}

// Parts of one piece of memory, one after the other, each aligned.
class Parts {
public:
    explicit Parts(char* data) : data_(data) {}
    template <class T>
    T* take(std::int64_t n) {
        T* part = reinterpret_cast<T*>(data_ + used_);
        used_ += bytes<T>(n);
        return part;
    }
    template <class T>
    static std::int64_t bytes(std::int64_t n) {
        return (n * static_cast<std::int64_t>(sizeof(T)) + 63) / 64 * 64;
    }

private:
    char* data_;
    std::int64_t used_ = 0;
};

}  // namespace

// What does not depend on the precision of the contractions.
struct PhononScattering::Impl {
    virtual ~Impl() = default;
    virtual void scatter(std::int64_t slot, std::int64_t count, const std::int64_t* second,
                         const std::int64_t* third, const double* times) = 0;
    virtual void scatter_four(std::int64_t slot, std::int64_t count,
                              const std::int32_t* quadruplets, const std::int32_t* times) = 0;

    Impl(const PhononMesh& in, const CollisionLayout* layout, double scale);
    void scatter_masses(std::int64_t slot, std::int64_t count, const std::int64_t* points,
                        const double* times, double beside);
    void hold_matrix(std::int64_t least, std::int64_t most);
    void weigh(std::int64_t slot, std::int64_t count, int first, int wide, const int* one,
               const int* two, const double* levels, double factor, Weights& w, double* stars,
               Task* tasks);
    void average(std::int64_t count, int planes, int depth, std::int64_t plane, const int* rows,
                 int row, const int* columns, double* values, std::uint8_t* busy);
    void take(std::int64_t slot, std::int64_t count, const std::int64_t* points,
              const double* factors, const double* coupling, int own);
    bool any_run(const std::int64_t* at, std::int64_t count) const {
        return std::any_of(at, at + count, [&](std::int64_t q) {
            return run_[static_cast<std::size_t>(q)] != 0;
        });
    }
    std::int64_t star_bytes(std::int64_t count) const {
        return Parts::bytes<double>(count * std::max(star_points_, 1) * b_);
    }
    // The most tasks of the weights of some pairs of modes.
    std::int64_t most_tasks(std::int64_t pairs, int deltas, int wide) const {
        return gaussian_ ? 0 : pairs * deltas * ((wide + kLevels - 1) / kLevels);
    }

    std::int64_t points_, slots_, temperatures_;
    int b_;
    double live_, same_, sigma_, scale_;
    bool direct_, gaussian_, keeps_ = false;
    Tiles tiles_;
    Mesh mesh_{};
    std::vector<std::int64_t> irreducible_;
    std::vector<double> host_levels_;  // (Q, b)
    std::vector<char> run_;            // (N) whether modes of one frequency are there
    Buffer<double> frequencies_, occupations_, variances_, levels_, beside_;
    Buffer<Complex<double>> vectors_;
    Buffer<int> begins_, ends_, irreducible_there_;
    // the tetrahedra
    int star_points_ = 0, tetrahedra_ = 0;
    Buffer<int> ahead_;
    Buffer<unsigned> corners_, found_;
    Buffer<double> tetrahedron_times_;
    // of a batch
    Buffer<int> second_, third_, members_, starts_, others_;
    Buffer<double> times_, turns_there_;
    Buffer<char> work_;
    std::int64_t work_bytes_ = 0, at_once_ = 1;
    // the results
    Buffer<double> rates_, four_rates_, mass_rates_, matrix_, x_, y_;
    std::vector<std::int64_t> slot_of_;
    std::vector<double> turns_, roots_;
    std::int64_t size_ = 0;
};

PhononScattering::Impl::Impl(const PhononMesh& in, const CollisionLayout* layout, double scale)
    : points_(in.points),
      slots_(in.slots),
      temperatures_(in.temperatures),
      b_(static_cast<int>(in.modes)),
      live_(in.live),
      same_(in.same),
      sigma_(in.sigma),
      scale_(scale),
      direct_(layout != nullptr),
      gaussian_(in.star == nullptr),
      tiles_(b_),
      irreducible_(in.irreducible, in.irreducible + in.slots),
      run_(static_cast<std::size_t>(in.points), 0) {
    const auto b = static_cast<std::size_t>(b_);
    const auto n = static_cast<std::size_t>(points_);
    std::int64_t period = 1;
    for (int d = 0; d < 3; ++d) {
        mesh_.counts[d] = static_cast<int>(in.bonds.counts[d]);
        period = std::lcm(period, in.bonds.counts[d]);
    }
    if (period > 0x7fffffff || points_ > 0x7fffffff) {
        throw std::invalid_argument("phonon scattering: too many wave vectors");
    }
    mesh_.period = static_cast<int>(period);
    frequencies_.upload(in.frequencies, n * b);
    vectors_.upload(reinterpret_cast<const Complex<double>*>(in.vectors), n * b * b);
    occupations_.upload(in.occupations, static_cast<std::size_t>(temperatures_) * n * b);
    if (in.variances != nullptr) variances_.upload(in.variances, b / 3);
    for (const std::int64_t q : irreducible_) {
        host_levels_.insert(host_levels_.end(), in.frequencies + q * b_,
                            in.frequencies + (q + 1) * b_);
    }
    std::vector<int> begins(n * b), ends(n * b);
    for (std::size_t q = 0; q < n; ++q) {
        const double* f = in.frequencies + q * b;
        for (std::size_t from = 0; from < b;) {
            std::size_t to = from + 1;
            while (to < b && f[to] - f[to - 1] < in.degenerate) ++to;
            if (to - from > 1) run_[q] = 1;
            for (std::size_t m = from; m < to; ++m) {
                begins[q * b + m] = static_cast<int>(from);
                ends[q * b + m] = static_cast<int>(to);
            }
            from = to;
        }
    }
    send(begins_, begins);
    send(ends_, ends);
    if (!gaussian_) {
        const analysis::TetrahedronStar& star = *in.star;
        star_points_ = static_cast<int>(star.points);
        tetrahedra_ = static_cast<int>(star.count);
        std::vector<int> ahead(3 * static_cast<std::size_t>(star.points));
        for (std::size_t p = 0; p < ahead.size(); ++p) {
            const std::int64_t c = star.counts[p % 3];
            ahead[p] = static_cast<int>(((star.steps[p] % c) + c) % c);
        }
        send(ahead_, ahead);
        std::vector<unsigned> corners(static_cast<std::size_t>(star.count), 0);
        if (star.points > 256) {
            throw std::invalid_argument("phonon scattering: too many points around the tetrahedra");
        }
        for (std::size_t c = 0; c < 4 * corners.size(); ++c) {
            corners[c / 4] |= static_cast<unsigned>(star.corners[c]) << (8 * (c % 4));
        }
        send(corners_, corners);
        std::vector<double> times(star.times, star.times + star.count);
        const double all = std::accumulate(times.begin(), times.end(), 0.0);
        for (double& t : times) t *= 4.0 / all;
        send(tetrahedron_times_, times);
    }
    const std::size_t modes = static_cast<std::size_t>(slots_) * b;
    rates_.resize(static_cast<std::size_t>(temperatures_) * modes);
    rates_.zero();
    if (in.quartic != nullptr) {
        four_rates_.resize(static_cast<std::size_t>(temperatures_) * modes);
        four_rates_.zero();
    }
    mass_rates_.resize(modes);
    mass_rates_.zero();
    if (direct_) {
        slot_of_.assign(layout->slots, layout->slots + points_);
        turns_.assign(layout->turns, layout->turns + 9 * points_);
        roots_.assign(layout->roots, layout->roots + slots_);
        send(irreducible_there_, narrow(in.irreducible, slots_));
        size_ = 3 * slots_ * b_;
    }
}

// The matrix, all of it where that leaves the bytes least of most or, for 0, of
// the free memory; else the rows of one slot.
void PhononScattering::Impl::hold_matrix(std::int64_t least, std::int64_t most) {
    if (!direct_) return;
    const auto all = static_cast<double>(temperatures_) * static_cast<double>(size_) *
                     static_cast<double>(size_) * 8.0;
    auto room = static_cast<double>(free_memory().room);
    if (most > 0) room = std::min(room, static_cast<double>(most));
    keeps_ = all + static_cast<double>(least) < room;
    matrix_.resize(static_cast<std::size_t>(temperatures_ * size_ * (keeps_ ? size_ : 3 * b_)));
    matrix_.zero();
}

// The weights of the points one and two for levels, by tetrahedra or Gaussians,
// added to those of w; stars, memory for twice star_bytes, tasks for
// most_tasks.
void PhononScattering::Impl::weigh(std::int64_t slot, std::int64_t count, int first, int wide,
                                   const int* one, const int* two, const double* levels,
                                   double factor, Weights& w, double* stars, Task* tasks) {
    const double* own = &host_levels_[static_cast<std::size_t>(slot * b_)];
    w.count = count;
    w.modes = b_;
    w.columns = two == nullptr ? 1 : b_;
    w.first = first;
    w.wide = wide;
    w.start = static_cast<int>(std::upper_bound(own, own + b_, live_) - own);
    w.levels = levels;
    w.factor = factor;
    const int points = gaussian_ ? 1 : star_points_;
    static const int nowhere[3] = {0, 0, 0};
    if (gaussian_ && ahead_.size() == 0) ahead_.upload(nowhere, 3);
    w.one = stars;
    w.two = two == nullptr ? nullptr : stars + star_bytes(count) / 8;
    for (int side = 0; side < (two == nullptr ? 1 : 2); ++side) {
        star_frequencies<<<grid_of(count * points * b_), kBlock>>>(
            count, points, b_, mesh_, ahead_.data(), side == 1, side == 0 ? one : two,
            frequencies_.data(), stars + side * (star_bytes(count) / 8));
        MDAPY_LAUNCHED();
    }
    const std::int64_t pairs = count * b_ * w.columns;
    if (gaussian_) {
        gaussian_weights<<<grid_of(pairs), kBlock>>>(w, sigma_);
        MDAPY_LAUNCHED();
        return;
    }
    if (most_tasks(pairs, 3, wide) > 0xffffffff) {
        throw std::invalid_argument("phonon scattering: too many modes");
    }
    found_.resize(1);
    found_.zero();
    find_tasks<<<grid_of(pairs), kBlock>>>(w, star_points_, tasks, found_.data());
    MDAPY_LAUNCHED();
    unsigned found = 0;
    found_.download(&found, 1);
    if (found == 0) return;
    unsigned threads = 64;  // with the values of the points of each in shared memory
    while (threads * static_cast<unsigned>(star_points_) * 8 > 32768) threads /= 2;
    tetrahedron_weights<<<(found - 1) / threads + 1, threads,
                          static_cast<std::size_t>(threads) * star_points_ * sizeof(double)>>>(
        w, star_points_, tetrahedra_, corners_.data(), tetrahedron_times_.data(), same_, tasks,
        found);
    MDAPY_LAUNCHED();
}

void PhononScattering::Impl::average(std::int64_t count, int planes, int depth,
                                     std::int64_t plane, const int* rows, int row,
                                     const int* columns, double* values, std::uint8_t* busy) {
    const Means a{count, planes, depth, b_, plane, rows, columns, row,
                  begins_.data(), ends_.data(), values, busy, tiles_.tile, tiles_.across};
    average_runs<<<grid_of(count * b_ * b_), kBlock>>>(a);
    MDAPY_LAUNCHED();
}

// Takes the coupling to points, times the factor of each, from the matrix.
void PhononScattering::Impl::take(std::int64_t slot, std::int64_t count,
                                  const std::int64_t* points, const double* factors,
                                  const double* coupling, int own) {
    const auto k = static_cast<std::size_t>(count);
    std::vector<int> members(k), starts, others;
    std::iota(members.begin(), members.end(), 0);
    const auto slot_at = [&](int i) { return slot_of_[static_cast<std::size_t>(points[i])]; };
    std::stable_sort(members.begin(), members.end(),
                     [&](int i, int j) { return slot_at(i) < slot_at(j); });
    for (std::size_t i = 0; i < k; ++i) {
        const auto other = static_cast<int>(slot_at(members[i]));
        if (others.empty() || others.back() != other) {
            starts.push_back(static_cast<int>(i));
            others.push_back(other);
        }
    }
    starts.push_back(static_cast<int>(k));
    const std::int64_t q = irreducible_[static_cast<std::size_t>(slot)];
    const double* here = &turns_[static_cast<std::size_t>(9 * q)];
    std::vector<double> turns(9 * k);
    for (std::size_t i = 0; i < k; ++i) {
        const double* there = &turns_[static_cast<std::size_t>(9 * points[i])];
        const double factor = factors[i] * roots_[static_cast<std::size_t>(slot)] /
                              roots_[static_cast<std::size_t>(slot_at(static_cast<int>(i)))];
        for (std::size_t x = 0; x < 3; ++x) {
            for (std::size_t y = 0; y < 3; ++y) {
                double sum = 0.0;
                for (std::size_t z = 0; z < 3; ++z) sum += here[3 * x + z] * there[3 * z + y];
                turns[9 * i + 3 * x + y] = factor * sum;
            }
        }
    }
    send(members_, members);
    send(starts_, starts);
    send(others_, others);
    send(turns_there_, turns);
    Collisions a{};
    a.groups = static_cast<int>(others.size());
    a.b = b_;
    a.temperatures = static_cast<int>(temperatures_);
    a.own = own;
    a.point = static_cast<int>(q);
    a.size = size_;
    a.stride = size_ * (keeps_ ? size_ : 3 * b_);
    a.members = members_.data();
    a.starts = starts_.data();
    a.others = others_.data();
    a.irreducible = irreducible_there_.data();
    a.turns = turns_there_.data();
    a.coupling = coupling;
    a.begins = begins_.data();
    a.ends = ends_.data();
    a.rows = matrix_.data() + (keeps_ ? slot * 3 * b_ * size_ : 0);
    const std::int64_t threads = temperatures_ * a.groups * b_ * b_ * 3;
    take_coupling<<<grid_of(threads), kBlock>>>(a);
    MDAPY_LAUNCHED();
}

void PhononScattering::Impl::scatter_masses(std::int64_t slot, std::int64_t count,
                                            const std::int64_t* points, const double* times,
                                            double beside) {
    const std::int64_t bb = static_cast<std::int64_t>(b_) * b_;
    const auto needed = [&](std::int64_t k) {
        return star_bytes(k) + 2 * Parts::bytes<double>(k * bb) + Parts::bytes<double>(k * b_) +
               Parts::bytes<Task>(most_tasks(k * b_, 1, b_));
    };
    const std::int64_t most = std::max<std::int64_t>(work_bytes_ / needed(1), 1);
    const std::int64_t q = irreducible_[static_cast<std::size_t>(slot)];
    std::vector<double> levels(host_levels_.begin() + slot * b_,
                               host_levels_.begin() + (slot + 1) * b_);
    send(levels_, levels);
    std::vector<double> near;  // below, then above
    for (const double side : {-beside, beside}) {
        for (const double level : levels) near.push_back(level + side);
    }
    send(beside_, near);
    work_.resize(static_cast<std::size_t>(std::max(work_bytes_, needed(std::min(count, most)))));
    for (std::int64_t from = 0; from < count; from += most) {
        const std::int64_t k = std::min(most, count - from);
        send(second_, narrow(points + from, k));
        times_.upload(times + from, static_cast<std::size_t>(k));
        Parts parts(work_.data());
        double* weights = parts.take<double>(k * bb);
        double* strengths = parts.take<double>(k * bb);
        double* sums = parts.take<double>(k * b_);
        double* stars = parts.take<double>(k * std::max(star_points_, 1) * b_);
        Task* tasks = parts.take<Task>(most_tasks(k * b_, 1, b_));
        MDAPY_CUDA(cudaMemset(weights, 0, static_cast<std::size_t>(k * bb) * sizeof(double)));
        Weights w{};
        w.values = weights;
        if (gaussian_) {
            weigh(slot, k, 0, b_, second_.data(), nullptr, levels_.data(), 1.0, w, stars,
                  tasks);
        } else {
            weigh(slot, k, 0, b_, second_.data(), nullptr, beside_.data(), 0.5, w, stars,
                  tasks);
            weigh(slot, k, 0, b_, second_.data(), nullptr, beside_.data() + b_, 0.5, w, stars,
                  tasks);
        }
        const bool runs = any_run(&q, 1) || any_run(points + from, k);
        if (runs) average(k, 1, 1, 0, nullptr, static_cast<int>(q), second_.data(), weights, nullptr);
        mass_strengths<<<grid_of(k * bb), kBlock>>>(k, b_, static_cast<int>(q), live_,
                                                    second_.data(), frequencies_.data(),
                                                    vectors_.data(), variances_.data(), weights,
                                                    strengths);
        MDAPY_LAUNCHED();
        if (runs) average(k, 1, 1, 0, nullptr, static_cast<int>(q), second_.data(), strengths, nullptr);
        mass_rates<<<grid_of(k * b_), kBlock>>>(
            k, b_, kPi / 4.0 / static_cast<double>(points_), second_.data(), times_.data(),
            levels_.data(), frequencies_.data(), weights, strengths, direct_, sums);
        MDAPY_LAUNCHED();
        add_sums<<<static_cast<unsigned>(b_), kBlock>>>(k, b_, 0, sums,
                                                        mass_rates_.data() + slot * b_);
        MDAPY_LAUNCHED();
        if (direct_) {
            const std::vector<double> ones(static_cast<std::size_t>(k), 1.0);
            take(slot, k, points + from, ones.data(), strengths, 1);
        }
    }
}

template <class Real>
struct PhononScattering::Kernels final : PhononScattering::Impl {
    Kernels(const PhononMesh& in, const CollisionLayout* layout, double scale, std::int64_t most);
    void scatter(std::int64_t slot, std::int64_t count, const std::int64_t* second,
                 const std::int64_t* third, const double* times) override;
    void scatter_four(std::int64_t slot, std::int64_t count, const std::int32_t* quadruplets,
                      const std::int32_t* times) override;
    void take_quartic(const PhononMesh& in, double longest);
    std::int64_t for_first(int wide) const {
        return static_cast<std::int64_t>(wide) * b_ * 9 * four_.bonds *
               static_cast<std::int64_t>(sizeof(Complex<Real>));
    }
    std::int64_t for_quadruplet(int wide) const;
    void fold(std::int64_t q, int first, int wide);
    std::int64_t needed(std::int64_t count, int wide) const;
    const Complex<Real>* vectors() const {
        if constexpr (std::is_same_v<Real, double>) {
            return vectors_.data();
        } else {
            return narrowed_.data();
        }
    }

    int bonds_ = 0, wide_ = 0;
    std::int64_t groups_ = 0;
    double unit_ = 1.0;  // of the strengths, where float needs values near one
    std::int64_t folded_q_ = -1;
    int folded_first_ = -1;
    Buffer<double2> roots_there_;
    Buffer<int> pairs_, bond_steps_, term_steps_, group_atoms_;
    Buffer<std::int64_t> group_starts_, bond_groups_;
    Buffer<double> values_;
    Buffer<Complex<Real>> narrowed_, grouped_, folded_;

    // the fourth order
    struct {
        bool there = false;
        int bonds = 0, wide = 0;
        std::int64_t triples = 0, folded_q = -1;
        int folded_first = -1;
        double sigma = 0.0, unit = 1.0;
        std::int64_t bytes = 0;  // for the quadruplets at once
        Buffer<double> changes, values;
        Buffer<int> pairs, bond_steps, seconds, triple_steps, atoms, set_steps;
        Buffer<std::int64_t> bond_starts, set_starts;
        Buffer<int> firsts, which, q1, q2, q3, times;
        Buffer<Complex<double>> folded;
    } four_;
};

template <class Real>
std::int64_t PhononScattering::Kernels<Real>::needed(std::int64_t k, int wide) const {
    const std::int64_t bb = static_cast<std::int64_t>(b_) * b_, all = k * wide * bb;
    const std::int64_t tiles = tiles_.across;
    return 3 * Parts::bytes<double>(all) + Parts::bytes<Task>(most_tasks(k * bb, 3, wide)) +
           Parts::bytes<std::uint8_t>(k * wide * tiles * tiles) + 2 * star_bytes(k) +
           Parts::bytes<Complex<Real>>(k * bonds_) + Parts::bytes<Complex<double>>(all) +
           Parts::bytes<Complex<Real>>(all) + Parts::bytes<double>(k * wide * temperatures_) +
           (direct_ ? 2 * Parts::bytes<double>(k * temperatures_ * bb) : 0);
}

template <class Real>
PhononScattering::Kernels<Real>::Kernels(const PhononMesh& in, const CollisionLayout* layout,
                                         double scale, std::int64_t most)
    : Impl(in, layout, scale) {
    const std::int64_t n = in.bonds.atoms;
    bonds_ = static_cast<int>(in.bonds.pair_offsets[n * n]);
    std::vector<double2> roots(static_cast<std::size_t>(mesh_.period));
    for (std::size_t k = 0; k < roots.size(); ++k) {
        const double angle = 2.0 * kPi * static_cast<double>(k) / static_cast<double>(mesh_.period);
        roots[k] = double2{std::cos(angle), std::sin(angle)};
    }
    send(roots_there_, roots);
    const auto steps = [&](const std::int64_t* cells, std::int64_t count) {
        return phase_steps(cells, count, in.bonds.counts, mesh_.period);
    };
    send(pairs_, narrow(in.bonds.pair_offsets, n * n + 1));
    send(bond_steps_, steps(in.bonds.steps, bonds_));
    const std::int64_t terms = in.terms.offsets[bonds_];
    send(term_steps_, steps(in.terms.cells, terms));
    std::vector<double> values(in.terms.values, in.terms.values + 27 * terms);
    double of_vectors = 1.0, longest = 1.0;
    if constexpr (!std::is_same_v<Real, double>) {
        double largest = 0.0;
        longest = 0.0;
        for (const double v : values) largest = std::max(largest, std::fabs(v));
        for (std::int64_t i = 0; i < points_ * b_ * b_; ++i) {
            longest = std::max(longest, std::abs(in.vectors[i]));
        }
        of_vectors = 1.0 / longest;
        if (largest > 0.0) {
            for (double& v : values) v /= largest;
            unit_ = std::pow(largest * std::pow(longest, 3), 2);
        }
    }
    send(values_, values);
    std::vector<std::int64_t> starts, of_bond{0};
    std::vector<int> atoms;
    for (std::int64_t bond = 0; bond < bonds_; ++bond) {
        for (std::int64_t t = in.terms.offsets[bond]; t < in.terms.offsets[bond + 1]; ++t) {
            const auto atom = static_cast<int>(in.terms.atoms[t]);
            if (t == in.terms.offsets[bond] || atoms.back() != atom) {
                starts.push_back(t);
                atoms.push_back(atom);
            }
        }
        of_bond.push_back(static_cast<std::int64_t>(atoms.size()));
    }
    groups_ = static_cast<std::int64_t>(atoms.size());
    starts.push_back(terms);
    send(group_starts_, starts);
    send(group_atoms_, atoms);
    send(bond_groups_, of_bond);
    if constexpr (!std::is_same_v<Real, double>) {
        const std::size_t size = static_cast<std::size_t>(points_ * b_) * static_cast<std::size_t>(b_);
        std::vector<Complex<Real>> narrowed(size);
        for (std::size_t i = 0; i < size; ++i) {
            narrowed[i] = {static_cast<Real>(of_vectors * in.vectors[i].real()),
                           static_cast<Real>(of_vectors * in.vectors[i].imag())};
        }
        send(narrowed_, narrowed);
    }
    grouped_.resize(27 * static_cast<std::size_t>(groups_));
    if (in.quartic != nullptr) take_quartic(in, longest);

    // the triplets of one q are half of the points and those that are their
    // own partners, eight at most
    const std::int64_t triplets = std::max<std::int64_t>((points_ + 8) / 2, 1);
    const auto folded = [&](int wide) {
        return static_cast<std::int64_t>(wide) * 9 * bonds_ *
               static_cast<std::int64_t>(sizeof(Complex<Real>));
    };
    const std::int64_t wish = needed(1, b_) + folded(b_);
    hold_matrix(std::min(wish, kMost / 8), most);
    const auto room = static_cast<std::int64_t>(free_memory().room);
    const std::int64_t bytes = std::min(room / 10 * 9, most > 0 ? most : kMost);
    wide_ = b_;
    while (wide_ > 1 && needed(1, wide_) + folded(wide_) > bytes) wide_ = (wide_ + 1) / 2;
    const std::int64_t left = bytes - folded(wide_);
    std::int64_t low = 1, high = triplets;
    while (low < high) {  // the most triplets that fit
        const std::int64_t middle = (low + high + 1) / 2;
        if (needed(middle, wide_) <= left) {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    at_once_ = low;
    folded_.resize(static_cast<std::size_t>(wide_) * 9 * static_cast<std::size_t>(bonds_));
    work_bytes_ = needed(low, wide_);
    if (four_.there) {
        four_.wide = b_;
        const auto least = [&] { return for_first(four_.wide) + for_quadruplet(four_.wide) + 512; };
        while (four_.wide > 1 && least() > bytes) four_.wide = (four_.wide + 1) / 2;
        const std::int64_t many = 2048 * for_first(four_.wide) + 1048576 * for_quadruplet(four_.wide);
        four_.bytes = std::max(least(), std::min(bytes, many));
        work_bytes_ = std::max(work_bytes_, four_.bytes);
    }
    work_.resize(static_cast<std::size_t>(work_bytes_));
}

// The constants with the modes of q from first on.
template <class Real>
void PhononScattering::Kernels<Real>::fold(std::int64_t q, int first, int wide) {
    if (folded_q_ == q && folded_first_ == first) return;
    if (bonds_ == 0) return;
    if (folded_q_ != q) {
        sum_groups<Real><<<grid_of(groups_ * 27), kBlock>>>(
            groups_, mesh_, static_cast<int>(q), roots_there_.data(), group_starts_.data(),
            term_steps_.data(), values_.data(), grouped_.data());
        MDAPY_LAUNCHED();
    }
    fold_groups<Real><<<grid_of(static_cast<std::int64_t>(wide) * 9 * bonds_), kBlock>>>(
        wide, bonds_, bond_groups_.data(), group_atoms_.data(), grouped_.data(),
        vectors() + (q * b_ + first) * b_, b_, folded_.data());
    MDAPY_LAUNCHED();
    folded_q_ = q;
    folded_first_ = first;
}

template <class Real>
void PhononScattering::Kernels<Real>::scatter(std::int64_t slot, std::int64_t count,
                                              const std::int64_t* second,
                                              const std::int64_t* third, const double* times) {
    if (count == 0) return;
    const std::int64_t q = irreducible_[static_cast<std::size_t>(slot)];
    const std::int64_t bb = static_cast<std::int64_t>(b_) * b_;
    const int across = tiles_.across;
    levels_.upload(&host_levels_[static_cast<std::size_t>(slot * b_)], static_cast<std::size_t>(b_));
    send(second_, narrow(second, count));
    send(third_, narrow(third, count));
    times_.upload(times, static_cast<std::size_t>(count));
    const bool runs = any_run(second, count) || any_run(third, count);
    double *to_second = nullptr, *to_third = nullptr;
    for (int first = 0; first < b_; first += wide_) {
        const int wide = std::min(wide_, b_ - first);
        const std::int64_t items = count * wide, all = items * bb;
        Parts parts(work_.data());
        if (direct_) {
            to_second = parts.take<double>(count * temperatures_ * bb);
            to_third = parts.take<double>(count * temperatures_ * bb);
        }
        auto* phases = parts.take<Complex<Real>>(count * bonds_);
        double* stars = parts.take<double>(count * std::max(star_points_, 1) * b_);
        parts.take<double>(count * std::max(star_points_, 1) * b_);
        double* sums = parts.take<double>(items * temperatures_);
        auto* busy = parts.take<std::uint8_t>(items * across * across);
        // tensor, and then the strengths in its place
        auto* tensor = parts.take<Complex<double>>(all);
        auto* half = parts.take<Complex<Real>>(all);
        double* weights = parts.take<double>(all);
        const std::int64_t plane = Parts::bytes<double>(all) / 8;
        for (int p = 1; p < 3; ++p) parts.take<double>(all);
        Task* tasks = parts.take<Task>(most_tasks(count * bb, 3, wide));

        MDAPY_CUDA(cudaMemset(weights, 0, static_cast<std::size_t>(3 * plane) * sizeof(double)));
        MDAPY_CUDA(cudaMemset(busy, 0, static_cast<std::size_t>(items * across * across)));
        Weights w{};
        w.values = weights;
        w.plane = plane;
        w.busy = busy;
        w.tile = tiles_.tile;
        w.across = across;
        weigh(slot, count, first, wide, second_.data(), third_.data(), levels_.data(), 1.0, w, stars,
              tasks);
        if (runs) average(count, 3, wide, plane, second_.data(), 0, third_.data(), weights, busy);

        fold(q, first, wide);
        if (first == 0 && bonds_ > 0) {
            bond_phases<Real><<<grid_of(count * bonds_), kBlock>>>(
                count, bonds_, mesh_, second_.data(), bond_steps_.data(), roots_there_.data(), phases);
            MDAPY_LAUNCHED();
        }
        auto* sum = reinterpret_cast<Complex<Real>*>(tensor);
        fourier<Real><<<grid_of(all), kBlock>>>(items, wide, b_, bonds_, pairs_.data(), phases,
                                                folded_.data(), nullptr, sum);
        MDAPY_LAUNCHED();
        launch_products<Real>(items, tiles_, b_,
                              ToHalf<Real>{wide, b_, tiles_.tile, across, second_.data(), sum, vectors(), busy, half});
        auto* strength = reinterpret_cast<double*>(tensor);
        launch_products<Real>(items, tiles_, b_,
                              ToStrength<Real>{wide, b_, tiles_.tile, across, live_, unit_, second_.data(), third_.data(),
                                               frequencies_.data(), half, vectors(), busy, strength});
        const Sums s{count, wide, first, b_, points_, strength, weights, plane, levels_.data(),
                     times_.data(), occupations_.data(), second_.data(), third_.data()};
        sum_rates<<<static_cast<unsigned>(temperatures_ * items), kBlock>>>(s, sums);
        MDAPY_LAUNCHED();
        add_sums<<<static_cast<unsigned>(temperatures_ * wide), kBlock>>>(
            count, wide, slots_ * b_, sums, rates_.data() + slot * b_ + first);
        MDAPY_LAUNCHED();
        if (direct_) {
            sum_coupling<<<grid_of(items * temperatures_ * b_), kBlock>>>(
                s, static_cast<int>(temperatures_), to_second, to_third);
            MDAPY_LAUNCHED();
        }
    }
    if (direct_) {
        std::vector<double> factors(times, times + count);
        for (double& f : factors) f *= scale_;
        const int own = static_cast<int>(temperatures_);
        take(slot, count, second, factors.data(), to_second, own);
        take(slot, count, third, factors.data(), to_third, own);
    }
}

template <class Real>
void PhononScattering::Kernels<Real>::take_quartic(const PhononMesh& in, double longest) {
    const PhononQuartic& given = *in.quartic;
    const std::int64_t n = given.bonds.atoms;
    const analysis::QuarticTerms& terms = given.terms;
    const std::int64_t bonds = given.bonds.pair_offsets[n * n];
    const auto steps = [&](const std::int64_t* cells, std::int64_t count) {
        return phase_steps(cells, count, in.bonds.counts, mesh_.period);
    };
    four_.there = true;
    four_.bonds = static_cast<int>(bonds);
    four_.triples = terms.bond_offsets[bonds];
    four_.sigma = given.sigma;
    const std::int64_t sets = terms.set_offsets[four_.triples];
    send(four_.pairs, narrow(given.bonds.pair_offsets, n * n + 1));
    send(four_.bond_steps, steps(given.bonds.steps, bonds));
    four_.bond_starts.upload(terms.bond_offsets, static_cast<std::size_t>(bonds + 1));
    send(four_.seconds, narrow(terms.seconds, four_.triples));
    send(four_.triple_steps, steps(terms.steps, four_.triples));
    four_.set_starts.upload(terms.set_offsets, static_cast<std::size_t>(four_.triples + 1));
    send(four_.atoms, narrow(terms.atoms, sets));
    send(four_.set_steps, steps(terms.cells, sets));
    std::vector<double> values(terms.values, terms.values + 81 * sets);
    if constexpr (!std::is_same_v<Real, double>) {
        double largest = 0.0;
        for (const double v : values) largest = std::max(largest, std::fabs(v));
        if (largest > 0.0) {
            // the modes of q and q1 are folded in double precision
            const double all = largest * longest * longest;
            for (double& v : values) v /= all;
            four_.unit = std::pow(all * longest * longest, 2);
        }
    }
    send(four_.values, values);
    if (given.changes != nullptr) {
        four_.changes.upload(given.changes, static_cast<std::size_t>(4 * points_ * b_));
    }
}

template <class Real>
std::int64_t PhononScattering::Kernels<Real>::for_quadruplet(int wide) const {
    const std::int64_t lanes = static_cast<std::int64_t>(wide) * b_, tiles = tiles_.across;
    const auto complex = static_cast<std::int64_t>(sizeof(Complex<Real>));
    const std::int64_t own = four_.bonds * complex + temperatures_ * lanes * 8;
    if (b_ <= kSmall) return own;
    return own + lanes * (tiles * tiles + b_ * b_ * (16 + complex));
}

template <class Real>
void PhononScattering::Kernels<Real>::scatter_four(std::int64_t slot, std::int64_t count,
                                                   const std::int32_t* quadruplets,
                                                   const std::int32_t* times) {
    const std::int64_t q = irreducible_[static_cast<std::size_t>(slot)];
    const std::int64_t bb = static_cast<std::int64_t>(b_) * b_;
    const int across = tiles_.across, bonds = four_.bonds;
    if (bonds == 0) return;
    std::vector<int> firsts, which, points[3];
    for (int first = 0; first < b_; first += four_.wide) {
        const int wide = std::min(four_.wide, b_ - first), lanes = wide * b_;
        if (four_.folded_q != q || four_.folded_first != first) {
            const std::int64_t threads = four_.triples * wide * 27;
            four_.folded.resize(static_cast<std::size_t>(threads));
            fold_sets<<<grid_of(threads), kBlock>>>(
                four_.triples, mesh_, static_cast<int>(q), first, wide, b_, roots_there_.data(),
                four_.set_starts.data(), four_.atoms.data(), four_.set_steps.data(),
                four_.values.data(), vectors_.data(), four_.folded.data());
            MDAPY_LAUNCHED();
            four_.folded_q = q;
            four_.folded_first = first;
        }
        std::int64_t from = 0;
        while (from < count) {
            // as many as fit, with the constants of each q1
            std::int64_t left = four_.bytes - 512;
            firsts.clear();
            which.clear();
            for (auto& each : points) each.clear();
            std::int64_t to = from;
            for (; to < count; ++to) {
                const std::int32_t* own = quadruplets + 3 * to;
                const bool fresh = firsts.empty() || firsts.back() != own[0];
                left -= for_quadruplet(wide) + (fresh ? for_first(wide) : 0);
                if (left < 0 && to > from) break;
                if (fresh) firsts.push_back(own[0]);
                which.push_back(static_cast<int>(firsts.size()) - 1);
                for (int d = 0; d < 3; ++d) points[d].push_back(own[d]);
            }
            const std::int64_t k = to - from, items = k * lanes, all = items * bb;
            send(four_.firsts, firsts);
            send(four_.which, which);
            send(four_.q1, points[0]);
            send(four_.q2, points[1]);
            send(four_.q3, points[2]);
            four_.times.upload(times + from, static_cast<std::size_t>(k));
            from = to;
            const auto q1s = static_cast<int>(firsts.size());
            Parts parts(work_.data());
            auto* twice = parts.take<Complex<Real>>(static_cast<std::int64_t>(q1s) * lanes * 9 * bonds);
            auto* phases = parts.take<Complex<Real>>(k * bonds);
            double* sums = parts.take<double>(items * temperatures_);
            fold_firsts<Real><<<grid_of(static_cast<std::int64_t>(q1s) * lanes * 9 * bonds), kBlock>>>(
                q1s, wide, b_, bonds, four_.triples, mesh_, four_.firsts.data(), roots_there_.data(),
                four_.bond_starts.data(), four_.seconds.data(), four_.triple_steps.data(),
                four_.folded.data(), vectors_.data(), twice);
            MDAPY_LAUNCHED();
            bond_phases<Real><<<grid_of(k * bonds), kBlock>>>(k, bonds, mesh_, four_.q2.data(),
                                                              four_.bond_steps.data(),
                                                              roots_there_.data(), phases);
            MDAPY_LAUNCHED();
            FourPhonons a{};
            a.count = k;
            a.b = b_;
            a.first = first;
            a.wide = wide;
            a.q = static_cast<int>(q);
            a.points = points_;
            a.temperatures = static_cast<int>(temperatures_);
            a.live = live_;
            a.same = live_;
            a.sigma = four_.sigma;
            a.unit = four_.unit;
            a.changes = four_.changes.size() > 0 ? four_.changes.data() : nullptr;
            a.frequencies = frequencies_.data();
            a.occupations = occupations_.data();
            a.q1 = four_.q1.data();
            a.q2 = four_.q2.data();
            a.q3 = four_.q3.data();
            a.times = four_.times.data();
            double* strength = nullptr;
            if (b_ > kSmall) {
                auto* busy = parts.take<std::uint8_t>(items * across * across);
                auto* tensor = parts.take<Complex<double>>(all);
                auto* half = parts.take<Complex<Real>>(all);
                MDAPY_CUDA(cudaMemset(busy, 0, static_cast<std::size_t>(items * across * across)));
                find_reached<<<grid_of(all), kBlock>>>(a, tiles_.tile, across, busy);
                MDAPY_LAUNCHED();
                auto* sum = reinterpret_cast<Complex<Real>*>(tensor);
                fourier<Real><<<grid_of(all), kBlock>>>(items, lanes, b_, bonds, four_.pairs.data(),
                                                        phases, twice, four_.which.data(), sum);
                MDAPY_LAUNCHED();
                launch_products<Real>(items, tiles_, b_,
                                      ToHalf<Real>{lanes, b_, tiles_.tile, across, a.q2, sum,
                                                   vectors(), busy, half});
                strength = reinterpret_cast<double*>(tensor);
                MDAPY_CUDA(cudaMemset(strength, 0, static_cast<std::size_t>(all) * sizeof(double)));
                launch_products<Real>(items, tiles_, b_,
                                      ToStrength<Real>{lanes, b_, tiles_.tile, across, live_,
                                                       four_.unit, a.q2, a.q3, frequencies_.data(),
                                                       half, vectors(), busy, strength});
            }
            const std::int64_t rounds = (temperatures_ + kTemperatures - 1) / kTemperatures;
            sum_four<Real><<<grid_of(items * rounds), kBlock>>>(
                a, strength, bonds, four_.pairs.data(), phases, twice, four_.which.data(),
                vectors(), sums);
            MDAPY_LAUNCHED();
            add_sums<<<static_cast<unsigned>(temperatures_ * wide), kBlock>>>(
                k * b_, wide, slots_ * b_, sums, four_rates_.data() + slot * b_ + first);
            MDAPY_LAUNCHED();
        }
    }
}

PhononScattering::PhononScattering(const PhononMesh& mesh, const CollisionLayout* layout,
                                   double scale, std::int64_t most, bool single) {
    if (single) {
        impl_ = std::make_unique<Kernels<float>>(mesh, layout, scale, most);
    } else {
        impl_ = std::make_unique<Kernels<double>>(mesh, layout, scale, most);
    }
}

PhononScattering::~PhononScattering() = default;

std::int64_t PhononScattering::points() const { return impl_->points_; }

std::array<std::int64_t, 3> PhononScattering::shape() const {
    return {impl_->temperatures_, impl_->slots_, impl_->b_};
}

std::int64_t PhononScattering::at_once() const { return impl_->at_once_; }

void PhononScattering::scatter(std::int64_t slot, std::int64_t count, const std::int64_t* second,
                               const std::int64_t* third, const double* times) {
    if (slot < 0 || slot >= impl_->slots_ || count > impl_->at_once_) {
        throw std::invalid_argument("phonon scattering: too many triplets at once, or no slot");
    }
    impl_->scatter(slot, count, second, third, times);
}

void PhononScattering::scatter_masses(std::int64_t slot, std::int64_t count,
                                      const std::int64_t* points, const double* times,
                                      double beside) {
    if (slot < 0 || slot >= impl_->slots_ || impl_->variances_.size() == 0) {
        throw std::invalid_argument("phonon scattering: no slot, or no variances of the masses");
    }
    impl_->scatter_masses(slot, count, points, times, beside);
}

void PhononScattering::scatter_four(std::int64_t slot, std::int64_t count,
                                    const std::int32_t* quadruplets, const std::int32_t* times) {
    if (slot < 0 || slot >= impl_->slots_ || impl_->four_rates_.size() == 0) {
        throw std::invalid_argument("phonon scattering: no slot, or no fourth order");
    }
    impl_->scatter_four(slot, count, quadruplets, times);
}

void PhononScattering::rates(double* phonons, double* four, double* masses) const {
    impl_->rates_.download(phonons, impl_->rates_.size());
    if (impl_->four_rates_.size() > 0) {
        impl_->four_rates_.download(four, impl_->four_rates_.size());
    } else {
        std::fill(four, four + impl_->rates_.size(), 0.0);
    }
    impl_->mass_rates_.download(masses, impl_->mass_rates_.size());
}

bool PhononScattering::keeps_matrix() const { return impl_->keeps_; }

void PhononScattering::rows(double* out) {
    if (impl_->keeps_ || !impl_->direct_) {
        throw std::invalid_argument("phonon scattering: the matrix is on the device, or there is none");
    }
    impl_->matrix_.download(out, impl_->matrix_.size());
    impl_->matrix_.zero();
}

void PhononScattering::symmetrize() {
    const std::int64_t size = impl_->size_;
    for (std::int64_t t = 0; impl_->keeps_ && t < impl_->temperatures_; ++t) {
        // a grid has fewer rows than a large matrix
        for (std::int64_t from = 0; from < size; from += 32768) {
            const auto rows = static_cast<unsigned>(std::min<std::int64_t>(size - from, 32768));
            mean_with_transpose<<<dim3(grid_of(size), rows), kBlock>>>(
                size, from, impl_->matrix_.data() + t * size * size);
            MDAPY_LAUNCHED();
        }
    }
}

void PhononScattering::multiply(std::int64_t t, const double* x, double* y) {
    const std::int64_t size = impl_->size_;
    if (!impl_->keeps_ || t < 0 || t >= impl_->temperatures_) {
        throw std::invalid_argument("phonon scattering: no matrix on the device");
    }
    impl_->x_.upload(x, static_cast<std::size_t>(size));
    impl_->y_.resize(static_cast<std::size_t>(size));
    matrix_times<<<static_cast<unsigned>(size), kBlock>>>(
        size, impl_->matrix_.data() + t * size * size, impl_->x_.data(), impl_->y_.data());
    MDAPY_LAUNCHED();
    impl_->y_.download(y, static_cast<std::size_t>(size));
}

}  // namespace mdapy::cuda
