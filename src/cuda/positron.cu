// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The steps are those of analysis/positron.h. A real function of the grid goes to
// its waves and back in five kernels: along the last direction, two neighbouring
// points as one complex number; along the second; along the first, where the
// waves are multiplied; and the same way back. Along the first two directions the
// components stay in the order in which the passes leave them.
//
// All sums over the points are in double precision, a part by each block, which
// takes whole lines of the grid, and the parts are added up in their order.

#include "cuda/positron.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "cuda/device.cuh"
#include "cuda/fft_lines.cuh"

namespace mdapy::cuda {

namespace {

using namespace fft;
using analysis::PositronBins;
using analysis::PositronFunctional;
using analysis::PositronGrid;
using analysis::PositronMixture;
using analysis::PositronProducts;
using analysis::PositronResult;
using analysis::PositronSample;
using analysis::PositronTables;
using analysis::PositronValues;

constexpr double kPi = 3.14159265358979323846;
constexpr int kSumThreads = 128;
constexpr int kMostSums = analysis::kPositronProducts;

// ----- the transforms -----

// The real function in the first n2 numbers of each row of waves, to the waves
// along the last direction; m = n2 / 2 = l.n, turns are exp(-2 pi i k / n2).
template <class R>
__global__ void last_forward(const LineArgs l, const long long rows,
                             const Cx<R>* __restrict__ roots, const int* __restrict__ places,
                             const Cx<R>* __restrict__ turns, Cx<R>* waves) {
    Cx<R>* shared = shared_memory<R>();
    const Rows b(l, rows);
    const unsigned m = static_cast<unsigned>(l.n), pitch = m + 1u;
    Cx<R>* at = waves + b.first * pitch;
    load_rows(shared, l, b, [&](unsigned c, int j) { return at[c * pitch + j]; });
    run_passes<R, -1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    const R half = static_cast<R>(0.5);
    each_of_rows(l, b, [&](unsigned c, int k) {
        const Cx<R>* line = shared + c * b.sc;
        const Cx<R> one = line[places[k]], two = line[places[k == 0 ? 0 : l.n - k]];
        const Cx<R> even = {half * (one.x + two.x), half * (one.y - two.y)};
        const Cx<R> odd = {half * (one.y + two.y), half * (two.x - one.x)};
        at[c * pitch + k] = add(even, mul(turns[k], odd));
        if (k == 0) at[c * pitch + m] = sub(even, odd);
    });
}

template <class R>
__global__ void last_back(const LineArgs l, const long long rows,
                          const Cx<R>* __restrict__ roots, const int* __restrict__ places,
                          const Cx<R>* __restrict__ turns, Cx<R>* waves) {
    Cx<R>* shared = shared_memory<R>();
    const Rows b(l, rows);
    const unsigned m = static_cast<unsigned>(l.n), pitch = m + 1u;
    Cx<R>* at = waves + b.first * pitch;
    const R half = static_cast<R>(0.5);
    each_of_rows(l, b, [&](unsigned c, int k) {
        const Cx<R> one = at[c * pitch + k], two = at[c * pitch + (m - k)];
        const Cx<R> even = {half * (one.x + two.x), half * (one.y - two.y)};
        const Cx<R> part = {half * (one.x - two.x), half * (one.y + two.y)};
        const Cx<R> odd = mul(Cx<R>{turns[k].x, -turns[k].y}, part);
        shared[c * b.sc + places[k]] = Cx<R>{even.x - odd.y, even.y + odd.x};
    });
    undo_passes<R, 1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    each_of_rows(l, b, [&](unsigned c, int j) { at[c * pitch + j] = shared[c * b.sc + j]; });
}

// Along the second direction, in the order of the passes.
template <class R, bool Back>
__global__ void second_kernel(const LineArgs l, const int columns, const Cx<R>* __restrict__ roots,
                              Cx<R>* waves) {
    Cx<R>* shared = shared_memory<R>();
    const Columns b(l, columns);
    Cx<R>* at = waves + b.array * (static_cast<long long>(l.n) * columns) + b.first;
    load_columns(shared, l, b,
                 [&](unsigned c, int j) { return at[static_cast<long long>(j) * columns + c]; });
    if (Back) {
        undo_passes<R, 1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    } else {
        run_passes<R, -1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    }
    each_of_columns(l, b, [&](unsigned c, int j) {
        at[static_cast<long long>(j) * columns + c] =
            shared[(static_cast<unsigned>(j) << l.log_c) + c];
    });
}

// Along the first direction and back, the waves times their kinetic energy, or
// over it and a shift. The components at each place are first and second.
template <class R>
__global__ void first_kernel(const LineArgs l, const PositronGrid g, const double scale,
                             const double shift, const Cx<R>* __restrict__ roots,
                             const int* __restrict__ first, const int* __restrict__ second,
                             Cx<R>* waves) {
    Cx<R>* shared = shared_memory<R>();
    const int last = g.n[2] / 2 + 1, columns = g.n[1] * last;
    const Columns b(l, columns);
    Cx<R>* at = waves + b.first;
    load_columns(shared, l, b,
                 [&](unsigned c, int j) { return at[static_cast<long long>(j) * columns + c]; });
    run_passes<R, -1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    each_of_columns(l, b, [&](unsigned c, int p) {
        const int column = b.first + static_cast<int>(c), row = column / last;
        const double t = analysis::positron_kinetic(g, first[p], second[row], column - row * last);
        const R f = static_cast<R>(shift > 0.0 ? scale / (t + shift) : scale * t);
        Cx<R>& value = shared[(static_cast<unsigned>(p) << l.log_c) + c];
        value = scaled(f, value);
    });
    undo_passes<R, 1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    each_of_columns(l, b, [&](unsigned c, int j) {
        at[static_cast<long long>(j) * columns + c] =
            shared[(static_cast<unsigned>(j) << l.log_c) + c];
    });
}

// ----- the points -----

// The lines of the grid that a block takes.
struct Lots {
    long long rows;
    int each, n2;
};

// body(point, its place in the rows of the waves, sums) for the points of the
// block, and the sums of all of them, a row of out for each block.
template <int Count, class Body>
__device__ __forceinline__ void sum_points(const Lots& a, double* __restrict__ out, Body body) {
    extern __shared__ double all[];
    double mine[Count];
#pragma unroll
    for (int c = 0; c < Count; ++c) mine[c] = 0.0;
    const long long first = static_cast<long long>(blockIdx.x) * a.each;
    const long long left = a.rows - first;
    const unsigned n2 = static_cast<unsigned>(a.n2);
    const unsigned points = left <= 0 ? 0u : static_cast<unsigned>(left < a.each ? left : a.each) * n2;
    for (unsigned e = threadIdx.x; e < points; e += blockDim.x) {
        const unsigned row = e / n2;
        const long long i = first * a.n2 + e;
        body(i, i + 2 * (first + row), mine);
    }
#pragma unroll
    for (int c = 0; c < Count; ++c) all[c * kSumThreads + threadIdx.x] = mine[c];
    MDAPY_SYNC_BLOCK();
    if (threadIdx.x < Count) {
        double sum = 0.0;
        for (int t = 0; t < kSumThreads; ++t) sum += all[threadIdx.x * kSumThreads + t];
        out[static_cast<long long>(blockIdx.x) * Count + threadIdx.x] = sum;
    }
}

// The potential at the points, or by how much the density at the positron exceeds
// that of the electrons.
template <class R>
__global__ void field_kernel(const PositronFunctional f, const PositronGrid g, const PositronTables t,
                             const PositronBins b, R* __restrict__ potential,
                             R* __restrict__ weight) {
    const long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (i >= g.points()) return;
    const long long row = i / g.n[2];
    double fraction[3], at[3], v = 0.0, w = 0.0;
    analysis::positron_point(g, static_cast<int>(row / g.n[1]), static_cast<int>(row % g.n[1]),
                             static_cast<int>(i % g.n[2]), fraction, at);
    analysis::positron_field(f, g, t, b, fraction, at, v, w);
    if (potential != nullptr) potential[i] = static_cast<R>(v);
    if (weight != nullptr) weight[i] = static_cast<R>(w);
}

// The least of the potential in each block.
template <class R>
__global__ void least_kernel(const Lots a, const R* __restrict__ potential, double* __restrict__ out) {
    extern __shared__ double all[];
    const long long begin = static_cast<long long>(blockIdx.x) * a.each * a.n2;
    const long long end = min(begin + static_cast<long long>(a.each) * a.n2, a.rows * a.n2);
    double least = 1e300;
    for (long long i = begin + threadIdx.x; i < end; i += blockDim.x) {
        least = fmin(least, static_cast<double>(potential[i]));
    }
    all[threadIdx.x] = least;
    MDAPY_SYNC_BLOCK();
    if (threadIdx.x == 0) {
        for (int t = 1; t < kSumThreads; ++t) least = fmin(least, all[t]);
        out[blockIdx.x] = least;
    }
}

template <class R>
__global__ void guess_kernel(const long long points, const double least,
                             const R* __restrict__ potential, R* __restrict__ x) {
    const long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    x[i] = static_cast<R>(exp(-2.0 * fmin(20.0, static_cast<double>(potential[i]) - least)));
}

// Linear between the points of the grid of every second point.
template <class R>
__global__ void finer_kernel(const PositronGrid g, const R* __restrict__ coarse, R* __restrict__ x) {
    const long long at = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (at >= g.points()) return;
    const long long row = at / g.n[2];
    const int i = static_cast<int>(row / g.n[1]), j = static_cast<int>(row % g.n[1]);
    const int k = static_cast<int>(at % g.n[2]);
    const int n0 = g.n[0] / 2, n1 = g.n[1] / 2, n2 = g.n[2] / 2;
    double sum = 0.0;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int a = ((i + (c & 1)) / 2) % n0, b = ((j + (c >> 1 & 1)) / 2) % n1;
        const int d = ((k + (c >> 2)) / 2) % n2;
        sum += coarse[(static_cast<long long>(a) * n1 + b) * n2 + d];
    }
    x[at] = static_cast<R>(0.125 * sum);
}

template <class R>
__global__ void norm_kernel(const Lots a, const R* __restrict__ x, double* __restrict__ out) {
    sum_points<1>(a, out, [&](long long i, long long, double* s) {
        s[0] += static_cast<double>(x[i]) * x[i];
    });
}

// x times over, and into the rows of the waves.
template <class R>
__global__ void copy_kernel(const Lots a, const R over, R* __restrict__ x, R* __restrict__ w,
                            double* __restrict__ out) {
    sum_points<1>(a, out, [&](long long i, long long at, double*) {
        x[i] *= over;
        w[at] = x[i];
    });
}

template <class R>
__global__ void apply_kernel(const Lots a, const R* __restrict__ potential, const R* __restrict__ x,
                             const R* __restrict__ w, R* __restrict__ h, double* __restrict__ out) {
    sum_points<1>(a, out, [&](long long i, long long at, double* s) {
        const R value = w[at] + potential[i] * x[i];
        h[i] = value;
        s[0] += static_cast<double>(x[i]) * value;
    });
}

template <class R>
__global__ void residual_kernel(const Lots a, const R e, const R* __restrict__ x,
                                const R* __restrict__ h, R* __restrict__ w, double* __restrict__ out) {
    sum_points<1>(a, out, [&](long long i, long long at, double* s) {
        const R value = h[i] - e * x[i];
        w[at] = value;
        s[0] += static_cast<double>(value) * value;
    });
}

template <class R, bool Last>
__global__ void products_kernel(const Lots a, const R e, const R shift,
                                const R* __restrict__ potential, const R* __restrict__ x_,
                                const R* __restrict__ h_, const R* __restrict__ p_,
                                const R* __restrict__ q_, const R* __restrict__ w_,
                                double* __restrict__ out) {
    sum_points<kMostSums>(a, out, [&](long long i, long long at, double* t) {
        const R xi = x_[i], hi = h_[i], wi = w_[at];
        const double x = xi, h = hi, v = wi;
        const double g = hi - e * xi + (potential[i] - shift) * wi;  // H w
        t[0] += x * v;
        t[2] += v * v;
        t[5] += x * h;
        t[6] += h * v;
        t[8] += v * g;
        if (Last) {
            const double p = p_[i], q = q_[i];
            t[1] += x * p;
            t[3] += v * p;
            t[4] += p * p;
            t[7] += h * p;
            t[9] += v * q;
            t[10] += p * q;
        }
    });
}

template <class R, bool Last>
__global__ void mix_kernel(const Lots l, const R e, const R shift, const R a, const R b, const R c,
                           const R* __restrict__ potential, const R* __restrict__ w_,
                           R* __restrict__ x_, R* __restrict__ h_, R* __restrict__ p_,
                           R* __restrict__ q_, double* __restrict__ out) {
    sum_points<2>(l, out, [&](long long i, long long at, double* t) {
        const R w = w_[at], x0 = x_[i], h0 = h_[i];
        const R g = h0 - e * x0 + (potential[i] - shift) * w;
        R p = b * w, q = b * g;
        if (Last) {
            p += c * p_[i];
            q += c * q_[i];
        }
        const R x = a * x0 + p, h = a * h0 + q;
        p_[i] = p;
        q_[i] = q;
        x_[i] = x;
        h_[i] = h;
        t[0] += static_cast<double>(x) * h;
        t[1] += static_cast<double>(x) * x;
    });
}

// What each atom has of the electrons that the positron meets, a block for each.
template <class R>
__global__ void share_kernel(const PositronGrid g, const PositronTables t, const bool images,
                             const long long count, const double over, const double* __restrict__ places,
                             const int* __restrict__ kinds, const R* __restrict__ x,
                             const R* __restrict__ weight, double* __restrict__ out) {
    extern __shared__ double all[];
    const long long atom = blockIdx.x;
    if (atom >= count) return;
    const double at[3] = {places[3 * atom], places[3 * atom + 1], places[3 * atom + 2]};
    const int kind = kinds[atom];
    const double cutoff = t.cutoffs[kind];
    int from[3];
    unsigned size[3];
    for (int d = 0; d < 3; ++d) {
        double f = 0.0, across = 0.0;
        for (int c = 0; c < 3; ++c) {
            f += at[c] * g.inverse[3 * c + d];
            across += g.inverse[3 * c + d] * g.inverse[3 * c + d];
        }
        const double reach = cutoff * sqrt(across);
        from[d] = static_cast<int>(ceil((f - reach) * g.n[d]));
        int to = static_cast<int>(floor((f + reach) * g.n[d]));
        if (!images) {
            from[d] = max(from[d], 0);
            to = min(to, g.n[d] - 1);
        }
        size[d] = to < from[d] ? 0u : static_cast<unsigned>(to - from[d] + 1);
    }
    const auto wrap = [](int i, int n) { return ((i % n) + n) % n; };
    const unsigned rows = size[0] * size[1], points = rows * size[2];
    double mine = 0.0, core = 0.0;
    for (unsigned e = threadIdx.x; e < points; e += blockDim.x) {
        const unsigned row = e / size[2], plane = row / size[1];
        const int i = from[0] + static_cast<int>(plane);
        const int j = from[1] + static_cast<int>(row - plane * size[1]);
        const int k = from[2] + static_cast<int>(e - row * size[2]);
        double f[3], p[3], r2 = 0.0;
        analysis::positron_point(g, i, j, k, f, p);
        for (int d = 0; d < 3; ++d) r2 += (p[d] - at[d]) * (p[d] - at[d]);
        if (!(r2 < cutoff * cutoff)) continue;
        const long long point =
            (static_cast<long long>(wrap(i, g.n[0])) * g.n[1] + wrap(j, g.n[1])) * g.n[2] + wrap(k, g.n[2]);
        const PositronValues v = analysis::positron_atom(t, kind, fmax(sqrt(r2), g.nearest));
        const double w = static_cast<double>(x[point]) * x[point] * weight[point];
        mine += w * v.density;
        core += w * v.core;
    }
    all[threadIdx.x] = mine;
    all[kSumThreads + threadIdx.x] = core;
    MDAPY_SYNC_BLOCK();
    if (threadIdx.x < 2) {
        double sum = 0.0;
        for (int i = 0; i < kSumThreads; ++i) sum += all[threadIdx.x * kSumThreads + i];
        out[2 * atom + threadIdx.x] = over * sum;
    }
}

// The atoms and their tables on the device.
struct FreeAtoms {
    explicit FreeAtoms(const PositronSample& s)
        : tables(s.tables),
          bins(s.grid, s.tables, s.count, s.positions, s.kinds, s.images) {
        int most = 0;
        for (std::int64_t a = 0; a < s.count; ++a) most = std::max(most, s.kinds[a] + 1);
        const std::size_t kinds_count = static_cast<std::size_t>(most);
        values.upload(s.tables.values,
                      kinds_count * static_cast<std::size_t>(s.tables.points) * analysis::kPositronColumns);
        cutoffs.upload(s.tables.cutoffs, kinds_count);
        first.upload(bins.first.data(), bins.first.size());
        positions.upload(bins.positions.data(), bins.positions.size());
        kinds.upload(bins.kinds.data(), bins.kinds.size());
        tables.values = values.data();
        tables.cutoffs = cutoffs.data();
        view = bins.view();
        view.first = first.data();
        view.positions = positions.data();
        view.kinds = kinds.data();
    }
    PositronTables tables;
    analysis::PositronAtoms bins;
    PositronBins view;
    Buffer<double> values, cutoffs, positions;
    Buffer<std::int64_t> first;
    Buffer<int> kinds;
};

template <class Real>
class Space {
public:
    using Complex = Cx<Real>;

    Space(const PositronSample& s, const PositronGrid& grid, const FreeAtoms& atoms)
        : grid_(grid), points_(grid.points()), rows_(static_cast<std::int64_t>(grid.n[0]) * grid.n[1]),
          most_(most_shared()), line0_(grid.n[0]), line1_(grid.n[1]), line2_(grid.n[2] / 2) {
        if (!line0_.fits(1, most_) || !line1_.fits(1, most_) || !line2_.fits(1, most_)) {
            throw std::invalid_argument(
                "the lines of the grid are too long for the memory of a block of this GPU: use mixed "
                "precision, a larger spacing, or the processor");
        }
        const auto components = [](int n, Buffer<int>& out) {
            const std::vector<int> places = places_of(n);
            std::vector<int> at(places.size());
            for (std::size_t f = 0; f < places.size(); ++f) at[static_cast<std::size_t>(places[f])] = static_cast<int>(f);
            out.upload(at.data(), at.size());
        };
        components(grid.n[0], first_);
        components(grid.n[1], second_);
        std::vector<Complex> turns;
        for (int k = 0; k <= grid.n[2] / 2; ++k) {
            const double angle = 2.0 * kPi * k / grid.n[2];
            turns.push_back({static_cast<Real>(std::cos(angle)), static_cast<Real>(-std::sin(angle))});
        }
        turns_.upload(turns.data(), turns.size());
        // at most 4096 parts of the sums, but no fewer than 4096 points in each
        const std::int64_t lines = std::max<std::int64_t>((rows_ + 4095) / 4096, (4095 + grid.n[2]) / grid.n[2]);
        lots_ = {rows_, static_cast<int>(lines), grid.n[2]};
        parts_ = static_cast<unsigned>((rows_ + lines - 1) / lines);
        sums_.resize(static_cast<std::size_t>(parts_) * kMostSums);

        const std::size_t n = static_cast<std::size_t>(points_);
        for (Buffer<Real>* b : {&potential_, &x_, &h_, &p_, &q_}) b->resize(n);
        waves_.resize(static_cast<std::size_t>(rows_) * static_cast<std::size_t>(grid.n[2] / 2 + 1));
        fields(s, atoms, potential_.data(), nullptr);
    }

    void guess() {
        least_kernel<Real><<<parts_, kSumThreads, kSumThreads * sizeof(double)>>>(
            lots_, potential_.data(), sums_.data());
        MDAPY_LAUNCHED();
        std::vector<double> parts(parts_);
        sums_.download(parts.data(), parts.size());
        guess_kernel<Real><<<blocks(points_), kBlock>>>(
            points_, *std::min_element(parts.begin(), parts.end()), potential_.data(), x_.data());
        MDAPY_LAUNCHED();
    }
    // From the state on the grid of every second point.
    void guess(const Buffer<Real>& coarse) {
        finer_kernel<Real><<<blocks(points_), kBlock>>>(grid_, coarse.data(), x_.data());
        MDAPY_LAUNCHED();
    }
    Buffer<Real>& state() { return x_; }

    double apply() {
        const Real over = static_cast<Real>(1.0 / std::sqrt(norm()));
        total<1>(copy_kernel<Real>, over, x_.data(), row_data());
        filter(0.0);
        return total<1>(apply_kernel<Real>, potential_.data(), x_.data(), row_data(), h_.data())[0];
    }

    double residual(double energy) {
        return std::sqrt(total<1>(residual_kernel<Real>, static_cast<Real>(energy), x_.data(), h_.data(),
                                  row_data())[0]);
    }

    void precondition(double shift) { filter(shift); }

    PositronProducts products(double energy, double shift, bool last) {
        const auto t = total<kMostSums>(last ? products_kernel<Real, true> : products_kernel<Real, false>,
                                        static_cast<Real>(energy), static_cast<Real>(shift),
                                        potential_.data(), x_.data(), h_.data(), p_.data(), q_.data(),
                                        row_data());
        return {t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10]};
    }

    double mix(double energy, double shift, const PositronMixture& m, bool last) {
        const auto t = total<2>(last ? mix_kernel<Real, true> : mix_kernel<Real, false>,
                                static_cast<Real>(energy), static_cast<Real>(shift), static_cast<Real>(m.a),
                                static_cast<Real>(m.b), static_cast<Real>(m.c), potential_.data(), row_data(),
                                x_.data(), h_.data(), p_.data(), q_.data());
        return t[0] / t[1];
    }

    void results(const PositronSample& s, const FreeAtoms& atoms, double* density, double* shares) {
        const double sum = norm();
        fields(s, atoms, nullptr, h_.data());  // h is of no more use
        const double* c = grid_.cell;
        const double volume = std::abs(c[0] * (c[4] * c[8] - c[5] * c[7]) - c[1] * (c[3] * c[8] - c[5] * c[6]) +
                                       c[2] * (c[3] * c[7] - c[4] * c[6]));
        Buffer<double> places, out(2 * static_cast<std::size_t>(s.count));
        Buffer<int> kinds;
        places.upload(s.positions, 3 * static_cast<std::size_t>(s.count));
        kinds.upload(s.kinds, static_cast<std::size_t>(s.count));
        share_kernel<Real><<<static_cast<unsigned>(s.count), kSumThreads, 2 * kSumThreads * sizeof(double)>>>(
            grid_, atoms.tables, s.images, s.count, 1.0 / sum, places.data(), kinds.data(), x_.data(),
            h_.data(), out.data());
        MDAPY_LAUNCHED();
        out.download(shares, out.size());
        std::vector<Real> x(x_.size());
        x_.download(x.data(), x.size());
        const double over = static_cast<double>(points_) / (volume * sum);
        parallel_for(points_, 1 << 16, [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                const double v = x[static_cast<std::size_t>(i)];
                density[i] = over * v * v;
            }
        });
    }

private:
    void fields(const PositronSample& s, const FreeAtoms& atoms, Real* potential, Real* weight) {
        field_kernel<Real><<<blocks(points_), kBlock>>>(s.functional, grid_, atoms.tables, atoms.view,
                                                        potential, weight);
        MDAPY_LAUNCHED();
    }

    Real* row_data() { return reinterpret_cast<Real*>(waves_.data()); }

    double norm() { return total<1>(norm_kernel<Real>, x_.data())[0]; }

    // The sums over the points of what kernel(lots, arguments..., out) adds up.
    template <int Count, class Kernel, class... Args>
    std::vector<double> total(Kernel kernel, Args... arguments) {
        kernel<<<parts_, kSumThreads, Count * kSumThreads * sizeof(double)>>>(lots_, arguments..., sums_.data());
        MDAPY_LAUNCHED();
        std::vector<double> parts(static_cast<std::size_t>(parts_) * Count), out(Count, 0.0);
        sums_.download(parts.data(), parts.size());
        for (std::size_t i = 0; i < parts.size(); ++i) out[i % Count] += parts[i];
        return out;
    }

    // The function in the rows of the waves by its kinetic energy, or with a shift
    // by the inverse of both.
    void filter(double shift) {
        const int columns = grid_.n[2] / 2 + 1;
        Launch launch;
        LineArgs a = line2_.lines(false, 1, 1, rows_, most_, launch);
        run(last_forward<Real>, launch, a, static_cast<long long>(rows_), line2_.roots.data(),
            line2_.places.data(), turns_.data(), waves_.data());
        a = line1_.lines(true, 1, grid_.n[0], columns, most_, launch);
        run(second_kernel<Real, false>, launch, a, columns, line1_.roots.data(), waves_.data());
        a = line0_.lines(true, 1, 1, static_cast<long long>(grid_.n[1]) * columns, most_, launch);
        const double scale = 1.0 / (static_cast<double>(rows_) * (grid_.n[2] / 2));
        run(first_kernel<Real>, launch, a, grid_, scale, shift, line0_.roots.data(), first_.data(),
            second_.data(), waves_.data());
        a = line1_.lines(true, 1, grid_.n[0], columns, most_, launch);
        run(second_kernel<Real, true>, launch, a, columns, line1_.roots.data(), waves_.data());
        a = line2_.lines(false, 1, 1, rows_, most_, launch);
        run(last_back<Real>, launch, a, static_cast<long long>(rows_), line2_.roots.data(),
            line2_.places.data(), turns_.data(), waves_.data());
    }

    PositronGrid grid_;
    std::int64_t points_, rows_;
    std::size_t most_;
    Plan<Real> line0_, line1_, line2_;
    Buffer<int> first_, second_;
    Buffer<Complex> turns_;
    Lots lots_{};
    unsigned parts_ = 0;
    Buffer<double> sums_;
    Buffer<Real> potential_, x_, h_, p_, q_;
    Buffer<Complex> waves_;
};

}  // namespace

template <class Real>
PositronResult positron_state(const PositronSample& s, double* density, double* shares,
                              const Control& control) {
    const FreeAtoms atoms(s);
    Buffer<Real> start;
    if (analysis::can_coarsen(s.grid)) {
        Space<Real> coarse(s, analysis::coarser(s.grid), atoms);
        coarse.guess();
        analysis::positron_ground(coarse, std::max(s.tolerance, 1e-4), s.steps, {control.cancel, {}});
        start.swap(coarse.state());
    }
    Space<Real> space(s, s.grid, atoms);
    if (start.size() > 0) {
        space.guess(start);
    } else {
        space.guess();
    }
    const PositronResult result = analysis::positron_ground(space, s.tolerance, s.steps, control);
    space.results(s, atoms, density, shares);
    return result;
}

template PositronResult positron_state<float>(const PositronSample&, double*, double*, const Control&);
template PositronResult positron_state<double>(const PositronSample&, double*, double*, const Control&);

}  // namespace mdapy::cuda
