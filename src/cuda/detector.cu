// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The steps of analysis/xray/_diffraction.py as kernels: the atoms of an element
// around a tile of modes on a grid, a tile of the grid a block, summed in fixed
// point; the grid along z, y and x, of which the atoms fill an eighth, to the modes
// that are kept; then the nodes of the tile from them, a thread a pixel, so that the
// sums of a pixel have one order.

#include "cuda/detector.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "cuda/device.cuh"
#include "cuda/line_kernels.cuh"

namespace mdapy::cuda {

namespace {

using analysis::DetectorModes;
using analysis::DetectorPlan;
using analysis::DetectorTiles;
using analysis::kDetectorForm;

constexpr int kWidth = 7;                  // of the kernel
constexpr int kSide = 8;                   // points of a tile of the grid along each axis
constexpr int kRoom = kSide + kWidth - 1;  // that its atoms reach
constexpr int kAtomThreads = 256;
// pixels of a block, neighbours on the detector
constexpr int kAcross = 16, kDown = 8;
constexpr int kPixels = kAcross * kDown;
constexpr int kDirectThreads = 4 * kLanes;

// The part of the grid that the atoms reach: size points from start on, in tiles by
// the first point of an atom.
struct Window {
    int n[3], start[3], size[3], tiles[3];
    double beta, scale;
    std::int64_t first[3];  // start before it was taken into the grid
};

// The atoms of a tile of the grid, each times the wave of the middle mode.
template <class R>
__global__ void spread_kernel(const Window w, const double* __restrict__ middle,
                              const std::int64_t* __restrict__ offsets, const double* __restrict__ places,
                              const double* __restrict__ strength, Pair<R>* grid) {
    extern __shared__ double aligned_shared[];
    Pair<R>* mine = reinterpret_cast<Pair<R>*>(aligned_shared);
    const int tile = blockIdx.x;
    const std::int64_t begin = offsets[tile], end = offsets[tile + 1];
    if (begin == end) return;
    const int row = tile / w.tiles[2];
    const int corner[3] = {kSide * (row / w.tiles[1]), kSide * (row % w.tiles[1]), kSide * (tile - row * w.tiles[2])};
    constexpr int kAll = kRoom * kRoom * kRoom;
    for (int i = threadIdx.x; i < kAll; i += blockDim.x) mine[i].x = mine[i].y = 0;
    MDAPY_SYNC_BLOCK();
    constexpr double kHalf = 0.5 * kWidth;
    const R step = static_cast<R>(1.0 / kHalf), beta = static_cast<R>(w.beta);
    for (std::int64_t atom = begin + threadIdx.x; atom < end; atom += blockDim.x) {
        R kernel[3][kWidth];
        int at[3];
        double turns = 0.0;
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            const double f = places[3 * atom + a], u = f * w.n[a];
            turns += middle[a] * f;
            // within the tile that the host put the atom in, whatever the rounding here
            const double low = static_cast<double>(w.first[a]) + corner[a];
            const double point = fmin(fmax(ceil(u - kHalf), low), low + (kSide - 1));
            at[a] = static_cast<int>(point - low);
            analysis::detector_kernel(static_cast<R>((point - u) / kHalf), step, beta, kWidth, kernel[a]);
        }
        R re, im;
        turn(static_cast<R>(-kTwoPi * (turns - rint(turns))), re, im);
        const double amount = w.scale * strength[atom];
        for (int i = 0; i < kWidth; ++i) {
            for (int j = 0; j < kWidth; ++j) {
                Pair<R>* line = mine + ((at[0] + i) * kRoom + at[1] + j) * kRoom + at[2];
                const R across = kernel[0][i] * kernel[1][j];
                for (int k = 0; k < kWidth; ++k) {
                    const double value = amount * (across * kernel[2][k]);
                    add_to(&line[k].x, value * re);
                    add_to(&line[k].y, value * im);
                }
            }
        }
    }
    MDAPY_SYNC_BLOCK();
    for (int i = threadIdx.x; i < kAll; i += blockDim.x) {
        const Pair<R> v = mine[i];
        if (v.x == 0 && v.y == 0) continue;
        const int line = i / kRoom, x = corner[0] + line / kRoom, y = corner[1] + line % kRoom;
        Pair<R>* to = grid + (static_cast<std::int64_t>(x) * w.size[1] + y) * w.size[2] + corner[2] + i % kRoom;
        atomicAdd(&to->x, v.x);
        atomicAdd(&to->y, v.y);
    }
}

// Of a line of n points, those from start on, size of them, hold something; of its
// components those from -half to half are kept, in order, each times its factor.
struct Extent {
    int start, size, half;
};

__device__ __forceinline__ int held(int j, int n, const Extent& p) {
    const int at = j < p.start ? j + n - p.start : j - p.start;
    return at < p.size ? at : -1;
}
__device__ __forceinline__ int kept(int f, int n, const Extent& p) {
    return f <= p.half ? f + p.half : f >= n - p.half ? f - n + p.half : -1;
}

template <class R>
__global__ void depth_kernel(const LineArgs l, const Extent p, const std::int64_t rows, const R over_scale,
                             const Cx<R>* __restrict__ roots, const int* __restrict__ places,
                             const R* __restrict__ factors, const Pair<R>* __restrict__ grid,
                             Cx<R>* __restrict__ out) {
    Cx<R>* shared = shared_memory<R>();
    const Rows b(l, rows);
    const Pair<R>* from = grid + b.first * p.size;
    load_rows(shared, l, b, [&](unsigned c, int j) {
        const int at = held(j, l.n, p);
        if (at < 0) return none<R>();
        const Pair<R> v = from[c * static_cast<unsigned>(p.size) + at];
        return Cx<R>{over_scale * number(v.x), over_scale * number(v.y)};
    });
    run_passes<R, -1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    const int count = 2 * p.half + 1;
    Cx<R>* to = out + b.first * count;
    each_of_rows(l, b, [&](unsigned c, int f) {
        const int at = kept(f, l.n, p);
        if (at >= 0) to[c * static_cast<unsigned>(count) + at] = scaled(factors[at], shared[c * b.sc + places[f]]);
    });
}

// Arrays of lines along their first axis, columns of them next to each other.
template <class R>
__global__ void across_kernel(const LineArgs l, const Extent p, const int columns,
                              const Cx<R>* __restrict__ roots, const int* __restrict__ places,
                              const R* __restrict__ factors, const Cx<R>* __restrict__ in,
                              Cx<R>* __restrict__ out) {
    Cx<R>* shared = shared_memory<R>();
    const Columns b(l, columns);
    const std::int64_t line = columns;
    const Cx<R>* from = in + b.array * (p.size * line) + b.first;
    load_columns(shared, l, b, [&](unsigned c, int j) {
        const int at = held(j, l.n, p);
        return at < 0 ? none<R>() : from[at * line + c];
    });
    run_passes<R, -1, true>(shared, b.shape(l), l.pass, l.passes, roots, b.valid);
    Cx<R>* to = out + b.array * ((2 * p.half + 1) * line) + b.first;
    each_of_columns(l, b, [&](unsigned c, int f) {
        const int at = kept(f, l.n, p);
        if (at >= 0) {
            to[at * line + c] = scaled(factors[at], shared[(static_cast<unsigned>(places[f]) << l.log_c) + c]);
        }
    });
}

// The pixel of a thread: patches of pixels a block, rows of patches from the row
// first on.
__device__ __forceinline__ bool pixel_of(const DetectorPlan& p, int first, int& ix, int& iy) {
    const int across = (p.nx + kAcross - 1) / kAcross, block = blockIdx.x, thread = threadIdx.x;
    ix = (block % across) * kAcross + thread % kAcross;
    iy = (first + block / across) * kDown + thread / kAcross;
    return ix < p.nx && iy < p.ny;
}

template <class R>
__global__ void gather_kernel(const DetectorPlan p, const DetectorTiles t, const DetectorModes g, const int first,
                              const Cx<R>* __restrict__ cubes, double* __restrict__ intensity) {
    int ix, iy;
    if (!pixel_of(p, first, ix, iy)) return;
    const double sum = analysis::detector_pixel<R, kWidth>(p, t, g, ix, iy, cubes);
    if (sum != 0.0) intensity[static_cast<std::int64_t>(iy) * p.nx + ix] += sum;
}

__global__ void mark_kernel(const DetectorPlan p, const DetectorTiles t, const int first, std::uint8_t* marks) {
    int ix, iy;
    if (!pixel_of(p, first, ix, iy)) return;
    const int group = p.group[static_cast<std::int64_t>(iy) * p.nx + ix];
    std::int64_t last = -1;
    for (int iv = 0; iv < p.nv; ++iv) {
        for (int iu = 0; iu < p.nu; ++iu) {
            const analysis::DetectorRay ray = analysis::detector_ray(p, ix, iy, iu, iv);
            for (int ie = 0; ie < p.ne; ++ie) {
                double d[3];
                analysis::detector_turn(p, ray, ie, d);
                for (std::int64_t ik = p.begin[group]; ik < p.begin[group + 1]; ++ik) {
                    std::int64_t at = 0;
#pragma unroll
                    for (int a = 0; a < 3; ++a) {
                        // the processor found the span that the tiles cover, and may
                        // round another way
                        std::int64_t i = analysis::detector_tile_of(t, a, p.k[ik] * d[a] * t.scale[a]);
                        i = i < 0 ? 0 : i < t.count[a] ? i : t.count[a] - 1;
                        at = at * t.count[a] + i;
                    }
                    if (at != last) marks[at] = 1;
                    last = at;
                }
            }
        }
    }
}

// A pixel a block, whose threads share the atoms.
template <class R>
__global__ void direct_kernel(const DetectorPlan p, const std::int64_t from, const double* __restrict__ positions,
                              const double* __restrict__ strength, const std::int64_t* __restrict__ first,
                              double* __restrict__ intensity) {
    extern __shared__ double parts[];
    const std::int64_t pixel = from + blockIdx.x;
    const int ix = static_cast<int>(pixel % p.nx), iy = static_cast<int>(pixel / p.nx), group = p.group[pixel];
    const int lane = threadIdx.x % kLanes, warp = threadIdx.x / kLanes;
    double sum = 0.0;
    for (int iv = 0; iv < p.nv; ++iv) {
        for (int iu = 0; iu < p.nu; ++iu) {
            const analysis::DetectorRay ray = analysis::detector_ray(p, ix, iy, iu, iv);
            for (int ie = 0; ie < p.ne; ++ie) {
                double d[3];
                const double share = ray.weight * analysis::detector_turn(p, ray, ie, d) * p.we[ie];
                for (std::int64_t ik = p.begin[group]; ik < p.begin[group + 1]; ++ik) {
                    const double over = p.k[ik] / kTwoPi;  // of q, in turns
                    const double q[3] = {over * d[0], over * d[1], over * d[2]};
                    const double s2 = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]) * 0.25;
                    double re = 0.0, im = 0.0;
                    for (int type = 0; type < p.types; ++type) {
                        double x = 0.0, y = 0.0;
                        for (std::int64_t j = first[type] + threadIdx.x; j < first[type + 1]; j += blockDim.x) {
                            const double turns = q[0] * positions[3 * j] + q[1] * positions[3 * j + 1] +
                                                 q[2] * positions[3 * j + 2];
                            R c, s;
                            turn(static_cast<R>(-kTwoPi * (turns - rint(turns))), c, s);
                            x += strength[j] * c;
                            y += strength[j] * s;
                        }
#pragma unroll
                        for (int half = kLanes / 2; half > 0; half /= 2) {
                            x += MDAPY_SHUFFLE_DOWN(x, half);
                            y += MDAPY_SHUFFLE_DOWN(y, half);
                        }
                        if (lane == 0) {
                            parts[2 * warp] = x;
                            parts[2 * warp + 1] = y;
                        }
                        MDAPY_SYNC_BLOCK();
                        if (threadIdx.x == 0) {
                            x = y = 0.0;
                            for (int i = 0; i < kDirectThreads / kLanes; ++i) {
                                x += parts[2 * i];
                                y += parts[2 * i + 1];
                            }
                            analysis::detector_add(p.form + kDetectorForm * type, s2, x, y, re, im);
                        }
                        MDAPY_SYNC_BLOCK();
                    }
                    sum += share * p.wk[ik] * (re * re + im * im);
                }
            }
        }
    }
    if (threadIdx.x == 0) intensity[pixel] = sum;
}

std::size_t size_of(std::int64_t n) { return static_cast<std::size_t>(n); }

// The plan with its arrays on the device.
struct DevicePlan {
    explicit DevicePlan(const DetectorPlan& host) : plan(host) {
        const std::int64_t pixels = static_cast<std::int64_t>(host.nx) * host.ny, waves = host.begin[host.groups];
        const auto put = [this](int i, const double* values, std::int64_t n) {
            numbers[i].upload(values, size_of(n));
            return static_cast<const double*>(numbers[i].data());
        };
        plan.u = put(0, host.u, host.nu);
        plan.wu = put(1, host.wu, host.nu);
        plan.v = put(2, host.v, host.nv);
        plan.wv = put(3, host.wv, host.nv);
        plan.e = put(4, host.e, 3 * host.ne);
        plan.we = put(5, host.we, host.ne);
        plan.axis = put(6, host.axis, 3 * host.ne);
        plan.k = put(7, host.k, waves);
        plan.wk = put(8, host.wk, waves);
        plan.form = put(9, host.form, kDetectorForm * host.types);
        group.upload(host.group, size_of(pixels));
        begin.upload(host.begin, size_of(host.groups + 1));
        plan.group = group.data();
        plan.begin = begin.data();
        std::int64_t most = 0;
        for (int g = 0; g < host.groups; ++g) most = std::max(most, host.begin[g + 1] - host.begin[g]);
        nodes = static_cast<std::int64_t>(host.nu) * host.nv * host.ne * most;
    }
    DetectorPlan plan;
    Buffer<double> numbers[10];
    Buffer<std::int32_t> group;
    Buffer<std::int64_t> begin;
    std::int64_t nodes;  // of a pixel, at most
};

// launch(first, count) for parts of total, at most `most` at a time; the device is
// done with one before the next, so that the work can be cancelled.
template <class Body>
void in_parts(std::int64_t total, std::int64_t most, const Control& control, Body launch) {
    const auto go_on = [&](std::int64_t done) {
        if (control.cancel != nullptr && control.cancel->cancelled()) throw Cancelled();
        if (control.monitor && !control.monitor(done, total)) throw Cancelled();
    };
    go_on(0);
    for (std::int64_t first = 0; first < total; first += most) {
        const std::int64_t count = std::min(most, total - first);
        launch(first, count);
        MDAPY_LAUNCHED();
        wait();
        go_on(first + count);
    }
}

// Nodes of the pixels of a launch at most, of which a part is in the tile.
constexpr std::int64_t kNodes = 400000000;
// Atoms times nodes of a launch of the sums over the atoms.
constexpr std::int64_t kWork = 100000000000;

}  // namespace

template <class Real>
struct DetectorPicture<Real>::State {
    State(const DetectorPlan& plan, const DetectorTiles& t, const DetectorAtoms& atoms)
        : on(plan),
          tiles(t),
          most(most_shared()),
          lines{fft::Plan<Real>(atoms.grid[0]), fft::Plan<Real>(atoms.grid[1]), fft::Plan<Real>(atoms.grid[2])} {
        if (atoms.width != kWidth) throw std::invalid_argument("detector: the kernel of the GPU has 7 points");
        for (int a = 0; a < 3; ++a) {
            if (!lines[a].fits(1, most)) {
                throw std::invalid_argument(
                    "the lines of the grid are too long for the memory of a block of this GPU: compute "
                    "on the processor");
            }
            const int count = 2 * atoms.half[a] + 1;
            if (atoms.grid[a] < 2 * (kWidth + 1) || atoms.grid[a] < 2 * count) {
                throw std::invalid_argument("detector: the grid of the transform");
            }
            modes.size[a] = count;
            const std::vector<Real> f(atoms.factors[a], atoms.factors[a] + count);
            factors[a].upload(f.data(), f.size());
        }
        modes.width = kWidth;
        modes.beta = atoms.beta;
        sort(atoms);
        const auto points = [](std::int64_t a, std::int64_t b, std::int64_t c) { return size_of(a * b * c); };
        grid.resize(points(window.size[0], window.size[1], window.size[2]));
        deep.resize(points(window.size[0], window.size[1], modes.size[2]));
        wide.resize(points(window.size[0], modes.size[1], modes.size[2]));
        cubes.resize(size_of(plan.types) * points(modes.size[0], modes.size[1], modes.size[2]));
        sums.resize(size_of(static_cast<std::int64_t>(plan.nx) * plan.ny));
        sums.zero();
    }

    // The atoms of each element by the tile of the grid of the first point they reach.
    void sort(const DetectorAtoms& atoms) {
        const int types = on.plan.types;
        const std::int64_t n = atoms.first[types];
        constexpr double kHalf = 0.5 * kWidth;
        const auto point = [&](std::int64_t j, int a) {
            return static_cast<std::int64_t>(std::ceil(atoms.fractional[3 * j + a] * atoms.grid[a] - kHalf));
        };
        for (int a = 0; a < 3; ++a) {
            std::int64_t low = point(0, a), high = low;
            for (std::int64_t j = 1; j < n; ++j) {
                const std::int64_t at = point(j, a);
                low = std::min(low, at);
                high = std::max(high, at);
            }
            if (high - low + kWidth > atoms.grid[a]) {
                throw std::invalid_argument("detector: the atoms must lie within half the box");
            }
            window.n[a] = atoms.grid[a];
            window.first[a] = low;
            window.size[a] = static_cast<int>(high - low) + kWidth;
            window.start[a] = static_cast<int>((low % window.n[a] + window.n[a]) % window.n[a]);
            window.tiles[a] = static_cast<int>((high - low) / kSide) + 1;
        }
        count = static_cast<std::int64_t>(window.tiles[0]) * window.tiles[1] * window.tiles[2];
        std::vector<std::int64_t> starts(size_of(types * (count + 1)), 0), key(size_of(n));
        std::vector<double> x(3 * size_of(n)), s(size_of(n));
        std::vector<double> crowd(size_of(static_cast<std::int64_t>(window.size[0]) * window.size[1] * window.size[2]));
        double most_crowd = 1e-30;
        for (int t = 0; t < types; ++t) {
            std::int64_t* start = starts.data() + t * (count + 1);
            std::fill(crowd.begin(), crowd.end(), 0.0);
            for (std::int64_t j = atoms.first[t]; j < atoms.first[t + 1]; ++j) {
                std::int64_t tile = 0, cell = 0;
                for (int a = 0; a < 3; ++a) {
                    const std::int64_t at = point(j, a) - window.first[a];
                    tile = tile * window.tiles[a] + at / kSide;
                    cell = cell * window.size[a] + at;
                }
                key[size_of(j)] = tile;
                ++start[tile + 1];
                double& there = crowd[size_of(cell)];
                there += std::abs(atoms.strength[j]);
                most_crowd = std::max(most_crowd, there);
            }
            start[0] = atoms.first[t];
            for (std::int64_t i = 0; i < count; ++i) start[i + 1] += start[i];
            std::vector<std::int64_t> next(start, start + count);
            for (std::int64_t j = atoms.first[t]; j < atoms.first[t + 1]; ++j) {
                const std::int64_t to = next[size_of(key[size_of(j)])]++;
                for (int a = 0; a < 3; ++a) x[size_of(3 * to + a)] = atoms.fractional[3 * j + a];
                s[size_of(to)] = atoms.strength[j];
            }
        }
        offsets.upload(starts.data(), starts.size());
        places.upload(x.data(), x.size());
        strength.upload(s.data(), s.size());
        // the most that the atoms can add to a point: those with the same first point
        // lie within a step of each other, the i-th point at least |i - 3| - 1/2 away
        double reach = 1.0;
        for (int i = 0; i < kWidth; ++i) {
            const double z = std::max(0.0, std::abs(i - 0.5 * (kWidth - 1)) - 0.5) / kHalf;
            reach += std::exp(atoms.beta * (std::sqrt(1.0 - z * z) - 1.0));
        }
        const int bits = sizeof(Real) == 4 ? 30 : 62;
        window.beta = atoms.beta;
        window.scale =
            std::ldexp(1.0, bits - static_cast<int>(std::ceil(std::log2(reach * reach * reach * most_crowd))));
    }

    void transform(int type) {
        grid.zero();
        constexpr std::size_t kBytes = sizeof(Pair<Real>) * kRoom * kRoom * kRoom;
        allow(spread_kernel<Real>, kBytes);
        spread_kernel<Real><<<static_cast<unsigned>(count), kAtomThreads, kBytes>>>(
            window, middle.data(), offsets.data() + type * (count + 1), places.data(), strength.data(), grid.data());
        MDAPY_LAUNCHED();
        const int nx = window.size[0], ny = window.size[1];
        const int my = static_cast<int>(modes.size[1]), mz = static_cast<int>(modes.size[2]);
        const auto part = [&](int a) {
            return Extent{window.start[a], window.size[a], static_cast<int>(modes.size[a] / 2)};
        };
        Launch launch;
        const std::int64_t rows = static_cast<std::int64_t>(nx) * ny;
        LineArgs l = lines[2].lines(false, 1, 1, rows, most, launch);
        run(depth_kernel<Real>, launch, l, part(2), rows, static_cast<Real>(1.0 / window.scale), lines[2].roots.data(),
            lines[2].places.data(), factors[2].data(), grid.data(), deep.data());
        l = lines[1].lines(true, 1, nx, mz, most, launch);
        run(across_kernel<Real>, launch, l, part(1), mz, lines[1].roots.data(), lines[1].places.data(),
            factors[1].data(), deep.data(), wide.data());
        l = lines[0].lines(true, 1, 1, static_cast<std::int64_t>(my) * mz, most, launch);
        run(across_kernel<Real>, launch, l, part(0), my * mz, lines[0].roots.data(), lines[0].places.data(),
            factors[0].data(), wide.data(), cubes.data() + type * (modes.size[0] * my * mz));
    }

    // launch(first row of patches, blocks) for all pixels.
    template <class Body>
    void patches(const Control& control, Body launch) const {
        const std::int64_t across = (on.plan.nx + kAcross - 1) / kAcross, down = (on.plan.ny + kDown - 1) / kDown;
        const std::int64_t rows = std::max<std::int64_t>(1, kNodes / (across * kPixels * on.nodes));
        in_parts(down, rows, control, [&](std::int64_t first, std::int64_t of) {
            launch(static_cast<int>(first), static_cast<unsigned>(of * across));
        });
    }

    DevicePlan on;
    DetectorTiles tiles;
    DetectorModes modes{};
    std::size_t most;
    fft::Plan<Real> lines[3];
    Window window{};
    std::int64_t count = 0;  // tiles of the grid
    Buffer<Real> factors[3];
    Buffer<std::int64_t> offsets;
    Buffer<double> places, strength, middle, sums;
    Buffer<Pair<Real>> grid;
    Buffer<Cx<Real>> deep, wide, cubes;
};

template <class Real>
DetectorPicture<Real>::DetectorPicture(const DetectorPlan& plan, const DetectorTiles& tiles, const DetectorAtoms& atoms)
    : state_(std::make_unique<State>(plan, tiles, atoms)) {}
template <class Real>
DetectorPicture<Real>::~DetectorPicture() = default;

template <class Real>
void DetectorPicture<Real>::mark(std::uint8_t* marks, const Control& control) const {
    const State& s = *state_;
    Buffer<std::uint8_t> there(size_of(s.tiles.count[0] * s.tiles.count[1] * s.tiles.count[2]));
    there.zero();
    s.patches(control, [&](int first, unsigned count) {
        mark_kernel<<<count, kPixels>>>(s.on.plan, s.tiles, first, there.data());
    });
    there.download(marks, there.size());
}

template <class Real>
void DetectorPicture<Real>::add(const std::int64_t* tile, const std::int64_t* middle, const Control& control) {
    State& s = *state_;
    double center[3];
    for (int a = 0; a < 3; ++a) {
        s.modes.tile[a] = tile[a];
        s.modes.corner[a] = middle[a] - s.modes.size[a] / 2;
        center[a] = static_cast<double>(middle[a]);
    }
    s.middle.upload(center, 3);
    for (int type = 0; type < s.on.plan.types; ++type) s.transform(type);
    s.patches(control, [&](int first, unsigned count) {
        gather_kernel<Real><<<count, kPixels>>>(s.on.plan, s.tiles, s.modes, first, s.cubes.data(), s.sums.data());
    });
}

template <class Real>
void DetectorPicture<Real>::intensity(double* out) const {
    std::vector<double> sums(state_->sums.size());
    state_->sums.download(sums.data(), sums.size());
    for (std::size_t i = 0; i < sums.size(); ++i) out[i] += sums[i];
}

template <class Real>
void detector_direct(const DetectorPlan& plan, const double* positions, const double* strength,
                     const std::int64_t* first, double* intensity, const Control& control) {
    const DevicePlan on(plan);
    const std::int64_t n = first[plan.types], pixels = static_cast<std::int64_t>(plan.nx) * plan.ny;
    Buffer<double> x, s, out(size_of(pixels));
    Buffer<std::int64_t> offsets;
    x.upload(positions, 3 * size_of(n));
    s.upload(strength, size_of(n));
    offsets.upload(first, size_of(plan.types + 1));
    const std::int64_t at_once = std::clamp<std::int64_t>(kWork / (n * on.nodes), 1, 1 << 20);
    in_parts(pixels, at_once, control, [&](std::int64_t from, std::int64_t count) {
        constexpr std::size_t kBytes = 2 * (kDirectThreads / kLanes) * sizeof(double);
        direct_kernel<Real><<<static_cast<unsigned>(count), kDirectThreads, kBytes>>>(
            on.plan, from, x.data(), s.data(), offsets.data(), out.data());
    });
    std::vector<double> sums(out.size());
    out.download(sums.data(), sums.size());
    for (std::size_t i = 0; i < sums.size(); ++i) intensity[i] += sums[i];
}

template class DetectorPicture<float>;
template class DetectorPicture<double>;
template void detector_direct<float>(const DetectorPlan&, const double*, const double*, const std::int64_t*, double*,
                                     const Control&);
template void detector_direct<double>(const DetectorPlan&, const double*, const double*, const std::int64_t*, double*,
                                      const Control&);

}  // namespace mdapy::cuda
