// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The charges of analysis/charge_space.cpp on the device, in double precision, for
// the order of the atoms hangs on small differences.
//
// Two kernels take the sums over pairs. push: the potentials and fields that some
// sources add at all sites, a thread a site. pull: those of all sources at up to
// kPoints points, a run of sources a block, whose numbers the points share; the
// parts of the runs are added in their order by the kernel that needs the sum. So
// every sum has one order, and a run repeats bit by bit.
//
// The ions of a batch fly in step, each with its own length of the step. The
// sources of their fields are the charges at the start of the batch and behind them
// the changes since, of which an ion sees those before it left.

#include "cuda/field_evaporation.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "analysis/ion_flight.h"
#include "cuda/device.cuh"

namespace mdapy::cuda {

namespace {

using analysis::ChargeSites;
using analysis::Choice;
using analysis::FlightLimits;
using analysis::IonStart;
using Ion = analysis::flight::Ion;

constexpr int kPoints = 64;    // of a pull
constexpr int kParts = 4;      // of a run of sources, a group of kPoints threads each
constexpr int kMostRuns = 256;

__device__ __forceinline__ double4a none() { return {0.0, 0.0, 0.0, 0.0}; }

__device__ __forceinline__ void add(double4a& to, const double4a& more) {
    to.x += more.x;
    to.y += more.y;
    to.z += more.z;
    to.w += more.w;
}

// Adds the field (x, y, z) and the potential (w) of a charge s.w at s.
__device__ __forceinline__ void add_charge(double4a& sum, double x, double y, double z,
                                           const double4a& s) {
    const double dx = x - s.x, dy = y - s.y, dz = z - s.z;
    const double r2 = dx * dx + dy * dy + dz * dz;
    const double inverse = r2 > 0.0 ? rsqrt(r2) : 0.0;  // not its own
    const double u = s.w * inverse, w = u * inverse * inverse;
    sum.x += w * dx;
    sum.y += w * dy;
    sum.z += w * dz;
    sum.w += u;
}

// What m sources (place, charge) add at the n places.
__global__ void push_kernel(const long long n, const long long m, const double4a* __restrict__ places,
                            const double4a* __restrict__ sources, double4a* __restrict__ field) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double4a at = places[i];
    double4a sum = none();
    for (long long k = 0; k < m; ++k) add_charge(sum, at.x, at.y, at.z, sources[k]);
    double4a out = field[i];
    add(out, sum);
    field[i] = out;
}

// The matrix of the charges times v; places hold (place, self).
__global__ void product_kernel(const long long n, const double4a* __restrict__ places,
                               const double* __restrict__ v, double* __restrict__ out) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double4a at = places[i];
    double sum = 0.0;
    for (long long k = 0; k < n; ++k) {
        const double4a s = places[k];
        const double dx = at.x - s.x, dy = at.y - s.y, dz = at.z - s.z;
        const double r2 = dx * dx + dy * dy + dz * dz;
        sum += r2 > 0.0 ? v[k] * rsqrt(r2) : 0.0;
    }
    out[i] = at.w * v[i] + sum;
}

// A point and how many of the sources it sees.
struct Point {
    double x, y, z;
    long long sources;
};

// The runs of a pull: each has kParts parts of `length` sources.
struct Runs {
    long long sources, length;
    int count, points;
};

Runs runs_of(std::int64_t sources, int points) {
    const std::int64_t whole = kParts * kMostRuns;
    const std::int64_t length = std::max<std::int64_t>(kPoints, (sources + whole - 1) / whole);
    return {sources, length, static_cast<int>((sources + kParts * length - 1) / (kParts * length)), points};
}

__global__ void pull_kernel(const Runs runs, const double4a* __restrict__ sources,
                            const Point* __restrict__ points, double4a* __restrict__ parts) {
    __shared__ double4a shared[kParts * kPoints];
    const int t = threadIdx.x % kPoints, part = threadIdx.x / kPoints;
    double4a sum = none();
    if (t < runs.points) {
        const Point p = points[t];
        const long long begin = (static_cast<long long>(blockIdx.x) * kParts + part) * runs.length;
        const long long end = min(begin + runs.length, runs.sources);
        for (long long k = begin; k < end; ++k) {
            double4a s = sources[k];
            if (k >= p.sources) s.w = 0.0;
            add_charge(sum, p.x, p.y, p.z, s);
        }
    }
    shared[threadIdx.x] = sum;
    MDAPY_SYNC_BLOCK();
    if (part == 0 && t < runs.points) {
        for (int k = 1; k < kParts; ++k) add(sum, shared[k * kPoints + t]);
        parts[static_cast<long long>(blockIdx.x) * kPoints + t] = sum;
    }
}

__device__ __forceinline__ double4a pulled(const Runs& runs, const double4a* parts, int t) {
    double4a sum = none();
    for (int b = 0; b < runs.count; ++b) add(sum, parts[static_cast<long long>(b) * kPoints + t]);
    return sum;
}

// The field of a pull at new sites.
__global__ void collect_kernel(const Runs runs, const double4a* __restrict__ parts, double4a* field) {
    const int t = threadIdx.x;
    if (t < runs.points) field[t] = pulled(runs, parts, t);
}

// The field at the ions is there for a stage, 0 that of the start: on to the next.
__global__ void stage_kernel(const Runs runs, const FlightLimits limits, const int stage,
                             const double4a* __restrict__ parts, Ion* __restrict__ ions,
                             Point* __restrict__ points, int* __restrict__ states) {
    const int t = threadIdx.x;
    if (t >= runs.points) return;
    Ion ion = ions[t];
    if (ion.state != analysis::flight::kFlies) return;
    const double4a sum = pulled(runs, parts, t);
    const double field[3] = {sum.x, sum.y, sum.z};
    if (stage == 0) {
        analysis::flight::begin(ion, limits, field);
    } else {
        analysis::flight::stage(ion, limits, stage, field);
    }
    ions[t] = ion;
    points[t].x = ion.next[0];
    points[t].y = ion.next[1];
    points[t].z = ion.next[2];
    states[t] = ion.state;
}

// The sources of the flights: the charges before the batch, then the changes.
__global__ void sources_kernel(const long long n, const long long changes,
                               const double4a* __restrict__ places, const double* __restrict__ charges,
                               const long long* __restrict__ slots, const double* __restrict__ by,
                               double4a* __restrict__ sources) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n + changes) return;
    double4a s = places[i < n ? i : slots[i - n]];
    s.w = i < n ? charges[i] : by[i - n];
    sources[i] = s;
}

// Of a change: new normals and weights at some slots, and the changes of the charges
// at others, which also become sources.
__global__ void apply_kernel(const int renewed, const int changed, const double4a* __restrict__ normals_in,
                             const long long* __restrict__ renewed_slots,
                             const double* __restrict__ by, const long long* __restrict__ slots,
                             const double4a* __restrict__ places, double4a* __restrict__ normals,
                             double* __restrict__ charges, double4a* __restrict__ sources) {
    const int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (t < renewed) normals[renewed_slots[t]] = normals_in[t];
    if (t < changed) {
        const long long k = slots[t];
        charges[k] += by[t];
        double4a s = places[k];
        s.w = by[t];
        sources[t] = s;
    }
}

__global__ void read_kernel(const int count, const long long* __restrict__ slots,
                            const double* __restrict__ charges, const double4a* __restrict__ field,
                            double* __restrict__ out) {
    const int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= count) return;
    out[2 * t] = charges[slots[t]];
    out[2 * t + 1] = field[slots[t]].w;
}

template <class T>
__global__ void select_kernel(const long long n, const long long* __restrict__ slots,
                              const T* __restrict__ in, T* __restrict__ out) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[slots[i]];
}

// ----- the choice -----

struct BlockChoice {
    double largest, held;
    long long slot, atom;  // the first atom among the largest
};

__device__ __forceinline__ double ratio_of(const double4a& normal, const double4a& field) {
    return 2.0 * (normal.x * field.x + normal.y * field.y + normal.z * field.z) * fabs(normal.w);
}

// The largest ratios of the sites of each block. With least >= 0 the atoms from
// there on are as good as equal, otherwise those close to the largest of the block.
__global__ void choice_kernel(const long long n, const double least, const double4a* __restrict__ normals,
                              const double4a* __restrict__ field, const long long* __restrict__ atoms,
                              BlockChoice* __restrict__ out) {
    __shared__ double ratios[kBlock];
    __shared__ long long names[kBlock];
    const long long first = static_cast<long long>(blockIdx.x) * kBlock;
    const long long i = first + threadIdx.x;
    double ratio = 0.0;
    long long name = -1;
    if (i < n) {
        const double4a normal = normals[i];
        ratio = ratio_of(normal, field[i]);
        name = normal.w > 0.0 ? atoms[i] : -1;
    }
    ratios[threadIdx.x] = ratio;
    names[threadIdx.x] = name;
    MDAPY_SYNC_BLOCK();
    if (threadIdx.x != 0) return;
    BlockChoice best = {0.0, 0.0, -1, -1};
    for (int k = 0; k < kBlock; ++k) {
        if (names[k] >= 0) {
            best.largest = fmax(best.largest, ratios[k]);
        } else {
            best.held = fmax(best.held, ratios[k]);
        }
    }
    const double from = least >= 0.0 ? least : best.largest * (1.0 - analysis::kEqual);
    for (int k = 0; k < kBlock; ++k) {
        if (names[k] < 0 || ratios[k] < from) continue;
        if (best.slot < 0 || names[k] < best.atom) {
            best.slot = first + k;
            best.atom = names[k];
        }
    }
    out[blockIdx.x] = best;
}

// The chances of the atoms to leave, and their sums in each block.
__global__ void chance_kernel(const long long n, const double steepness, const double largest,
                              const double4a* __restrict__ normals, const double4a* __restrict__ field,
                              double* __restrict__ chances, double* __restrict__ sums) {
    __shared__ double shared[kBlock];
    const long long i = static_cast<long long>(blockIdx.x) * kBlock + threadIdx.x;
    double chance = 0.0;
    if (i < n) {
        const double4a normal = normals[i];
        if (normal.w > 0.0) chance = exp(-steepness * (1.0 - ratio_of(normal, field[i]) / largest));
        chances[i] = chance;
    }
    shared[threadIdx.x] = chance;
    MDAPY_SYNC_BLOCK();
    if (threadIdx.x != 0) return;
    double sum = 0.0;
    for (int k = 0; k < kBlock; ++k) sum += shared[k];
    sums[blockIdx.x] = sum;
}

// ----- conjugate gradients -----

// Two numbers of each block.
struct Pair {
    double sum, largest;
};

// step < 0: the residual 1 - A q and the first direction; otherwise a step along the
// direction. Sums r^2 / self, and the largest |r|.
__global__ void residual_kernel(const long long n, const double step, const double4a* __restrict__ places,
                                const double* __restrict__ product, double* __restrict__ charges,
                                double* __restrict__ residual, double* __restrict__ along,
                                Pair* __restrict__ out) {
    __shared__ double sums[kBlock], sizes[kBlock];
    const long long i = static_cast<long long>(blockIdx.x) * kBlock + threadIdx.x;
    double part = 0.0, size = 0.0;
    if (i < n) {
        double r;
        if (step < 0.0) {
            r = 1.0 - product[i];
            along[i] = r / places[i].w;
        } else {
            charges[i] += step * along[i];
            r = residual[i] - step * product[i];
        }
        residual[i] = r;
        part = r * (r / places[i].w);
        size = fabs(r);
        if (!(size >= 0.0)) size = HUGE_VAL;
    }
    sums[threadIdx.x] = part;
    sizes[threadIdx.x] = size;
    MDAPY_SYNC_BLOCK();
    if (threadIdx.x != 0) return;
    Pair all = {0.0, 0.0};
    for (int k = 0; k < kBlock; ++k) {
        all.sum += sums[k];
        all.largest = fmax(all.largest, sizes[k]);
    }
    out[blockIdx.x] = all;
}

__global__ void curvature_kernel(const long long n, const double* __restrict__ along,
                                 const double* __restrict__ product, Pair* __restrict__ out) {
    __shared__ double sums[kBlock];
    const long long i = static_cast<long long>(blockIdx.x) * kBlock + threadIdx.x;
    sums[threadIdx.x] = i < n ? along[i] * product[i] : 0.0;
    MDAPY_SYNC_BLOCK();
    if (threadIdx.x != 0) return;
    Pair all = {0.0, 0.0};
    for (int k = 0; k < kBlock; ++k) all.sum += sums[k];
    out[blockIdx.x] = all;
}

__global__ void direction_kernel(const long long n, const double part, const double4a* __restrict__ places,
                                 const double* __restrict__ residual, double* __restrict__ along) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) along[i] = residual[i] / places[i].w + part * along[i];
}

// ----- the space -----

// Arrays that go to the device in one piece.
class Packet {
public:
    // Where the array will be, in bytes; those with the largest alignment first.
    template <class T>
    std::size_t add(const T* values, std::size_t n) {
        const std::size_t at = host_.size();
        host_.resize(at + n * sizeof(T));
        if (n > 0) std::memcpy(host_.data() + at, values, n * sizeof(T));
        return at;
    }
    void send() { device_.upload(host_.data(), host_.size()); }
    void clear() { host_.clear(); }
    template <class T>
    const T* at(std::size_t offset) const {
        return reinterpret_cast<const T*>(device_.data() + offset);
    }

private:
    std::vector<char> host_;
    Buffer<char> device_;
};

class DeviceCharges final : public analysis::ChargeSpace {
public:
    void load(const ChargeSites& sites, const std::vector<double>& charges) override {
        n_ = sites.count;
        std::vector<double4a> places, normals;
        std::vector<long long> atoms;
        pack(sites, 0, places, normals, atoms);
        places_.upload(places.data(), places.size());
        normals_.upload(normals.data(), normals.size());
        atoms_.upload(atoms.data(), atoms.size());
        charges_.upload(charges.data(), charges.size());
        before_.upload(charges.data(), charges.size());
        field_.resize(places.size());
        field_.zero();
        forget();
    }

    int solve(double tolerance, int most, const Control& control) override {
        const auto n = static_cast<std::size_t>(n_);
        for (auto* v : {&residual_, &along_, &product_}) v->resize(n);
        pairs_.resize(blocks(n_));
        product(charges_);
        Pair now = residual(-1.0);
        int step = 0;
        while (now.largest > tolerance) {
            if (step == most || !std::isfinite(now.largest)) return -1;
            if (control.cancel != nullptr && control.cancel->cancelled()) throw Cancelled();
            product(along_);
            curvature_kernel<<<blocks(n_), kBlock>>>(n_, along_.data(), product_.data(), pairs_.data());
            MDAPY_LAUNCHED();
            const double curvature = sum_pairs().sum;
            if (!(curvature > 0.0)) return -1;
            const double old = now.sum;
            now = residual(old / curvature);
            direction_kernel<<<blocks(n_), kBlock>>>(n_, now.sum / old, places_.data(), residual_.data(),
                                                    along_.data());
            MDAPY_LAUNCHED();
            ++step;
        }
        MDAPY_CUDA(cudaMemcpy(before_.data(), charges_.data(), n * sizeof(double), cudaMemcpyDeviceToDevice));
        forget();
        field_.zero();
        make_sources(charges_);
        push(n_);
        return step;
    }

    void append(const ChargeSites& sites, std::int64_t first) override {
        std::vector<double4a> places, normals;
        std::vector<long long> atoms;
        pack(sites, first, places, normals, atoms);
        const auto old = static_cast<std::size_t>(first), all = static_cast<std::size_t>(sites.count);
        const std::size_t fresh = all - old;
        make_sources(charges_);
        put(places_, old, places);
        put(normals_, old, normals);
        put(atoms_, old, atoms);
        for (Buffer<double>* v : {&charges_, &before_}) {
            v->grow(all);
            MDAPY_CUDA(cudaMemset(v->data() + old, 0, fresh * sizeof(double)));
        }
        field_.grow(all);
        std::vector<Point> points;
        for (std::size_t from = 0; from < fresh; from += kPoints) {
            const std::size_t count = std::min<std::size_t>(kPoints, fresh - from);
            points.clear();
            for (std::size_t k = from; k < from + count; ++k) {
                points.push_back({places[k].x, places[k].y, places[k].z, static_cast<long long>(first)});
            }
            points_.upload(points.data(), count);
            const Runs runs = pull(first, static_cast<int>(count));
            collect_kernel<<<1, kPoints>>>(runs, parts_.data(), field_.data() + old + from);
            MDAPY_LAUNCHED();
        }
        n_ = sites.count;
        chosen_ = false;
    }

    void renew(const ChargeSites& sites, const std::vector<std::int64_t>& slots) override {
        for (const std::int64_t slot : slots) {
            const auto k = static_cast<std::size_t>(slot);
            renewed_.push_back({sites.nx[k], sites.ny[k], sites.nz[k], sites.weight[k]});
            renewed_slots_.push_back(slot);
        }
        chosen_ = false;
    }

    void keep(const std::vector<std::int64_t>& slots) override {
        apply({}, {});
        n_ = static_cast<std::int64_t>(slots.size());
        slots_.upload(wide(slots), slots.size());
        select(places_);
        select(normals_);
        select(atoms_);
        select(charges_);
        select(field_);
        before_.resize(slots.size());
        MDAPY_CUDA(cudaMemcpy(before_.data(), charges_.data(), slots.size() * sizeof(double),
                              cudaMemcpyDeviceToDevice));
        chosen_ = false;
    }

    void read(const std::vector<std::int64_t>& slots, double* charges, double* potentials) const override {
        slots_.upload(wide(slots), slots.size());
        values_.resize(2 * slots.size());
        read_kernel<<<blocks(static_cast<std::int64_t>(slots.size())), kBlock>>>(
            static_cast<int>(slots.size()), slots_.data(), charges_.data(), field_.data(), values_.data());
        MDAPY_LAUNCHED();
        std::vector<double> out(2 * slots.size());
        values_.download(out.data(), out.size());
        for (std::size_t k = 0; k < slots.size(); ++k) {
            charges[k] = out[2 * k];
            potentials[k] = out[2 * k + 1];
        }
    }

    void change(const std::vector<std::int64_t>& slots, const std::vector<double>& by) override {
        changed_.insert(changed_.end(), slots.begin(), slots.end());
        by_.insert(by_.end(), by.begin(), by.end());
        apply(slots, by);
        push(static_cast<std::int64_t>(slots.size()));
        choices(-1.0);  // on its way while the host goes on
    }

    Choice choose(double steepness, double draw) const override {
        if (!chosen_) choices(-1.0);
        std::vector<BlockChoice> best(choices_.size());
        choices_.download(best.data(), best.size());
        Choice out;
        for (const BlockChoice& b : best) {
            out.largest = std::max(out.largest, b.largest);
            out.held = std::max(out.held, b.held);
        }
        if (!(out.largest > 0.0)) return out;
        if (steepness > 0.0) {
            draw_one(steepness, draw, out);
            return out;
        }
        const double least = out.largest * (1.0 - analysis::kEqual);
        const auto close = [&](const BlockChoice& b) { return b.largest >= least; };
        if (std::count_if(best.begin(), best.end(), close) > 1) {
            choices(least);
            choices_.download(best.data(), best.size());
            chosen_ = false;
        }
        long long atom = -1;
        for (const BlockChoice& b : best) {
            if (!close(b) || b.slot < 0) continue;
            if (out.slot < 0 || b.atom < atom) {
                out.slot = b.slot;
                atom = b.atom;
            }
        }
        return out;
    }

    void fly(const std::vector<IonStart>& ions, const FlightLimits& limits, double* directions) override {
        const auto changes = static_cast<std::int64_t>(changed_.size());
        slots_.upload(wide(changed_), changed_.size());
        by_device_.upload(by_.data(), by_.size());
        sources_.resize(static_cast<std::size_t>(n_ + changes));
        sources_kernel<<<blocks(n_ + changes), kBlock>>>(n_, changes, places_.data(), before_.data(),
                                                        slots_.data(), by_device_.data(), sources_.data());
        MDAPY_LAUNCHED();
        std::vector<Ion> flying;
        std::vector<Point> points;
        for (std::size_t from = 0; from < ions.size(); from += kPoints) {
            const std::size_t count = std::min<std::size_t>(kPoints, ions.size() - from);
            flying.assign(count, Ion{});
            points.clear();
            for (std::size_t k = 0; k < count; ++k) {
                const IonStart& start = ions[from + k];
                analysis::flight::place(start, flying[k]);
                points.push_back({start.position[0], start.position[1], start.position[2],
                                  static_cast<long long>(n_ + start.changes)});
            }
            ions_.upload(flying.data(), count);
            points_.upload(points.data(), count);
            const std::vector<int> start(count, analysis::flight::kFlies);
            states_.upload(start.data(), count);
            stage(limits, 0, static_cast<int>(count));
            std::vector<int> states(count);
            do {
                for (int turn = 0; turn < kTurns; ++turn) {
                    for (int s = 1; s < 7; ++s) stage(limits, s, static_cast<int>(count));
                }
                states_.download(states.data(), count);
            } while (std::count(states.begin(), states.end(), analysis::flight::kFlies) > 0);
            ions_.download(flying.data(), count);
            for (std::size_t k = 0; k < count; ++k) {
                analysis::flight::direction(flying[k], directions + 3 * (from + k));
            }
        }
        MDAPY_CUDA(cudaMemcpy(before_.data(), charges_.data(), static_cast<std::size_t>(n_) * sizeof(double),
                              cudaMemcpyDeviceToDevice));
        changed_.clear();
        by_.clear();
    }

    void charges(std::vector<double>& out) const override {
        out.resize(static_cast<std::size_t>(n_));
        charges_.download(out.data(), out.size());
    }

    void fields(double* potentials, double* fields) const override {
        std::vector<double4a> all(static_cast<std::size_t>(n_));
        field_.download(all.data(), all.size());
        for (std::size_t k = 0; k < all.size(); ++k) {
            potentials[k] = all[k].w;
            fields[3 * k] = all[k].x;
            fields[3 * k + 1] = all[k].y;
            fields[3 * k + 2] = all[k].z;
        }
    }

private:
    static constexpr int kTurns = 4;  // steps of the flights between two looks at them

    static const long long* wide(const std::vector<std::int64_t>& v) {
        static_assert(sizeof(long long) == sizeof(std::int64_t));
        return reinterpret_cast<const long long*>(v.data());
    }

    static void pack(const ChargeSites& s, std::int64_t first, std::vector<double4a>& places,
                     std::vector<double4a>& normals, std::vector<long long>& atoms) {
        for (auto k = static_cast<std::size_t>(first); k < static_cast<std::size_t>(s.count); ++k) {
            places.push_back({s.x[k], s.y[k], s.z[k], s.self[k]});
            normals.push_back({s.nx[k], s.ny[k], s.nz[k], s.weight[k]});
            atoms.push_back(s.atom[k]);
        }
    }

    template <class T>
    static void put(Buffer<T>& to, std::size_t first, const std::vector<T>& values) {
        to.grow(first + values.size());
        MDAPY_CUDA(cudaMemcpy(to.data() + first, values.data(), values.size() * sizeof(T),
                              cudaMemcpyHostToDevice));
    }

    void forget() {
        changed_.clear();
        by_.clear();
        renewed_.clear();
        renewed_slots_.clear();
        chosen_ = false;
    }

    template <class T>
    void select(Buffer<T>& v) {
        Buffer<T> out(static_cast<std::size_t>(n_));
        select_kernel<<<blocks(n_), kBlock>>>(n_, slots_.data(), v.data(), out.data());
        MDAPY_LAUNCHED();
        v.swap(out);
    }

    // The sources are all sites with these charges.
    void make_sources(const Buffer<double>& charges) {
        sources_.resize(static_cast<std::size_t>(n_));
        sources_kernel<<<blocks(n_), kBlock>>>(n_, 0, places_.data(), charges.data(), nullptr, nullptr,
                                              sources_.data());
        MDAPY_LAUNCHED();
    }

    void push(std::int64_t sources) {
        push_kernel<<<blocks(n_), kBlock>>>(n_, sources, places_.data(), sources_.data(), field_.data());
        MDAPY_LAUNCHED();
        chosen_ = false;
    }

    // The parts of the sums at the points.
    Runs pull(std::int64_t sources, int points) {
        const Runs runs = runs_of(sources, points);
        parts_.resize(static_cast<std::size_t>(runs.count) * kPoints);
        pull_kernel<<<static_cast<unsigned>(runs.count), kParts * kPoints>>>(runs, sources_.data(),
                                                                            points_.data(), parts_.data());
        MDAPY_LAUNCHED();
        return runs;
    }

    void stage(const FlightLimits& limits, int s, int ions) {
        const Runs runs = pull(static_cast<std::int64_t>(sources_.size()), ions);
        stage_kernel<<<1, kPoints>>>(runs, limits, s, parts_.data(), ions_.data(), points_.data(),
                                     states_.data());
        MDAPY_LAUNCHED();
    }

    // The normals that wait, and the changes, which become the sources.
    void apply(const std::vector<std::int64_t>& slots, const std::vector<double>& by) {
        const std::size_t most = std::max(renewed_.size(), slots.size());
        if (most == 0) return;
        packet_.clear();
        const std::size_t normals = packet_.add(renewed_.data(), renewed_.size());
        const std::size_t renewed = packet_.add(renewed_slots_.data(), renewed_slots_.size());
        const std::size_t changes = packet_.add(by.data(), by.size());
        const std::size_t changed = packet_.add(slots.data(), slots.size());
        packet_.send();
        sources_.resize(slots.size());
        apply_kernel<<<blocks(static_cast<std::int64_t>(most)), kBlock>>>(
            static_cast<int>(renewed_.size()), static_cast<int>(slots.size()),
            packet_.at<double4a>(normals), packet_.at<long long>(renewed), packet_.at<double>(changes),
            packet_.at<long long>(changed), places_.data(), normals_.data(), charges_.data(),
            sources_.data());
        MDAPY_LAUNCHED();
        renewed_.clear();
        renewed_slots_.clear();
    }

    void choices(double least) const {
        choices_.resize(blocks(n_));
        choice_kernel<<<blocks(n_), kBlock>>>(n_, least, normals_.data(), field_.data(), atoms_.data(),
                                             choices_.data());
        MDAPY_LAUNCHED();
        chosen_ = true;
    }

    // One of the atoms by its rate: the block first, then the atom in it.
    void draw_one(double steepness, double draw, Choice& out) const {
        values_.resize(static_cast<std::size_t>(n_));
        sums_.resize(blocks(n_));
        chance_kernel<<<blocks(n_), kBlock>>>(n_, steepness, out.largest, normals_.data(), field_.data(),
                                             values_.data(), sums_.data());
        MDAPY_LAUNCHED();
        std::vector<double> sums(sums_.size());
        sums_.download(sums.data(), sums.size());
        double total = 0.0;
        for (const double s : sums) total += s;
        double left = draw * total;
        std::size_t block = 0;
        for (std::size_t b = 0; b < sums.size(); ++b) {
            if (!(sums[b] > 0.0)) continue;
            block = b;
            if (left <= sums[b]) break;
            left -= sums[b];
        }
        const std::size_t first = block * kBlock;
        const std::size_t count = std::min<std::size_t>(kBlock, static_cast<std::size_t>(n_) - first);
        double chances[kBlock];
        MDAPY_CUDA(cudaMemcpy(chances, values_.data() + first, count * sizeof(double), cudaMemcpyDeviceToHost));
        for (std::size_t k = 0; k < count; ++k) {
            if (!(chances[k] > 0.0)) continue;
            out.slot = static_cast<std::int64_t>(first + k);
            left -= chances[k];
            if (left <= 0.0) break;
        }
    }

    void product(const Buffer<double>& v) {
        product_kernel<<<blocks(n_), kBlock>>>(n_, places_.data(), v.data(), product_.data());
        MDAPY_LAUNCHED();
    }

    Pair residual(double step) {
        residual_kernel<<<blocks(n_), kBlock>>>(n_, step, places_.data(), product_.data(), charges_.data(),
                                               residual_.data(), along_.data(), pairs_.data());
        MDAPY_LAUNCHED();
        return sum_pairs();
    }

    Pair sum_pairs() const {
        std::vector<Pair> parts(pairs_.size());
        pairs_.download(parts.data(), parts.size());
        Pair all{0.0, 0.0};
        for (const Pair& p : parts) {
            all.sum += p.sum;
            all.largest = std::max(all.largest, p.largest);
        }
        return all;
    }

    std::int64_t n_ = 0;
    Buffer<double4a> places_, normals_;  // with self, and with the weight
    Buffer<double4a> field_;             // and the potential
    Buffer<long long> atoms_;
    Buffer<double> charges_, before_;    // now, and at the start of the batch
    std::vector<std::int64_t> changed_;  // of the batch
    std::vector<double> by_;
    std::vector<double4a> renewed_;  // wait for the next change
    std::vector<std::int64_t> renewed_slots_;
    Packet packet_;
    Buffer<double4a> sources_, parts_;
    Buffer<Point> points_;
    Buffer<Ion> ions_;
    Buffer<int> states_;
    Buffer<double> by_device_, residual_, along_, product_;
    Buffer<Pair> pairs_;
    mutable Buffer<long long> slots_;
    mutable Buffer<double> values_, sums_;
    mutable Buffer<BlockChoice> choices_;
    mutable bool chosen_ = false;  // choices_ are those of the present fields
};

}  // namespace

std::unique_ptr<analysis::ChargeSpace> device_charges() { return std::make_unique<DeviceCharges>(); }

}  // namespace mdapy::cuda
