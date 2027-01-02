// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Measured scattering as an energy on the device, as calculators/scattering.cpp
// has it: the pairs up to a long cutoff, which are found here, shared between
// the knots of cubic B-splines in whole numbers; what they add to S at each q;
// the energy and its slopes, by the code of the processor; and the forces of
// the pair potentials on the same knots. Each atom is on a warp, whose lanes go
// over the atoms of a row of cells.

#include "cuda/measured_scattering.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <ranges>
#include <stdexcept>
#include <vector>

#include "cuda/atoms.cuh"
#include "cuda/cell_sort.cuh"
#include "cuda/neighbors.cuh"

namespace mdapy::cuda {

namespace {

// Cells across the cutoff: smaller ones hold fewer atoms beyond it.
constexpr double kCellsPerCutoff = 3.0;
// The species of an atom and its cell along the first vector as one number.
constexpr int kSpecies = 128;

// What the kernels of the pairs read.
template <class Real>
struct Field {
    Grid<Real> g;
    const Real4<Real>* atoms;  // g.local, with species + kSpecies * cell as w
    const int* first;          // the first atom of each cell, and the end
    Real reach[3];             // the cutoff in fractions of the box, a little more
    Real cut2;
    Real inverse;              // intervals over the cutoff
    int intervals;
    int types;                 // the species there are
};

// The first atom of each of cells, n for the end, of the sorted atoms.
__global__ void find_cells(std::int64_t cells, int n, const int4* cell, int* first) {
    const std::int64_t c = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c > cells) return;
    int low = 0, high = n;
    while (low < high) {
        const int middle = low + (high - low) / 2;
        if (cell[middle].w < c) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    first[c] = low;
}

// The atoms of each species into counts, and after them the most atoms of a cell.
template <class Real>
__global__ void count_species(std::int64_t n, const Real4<Real>* local, int* counts) {
    const std::int64_t p = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p < n) atomicAdd(counts + static_cast<int>(local[p].w), 1);
}

__global__ void fullest_cell(std::int64_t cells, const int* first, int* most) {
    const std::int64_t c = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c < cells) atomicMax(most, first[c + 1] - first[c]);
}

template <class Real>
__global__ void pack(std::int64_t n, const Real4<Real>* local, const int4* cell,
                     const int* compact, Real4<Real>* out) {
    const std::int64_t p = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= n) return;
    Real4<Real> atom = local[p];
    atom.w = static_cast<Real>(compact[static_cast<int>(atom.w)] + kSpecies * cell[p].x);
    out[p] = atom;
}

// Calls visit(q, v, r2, channel) for the atoms q closer than the cutoff to atom
// p, v the vector to q; Half, those after p alone, each pair once. plane()
// after each plane of cells. Every lane of the group makes the same turns.
template <bool Half, class Real, class Visit, class Plane>
__device__ void each_near(const Field<Real>& f, int p, int lane, const Visit& visit,
                          const Plane& plane) {
    const Grid<Real>& g = f.g;
    const Real4<Real> own = f.atoms[p];
    const Real4<Real> sp = g.frac[p];
    const int4 cp = g.cell[p];
    const int type = static_cast<int>(own.w) % kSpecies;
    // along vector k, how far the cell u is from the atom, at least
    const auto gap = [&](int k, Real s, int u) {
        const Real low = static_cast<Real>(u) / g.n[k], high = static_cast<Real>(u + 1) / g.n[k];
        return (s < low ? low - s : (s > high ? s - high : Real(0))) * g.thick[k];
    };
    const auto below = [](Real x) { return static_cast<int>(floor(x)); };
    // the image of the box a cell is in
    const auto image = [](int u, int n) { return u >= 0 ? u / n : -((n - 1 - u) / n); };
    const int low2 = below((sp.z - f.reach[2]) * g.n[2]);
    const int high2 = below((sp.z + f.reach[2]) * g.n[2]);
    const int low1 = below((sp.y - f.reach[1]) * g.n[1]);
    const int high1 = below((sp.y + f.reach[1]) * g.n[1]);
    for (int u2 = low2; u2 <= high2; ++u2) {
        const Real g2 = gap(2, sp.z, u2);
        const int w2 = u2 - image(u2, g.n[2]) * g.n[2], d2 = u2 - cp.z;
        for (int u1 = low1; u1 <= high1; ++u1) {
            const Real g1 = gap(1, sp.y, u1);
            // what is left of the cutoff along the row in a box of right angles;
            // in another its faces alone tell how far a cell is
            const Real rest =
                f.cut2 * Real(1.0001) - (g.orthogonal ? g1 * g1 + g2 * g2
                                                      : fmax(g1 * g1, g2 * g2));
            if (!(rest > Real(0))) continue;
            const int w1 = u1 - image(u1, g.n[1]) * g.n[1], d1 = u1 - cp.y;
            const Real along =
                g.orthogonal ? sqrt(rest) / g.thick[0] + Real(1e-6) : f.reach[0];
            const int high = below((sp.x + along) * g.n[0]);
            const int row = g.n[0] * (w1 + g.n[1] * w2);
            for (int u = below((sp.x - along) * g.n[0]); u <= high;) {
                // the cells of the row in one image, one after another
                const int base = image(u, g.n[0]) * g.n[0];
                const int last = min(high - base, g.n[0] - 1);
                int begin = f.first[row + u - base];
                const int end = f.first[row + last + 1];
                u = base + last + 1;
                if (Half) begin = max(begin, p + 1);
                const Real shift[3] = {d1 * g.step[3] + d2 * g.step[6] - own.x,
                                       d1 * g.step[4] + d2 * g.step[7] - own.y,
                                       d1 * g.step[5] + d2 * g.step[8] - own.z};
                for (int q = begin + lane; q < end + lane; q += kWarp) {
                    if (q >= end || q == p) continue;
                    const Real4<Real> other = f.atoms[q];
                    const int packed = static_cast<int>(other.w);
                    const auto steps = static_cast<Real>(packed / kSpecies + base - cp.x);
                    const Real v[3] = {other.x + shift[0] + steps * g.step[0],
                                       other.y + shift[1] + steps * g.step[1],
                                       other.z + shift[2] + steps * g.step[2]};
                    const Real r2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                    if (!(r2 < f.cut2)) continue;
                    const int a = min(type, packed % kSpecies), b = max(type, packed % kSpecies);
                    visit(q, v, r2, a * f.types - a * (a - 1) / 2 + b - a);
                }
            }
        }
        plane();
    }
}

__device__ inline void add_whole(std::int64_t* to, std::int64_t value) {
    atomicAdd(reinterpret_cast<unsigned long long*>(to), static_cast<unsigned long long>(value));
}

// The four weights of each pair on the knots around it, in whole numbers of 1 /
// scale, added up by channel and knot. Adding them in the memory of the block
// first is no faster.
template <class Real>
__global__ void share(int n, Field<Real> f, Real scale, std::int64_t* counts) {
    const int lane = static_cast<int>(threadIdx.x) % kWarp;
    const std::int64_t p =
        static_cast<std::int64_t>(blockIdx.x) * (blockDim.x / kWarp) + threadIdx.x / kWarp;
    if (p >= n) return;
    each_near<true>(
        f, static_cast<int>(p), lane,
        [&](int, const Real*, Real r2, int channel) {
            const Real s = sqrt(r2) * f.inverse;
            const int at = min(static_cast<int>(s), f.intervals - 1);
            const Real x = s - static_cast<Real>(at), o = Real(1) - x;
            const Real sixth = scale / Real(6), half = Real(0.5);
            const Real w[4] = {o * o * o, Real(4) - Real(3) * x * x * (Real(2) - x),
                               Real(4) - Real(3) * o * o * (Real(2) - o), x * x * x};
            const int knot = channel * (f.intervals + 3) + at;
            for (int k = 0; k < 4; ++k) {
                add_whole(counts + knot + k, static_cast<std::int64_t>(w[k] * sixth + half));
            }
        },
        [] {});
}

// The sum of a number of each thread of a block, for thread 0.
__device__ inline double block_sum(double value, double* groups) {
    value = warp_sum(value);
    if (threadIdx.x % kWarp == 0) groups[threadIdx.x / kWarp] = value;
    MDAPY_SYNC_BLOCK();
    if (threadIdx.x != 0) return 0.0;
    value = 0.0;
    for (int w = 0; w < static_cast<int>(blockDim.x) / kWarp; ++w) value += groups[w];
    return value;
}

// As calculators::project, a block for each row.
__global__ void add_to_rows(int columns, int channels, const double* kernel,
                            const double* weights, const std::int64_t* counts, double unit,
                            double* out) {
    __shared__ double groups[kBlock / kWarp];
    const std::int64_t i = blockIdx.x;
    double sum = 0.0;
    for (int c = 0; c < channels; ++c) {
        double part = 0.0;
        for (int k = static_cast<int>(threadIdx.x); k < columns; k += kBlock) {
            part += kernel[i * columns + k] *
                    static_cast<double>(counts[static_cast<std::int64_t>(c) * columns + k]);
        }
        sum += weights[i * channels + c] * part;
    }
    sum = block_sum(sum, groups);
    if (threadIdx.x == 0) out[i] = sum * unit;
}

// As calculators::project_back, a block for each knot of a channel; turned, the
// kernel columns x rows.
__global__ void add_to_knots(int rows, int columns, int channels, const double* turned,
                             const double* weights, const double* row, double* out) {
    __shared__ double groups[kBlock / kWarp];
    const int at = static_cast<int>(blockIdx.x), channel = at / columns;
    const double* from = turned + static_cast<std::int64_t>(at % columns) * rows;
    double sum = 0.0;
    for (int i = static_cast<int>(threadIdx.x); i < rows; i += kBlock) {
        sum += from[i] * row[i] * weights[static_cast<std::int64_t>(i) * channels + channel];
    }
    sum = block_sum(sum, groups);
    if (threadIdx.x == 0) out[at] = sum;
}

// The derivative with the distance in each interval, x + f (y + f z).
template <class Real>
__global__ void slopes_of(int size, int columns, double inverse, const double* splines,
                          Real4<Real>* out) {
    const int m = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= size || m % columns >= columns - 3) return;
    const double* u = splines + m;
    out[m] = Real4<Real>{
        static_cast<Real>(0.5 * inverse * (u[2] - u[0])),
        static_cast<Real>(inverse * (u[0] - 2.0 * u[1] + u[2])),
        static_cast<Real>(0.5 * inverse * (u[3] - u[0] + 3.0 * (u[1] - u[2]))), Real(0)};
}

// The forces on each atom, and when asked its virial of half of each pair, and
// with both the equal share of each atom in the energy and in the uniform part.
struct ScatteringOutputs {
    const int* order;
    std::int64_t n;
    double* forces;
    double* energies;  // or null
    double* virials;   // 9 columns of n, or null
    double energy, uniform;
};

template <class Real>
__global__ void pull(Field<Real> f, const Real4<Real>* slopes, ScatteringOutputs o) {
    const int lane = static_cast<int>(threadIdx.x) % kWarp;
    const std::int64_t p =
        static_cast<std::int64_t>(blockIdx.x) * (blockDim.x / kWarp) + threadIdx.x / kWarp;
    if (p >= o.n) return;
    const bool virial = o.virials != nullptr;
    // of a lane: the force and xx, xy, xz, yy, yz, zz; in the precision of the
    // terms over a plane of cells, then in double
    Real part[9] = {};
    double whole[9] = {};
    each_near<false>(
        f, static_cast<int>(p), lane,
        [&](int, const Real* v, Real r2, int channel) {
            const Real r = sqrt(r2), s = r * f.inverse;
            const int at = min(static_cast<int>(s), f.intervals - 1);
            const Real x = s - static_cast<Real>(at);
            const Real4<Real> c = slopes[channel * (f.intervals + 3) + at];
            // two atoms at one place push each other nowhere
            const Real over =
                r > Real(0) ? (c.x + x * (c.y + x * c.z)) / r : Real(0);
            for (int k = 0; k < 3; ++k) part[k] += over * v[k];
            if (!virial) return;
            for (int a = 0, k = 3; a < 3; ++a) {
                for (int b = a; b < 3; ++b) part[k++] -= over * v[a] * v[b];
            }
        },
        [&] {
            for (int k = 0; k < 9; ++k) {
                whole[k] += static_cast<double>(part[k]);
                part[k] = Real(0);
            }
        });
    const int terms = virial ? 9 : 3;
    for (int k = 0; k < terms; ++k) whole[k] = warp_sum(whole[k]);
    if (lane != 0) return;
    const std::int64_t i = o.order[p];
    for (int k = 0; k < 3; ++k) o.forces[3 * i + k] = whole[k];
    if (o.energies != nullptr) o.energies[i] = o.energy;
    if (!virial) return;
    for (int a = 0, k = 3; a < 3; ++a) {
        for (int b = a; b < 3; ++b, ++k) {
            const double w = 0.5 * whole[k] + (a == b ? o.uniform : 0.0);
            o.virials[static_cast<std::int64_t>(3 * a + b) * o.n + i] = w;
            o.virials[static_cast<std::int64_t>(3 * b + a) * o.n + i] = w;
        }
    }
}

template <class Real>
class MeasuredScattering final : public ScatteringPotential {
public:
    explicit MeasuredScattering(const ScatteringModel& model) : model_(model) {
        const auto rows = static_cast<std::size_t>(model.rows);
        const auto knots = static_cast<std::size_t>(model.knots);
        if (model.elements.empty() || model.elements.size() > kSpecies || model.knots < 4 ||
            model.kernel.size() != rows * knots ||
            model.weights.size() != rows * model.elements.size() || !(model.cutoff > 0.0)) {
            throw std::invalid_argument("inconsistent tables of the measured scattering");
        }
        std::size_t given = 0;
        for (const calculators::ScatteringCurve& curve : model.curves) {
            given += curve.uniform.size();
        }
        if (given != rows) throw std::invalid_argument("inconsistent curves of the scattering");
        std::vector<double> turned(rows * knots);
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t k = 0; k < knots; ++k) {
                turned[k * rows + i] = model.kernel[i * knots + k];
            }
        }
        kernel_.upload(model.kernel.data(), model.kernel.size());
        turned_.upload(turned.data(), turned.size());
        model_.kernel = {};
        sums_.resize(rows);
        by_q_.resize(rows);
    }

    // It finds its pairs itself: the list of the device holds none of them.
    double cutoff() const override { return 0.0; }
    int species() const override { return static_cast<int>(model_.elements.size()); }
    const std::vector<double>& sums() const override { return sums_; }

    void compute(Atoms& atoms, Neighbors&, const Box& box, bool energy, bool virial,
                 bool atomic) override {
        if (atomic) {
            throw std::invalid_argument("the energy of the scattering has no shares of atoms");
        }
        Atoms::Impl& a = atoms.impl();
        if (a.owned >= 0) {
            throw calculators::NotScattering("measured scattering runs on one process");
        }
        const std::int64_t n = a.n;
        const Field<Real> f = sort(a, box);
        const int channels = f.types * (f.types + 1) / 2, columns = f.intervals + 3;
        const int size = channels * columns, rows = static_cast<int>(model_.rows);
        counts_.resize(static_cast<std::size_t>(size));
        counts_.zero();
        // no term is above 1, and no more of them than atoms in reach
        const double scale = std::ldexp(1.0, calculators::scattering_digits(1.0, most_pairs_));
        share<Real><<<warps(n), kBlock>>>(static_cast<int>(n), f, static_cast<Real>(scale),
                                          counts_.data());
        MDAPY_LAUNCHED();
        rows_.resize(static_cast<std::size_t>(rows));
        add_to_rows<<<static_cast<unsigned>(rows), kBlock>>>(
            columns, channels, kernel_.data(), pair_weights_.data(), counts_.data(), 1.0 / scale,
            rows_.data());
        MDAPY_LAUNCHED();
        rows_.download(sums_.data(), sums_.size());
        const calculators::ScatteringEnergy found = calculators::scattering_energy(
            model_.curves, sums_, static_cast<double>(n) / volume_,
            model_.each * static_cast<double>(n), by_q_);
        rows_.upload(by_q_.data(), by_q_.size());
        splines_.resize(static_cast<std::size_t>(size));
        slopes_.resize(static_cast<std::size_t>(size));
        add_to_knots<<<static_cast<unsigned>(size), kBlock>>>(rows, columns, channels,
                                                              turned_.data(),
                                                              pair_weights_.data(), rows_.data(),
                                                              splines_.data());
        MDAPY_LAUNCHED();
        slopes_of<Real><<<blocks(size), kBlock>>>(size, columns,
                                                  f.intervals / model_.cutoff, splines_.data(),
                                                  slopes_.data());
        MDAPY_LAUNCHED();
        if (virial) a.virials.resize(static_cast<std::size_t>(9 * n));
        const auto shared = static_cast<double>(n);
        const ScatteringOutputs out{.order = cells_.order(),
                                    .n = n,
                                    .forces = a.forces.data(),
                                    .energies = energy ? a.energies.data() : nullptr,
                                    .virials = virial ? a.virials.data() : nullptr,
                                    .energy = found.energy / shared,
                                    .uniform = found.uniform / shared};
        pull<Real><<<warps(n), kBlock>>>(f, slopes_.data(), out);
        MDAPY_LAUNCHED();
        a.has_energies = energy;
        a.has_virials = virial;
        a.has_atomic_virials = false;
    }

private:
    static unsigned warps(std::int64_t n) {
        return static_cast<unsigned>((n + kBlock / kWarp - 1) / (kBlock / kWarp));
    }

    // The atoms in their cells, and what their numbers set.
    Field<Real> sort(Atoms::Impl& a, const Box& box) {
        const std::int64_t n = a.n;
        double thick[3];
        box_thickness(box, thick, volume_);
        for (int k = 0; k < 3; ++k) {
            if (!box.pbc[k]) {
                throw calculators::NotScattering(
                    "measured scattering needs a box periodic in every direction");
            }
            if (thick[k] < 2.0 * model_.cutoff * (1.0 - 1e-12)) {
                throw calculators::NotScattering(
                    "the box is thinner than twice the cutoff of the measured scattering: take "
                    "a larger box or a smaller cutoff");
            }
        }
        Field<Real> f;
        f.g = cells_.sort(a, box, model_.cutoff / kCellsPerCutoff);
        const std::int64_t cells =
            static_cast<std::int64_t>(f.g.n[0]) * f.g.n[1] * f.g.n[2];
        first_.resize(static_cast<std::size_t>(cells + 1));
        find_cells<<<blocks(cells + 1), kBlock>>>(cells, static_cast<int>(n), f.g.cell,
                                                  first_.data());
        MDAPY_LAUNCHED();
        const std::size_t elements = model_.elements.size();
        census_.resize(elements + 1);
        census_.zero();
        count_species<Real><<<blocks(n), kBlock>>>(n, f.g.local, census_.data());
        MDAPY_LAUNCHED();
        fullest_cell<<<blocks(cells), kBlock>>>(cells, first_.data(), census_.data() + elements);
        MDAPY_LAUNCHED();
        std::vector<int> census(elements + 1);
        census_.download(census.data(), census.size());
        // every atom with all those of the cells in reach
        most_pairs_ = n * census.back();
        for (int k = 0; k < 3; ++k) {
            f.reach[k] = static_cast<Real>(model_.cutoff / thick[k] * (1.0 + 1e-5) + 1e-6);
            most_pairs_ *= 2 * static_cast<std::int64_t>(
                                   std::ceil(static_cast<double>(f.reach[k]) * f.g.n[k])) + 1;
        }
        census.pop_back();
        weigh(census);
        atoms_.resize(static_cast<std::size_t>(n));
        pack<Real><<<blocks(n), kBlock>>>(n, f.g.local, f.g.cell, compact_.data(), atoms_.data());
        MDAPY_LAUNCHED();
        f.atoms = atoms_.data();
        f.first = first_.data();
        f.cut2 = static_cast<Real>(model_.cutoff * model_.cutoff);
        f.intervals = static_cast<int>(model_.knots) - 3;
        f.inverse = static_cast<Real>(f.intervals / model_.cutoff);
        f.types = types_;
        return f;
    }

    // What pairs weigh for the numbers of atoms of each species, when they are
    // not those of the last computation.
    void weigh(const std::vector<int>& numbers) {
        if (numbers == numbers_) return;
        const std::size_t elements = numbers.size();
        const auto rows = static_cast<std::size_t>(model_.rows);
        std::vector<int> compact(elements, 0);
        std::vector<std::size_t> present;
        std::vector<std::int64_t> atoms;
        for (std::size_t e = 0; e < elements; ++e) {
            if (numbers[e] == 0) continue;
            const auto lacks = [&](std::size_t i) {
                return std::isnan(model_.weights[i * elements + e]);
            };
            if (std::ranges::any_of(std::views::iota(std::size_t{0}, rows), lacks)) {
                throw calculators::NotScattering("no weight of " + model_.elements[e] +
                                                 " for the measured scattering: give one in the "
                                                 "weights of the data");
            }
            compact[e] = static_cast<int>(present.size());
            present.push_back(e);
            atoms.push_back(numbers[e]);
        }
        std::vector<double> each(rows * present.size());
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t t = 0; t < present.size(); ++t) {
                each[i * present.size() + t] = model_.weights[i * elements + present[t]];
            }
        }
        std::vector<double> pairs(rows * (present.size() * (present.size() + 1) / 2));
        calculators::scattering_pair_weights(each, atoms, pairs);
        pair_weights_.upload(pairs.data(), pairs.size());
        compact_.upload(compact.data(), compact.size());
        types_ = static_cast<int>(present.size());
        numbers_ = numbers;
    }

    ScatteringModel model_;
    CellSort<Real> cells_;
    double volume_ = 1.0;
    std::int64_t most_pairs_ = 0;
    int types_ = 0;
    std::vector<int> numbers_;  // the atoms of each species that pair_weights_ is for
    std::vector<double> sums_, by_q_;
    Buffer<double> kernel_, turned_, pair_weights_, rows_, splines_;
    Buffer<int> first_, census_, compact_;
    Buffer<std::int64_t> counts_;
    Buffer<Real4<Real>> atoms_, slopes_;
};

}  // namespace

std::unique_ptr<ScatteringPotential> make_scattering(const ScatteringModel& model,
                                                     Precision precision) {
    if (precision == Precision::Mixed) {
        return std::make_unique<MeasuredScattering<float>>(model);
    }
    return std::make_unique<MeasuredScattering<double>>(model);
}

}  // namespace mdapy::cuda
