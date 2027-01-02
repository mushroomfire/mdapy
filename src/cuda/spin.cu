// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The magnetic moments on the device: the energy and forces of a
// SpinHamiltonian (calculators/_spin.py) from a full neighbor list, and the
// sweeps of the dynamics of the moments (calculators/spin.h). A sweep turns
// the moments one after the other, which the device does cell by cell: the
// cells are wider than the exchange reaches and take one of eight colors, so
// that no moment of a cell feels one of another cell of its color; the cells
// of a color are swept together, a thread each, and the colors one after the
// other. The result is that of the processor sweeping the moments in the
// order of the colors, the cells and the atoms in each. Moments whose sizes
// change move all together instead (simulation/_spins.py, Spins.together):
// the field on every moment, the bath of the sizes and the turn about the
// field at its middle, a thread for each atom. In double precision
// throughout.

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "calculators/spin_turn.h"
#include "core/philox.h"
#include "cuda/atoms.cuh"
#include "cuda/neighbors.cuh"

namespace mdapy::cuda {

namespace {

using calculators::SpinExchange;
using calculators::SpinTurn;

// of the random fields of the bath, as simulation/_spins.py
constexpr std::uint64_t kSpinStream = 5;
// of the random motion that changes the sizes of the moments
constexpr std::uint64_t kSizeStream = 6;

// The terms on the device.
struct SpinDevice {
    SpinExchange exchange;
    double cut2;
    double offset;
    double anisotropy;
    double axis[3];
    double field[3];  // of a moment of one Bohr magneton, eV
    double landau[3];  // the energy of the size m: [0] m² + [1] m⁴ + [2] m⁶
};

// The terms each atom has of its own: K in eV and the axis, (n, 4), and the
// bonds of the moments, without neighbors if there are none.
struct SpinOfAtoms {
    const double* axes;
    calculators::SpinBonds bonds;
};

// K of the atom at place i, and its axis.
__device__ inline double axis_of(const SpinDevice& m, const SpinOfAtoms& own, std::int64_t i,
                                 const double*& axis) {
    if (own.axes == nullptr) {
        axis = m.axis;
        return m.anisotropy;
    }
    axis = own.axes + 4 * i + 1;
    return own.axes[4 * i];
}

// Adds J e of the bonds of the atom at place i to sum.
__device__ inline void add_bonds(const SpinOfAtoms& own, const double* spins, std::int64_t i,
                                 double* sum) {
    if (own.bonds.neighbors == nullptr) return;
    const std::int64_t count = own.bonds.count(i);
    for (std::int64_t p = 0; p < count; ++p) {
        const std::int64_t at = i + p * own.bonds.stride;
        const auto j = static_cast<std::int64_t>(own.bonds.neighbors[at]);
        calculators::add_bond(own.bonds, at, spins + 3 * j, sum);
    }
}

// Adds the energy of the bonds of each atom, half that of each, to its energy.
__global__ void spin_bonds_kernel(std::int64_t count_of, SpinOfAtoms own, double offset,
                                  const double* spins, double* energies) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count_of) return;
    double sum[3] = {0.0, 0.0, 0.0};
    add_bonds(own, spins, i, sum);
    double aligned = 0.0;
    const std::int64_t count = own.bonds.count(i);
    for (std::int64_t p = 0; p < count; ++p) {
        aligned += own.bonds.couplings[i + p * own.bonds.stride];
    }
    const double* e = spins + 3 * i;
    energies[i] += offset * aligned - (e[0] * sum[0] + e[1] * sum[1] + e[2] * sum[2]);
}

template <bool Energy, bool Virial>
__global__ void spin_force(std::int64_t count_of, std::int64_t n, const double4a* x,
                           Images<double> images, const std::int32_t* indices,
                           const std::int32_t* counts, SpinDevice m, SpinOfAtoms own,
                           const double* spins, const double* sizes, double* forces,
                           double* energies, double* virials) {
    __shared__ double steps[81];
    fill_steps(images, steps);
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count_of) return;
    const double4a xi = x[i];
    const double size = sizes[i];
    const double e[3] = {spins[3 * i], spins[3 * i + 1], spins[3 * i + 2]};
    double f[3] = {0.0, 0.0, 0.0};
    double w[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double energy = 0.0;
    const int count = size > 0.0 && m.cut2 > 0.0 ? counts[i] : 0;
    for (int k = 0; k < count; ++k) {
        const auto packed = static_cast<std::uint32_t>(indices[static_cast<std::int64_t>(k) * n + i]);
        const std::int64_t j = packed & kIndexMask;
        if (!(sizes[j] > 0.0)) continue;
        const double4a xj = x[j];
        double d[3] = {xj.x - xi.x, xj.y - xi.y, xj.z - xi.z};
        add_step(steps, packed >> kIndexBits, d[0], d[1], d[2]);
        const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if (!(r2 <= m.cut2)) continue;
        double slope;
        const double coupling = calculators::spin_exchange(m.exchange, r2, slope);
        const double aligned =
            e[0] * spins[3 * j] + e[1] * spins[3 * j + 1] + e[2] * spins[3 * j + 2] - m.offset;
        // -dE/dr of the two countings of the pair, along the pair
        const double pull = slope * aligned;
        for (int a = 0; a < 3; ++a) {
            f[a] -= 2.0 * pull * d[a];
        }
        if (Virial) {
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    w[3 * a + b] += pull * d[a] * d[b];
                }
            }
        }
        if (Energy) energy -= coupling * aligned;
    }
    for (int a = 0; a < 3; ++a) {
        forces[3 * i + a] = f[a];
    }
    if (Energy) {
        const double* axis;
        const double anisotropy = axis_of(m, own, i, axis);
        const double along = e[0] * axis[0] + e[1] * axis[1] + e[2] * axis[2];
        energy -= anisotropy * along * along;
        energy -= size * (e[0] * m.field[0] + e[1] * m.field[1] + e[2] * m.field[2]);
        const double m2 = size * size;
        energy += m2 * (m.landau[0] + m2 * (m.landau[1] + m2 * m.landau[2]));
        energies[i] = energy;
    }
    if (Virial) {
        for (int c = 0; c < 9; ++c) {
            virials[static_cast<std::int64_t>(c) * n + i] = w[c];
        }
    }
}

// The bath of a sweep: width² over the rate of a moment is the variance of
// its random field, 0 for none; the index of each atom by which it draws.
struct SpinBath {
    double width2;
    std::uint64_t seed, draw;
    const std::int32_t* original;
};

// A thread sweeps the atoms of a cell, places[starts[c]] to
// places[starts[c + 1]], backward from the last to the first. OfAtoms: with
// the terms each atom has of its own.
template <bool OfAtoms>
__global__ void spin_sweep_kernel(std::int64_t cells, const std::int64_t* starts,
                                  const std::int32_t* places, int backward, std::int64_t n,
                                  const double4a* x, Images<double> images,
                                  const std::int32_t* indices, const std::int32_t* counts,
                                  SpinDevice m, SpinOfAtoms own, SpinTurn turn, SpinBath bath,
                                  const double* rates,
                                  const double* sizes, double* spins) {
    __shared__ double steps[81];
    fill_steps(images, steps);
    const std::int64_t c = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= cells) return;
    const std::int64_t begin = starts[c], end = starts[c + 1];
    for (std::int64_t at = 0; at < end - begin; ++at) {
        const std::int64_t i = places[backward ? end - 1 - at : begin + at];
        const double rate = rates[i];
        if (rate == 0.0) continue;
        const double4a xi = x[i];
        // the pull of the others and of the field, which stays while it turns
        double pull[3] = {0.0, 0.0, 0.0};
        const int count = !OfAtoms || m.cut2 > 0.0 ? counts[i] : 0;
        for (int k = 0; k < count; ++k) {
            const auto packed =
                static_cast<std::uint32_t>(indices[static_cast<std::int64_t>(k) * n + i]);
            const std::int64_t j = packed & kIndexMask;
            if (!(sizes[j] > 0.0)) continue;
            const double4a xj = x[j];
            double d[3] = {xj.x - xi.x, xj.y - xi.y, xj.z - xi.z};
            add_step(steps, packed >> kIndexBits, d[0], d[1], d[2]);
            const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if (!(r2 <= m.cut2)) continue;
            double slope;
            const double coupling = calculators::spin_exchange(m.exchange, r2, slope);
            pull[0] += coupling * spins[3 * j];
            pull[1] += coupling * spins[3 * j + 1];
            pull[2] += coupling * spins[3 * j + 2];
        }
        if constexpr (OfAtoms) {
            add_bonds(own, spins, i, pull);
            const double* axis;
            turn.anisotropy = axis_of(m, own, i, axis);
            for (int a = 0; a < 3; ++a) {
                turn.axis[a] = axis[a];
            }
        }
        for (int a = 0; a < 3; ++a) {
            pull[a] = 2.0 * pull[a] + sizes[i] * m.field[a];
        }
        double noise[3];
        const bool noisy = bath.width2 > 0.0;
        if (noisy) {
            const std::uint64_t index = bath.original != nullptr
                                            ? static_cast<std::uint64_t>(bath.original[i])
                                            : static_cast<std::uint64_t>(i);
            random::normal3(bath.seed, kSpinStream, index, bath.draw, noise);
            const double width = sqrt(bath.width2 * rate);
            for (int a = 0; a < 3; ++a) {
                noise[a] *= width;
            }
        }
        calculators::spin_turn(turn, rate, pull, noisy ? noise : nullptr, spins + 3 * i);
    }
}

// The field -dE/dm on every moment, in eV per Bohr magneton: the part across
// the moment of the exchange with its neighbors and of the easy axis, over
// its size; the field of the magnet; and the slope of the energy of its size,
// along it.
template <bool OfAtoms>
__global__ void spin_fields_kernel(std::int64_t count_of, std::int64_t n, const double4a* x,
                                   Images<double> images, const std::int32_t* indices,
                                   const std::int32_t* counts, SpinDevice m, SpinOfAtoms own,
                                   const double* rates,
                                   const double* spins, const double* sizes, double* fields) {
    __shared__ double steps[81];
    fill_steps(images, steps);
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count_of) return;
    const double size = sizes[i];
    if (rates[i] == 0.0 || !(size > 0.0)) {
        fields[3 * i] = fields[3 * i + 1] = fields[3 * i + 2] = 0.0;
        return;
    }
    const double4a xi = x[i];
    const double e[3] = {spins[3 * i], spins[3 * i + 1], spins[3 * i + 2]};
    double pull[3] = {0.0, 0.0, 0.0};
    const int count = !OfAtoms || m.cut2 > 0.0 ? counts[i] : 0;
    for (int k = 0; k < count; ++k) {
        const auto packed = static_cast<std::uint32_t>(indices[static_cast<std::int64_t>(k) * n + i]);
        const std::int64_t j = packed & kIndexMask;
        if (!(sizes[j] > 0.0)) continue;
        const double4a xj = x[j];
        double d[3] = {xj.x - xi.x, xj.y - xi.y, xj.z - xi.z};
        add_step(steps, packed >> kIndexBits, d[0], d[1], d[2]);
        const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if (!(r2 <= m.cut2)) continue;
        double slope;
        const double coupling = calculators::spin_exchange(m.exchange, r2, slope);
        pull[0] += coupling * spins[3 * j];
        pull[1] += coupling * spins[3 * j + 1];
        pull[2] += coupling * spins[3 * j + 2];
    }
    const double* axis = m.axis;
    double anisotropy = m.anisotropy;
    if constexpr (OfAtoms) {
        add_bonds(own, spins, i, pull);
        anisotropy = axis_of(m, own, i, axis);
    }
    const double axial = 2.0 * anisotropy * (e[0] * axis[0] + e[1] * axis[1] + e[2] * axis[2]);
    for (int a = 0; a < 3; ++a) {
        pull[a] = 2.0 * pull[a] + axial * axis[a];
    }
    const double along = pull[0] * e[0] + pull[1] * e[1] + pull[2] * e[2];
    const double m2 = size * size;
    const double slope = 2.0 * m.landau[0] + m2 * (4.0 * m.landau[1] + 6.0 * m.landau[2] * m2);
    for (int a = 0; a < 3; ++a) {
        fields[3 * i + a] = (pull[a] - along * e[a]) / size + m.field[a] - slope * size * e[a];
    }
}

// The index by which an atom draws its random numbers.
__device__ inline std::uint64_t drawn_by(const std::int32_t* original, std::int64_t i) {
    return original != nullptr ? static_cast<std::uint64_t>(original[i])
                               : static_cast<std::uint64_t>(i);
}

// The moment of direction e and size given, set from the vector v.
__device__ inline void set_moment(const double* v, double* e, double* size) {
    const double s = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    *size = s;
    const double inverse = s > 0.0 ? 1.0 / s : 0.0;
    e[0] = v[0] * inverse;
    e[1] = v[1] * inverse;
    e[2] = v[2] * inverse;
}

__global__ void spin_bathe_kernel(std::int64_t count_of, double move, double width,
                                  std::uint64_t seed, std::uint64_t kick, bool held,
                                  const std::int32_t* original, const double* rates,
                                  const double* fields, double* spins, double* sizes) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count_of || rates[i] == 0.0) return;
    double xi[3] = {0.0, 0.0, 0.0};
    if (width > 0.0) {
        random::normal3(seed, kSizeStream, drawn_by(original, i), kick, xi);
    }
    // moments held on their spheres: a constant that grows with the size
    const double size = sizes[i];
    const double grown = held ? size : 1.0;
    const double root = held ? sqrt(size) : 1.0;
    double by[3];
    double along = 0.0;
    for (int a = 0; a < 3; ++a) {
        by[a] = move * fields[3 * i + a] * grown;
        if (width > 0.0) by[a] += width * xi[a] * root;
        along += by[a] * spins[3 * i + a];
    }
    double v[3];
    if (!held) {
        for (int a = 0; a < 3; ++a) {
            v[a] = spins[3 * i + a] * size + by[a];
        }
        set_moment(v, spins + 3 * i, sizes + i);
        return;
    }
    // along the great circle of the part of the move across the moment, by
    // its length
    double length2 = 0.0;
    for (int a = 0; a < 3; ++a) {
        by[a] -= along * spins[3 * i + a];
        length2 += by[a] * by[a];
    }
    const double angle = sqrt(length2) / size;
    const double c = cos(angle);
    const double s = angle > 0.0 ? sin(angle) / (angle * size) : 1.0 / size;
    for (int a = 0; a < 3; ++a) {
        v[a] = spins[3 * i + a] * c + by[a] * s;
    }
    double kept = size;
    set_moment(v, spins + 3 * i, &kept);
}

// found, rests: where the middle and its rest go, not at the start.
__global__ void spin_turn_kernel(std::int64_t count_of, bool start, double half, double rate,
                                 double damping, double width2, std::uint64_t seed,
                                 std::uint64_t draw, const std::int32_t* original,
                                 const double* rates, const double* fields, double* spins,
                                 double* sizes, double* from, double* found, double* rests) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count_of) return;
    if (rates[i] == 0.0) {
        for (int a = 0; a < 3 && !start; ++a) {
            found[3 * i + a] = rests[3 * i + a] = 0.0;
        }
        return;
    }
    const double size = sizes[i];
    const double e[3] = {spins[3 * i], spins[3 * i + 1], spins[3 * i + 2]};
    if (start) {
        for (int a = 0; a < 3; ++a) {
            from[3 * i + a] = e[a] * size;
        }
    }
    const double base[3] = {from[3 * i], from[3 * i + 1], from[3 * i + 2]};
    const double base2 = base[0] * base[0] + base[1] * base[1] + base[2] * base[2];
    double w[3] = {rate * fields[3 * i], rate * fields[3 * i + 1], rate * fields[3 * i + 2]};
    const bool noisy = width2 > 0.0 && base2 > 0.0;
    if (damping != 0.0 || noisy) {
        // the damping turns the moment toward its field: -alpha w x e
        const double toward[3] = {w[1] * e[2] - w[2] * e[1], w[2] * e[0] - w[0] * e[2],
                                  w[0] * e[1] - w[1] * e[0]};
        double noise[3] = {0.0, 0.0, 0.0};
        if (noisy) {
            random::normal3(seed, kSpinStream, drawn_by(original, i), draw, noise);
        }
        const double width = noisy ? sqrt(width2 / sqrt(base2)) : 0.0;
        const double gilbert = 1.0 / (1.0 + damping * damping);
        for (int a = 0; a < 3; ++a) {
            w[a] -= damping * toward[a];
            if (noisy) w[a] += width * noise[a];
            w[a] *= gilbert;
        }
    }
    // the torque alone: the part of the rate across the moment
    const double along = w[0] * e[0] + w[1] * e[1] + w[2] * e[2];
    double t[3];
    for (int a = 0; a < 3; ++a) {
        t[a] = half * (w[a] - along * e[a]);
    }
    // m' = m + t x (m + m'): the Cayley transform of the rotation
    const double y[3] = {base[0] + t[1] * base[2] - t[2] * base[1],
                         base[1] + t[2] * base[0] - t[0] * base[2],
                         base[2] + t[0] * base[1] - t[1] * base[0]};
    const double dot = t[0] * y[0] + t[1] * y[1] + t[2] * y[2];
    const double scale = 1.0 / (1.0 + t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    double to[3] = {(y[0] + t[1] * y[2] - t[2] * y[1] + t[0] * dot) * scale,
                    (y[1] + t[2] * y[0] - t[0] * y[2] + t[1] * dot) * scale,
                    (y[2] + t[0] * y[1] - t[1] * y[0] + t[2] * dot) * scale};
    // the middle of the turn, with the size of the start
    double middle2 = 0.0;
    for (int a = 0; a < 3; ++a) {
        to[a] += base[a];
        middle2 += to[a] * to[a];
    }
    const double longer = middle2 > 0.0 ? sqrt(base2 / middle2) : 1.0;
    for (int a = 0; a < 3; ++a) {
        to[a] *= longer;
    }
    if (start) {
        set_moment(to, spins + 3 * i, sizes + i);
        return;
    }
    for (int a = 0; a < 3; ++a) {
        found[3 * i + a] = to[a];
        rests[3 * i + a] = to[a] - e[a] * size;
    }
}

// The products of the rests of an atom (r1, r2 null for those not there), a
// column each, and the square of the newest.
__global__ void spin_rests_kernel(std::int64_t n, const double* r0, const double* r1,
                                  const double* r2, double* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double* r[3] = {r0, r1, r2};
    int column = 0;
    for (int a = 0; a < 3; ++a) {
        for (int b = a; b < 3; ++b) {
            double s = 0.0;
            for (int k = 0; k < 3 && r[a] != nullptr && r[b] != nullptr; ++k) {
                s += r[a][3 * i + k] * r[b][3 * i + k];
            }
            out[column * n + i] = s;
            ++column;
        }
    }
    out[column * n + i] = out[i];
}

__global__ void spin_mix_kernel(std::int64_t n, double w0, double w1, double w2,
                                const double* rates, const double* m0, const double* m1,
                                const double* m2, double* spins, double* sizes) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || rates[i] == 0.0) return;
    double v[3];
    for (int a = 0; a < 3; ++a) {
        v[a] = w0 * m0[3 * i + a];
        if (w1 != 0.0) v[a] += w1 * m1[3 * i + a];
        if (w2 != 0.0) v[a] += w2 * m2[3 * i + a];
    }
    set_moment(v, spins + 3 * i, sizes + i);
}

// The end of a turn from its start and its middle: the start mirrored at the
// middle.
__global__ void spin_end_kernel(std::int64_t n, const double* rates, const double* from,
                                const double* middle, double* spins, double* sizes) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || rates[i] == 0.0) return;
    double along = 0.0, middle2 = 0.0;
    for (int a = 0; a < 3; ++a) {
        along += from[3 * i + a] * middle[3 * i + a];
        middle2 += middle[3 * i + a] * middle[3 * i + a];
    }
    const double twice = middle2 > 0.0 ? 2.0 * along / middle2 : 0.0;
    double v[3];
    for (int a = 0; a < 3; ++a) {
        v[a] = twice * middle[3 * i + a] - from[3 * i + a];
    }
    set_moment(v, spins + 3 * i, sizes + i);
}

const std::int32_t* original(const Atoms::Impl& a) {
    return a.original.size() == static_cast<std::size_t>(a.n) ? a.original.data() : nullptr;
}

void alone(const Atoms::Impl& a) {
    if (a.owned >= 0) {
        throw std::logic_error("the moments do not turn on several processes");
    }
}

// Whether the moments and their fields are there to move them together.
void together(const Atoms::Impl& a) {
    alone(a);
    if (a.spins.size() != static_cast<std::size_t>(3 * a.n) ||
        a.spin_fields.size() != static_cast<std::size_t>(3 * a.n)) {
        throw std::logic_error("the fields of the moments were not computed");
    }
}

// Whether a middle of a turn was found.
void turning(const Atoms::Impl& a) {
    together(a);
    if (a.spin_tried == 0 || a.spin_found[0].size() != static_cast<std::size_t>(3 * a.n)) {
        throw std::logic_error("no middle of a turn of the moments was found");
    }
}

class Spin final : public SpinModel {
public:
    explicit Spin(const SpinParameters& p) : p_(p) {
        if (!(p.cutoff > 0.0) || p.distances.size() != p.couplings.size()) {
            throw std::invalid_argument("inconsistent terms of the moments");
        }
        if (!p.distances.empty()) {
            std::vector<double> middles;
            for (std::size_t k = 0; k + 1 < p.distances.size(); ++k) {
                middles.push_back(0.5 * (p.distances[k] + p.distances[k + 1]));
            }
            middles.push_back(0.0);  // never read: a buffer holds one number at least
            middles_.upload(middles.data(), middles.size());
            couplings_.upload(p.couplings.data(), p.couplings.size());
        }
    }

    double cutoff() const override { return p_.cutoff; }
    int species() const override { return 1; }

    void compute(Atoms& atoms, Neighbors& neighbors, const Box& box, bool energy, bool virial,
                 bool atomic) override {
        Atoms::Impl& a = atoms.impl();
        Neighbors::Impl& l = neighbors.impl();
        fits(a, l);
        virial = virial || atomic;
        const std::int64_t n = a.n;
        if (virial) a.virials.resize(static_cast<std::size_t>(9 * n));
        const double4a* x = l.local<double>(a, box);
        const Images<double> b = l.steps<double>(box);
        const SpinDevice m = terms();
        const SpinOfAtoms own = of_atoms(a);
        const std::int64_t count = a.active();
        const unsigned g = blocks(count);
        double* e = energy ? a.energies.data() : nullptr;
        double* w = virial ? a.virials.data() : nullptr;
        const auto* idx = l.indices.data();
        const auto* cnt = l.counts.data();
        const double* s = a.spins.data();
        const double* sizes = a.spin_sizes.data();
        if (energy && virial) {
            spin_force<true, true>
                <<<g, kBlock>>>(count, n, x, b, idx, cnt, m, own, s, sizes, a.forces.data(), e,
                                   w);
        } else if (energy) {
            spin_force<true, false>
                <<<g, kBlock>>>(count, n, x, b, idx, cnt, m, own, s, sizes, a.forces.data(), e,
                                   w);
        } else if (virial) {
            spin_force<false, true>
                <<<g, kBlock>>>(count, n, x, b, idx, cnt, m, own, s, sizes, a.forces.data(), e,
                                   w);
        } else {
            spin_force<false, false>
                <<<g, kBlock>>>(count, n, x, b, idx, cnt, m, own, s, sizes, a.forces.data(), e,
                                   w);
        }
        MDAPY_LAUNCHED();
        if (energy && own.bonds.neighbors != nullptr) {
            spin_bonds_kernel<<<g, kBlock>>>(count, own, m.offset, s, e);
            MDAPY_LAUNCHED();
        }
        a.has_energies = energy;
        a.has_virials = a.has_atomic_virials = virial;
    }

    void set_order(const Atoms& atoms, const Neighbors& neighbors, const std::int64_t* order,
                   const std::int64_t* starts, std::int64_t cells, const std::int64_t* colors,
                   int count) override {
        const Atoms::Impl& a = atoms.impl();
        if (cells < 1 || count < 1 || colors[0] != 0 || colors[count] != cells ||
            starts[0] != 0 || starts[cells] != a.n) {
            throw std::invalid_argument("the order of a sweep does not hold every atom once");
        }
        // where the atoms are on the device since its last build
        const std::vector<std::int32_t>& original = a.order();  // the atom at each place
        std::vector<std::int32_t> place(original.size());
        for (std::size_t p = 0; p < original.size(); ++p) {
            place[static_cast<std::size_t>(original[p])] = static_cast<std::int32_t>(p);
        }
        std::vector<std::int32_t> places(static_cast<std::size_t>(a.n));
        std::vector<char> seen(static_cast<std::size_t>(a.n), 0);
        for (std::int64_t k = 0; k < a.n; ++k) {
            const std::int64_t i = order[k];
            if (i < 0 || i >= a.n || seen[static_cast<std::size_t>(i)] != 0) {
                throw std::invalid_argument("the order of a sweep does not hold every atom once");
            }
            seen[static_cast<std::size_t>(i)] = 1;
            places[static_cast<std::size_t>(k)] =
                place.empty() ? static_cast<std::int32_t>(i) : place[static_cast<std::size_t>(i)];
        }
        for (std::int64_t c = 0; c < cells; ++c) {
            if (starts[c] > starts[c + 1]) {
                throw std::invalid_argument("the cells of a sweep are not in order");
            }
        }
        places_.upload(places.data(), places.size());
        starts_.upload(starts, static_cast<std::size_t>(cells + 1));
        colors_.assign(colors, colors + count + 1);
        serial_ = neighbors.impl().serial;
        ordered_ = true;
    }

    void sweep(Atoms& atoms, Neighbors& neighbors, const Box& box, double h, bool backward,
               bool cayley, int iterations, double damping, double kt, std::uint64_t seed,
               std::uint64_t draw) override {
        Atoms::Impl& a = atoms.impl();
        Neighbors::Impl& l = neighbors.impl();
        fits(a, l);
        if (!ordered_ || serial_ != l.serial ||
            places_.size() != static_cast<std::size_t>(a.n)) {
            throw std::logic_error("the order of the sweep is not that of the neighbor list");
        }
        if (a.owned >= 0) {
            throw std::logic_error("the moments do not turn on several processes");
        }
        const std::int64_t n = a.n;
        const double4a* x = l.local<double>(a, box);
        const Images<double> b = l.steps<double>(box);
        const SpinDevice m = terms();
        const SpinOfAtoms own = of_atoms(a);
        SpinTurn turn{h, cayley, iterations, damping, p_.anisotropy,
                      {p_.axis[0], p_.axis[1], p_.axis[2]}};
        SpinBath bath{0.0, seed, draw, a.original.size() == static_cast<std::size_t>(n)
                                           ? a.original.data()
                                           : nullptr};
        if (damping > 0.0 && kt > 0.0) {
            bath.width2 = 2.0 * damping * (1.0 + damping * damping) * kt / h;
        }
        const int count = static_cast<int>(colors_.size()) - 1;
        for (int at = 0; at < count; ++at) {
            const int q = backward ? count - 1 - at : at;
            const std::int64_t first = colors_[static_cast<std::size_t>(q)];
            const std::int64_t cells = colors_[static_cast<std::size_t>(q) + 1] - first;
            if (cells == 0) continue;
            const auto launch = [&]<bool OfAtoms>() {
                spin_sweep_kernel<OfAtoms><<<blocks(cells), kBlock>>>(
                    cells, starts_.data() + first, places_.data(), backward ? 1 : 0, n, x, b,
                    l.indices.data(), l.counts.data(), m, own, turn, bath, a.spin_rates.data(),
                    a.spin_sizes.data(), a.spins.data());
                MDAPY_LAUNCHED();
            };
            p_.of_atoms ? launch.template operator()<true>() : launch.template operator()<false>();
        }
    }

    void fields(Atoms& atoms, Neighbors& neighbors, const Box& box) override {
        Atoms::Impl& a = atoms.impl();
        Neighbors::Impl& l = neighbors.impl();
        fits(a, l);
        alone(a);
        const std::int64_t n = a.n;
        a.spin_fields.resize(static_cast<std::size_t>(3 * n));
        const double4a* x = l.local<double>(a, box);
        const Images<double> b = l.steps<double>(box);
        const SpinDevice m = terms();
        const SpinOfAtoms own = of_atoms(a);
        const auto launch = [&]<bool OfAtoms>() {
            spin_fields_kernel<OfAtoms><<<blocks(n), kBlock>>>(
                n, n, x, b, l.indices.data(), l.counts.data(), m, own, a.spin_rates.data(),
                a.spins.data(), a.spin_sizes.data(), a.spin_fields.data());
            MDAPY_LAUNCHED();
        };
        p_.of_atoms ? launch.template operator()<true>() : launch.template operator()<false>();
    }

    bool magnetic() const override { return true; }

private:
    void fits(const Atoms::Impl& a, const Neighbors::Impl& l) const {
        if (l.n != a.n || l.builds == 0 || l.cutoff + 1e-12 < p_.cutoff) {
            throw std::logic_error("the neighbor list does not fit the atoms or the cutoff");
        }
        if (a.spins.size() != static_cast<std::size_t>(3 * a.n)) {
            throw std::logic_error("the atoms have no magnetic moments on the device");
        }
    }

    // Of a model of them, the terms the atoms have of their own, at their places.
    SpinOfAtoms of_atoms(Atoms::Impl& a) const {
        if (!p_.of_atoms) return {nullptr, {}};
        if (a.spin_axes.size() != static_cast<std::size_t>(4 * a.n) ||
            (!p_.by_distance && a.bond_list == nullptr)) {
            throw std::logic_error("the atoms have no terms of their moments on the device");
        }
        return {a.spin_axes.data(), a.bonds()};
    }

    SpinDevice terms() const {
        SpinDevice m{};
        m.exchange = SpinExchange{p_.a, p_.b, p_.d, static_cast<int>(p_.distances.size()),
                                  middles_.data(), couplings_.data()};
        m.cut2 = p_.by_distance ? p_.cutoff * p_.cutoff : 0.0;
        m.offset = p_.offset;
        m.anisotropy = p_.anisotropy;
        for (int a = 0; a < 3; ++a) {
            m.axis[a] = p_.axis[a];
            m.field[a] = p_.field[a];
            m.landau[a] = p_.landau[a];
        }
        return m;
    }

    SpinParameters p_;
    Buffer<double> middles_, couplings_;
    Buffer<std::int32_t> places_;
    Buffer<std::int64_t> starts_;
    std::vector<std::int64_t> colors_;
    std::uint64_t serial_ = 0;
    bool ordered_ = false;
};

}  // namespace

void bathe_moments(Atoms& atoms, double move, double width, std::uint64_t seed,
                   std::uint64_t kick, bool held) {
    Atoms::Impl& a = atoms.impl();
    together(a);
    spin_bathe_kernel<<<blocks(a.n), kBlock>>>(a.n, move, width, seed, kick, held, original(a),
                                              a.spin_rates.data(), a.spin_fields.data(),
                                              a.spins.data(), a.spin_sizes.data());
    MDAPY_LAUNCHED();
}

void turn_moments(Atoms& atoms, bool start, double half, double rate, double damping,
                  double width2, std::uint64_t seed, std::uint64_t draw, double* out) {
    Atoms::Impl& a = atoms.impl();
    together(a);
    const std::int64_t n = a.n;
    const auto size = static_cast<std::size_t>(3 * n);
    if (start) {
        a.spin_from.resize(size);
        a.spin_tried = 0;
    } else {
        if (a.spin_from.size() != size) {
            throw std::logic_error("a turn of the moments was not started");
        }
        // the oldest makes room for the newest
        for (int k = 2; k > 0; --k) {
            a.spin_found[k].swap(a.spin_found[k - 1]);
            a.spin_rests[k].swap(a.spin_rests[k - 1]);
        }
        a.spin_found[0].resize(size);
        a.spin_rests[0].resize(size);
        a.spin_tried = std::min(a.spin_tried + 1, 3);
    }
    spin_turn_kernel<<<blocks(n), kBlock>>>(
        n, start, half, rate, damping, width2, seed, draw, original(a), a.spin_rates.data(),
        a.spin_fields.data(), a.spins.data(), a.spin_sizes.data(), a.spin_from.data(),
        start ? nullptr : a.spin_found[0].data(), start ? nullptr : a.spin_rests[0].data());
    MDAPY_LAUNCHED();
    if (start) return;
    a.spin_sums.resize(static_cast<std::size_t>(7 * n));
    spin_rests_kernel<<<blocks(n), kBlock>>>(
        n, a.spin_rests[0].data(), a.spin_tried > 1 ? a.spin_rests[1].data() : nullptr,
        a.spin_tried > 2 ? a.spin_rests[2].data() : nullptr, a.spin_sums.data());
    MDAPY_LAUNCHED();
    out[0] = std::sqrt(largest(a.spin_sums.data() + 6 * n, n));
    sum_columns(a.spin_sums.data(), 6, n, out + 1);
}

void mix_moments(Atoms& atoms, const double* weights) {
    Atoms::Impl& a = atoms.impl();
    turning(a);
    if ((a.spin_tried < 2 && weights[1] != 0.0) || (a.spin_tried < 3 && weights[2] != 0.0)) {
        throw std::logic_error("a weight of a middle that was not found");
    }
    spin_mix_kernel<<<blocks(a.n), kBlock>>>(a.n, weights[0], weights[1], weights[2],
                                            a.spin_rates.data(), a.spin_found[0].data(),
                                            a.spin_found[1].data(), a.spin_found[2].data(),
                                            a.spins.data(), a.spin_sizes.data());
    MDAPY_LAUNCHED();
}

void end_turn(Atoms& atoms) {
    Atoms::Impl& a = atoms.impl();
    turning(a);
    spin_end_kernel<<<blocks(a.n), kBlock>>>(a.n, a.spin_rates.data(), a.spin_from.data(),
                                            a.spin_found[0].data(), a.spins.data(),
                                            a.spin_sizes.data());
    MDAPY_LAUNCHED();
    a.spin_tried = 0;
}

std::unique_ptr<SpinModel> make_spin(const SpinParameters& parameters) {
    return std::make_unique<Spin>(parameters);
}

}  // namespace mdapy::cuda
