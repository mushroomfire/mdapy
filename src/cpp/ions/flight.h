// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// One step of an ion that slows down among atoms: the forces act between the
// ion and each atom near it, never between two atoms (the recoil interaction
// approximation). The atoms near the ion are given by the caller, as the
// driver of ranges.cpp does; nothing here allocates.
//
// The step is velocity Verlet. Its length is a part of the distance of the atom
// that the ion approaches fastest, for the distance in the middle of the step,
// so that the steps into a collision mirror those out of it and the energy
// comes back. Units: Angstrom, eV, ps; a mass is in eV ps^2 / A^2.

#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIP__) || defined(__HIPCC__)
#define MDAPY_IONS __host__ __device__ inline
#else
#define MDAPY_IONS inline
#endif

namespace mdapy::ions {

inline constexpr double kStepPart = 0.1;     // of the distance of an atom
inline constexpr double kLongestStep = 0.2;  // Angstrom
inline constexpr double kDensityReach = 4.0;
// An ion below this energy over this path has stopped.
inline constexpr double kStopEnergy = 5.0;
inline constexpr double kStopPath = 0.5;

// The repulsion of a pair, charge s(r) / r + shift + slope r, zero with its
// force at the cutoff: a cubic polynomial of s in each of `count` even intervals.
struct Repulsion {
    const double* coefficients;  // (count, 4)
    int count;
    double inverse_step;
    double charge, shift, slope;
    double cutoff;
};

// Stopping powers in eV/A at rising energies, linear in between and
// proportional to the velocity below the first.
struct Stopping {
    const double* energies;
    const double* values;
    int count;
};

// The stopping relative to its mean, by the density of the electrons at the
// ion: a power of it, or a table if count is not 0.
struct Local {
    const double* densities;
    const double* factors;
    int count;
    double power;
};

struct Near {
    double position[3];
    double velocity[3];
    double site[3];       // in the crystal without displacement
    std::uint64_t image;  // the key of its image and its layer
    std::int32_t atom;
    std::int32_t kind;
    bool moved;
};

struct Flight {
    double position[3];
    double velocity[3];
    double force[3];
    double potential;
};

MDAPY_IONS double dot(const double* a, const double* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

MDAPY_IONS double kinetic(const double* velocity, double mass) {
    return 0.5 * mass * dot(velocity, velocity);
}

MDAPY_IONS double repulsion(const Repulsion& pair, double r, double& force) {
    const double place = r * pair.inverse_step;
    int i = static_cast<int>(place);
    if (i >= pair.count) i = pair.count - 1;
    const double t = place - i;
    const double* c = pair.coefficients + 4 * i;
    const double s = c[0] + t * (c[1] + t * (c[2] + t * c[3]));
    const double ds = (c[1] + t * (2.0 * c[2] + 3.0 * t * c[3])) * pair.inverse_step;
    force = pair.charge * (s / r - ds) / r - pair.slope;
    return pair.charge * s / r + pair.shift + pair.slope * r;
}

// Values of a table with rising places, linear in between, the last beyond it;
// `place` must not be below the first.
MDAPY_IONS double between(const double* places, const double* values, int count, double place) {
    if (place >= places[count - 1]) return values[count - 1];
    int low = 0, high = count - 1;
    while (high - low > 1) {
        const int middle = (low + high) / 2;
        (places[middle] <= place ? low : high) = middle;
    }
    const double t = (place - places[low]) / (places[high] - places[low]);
    return values[low] + t * (values[high] - values[low]);
}

MDAPY_IONS double stopping_power(const Stopping& table, double energy) {
    if (energy < table.energies[0]) return table.values[0] * sqrt(energy / table.energies[0]);
    return between(table.energies, table.values, table.count, energy);
}

MDAPY_IONS double local_factor(const Local& local, double density) {
    if (local.count == 0) return pow(density, local.power);
    if (density < local.densities[0]) return local.factors[0] * density / local.densities[0];
    return between(local.densities, local.factors, local.count, density);
}

// The force on the ion and `push`, the part of it from each atom, which acts on
// that atom the other way round. An atom within the cutoff moves from then on.
MDAPY_IONS void forces(const Repulsion* pairs, Flight& ion, Near* atoms, double (*push)[3],
                       int count) {
    for (int d = 0; d < 3; ++d) ion.force[d] = 0.0;
    ion.potential = 0.0;
    for (int i = 0; i < count; ++i) {
        const Repulsion& pair = pairs[atoms[i].kind];
        double apart[3];
        for (int d = 0; d < 3; ++d) apart[d] = ion.position[d] - atoms[i].position[d];
        const double r2 = dot(apart, apart);
        push[i][0] = push[i][1] = push[i][2] = 0.0;
        if (r2 >= pair.cutoff * pair.cutoff) continue;
        atoms[i].moved = true;
        const double r = sqrt(r2);
        double size;
        ion.potential += repulsion(pair, r, size);
        for (int d = 0; d < 3; ++d) {
            push[i][d] = size / r * apart[d];
            ion.force[d] += push[i][d];
        }
    }
}

// The inverse of the longest step that every atom near the ion allows.
MDAPY_IONS double step_rate(const Repulsion* pairs, const double* inverse_masses,
                            double ion_mass, const Flight& ion, const Near* atoms, int count) {
    double most = sqrt(dot(ion.velocity, ion.velocity)) / kLongestStep;
    for (int i = 0; i < count; ++i) {
        const double cutoff = pairs[atoms[i].kind].cutoff;
        double apart[3], past[3];
        for (int d = 0; d < 3; ++d) {
            apart[d] = ion.position[d] - atoms[i].position[d];
            past[d] = ion.velocity[d] - atoms[i].velocity[d];
        }
        const double r2 = dot(apart, apart);
        if (r2 >= cutoff * cutoff) continue;
        const double r = sqrt(r2);
        // the relative speed that the two reach when they are apart
        const double inverse = 1.0 / ion_mass + inverse_masses[atoms[i].kind];
        const double speed = sqrt(dot(past, past) + 2.0 * ion.potential * inverse);
        const double opening = dot(apart, past) / r;
        const double close = (speed - 0.5 * kStepPart * opening) / (kStepPart * r);
        const double far = speed / kLongestStep;
        const double rate = close > far ? close : far;
        if (rate > most) most = rate;
    }
    return most;
}

MDAPY_IONS void kick(const double* inverse_masses, double ion_mass, double half, Flight& ion,
                     Near* atoms, const double (*push)[3], int count) {
    for (int d = 0; d < 3; ++d) ion.velocity[d] += half / ion_mass * ion.force[d];
    for (int i = 0; i < count; ++i) {
        if (!atoms[i].moved) continue;
        const double size = half * inverse_masses[atoms[i].kind];
        for (int d = 0; d < 3; ++d) atoms[i].velocity[d] -= size * push[i][d];
    }
}

MDAPY_IONS void drift(double step, Flight& ion, Near* atoms, int count) {
    for (int d = 0; d < 3; ++d) ion.position[d] += step * ion.velocity[d];
    for (int i = 0; i < count; ++i) {
        if (!atoms[i].moved) continue;
        for (int d = 0; d < 3; ++d) atoms[i].position[d] += step * atoms[i].velocity[d];
    }
}

// Slows the ion for a step; returns the energy that it loses to the electrons.
MDAPY_IONS double brake(double power, double step, double ion_mass, Flight& ion) {
    const double speed = sqrt(dot(ion.velocity, ion.velocity));
    if (!(speed > 0.0)) return 0.0;
    double less = power * step / ion_mass;
    if (less > speed) less = speed;
    for (int d = 0; d < 3; ++d) ion.velocity[d] *= (speed - less) / speed;
    return 0.5 * ion_mass * less * (2.0 * speed - less);
}

// The electrons per A^3 of the free atoms at the ion: a table of `points` even
// intervals up to kDensityReach for each kind, linear in between.
MDAPY_IONS double density_at(const double* table, int points, const double* position,
                             const Near* atoms, int count) {
    double sum = 0.0;
    for (int i = 0; i < count; ++i) {
        double apart[3];
        for (int d = 0; d < 3; ++d) apart[d] = position[d] - atoms[i].position[d];
        const double r2 = dot(apart, apart);
        if (r2 >= kDensityReach * kDensityReach) continue;
        const double place = sqrt(r2) * points / kDensityReach;
        int k = static_cast<int>(place);
        if (k >= points) k = points - 1;
        const double* values = table + atoms[i].kind * (points + 1) + k;
        sum += values[0] + (place - k) * (values[1] - values[0]);
    }
    return sum;
}

}  // namespace mdapy::ions

#undef MDAPY_IONS
