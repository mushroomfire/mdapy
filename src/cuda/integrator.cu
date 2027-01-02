// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The steps of MDAPY's molecular dynamics on every atom, on the device: the
// same arithmetic as simulation/_integrator.py does with NumPy, which keeps
// the variables of the thermostats and the barostat and calls these.


#include <algorithm>
#include <stdexcept>
#include <vector>

#include "core/philox.h"
#include "cuda/atoms.cuh"
#include "monte_carlo/force_bias.h"

namespace mdapy::cuda {

namespace {

// The noise of an atom: three Gaussian numbers of Philox4x64 from the seed, the
// stream, the index of the atom in the caller's order and the number of the
// draw (core/philox.h), the numbers the processor draws. The streams of the
// thermostat and of the baths, as in simulation/_integrator.py.
constexpr std::uint64_t kThermostatStream = 0;
constexpr std::uint64_t kBathStream = 1;
constexpr std::uint64_t kElectronStream = 4;  // of a two-temperature model

// The index of the atom at each place by which it draws its noise: its index
// among all the atoms when they are set, under MPI, else in the caller's
// order; original none while the order is the caller's.
struct Indices {
    const std::int32_t* original;
    const std::int64_t* ids;
};

__device__ inline std::uint64_t caller_index(std::int64_t i, Indices at) {
    if (at.ids != nullptr) return static_cast<std::uint64_t>(at.ids[i]);
    return at.original != nullptr ? static_cast<std::uint64_t>(at.original[i])
                                  : static_cast<std::uint64_t>(i);
}

Indices original_of(const Atoms::Impl& a) {
    const auto n = static_cast<std::size_t>(a.n);
    return {a.original.size() == n ? a.original.data() : nullptr,
            a.ids.size() == n ? a.ids.data() : nullptr};
}

// A box, its vectors in rows.
struct Cell {
    double h[9];
};

// One thread for each component, so that the reads and writes are coalesced.
__global__ void kick_kernel(std::int64_t components, double c, const double* f, const double* m,
                            double* v) {
    const std::int64_t k = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= components) return;
    v[k] += c * f[k] / m[k / 3];
}

// Of each atom its momentum, the product of its velocity and the root of both
// masses, the masses and that root.
__global__ void momenta_kernel(std::int64_t n, const double* m, const double* m_new,
                               const double* v, double* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double root = sqrt(m[i] * m_new[i]);
    for (int k = 0; k < 3; ++k) {
        out[k * n + i] = m[i] * v[3 * i + k];
        out[(3 + k) * n + i] = root * v[3 * i + k];
    }
    out[6 * n + i] = m[i];
    out[7 * n + i] = m_new[i];
    out[8 * n + i] = root;
}

// v s - s both + along, s the root of the old mass over the new one.
__global__ void turn_kernel(std::int64_t n, const double* m, const double* m_new, double3 both,
                            double3 along, double* v) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double s = sqrt(m[i] / m_new[i]);
    v[3 * i] = s * (v[3 * i] - both.x) + along.x;
    v[3 * i + 1] = s * (v[3 * i + 1] - both.y) + along.y;
    v[3 * i + 2] = s * (v[3 * i + 2] - both.z) + along.z;
}

// kick then drift, as one pass: the same arithmetic.
__global__ void kick_drift_kernel(std::int64_t n, double c, double dt, const double* f,
                                  const double* m, double* v, double4a* x) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double mass = m[i];
    double u[3];
    for (int a = 0; a < 3; ++a) {
        u[a] = v[3 * i + a] + c * f[3 * i + a] / mass;
        v[3 * i + a] = u[a];
    }
    double4a p = x[i];
    p.x += dt * u[0];
    p.y += dt * u[1];
    p.z += dt * u[2];
    x[i] = p;
}

__global__ void drift_kernel(std::int64_t n, double dt, const double* v, double4a* x) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double4a p = x[i];
    p.x += dt * v[3 * i];
    p.y += dt * v[3 * i + 1];
    p.z += dt * v[3 * i + 2];
    x[i] = p;
}

__global__ void reflect_kernel(std::int64_t n, double3 normal, double offset, double speed,
                               double4a* x, double* v) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double4a p = x[i];
    const double depth = p.x * normal.x + p.y * normal.y + p.z * normal.z - offset;
    if (!(depth < 0.0)) return;
    p.x -= 2.0 * depth * normal.x;
    p.y -= 2.0 * depth * normal.y;
    p.z -= 2.0 * depth * normal.z;
    x[i] = p;
    double* u = v + 3 * i;
    const double change = 2.0 * (speed - (u[0] * normal.x + u[1] * normal.y + u[2] * normal.z));
    u[0] += change * normal.x;
    u[1] += change * normal.y;
    u[2] += change * normal.z;
}

__global__ void indent_kernel(std::int64_t n, int kind, int axis, double sign, double k,
                              double radius, double3 at, Cell box, int3 pbc, const double4a* x,
                              double* f, double* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double4a p = x[i];
    const double u[3] = {p.x, p.y, p.z};
    double push[3] = {0.0, 0.0, 0.0};
    double energy = 0.0;
    if (kind == 2) {
        const double dr = sign * (at.x - u[axis]);
        if (dr < 0.0) {
            push[axis] = -sign * k * dr * dr;
            energy = -k / 3.0 * dr * dr * dr;
        }
    } else {
        double d[3] = {u[0] - at.x, u[1] - at.y, u[2] - at.z};
        if (kind == 1) d[axis] = 0.0;
        // the minimum image of LAMMPS: along z, then y, then x, the tilts carried
        if (pbc.z) {
            const double m = rint(d[2] / box.h[8]);
            for (int c = 0; c < 3; ++c) d[c] -= m * box.h[6 + c];
        }
        if (pbc.y) {
            const double m = rint(d[1] / box.h[4]);
            for (int c = 0; c < 3; ++c) d[c] -= m * box.h[3 + c];
        }
        if (pbc.x) d[0] -= rint(d[0] / box.h[0]) * box.h[0];
        const double r = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        const double dr = sign > 0.0 ? r - radius : radius - r;
        if (dr < 0.0) {
            const double magnitude = sign * k * dr * dr;
            for (int c = 0; c < 3; ++c) push[c] = d[c] * magnitude / r;
            energy = -k / 3.0 * dr * dr * dr;
        }
    }
    for (int c = 0; c < 3; ++c) f[3 * i + c] += push[c];
    out[i] = energy;
    out[n + i] = -push[0];
    out[2 * n + i] = -push[1];
    out[3 * n + i] = -push[2];
}

__global__ void squares_kernel(std::int64_t n, const double* v, double* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double* u = v + 3 * i;
    out[i] = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
}

// The largest time step in which each atom moves no farther than distance, as
// _step_limit of simulation/_integrator.py, its negative in out.
__global__ void step_kernel(std::int64_t n, double distance, double ftm2v, const double* v,
                            const double* f, const double* m, double* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double* u = v + 3 * i;
    const double* g = f + 3 * i;
    const double inverse = 1.0 / m[i];
    const double vsq = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    const double fsq = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    const double dtv = vsq > 0.0 ? distance / sqrt(vsq) : 1.0e20;
    const double dtf = fsq > 0.0 ? sqrt(2.0 * distance / (ftm2v * sqrt(fsq) * inverse)) : 1.0e20;
    double dt = dtv < dtf ? dtv : dtf;
    double square = 0.0;
    for (int k = 0; k < 3; ++k) {
        const double move = dt * u[k] + 0.5 * dt * dt * inverse * g[k] * ftm2v;
        square += move * move;
    }
    const double length = sqrt(square);
    if (length > distance) dt *= distance / length;
    out[i] = -dt;
}

__global__ void msst_kernel(std::int64_t n, double half, double base, double axial, int axis,
                            bool trial, double ftm2v, const double* f, const double* m,
                            double* v, double* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double mass = m[i];
    double sum = 0.0;
    for (int k = 0; k < 3; ++k) {
        const double c = f[3 * i + k] * ftm2v / mass;
        double d = base / mass;
        if (k == axis) d -= axial;
        const double u = v[3 * i + k];
        double w;
        if (fabs(half * d) > 1.0e-06) {
            const double e = exp(d * half);
            w = e * (c + d * u - c / e) / d;
        } else {
            w = u + (c + d * u) * half + 0.5 * (d * d * u + c * d) * half * half;
        }
        if (!trial) v[3 * i + k] = w;
        sum += w * w;
    }
    out[i] = sum;
}

__global__ void scale_kernel(std::int64_t n, double3 factor, double* v) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    v[3 * i] *= factor.x;
    v[3 * i + 1] *= factor.y;
    v[3 * i + 2] *= factor.z;
}

__global__ void shear_kernel(std::int64_t n, double half, double yz, double xz, double xy,
                             double* v) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double* u = v + 3 * i;
    u[0] -= half * (u[1] * xy + u[2] * xz);
    u[1] -= half * u[2] * yz;
}

struct Affine {
    double old_lo[3], inverse[9], lo[3], h[9];
};

__global__ void remap_kernel(std::int64_t n, Affine t, double4a* x) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double4a p = x[i];
    const double r[3] = {p.x - t.old_lo[0], p.y - t.old_lo[1], p.z - t.old_lo[2]};
    double s[3];
    for (int k = 0; k < 3; ++k) {
        s[k] = r[0] * t.inverse[k] + r[1] * t.inverse[3 + k] + r[2] * t.inverse[6 + k];
    }
    p.x = t.lo[0] + (s[0] * t.h[0] + s[1] * t.h[3] + s[2] * t.h[6]);
    p.y = t.lo[1] + (s[0] * t.h[1] + s[1] * t.h[4] + s[2] * t.h[7]);
    p.z = t.lo[2] + (s[0] * t.h[2] + s[1] * t.h[5] + s[2] * t.h[8]);
    x[i] = p;
}

// Gaussian numbers of a counter-based generator: atom i, call counter.
__global__ void langevin_kernel(std::int64_t n, double c1, double c2, double kt,
                                std::uint64_t seed, std::uint64_t counter,
                                Indices original, const double* m, double* v) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double g[3];
    random::normal3(seed, kThermostatStream, caller_index(i, original), counter, g);
    const double sigma = sqrt(kt / m[i]);
    for (int c = 0; c < 3; ++c) {
        v[3 * i + c] = c1 * v[3 * i + c] + c2 * sigma * g[c];
    }
}

// The noise of the Langevin dynamics that keeps the momentum: dv = c2
// sigma g of each atom, the same numbers as langevin_kernel, and m dv and m
// in four columns for their sums.
__global__ void noise_kernel(std::int64_t n, double c2, double kt, std::uint64_t seed,
                             std::uint64_t counter, Indices original, const double* m,
                             double* dv, double* momenta) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double g[3];
    random::normal3(seed, kThermostatStream, caller_index(i, original), counter, g);
    const double sigma = c2 * sqrt(kt / m[i]);
    for (int c = 0; c < 3; ++c) {
        dv[3 * i + c] = sigma * g[c];
        momenta[c * n + i] = m[i] * sigma * g[c];
    }
    momenta[3 * n + i] = m[i];
}

// v = c1 v + dv less the velocity of the center of mass that the noise gives.
__global__ void keep_kernel(std::int64_t n, double c1, double3 center, const double* dv,
                            double* v) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    v[3 * i] = c1 * v[3 * i] + dv[3 * i] - center.x;
    v[3 * i + 1] = c1 * v[3 * i + 1] + dv[3 * i + 1] - center.y;
    v[3 * i + 2] = c1 * v[3 * i + 2] + dv[3 * i + 2] - center.z;
}

// f = (1 - w) kept + w f, or (1 - w) f with no kept forces.
__global__ void mix_kernel(std::int64_t components, double w, const double* kept, double* f) {
    const std::int64_t k = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= components) return;
    f[k] = kept != nullptr ? (1.0 - w) * kept[k] + w * f[k] : (1.0 - w) * f[k];
}

// The forces and energies of springs to sites, the positions unwrapped by
// their images.
__global__ void springs_kernel(std::int64_t n, Cell box, const double4a* x, const int3* images,
                               const double* sites, const double* k, double* f, double* e) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double4a p = x[i];
    const int3 m = images != nullptr ? images[i] : make_int3(0, 0, 0);
    const double u[3] = {p.x, p.y, p.z};
    double squared = 0.0;
    for (int c = 0; c < 3; ++c) {
        const double d = u[c] + m.x * box.h[c] + m.y * box.h[3 + c] + m.z * box.h[6 + c] -
                         sites[3 * i + c];
        f[3 * i + c] = -k[i] * d;
        squared += d * d;
    }
    e[i] = 0.5 * k[i] * squared;
}

// The push of the field through the virial of each atom, in three columns:
// push_b = sum_a field_a W_ab, W in 9 columns xx xy xz yx yy yz zx zy zz.
__global__ void push_kernel(std::int64_t n, std::int64_t pitch, double3 field, const double* w,
                            double* push) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double e[3] = {field.x, field.y, field.z};
    for (int b = 0; b < 3; ++b) {
        double sum = 0.0;
        for (int a = 0; a < 3; ++a) sum += e[a] * w[(3 * a + b) * pitch + i];
        push[b * n + i] = sum;
    }
}

// f += push less its mean.
__global__ void pushed_kernel(std::int64_t n, double3 mean, const double* push, double* f) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    f[3 * i] += push[i] - mean.x;
    f[3 * i + 1] += push[n + i] - mean.y;
    f[3 * i + 2] += push[2 * n + i] - mean.z;
}

// W_i v_i of each atom in three columns.
__global__ void flux_kernel(std::int64_t n, std::int64_t pitch, const double* w, const double* v,
                            double* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int a = 0; a < 3; ++a) {
        double sum = 0.0;
        for (int b = 0; b < 3; ++b) sum += w[(3 * a + b) * pitch + i] * v[3 * i + b];
        out[a * n + i] = sum;
    }
}

// The energy of each atom, its own and its kinetic energy at the velocity
// v + kick f / m.
__global__ void carried_kernel(std::int64_t n, double kick, double mvv2e, const double* own,
                               const double* m, const double* v, const double* f,
                               double* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double square = 0.0;
    for (int a = 0; a < 3; ++a) {
        const double u = v[3 * i + a] + kick * f[3 * i + a] / m[i];
        square += u * u;
    }
    out[i] = own[i] + 0.5 * m[i] * square * mvv2e;
}

// f += field times the energy less its mean.
__global__ void convected_kernel(std::int64_t n, double3 field, double mean, const double* e,
                                 double* f) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double d = e[i] - mean;
    f[3 * i] += d * field.x;
    f[3 * i + 1] += d * field.y;
    f[3 * i + 2] += d * field.z;
}

// E_i v_i of each atom in three columns, E_i its own energy and its kinetic
// energy.
__global__ void energy_flux_kernel(std::int64_t n, double mvv2e, const double* own,
                                   const double* m, const double* v, double* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double* u = v + 3 * i;
    const double e = own[i] + 0.5 * m[i] * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) * mvv2e;
    for (int a = 0; a < 3; ++a) out[a * n + i] = e * u[a];
}

struct Rotation {
    double r[9];
};

// A vector in the axes of the system, w = u R^T, its components along
// which the atom may not move set to zero, and back, w R.
__device__ inline void project(const Rotation& t, std::int32_t m, double* u) {
    double w[3];
    for (int b = 0; b < 3; ++b) {
        w[b] = ((m >> b) & 1) ? u[0] * t.r[3 * b] + u[1] * t.r[3 * b + 1] + u[2] * t.r[3 * b + 2]
                              : 0.0;
    }
    for (int c = 0; c < 3; ++c) {
        u[c] = w[0] * t.r[c] + w[1] * t.r[3 + c] + w[2] * t.r[6 + c];
    }
}

// The vector of each atom projected, and set, the velocities prescribed
// added (null for forces).
__global__ void restrict_kernel(std::int64_t n, Rotation t, const std::int32_t* movable,
                                const double* prescribed, double* v) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const std::int32_t m = movable[i];
    if (m == 7) return;
    double* u = v + 3 * i;
    project(t, m, u);
    if (prescribed != nullptr) {
        for (int c = 0; c < 3; ++c) u[c] += prescribed[3 * i + c];
    }
}

__global__ void add_kernel(std::int64_t components, const double* added, double* f) {
    const std::int64_t k = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k < components) f[k] += added[k];
}

// The forces of the atoms of group bit, zero for the others, in 3 columns.
__global__ void group_force_kernel(std::int64_t n, int bit, const std::int32_t* groups,
                                   const double* f, double* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const bool in = ((groups[i] >> bit) & 1) != 0;
    for (int c = 0; c < 3; ++c) out[c * n + i] = in ? f[3 * i + c] : 0.0;
}

// m |v|^2 of each atom over the components that move freely.
__global__ void free_kinetic_kernel(std::int64_t n, Rotation t, const std::int32_t* movable,
                                    const double* m, const double* v, double* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double u[3] = {v[3 * i], v[3 * i + 1], v[3 * i + 2]};
    if (movable != nullptr && movable[i] != 7) project(t, movable[i], u);
    out[i] = m[i] * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
}

// A Langevin bath on the atoms of group bit: the change of m |v|^2 / 2 of
// each atom in out, zero for the others.
__global__ void bath_kernel(std::int64_t n, int bit, const std::int32_t* groups, double c1,
                            double c2, double kt, std::uint64_t seed, std::uint64_t counter,
                            Indices original, Rotation t,
                            const std::int32_t* movable, const double* m, double* v,
                            double* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = 0.0;
    if (((groups[i] >> bit) & 1) == 0) return;
    double g[3];
    random::normal3(seed, kBathStream, caller_index(i, original), counter, g);
    if (movable != nullptr && movable[i] != 7) project(t, movable[i], g);
    const double mass = m[i], sigma = sqrt(kt / mass);
    double* u = v + 3 * i;
    double before = 0.0, after = 0.0;
    for (int c = 0; c < 3; ++c) {
        before += u[c] * u[c];
        u[c] = c1 * u[c] + c2 * sigma * g[c];
        after += u[c] * u[c];
    }
    out[i] = 0.5 * mass * (after - before);
}

// The axes along which an atom takes part in force-bias Monte Carlo: none outside
// group bit (-1: every atom), those of movable inside (null: all).
__device__ inline int biased_axes(std::int64_t i, int bit, const std::int32_t* groups,
                                  const std::int32_t* movable) {
    if (bit >= 0 && ((groups[i] >> bit) & 1) == 0) return 0;
    return movable != nullptr ? movable[i] : 7;
}

// A move of each atom as the processor makes it (monte_carlo/force_bias.h).
__global__ void force_bias_kernel(std::int64_t n, int bit, const std::int32_t* groups,
                                  const std::int32_t* movable, Rotation t, double most,
                                  double lightest, double kt, std::uint64_t seed,
                                  std::uint64_t draw, Indices original, const double* m,
                                  const double* f, double4a* x) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int axes = biased_axes(i, bit, groups, movable);
    if (axes == 0) return;
    const double pull[3] = {f[3 * i], f[3 * i + 1], f[3 * i + 2]};
    double d[3];
    monte_carlo::force_bias_move(seed, caller_index(i, original), draw, kt,
                                 monte_carlo::reach_of(most, lightest, m[i]), axes, t.r, pull, d);
    double4a p = x[i];
    p.x += d[0];
    p.y += d[1];
    p.z += d[2];
    x[i] = p;
}

__global__ void pull_square_kernel(std::int64_t n, int bit, const std::int32_t* groups,
                                   const std::int32_t* movable, Rotation t, double most,
                                   double lightest, const double* m, const double* f,
                                   double* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double pull[3] = {f[3 * i], f[3 * i + 1], f[3 * i + 2]};
    out[i] = monte_carlo::pull_square(monte_carlo::reach_of(most, lightest, m[i]),
                                      biased_axes(i, bit, groups, movable), t.r, pull);
}

// The flat index of the cell of the electrons of a position, periodic.
__device__ inline std::int64_t cell_of(const ElectronGrid& g, const double4a& x) {
    const double p[3] = {x.x, x.y, x.z};
    std::int64_t index = 0;
    for (int d = 0; d < 3; ++d) {
        auto c = static_cast<std::int64_t>(floor((p[d] - g.lo[d]) / g.step[d])) % g.cells[d];
        if (c < 0) c += g.cells[d];
        index = index * g.cells[d] + c;
    }
    return index;
}

// The fixed point of the sums by cells: 2^32 units of a value.
constexpr double kCellScale = 4294967296.0;

// Each value added to the sum of the cell of its atom, in fixed point: the
// integers add in any order to the same sum.
__global__ void cell_sum_kernel(std::int64_t n, ElectronGrid g, const double4a* x,
                                const double* values, unsigned long long* sums) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double value = values[i];
    if (value == 0.0) return;
    const auto units = static_cast<long long>(llrint(value * kCellScale));
    atomicAdd(&sums[cell_of(g, x[i])], static_cast<unsigned long long>(units));
}

// One for each atom of group bit (every atom for -1), zero for the others.
__global__ void ones_kernel(std::int64_t n, int bit, const std::int32_t* groups, double* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = bit < 0 || ((groups[i] >> bit) & 1) != 0 ? 1.0 : 0.0;
}

// The atoms of group bit (every atom for -1) coupled to the electrons of their
// cells, c1, c2 and kt those of the cell of each: the change of m |v|^2 / 2 of
// each atom in out, zero for the others.
__global__ void electron_bath_kernel(std::int64_t n, int bit, const std::int32_t* groups,
                                     const double* c1, const double* c2, const double* kt,
                                     ElectronGrid g,
                                     const double4a* x, std::uint64_t seed,
                                     std::uint64_t counter, Indices original, Rotation t,
                                     const std::int32_t* movable, const double* m, double* v,
                                     double* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = 0.0;
    if (bit >= 0 && ((groups[i] >> bit) & 1) == 0) return;
    double r[3];
    random::normal3(seed, kElectronStream, caller_index(i, original), counter, r);
    if (movable != nullptr && movable[i] != 7) project(t, movable[i], r);
    const std::int64_t cell = cell_of(g, x[i]);
    const double mass = m[i], keep = c1[cell], kick = c2[cell] * sqrt(kt[cell] / mass);
    double* u = v + 3 * i;
    double before = 0.0, after = 0.0;
    for (int c = 0; c < 3; ++c) {
        before += u[c] * u[c];
        u[c] = keep * u[c] + kick * r[c];
        after += u[c] * u[c];
    }
    out[i] = 0.5 * mass * (after - before);
}

// m v_a v_b of each atom in 6 columns, xx yy zz yz xz xy.
__global__ void kinetic_kernel(std::int64_t n, const double* m, const double* v, double* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double* u = v + 3 * i;
    const double mass = m[i];
    out[i] = mass * u[0] * u[0];
    out[n + i] = mass * u[1] * u[1];
    out[2 * n + i] = mass * u[2] * u[2];
    out[3 * n + i] = mass * u[1] * u[2];
    out[4 * n + i] = mass * u[0] * u[2];
    out[5 * n + i] = mass * u[0] * u[1];
}

}  // namespace

void Atoms::set_masses(const double* masses) {
    std::vector<double> placed(static_cast<std::size_t>(impl_->n));
    impl_->to_places(masses, placed.data(), 1);
    impl_->masses.upload(placed.data(), placed.size());
}

void Atoms::change_masses(const double* masses, bool free) {
    Impl& a = *impl_;
    Buffer<double> old;
    old.swap(a.masses);
    set_masses(masses);
    double3 along = make_double3(0.0, 0.0, 0.0), both = along;
    if (free) {
        a.scratch.resize(static_cast<std::size_t>(9 * a.n));
        momenta_kernel<<<blocks(a.n), kBlock>>>(a.n, old.data(), a.masses.data(),
                                                a.velocities.data(), a.scratch.data());
        MDAPY_LAUNCHED();
        double s[9];
        sum_columns(a.scratch.data(), 9, a.n, s);
        // the old masses, the new ones and the roots of their products; u and w
        // are the directions of the roots of the two
        const double u = 1.0 / sqrt(s[6]), w = 1.0 / sqrt(s[7]);
        const double c = 1.0 / (1.0 + s[8] * u * w);
        const double turned[3] = {(s[0] * u + s[3] * w) * c, (s[1] * u + s[4] * w) * c,
                                  (s[2] * u + s[5] * w) * c};
        both = make_double3(turned[0] * u, turned[1] * u, turned[2] * u);
        along = make_double3(w * (2.0 * s[0] * u - turned[0]), w * (2.0 * s[1] * u - turned[1]),
                             w * (2.0 * s[2] * u - turned[2]));
    }
    turn_kernel<<<blocks(a.n), kBlock>>>(a.n, old.data(), a.masses.data(), both, along,
                                         a.velocities.data());
    MDAPY_LAUNCHED();
}

void Atoms::set_velocities(const double* velocities) {
    std::vector<double> placed(static_cast<std::size_t>(3 * impl_->n));
    impl_->to_places(velocities, placed.data(), 3);
    impl_->velocities.upload(placed.data(), placed.size());
}

void Atoms::get_velocities(double* velocities) const {
    // a process of MPI may hold neither atoms nor ghosts
    if (impl_->velocities.size() != static_cast<std::size_t>(3 * impl_->n)) {
        throw std::logic_error("the atoms have no velocities");
    }
    std::vector<double> placed(static_cast<std::size_t>(3 * impl_->n));
    impl_->velocities.download(placed.data(), placed.size());
    impl_->to_caller(placed.data(), velocities, 3);
}

void Atoms::set_spins(const double* directions, const double* sizes, const double* rates) {
    const auto n = static_cast<std::size_t>(impl_->n);
    std::vector<double> placed(3 * n);
    impl_->to_places(directions, placed.data(), 3);
    impl_->spins.upload(placed.data(), 3 * n);
    impl_->to_places(sizes, placed.data(), 1);
    impl_->spin_sizes.upload(placed.data(), n);
    impl_->to_places(rates, placed.data(), 1);
    impl_->spin_rates.upload(placed.data(), n);
}

void Atoms::set_spin_terms(const double* anisotropy, const double* axes,
                           const calculators::SpinBonds* bonds, std::int64_t kinds) {
    Impl& a = *impl_;
    const auto n = static_cast<std::size_t>(a.n);
    std::vector<double> given(4 * n), placed(4 * n);
    for (std::size_t i = 0; i < n; ++i) {
        given[4 * i] = anisotropy[i];
        std::copy_n(axes + 3 * i, 3, given.data() + 4 * i + 1);
    }
    a.to_places(given.data(), placed.data(), 4);
    a.spin_axes.upload(placed.data(), placed.size());
    a.bond_list = nullptr;
    a.bonds_placed = false;
    if (bonds == nullptr) return;
    const auto pairs = static_cast<std::size_t>(bonds->offsets[n]);
    const auto kept = [](const auto* data, std::size_t count) {
        return data == nullptr ? std::vector<std::decay_t<decltype(*data)>>()
                               : std::vector<std::decay_t<decltype(*data)>>(data, data + count);
    };
    a.bond_list = std::make_shared<const SpinBondList>(
        SpinBondList{.offsets = kept(bonds->offsets, n + 1),
                     .neighbors = kept(bonds->neighbors, pairs),
                     .couplings = kept(bonds->couplings, pairs),
                     .kinds = kept(bonds->kinds, pairs),
                     .table = kept(bonds->table, 9 * static_cast<std::size_t>(kinds))});
}

void Atoms::get_spins(double* directions) const {
    if (impl_->spins.size() != static_cast<std::size_t>(3 * impl_->n)) {
        throw std::logic_error("the atoms have no magnetic moments on the device");
    }
    std::vector<double> placed(static_cast<std::size_t>(3 * impl_->n));
    impl_->spins.download(placed.data(), placed.size());
    impl_->to_caller(placed.data(), directions, 3);
}

void Atoms::get_spin_sizes(double* sizes) const {
    if (impl_->spin_sizes.size() != static_cast<std::size_t>(impl_->n)) {
        throw std::logic_error("the atoms have no magnetic moments on the device");
    }
    std::vector<double> placed(static_cast<std::size_t>(impl_->n));
    impl_->spin_sizes.download(placed.data(), placed.size());
    impl_->to_caller(placed.data(), sizes, 1);
}

void Atoms::get_spin_fields(double* fields) const {
    if (impl_->spin_fields.size() != static_cast<std::size_t>(3 * impl_->n)) {
        throw std::logic_error("the fields of the moments were not computed");
    }
    std::vector<double> placed(static_cast<std::size_t>(3 * impl_->n));
    impl_->spin_fields.download(placed.data(), placed.size());
    impl_->to_caller(placed.data(), fields, 3);
}

void Atoms::kick(double c) {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    kick_kernel<<<blocks(3 * m), kBlock>>>(3 * m, c, a.forces.data(), a.masses.data(),
                                             a.velocities.data());
    MDAPY_LAUNCHED();
}

void Atoms::kick_drift(double c, double dt) {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    kick_drift_kernel<<<blocks(m), kBlock>>>(m, c, dt, a.forces.data(), a.masses.data(),
                                               a.velocities.data(), a.x.data());
    MDAPY_LAUNCHED();
    ++a.version;
}

void Atoms::drift(double dt) {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    drift_kernel<<<blocks(m), kBlock>>>(m, dt, a.velocities.data(), a.x.data());
    MDAPY_LAUNCHED();
    ++a.version;
}

void Atoms::reflect(const double* normal, double offset, double speed) {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    reflect_kernel<<<blocks(m), kBlock>>>(m, make_double3(normal[0], normal[1], normal[2]),
                                            offset, speed, a.x.data(), a.velocities.data());
    MDAPY_LAUNCHED();
    ++a.version;
}

void Atoms::indent(int kind, int axis, double sign, double k, double radius, const double* at,
                   const double* h, const bool* pbc, double* out) {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    Cell box;
    for (int c = 0; c < 9; ++c) box.h[c] = h[c];
    a.scratch.resize(static_cast<std::size_t>(4 * a.n));
    indent_kernel<<<blocks(m), kBlock>>>(
        m, kind, axis, sign, k, radius, make_double3(at[0], at[1], at[2]), box,
        make_int3(pbc[0] ? 1 : 0, pbc[1] ? 1 : 0, pbc[2] ? 1 : 0), a.x.data(), a.forces.data(),
        a.scratch.data());
    MDAPY_LAUNCHED();
    sum_columns(a.scratch.data(), 4, m, out);
}

double Atoms::speed_squares() const {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    a.scratch.resize(static_cast<std::size_t>(a.n));
    squares_kernel<<<blocks(m), kBlock>>>(m, a.velocities.data(), a.scratch.data());
    MDAPY_LAUNCHED();
    double out = 0.0;
    sum_columns(a.scratch.data(), 1, m, &out);
    return out;
}

double Atoms::step_limit(double distance, double ftm2v) const {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    a.scratch.resize(static_cast<std::size_t>(a.n));
    step_kernel<<<blocks(m), kBlock>>>(m, distance, ftm2v, a.velocities.data(), a.forces.data(),
                                       a.masses.data(), a.scratch.data());
    MDAPY_LAUNCHED();
    return -largest(a.scratch.data(), m);
}

double Atoms::msst_kick(double half, double base, double axial, int axis, bool trial,
                        double ftm2v) {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    a.scratch.resize(static_cast<std::size_t>(a.n));
    msst_kernel<<<blocks(m), kBlock>>>(m, half, base, axial, axis, trial, ftm2v,
                                         a.forces.data(), a.masses.data(), a.velocities.data(),
                                         a.scratch.data());
    MDAPY_LAUNCHED();
    double out = 0.0;
    sum_columns(a.scratch.data(), 1, m, &out);
    return out;
}

void Atoms::scale(double fx, double fy, double fz) {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    scale_kernel<<<blocks(m), kBlock>>>(m, make_double3(fx, fy, fz), a.velocities.data());
    MDAPY_LAUNCHED();
}

void Atoms::shear(double half, double yz, double xz, double xy) {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    shear_kernel<<<blocks(m), kBlock>>>(m, half, yz, xz, xy, a.velocities.data());
    MDAPY_LAUNCHED();
}

void Atoms::remap(const double* old_lo, const double* old_inverse, const double* lo,
                  const double* h) {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    Affine t{};
    for (int k = 0; k < 3; ++k) {
        t.old_lo[k] = old_lo[k];
        t.lo[k] = lo[k];
    }
    for (int k = 0; k < 9; ++k) {
        t.inverse[k] = old_inverse[k];
        t.h[k] = h[k];
    }
    remap_kernel<<<blocks(m), kBlock>>>(m, t, a.x.data());
    MDAPY_LAUNCHED();
    ++a.version;
}

void Atoms::langevin(double c1, double c2, double kt, std::uint64_t seed,
                     std::uint64_t counter, bool keep) {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    if (!keep) {
        langevin_kernel<<<blocks(m), kBlock>>>(m, c1, c2, kt, seed, counter, original_of(a),
                                                 a.masses.data(), a.velocities.data());
        MDAPY_LAUNCHED();
        return;
    }
    double total[4];
    draw_noise(c2, kt, seed, counter, total);
    const double center[3] = {total[0] / total[3], total[1] / total[3], total[2] / total[3]};
    keep_noise(c1, center);
}

void Atoms::draw_noise(double c2, double kt, std::uint64_t seed, std::uint64_t counter,
                       double* total) {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    a.scratch.resize(static_cast<std::size_t>(6 * a.n));
    a.stash.resize(static_cast<std::size_t>(3 * a.n));  // the noise, until it is added
    noise_kernel<<<blocks(m), kBlock>>>(m, c2, kt, seed, counter, original_of(a),
                                        a.masses.data(), a.stash.data(), a.scratch.data());
    MDAPY_LAUNCHED();
    sum_columns(a.scratch.data(), 4, m, total);
}

void Atoms::keep_noise(double c1, const double* center) {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    keep_kernel<<<blocks(m), kBlock>>>(m, c1, make_double3(center[0], center[1], center[2]),
                                       a.stash.data(), a.velocities.data());
    MDAPY_LAUNCHED();
}

void Atoms::stash_forces() {
    Impl& a = *impl_;
    a.stash.resize(static_cast<std::size_t>(3 * a.n));
    MDAPY_CUDA(cudaMemcpy(a.stash.data(), a.forces.data(),
                          static_cast<std::size_t>(3 * a.n) * sizeof(double),
                          cudaMemcpyDeviceToDevice));
}

void Atoms::mix_forces(double weight, bool other) {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    mix_kernel<<<blocks(3 * m), kBlock>>>(3 * m, weight, other ? a.stash.data() : nullptr,
                                            a.forces.data());
    MDAPY_LAUNCHED();
}

void Atoms::set_springs(const double* sites, const double* constants) {
    Impl& a = *impl_;
    if (sites == nullptr) {
        a.sites.resize(0);
        a.spring_constants.resize(0);
        return;
    }
    std::vector<double> placed(static_cast<std::size_t>(3 * a.n));
    a.to_places(sites, placed.data(), 3);
    a.sites.upload(placed.data(), placed.size());
    std::vector<double> k(static_cast<std::size_t>(a.n));
    a.to_places(constants, k.data(), 1);
    a.spring_constants.upload(k.data(), k.size());
}

double Atoms::springs(const double* h) {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    if (a.sites.size() != static_cast<std::size_t>(3 * a.n)) {
        throw std::logic_error("the atoms have no springs");
    }
    Cell box;
    for (int k = 0; k < 9; ++k) box.h[k] = h[k];
    a.forces.resize(static_cast<std::size_t>(3 * a.n));
    a.energies.resize(static_cast<std::size_t>(a.n));
    const bool wrapped = a.images.size() == static_cast<std::size_t>(a.n);
    springs_kernel<<<blocks(m), kBlock>>>(m, box, a.x.data(),
                                            wrapped ? a.images.data() : nullptr,
                                            a.sites.data(), a.spring_constants.data(),
                                            a.forces.data(), a.energies.data());
    MDAPY_LAUNCHED();
    a.has_energies = true;
    double out = 0.0;
    sum_columns(a.energies.data(), 1, m, a.n, &out);
    return out;
}

void Atoms::drive(const double* field) {
    double total[3];
    push(field, total);
    const double inverse = 1.0 / static_cast<double>(impl_->active());
    const double mean[3] = {total[0] * inverse, total[1] * inverse, total[2] * inverse};
    pushed(mean);
}

void Atoms::push(const double* field, double* total) {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    if (!a.has_atomic_virials || a.virials.size() != static_cast<std::size_t>(9 * a.n)) {
        throw std::logic_error("the field needs the virials of each atom");
    }
    a.scratch.resize(static_cast<std::size_t>(6 * a.n));
    push_kernel<<<blocks(m), kBlock>>>(m, a.n, make_double3(field[0], field[1], field[2]),
                                       a.virials.data(), a.scratch.data());
    MDAPY_LAUNCHED();
    sum_columns(a.scratch.data(), 3, m, total);
}

void Atoms::pushed(const double* mean) {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    pushed_kernel<<<blocks(m), kBlock>>>(m, make_double3(mean[0], mean[1], mean[2]),
                                         a.scratch.data(), a.forces.data());
    MDAPY_LAUNCHED();
}

void Atoms::heat_flux(double* flux) const {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    if (!a.has_atomic_virials || a.virials.size() != static_cast<std::size_t>(9 * a.n)) {
        throw std::logic_error("the heat flux needs the virials of each atom");
    }
    a.scratch.resize(static_cast<std::size_t>(6 * a.n));
    flux_kernel<<<blocks(m), kBlock>>>(m, a.n, a.virials.data(), a.velocities.data(),
                                       a.scratch.data());
    MDAPY_LAUNCHED();
    sum_columns(a.scratch.data(), 3, m, flux);
}

void Atoms::convect(const double* field, double kick, double mvv2e) {
    const double total = carried(kick, mvv2e);
    convected(field, total / static_cast<double>(impl_->active()));
}

double Atoms::carried(double kick, double mvv2e) {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    if (!a.has_energies || a.energies.size() != static_cast<std::size_t>(a.n)) {
        throw std::logic_error("the energies each atom carries need the energy of each atom");
    }
    a.scratch.resize(static_cast<std::size_t>(6 * a.n));
    carried_kernel<<<blocks(m), kBlock>>>(m, kick, mvv2e, a.energies.data(), a.masses.data(),
                                          a.velocities.data(), a.forces.data(),
                                          a.scratch.data());
    MDAPY_LAUNCHED();
    double total = 0.0;
    sum_columns(a.scratch.data(), 1, m, &total);
    return total;
}

void Atoms::convected(const double* field, double mean) {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    convected_kernel<<<blocks(m), kBlock>>>(m, make_double3(field[0], field[1], field[2]), mean,
                                            a.scratch.data(), a.forces.data());
    MDAPY_LAUNCHED();
}

void Atoms::energy_flux(double mvv2e, double* flux) const {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    if (!a.has_energies || a.energies.size() != static_cast<std::size_t>(a.n)) {
        throw std::logic_error("the energies each atom carries need the energy of each atom");
    }
    a.scratch.resize(static_cast<std::size_t>(6 * a.n));
    energy_flux_kernel<<<blocks(m), kBlock>>>(m, mvv2e, a.energies.data(), a.masses.data(),
                                                a.velocities.data(), a.scratch.data());
    MDAPY_LAUNCHED();
    sum_columns(a.scratch.data(), 3, m, flux);
}

void Atoms::set_movable(const bool* movable, const double* rotation) {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    std::vector<std::int32_t> bits(static_cast<std::size_t>(a.n));
    for (std::int64_t i = 0; i < a.n; ++i) {
        bits[i] = (movable[3 * i] ? 1 : 0) | (movable[3 * i + 1] ? 2 : 0) |
                  (movable[3 * i + 2] ? 4 : 0);
    }
    std::vector<std::int32_t> placed(bits.size());
    a.to_places(bits.data(), placed.data(), 1);
    a.movable.upload(placed.data(), placed.size());
    for (int k = 0; k < 9; ++k) a.rotation[k] = rotation[k];
}

namespace {

bool moves_freely(const Atoms::Impl& a) {
    return a.movable.size() != static_cast<std::size_t>(a.n);
}

Rotation rotation_of(const Atoms::Impl& a) {
    Rotation t{};
    for (int k = 0; k < 9; ++k) t.r[k] = a.rotation[k];
    return t;
}

void restricted(Atoms::Impl& a, double* vectors, const double* prescribed) {
    if (moves_freely(a)) return;  // every atom moves
    const std::int64_t m = a.active();
    restrict_kernel<<<blocks(m), kBlock>>>(m, rotation_of(a), a.movable.data(), prescribed,
                                           vectors);
    MDAPY_LAUNCHED();
}

// Three doubles of each atom from the caller, at the places of the atoms.
void placed_triples(Atoms::Impl& a, const double* values, Buffer<double>& out) {
    if (values == nullptr) {
        out.resize(0);
        return;
    }
    std::vector<double> placed(static_cast<std::size_t>(3 * a.n));
    a.to_places(values, placed.data(), 3);
    out.upload(placed.data(), placed.size());
}

}  // namespace

void Atoms::clear_movable() { impl_->movable.resize(0); }

void Atoms::restrict_forces() { restricted(*impl_, impl_->forces.data(), nullptr); }

void Atoms::restrict_velocities() {
    Impl& a = *impl_;
    const bool set = a.prescribed.size() == static_cast<std::size_t>(3 * a.n);
    restricted(a, a.velocities.data(), set ? a.prescribed.data() : nullptr);
}

void Atoms::set_prescribed(const double* velocities) {
    placed_triples(*impl_, velocities, impl_->prescribed);
}

void Atoms::set_added(const double* forces) { placed_triples(*impl_, forces, impl_->added); }

void Atoms::add_forces() {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    if (a.added.size() != static_cast<std::size_t>(3 * a.n)) return;
    add_kernel<<<blocks(3 * m), kBlock>>>(3 * m, a.added.data(), a.forces.data());
    MDAPY_LAUNCHED();
}

void Atoms::set_groups(const std::int32_t* bits) {
    Impl& a = *impl_;
    if (bits == nullptr) {
        a.groups.resize(0);
        return;
    }
    std::vector<std::int32_t> placed(static_cast<std::size_t>(a.n));
    a.to_places(bits, placed.data(), 1);
    a.groups.upload(placed.data(), placed.size());
}

void Atoms::group_forces(int count, double* sums) const {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    if (a.groups.size() != static_cast<std::size_t>(a.n)) {
        throw std::logic_error("the atoms have no groups");
    }
    a.scratch.resize(static_cast<std::size_t>(6 * a.n));
    for (int g = 0; g < count; ++g) {
        group_force_kernel<<<blocks(m), kBlock>>>(m, g, a.groups.data(), a.forces.data(),
                                                    a.scratch.data());
        MDAPY_LAUNCHED();
        sum_columns(a.scratch.data(), 3, m, sums + 3 * g);
    }
}

double Atoms::kinetic_free() const {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    a.scratch.resize(static_cast<std::size_t>(6 * a.n));
    free_kinetic_kernel<<<blocks(m), kBlock>>>(
        m, rotation_of(a), moves_freely(a) ? nullptr : a.movable.data(), a.masses.data(),
        a.velocities.data(), a.scratch.data());
    MDAPY_LAUNCHED();
    double out = 0.0;
    sum_columns(a.scratch.data(), 1, m, &out);
    return out;
}

double Atoms::bath(int bit, double c1, double c2, double kt, std::uint64_t seed,
                   std::uint64_t counter) {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    if (a.groups.size() != static_cast<std::size_t>(a.n)) {
        throw std::logic_error("the atoms have no groups");
    }
    a.scratch.resize(static_cast<std::size_t>(6 * a.n));
    bath_kernel<<<blocks(m), kBlock>>>(m, bit, a.groups.data(), c1, c2, kt, seed, counter,
                                         original_of(a), rotation_of(a), moves_freely(a) ? nullptr : a.movable.data(),
                                         a.masses.data(), a.velocities.data(), a.scratch.data());
    MDAPY_LAUNCHED();
    double out = 0.0;
    sum_columns(a.scratch.data(), 1, m, &out);
    return out;
}

namespace {

Rotation rotation_from(const double* rotation) {
    Rotation t{};
    for (int k = 0; k < 9; ++k) t.r[k] = rotation[k];
    return t;
}

const std::int32_t* groups_for(const Atoms::Impl& a, int bit) {
    if (bit < 0) return nullptr;
    if (a.groups.size() != static_cast<std::size_t>(a.n)) {
        throw std::logic_error("the atoms have no groups");
    }
    return a.groups.data();
}

}  // namespace

void Atoms::force_bias(int bit, const double* rotation, double most, double lightest, double kt,
                       std::uint64_t seed, std::uint64_t draw) {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    force_bias_kernel<<<blocks(m), kBlock>>>(
        m, bit, groups_for(a, bit), moves_freely(a) ? nullptr : a.movable.data(),
        rotation_from(rotation), most, lightest, kt, seed, draw, original_of(a), a.masses.data(),
        a.forces.data(), a.x.data());
    MDAPY_LAUNCHED();
    ++a.version;
}

double Atoms::force_bias_squares(int bit, const double* rotation, double most,
                                 double lightest) const {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    a.scratch.resize(static_cast<std::size_t>(6 * a.n));
    pull_square_kernel<<<blocks(m), kBlock>>>(
        m, bit, groups_for(a, bit), moves_freely(a) ? nullptr : a.movable.data(),
        rotation_from(rotation), most, lightest, a.masses.data(), a.forces.data(),
        a.scratch.data());
    MDAPY_LAUNCHED();
    double out = 0.0;
    sum_columns(a.scratch.data(), 1, m, &out);
    return out;
}

void sum_by_cells(const Atoms::Impl& a, std::int64_t n, const ElectronGrid& grid,
                  const double* values, double* out) {
    const std::size_t count =
        static_cast<std::size_t>(grid.cells[0]) * grid.cells[1] * grid.cells[2];
    Buffer<unsigned long long> sums(count);
    sums.zero();
    if (n > 0) {
        cell_sum_kernel<<<blocks(n), kBlock>>>(n, grid, a.x.data(), values, sums.data());
        MDAPY_LAUNCHED();
    }
    std::vector<unsigned long long> host(count);
    sums.download(host.data(), count);
    for (std::size_t c = 0; c < count; ++c) {
        out[c] = static_cast<double>(static_cast<long long>(host[c])) / kCellScale;
    }
}

void Atoms::electron_bath(int bit, const double* c1, const double* c2, const double* kt,
                          const ElectronGrid& grid, std::uint64_t seed, std::uint64_t counter,
                          double* out) {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    if (bit >= 0 && a.groups.size() != static_cast<std::size_t>(a.n)) {
        throw std::logic_error("the atoms have no groups");
    }
    const std::size_t count =
        static_cast<std::size_t>(grid.cells[0]) * grid.cells[1] * grid.cells[2];
    // c1, c2 and kt of the cells, one after the other
    std::vector<double> host(3 * count);
    std::copy(c1, c1 + count, host.begin());
    std::copy(c2, c2 + count, host.begin() + static_cast<std::ptrdiff_t>(count));
    std::copy(kt, kt + count, host.begin() + static_cast<std::ptrdiff_t>(2 * count));
    Buffer<double> cells;
    cells.upload(host.data(), host.size());
    a.scratch.resize(static_cast<std::size_t>(6 * a.n));
    if (m > 0) {
        electron_bath_kernel<<<blocks(m), kBlock>>>(
            m, bit, bit >= 0 ? a.groups.data() : nullptr, cells.data(), cells.data() + count,
            cells.data() + 2 * count, grid, a.x.data(), seed, counter, original_of(a), rotation_of(a),
            moves_freely(a) ? nullptr : a.movable.data(), a.masses.data(),
            a.velocities.data(), a.scratch.data());
        MDAPY_LAUNCHED();
    }
    sum_by_cells(a, m, grid, a.scratch.data(), out);
}

void Atoms::cell_counts(int bit, const ElectronGrid& grid, double* out) const {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    if (bit >= 0 && a.groups.size() != static_cast<std::size_t>(a.n)) {
        throw std::logic_error("the atoms have no groups");
    }
    a.scratch.resize(static_cast<std::size_t>(6 * a.n));
    if (m > 0) {
        ones_kernel<<<blocks(m), kBlock>>>(m, bit, bit >= 0 ? a.groups.data() : nullptr,
                                          a.scratch.data());
        MDAPY_LAUNCHED();
    }
    // ones in fixed point: the counts are exact
    sum_by_cells(a, m, grid, a.scratch.data(), out);
}

void Atoms::kinetic(double* tensor) const {
    Impl& a = *impl_;
    const std::int64_t m = a.active();
    a.scratch.resize(static_cast<std::size_t>(6 * a.n));
    kinetic_kernel<<<blocks(m), kBlock>>>(m, a.masses.data(), a.velocities.data(),
                                            a.scratch.data());
    MDAPY_LAUNCHED();
    double s[6];
    sum_columns(a.scratch.data(), 6, m, s);
    const int at[3][3] = {{0, 5, 4}, {5, 1, 3}, {4, 3, 2}};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            tensor[3 * r + c] = s[at[r][c]];
        }
    }
}

}  // namespace mdapy::cuda
