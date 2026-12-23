// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// NEP on the device, the terms of calculators/nep.cpp. At a build of the
// neighbor list NEP makes its own: the pairs of each atom by the species of the
// neighbor, for the radial functions, and those that can come within the
// angular cutoff, with the place of the reverse of each; in both the pairs
// within the cutoff at the build before the others. Then the kernels:
//   radial: each atom the pairs within the radial cutoff now, kept, and the sums
//     of the radial basis over its neighbors of each species, whose products
//     with the coefficients are its radial descriptors;
//   pairs: each atom its angular pairs, kept, and the energy of ZBL;
//   sums: for each round of a few angular functions n the sums of harmonics s_n
//     of the angular pairs, kept, and the angular descriptors of n;
//   network: each atom its energy and the derivatives of the energy by its
//     descriptors, in place of the descriptors; then those by the sums of the
//     radial basis over its neighbors of each species, its radial weights;
//   angular: for the same rounds the derivatives of the energy by s_n, then by
//     the vector of each angular pair, kept per pair and summed;
//   forces: each atom the radial forces of its pairs, from its own weights and
//     those of the neighbor, the ZBL forces and the angular derivatives of the
//     reverses of its pairs; its virial from the derivatives of its neighbors'
//     energies.
// The sums of each atom are held in registers: unrolled to 8, 12, 16 or 20
// radial functions and Chebyshev polynomials and to harmonics up to l = 4 or
// l = 8, the basis functions and the harmonics of a pair computed once for the
// M angular functions n taken together (together()). The coefficients are those
// of the Chebyshev polynomials alone, sum over k of c_k T_k(x) fc(r)
// (chebyshev_series()), and those of the network have the scales of the
// descriptors in them.

#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "cuda/primitives.cuh"

#include "calculators/nep.h"
#include "cuda/atoms.cuh"
#include "cuda/neighbors.cuh"

namespace mdapy::cuda {

namespace {

// radial and angular functions, and Chebyshev polynomials, of each kind
constexpr int kMaxFunctions = 20;
constexpr int kWarp = kLanes;  // an atom of the network on a group of lanes
// The threads that share the radial pairs of an atom, for N radial functions and
// polynomials in registers: measured, wide ones gain less from sharing.
constexpr int kMostLanes = 4;
__host__ __device__ constexpr int lanes_of(int n) { return n <= 12 ? kMostLanes : 2; }
template <int Value>
using Number = std::integral_constant<int, Value>;

// The rounds of at most M of the functions, a power of two: a thread for each.
inline int rounds_of(int functions, int m) {
    int rounds = 1;
    while (rounds * m < functions) rounds *= 2;
    return rounds;
}

// The angular functions n whose sums of harmonics up to l_max are held in
// registers together: what fits, shared out evenly.
template <class Real>
int together(int functions, int l_max) {
    const bool single = sizeof(Real) == 4;
    if (l_max > 4) return single ? 2 : 1;
    const int most = single ? 6 : 3, least = single ? 4 : 2;
    const int rounds = rounds_of(functions, most);
    return std::max(least, (functions + rounds - 1) / rounds);
}

template <class Real>
struct NepTables {
    int types, nr, na, kr, ka, l_max, dim, neurons;
    int rounds;  // of the angular functions
    int row;  // dim filled up to fours
    bool four_body, five_body, zbl;
    const Real* rc_radial;        // (types)
    const Real* rc_angular;       // (types)
    const Real4<Real>* c_radial;  // (types, types, kr, nr), nr filled up to fours
    // (types, types, rounds, ka, M), the functions in rounds of M, which is
    // filled up to fours
    const Real* c_angular;
    const Real4<Real>* w0;   // (types, neurons, row)
    const Real* w0_swapped;  // (types, dim, neurons)
    const Real* b0;          // (types, neurons)
    const Real* w1;          // (types, neurons)
    Real b1;
    const Real* zbl_rows;  // (types, types, 12)
};

// The pairs of the last build, columns as the neighbor list has them, packed
// as there: by the species of the neighbor, those of kinds[s] that were within
// the radial cutoff up to ends[2 s n + i], after those of the species before,
// and the others from ends[(2 s + 1) n + i] on, before those of the species
// before; and the nearby ones, which can come within the angular cutoff before
// the next build, those within it at the build first, with the places of their
// reverses.
struct NepPairs {
    int species;                // how many of the types there are
    const std::int32_t* kinds;  // (species) the type of each
    const std::int32_t* rank;   // (types) the place of a type in kinds
    const std::int32_t* sorted;
    const std::int32_t* counts;
    const std::int32_t* ends;  // (2 species, n)
    const std::int32_t* nearby;
    const std::int32_t* nearby_counts;
    const std::int32_t* reverse;  // of the nearby pairs
    const std::int32_t* atoms;    // (centers) by species; null, as they are
};

// The buffers of a computation: the descriptors and then the derivatives of the
// energy by them, (dim, n) in fours (at_four); the sums of harmonics of the
// thread of each round, (M, harmonics, n rounds); the pairs of each atom within
// the radial cutoff, packed, those of each lane in every lanes-th row, and their
// counts, (lanes, n); its angular pairs, the vector and as w the place among the
// nearby pairs and the species of the neighbor (kPlaceBits), and their counts;
// the radial weights, (n, species, kr), kr filled up to fours; the derivatives by
// the vectors of the angular pairs, at their places among the nearby pairs.
template <class Real>
struct NepWork {
    Real* q;
    Real4<Real>* s;
    std::int32_t* radial;
    std::int32_t* radial_counts;
    Real4<Real>* angular;
    std::int32_t* angular_counts;
    Real4<Real>* weights;
    Real4<Real>* derivative;
};

// w = place + species 2^kPlaceBits, a whole number that single precision holds.
constexpr int kPlaceBits = 12;

__host__ __device__ constexpr int fours(int count) { return (count + 3) / 4; }

// A distance r on the scale of the Chebyshev polynomials,
// x = 2 (r / rc - 1)^2 - 1, and the cosine cutoff fc, with their derivatives.
template <class Real>
struct Radial {
    Real x, dx, fc, fcp;

    __device__ __forceinline__ Radial(Real r, Real rc, Real inverse_rc) {
        const Real pi = Real(3.14159265358979323846);
        const Real part = r / rc;  // the inverse alone would shift every pair one way
        const Real u = part - Real(1);
        x = Real(2) * u * u - Real(1);
        dx = Real(4) * u * inverse_rc;
        Real sine, cosine;
        if constexpr (sizeof(Real) == 4) {
            sincospif(part, &sine, &cosine);
        } else {
            sincospi(part, &sine, &cosine);
        }
        fc = Real(0.5) * cosine + Real(0.5);
        fcp = Real(-0.5) * pi * inverse_rc * sine;
    }
};

// use(k, T_k(x), T'_k(x)) for k < count, from T_-1 = x and T'_-1 = 1 on.
template <class Real, class Use>
__device__ __forceinline__ void for_chebyshev(Real x, int count, Use&& use) {
    Real t0 = x, t1 = 1, d0 = 1, d1 = 0;
    for (int k = 0; k < count; ++k) {
        use(k, t1, d1);
        const Real t2 = Real(2) * x * t1 - t0;
        const Real d2 = Real(2) * t1 + Real(2) * x * d1 - d0;
        t0 = t1;
        t1 = t2;
        d0 = d1;
        d1 = d2;
    }
}

// sums[k] += T_k(x) fc(r) for k < count <= N.
template <class Real, int N>
__device__ __forceinline__ void add_basis(const Radial<Real>& at, int count, Real* sums) {
    Real t0 = at.x, t1 = 1;
#pragma unroll
    for (int k = 0; k < N; ++k) {
        if (k >= count) continue;
        sums[k] += at.fc * t1;
        const Real t2 = Real(2) * at.x * t1 - t0;
        t0 = t1;
        t1 = t2;
    }
}

// The derivative by r of the sum over k < count <= N of weights[k] T_k(x) fc(r).
template <class Real, int N>
__device__ __forceinline__ Real basis_slope(const Radial<Real>& at, int count,
                                            const Real* weights) {
    Real value = 0, slope = 0;
    Real t0 = at.x, t1 = 1, d0 = 1, d1 = 0;
#pragma unroll
    for (int k = 0; k < N; ++k) {
        if (k >= count) continue;
        value += weights[k] * t1;
        slope += weights[k] * d1;
        const Real t2 = Real(2) * at.x * t1 - t0;
        const Real d2 = Real(2) * t1 + Real(2) * at.x * d1 - d0;
        t0 = t1;
        t1 = t2;
        d0 = d1;
        d1 = d2;
    }
    return at.fcp * value + at.fc * at.dx * slope;
}

template <class Real>
__device__ __forceinline__ void read_four(const Real4<Real>& from, Real* to) {
    to[0] = from.x;
    to[1] = from.y;
    to[2] = from.z;
    to[3] = from.w;
}

// The first M numbers of a row filled up to fours.
template <class Real, int M>
__device__ __forceinline__ void read_row(const Real* from, Real* to) {
#pragma unroll
    for (int e = 0; e < M / 4; ++e) {
        read_four<Real>(reinterpret_cast<const Real4<Real>*>(from)[e], to + 4 * e);
    }
#pragma unroll
    for (int e = M / 4 * 4; e < M; ++e) to[e] = from[e];
}

template <class Real>
__device__ __forceinline__ Real4<Real> make_four(Real x, Real y, Real z, Real w) {
    Real4<Real> out;
    out.x = x;
    out.y = y;
    out.z = z;
    out.w = w;
    return out;
}

constexpr double factorial(int n) {
    double value = 1.0;
    for (int k = 2; k <= n; ++k) value *= k;
    return value;
}

constexpr double square_root(double x) {
    double value = 1.0;
    for (int k = 0; k < 100; ++k) value = 0.5 * (value + x / value);
    return value;
}

// NepModel::harmonics when compiled: the coefficient of z^k in the m-th
// derivative of the Legendre polynomial of degree l, scaled to the orthonormal
// real harmonics; zero where l - m - k is odd.
constexpr double harmonic_coefficient(int l, int m, int k) {
    const int power = k + m, i = (l - power) / 2;
    double value = factorial(2 * l - 2 * i) / (factorial(i) * factorial(l - i) * factorial(k));
    for (int b = 0; b < l; ++b) value *= 0.5;
    if (i % 2 == 1) value = -value;
    const double pi = 3.14159265358979323846;
    return value * square_root((m == 0 ? 1.0 : 2.0) * (2 * l + 1) / (4.0 * pi) *
                               factorial(l - m) / factorial(l + m));
}

// The powers of a unit vector u in its harmonics: the real and the imaginary
// part of (u_x + i u_y)^m, and u_z^k.
template <class Real, int L>
struct Powers {
    Real re[L + 1], im[L + 1], z[L + 1];

    __device__ __forceinline__ explicit Powers(const Real* u) {
        re[0] = 1;
        im[0] = 0;
        z[0] = 1;
#pragma unroll
        for (int m = 1; m <= L; ++m) {
            re[m] = re[m - 1] * u[0] - im[m - 1] * u[1];
            im[m] = re[m - 1] * u[1] + im[m - 1] * u[0];
            z[m] = z[m - 1] * u[2];
        }
    }
};

// The polynomial in u_z of the harmonics l, m, and its derivative with Slope.
template <class Real, int l, int m, bool Slope, int k = (l - m) % 2>
__device__ __forceinline__ void polynomial(const Real* z, Real& p, Real& dp) {
    if constexpr (k <= l - m) {
        constexpr Real c = static_cast<Real>(harmonic_coefficient(l, m, k));
        p += c * z[k];
        if constexpr (Slope && k > 0) {
            constexpr Real d = static_cast<Real>(k * harmonic_coefficient(l, m, k));
            dp += d * z[k - 1];
        }
        polynomial<Real, l, m, Slope, k + 2>(z, p, dp);
    }
}

// use(h, y_h) for the real spherical harmonics of the unit vector of the
// powers up to l_max <= L, as calculators/nep.cpp orders them, h known when
// compiled.
template <class Real, int L, int l = 1, int m = 0, class Use>
__device__ __forceinline__ void for_harmonics(int l_max, const Powers<Real, L>& u, Use&& use) {
    if constexpr (l <= L) {
        if (m == 0 && l > l_max) return;
        Real p = 0, none = 0;
        polynomial<Real, l, m, false>(u.z, p, none);
        if constexpr (m == 0) {
            use(l * l - 1, p);
        } else {
            use(l * l + 2 * m - 2, p * u.re[m]);
            use(l * l + 2 * m - 1, p * u.im[m]);
        }
        if constexpr (m < l) {
            for_harmonics<Real, L, l, m + 1>(l_max, u, use);
        } else {
            for_harmonics<Real, L, l + 1, 0>(l_max, u, use);
        }
    }
}

// The sums over the harmonics h of a_h y_h, into along, and of b_h times the
// gradient of y_h by the unit vector, into side, with a_h and b_h from
// weights(h, a_h, b_h); the gradient by the vector u r is the part of side
// across u, over r.
template <class Real, int L, int l = 1, int m = 0, class Weights>
__device__ __forceinline__ void sum_harmonics(int l_max, const Powers<Real, L>& u,
                                              Weights&& weights, Real& along, Real* side) {
    if constexpr (l <= L) {
        if (m == 0 && l > l_max) return;
        Real p = 0, dp = 0;
        polynomial<Real, l, m, true>(u.z, p, dp);
        if constexpr (m == 0) {
            Real a, b;
            weights(l * l - 1, a, b);
            along += a * p;
            side[2] += b * dp;
        } else {
            Real a0, b0, a1, b1;
            weights(l * l + 2 * m - 2, a0, b0);
            weights(l * l + 2 * m - 1, a1, b1);
            const Real pm = p * Real(m);
            along += p * (a0 * u.re[m] + a1 * u.im[m]);
            side[0] += pm * (b0 * u.re[m - 1] + b1 * u.im[m - 1]);
            side[1] += pm * (b1 * u.re[m - 1] - b0 * u.im[m - 1]);
            side[2] += dp * (b0 * u.re[m] + b1 * u.im[m]);
        }
        if constexpr (m < l) {
            sum_harmonics<Real, L, l, m + 1>(l_max, u, weights, along, side);
        } else {
            sum_harmonics<Real, L, l + 1, 0>(l_max, u, weights, along, side);
        }
    }
}

template <class Real>
__device__ inline void zbl_pair(const Real* row, Real r, Real& energy, Real& derivative) {
    const Real pi = Real(3.14159265358979323846);
    const Real inner = row[0], outer = row[1];
    Real s = 1, sp = 0;
    if (r >= outer) {
        energy = derivative = 0;
        return;
    }
    if (r >= inner) {
        const Real w = pi / (outer - inner);
        s = Real(0.5) * cos(w * (r - inner)) + Real(0.5);
        sp = Real(-0.5) * w * sin(w * (r - inner));
    }
    const Real x = r * row[3];
    Real phi = 0, phip = 0;
    for (int k = 0; k < 4; ++k) {
        const Real term = row[4 + 2 * k] * exp(-row[5 + 2 * k] * x);
        phi += term;
        phip -= row[5 + 2 * k] * term;
    }
    const Real v = row[2] * phi / r;
    const Real vp = row[2] * (phip * row[3] / r - phi / (r * r));
    energy = v * s;
    derivative = vp * s + v * sp;
}

// The vector from atom i to the neighbor of a slot, its length, the
// neighbor's place and species.
template <class Real>
struct Pair {
    Real v[3];
    Real r;
    std::int64_t j;
    int species;
};

template <class Real>
__device__ inline Pair<Real> pair_of(std::int32_t entry, const Real4<Real>* __restrict__ x,
                                     const Real4<Real>& xi, const Real* steps) {
    Pair<Real> p;
    const auto packed = static_cast<std::uint32_t>(entry);
    p.j = packed & kIndexMask;
    const Real4<Real> xj = x[p.j];
    p.v[0] = xj.x - xi.x;
    p.v[1] = xj.y - xi.y;
    p.v[2] = xj.z - xi.z;
    add_step(steps, packed >> kIndexBits, p.v[0], p.v[1], p.v[2]);
    p.species = static_cast<int>(xj.w);
    p.r = sqrt(p.v[0] * p.v[0] + p.v[1] * p.v[1] + p.v[2] * p.v[2]);
    return p;
}

// Value d of atom i in columns of fours: a load brings four values of an atom.
__device__ __forceinline__ std::int64_t at_four(int d, std::int64_t n, std::int64_t i) {
    return 4 * ((d / 4) * n + i) + d % 4;
}

// An angular pair as the descriptors keep it.
template <class Real>
struct AngularPair {
    Real v[3];
    Real r;
    int place, species;

    __device__ __forceinline__ explicit AngularPair(const Real4<Real>& kept)
        : v{kept.x, kept.y, kept.z},
          r(sqrt(kept.x * kept.x + kept.y * kept.y + kept.z * kept.z)) {
        const int code = static_cast<int>(kept.w);
        place = code & ((1 << kPlaceBits) - 1);
        species = code >> kPlaceBits;
    }
};

template <class Real>
__device__ inline Real mean(const Real* a, int ti, int tj) {
    return Real(0.5) * (a[ti] + a[tj]);
}

__global__ void nep_places(std::int64_t n, std::int32_t* places) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) places[i] = static_cast<std::int32_t>(i);
}

// The types there are among the atoms.
__global__ void nep_species(std::int64_t n, const std::int32_t* species, std::int32_t* there) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) there[species[i]] = 1;
}

// The pairs of each atom by the species of the neighbor: those within the radial
// cutoff now from the first place on, species after species, the others from the
// last place back. Until the next build most of the first stay within and most of
// the others beyond: the threads of a warp go through each part together and find
// their next pair within after about as many turns.
template <class Real>
__global__ void nep_sort(std::int64_t n, const Real4<Real>* x, Images<Real> images,
                         const Real* rc_radial, const std::int32_t* species,
                         const std::int32_t* indices, const std::int32_t* counts, int there,
                         const std::int32_t* kinds, std::int32_t* sorted, std::int32_t* ends) {
    __shared__ Real steps[81];
    fill_steps(images, steps);
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Real4<Real> xi = x[i];
    const int count = counts[i];
    int within = 0, beyond = count;
    for (int s = 0; s < there; ++s) {
        const std::int32_t kind = kinds[s];
        const Real rc = mean(rc_radial, static_cast<int>(xi.w), kind);
        for (int k = 0; k < count; ++k) {
            const std::int32_t entry = indices[static_cast<std::int64_t>(k) * n + i];
            if (species[static_cast<std::uint32_t>(entry) & kIndexMask] != kind) continue;
            const int to = pair_of(entry, x, xi, steps).r < rc ? within++ : --beyond;
            sorted[static_cast<std::int64_t>(to) * n + i] = entry;
        }
        ends[2 * s * n + i] = within;
        ends[(2 * s + 1) * n + i] = beyond;
    }
}

// The pairs of each atom that were within reach at the build of the list, those
// within the angular cutoff then, near of them, before the others, else in their
// order: x and images are those of the build.
template <class Real>
__global__ void nep_nearby(std::int64_t n, const Real4<Real>* x, Images<Real> images,
                           const Real* rc_angular, Real reach, const std::int32_t* indices,
                           const std::int32_t* counts, int most, std::int32_t* nearby,
                           std::int32_t* near, std::int32_t* nearby_counts, int* found) {
    __shared__ Real steps[81];
    fill_steps(images, steps);
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Real4<Real> xi = x[i];
    const int count = counts[i];
    int m = 0;
    for (int turn = 0; turn < 2; ++turn) {
        for (int k = 0; k < count; ++k) {
            const std::int32_t entry = indices[static_cast<std::int64_t>(k) * n + i];
            const Pair<Real> p = pair_of(entry, x, xi, steps);
            const bool within = p.r < mean(rc_angular, static_cast<int>(xi.w), p.species);
            if (!(p.r < reach) || within != (turn == 0)) continue;
            if (m < most) nearby[static_cast<std::int64_t>(m) * n + i] = entry;
            ++m;
        }
        if (turn == 0) near[i] = m;
    }
    nearby_counts[i] = m < most ? m : most;
    atomicMax(found, m);
}

// Lanes threads share the pairs of an atom, lane by lane in turn, each with its
// own rows of the pairs kept and of the sums.
template <class Real, int N, int Lanes>
__global__ void nep_radial(std::int64_t n, std::int64_t centers, const Real4<Real>* x,
                           Images<Real> images, NepTables<Real> t, NepPairs pairs,
                           NepWork<Real> w) {
    __shared__ Real steps[81];
    fill_steps(images, steps);
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t i = row / Lanes;
    const int lane = static_cast<int>(row % Lanes);
    const bool there = i < n;  // else a lane without pairs, for the sums of the warp
    // a ghost under MPI is the centre of no energy here: it has its pairs, for
    // the forces of the energies of the atoms of the process, and no sums
    const bool centre = i < centers;
    const Real4<Real> xi = x[there ? i : 0];
    const int ti = static_cast<int>(xi.w);
    const int nr = t.nr, width = fours(nr);
    Real q[N];
#pragma unroll
    for (int m = 0; m < N; ++m) q[m] = 0;
    int radial = 0, within = 0, beyond = there ? pairs.counts[i] : 0;
    for (int s = 0; there && s < pairs.species; ++s) {
        const int kind = pairs.kinds[s];
        const Real rc = mean(t.rc_radial, ti, kind), inverse_rc = Real(1) / rc;
        Real sums[N];
#pragma unroll
        for (int b = 0; b < N; ++b) sums[b] = 0;
        const int within_to = pairs.ends[2 * s * n + i];
        const int beyond_from = pairs.ends[(2 * s + 1) * n + i];
        for (int part = 0; part < 2; ++part) {
            const int from = part == 0 ? within : beyond_from;
            const int end = part == 0 ? within_to : beyond;
            int k = from + ((lane - from) & (Lanes - 1));
            for (;;) {
                // the next pair within the cutoff, so that the atoms of a warp
                // compute their basis together
                Real r = 0;
                std::int32_t entry = -1;
                bool inside = false;
                while (k < end && !inside) {
                    entry = pairs.sorted[static_cast<std::int64_t>(k) * n + i];
                    r = pair_of(entry, x, xi, steps).r;
                    inside = r < rc;
                    k += Lanes;
                }
                if (!inside) break;
                w.radial[static_cast<std::int64_t>(radial * Lanes + lane) * n + i] = entry;
                ++radial;
                if (centre) add_basis<Real, N>(Radial<Real>(r, rc, inverse_rc), t.kr, sums);
            }
        }
        within = within_to;
        beyond = beyond_from;
        if (!centre) continue;
        const Real4<Real>* c = t.c_radial + (ti * t.types + kind) * t.kr * width;
#pragma unroll
        for (int b = 0; b < N; ++b) {
            if (b >= t.kr) continue;
#pragma unroll
            for (int m = 0; m < N / 4; ++m) {
                if (m >= width) continue;
                Real four[4];
                read_four<Real>(c[b * width + m], four);
#pragma unroll
                for (int e = 0; e < 4; ++e) q[4 * m + e] += four[e] * sums[b];
            }
        }
    }
    if (there) w.radial_counts[lane * n + i] = radial;
#pragma unroll
    for (int offset = Lanes / 2; offset > 0; offset /= 2) {
#pragma unroll
        for (int m = 0; m < N; ++m) {
            if (m < nr) q[m] += MDAPY_SHUFFLE_DOWN(q[m], offset);
        }
    }
    if (!centre || lane != 0) return;
#pragma unroll
    for (int m = 0; m < N; ++m) {
        if (m < nr) w.q[at_four(m, n, i)] = q[m];
    }
}

// use(k, T_k, T'_k) of the coefficients of M angular functions from from on:
// value += c T_k, slope += c T'_k of each.
template <class Real, int M, bool Slope>
__device__ __forceinline__ void angular_series(const NepTables<Real>& t, int ti, int tj, int from,
                                               Real x, Real* value, Real* slope) {
    const int width = 4 * fours(M);
    const Real* c = t.c_angular + ((ti * t.types + tj) * t.rounds + from / M) * t.ka * width;
#pragma unroll
    for (int e = 0; e < M; ++e) value[e] = slope[e] = 0;
    for_chebyshev(x, t.ka, [&](int k, Real tk, Real dk) {
        Real row[M];
        read_row<Real, M>(c + k * width, row);
#pragma unroll
        for (int e = 0; e < M; ++e) {
            value[e] += row[e] * tk;
            if (Slope) slope[e] += row[e] * dk;
        }
    });
}

// The angular pairs of each atom, and the energy of its ZBL repulsion.
template <class Real>
__global__ void nep_pairs(std::int64_t n, std::int64_t centers, const Real4<Real>* x,
                          Images<Real> images, NepTables<Real> t, NepPairs pairs,
                          NepWork<Real> w, double* energies) {
    __shared__ Real steps[81];
    fill_steps(images, steps);
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const bool centre = i < centers;
    const Real4<Real> xi = x[i];
    const int ti = static_cast<int>(xi.w);
    double repulsion = 0.0;
    int angular = 0;
    const int nearby = pairs.nearby_counts[i];
    for (int place = 0; place < nearby; ++place) {
        const Pair<Real> p =
            pair_of(pairs.nearby[static_cast<std::int64_t>(place) * n + i], x, xi, steps);
        if (!(p.r < mean(t.rc_angular, ti, p.species))) continue;
        w.angular[static_cast<std::int64_t>(angular) * n + i] =
            make_four<Real>(p.v[0], p.v[1], p.v[2],
                            static_cast<Real>(place + (p.species << kPlaceBits)));
        ++angular;
        if (t.zbl && centre) {
            Real e, de;
            zbl_pair(t.zbl_rows + (ti * t.types + p.species) * 12, p.r, e, de);
            repulsion += 0.5 * static_cast<double>(e);
        }
    }
    w.angular_counts[i] = angular;
    energies[i] = repulsion;
}

// The sums of harmonics and the angular descriptors, a thread for each round of
// M functions of an atom.
template <class Real, int M, int L>
__global__ void nep_sums(std::int64_t n, std::int64_t centers, const Real4<Real>* x,
                         NepTables<Real> t, NepWork<Real> w) {
    constexpr int kH = (L + 1) * (L + 1) - 1;
    const Real alpha = Real(0.11952286093343936);  // 1 / sqrt(70)
    const Real beta = Real(0.6210590034081188);    // 3 sqrt(210) / 70
    const Real five = Real(7.0 / 15.0);
    const std::int64_t thread = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t i = thread / t.rounds;
    const int from = static_cast<int>(thread % t.rounds) * M;
    const int nr = t.nr, na = t.na, l_max = t.l_max;
    if (i >= centers || from >= na) return;
    const int ti = static_cast<int>(x[i].w);
    const int angular = w.angular_counts[i];
    const auto keep = [&](int d, Real value) { w.q[at_four(d, n, i)] = value; };
    Real sums[M][kH];
#pragma unroll
    for (int e = 0; e < M; ++e) {
#pragma unroll
        for (int h = 0; h < kH; ++h) sums[e][h] = 0;
    }
    for (int a = 0; a < angular; ++a) {
        const AngularPair<Real> p(w.angular[static_cast<std::int64_t>(a) * n + i]);
        const Real rc = mean(t.rc_angular, ti, p.species);
        const Radial<Real> at(p.r, rc, Real(1) / rc);
        Real g[M], none[M];
        angular_series<Real, M, false>(t, ti, p.species, from, at.x, g, none);
#pragma unroll
        for (int e = 0; e < M; ++e) g[e] *= at.fc;
        const Real inverse = Real(1) / p.r;
        const Real u[3] = {p.v[0] * inverse, p.v[1] * inverse, p.v[2] * inverse};
        for_harmonics<Real, L>(l_max, Powers<Real, L>(u), [&](int h, Real y) {
#pragma unroll
            for (int e = 0; e < M; ++e) sums[e][h] += g[e] * y;
        });
    }
#pragma unroll
    for (int e = 0; e < M; ++e) {
        const int m = from + e;
        if (m >= na) continue;
        const Real* s = sums[e];
#pragma unroll
        for (int b = 0; b < kH / 4; ++b) {
            w.s[(e * (kH / 4) + b) * n * t.rounds + thread] =
                make_four<Real>(s[4 * b], s[4 * b + 1], s[4 * b + 2], s[4 * b + 3]);
        }
        int first = 0;
#pragma unroll
        for (int l = 1; l <= L; ++l) {
            if (l <= l_max) {
                Real sum = 0;
#pragma unroll
                for (int h = 0; h < 2 * l + 1; ++h) sum += s[first + h] * s[first + h];
                const int d = nr + (l - 1) * na + m;
                keep(d, sum);
            }
            first += 2 * l + 1;
        }
        if (t.four_body) {
            const Real* b = s + 3;
            const int d = nr + l_max * na + m;
            keep(d, alpha * b[0] *
                            (Real(-2) * b[0] * b[0] - Real(3) * (b[1] * b[1] + b[2] * b[2]) +
                             Real(6) * (b[3] * b[3] + b[4] * b[4])) +
                        beta * (b[3] * (b[2] * b[2] - b[1] * b[1]) -
                                Real(2) * b[1] * b[2] * b[4]));
        }
        if (t.five_body) {
            const Real sum = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
            const int d = nr + (l_max + 1) * na + m;
            keep(d, five * sum * sum);
        }
    }
}

// An atom on a thread, for up to D descriptors, held in registers: the atoms in
// the order of their species, so that those of a warp read the same weights.
template <class Real, int D>
__global__ void nep_network(std::int64_t n, std::int64_t centers, const std::int32_t* atoms,
                            const Real4<Real>* x, NepTables<Real> t, Real* q, double* energies) {
    const std::int64_t p = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= centers) return;
    const std::int64_t i = atoms == nullptr ? p : atoms[p];
    const int ti = static_cast<int>(x[i].w);
    const int neurons = t.neurons, width = t.row / 4;
    Real4<Real>* fours_of = reinterpret_cast<Real4<Real>*>(q);  // (width, n), see at_four
    Real own[D], slope[D];
#pragma unroll
    for (int b = 0; b < D / 4; ++b) {
        Real four[4] = {0, 0, 0, 0};
        if (b < width) read_four<Real>(fours_of[b * n + i], four);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int d = 4 * b + e;
            own[d] = d < t.dim ? four[e] : Real(0);  // nothing is written beyond dim
            slope[d] = 0;
        }
    }
    const Real4<Real>* w = t.w0 + static_cast<std::int64_t>(ti) * neurons * width;
    double energy = 0.0;
    for (int k = 0; k < neurons; ++k) {
        Real c[D];
#pragma unroll
        for (int b = 0; b < D / 4; ++b) {
            if (b < width) {
                read_four<Real>(w[k * width + b], c + 4 * b);
            } else {
                c[4 * b] = c[4 * b + 1] = c[4 * b + 2] = c[4 * b + 3] = 0;
            }
        }
        Real input = -t.b0[ti * neurons + k];
#pragma unroll
        for (int d = 0; d < D; ++d) input += c[d] * own[d];
        const Real th = tanh(input);
        const Real w1 = t.w1[ti * neurons + k];
        energy += static_cast<double>(w1 * th);
        const Real factor = w1 * (Real(1) - th * th);
#pragma unroll
        for (int d = 0; d < D; ++d) slope[d] += factor * c[d];
    }
#pragma unroll
    for (int b = 0; b < D / 4; ++b) {
        const Real* four = slope + 4 * b;
        if (b < width) fours_of[b * n + i] = make_four<Real>(four[0], four[1], four[2], four[3]);
    }
    energies[i] += energy - static_cast<double>(t.b1);
}

// The same for more descriptors, an atom on a warp: the lanes over the neurons,
// then over the descriptors.
template <class Real>
__global__ void nep_network_wide(std::int64_t n, std::int64_t centers,
                                 const Real4<Real>* x, NepTables<Real> t, Real* q,
                                 double* energies) {
    extern __shared__ __align__(16) unsigned char raw[];
    const int lane = static_cast<int>(threadIdx.x) % kWarp;
    const int warp = static_cast<int>(threadIdx.x) / kWarp;
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * (blockDim.x / kWarp) + warp;
    if (i >= centers) return;  // the whole warp
    const int dim = t.dim, neurons = t.neurons;
    Real* descriptors = reinterpret_cast<Real*>(raw) + warp * (dim + neurons);
    Real* factor = descriptors + dim;
    const int ti = static_cast<int>(x[i].w);
    for (int d = lane; d < dim; d += kWarp) descriptors[d] = q[at_four(d, n, i)];
    MDAPY_SYNC_LANES();
    double energy = 0.0;
    for (int k = lane; k < neurons; k += kWarp) {
        const Real* w = t.w0_swapped + static_cast<std::int64_t>(ti) * dim * neurons + k;
        Real input = -t.b0[ti * neurons + k];
        for (int d = 0; d < dim; ++d) input += w[d * neurons] * descriptors[d];
        const Real th = tanh(input);
        const Real w1 = t.w1[ti * neurons + k];
        energy += static_cast<double>(w1 * th);
        factor[k] = w1 * (Real(1) - th * th);
    }
    MDAPY_SYNC_LANES();
    for (int d = lane; d < dim; d += kWarp) {
        const Real* w = reinterpret_cast<const Real*>(t.w0) +
                        static_cast<std::int64_t>(ti) * neurons * t.row + d;
        Real slope = 0;
        for (int k = 0; k < neurons; ++k) slope += factor[k] * w[k * t.row];
        q[at_four(d, n, i)] = slope;
    }
    for (int offset = kWarp / 2; offset > 0; offset /= 2) {
        energy += MDAPY_SHUFFLE_DOWN(energy, offset);
    }
    if (lane == 0) energies[i] += energy - static_cast<double>(t.b1);
}

// The derivatives of the energy of each atom by the sums of the radial basis
// over its neighbors of each species; zero for the ghosts under MPI. Those of
// a species are written together, while their line is in the cache.
template <class Real, int N>
__global__ void nep_weights(std::int64_t n, std::int64_t centers, const Real4<Real>* x,
                            NepTables<Real> t, NepPairs pairs, NepWork<Real> w) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const bool centre = i < centers;
    const int basis = fours(t.kr), width = fours(t.nr), ti = static_cast<int>(x[i].w);
    Real own[N];
#pragma unroll
    for (int m = 0; m < N; ++m) own[m] = centre && m < t.nr ? w.q[at_four(m, n, i)] : Real(0);
    for (int s = 0; s < pairs.species; ++s) {
        const Real4<Real>* c = t.c_radial + (ti * t.types + pairs.kinds[s]) * t.kr * width;
        Real sums[N];
#pragma unroll
        for (int k = 0; k < N; ++k) {
            sums[k] = 0;
            if (!centre || k >= t.kr) continue;
#pragma unroll
            for (int m = 0; m < N / 4; ++m) {
                if (m >= width) continue;
                Real four[4];
                read_four<Real>(c[k * width + m], four);
#pragma unroll
                for (int e = 0; e < 4; ++e) sums[k] += four[e] * own[4 * m + e];
            }
        }
        Real4<Real>* out = w.weights + (i * pairs.species + s) * basis;
#pragma unroll
        for (int b = 0; b < N / 4; ++b) {
            const Real* four = sums + 4 * b;
            if (b < basis) out[b] = make_four<Real>(four[0], four[1], four[2], four[3]);
        }
    }
}

// A thread for each round of M functions of an atom, as in nep_sums.
template <class Real, int M, int L>
__global__ void nep_angular(std::int64_t n, std::int64_t centers, const Real4<Real>* x,
                            NepTables<Real> t, NepWork<Real> w, double* forces) {
    constexpr int kH = (L + 1) * (L + 1) - 1;
    const Real alpha = Real(0.11952286093343936);
    const Real beta = Real(0.6210590034081188);
    const Real five = Real(7.0 / 15.0);
    const std::int64_t thread = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t i = thread / t.rounds;
    const int round = static_cast<int>(thread % t.rounds), from = round * M;
    if (i >= n) return;
    if (i >= centers) {  // no energy, no derivatives
        for (int a = 0; round == 0 && a < 3; ++a) forces[3 * i + a] = 0.0;
        return;
    }
    const int ti = static_cast<int>(x[i].w);
    const int nr = t.nr, na = t.na, l_max = t.l_max;
    const auto slope = [&](int d) { return w.q[at_four(d, n, i)]; };
    const int angular = w.angular_counts[i];
    double force[3] = {0.0, 0.0, 0.0};
    // the lanes of the atom, whose number of pairs is its own
    const unsigned group = (t.rounds == kLanes ? ~0u : (1u << t.rounds) - 1u)
                           << (threadIdx.x % kLanes - round);
    // dE / ds of the sums of harmonics of each
    Real slopes[M][kH];
#pragma unroll
    for (int e = 0; e < M; ++e) {
        const int m = from + e;
        Real* g = slopes[e];
        if (m >= na) {
#pragma unroll
            for (int h = 0; h < kH; ++h) g[h] = 0;
            continue;
        }
        Real s[kH];
#pragma unroll
        for (int b = 0; b < kH / 4; ++b) {
            read_four<Real>(w.s[(e * (kH / 4) + b) * n * t.rounds + thread], s + 4 * b);
        }
        int first = 0;
#pragma unroll
        for (int l = 1; l <= L; ++l) {
            const Real f = l <= l_max ? slope(nr + (l - 1) * na + m) : Real(0);
#pragma unroll
            for (int h = 0; h < 2 * l + 1; ++h) g[first + h] = Real(2) * f * s[first + h];
            first += 2 * l + 1;
        }
        if (t.four_body) {
            const Real f = slope(nr + l_max * na + m);
            const Real* b = s + 3;
            g[3] += f * alpha *
                    (Real(-6) * b[0] * b[0] - Real(3) * (b[1] * b[1] + b[2] * b[2]) +
                     Real(6) * (b[3] * b[3] + b[4] * b[4]));
            g[4] += f * (Real(-6) * alpha * b[0] * b[1] -
                         Real(2) * beta * (b[3] * b[1] + b[2] * b[4]));
            g[5] += f * (Real(-6) * alpha * b[0] * b[2] +
                         Real(2) * beta * (b[3] * b[2] - b[1] * b[4]));
            g[6] += f * (Real(12) * alpha * b[0] * b[3] + beta * (b[2] * b[2] - b[1] * b[1]));
            g[7] += f * (Real(12) * alpha * b[0] * b[4] - Real(2) * beta * b[1] * b[2]);
        }
        if (t.five_body) {
            const Real f = slope(nr + (l_max + 1) * na + m);
            const Real sum = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
#pragma unroll
            for (int h = 0; h < 3; ++h) g[h] += f * Real(4) * five * sum * s[h];
        }
    }
    // the derivatives by the vectors of the angular pairs
    for (int a = 0; a < angular; ++a) {
        const AngularPair<Real> p(w.angular[static_cast<std::int64_t>(a) * n + i]);
        const Real rc = mean(t.rc_angular, ti, p.species);
        const Radial<Real> at(p.r, rc, Real(1) / rc);
        Real gn[M], gp[M];
        angular_series<Real, M, true>(t, ti, p.species, from, at.x, gn, gp);
#pragma unroll
        for (int e = 0; e < M; ++e) {
            gp[e] = at.fcp * gn[e] + at.fc * at.dx * gp[e];
            gn[e] *= at.fc;
        }
        const Real inverse = Real(1) / p.r;
        const Real u[3] = {p.v[0] * inverse, p.v[1] * inverse, p.v[2] * inverse};
        Real along = 0, side[3] = {0, 0, 0};
        sum_harmonics<Real, L>(
            l_max, Powers<Real, L>(u),
            [&](int h, Real& y_weight, Real& gradient_weight) {
                y_weight = gradient_weight = 0;
#pragma unroll
                for (int e = 0; e < M; ++e) {
                    y_weight += gp[e] * slopes[e][h];
                    gradient_weight += gn[e] * slopes[e][h];
                }
            },
            along, side);
        // the part across u, over r
        const Real radial = side[0] * u[0] + side[1] * u[1] + side[2] * u[2];
        Real d[3];
        for (int c3 = 0; c3 < 3; ++c3) {
            d[c3] = along * u[c3] + (side[c3] - radial * u[c3]) * inverse;
        }
        // whole, as the neighbor will read it
        for (int offset = t.rounds / 2; offset > 0; offset /= 2) {
            for (int c3 = 0; c3 < 3; ++c3) d[c3] += MDAPY_SHUFFLE_AMONG(group, d[c3], offset);
        }
        if (round != 0) continue;
        w.derivative[static_cast<std::int64_t>(p.place) * n + i] =
            make_four<Real>(d[0], d[1], d[2], 0);
        for (int c3 = 0; c3 < 3; ++c3) force[c3] += static_cast<double>(d[c3]);
    }
    for (int a = 0; round == 0 && a < 3; ++a) forces[3 * i + a] = force[a];
}

// The force on each atom: to the derivatives by its own angular pairs, summed
// before, the radial terms of its pairs from both ends, the ZBL ones and the
// angular derivatives of the reverses of its pairs; its virial from the
// derivatives of its neighbors' energies. Both ends of a pair compute the same
// numbers with opposite signs.
// Under MPI only the first centers atoms have energies here: the forces of
// the energies of the ghosts come back from their processes.
// Lanes threads share the pairs of an atom, as in nep_radial.
template <class Real, int N, int Lanes, bool Virial>
__global__ void nep_forces(std::int64_t n, std::int64_t centers, const Real4<Real>* x,
                           Images<Real> images, NepTables<Real> t, NepPairs pairs,
                           NepWork<Real> w, double* forces, double* virials) {
    __shared__ Real steps[81];
    fill_steps(images, steps);
    const std::int64_t thread = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t i = thread / Lanes;
    const int lane = static_cast<int>(thread % Lanes);
    const bool there = i < n;  // else a lane without pairs, for the sums of the warp
    const Real4<Real> xi = x[there ? i : 0];
    const int ti = static_cast<int>(xi.w);
    const int basis = fours(t.kr);
    const int row = pairs.species * basis;  // of the weights of an atom
    const int back = pairs.rank[ti] * basis;
    double force[3] = {0.0, 0.0, 0.0};
    if (there && lane == 0) {
        for (int a = 0; a < 3; ++a) force[a] = forces[3 * i + a];
    }
    double virial[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    // v from i to j, the derivative of the energy of j by the vector from it to i
    const auto add_virial = [&](const Real* v, const Real* tji) {
#pragma unroll
        for (int a = 0; a < 3; ++a) {
#pragma unroll
            for (int b = 0; b < 3; ++b) {
                virial[3 * a + b] += static_cast<double>(v[a]) * static_cast<double>(tji[b]);
            }
        }
    };
    const int radial = there ? w.radial_counts[lane * n + i] : 0;
    Real own[N];  // the weights of i for the species of the pairs, one after the other
    Real rc = 0, inverse_rc = 0;
    int species = -1;
    for (int k = 0; k < radial; ++k) {
        const Pair<Real> p =
            pair_of(w.radial[static_cast<std::int64_t>(k * Lanes + lane) * n + i], x, xi, steps);
        const Real inverse = Real(1) / p.r;
        if (p.species != species) {
            species = p.species;
            rc = mean(t.rc_radial, ti, species);
            inverse_rc = Real(1) / rc;
            const Real4<Real>* mine = w.weights + i * row + pairs.rank[species] * basis;
#pragma unroll
            for (int b = 0; b < N / 4; ++b) {
                if (b >= basis) continue;
                read_four<Real>(mine[b], own + 4 * b);
            }
        }
        const Real4<Real>* other = w.weights + p.j * row + back;
        Real both[N], theirs[N];
#pragma unroll
        for (int b = 0; b < N / 4; ++b) {
            if (b >= basis) continue;
            read_four<Real>(other[b], theirs + 4 * b);
#pragma unroll
            for (int e = 0; e < 4; ++e) both[4 * b + e] = own[4 * b + e] + theirs[4 * b + e];
        }
        const Radial<Real> at(p.r, rc, inverse_rc);
        const Real along = basis_slope<Real, N>(at, t.kr, both);
#pragma unroll
        for (int a = 0; a < 3; ++a) force[a] += static_cast<double>(along * (p.v[a] * inverse));
        if (Virial) {
            const Real along_ji = basis_slope<Real, N>(at, t.kr, theirs);
            Real tji[3];
#pragma unroll
            for (int a = 0; a < 3; ++a) tji[a] = -along_ji * (p.v[a] * inverse);
            add_virial(p.v, tji);
        }
    }
    const int angular = there ? w.angular_counts[i] : 0;
    for (int k = lane; k < angular; k += Lanes) {
        const AngularPair<Real> p(w.angular[static_cast<std::int64_t>(k) * n + i]);
        const std::int64_t slot = static_cast<std::int64_t>(p.place) * n + i;
        const std::int64_t j = static_cast<std::uint32_t>(pairs.nearby[slot]) & kIndexMask;
        Real tji[3] = {0, 0, 0};
        if (j < centers) {
            const Real4<Real> d =
                w.derivative[static_cast<std::int64_t>(pairs.reverse[slot]) * n + j];
            tji[0] = d.x;
            tji[1] = d.y;
            tji[2] = d.z;
        }
#pragma unroll
        for (int a = 0; a < 3; ++a) force[a] -= static_cast<double>(tji[a]);
        if (t.zbl) {
            Real e, de;  // the rows of i j and of j i are the same
            zbl_pair(t.zbl_rows + (ti * t.types + p.species) * 12, p.r, e, de);
            const Real half = Real(0.5) * de / p.r;
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                const Real f = half * p.v[a];
                if (i < centers) force[a] += static_cast<double>(f);
                if (j < centers) {
                    force[a] += static_cast<double>(f);
                    tji[a] -= f;
                }
            }
        }
        if (Virial) add_virial(p.v, tji);
    }
#pragma unroll
    for (int offset = Lanes / 2; offset > 0; offset /= 2) {
#pragma unroll
        for (int a = 0; a < 3; ++a) force[a] += MDAPY_SHUFFLE_DOWN(force[a], offset);
        if (Virial) {
#pragma unroll
            for (int a = 0; a < 9; ++a) virial[a] += MDAPY_SHUFFLE_DOWN(virial[a], offset);
        }
    }
    if (!there || lane != 0) return;
    for (int a = 0; a < 3; ++a) forces[3 * i + a] = force[a];
    if (Virial) {
        for (int a = 0; a < 9; ++a) virials[static_cast<std::int64_t>(a) * n + i] = virial[a];
    }
}

template <class Real>
class Nep final : public Potential {
public:
    explicit Nep(const calculators::NepModel& m) : model_(m) {
        if (m.n_radial + 1 > kMaxFunctions || m.n_angular + 1 > kMaxFunctions ||
            m.k_radial + 1 > kMaxFunctions || m.k_angular + 1 > kMaxFunctions) {
            throw std::invalid_argument("on the GPU, NEP takes at most 20 functions of each kind");
        }
        if (network_shared(m) > 48 * 1024) {
            throw std::invalid_argument("on the GPU, the network of NEP is too large");
        }
        const auto fill = [](auto& b, const std::vector<Real>& v) {
            using T = std::remove_pointer_t<decltype(b.data())>;
            b.resize(v.size() * sizeof(Real) / sizeof(T));
            MDAPY_CUDA(cudaMemcpy(b.data(), v.data(), v.size() * sizeof(Real),
                                  cudaMemcpyHostToDevice));
        };
        cutoff_ = 0.0;
        for (const double r : m.rc_radial) cutoff_ = std::max(cutoff_, r);
        for (const double r : m.rc_angular) cutoff_ = std::max(cutoff_, r);
        const auto up = [](Buffer<Real>& b, const std::vector<double>& v) {
            std::vector<Real> r(v.begin(), v.end());
            b.upload(r.data(), r.size());
        };
        up(rc_radial_, m.rc_radial);
        up(rc_angular_, m.rc_angular);
        // sum over k of c_k f_k, f_0 = fc and f_k = (T_k + 1) fc / 2, as a sum of
        // c_k T_k fc; the functions at_once in a round, filled up to fours
        const auto series = [&](const std::vector<double>& c, int count, int polynomials,
                                int at_once, auto& out) {
            const int rounds = rounds_of(count, at_once), width = 4 * fours(at_once);
            const std::size_t pairs = static_cast<std::size_t>(m.types) * m.types;
            const std::size_t size = static_cast<std::size_t>(polynomials) * width;
            std::vector<Real> filled(pairs * rounds * size);
            for (std::size_t p = 0; p < pairs; ++p) {
                const double* from = c.data() + p * polynomials * count;
                for (int e = 0; e < count; ++e) {
                    Real* to = filled.data() + (p * rounds + e / at_once) * size + e % at_once;
                    double first = from[e];
                    for (int k = 1; k < polynomials; ++k) {
                        const double half = 0.5 * from[k * count + e];
                        first += half;
                        to[k * width] = static_cast<Real>(half);
                    }
                    to[0] = static_cast<Real>(first);
                }
            }
            fill(out, filled);
        };
        together_ = together<Real>(m.n_angular + 1, m.l_max);
        series(m.c_radial_swapped, m.n_radial + 1, m.k_radial + 1, m.n_radial + 1, c_radial_);
        series(m.c_angular_swapped, m.n_angular + 1, m.k_angular + 1, together_, c_angular_);
        // the weights with the scales of the descriptors
        const std::size_t dim = m.dim, neurons = m.neurons, row = 4 * fours(m.dim);
        std::vector<Real> w0(static_cast<std::size_t>(m.types) * neurons * row);
        std::vector<Real> swapped(m.w0_swapped.size());
        for (std::size_t k = 0; k < static_cast<std::size_t>(m.types) * neurons; ++k) {
            for (std::size_t d = 0; d < dim; ++d) {
                const auto value = static_cast<Real>(m.w0[k * dim + d] * m.q_scaler[d]);
                w0[k * row + d] = value;
                swapped[(k / neurons * dim + d) * neurons + k % neurons] = value;
            }
        }
        fill(w0_, w0);
        fill(w0_swapped_, swapped);
        angular_reach_ = *std::max_element(m.rc_angular.begin(), m.rc_angular.end());
        up(b0_, m.b0);
        up(w1_, m.w1);
        up(zbl_, m.zbl.empty() ? std::vector<double>(12, 0.0) : m.zbl);
    }

    double cutoff() const override { return cutoff_; }
    int species() const override { return model_.types; }
    // Under MPI the atoms of the process alone have energies, from ghosts
    // within the cutoff; the forces on the ghosts, and the virials, which each
    // atom gathers from the energies of its neighbors, go back to their atoms.
    bool thin() const override { return true; }
    bool reverse() const override { return true; }
    bool gathered() const override { return true; }
    void compute_stage(int stage, Atoms& atoms, Neighbors& neighbors, const Box& box,
                       bool energy, bool virial, bool heat) override {
        (void)energy;
        if (stage == 0) evaluate(atoms, neighbors, box, virial || heat, true);
    }

    void compute(Atoms& atoms, Neighbors& neighbors, const Box& box, bool energy, bool virial,
                 bool atomic) override {
        (void)energy;  // the energies come with the derivatives
        (void)atomic;  // the virial of each atom is that of the processor
        evaluate(atoms, neighbors, box, virial, false);
    }

private:
    // centred: the first owned atoms alone have energies
    void evaluate(Atoms& atoms, Neighbors& neighbors, const Box& box, bool virial,
                  bool centred) {
        Atoms::Impl& a = atoms.impl();
        Neighbors::Impl& l = neighbors.impl();
        if (l.n != a.n || l.builds == 0 || l.cutoff + 1e-12 < cutoff_) {
            throw std::logic_error("the neighbor list does not fit the atoms or the cutoff");
        }
        const std::int64_t n = a.n;
        const std::int64_t centers = centred ? a.active() : n;
        const Real4<Real>* x = l.local<Real>(a, box);
        const Images<Real> b = l.steps<Real>(box);
        make_pairs(a, l, centers, x, b);
        const int na = model_.n_angular + 1;
        q_.resize(static_cast<std::size_t>(n * 4 * fours(model_.dim)));
        const int rounds = rounds_of(na, together_), full = model_.l_max > 4 ? 80 : 24;
        s_.resize(static_cast<std::size_t>(n * rounds * together_ * (full / 4)));
        radial_.resize(static_cast<std::size_t>(n * (l.most + kMostLanes)));
        radial_counts_.resize(static_cast<std::size_t>(n * kMostLanes));
        angular_.resize(static_cast<std::size_t>(n * nearby_most_));
        angular_counts_.resize(static_cast<std::size_t>(n));
        weights_.resize(
            static_cast<std::size_t>(n * pairs_.species * fours(model_.k_radial + 1)));
        derivative_.resize(static_cast<std::size_t>(n * nearby_most_));
        if (virial) a.virials.resize(static_cast<std::size_t>(9 * n));
        const NepTables<Real> t{model_.types,
                                model_.n_radial + 1,
                                na,
                                model_.k_radial + 1,
                                model_.k_angular + 1,
                                model_.l_max,
                                model_.dim,
                                model_.neurons,
                                rounds,
                                4 * fours(model_.dim),
                                model_.four_body,
                                model_.five_body,
                                !model_.zbl.empty(),
                                rc_radial_.data(),
                                rc_angular_.data(),
                                c_radial_.data(),
                                c_angular_.data(),
                                w0_.data(),
                                w0_swapped_.data(),
                                b0_.data(),
                                w1_.data(),
                                static_cast<Real>(model_.b1),
                                zbl_.data()};
        const NepWork<Real> w{q_.data(),       s_.data(),
                              radial_.data(),  radial_counts_.data(),
                              angular_.data(), angular_counts_.data(),
                              weights_.data(), derivative_.data()};
        const Launch launch{n, centers, x, b, t, w, a, virial};
        const int most = std::max(model_.n_radial, model_.k_radial) + 1;
        run(launch, most);
        a.has_energies = true;
        a.has_virials = virial;
    }

    // The pairs of NEP, made again after a build of the list; those by species
    // after a change of the species or of the centres too, with their order.
    // x and images are those of now.
    void make_pairs(const Atoms::Impl& a, const Neighbors::Impl& l, std::int64_t centers,
                    const Real4<Real>* x, const Images<Real>& images) {
        const auto n = static_cast<std::size_t>(l.n);
        const bool built = serial_ != l.serial;
        if (built) {
            serial_ = 0;
            l.local_built<Real>(built_);
            // a pair farther at the build cannot come within the cutoff before
            // the next one; the margin is for the rounding
            const Real reach = static_cast<Real>(angular_reach_ + l.skin + 1e-3);
            flag_.resize(1);
            near_.resize(n);
            nearby_counts_.resize(n);
            for (;;) {
                nearby_.resize(n * static_cast<std::size_t>(nearby_most_));
                flag_.zero();
                nep_nearby<Real><<<blocks(l.n), kBlock>>>(
                    l.n, built_.data(), l.steps<Real>(l.box_built), rc_angular_.data(), reach,
                    l.indices.data(), l.counts.data(), nearby_most_, nearby_.data(),
                    near_.data(), nearby_counts_.data(), flag_.data());
                MDAPY_LAUNCHED();
                int found = 0;
                flag_.download(&found, 1);
                if (found > 1 << kPlaceBits) {
                    throw std::invalid_argument(
                        "on the GPU, NEP takes at most 4096 pairs of an atom within the "
                        "angular cutoff");
                }
                if (found <= nearby_most_) break;
                nearby_most_ = found + found / 8 + 1;
            }
            reverse_.resize(nearby_.size());
            reverse_pairs(l.n, l.with_cells, nearby_.data(), nearby_counts_.data(),
                          near_.data(), reverse_.data(), flag_);
            pairs_.nearby = nearby_.data();
            pairs_.nearby_counts = nearby_counts_.data();
            pairs_.reverse = reverse_.data();
        }
        if (built || species_version_ != a.species_version || centers_ != centers) {
            const auto types = static_cast<std::size_t>(model_.types);
            std::vector<std::int32_t> there(types), kinds, rank(types, 0);
            rank_.resize(types);
            rank_.zero();
            nep_species<<<blocks(l.n), kBlock>>>(l.n, a.species.data(), rank_.data());
            MDAPY_LAUNCHED();
            rank_.download(there.data(), types);
            for (std::size_t s = 0; s < types; ++s) {
                if (there[s] == 0) continue;
                rank[s] = static_cast<std::int32_t>(kinds.size());
                kinds.push_back(static_cast<std::int32_t>(s));
            }
            rank_.upload(rank.data(), types);
            kinds_.upload(kinds.data(), kinds.size());
            pairs_.species = static_cast<int>(kinds.size());
            pairs_.kinds = kinds_.data();
            pairs_.rank = rank_.data();
            sorted_.resize(n * static_cast<std::size_t>(l.most));
            ends_.resize(n * 2 * kinds.size());
            nep_sort<Real><<<blocks(l.n), kBlock>>>(
                l.n, x, images, rc_radial_.data(), a.species.data(), l.indices.data(),
                l.counts.data(), pairs_.species, kinds_.data(), sorted_.data(), ends_.data());
            MDAPY_LAUNCHED();
            pairs_.sorted = sorted_.data();
            pairs_.counts = l.counts.data();
            pairs_.ends = ends_.data();
            pairs_.atoms = nullptr;
            if (kinds.size() > 1) {
                order_.resize(n);
                atoms_.resize(n);
                sorted_species_.resize(n);
                nep_places<<<blocks(centers), kBlock>>>(centers, order_.data());
                MDAPY_LAUNCHED();
                int bits = 1;
                while ((1 << bits) < model_.types) ++bits;
                const auto sort = [&](void* room, std::size_t& bytes) {
                    MDAPY_CUDA(cub::DeviceRadixSort::SortPairs(
                        room, bytes, a.species.data(), sorted_species_.data(), order_.data(),
                        atoms_.data(), static_cast<int>(centers), 0, bits));
                };
                std::size_t bytes = 0;
                sort(nullptr, bytes);
                room_.resize(bytes);
                sort(room_.data(), bytes);
                pairs_.atoms = atoms_.data();
            }
            species_version_ = a.species_version;
            centers_ = centers;
        }
        serial_ = l.serial;
    }

    static constexpr int kPerBlock = kBlock / kWarp;  // atoms of a block of the network

    static std::size_t network_shared(const calculators::NepModel& m) {
        return static_cast<std::size_t>(kPerBlock) * (m.dim + m.neurons) * sizeof(Real);
    }

    struct Launch {
        std::int64_t n, centers;
        const Real4<Real>* x;
        Images<Real> b;
        NepTables<Real> t;
        NepWork<Real> w;
        Atoms::Impl& a;
        bool virial;
    };

    void run(const Launch& r, int functions) const {
        if (functions <= 8) {
            run<8>(r);
        } else if (functions <= 12) {
            run<12>(r);
        } else if (functions <= 16) {
            run<16>(r);
        } else {
            run<kMaxFunctions>(r);
        }
    }

    template <int N>
    void run(const Launch& r) const {
        constexpr int Lanes = lanes_of(N);
        const unsigned g = blocks(r.n), shared = blocks(r.n * Lanes);
        nep_radial<Real, N, Lanes><<<shared, kBlock>>>(r.n, r.centers, r.x, r.b, r.t, pairs_,
                                                       r.w);
        MDAPY_LAUNCHED();
        const auto angular = [&](auto kernels) {
            if constexpr (sizeof(Real) == 4) {
                if (model_.l_max > 4) {
                    kernels(Number<2>{}, Number<8>{});
                } else if (together_ == 4) {
                    kernels(Number<4>{}, Number<4>{});
                } else if (together_ == 5) {
                    kernels(Number<5>{}, Number<4>{});
                } else {
                    kernels(Number<6>{}, Number<4>{});
                }
            } else {
                if (model_.l_max > 4) {
                    kernels(Number<1>{}, Number<8>{});
                } else if (together_ == 2) {
                    kernels(Number<2>{}, Number<4>{});
                } else {
                    kernels(Number<3>{}, Number<4>{});
                }
            }
        };
        nep_pairs<Real><<<g, kBlock>>>(r.n, r.centers, r.x, r.b, r.t, pairs_, r.w,
                                       r.a.energies.data());
        MDAPY_LAUNCHED();
        angular([&](auto m, auto l) { sums<m(), l()>(r); });
        MDAPY_LAUNCHED();
        const int dim = r.t.dim;
        const bool single = sizeof(Real) == 4;  // registers for wider ones
        if (dim <= 40) {
            network<40>(r);
        } else if (single && dim <= 64) {
            network<64>(r);
        } else if (single && dim <= 80) {
            network<80>(r);
        } else {
            const auto wide = static_cast<unsigned>((r.centers + kPerBlock - 1) / kPerBlock);
            nep_network_wide<Real><<<wide, kBlock, network_shared(model_)>>>(
                r.n, r.centers, r.x, r.t, r.w.q, r.a.energies.data());
        }
        MDAPY_LAUNCHED();
        nep_weights<Real, N><<<g, kBlock>>>(r.n, r.centers, r.x, r.t, pairs_, r.w);
        MDAPY_LAUNCHED();
        angular([&](auto m, auto l) { derivatives<m(), l()>(r); });
        MDAPY_LAUNCHED();
        if (r.virial) {
            nep_forces<Real, N, Lanes, true><<<shared, kBlock>>>(
                r.n, r.centers, r.x, r.b, r.t, pairs_, r.w, r.a.forces.data(),
                r.a.virials.data());
        } else {
            nep_forces<Real, N, Lanes, false><<<shared, kBlock>>>(
                r.n, r.centers, r.x, r.b, r.t, pairs_, r.w, r.a.forces.data(), nullptr);
        }
        MDAPY_LAUNCHED();
    }

    template <int M, int L>
    void sums(const Launch& r) const {
        nep_sums<Real, M, L><<<blocks(r.centers * r.t.rounds), kBlock>>>(r.n, r.centers, r.x,
                                                                         r.t, r.w);
    }

    template <int M, int L>
    void derivatives(const Launch& r) const {
        nep_angular<Real, M, L><<<blocks(r.n * r.t.rounds), kBlock>>>(r.n, r.centers, r.x, r.t,
                                                                      r.w, r.a.forces.data());
    }

    template <int D>
    void network(const Launch& r) const {
        nep_network<Real, D><<<blocks(r.centers), kBlock>>>(r.n, r.centers, pairs_.atoms, r.x, r.t,
                                                            r.w.q, r.a.energies.data());
    }

    calculators::NepModel model_;
    double cutoff_;
    double angular_reach_ = 0.0;  // the largest angular cutoff
    int together_ = 0;            // angular functions computed together
    Buffer<Real> rc_radial_, rc_angular_, c_angular_, w0_swapped_, b0_, w1_, zbl_;
    Buffer<Real4<Real>> c_radial_, w0_;
    // the pairs, of the build serial_, the species species_version_ and the
    // first centers_ atoms
    NepPairs pairs_{};
    std::uint64_t serial_ = 0, species_version_ = 0;
    std::int64_t centers_ = 0;
    int nearby_most_ = 32;  // columns of the nearby pairs
    Buffer<std::int32_t> kinds_, rank_, sorted_, ends_, nearby_, near_, nearby_counts_, reverse_;
    Buffer<std::int32_t> order_, atoms_, sorted_species_;
    Buffer<unsigned char> room_;
    Buffer<int> flag_;
    Buffer<Real4<Real>> built_;
    // of a computation
    Buffer<Real> q_;
    Buffer<std::int32_t> radial_, radial_counts_, angular_counts_;
    Buffer<Real4<Real>> s_, angular_, weights_, derivative_;
};

}  // namespace

std::unique_ptr<Potential> make_nep(const calculators::NepModel& model, Precision precision) {
    if (precision == Precision::Mixed) {
        return std::make_unique<Nep<float>>(model);
    }
    return std::make_unique<Nep<double>>(model);
}

}  // namespace mdapy::cuda
