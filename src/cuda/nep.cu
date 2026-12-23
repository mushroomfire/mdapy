// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// NEP on the device, the terms of calculators/nep.cpp. At a build of the
// neighbor list NEP makes its own: the pairs of each atom by the species of the
// neighbor, for the radial functions, and those that can come within the
// angular cutoff, with the place of the reverse of each. Then four kernels:
//   descriptors: each atom the pairs within the cutoffs now, kept; the sums of
//     the radial basis over its neighbors of each species, whose products with
//     the coefficients are its radial descriptors; for a few angular functions n
//     at a time the sums of harmonics s_n of its angular pairs, kept, and the
//     angular descriptors of n;
//   network: each atom on a warp, its energy and the derivatives of the
//     energy by its descriptors, in place of the descriptors;
//   angular: each atom the derivatives of its energy by the sums of the radial
//     basis over its neighbors of each species, its radial weights; for the same
//     functions n at a time the derivatives of the energy by s_n, then by the
//     vector of each angular pair, kept per pair and summed;
//   forces: each atom the radial forces of its pairs, from its own weights and
//     those of the neighbor, the ZBL forces and the angular derivatives of the
//     reverses of its pairs; its virial from the derivatives of its neighbors'
//     energies.
// The sums of each atom are held in registers: unrolled to 8, 12, 16 or 20
// radial functions and Chebyshev polynomials and to harmonics up to l = 4 or
// l = 8, the basis functions and the harmonics of a pair computed once for the
// functions n taken together (kTogether).

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "calculators/nep.h"
#include "cuda/atoms.cuh"
#include "cuda/neighbors.cuh"

namespace mdapy::cuda {

namespace {

// radial and angular functions, and Chebyshev polynomials, of each kind
constexpr int kMaxFunctions = 20;
constexpr int kWarp = kLanes;  // an atom of the network on a group of lanes
// The angular functions n whose sums of harmonics up to l = L are held in
// registers together.
template <class Real, int L>
constexpr int kTogether = (L <= 4 ? 4 : 2) / (sizeof(Real) == 4 ? 1 : 2);

template <class Real>
struct NepTables {
    int types, nr, na, kr, ka, l_max, harmonics, dim, neurons;
    bool four_body, five_body, zbl;
    const Real* rc_radial;        // (types)
    const Real* rc_angular;       // (types)
    const Real4<Real>* c_radial;  // (types, types, kr, nr), nr filled up to fours
    const Real* c_angular;        // (types, types, ka, na)
    const Real* w0;          // (types, neurons, dim)
    const Real* w0_swapped;  // (types, dim, neurons)
    const Real* b0;          // (types, neurons)
    const Real* w1;          // (types, neurons)
    Real b1;
    const Real* q_scaler;  // (dim)
    const Real* zbl_rows;  // (types, types, 12)
};

// The pairs of the last build, columns as the neighbor list has them, packed
// as there: by the species of the neighbor, those of kinds[s] up to
// ends[s * n + i], for the species there are; and the nearby ones, which can come
// within the angular cutoff before the next build, with the places of their
// reverses.
struct NepPairs {
    int species;                // how many of the types there are
    const std::int32_t* kinds;  // (species) the type of each
    const std::int32_t* rank;   // (types) the place of a type in kinds
    const std::int32_t* sorted;
    const std::int32_t* ends;  // (species, n)
    const std::int32_t* nearby;
    const std::int32_t* nearby_counts;
    const std::int32_t* reverse;  // of the nearby pairs
};

// The buffers of a computation: the descriptors and then the derivatives
// of the energy by them, (n, dim); the sums of harmonics, (na, harmonics,
// n); the pairs of each atom within the radial cutoff, packed, and their
// counts; its angular pairs, the vector and as w the place among the nearby
// pairs and the species of the neighbor (kPlaceBits), and their counts; the
// radial weights, (n, species, kr), kr filled up to fours; the derivatives by
// the vectors of the angular pairs, at their places among the nearby pairs.
template <class Real>
struct NepWork {
    Real* q;
    Real* s;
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

    __device__ __forceinline__ Radial(Real r, Real rc) {
        const Real pi = Real(3.14159265358979323846);
        const Real u = r / rc - Real(1);
        x = Real(2) * u * u - Real(1);
        dx = Real(4) * u / rc;
        Real sine, cosine;
        if constexpr (sizeof(Real) == 4) {
            sincosf(pi * r / rc, &sine, &cosine);
        } else {
            sincos(pi * r / rc, &sine, &cosine);
        }
        fc = Real(0.5) * cosine + Real(0.5);
        fcp = Real(-0.5) * pi / rc * sine;
    }
};

// use(k, f_k, f'_k) for k = 0..k_max: f_k(r) = (T_k(x) + 1) fc(r) / 2, f_0 = fc,
// and its derivative by r.
template <class Real, class Use>
__device__ inline void for_chebyshev(Real r, Real rc, int k_max, Use&& use) {
    const Radial<Real> at(r, rc);
    use(0, at.fc, at.fcp);
    Real t0 = 1, t1 = at.x, d0 = 0, d1 = 1;
    for (int k = 1; k <= k_max; ++k) {
        if (k >= 2) {
            const Real t2 = Real(2) * at.x * t1 - t0;
            const Real d2 = Real(2) * t1 + Real(2) * at.x * d1 - d0;
            t0 = t1;
            t1 = t2;
            d0 = d1;
            d1 = d2;
        }
        use(k, Real(0.5) * (t1 + Real(1)) * at.fc,
            Real(0.5) * (d1 * at.dx * at.fc + (t1 + Real(1)) * at.fcp));
    }
}

// sums[k] += f_k(r) for k < count <= N.
template <class Real, int N>
__device__ __forceinline__ void add_basis(const Radial<Real>& at, int count, Real* sums) {
    const Real half = Real(0.5) * at.fc;
    sums[0] += at.fc;
    Real t0 = 1, t1 = at.x;
#pragma unroll
    for (int k = 1; k < N; ++k) {
        if (k >= count) break;
        if (k >= 2) {
            const Real t2 = Real(2) * at.x * t1 - t0;
            t0 = t1;
            t1 = t2;
        }
        sums[k] += half * (t1 + Real(1));
    }
}

// The sum over k < count <= N of weights[k] f'_k(r).
template <class Real, int N>
__device__ __forceinline__ Real basis_slope(const Radial<Real>& at, int count,
                                            const Real* weights) {
    Real value = 0, slope = 0;
    Real t0 = 1, t1 = at.x, d0 = 0, d1 = 1;
#pragma unroll
    for (int k = 1; k < N; ++k) {
        if (k >= count) break;
        if (k >= 2) {
            const Real t2 = Real(2) * at.x * t1 - t0;
            const Real d2 = Real(2) * t1 + Real(2) * at.x * d1 - d0;
            t0 = t1;
            t1 = t2;
            d0 = d1;
            d1 = d2;
        }
        value += weights[k] * (t1 + Real(1));
        slope += weights[k] * d1;
    }
    return at.fcp * (weights[0] + Real(0.5) * value) + Real(0.5) * at.fc * at.dx * slope;
}

template <class Real>
__device__ __forceinline__ void read_four(const Real4<Real>& from, Real* to) {
    to[0] = from.x;
    to[1] = from.y;
    to[2] = from.z;
    to[3] = from.w;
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

// The types there are among the atoms.
__global__ void nep_species(std::int64_t n, const std::int32_t* species, std::int32_t* there) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) there[species[i]] = 1;
}

// The pairs of each atom by the species of the neighbor, else in their order.
__global__ void nep_sort(std::int64_t n, const std::int32_t* species, const std::int32_t* indices,
                         const std::int32_t* counts, int there, const std::int32_t* kinds,
                         std::int32_t* sorted, std::int32_t* ends) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int count = counts[i];
    int m = 0;
    for (int s = 0; s < there; ++s) {
        const std::int32_t kind = kinds[s];
        for (int k = 0; k < count; ++k) {
            const std::int32_t entry = indices[static_cast<std::int64_t>(k) * n + i];
            if (species[static_cast<std::uint32_t>(entry) & kIndexMask] != kind) continue;
            sorted[static_cast<std::int64_t>(m) * n + i] = entry;
            ++m;
        }
        ends[s * n + i] = m;
    }
}

// The pairs of each atom that were within reach at the build of the list, in
// their order: x and images are those of the build.
template <class Real>
__global__ void nep_nearby(std::int64_t n, const Real4<Real>* x, Images<Real> images, Real reach,
                           const std::int32_t* indices, const std::int32_t* counts, int most,
                           std::int32_t* nearby, std::int32_t* nearby_counts, int* found) {
    __shared__ Real steps[81];
    fill_steps(images, steps);
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Real4<Real> xi = x[i];
    const int count = counts[i];
    int m = 0;
    for (int k = 0; k < count; ++k) {
        const std::int32_t entry = indices[static_cast<std::int64_t>(k) * n + i];
        if (!(pair_of(entry, x, xi, steps).r < reach)) continue;
        if (m < most) nearby[static_cast<std::int64_t>(m) * n + i] = entry;
        ++m;
    }
    nearby_counts[i] = m < most ? m : most;
    atomicMax(found, m);
}

template <class Real, int N, int L>
__global__ void nep_descriptors(std::int64_t n, std::int64_t centers, const Real4<Real>* x,
                                Images<Real> images, NepTables<Real> t, NepPairs pairs,
                                NepWork<Real> w, double* energies) {
    constexpr int kH = (L + 1) * (L + 1) - 1;
    const Real alpha = Real(0.11952286093343936);  // 1 / sqrt(70)
    const Real beta = Real(0.6210590034081188);    // 3 sqrt(210) / 70
    const Real five = Real(7.0 / 15.0);
    __shared__ Real steps[81];
    fill_steps(images, steps);
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // a ghost under MPI is the centre of no energy here: it has its pairs, for
    // the forces of the energies of the atoms of the process, and no sums
    const bool centre = i < centers;
    const Real4<Real> xi = x[i];
    const int ti = static_cast<int>(xi.w);
    const int nr = t.nr, na = t.na, l_max = t.l_max, H = t.harmonics;
    Real q[N];
#pragma unroll
    for (int m = 0; m < N; ++m) q[m] = 0;
    int radial = 0;
    int k = 0;
    for (int s = 0; s < pairs.species; ++s) {
        const int end = pairs.ends[s * n + i];
        const int kind = pairs.kinds[s];
        const Real rc = mean(t.rc_radial, ti, kind);
        Real sums[N];
#pragma unroll
        for (int b = 0; b < N; ++b) sums[b] = 0;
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
                ++k;
            }
            if (!inside) break;
            w.radial[static_cast<std::int64_t>(radial) * n + i] = entry;
            ++radial;
            if (centre) add_basis<Real, N>(Radial<Real>(r, rc), t.kr, sums);
        }
        if (!centre) continue;
        const int width = fours(nr);
        const Real4<Real>* c = t.c_radial + (ti * t.types + kind) * t.kr * width;
#pragma unroll
        for (int b = 0; b < N; ++b) {
            if (b >= t.kr) break;
#pragma unroll
            for (int m = 0; m < N / 4; ++m) {
                if (m >= width) break;
                Real four[4];
                read_four<Real>(c[b * width + m], four);
#pragma unroll
                for (int e = 0; e < 4; ++e) q[4 * m + e] += four[e] * sums[b];
            }
        }
    }
    w.radial_counts[i] = radial;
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
    if (!centre) return;
    Real* qi = w.q + i * t.dim;
#pragma unroll
    for (int m = 0; m < N; ++m) {
        if (m < nr) qi[m] = q[m] * t.q_scaler[m];
    }
    constexpr int M = kTogether<Real, L>;
    for (int from = 0; from < na; from += M) {  // functions from to from + M - 1
        Real sums[M][kH];
#pragma unroll
        for (int e = 0; e < M; ++e) {
#pragma unroll
            for (int h = 0; h < kH; ++h) sums[e][h] = 0;
        }
        for (int a = 0; a < angular; ++a) {
            const AngularPair<Real> p(w.angular[static_cast<std::int64_t>(a) * n + i]);
            const Real* c = t.c_angular + (ti * t.types + p.species) * na * t.ka + from;
            Real g[M];
#pragma unroll
            for (int e = 0; e < M; ++e) g[e] = 0;
            for_chebyshev(p.r, mean(t.rc_angular, ti, p.species), t.ka - 1,
                          [&](int b, Real f, Real) {
#pragma unroll
                              for (int e = 0; e < M; ++e) {
                                  if (from + e < na) g[e] += c[b * na + e] * f;
                              }
                          });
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
            if (m >= na) break;
            const Real* s = sums[e];
#pragma unroll
            for (int h = 0; h < kH; ++h) {
                if (h < H) w.s[(static_cast<std::int64_t>(m) * H + h) * n + i] = s[h];
            }
            int first = 0;
#pragma unroll
            for (int l = 1; l <= L; ++l) {
                if (l <= l_max) {
                    Real sum = 0;
#pragma unroll
                    for (int h = 0; h < 2 * l + 1; ++h) sum += s[first + h] * s[first + h];
                    const int d = nr + (l - 1) * na + m;
                    qi[d] = sum * t.q_scaler[d];
                }
                first += 2 * l + 1;
            }
            if (t.four_body) {
                const Real* b = s + 3;
                const int d = nr + l_max * na + m;
                qi[d] = (alpha * b[0] *
                             (Real(-2) * b[0] * b[0] - Real(3) * (b[1] * b[1] + b[2] * b[2]) +
                              Real(6) * (b[3] * b[3] + b[4] * b[4])) +
                         beta * (b[3] * (b[2] * b[2] - b[1] * b[1]) -
                                 Real(2) * b[1] * b[2] * b[4])) *
                        t.q_scaler[d];
            }
            if (t.five_body) {
                const Real sum = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
                const int d = nr + (l_max + 1) * na + m;
                qi[d] = five * sum * sum * t.q_scaler[d];
            }
        }
    }
}

// An atom on a warp: the lanes over the neurons, then over the descriptors.
template <class Real>
__global__ void nep_network(std::int64_t n, std::int64_t centers, const Real4<Real>* x,
                            NepTables<Real> t, Real* q, double* energies) {
    extern __shared__ __align__(16) unsigned char raw[];
    const int lane = static_cast<int>(threadIdx.x) % kWarp;
    const int warp = static_cast<int>(threadIdx.x) / kWarp;
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * (blockDim.x / kWarp) + warp;
    if (i >= centers) return;  // the whole warp
    const int dim = t.dim, neurons = t.neurons;
    Real* descriptors = reinterpret_cast<Real*>(raw) + warp * (dim + neurons);
    Real* factor = descriptors + dim;
    const int ti = static_cast<int>(x[i].w);
    Real* row = q + i * dim;
    for (int d = lane; d < dim; d += kWarp) descriptors[d] = row[d];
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
        const Real* w = t.w0 + static_cast<std::int64_t>(ti) * neurons * dim + d;
        Real slope = 0;
        for (int k = 0; k < neurons; ++k) slope += factor[k] * w[k * dim];
        row[d] = slope * t.q_scaler[d];
    }
    for (int offset = kWarp / 2; offset > 0; offset /= 2) {
        energy += MDAPY_SHUFFLE_DOWN(energy, offset);
    }
    if (lane == 0) energies[i] += energy - static_cast<double>(t.b1);
}

template <class Real, int N, int L>
__global__ void nep_angular(std::int64_t n, std::int64_t centers, const Real4<Real>* x,
                            NepTables<Real> t, NepPairs pairs, NepWork<Real> w, double* forces) {
    constexpr int kH = (L + 1) * (L + 1) - 1;
    const Real alpha = Real(0.11952286093343936);
    const Real beta = Real(0.6210590034081188);
    const Real five = Real(7.0 / 15.0);
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int basis = fours(t.kr);
    Real4<Real>* weights = w.weights + i * pairs.species * basis;
    if (i >= centers) {  // no energy, no derivatives
        for (int b = 0; b < pairs.species * basis; ++b) weights[b] = make_four<Real>(0, 0, 0, 0);
        for (int a = 0; a < 3; ++a) forces[3 * i + a] = 0.0;
        return;
    }
    const int ti = static_cast<int>(x[i].w);
    const int nr = t.nr, na = t.na, l_max = t.l_max, H = t.harmonics;
    const Real* slope = w.q + i * t.dim;
    {
        Real own[N];
#pragma unroll
        for (int m = 0; m < N; ++m) own[m] = m < nr ? slope[m] : Real(0);
        const int width = fours(nr);
        for (int s = 0; s < pairs.species; ++s) {
            const Real4<Real>* c =
                t.c_radial + (ti * t.types + pairs.kinds[s]) * t.kr * width;
            for (int b = 0; b < basis; ++b) {
                Real sum[4] = {0, 0, 0, 0};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    if (4 * b + e >= t.kr) break;
#pragma unroll
                    for (int m = 0; m < N / 4; ++m) {
                        if (m >= width) break;
                        Real four[4];
                        read_four<Real>(c[(4 * b + e) * width + m], four);
#pragma unroll
                        for (int f = 0; f < 4; ++f) sum[e] += four[f] * own[4 * m + f];
                    }
                }
                weights[s * basis + b] = make_four<Real>(sum[0], sum[1], sum[2], sum[3]);
            }
        }
    }
    const int angular = w.angular_counts[i];
    double force[3] = {0.0, 0.0, 0.0};
    constexpr int M = kTogether<Real, L>;
    for (int from = 0; from < na; from += M) {  // functions from to from + M - 1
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
            for (int h = 0; h < kH; ++h) {
                s[h] = h < H ? w.s[(static_cast<std::int64_t>(m) * H + h) * n + i] : Real(0);
            }
            int first = 0;
#pragma unroll
            for (int l = 1; l <= L; ++l) {
                const Real f = l <= l_max ? slope[nr + (l - 1) * na + m] : Real(0);
#pragma unroll
                for (int h = 0; h < 2 * l + 1; ++h) g[first + h] = Real(2) * f * s[first + h];
                first += 2 * l + 1;
            }
            if (t.four_body) {
                const Real f = slope[nr + l_max * na + m];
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
                const Real f = slope[nr + (l_max + 1) * na + m];
                const Real sum = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
#pragma unroll
                for (int h = 0; h < 3; ++h) g[h] += f * Real(4) * five * sum * s[h];
            }
        }
        // the derivatives by the vectors of the angular pairs
        for (int a = 0; a < angular; ++a) {
            const AngularPair<Real> p(w.angular[static_cast<std::int64_t>(a) * n + i]);
            const Real* c = t.c_angular + (ti * t.types + p.species) * na * t.ka + from;
            Real gn[M], gp[M];
#pragma unroll
            for (int e = 0; e < M; ++e) gn[e] = gp[e] = 0;
            for_chebyshev(p.r, mean(t.rc_angular, ti, p.species), t.ka - 1,
                          [&](int b, Real f, Real fp) {
#pragma unroll
                              for (int e = 0; e < M; ++e) {
                                  if (from + e < na) {
                                      const Real ce = c[b * na + e];
                                      gn[e] += ce * f;
                                      gp[e] += ce * fp;
                                  }
                              }
                          });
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
            Real4<Real>& kept = w.derivative[static_cast<std::int64_t>(p.place) * n + i];
            if (from > 0) {
                const Real4<Real> before = kept;
                d[0] += before.x;
                d[1] += before.y;
                d[2] += before.z;
            }
            kept = make_four<Real>(d[0], d[1], d[2], 0);
            if (from + M >= na) {  // whole, as the neighbor will read it
                for (int c3 = 0; c3 < 3; ++c3) force[c3] += static_cast<double>(d[c3]);
            }
        }
    }
    for (int a = 0; a < 3; ++a) forces[3 * i + a] = force[a];
}

// The force on each atom: to the derivatives by its own angular pairs, summed
// before, the radial terms of its pairs from both ends, the ZBL ones and the
// angular derivatives of the reverses of its pairs; its virial from the
// derivatives of its neighbors' energies. Both ends of a pair compute the same
// numbers with opposite signs.
// Under MPI only the first centers atoms have energies here: the forces of
// the energies of the ghosts come back from their processes.
template <class Real, int N, bool Virial>
__global__ void nep_forces(std::int64_t n, std::int64_t centers, const Real4<Real>* x,
                           Images<Real> images, NepTables<Real> t, NepPairs pairs,
                           NepWork<Real> w, double* forces, double* virials) {
    __shared__ Real steps[81];
    fill_steps(images, steps);
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Real4<Real> xi = x[i];
    const int ti = static_cast<int>(xi.w);
    const int basis = fours(t.kr);
    const int row = pairs.species * basis;  // of the weights of an atom
    const int back = pairs.rank[ti] * basis;
    double force[3] = {forces[3 * i], forces[3 * i + 1], forces[3 * i + 2]};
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
    const int radial = w.radial_counts[i];
    for (int k = 0; k < radial; ++k) {
        const Pair<Real> p =
            pair_of(w.radial[static_cast<std::int64_t>(k) * n + i], x, xi, steps);
        const Real inverse = Real(1) / p.r;
        const Real4<Real>* mine = w.weights + i * row + pairs.rank[p.species] * basis;
        const Real4<Real>* other = w.weights + p.j * row + back;
        Real both[N], theirs[N];
#pragma unroll
        for (int b = 0; b < N / 4; ++b) {
            if (b >= basis) break;
            Real own[4];
            read_four<Real>(mine[b], own);
            read_four<Real>(other[b], theirs + 4 * b);
#pragma unroll
            for (int e = 0; e < 4; ++e) both[4 * b + e] = own[e] + theirs[4 * b + e];
        }
        const Radial<Real> at(p.r, mean(t.rc_radial, ti, p.species));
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
    const int angular = w.angular_counts[i];
    for (int k = 0; k < angular; ++k) {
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
        cutoff_ = 0.0;
        for (const double r : m.rc_radial) cutoff_ = std::max(cutoff_, r);
        for (const double r : m.rc_angular) cutoff_ = std::max(cutoff_, r);
        const auto up = [](Buffer<Real>& b, const std::vector<double>& v) {
            std::vector<Real> r(v.begin(), v.end());
            b.upload(r.data(), r.size());
        };
        up(rc_radial_, m.rc_radial);
        up(rc_angular_, m.rc_angular);
        const std::size_t nr = m.n_radial + 1, width = 4 * fours(m.n_radial + 1);
        std::vector<Real> filled(m.c_radial_swapped.size() / nr * width);
        for (std::size_t k = 0; k < m.c_radial_swapped.size(); ++k) {
            filled[k / nr * width + k % nr] = static_cast<Real>(m.c_radial_swapped[k]);
        }
        c_radial_.resize(filled.size() / 4);
        MDAPY_CUDA(cudaMemcpy(c_radial_.data(), filled.data(), filled.size() * sizeof(Real),
                              cudaMemcpyHostToDevice));
        angular_reach_ = *std::max_element(m.rc_angular.begin(), m.rc_angular.end());
        up(c_angular_, m.c_angular_swapped);
        up(w0_, m.w0);
        up(w0_swapped_, m.w0_swapped);
        up(b0_, m.b0);
        up(w1_, m.w1);
        up(q_scaler_, m.q_scaler);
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
        make_pairs(a, l);
        const int na = model_.n_angular + 1, harmonics = model_.harmonic_count();
        q_.resize(static_cast<std::size_t>(n * model_.dim));
        s_.resize(static_cast<std::size_t>(n * na * harmonics));
        radial_.resize(static_cast<std::size_t>(n * l.most));
        radial_counts_.resize(static_cast<std::size_t>(n));
        angular_.resize(static_cast<std::size_t>(n * nearby_most_));
        angular_counts_.resize(static_cast<std::size_t>(n));
        weights_.resize(static_cast<std::size_t>(n * pairs_.species * fours(model_.k_radial + 1)));
        derivative_.resize(static_cast<std::size_t>(n * nearby_most_));
        if (virial) a.virials.resize(static_cast<std::size_t>(9 * n));
        const Real4<Real>* x = l.local<Real>(a, box);
        const Images<Real> b = l.steps<Real>(box);
        const NepTables<Real> t{model_.types,
                                model_.n_radial + 1,
                                na,
                                model_.k_radial + 1,
                                model_.k_angular + 1,
                                model_.l_max,
                                harmonics,
                                model_.dim,
                                model_.neurons,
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
                                q_scaler_.data(),
                                zbl_.data()};
        const NepWork<Real> w{q_.data(),       s_.data(),
                              radial_.data(),  radial_counts_.data(),
                              angular_.data(), angular_counts_.data(),
                              weights_.data(), derivative_.data()};
        const Launch launch{n, centred ? a.active() : n, x, b, t, w, a, virial};
        const int most = std::max(model_.n_radial, model_.k_radial) + 1;
        if (model_.l_max > 4) {
            most <= 8 ? run<8, 8>(launch) : run<kMaxFunctions, 8>(launch);
        } else if (most <= 8) {
            run<8, 4>(launch);
        } else if (most <= 12) {
            run<12, 4>(launch);
        } else if (most <= 16) {
            run<16, 4>(launch);
        } else {
            run<kMaxFunctions, 4>(launch);
        }
        a.has_energies = true;
        a.has_virials = virial;
    }

    // The pairs of NEP, made again after a build of the list; those by species
    // after a change of the species too.
    void make_pairs(const Atoms::Impl& a, const Neighbors::Impl& l) {
        const auto n = static_cast<std::size_t>(l.n);
        const bool built = serial_ != l.serial;
        if (built) {
            serial_ = 0;
            l.local_built<Real>(built_);
            // a pair farther at the build cannot come within the cutoff before
            // the next one; the margin is for the rounding
            const Real reach = static_cast<Real>(angular_reach_ + l.skin + 1e-3);
            flag_.resize(1);
            nearby_counts_.resize(n);
            for (;;) {
                nearby_.resize(n * static_cast<std::size_t>(nearby_most_));
                flag_.zero();
                nep_nearby<Real><<<blocks(l.n), kBlock>>>(
                    l.n, built_.data(), l.steps<Real>(l.box_built), reach, l.indices.data(),
                    l.counts.data(), nearby_most_, nearby_.data(), nearby_counts_.data(),
                    flag_.data());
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
                          reverse_.data(), flag_);
            pairs_.nearby = nearby_.data();
            pairs_.nearby_counts = nearby_counts_.data();
            pairs_.reverse = reverse_.data();
        }
        if (built || species_version_ != a.species_version) {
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
            pairs_.sorted = l.indices.data();  // of one species, the list as it is
            pairs_.ends = l.counts.data();
            if (kinds.size() > 1) {
                sorted_.resize(n * static_cast<std::size_t>(l.most));
                ends_.resize(n * kinds.size());
                nep_sort<<<blocks(l.n), kBlock>>>(l.n, a.species.data(), l.indices.data(),
                                                  l.counts.data(), pairs_.species, kinds_.data(),
                                                  sorted_.data(), ends_.data());
                MDAPY_LAUNCHED();
                pairs_.sorted = sorted_.data();
                pairs_.ends = ends_.data();
            }
            species_version_ = a.species_version;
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

    template <int N, int L>
    void run(const Launch& r) const {
        const unsigned g = blocks(r.n);
        nep_descriptors<Real, N, L><<<g, kBlock>>>(r.n, r.centers, r.x, r.b, r.t, pairs_, r.w,
                                                   r.a.energies.data());
        MDAPY_LAUNCHED();
        const auto network_blocks = static_cast<unsigned>((r.n + kPerBlock - 1) / kPerBlock);
        nep_network<Real><<<network_blocks, kBlock, network_shared(model_)>>>(
            r.n, r.centers, r.x, r.t, r.w.q, r.a.energies.data());
        MDAPY_LAUNCHED();
        nep_angular<Real, N, L><<<g, kBlock>>>(r.n, r.centers, r.x, r.t, pairs_, r.w,
                                               r.a.forces.data());
        MDAPY_LAUNCHED();
        if (r.virial) {
            nep_forces<Real, N, true><<<g, kBlock>>>(r.n, r.centers, r.x, r.b, r.t, pairs_, r.w,
                                                     r.a.forces.data(), r.a.virials.data());
        } else {
            nep_forces<Real, N, false><<<g, kBlock>>>(r.n, r.centers, r.x, r.b, r.t, pairs_, r.w,
                                                      r.a.forces.data(), nullptr);
        }
        MDAPY_LAUNCHED();
    }

    calculators::NepModel model_;
    double cutoff_;
    double angular_reach_ = 0.0;  // the largest angular cutoff
    Buffer<Real> rc_radial_, rc_angular_, c_angular_, w0_, w0_swapped_, b0_, w1_, q_scaler_, zbl_;
    Buffer<Real4<Real>> c_radial_;
    // the pairs, of the build serial_ and the species species_version_
    NepPairs pairs_{};
    std::uint64_t serial_ = 0, species_version_ = 0;
    int nearby_most_ = 32;  // columns of the nearby pairs
    Buffer<std::int32_t> kinds_, rank_, sorted_, ends_, nearby_, nearby_counts_, reverse_;
    Buffer<int> flag_;
    Buffer<Real4<Real>> built_;
    // of a computation
    Buffer<Real> q_, s_;
    Buffer<std::int32_t> radial_, radial_counts_, angular_counts_;
    Buffer<Real4<Real>> angular_, weights_, derivative_;
};

}  // namespace

std::unique_ptr<Potential> make_nep(const calculators::NepModel& model, Precision precision) {
    if (precision == Precision::Mixed) {
        return std::make_unique<Nep<float>>(model);
    }
    return std::make_unique<Nep<double>>(model);
}

}  // namespace mdapy::cuda
