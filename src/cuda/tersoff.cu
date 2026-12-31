// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The Tersoff potential on the device, as calculators/tersoff.cpp computes
// it. A first pass copies the pairs within the cutoff from the neighbor list; in the
// second each atom computes the terms it is the centre of and their derivative
// by the vector of each of its pairs: it first works out what depends on one pair, as
// unit vectors, distances and cutoff functions, then goes once through
// the third atoms of each bond for its zeta and the derivatives of zeta, which it
// adds to those of the pairs once the bond order is known; the third pass
// gathers the forces. The virials of the single atoms, which share out each
// term, take a pass of their own.

#include <stdexcept>
#include <string>
#include <vector>

#include "calculators/tersoff.h"
#include "cuda/atoms.cuh"
#include "cuda/many_body.cuh"
#include "cuda/neighbors.cuh"

namespace mdapy::cuda {

namespace {

// alike: whether the cutoff function of the entry i j k is that of i k k.
template <class Real>
struct TersoffEntry {
    Real gamma, lam3, c2d2, slope, d2, h, n, beta, lam2, b, r, big_d, lam1, a, cutsq, c1, c4, half;
    int cubed, alike;
};

template <class Real>
struct TersoffTables {
    const TersoffEntry<Real>* entries;  // (i * e + j) * e + k
    const unsigned char* same;          // i * e + j: the repulsions i j j and j i i agree
    int elements;
};

template <class Real>
__device__ inline Real dot(const Real* a, const Real* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// x^y of a positive x: in double precision by the logarithm, a few times faster
// than pow and right to some 1e-15 for the y log x of a bond order.
__device__ inline float power(float x, float y) { return pow(x, y); }
__device__ inline double power(double x, double y) { return exp(y * log(x)); }

// The functions marked __noinline__ are for what few pairs need: apart from the
// loops, which run faster the shorter they are.

// The cutoff function and its slope.
template <class Real>
struct Cut {
    Real value, slope;
};

// The sine and the cosine of pi x.
__device__ inline void sines_of(float x, float& sine, float& cosine) {
    sincospif(x, &sine, &cosine);
}
__device__ inline void sines_of(double x, double& sine, double& cosine) {
    sincospi(x, &sine, &cosine);
}

// Where it falls from one to zero, at d of the half width big_d from the middle.
template <class Real>
__device__ __noinline__ Cut<Real> falling(Real d, Real big_d) {
    Real sine, cosine;
    sines_of(Real(0.5) * d, sine, cosine);
    return {Real(0.5) * (Real(1) - sine), -(Real(0.78539816339744830962) / big_d) * cosine};
}

template <class Real>
__device__ inline Cut<Real> cutoff_of(Real r, const TersoffEntry<Real>& p) {
    if (r < p.r - p.big_d) return {Real(1), Real(0)};
    if (r > p.r + p.big_d) return {Real(0), Real(0)};
    return falling((r - p.r) / p.big_d, p.big_d);
}

// The bond order b = (1 + (beta zeta)^n)^(-1 / 2n) and its slope. Beyond c1 and
// below c4 its limits, as the processor takes them; the series that this takes
// between them and c2 and c3 agree with the function itself to some 1e-16.
template <class Real>
__device__ inline void bond_order(Real zeta, const TersoffEntry<Real>& p, Real& value,
                                  Real& slope) {
    const Real x = p.beta * zeta;
    value = Real(1);
    slope = Real(0);
    if (x < p.c4) return;
    if (x > p.c1) {
        value = rsqrt(x);
        slope = Real(-0.5) * value / zeta;
        return;
    }
    const Real xn = power(x, p.n), sum = Real(1) + xn;
    value = power(sum, -p.half);
    slope = Real(-0.5) * value * xn / (sum * zeta);
}

// exp of the stretch t of two bonds or of its cube, and its slope by t.
template <class Real>
__device__ __noinline__ Cut<Real> stretched(Real t, bool cubed) {
    const Real x = cubed ? t * t * t : t;
    return {x > Real(69.0776) ? Real(1.0e30) : (x < Real(-69.0776) ? Real(0) : exp(x)),
            cubed ? Real(3) * (t * t) : Real(1)};
}

// The term of a third atom k in zeta_ij, at the cosine of the angle between the
// bonds, without the cutoff function of k: its value, and its slopes by the
// cosine and by r_ij, that by r_ik the opposite of the last; over_k: 1 / r_ik.
// g(theta) = gamma (1 + c^2/d^2 - c^2 / (d^2 + s^2)), s = h - cos theta, as
// gamma (1 + c^2/d^2 s^2 / (d^2 + s^2)): the same, without the difference
// of two numbers of some 1e7 for the c and d of silicon, which single
// precision would lose
template <class Real>
__device__ inline void third_atom(Real cosine, Real rij, Real over_k, const TersoffEntry<Real>& p,
                                  Real& value, Real& by_cosine, Real& by_r) {
    const Real s = p.h - cosine, inverse = Real(1) / (p.d2 + s * s);
    const Real g = p.gamma + p.c2d2 * (s * s) * inverse;
    Real ex = Real(1), slope = Real(0);
    if (p.lam3 != Real(0)) {
        const Cut<Real> e = stretched(p.lam3 * (rij - Real(1) / over_k), p.cubed != 0);
        ex = e.value;
        slope = e.slope * p.lam3;
    }
    value = g * ex;
    by_cosine = p.slope * s * (inverse * inverse) * ex;
    by_r = value * slope;
}

// The repulsion of an entry at r: adds its energy and its slope, times weight.
template <class Real>
__device__ inline void repulsion(const TersoffEntry<Real>& q, Real rsq, Real r, Real weight,
                                 Real& energy, Real& slope) {
    if (!(rsq < q.cutsq)) return;
    const Cut<Real> cut = cutoff_of(r, q);
    const Real ex = weight * q.a * exp(-q.lam1 * r);
    energy += ex * cut.value;
    slope += ex * (cut.slope - cut.value * q.lam1);
}

// The mean of the repulsions of two entries, its energy and its slope.
template <class Real>
__device__ __noinline__ Cut<Real> mean_repulsion(const TersoffEntry<Real>* p,
                                                 const TersoffEntry<Real>* q, Real rsq, Real r) {
    Cut<Real> out{Real(0), Real(0)};
    repulsion(*p, rsq, r, Real(0.5), out.value, out.slope);
    repulsion(*q, rsq, r, Real(0.5), out.value, out.slope);
    return out;
}

// The pairs of the atoms within the cutoff: that k of atom i, and their numbers.
struct Pairs {
    const std::int32_t *indices, *counts;
    std::int64_t n;
    __device__ std::uint32_t operator()(int k, std::int64_t i) const {
        return static_cast<std::uint32_t>(indices[static_cast<std::int64_t>(k) * n + i]);
    }
};

// x_j - x_i of the pair k of atom i, its length squared and the species of j.
template <class Real>
__device__ inline Real vector_of(std::int64_t i, int k, const Real4<Real>* x,
                                 const Real4<Real>& xi, const Pairs& pairs, const Real* steps,
                                 Real* r, int& species) {
    const std::uint32_t packed = pairs(k, i);
    const Real4<Real> xj = x[packed & kIndexMask];
    r[0] = xj.x - xi.x;
    r[1] = xj.y - xi.y;
    r[2] = xj.z - xi.z;
    add_step(steps, packed >> kIndexBits, r[0], r[1], r[2]);
    species = static_cast<int>(xj.w);
    return dot(r, r);
}

// What an atom keeps of each of its pairs while it computes its terms: the unit
// vector, one over the distance, the cutoff function of the entry i k k and its
// slope, the derivatives by the pair of the zeta of the bond at hand, along the pair
// and along the bond, and the derivative of the terms; with several elements that of
// the other atom too.
enum Field { kUnit = 0, kInverse = 3, kCut = 4, kCutSlope = 5, kAlong = 6, kBond = 7,
             kDerivative = 8, kFields = 11 };

// It is in the shared memory of a block of Threads threads, one atom each: the fields
// of all the threads together, pair after pair, and the elements after those of widest
// pairs. The blocks are small, one group of threads, so that others take the
// place of each as soon as it is done, and smaller for atoms of many pairs.
template <class Real, int Threads>
struct Kept {
    Real* values;
    int widest, thread;
    __device__ Real& operator()(int k, int field) const {
        return values[k * (kFields * Threads) + field * Threads + thread];
    }
    __device__ Real& element(int k) const {
        return values[(widest * kFields + k) * Threads + thread];
    }
};
#if defined(__HIP__)
constexpr int kThreads = 64;
#else
constexpr int kThreads = 32;
#endif
constexpr int kFewThreads = 4;
constexpr std::size_t kSharedBytes = 46 * 1024;  // of the 48 KB a block may have

// The bytes that threads atoms of up to widest pairs keep.
template <class Real>
std::size_t kept_bytes(int elements, int widest, int threads) {
    return sizeof(Real) * static_cast<std::size_t>(kFields + (elements > 1 ? 1 : 0)) *
           static_cast<std::size_t>(widest) * static_cast<std::size_t>(threads);
}

// fill_steps in blocks of any number of threads, here fewer than the 27 images.
template <class Real>
__device__ inline void fill_steps_of(const Images<Real>& b, Real* table) {
#pragma unroll 1
    for (unsigned k = threadIdx.x; k < 81; k += blockDim.x) {
        const int code = static_cast<int>(k) / 3, c = static_cast<int>(k) % 3;
        table[k] = (code % 3 - 1) * b.h[c] + ((code / 3) % 3 - 1) * b.h[3 + c] +
                   (code / 9 - 1) * b.h[6 + c];
    }
    MDAPY_SYNC_BLOCK();
}

// The terms of the first centers atoms, those of the process under MPI: the
// derivative of each pair, k n + i for pair k of atom i, w the half of its bond
// for the energy of its neighbor when shared. Tally: the energies and the
// virials of the centres too, where not null; bonds: null, or the bond order
// and -dE/dzeta of each pair, for tersoff_virials. Several: for more than one
// element.
template <class Real, bool Tally, bool Several, int Threads>
__device__ inline void terms_of(std::int64_t n, std::int64_t i, const Real4<Real>* x,
                                const Real* steps, const Pairs& pairs, const TersoffTables<Real>& t,
                                bool shared, const Kept<Real, Threads>& kept,
                                Real4<Real>* derivative, double* own_force, double* energies,
                                double* virials, Real* bonds, std::int64_t plane) {
    const Real4<Real> xi = x[i];
    const int e = Several ? t.elements : 1, si = Several ? static_cast<int>(xi.w) : 0;
    const int count = pairs.counts[i];
    double energy = 0.0;
    int held = -1;
    TersoffEntry<Real> p{};  // of i j j for the element held
    if (!Several) p = t.entries[0];
    for (int a = 0; a < count; ++a) {
        Real r[3];
        int sj;
        const Real rsq = vector_of(i, a, x, xi, pairs, steps, r, sj);
        if (Several && sj != held) {
            p = t.entries[(si * e + sj) * e + sj];
            held = sj;
        }
        const Real inverse = rsqrt(rsq), length = rsq * inverse;
        Real u[3];
        for (int c = 0; c < 3; ++c) kept(a, kUnit + c) = u[c] = r[c] * inverse;
        kept(a, kInverse) = inverse;
        const Cut<Real> cut = rsq < p.cutsq ? cutoff_of(length, p) : Cut<Real>{Real(0), Real(0)};
        const Real fc = cut.value, dfc = cut.slope;
        kept(a, kCut) = fc;
        kept(a, kCutSlope) = dfc;
        if (Several) kept.element(a) = static_cast<Real>(sj);
        // the repulsion, half from each atom, all with the centre
        Real value = 0, slope = 0;
        if (!Several || t.same[si * e + sj] != 0) {
            const Real ex = p.a * exp(-p.lam1 * length);
            value = ex * fc;
            slope = ex * (dfc - fc * p.lam1);
        } else {
            const Cut<Real> mean = mean_repulsion(t.entries + (si * e + sj) * e + sj,
                                                  t.entries + (sj * e + si) * e + si, rsq, length);
            value = mean.value;
            slope = mean.slope;
        }
        if (Tally) energy += static_cast<double>(Real(0.5) * value);
        for (int c = 0; c < 3; ++c) kept(a, kDerivative + c) = Real(0.5) * slope * u[c];
    }
    TersoffEntry<Real> three{};  // of i j k for the elements held
    const TersoffEntry<Real>& q = Several ? three : p;
    int held_j = -1, held_k = -1;
    held = -1;
    for (int a = 0; a < count; ++a) {
        const Real u[3] = {kept(a, kUnit), kept(a, kUnit + 1), kept(a, kUnit + 2)};
        const Real inverse = kept(a, kInverse), rij = Real(1) / inverse;
        const Real fc = kept(a, kCut), dfc = kept(a, kCutSlope);
        const int sj = Several ? static_cast<int>(kept.element(a)) : 0;
        if (Several && sj != held) {
            p = t.entries[(si * e + sj) * e + sj];
            held = sj;
        }
        Real order = 0, prefactor = 0, share = 0;
        if (fc != Real(0) || dfc != Real(0)) {
            // zeta and its derivatives: by the pair of the bond the sums of
            // those along the unit vectors of the third atoms and along its own
            Real zeta = 0, across[3] = {0, 0, 0}, back = 0, along = 0;
            for (int b = 0; b < count; ++b) {
                if (b == a) continue;
                const Real over_k = kept(b, kInverse);
                Real gc = kept(b, kCut), dgc = kept(b, kCutSlope);
                const int sk = Several ? static_cast<int>(kept.element(b)) : 0;
                if (Several && (sk != held_k || sj != held_j)) {
                    three = t.entries[(si * e + sj) * e + sk];
                    held_j = sj;
                    held_k = sk;
                }
                if (Several && !q.alike) {
                    const Real rik = Real(1) / over_k;
                    const Cut<Real> cut =
                        rik * rik < q.cutsq ? cutoff_of(rik, q) : Cut<Real>{Real(0), Real(0)};
                    gc = cut.value;
                    dgc = cut.slope;
                }
                Real by_pair = 0, by_bond = 0;
                if (gc != Real(0) || dgc != Real(0)) {
                    const Real v[3] = {kept(b, kUnit), kept(b, kUnit + 1), kept(b, kUnit + 2)};
                    const Real cosine = dot(u, v);
                    Real value, by_cosine, by_r;
                    third_atom(cosine, rij, over_k, q, value, by_cosine, by_r);
                    const Real turn = gc * by_cosine, stretch = gc * by_r;
                    zeta += gc * value;
                    for (int c = 0; c < 3; ++c) across[c] += turn * v[c];
                    back += turn * cosine;
                    along += stretch;
                    by_bond = turn * over_k;
                    by_pair = dgc * value - stretch - by_bond * cosine;
                }
                kept(b, kAlong) = by_pair;
                kept(b, kBond) = by_bond;
            }
            const Real attraction = -p.b * exp(-p.lam2 * rij);
            Real order_slope;
            bond_order(zeta, p, order, order_slope);
            const Real factor = Real(0.5) * attraction * fc * order_slope;  // dE/dzeta
            prefactor = -factor;
            // its bond at fixed zeta, half to each atom, and that of zeta
            const Real slope = Real(0.5) * order * attraction * (dfc - fc * p.lam2);
            const Real half = Real(0.25) * order * attraction * fc;
            if (Tally) energy += static_cast<double>(half);
            if (Tally && shared) share = half;
            else if (Tally) energy += static_cast<double>(half);
            const Real own = slope + factor * (along - back * inverse);
            const Real over = factor * inverse;
            for (int c = 0; c < 3; ++c) {
                kept(a, kDerivative + c) += own * u[c] + over * across[c];
            }
            for (int b = 0; b < count; ++b) {
                if (b == a) continue;
                const Real f = factor * kept(b, kAlong), g = factor * kept(b, kBond);
                for (int c = 0; c < 3; ++c) {
                    kept(b, kDerivative + c) += f * kept(b, kUnit + c) + g * u[c];
                }
            }
        }
        const std::int64_t place = static_cast<std::int64_t>(a) * n + i;
        if (Tally && shared) derivative[place].w = share;
        if (Tally && bonds != nullptr) {
            bonds[place] = order;
            bonds[plane + place] = prefactor;
        }
    }
    double own[3] = {0.0, 0.0, 0.0};
    double w[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int a = 0; a < count; ++a) {
        const Real d[3] = {kept(a, kDerivative), kept(a, kDerivative + 1),
                           kept(a, kDerivative + 2)};
        Real4<Real>& out = derivative[static_cast<std::int64_t>(a) * n + i];
        out.x = d[0];
        out.y = d[1];
        out.z = d[2];
        for (int c = 0; c < 3; ++c) own[c] += static_cast<double>(d[c]);
        if (Tally && virials != nullptr) {
            for (int c = 0; c < 3; ++c) {
                const Real r = kept(a, kUnit + c) / kept(a, kInverse);
                for (int f = 0; f < 3; ++f) w[3 * c + f] -= static_cast<double>(r * d[f]);
            }
        }
    }
    for (int c = 0; c < 3; ++c) own_force[3 * i + c] = own[c];
    if (Tally && energies != nullptr) energies[i] = energy;
    if (Tally && virials != nullptr) {
        for (int c = 0; c < 9; ++c) virials[static_cast<std::int64_t>(c) * n + i] = w[c];
    }
}

// store: the shared memory for what the atoms keep of widest pairs each.
template <class Real, bool Tally, bool Several, int Threads>
__global__ void tersoff_terms(std::int64_t n, std::int64_t centers, const Real4<Real>* x,
                              Images<Real> images, Pairs pairs, TersoffTables<Real> t,
                              bool shared, int widest, Real4<Real>* derivative,
                              double* own_force, double* energies, double* virials, Real* bonds,
                              std::int64_t plane) {
    __shared__ Real steps[81];
    extern __shared__ Real4<double> store[];
    fill_steps_of(images, steps);
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (i >= centers) {  // the centre of no term here
        for (int c = 0; c < 3; ++c) own_force[3 * i + c] = 0.0;
        if (Tally && energies != nullptr) energies[i] = 0.0;
        return;
    }
    const Kept<Real, Threads> kept{reinterpret_cast<Real*>(store), widest,
                                   static_cast<int>(threadIdx.x)};
    terms_of<Real, Tally, Several>(n, i, x, steps, pairs, t, shared, kept, derivative, own_force,
                                   energies, virials, bonds, plane);
}

// The place of the pair (j, i) among the first of those of j, whose entry is
// wanted; -1 for none.
__device__ inline int place_in(std::int64_t j, const Pairs& pairs, int first,
                               std::uint32_t wanted) {
    for (int m = 0; m < first; ++m) {
        if (pairs(m, j) == wanted) return m;
    }
    return -1;
}

// The entry of the pair (j, i) of the entry of a pair (i, j).
__device__ inline std::uint32_t reverse_entry(std::int64_t i, std::uint32_t packed) {
    return static_cast<std::uint32_t>(i) | ((26u - (packed >> kIndexBits)) << kIndexBits);
}

// The force of each atom: the derivatives of its own pairs, summed already, less
// those of their reverses by its neighbors, centres alone. shared: with the
// halves of their bonds for its energy. heat: the virial of each atom for the
// heat flux, that of Fan et al., PRB 92, 094301 (2015), the sum over its pairs
// of r_ij (x) the derivative of the terms of j by the reverse pair, as the
// processor's gather computes it with heat; else null. widest: 0, or the most pairs
// an atom has, to look through as many places of the list of a neighbor without
// reading how many it has: what older pairs left there is no pair of now.
template <class Real>
__global__ void tersoff_gather(std::int64_t n, std::int64_t centers, const Real4<Real>* x,
                               Images<Real> images, Pairs pairs, int widest,
                               const Real4<Real>* derivative,
                               const double* own_force, bool shared, double* forces,
                               double* energies, double* heat, int* missing) {
    __shared__ Real steps[81];
    fill_steps(images, steps);
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double force[3];
    for (int c = 0; c < 3; ++c) force[c] = own_force[3 * i + c];
    double energy = 0.0;
    double w[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const int count = pairs.counts[i];
    for (int k = 0; k < count; ++k) {
        const std::uint32_t packed = pairs(k, i);
        const std::int64_t j = packed & kIndexMask;
        if (j >= centers) continue;
        const int m = place_in(j, pairs, widest > 0 ? widest : pairs.counts[j],
                               reverse_entry(i, packed));
        if (m < 0) {
            atomicExch(missing, 1);
            continue;
        }
        const Real4<Real> theirs = derivative[static_cast<std::int64_t>(m) * n + j];
        const double d[3] = {static_cast<double>(theirs.x), static_cast<double>(theirs.y),
                             static_cast<double>(theirs.z)};
        for (int c = 0; c < 3; ++c) force[c] -= d[c];
        if (shared) energy += static_cast<double>(theirs.w);
        if (heat != nullptr) {
            Real r[3];
            int species;
            vector_of(i, k, x, x[i], pairs, steps, r, species);
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) w[3 * a + b] += static_cast<double>(r[a]) * d[b];
            }
        }
    }
    for (int c = 0; c < 3; ++c) forces[3 * i + c] = force[c];
    if (shared) energies[i] += energy;
    if (heat != nullptr) {
        for (int c = 0; c < 9; ++c) heat[static_cast<std::int64_t>(c) * n + i] = w[c];
    }
}

// A third of the virial of the terms of the third atoms of the bonds of a centre
// that atom end is in, any of them for end -1: the pairs of the centre c.
template <class Real>
__device__ inline void zeta_virials(std::int64_t n, std::int64_t c, int end, const Real4<Real>* x,
                                    const Real* steps, const Pairs& pairs,
                                    const TersoffTables<Real>& t, const Real* prefactors,
                                    double* w) {
    const Real4<Real> xc = x[c];
    const int e = t.elements, si = static_cast<int>(xc.w), count = pairs.counts[c];
    for (int a = 0; a < count; ++a) {
        const Real prefactor = prefactors[static_cast<std::int64_t>(a) * n + c];
        if (prefactor == Real(0)) continue;
        Real rj[3];
        int sj;
        const Real jsq = vector_of(c, a, x, xc, pairs, steps, rj, sj);
        const Real jinv = rsqrt(jsq), rij = jsq * jinv;
        for (int b = 0; b < count; ++b) {
            if (b == a || (end >= 0 && a != end && b != end)) continue;
            Real rk[3];
            int sk;
            const Real ksq = vector_of(c, b, x, xc, pairs, steps, rk, sk);
            const TersoffEntry<Real> q = t.entries[(si * e + sj) * e + sk];
            if (!(ksq < q.cutsq)) continue;
            const Real kinv = rsqrt(ksq);
            const Real cosine = dot(rj, rk) * jinv * kinv;
            const Cut<Real> cut = cutoff_of(ksq * kinv, q);
            const Real fc = cut.value, dfc = cut.slope;
            Real value, by_cosine, by_r;
            third_atom(cosine, rij, kinv, q, value, by_cosine, by_r);
            const Real turn = fc * by_cosine;
            // the forces on j and k along the vectors of both
            const Real cross = prefactor * turn * jinv * kinv;
            const Real alongj = prefactor * (fc * by_r - turn * cosine * jinv) * jinv;
            const Real alongk =
                prefactor * (dfc * value - fc * by_r - turn * cosine * kinv) * kinv;
            for (int p = 0; p < 3; ++p) {
                for (int s = 0; s < 3; ++s) {
                    const Real fj = alongj * rj[s] + cross * rk[s], fk = alongk * rk[s] + cross * rj[s];
                    w[3 * p + s] += static_cast<double>((rj[p] * fj + rk[p] * fk) / Real(3));
                }
            }
        }
    }
}

// The virial of each atom: half of that of the repulsion of each of its pairs and
// of each bond at a fixed zeta, from either of its atoms, and a third of that of
// each term of a third atom, at the centre or at an end.
template <class Real>
__global__ void tersoff_virials(std::int64_t n, const Real4<Real>* x, Images<Real> images,
                                Pairs pairs, TersoffTables<Real> t, const Real* orders,
                                const Real* prefactors, double* virials) {
    __shared__ Real steps[81];
    fill_steps(images, steps);
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Real4<Real> xi = x[i];
    const int si = static_cast<int>(xi.w), e = t.elements, count = pairs.counts[i];
    double w[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    zeta_virials(n, i, -1, x, steps, pairs, t, prefactors, w);
    for (int a = 0; a < count; ++a) {
        Real r[3];
        int sj;
        const Real rsq = vector_of(i, a, x, xi, pairs, steps, r, sj);
        const Real inverse = rsqrt(rsq), length = rsq * inverse;
        const std::uint32_t packed = pairs(a, i);
        const std::int64_t j = packed & kIndexMask;
        const int m = place_in(j, pairs, pairs.counts[j], reverse_entry(i, packed));
        Real slope = 0;
        for (int side = 0; side < 2; ++side) {
            const TersoffEntry<Real> p = side == 0 ? t.entries[(si * e + sj) * e + sj]
                                                   : t.entries[(sj * e + si) * e + si];
            Real value = 0;
            repulsion(p, rsq, length, Real(0.25), value, slope);
            if (!(rsq < p.cutsq) || m < 0) continue;
            const Cut<Real> cut = cutoff_of(length, p);
            const Real fc = cut.value, dfc = cut.slope;
            const Real order = side == 0 ? orders[static_cast<std::int64_t>(a) * n + i]
                                         : orders[static_cast<std::int64_t>(m) * n + j];
            slope += Real(0.25) * order * -p.b * exp(-p.lam2 * length) * (dfc - fc * p.lam2);
        }
        for (int c = 0; c < 3; ++c) {
            for (int d = 0; d < 3; ++d) {
                w[3 * c + d] -= static_cast<double>(slope * inverse * r[c] * r[d]);
            }
        }
        zeta_virials(n, j, m, x, steps, pairs, t, prefactors, w);
    }
    for (int c = 0; c < 9; ++c) virials[static_cast<std::int64_t>(c) * n + i] = w[c];
}

template <class Real>
class Tersoff final : public Potential {
public:
    explicit Tersoff(const calculators::TersoffPotential& p)
        : cutoff_(p.cutoff), elements_(p.elements) {
        const int e = p.elements;
        std::vector<TersoffEntry<Real>> entries(static_cast<std::size_t>(e * e * e));
        for (int k = 0; k < e * e * e; ++k) {
            const calculators::TersoffParameters& q = p.parameters[static_cast<std::size_t>(k)];
            const auto& own = p.of(k / (e * e), k % e, k % e);
            TersoffEntry<Real>& t = entries[static_cast<std::size_t>(k)];
            t.gamma = static_cast<Real>(q.gamma);
            t.lam3 = static_cast<Real>(q.lam3);
            t.c2d2 = static_cast<Real>(q.gamma * (q.c * q.c) / (q.d * q.d));
            t.slope = static_cast<Real>(-2.0 * q.gamma * (q.c * q.c));
            t.d2 = static_cast<Real>(q.d * q.d);
            t.h = static_cast<Real>(q.h);
            t.n = static_cast<Real>(q.n);
            t.beta = static_cast<Real>(q.beta);
            t.lam2 = static_cast<Real>(q.lam2);
            t.b = static_cast<Real>(q.b);
            t.r = static_cast<Real>(q.r);
            t.big_d = static_cast<Real>(q.big_d);
            t.lam1 = static_cast<Real>(q.lam1);
            t.a = static_cast<Real>(q.a);
            t.cutsq = static_cast<Real>(q.cutsq);
            t.c1 = static_cast<Real>(q.c1);
            t.half = static_cast<Real>(0.5 / q.n);
            t.c4 = static_cast<Real>(q.c4);
            t.cubed = q.m == 3;
            t.alike = q.r == own.r && q.big_d == own.big_d && q.cutsq == own.cutsq;
        }
        std::vector<unsigned char> same(static_cast<std::size_t>(e * e));
        for (int a = 0; a < e; ++a) {
            for (int b = 0; b < e; ++b) {
                const auto& ij = p.of(a, b, b);
                const auto& ji = p.of(b, a, a);
                same[static_cast<std::size_t>(a * e + b)] = ij.a == ji.a && ij.lam1 == ji.lam1 &&
                                                            ij.r == ji.r && ij.big_d == ji.big_d;
            }
        }
        entries_.upload(entries.data(), entries.size());
        same_.upload(same.data(), same.size());
    }

    double cutoff() const override { return cutoff_; }
    int species() const override { return elements_; }
    // Under MPI the atoms of the process alone are the centres, the forces
    // on the ghosts sent back; compute and compute_heat take every atom, as
    // the parts of an overlay, whose ghosts reach twice the cutoff.
    bool thin() const override { return true; }
    bool reverse() const override { return true; }
    void compute_stage(int stage, Atoms& atoms, Neighbors& neighbors, const Box& box,
                       bool energy, bool virial, bool heat) override {
        if (stage != 0) return;
        if (heat) {
            evaluate(atoms, neighbors, box, true, false, false, true, true);
        } else {
            evaluate(atoms, neighbors, box, energy, virial, false, false, true);
        }
    }

    void compute(Atoms& atoms, Neighbors& neighbors, const Box& box, bool energy, bool virial,
                 bool atomic) override {
        evaluate(atoms, neighbors, box, energy, virial, atomic, false, false);
    }

    // without atomic each term stays whole with its centre, and the
    // derivatives give the virials of the heat flux
    void compute_heat(Atoms& atoms, Neighbors& neighbors, const Box& box) override {
        evaluate(atoms, neighbors, box, true, false, false, true, false);
    }

private:
    // centred: the first owned atoms alone are centres
    void evaluate(Atoms& atoms, Neighbors& neighbors, const Box& box, bool energy, bool virial,
                  bool atomic, bool heat, bool centred) {
        Atoms::Impl& a = atoms.impl();
        Neighbors::Impl& l = neighbors.impl();
        if (l.n != a.n || l.builds == 0 || l.cutoff + 1e-12 < cutoff_) {
            throw std::logic_error("the neighbor list does not fit the atoms or the cutoff");
        }
        const std::int64_t n = a.n, centers = centred ? a.active() : n;
        if (virial || heat) a.virials.resize(static_cast<std::size_t>(9 * n));
        const Real4<Real>* x = l.local<Real>(a, box);
        const Images<Real> b = l.steps<Real>(box);
        const TersoffTables<Real> t{entries_.data(), same_.data(), elements_};
        // the pairs within cutmax, every pair a term counts
        pairs_.keep(l, x, b, cutoff_);
        const Pairs pairs{pairs_.indices(), pairs_.counts(), n};
        const std::int64_t plane = pairs_.plane(n);
        const bool each = virial && atomic, shared = energy && atomic;
        at_least(derivative_, static_cast<std::size_t>(plane));
        if (each) at_least(bonds_, static_cast<std::size_t>(2 * plane));
        own_force_.resize(static_cast<std::size_t>(3 * n));
        const unsigned g = blocks(n);
        const int widest = pairs_.widest();
        const bool few = kept_bytes<Real>(elements_, widest, kThreads) > kSharedBytes;
        const int threads = few ? kFewThreads : kThreads;
        const auto store = kept_bytes<Real>(elements_, widest, threads);
        if (store > kSharedBytes) {
            throw NotFinite("an atom has " + std::to_string(widest) +
                            " neighbors within the cutoff of the Tersoff potential, more than the "
                            "GPU computes: atoms may have overlapped");
        }
        const auto terms = [&](auto kernel) {
            kernel<<<static_cast<unsigned>((n + threads - 1) / threads), threads, store>>>(
                n, centers, x, b, pairs, t, shared, widest, derivative_.data(), own_force_.data(),
                energy ? a.energies.data() : nullptr,
                virial && !atomic ? a.virials.data() : nullptr, each ? bonds_.data() : nullptr,
                plane);
            MDAPY_LAUNCHED();
        };
        const bool tally = energy || virial;
        if (few && tally) terms(tersoff_terms<Real, true, true, kFewThreads>);
        else if (few) terms(tersoff_terms<Real, false, true, kFewThreads>);
        else if (elements_ > 1 && tally) terms(tersoff_terms<Real, true, true, kThreads>);
        else if (elements_ > 1) terms(tersoff_terms<Real, false, true, kThreads>);
        else if (tally) terms(tersoff_terms<Real, true, false, kThreads>);
        else terms(tersoff_terms<Real, false, false, kThreads>);
        const bool check = pairs_.unchecked(l);
        tersoff_gather<Real><<<g, kBlock>>>(n, centers, x, b, pairs, check ? 0 : widest,
                                            derivative_.data(), own_force_.data(), shared,
                                            a.forces.data(), a.energies.data(),
                                            heat ? a.virials.data() : nullptr, pairs_.missing());
        MDAPY_LAUNCHED();
        if (check) pairs_.check(l);
        if (each) {
            tersoff_virials<Real><<<g, kBlock>>>(n, x, b, pairs, t, bonds_.data(),
                                                 bonds_.data() + plane, a.virials.data());
            MDAPY_LAUNCHED();
        }
        a.has_energies = energy;
        a.has_virials = virial || heat;
        a.has_atomic_virials = each || heat;
    }

    double cutoff_;
    int elements_;
    Buffer<TersoffEntry<Real>> entries_;
    Buffer<unsigned char> same_;
    Buffer<Real4<Real>> derivative_;
    Buffer<Real> bonds_;
    Buffer<double> own_force_;
    ShortPairs pairs_;
};

}  // namespace

std::unique_ptr<Potential> make_tersoff(const calculators::TersoffPotential& potential,
                                        Precision precision) {
    if (precision == Precision::Mixed) {
        return std::make_unique<Tersoff<float>>(potential);
    }
    return std::make_unique<Tersoff<double>>(potential);
}

}  // namespace mdapy::cuda
