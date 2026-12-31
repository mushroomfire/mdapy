// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The Stillinger-Weber potential on the device, the terms of
// calculators/stillinger_weber.cpp without a loop over the pairs of pairs. The
// angle at atom i between its neighbors j and k has the energy
//     lambda epsilon g_j g_k (u_j . u_k - c)^2,  g = exp(gamma sigma / (r - a sigma)),
// u the unit vectors, so that its sum over k needs only the moments of the
// neighbors of i, the sums of g u u, g u and g: with A, B and C those times
// lambda epsilon, times c and times c^2,
//     q_j = u_j . A u_j - 2 u_j . B + C - (the term of k = j)
// is the sum over k, the energy of the angles at i is half the sum of g_j q_j,
// and its derivative by u_j is 2 g_j (A u_j - B) across the bond, where the term
// of k = j has none. A first pass finds the pairs within the cutoff and the
// moments of each atom; in the second each atom gathers its force from its
// pairs, of the moments of its own and of those of its neighbors.
// With several elements lambda epsilon and c depend on both neighbors: the
// moments are kept for each element of j. The virials of the single atoms,
// which share out each angle, take the angles one by one.

#include <cmath>
#include <stdexcept>
#include <vector>

#include "calculators/stillinger_weber.h"
#include "cuda/atoms.cuh"
#include "cuda/many_body.cuh"
#include "cuda/neighbors.cuh"

namespace mdapy::cuda {

namespace {

// Of the elements i j. whole: the exponents p and q when they are whole
// numbers from 0 to 16, for r^-p and r^-q by multiplication, else -1 and pow.
template <class Real>
struct SwPair {
    Real cut, cutsq, sigma, p, q, c1, c2, c3, c4, c5, c6, sigma_gamma;
    int whole_p, whole_q;
};

// Of the elements i j k, the mean of the entries i j k and i k j: lambda
// epsilon, times c and times c^2.
template <class Real>
struct SwAngle {
    Real l, m, n;
};

template <class Real>
struct SwTables {
    const SwPair<Real>* pairs;    // i * e + j
    const SwAngle<Real>* angles;  // (i * e + j) * e + k
    const unsigned char* same;    // i * e + j: the pairs i j and j i agree
    int elements;
    Real cutmax2;  // the square of the largest cutoff
};

// The moments of an atom for the neighbors of an element, those of A as xx yy
// zz xy xz yz, then B, then C.
template <class Real>
struct Moments {
    Real v[10];
};

// In memory as three vectors, at 3 (s n + i) for the element s.
template <class Real>
__device__ inline Moments<Real> moments_at(const Real4<Real>* moments, std::int64_t place) {
    const Real4<Real> a = moments[3 * place], b = moments[3 * place + 1],
                      c = moments[3 * place + 2];
    return {{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y}};
}

// Whether a pair at r^2 is within the cutoff of an entry: by r^2, and by r,
// whose square root may round to the cutoff itself in single precision for
// an r^2 just below its square, where 1 / (r - cut) would be infinite.
template <class Real>
__device__ inline bool inside(const SwPair<Real>& e, Real rsq, Real r) {
    return rsq < e.cutsq && r < e.cut;
}

// r^-k of 1 / r, k a whole number from 0 to 16, by squaring: a few roundings,
// where pow costs some hundred operations in double precision.
template <class Real>
__device__ inline Real power(Real base, int k) {
    Real out = Real(1);
    while (k > 0) {
        if (k & 1) out *= base;
        base *= base;
        k >>= 1;
    }
    return out;
}

// The pair term of an entry at r: its energy, and its derivative over -r.
template <class Real>
__device__ inline void sw_two(const SwPair<Real>& e, Real r, Real rinv, Real rainv, Real& energy,
                              Real& fpair) {
    const Real rp = e.whole_p >= 0 ? power(rinv, e.whole_p) : pow(r, -e.p);
    const Real rq = e.whole_q >= 0 ? power(rinv, e.whole_q) : pow(r, -e.q);
    const Real factor = exp(e.sigma * rainv);
    fpair = (e.c1 * rp - e.c2 * rq + (e.c3 * rp - e.c4 * rq) * (rainv * rainv * r)) * factor *
            (rinv * rinv);
    energy = (e.c5 * rp - e.c6 * rq) * factor;
}

// x_j - x_i of the pair of an entry of a list, the place of j and its element.
template <class Real>
__device__ inline std::int64_t pair_of(std::uint32_t packed, const Real4<Real>* x,
                                       const Real4<Real>& xi, const Real* steps, Real* r,
                                       int& species) {
    const std::int64_t j = packed & kIndexMask;
    const Real4<Real> xj = x[j];
    r[0] = xj.x - xi.x;
    r[1] = xj.y - xi.y;
    r[2] = xj.z - xi.z;
    add_step(steps, packed >> kIndexBits, r[0], r[1], r[2]);
    species = static_cast<int>(xj.w);
    return j;
}

template <class Real>
__device__ inline Real dot(const Real* a, const Real* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// The pairs within the cutoff and, of the first centers atoms, those of the
// process under MPI, the moments; the others are the centre of no angle here.
template <class Real>
__global__ void sw_moments(std::int64_t n, std::int64_t centers, const Real4<Real>* x,
                           Images<Real> images, const std::int32_t* indices,
                           const std::int32_t* counts, SwTables<Real> t,
                           std::int32_t* short_indices, std::int32_t* short_counts,
                           Real4<Real>* moments) {
    __shared__ Real steps[81];
    fill_steps(images, steps);
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Real4<Real> xi = x[i];
    const int kept =
        keep_pairs(n, i, x, xi, steps, indices, counts[i], t.cutmax2, short_indices);
    short_counts[i] = kept;
    if (i >= centers) return;
    const int si = static_cast<int>(xi.w), e = t.elements;
    for (int s = 0; s < e; ++s) {
        Moments<Real> sum{};
        Real cut = 0, cutsq = 0, sigma_gamma = 0;
        SwAngle<Real> angle{};
        int held = -1;  // the element whose parameters these are
        for (int k = 0; k < kept; ++k) {
            Real r[3];
            int sk;
            pair_of(static_cast<std::uint32_t>(short_indices[static_cast<std::int64_t>(k) * n + i]),
                    x, xi, steps, r, sk);
            if (sk != held) {
                const SwPair<Real>& p = t.pairs[si * e + sk];
                cut = p.cut;
                cutsq = p.cutsq;
                sigma_gamma = p.sigma_gamma;
                angle = t.angles[(si * e + s) * e + sk];
                held = sk;
            }
            const Real rsq = dot(r, r), rinv = rsqrt(rsq), length = rsq * rinv;
            if (!(rsq < cutsq && length < cut)) continue;
            const Real g = exp(sigma_gamma / (length - cut));
            const Real u[3] = {r[0] * rinv, r[1] * rinv, r[2] * rinv};
            const Real a = angle.l * g, b = angle.m * g;
            const Real au[3] = {a * u[0], a * u[1], a * u[2]};
            sum.v[0] += au[0] * u[0];
            sum.v[1] += au[1] * u[1];
            sum.v[2] += au[2] * u[2];
            sum.v[3] += au[0] * u[1];
            sum.v[4] += au[0] * u[2];
            sum.v[5] += au[1] * u[2];
            sum.v[6] += b * u[0];
            sum.v[7] += b * u[1];
            sum.v[8] += b * u[2];
            sum.v[9] += angle.n * g;
        }
        Real4<Real>* out = moments + 3 * (static_cast<std::int64_t>(s) * n + i);
        out[0] = {sum.v[0], sum.v[1], sum.v[2], sum.v[3]};
        out[1] = {sum.v[4], sum.v[5], sum.v[6], sum.v[7]};
        out[2] = {sum.v[8], sum.v[9], Real(0), Real(0)};
    }
}

// Of the moments of an atom and the unit vector u of a pair of it: A u - B, and
// q with the term of the pair itself.
template <class Real>
__device__ inline Real angles_of(const Moments<Real>& t, const Real* u, Real* across) {
    const Real* m = t.v;
    across[0] = m[0] * u[0] + m[3] * u[1] + m[4] * u[2] - m[6];
    across[1] = m[3] * u[0] + m[1] * u[1] + m[5] * u[2] - m[7];
    across[2] = m[4] * u[0] + m[5] * u[1] + m[2] * u[2] - m[8];
    return dot(u, across) - dot(u, m + 6) + m[9];
}

// The weights of the terms: own of those of the pairs of the atom itself,
// one but for the virials of the heat flux, which take those of its neighbors alone;
// shared: a third of the energy of each angle to each of its atoms, or all of
// it to the centre.
struct SwShares {
    bool own, shared;
};

// The forces, from the moments; Tally: the energies and the virials too, each
// where it is not null. A pair gives its two atoms forces that are opposite to
// the last bit: each finds the same numbers, u and the moments exchanged.
template <class Real, bool Tally>
__global__ void sw_forces(std::int64_t n, std::int64_t centers, const Real4<Real>* x,
                          Images<Real> images, const std::int32_t* indices,
                          const std::int32_t* counts, SwTables<Real> t,
                          const Real4<Real>* moments, SwShares shares, double* forces,
                          double* energies, double* virials) {
    __shared__ Real steps[81];
    fill_steps(images, steps);
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Real4<Real> xi = x[i];
    const int si = static_cast<int>(xi.w), e = t.elements;
    const int count = counts[i];
    const bool mine = i < centers && shares.own;
    double force[3] = {0.0, 0.0, 0.0};
    double energy = 0.0;
    double w[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    int held = -1;  // the element whose parameters and moments these are
    SwPair<Real> p{};
    Moments<Real> own{};
    Real one_own = 0, one_other = 0;  // the term of a pair with itself over g
    bool same = true;
    for (int k = 0; k < count; ++k) {
        Real r[3];
        int sj;
        const std::int64_t j = pair_of(
            static_cast<std::uint32_t>(indices[static_cast<std::int64_t>(k) * n + i]), x, xi,
            steps, r, sj);
        if (sj != held) {
            p = t.pairs[si * e + sj];
            same = t.same[si * e + sj] != 0;
            const SwAngle<Real>& a = t.angles[(si * e + sj) * e + sj];
            const SwAngle<Real>& b = t.angles[(sj * e + si) * e + si];
            one_own = a.l - Real(2) * a.m + a.n;
            one_other = b.l - Real(2) * b.m + b.n;
            if (mine) own = moments_at<Real>(moments, static_cast<std::int64_t>(sj) * n + i);
            held = sj;
        }
        const Real rsq = dot(r, r), rinv = rsqrt(rsq), length = rsq * rinv;
        const Real u[3] = {r[0] * rinv, r[1] * rinv, r[2] * rinv};
        const bool theirs = j < centers;
        if (!mine && !theirs) continue;
        // the force on i along u and across it
        Real along = 0, across[3] = {0, 0, 0};
        // half of the two-body term from each atom, of the mean of the pairs
        // i j and j i, and the angles at i by the one and at j by the other: at
        // once where they agree, else first those of the lower element
        const Real part = (same ? Real(0.5) : Real(0.25)) *
                          ((mine ? Real(1) : Real(0)) + (theirs ? Real(1) : Real(0)));
        for (int pass = 0; pass < (same ? 1 : 2); ++pass) {
            const bool by_own = same || (pass == 0) == (si < sj);
            const SwPair<Real> q = by_own ? p : t.pairs[sj * e + si];
            if (!inside(q, rsq, length)) continue;
            const Real rainv = Real(1) / (length - q.cut);
            const Real g = exp(q.sigma_gamma * rainv);
            Real va[3] = {0, 0, 0}, vb[3] = {0, 0, 0};
            Real qa = 0, qb = 0;
            if (mine && by_own) qa = angles_of(own, u, va) - one_own * g;
            if (theirs && (same || !by_own)) {
                const Real back[3] = {-u[0], -u[1], -u[2]};
                qb = angles_of(moments_at<Real>(moments, static_cast<std::int64_t>(si) * n + j), back,
                               vb) -
                     one_other * g;
            }
            Real two, fpair;
            sw_two(q, length, rinv, rainv, two, fpair);
            along -= part * fpair * length + (q.sigma_gamma * rainv * rainv) * g * (qa + qb);
            const Real factor = Real(2) * g * rinv;
            for (int c = 0; c < 3; ++c) across[c] += factor * (va[c] - vb[c]);
            if (Tally) {
                const Real third = Real(1) / Real(3);
                if (mine) energy += static_cast<double>((same ? Real(0.5) : Real(0.25)) * two);
                energy += static_cast<double>(Real(0.5) * (shares.shared ? third : Real(1)) * g * qa);
                if (shares.shared) energy += static_cast<double>(third * g * qb);
            }
        }
        along -= dot(u, across);
        const Real f[3] = {along * u[0] + across[0], along * u[1] + across[1],
                           along * u[2] + across[2]};
        for (int c = 0; c < 3; ++c) force[c] += static_cast<double>(f[c]);
        if (Tally && virials != nullptr) {
            // half of the virial of a pair to each of its atoms, or all to the
            // one of this process
            const Real half = shares.own && theirs ? Real(0.5) : Real(1);
            for (int c = 0; c < 3; ++c) {
                for (int d = 0; d < 3; ++d) {
                    w[3 * c + d] -= static_cast<double>(half * r[c] * f[d]);
                }
            }
        }
    }
    if (forces != nullptr) {
        for (int c = 0; c < 3; ++c) forces[3 * i + c] = force[c];
    }
    if (Tally && energies != nullptr) energies[i] = energy;
    if (Tally && virials != nullptr) {
        for (int c = 0; c < 9; ++c) virials[static_cast<std::int64_t>(c) * n + i] = w[c];
    }
}

// The virial of the angle at an atom between two of its pairs, a third of it
// added to w, as rj (x) fj + rk (x) fk; those of its entries i j k and i k j.
template <class Real>
__device__ inline void angle_virial(const SwPair<Real>& pj, const SwPair<Real>& pk,
                                    const SwAngle<Real>& angle, const Real* rj, const Real* rk,
                                    double* w) {
    const Real jsq = dot(rj, rj), jinv = rsqrt(jsq), jl = jsq * jinv;
    const Real ksq = dot(rk, rk), kinv = rsqrt(ksq), kl = ksq * kinv;
    if (!inside(pj, jsq, jl) || !inside(pk, ksq, kl)) return;
    const Real ja = Real(1) / (jl - pj.cut), ka = Real(1) / (kl - pk.cut);
    const Real g = exp(pj.sigma_gamma * ja) * exp(pk.sigma_gamma * ka);
    const Real c = dot(rj, rk) * jinv * kinv;
    const Real q = g * ((angle.l * c - Real(2) * angle.m) * c + angle.n);
    const Real slope = Real(2) * g * (angle.l * c - angle.m);
    // -dE/dr of each and -dE/dcos, by the vectors
    const Real alongj = (q * pj.sigma_gamma * ja * ja + slope * c * jinv) * jinv;
    const Real alongk = (q * pk.sigma_gamma * ka * ka + slope * c * kinv) * kinv;
    const Real cross = slope * jinv * kinv;
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            const Real fj = alongj * rj[b] - cross * rk[b], fk = alongk * rk[b] - cross * rj[b];
            w[3 * a + b] += static_cast<double>((rj[a] * fj + rk[a] * fk) / Real(3));
        }
    }
}

// The virial of each atom, half of that of each of its pairs and a third of
// that of each angle it is in, at the centre or at an end.
template <class Real>
__global__ void sw_virials(std::int64_t n, const Real4<Real>* x, Images<Real> images,
                           const std::int32_t* indices, const std::int32_t* counts,
                           SwTables<Real> t, double* virials) {
    __shared__ Real steps[81];
    fill_steps(images, steps);
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Real4<Real> xi = x[i];
    const int si = static_cast<int>(xi.w), e = t.elements, count = counts[i];
    double w[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int a = 0; a < count; ++a) {
        const auto packed = static_cast<std::uint32_t>(indices[static_cast<std::int64_t>(a) * n + i]);
        Real r[3];
        int sj;
        const std::int64_t j = pair_of(packed, x, xi, steps, r, sj);
        const SwPair<Real> pij = t.pairs[si * e + sj], pji = t.pairs[sj * e + si];
        const Real rsq = dot(r, r), rinv = rsqrt(rsq), length = rsq * rinv;
        for (int side = 0; side < 2; ++side) {
            const SwPair<Real>& p = side == 0 ? pij : pji;
            if (!inside(p, rsq, length)) continue;
            Real two, fpair;
            sw_two(p, length, rinv, Real(1) / (length - p.cut), two, fpair);
            for (int c = 0; c < 3; ++c) {
                for (int d = 0; d < 3; ++d) {
                    w[3 * c + d] += static_cast<double>(Real(0.25) * fpair * r[c] * r[d]);
                }
            }
        }
        // the angles at i, each from the first of its pairs
        for (int b = a + 1; b < count; ++b) {
            Real rk[3];
            int sk;
            pair_of(static_cast<std::uint32_t>(indices[static_cast<std::int64_t>(b) * n + i]), x,
                    xi, steps, rk, sk);
            angle_virial(pij, t.pairs[si * e + sk], t.angles[(si * e + sj) * e + sk], r, rk, w);
        }
        // those at j with i at an end
        const std::uint32_t reverse =
            static_cast<std::uint32_t>(i) | ((26u - (packed >> kIndexBits)) << kIndexBits);
        const Real back[3] = {-r[0], -r[1], -r[2]};
        const Real4<Real> xj = x[j];
        const int others = counts[j];
        for (int b = 0; b < others; ++b) {
            const auto entry =
                static_cast<std::uint32_t>(indices[static_cast<std::int64_t>(b) * n + j]);
            if (entry == reverse) continue;
            Real rk[3];
            int sk;
            pair_of(entry, x, xj, steps, rk, sk);
            angle_virial(pji, t.pairs[sj * e + sk], t.angles[(sj * e + si) * e + sk], back, rk, w);
        }
    }
    for (int c = 0; c < 9; ++c) virials[static_cast<std::int64_t>(c) * n + i] = w[c];
}

template <class Real>
class Sw final : public Potential {
public:
    explicit Sw(const calculators::StillingerWeberPotential& p)
        : cutoff_(p.cutoff), elements_(p.elements) {
        const int e = p.elements;
        const auto whole = [](double v) {
            return v >= 0.0 && v <= 16.0 && v == std::floor(v) ? static_cast<int>(v) : -1;
        };
        std::vector<SwPair<Real>> pairs;
        std::vector<SwAngle<Real>> angles;
        std::vector<unsigned char> same;
        for (int a = 0; a < e; ++a) {
            for (int b = 0; b < e; ++b) {
                const auto& q = p.of(a, b, b);
                const auto& o = p.of(b, a, a);
                pairs.push_back({static_cast<Real>(q.cut), static_cast<Real>(q.cutsq),
                                 static_cast<Real>(q.sigma), static_cast<Real>(q.p),
                                 static_cast<Real>(q.q), static_cast<Real>(q.c1),
                                 static_cast<Real>(q.c2), static_cast<Real>(q.c3),
                                 static_cast<Real>(q.c4), static_cast<Real>(q.c5),
                                 static_cast<Real>(q.c6), static_cast<Real>(q.sigma_gamma),
                                 whole(q.p), whole(q.q)});
                same.push_back(q.cutsq == o.cutsq && q.cut == o.cut && q.sigma == o.sigma &&
                               q.p == o.p && q.q == o.q && q.c1 == o.c1 && q.c2 == o.c2 &&
                               q.c3 == o.c3 && q.c4 == o.c4 && q.c5 == o.c5 && q.c6 == o.c6 &&
                               q.sigma_gamma == o.sigma_gamma);
                for (int c = 0; c < e; ++c) {
                    const auto& jk = p.of(a, b, c);
                    const auto& kj = p.of(a, c, b);
                    const double l = jk.lambda_epsilon, m = kj.lambda_epsilon;
                    angles.push_back({static_cast<Real>(0.5 * (l + m)),
                                      static_cast<Real>(0.5 * (l * jk.costheta + m * kj.costheta)),
                                      static_cast<Real>(0.5 * (l * jk.costheta * jk.costheta +
                                                               m * kj.costheta * kj.costheta))});
                }
            }
        }
        pairs_.upload(pairs.data(), pairs.size());
        angles_.upload(angles.data(), angles.size());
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

    // each term whole with its centre, and the virials of the heat flux: of
    // each atom, that of the terms of its neighbors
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
        const auto size = static_cast<std::size_t>(n);
        if (virial || heat) a.virials.resize(9 * size);
        const Real4<Real>* x = l.local<Real>(a, box);
        const Images<Real> b = l.steps<Real>(box);
        const SwTables<Real> t{pairs_.data(), angles_.data(), same_.data(), elements_,
                               static_cast<Real>(cutoff_ * cutoff_)};
        indices_.resize(static_cast<std::size_t>(l.most) * size);
        counts_.resize(size);
        moments_.resize(3 * static_cast<std::size_t>(elements_) * size);
        sw_moments<Real><<<blocks(n), kBlock>>>(n, centers, x, b, l.indices.data(), l.counts.data(),
                                                t, indices_.data(), counts_.data(),
                                                moments_.data());
        MDAPY_LAUNCHED();
        const auto forces = [&](auto kernel, SwShares shares, double* f, double* e, double* w) {
            kernel<<<blocks(n), kBlock>>>(n, centers, x, b, indices_.data(), counts_.data(), t,
                                          moments_.data(), shares, f, e, w);
            MDAPY_LAUNCHED();
        };
        const bool totals = virial && !atomic;
        if (energy || totals) {
            forces(sw_forces<Real, true>, {true, atomic}, a.forces.data(),
                   energy ? a.energies.data() : nullptr, totals ? a.virials.data() : nullptr);
        } else {
            forces(sw_forces<Real, false>, {true, false}, a.forces.data(), nullptr, nullptr);
        }
        if (heat) {
            forces(sw_forces<Real, true>, {false, false}, nullptr, nullptr, a.virials.data());
        } else if (virial && atomic) {
            sw_virials<Real><<<blocks(n), kBlock>>>(n, x, b, indices_.data(), counts_.data(), t,
                                                    a.virials.data());
            MDAPY_LAUNCHED();
        }
        a.has_energies = energy;
        a.has_virials = virial || heat;
        a.has_atomic_virials = (virial && atomic) || heat;
    }

    double cutoff_;
    int elements_;
    Buffer<SwPair<Real>> pairs_;
    Buffer<SwAngle<Real>> angles_;
    Buffer<unsigned char> same_;
    Buffer<std::int32_t> indices_, counts_;  // the pairs within the cutoff
    Buffer<Real4<Real>> moments_;
};

}  // namespace

std::unique_ptr<Potential> make_stillinger_weber(
    const calculators::StillingerWeberPotential& potential, Precision precision) {
    if (precision == Precision::Mixed) {
        return std::make_unique<Sw<float>>(potential);
    }
    return std::make_unique<Sw<double>>(potential);
}

}  // namespace mdapy::cuda
