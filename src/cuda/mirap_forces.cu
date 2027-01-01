// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The derivatives by the vectors of the angular pairs and the forces of MIRAP
// on the device (cuda/mirap.cu).

#include <cstdint>
#include <type_traits>

#include "cuda/mirap_detail.cuh"

namespace mdapy::cuda {

namespace {

// The words of bits of an atom that MaskStream holds in shared memory.
constexpr int kMaskWords = 8;

// The pairs of the list of an atom whose bits are set in forced, in their
// order, as ListStream: the entry of each read two pairs ahead and the
// position of the neighbor one. Its first kMaskWords words of bits read at
// once into the thread's places in held (kMaskWords * kBlock words of the
// block's shared memory), so that the scan of the bits waits for no load;
// the words past them read as the scan reaches them.
struct MaskStream {
    const Lists& list;
    const std::uint32_t* forced;
    std::uint32_t* held;
    std::int64_t n, i;
    int words, word = 0;
    std::uint32_t bits = 0;
    int k1 = -1, k2 = -1;  // the places of the next pair and of the one after
    std::int32_t entry1 = 0, entry2 = 0;
    double4a x1{};

    __device__ MaskStream(const Lists& l, const std::uint32_t* f, std::uint32_t* block,
                          std::int64_t atoms, std::int64_t atom, int pairs)
        : list(l), forced(f), held(block + threadIdx.x), n(atoms), i(atom),
          words((pairs + 31) / 32) {
        std::uint32_t w[kMaskWords];
#pragma unroll
        for (int v = 0; v < kMaskWords; ++v) {
            w[v] = v < words ? forced[static_cast<std::int64_t>(v) * n + i] : 0u;
        }
#pragma unroll
        for (int v = 1; v < kMaskWords; ++v) held[v * kBlock] = w[v];
        bits = w[0];
        k1 = advance();
        if (k1 >= 0) {
            entry1 = list.indices[static_cast<std::int64_t>(k1) * n + i];
            x1 = list.x[ListStream::neighbor(entry1)];
        }
        k2 = advance();
        if (k2 >= 0) entry2 = list.indices[static_cast<std::int64_t>(k2) * n + i];
    }
    // The place of the next set bit, -1 past the last.
    __device__ int advance() {
        while (bits == 0) {
            if (++word >= words) return -1;
            bits = word < kMaskWords ? held[word * kBlock]
                                     : forced[static_cast<std::int64_t>(word) * n + i];
        }
        const int b = __ffs(static_cast<int>(bits)) - 1;
        bits &= bits - 1;
        return word * 32 + b;
    }
    // Whether a pair is left (its neighbor's position in x1).
    __device__ bool more() const { return k1 >= 0; }
    // The next pair (more): its place k, vector and neighbor j.
    template <class Real>
    __device__ void next(const double* steps, const double4a& xi, int& k, Real4<Real>& e,
                         std::int32_t& j) {
        k = k1;
        const std::int32_t entry = entry1;
        const double4a xj = x1;
        k1 = k2;
        entry1 = entry2;
        if (k1 >= 0) x1 = list.x[ListStream::neighbor(entry1)];
        k2 = advance();
        if (k2 >= 0) entry2 = list.indices[static_cast<std::int64_t>(k2) * n + i];
        j = ListStream::neighbor(entry);
        e = pair_vector<Real>(steps, xi, xj, entry);
    }
};

// The radial functions of a pair at length r under the cutoff rc and the
// takeover of the pair (the table, none null): the envelope chi, its slope, f
// and df; dq of the takeover.
template <class Real, int K>
__device__ __forceinline__ void radial_functions(const Real* takeover, int pair, Real r, Real rc,
                                                 Real irc, Real& dq, Real& chi, Real& slope,
                                                 Real* f, Real* df) {
    const Real re = effective(takeover, pair, r, dq);
    envelope(re, rc, irc, chi, slope);
    chebyshev_t<K, true>(re, rc, irc, f, df);
}

// A row of radj (rp numbers, 16-byte aligned) into a, in pieces of 16 bytes.
template <class Real, int P>
__device__ __forceinline__ void radj_row(const Real* row, int rp, Real (&a)[P]) {
    constexpr int per = 16 / static_cast<int>(sizeof(Real));
#pragma unroll
    for (int v = 0; v < P / per; ++v) {
        if (v * per < rp) {
            if constexpr (std::is_same_v<Real, float>) {
                const float4 q = __ldg(reinterpret_cast<const float4*>(row) + v);
                a[4 * v] = q.x;
                a[4 * v + 1] = q.y;
                a[4 * v + 2] = q.z;
                a[4 * v + 3] = q.w;
            } else {
                const double2 q = __ldg(reinterpret_cast<const double2*>(row) + v);
                a[2 * v] = q.x;
                a[2 * v + 1] = q.y;
            }
        } else {
#pragma unroll
            for (int u = 0; u < per; ++u) a[v * per + u] = 0;
        }
    }
}

// dE / dr of the radial terms of an atom from a pair: adjoint = dE / d (sum
// chi^2), dE / d (radial sums of the species of the neighbor).
template <class Real, int K>
__device__ __forceinline__ Real radial_slope(const Real* adjoint, int kr, Real dq, Real chi,
                                             Real slope, const Real* f, const Real* df) {
    Real de = Real(2) * adjoint[0] * chi * slope;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        if (k < kr) de += adjoint[1 + k] * (slope * f[k] + chi * df[k]);
    }
    return de * dq;
}

// The terms tij = dE_i / d r_ij of the angular pairs of each atom: through
// its angular sums from abar, its radial sums from radj and, with zbl, its
// half of the ZBL energy of the pair, that added to energies if any. kGroup lanes for
// each atom over its pairs, dE / d (angular sums, sum chi^2 of the angular
// pairs) of the atom in the shared memory, pitch apart. Their sum into fa,
// the sums of the lanes added in a fixed tree, and each tij into tb at the
// place of the reverse pair among the angular pairs of j (each place written
// once: the reverse has the same cutoff and its vector this one negated, so
// it is there), or into the sums of j (Run::pulls). Unrolled to degree L and K
// radial functions; PL plain; ST the coefficients staged in shared memory.
template <class Real, int L, int K, bool PL, bool ST>
__global__ void __launch_bounds__(kBlock, resident(sizeof(Real) == 4 && L == 4 && K <= 9 ? 4 : 1)) mirap_angular(
    Run<Real> r, Tables<Real> m, double* energies, int pitch, bool zbl) {
    constexpr int kY = (L + 1) * (L + 1);
    const bool uniform = uniform_of<PL>(m);
    const Real* takeover = takeover_of<PL>(m);
    extern __shared__ __align__(16) unsigned char shared[];
    const int group = static_cast<int>(threadIdx.x) / kGroup;
    const int lane = static_cast<int>(threadIdx.x) % kGroup;
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * (kBlock / kGroup) + group;
    const std::int64_t n = r.n;
    const Program<Real>& p = m.p;
    const int size = p.angular_size;
    Real* xb = reinterpret_cast<Real*>(shared) + group * pitch;
    {
        // the padded rows of the atoms of the block (Tables::xb_dest), the
        // entries of neighboring atoms together (a piece of 32 bytes for each
        // entry in float), then the zeros of the pads
        constexpr int kAtoms = kBlock / kGroup;
        const std::int64_t i0 = static_cast<std::int64_t>(blockIdx.x) * kAtoms;
        Real* rows = reinterpret_cast<Real*>(shared);
        for (int t = static_cast<int>(threadIdx.x); t < kAtoms * (size + 1); t += kBlock) {
            const int k = t / kAtoms, a = t % kAtoms;
            if (i0 + a < r.m) {
                rows[a * pitch + __ldg(m.xb_dest + k)] = r.abar[k * r.m + i0 + a];
            }
        }
        for (int t = static_cast<int>(threadIdx.x); t < kAtoms * m.xb_pads; t += kBlock) {
            rows[(t % kAtoms) * pitch + __ldg(m.xb_pad + t / kAtoms)] = Real(0);
        }
    }
    // (the barrier below for both stages)
    const Real* cang = angular_coefficients<ST, false>(
        m, shared + stage_offset(static_cast<std::size_t>(kBlock / kGroup) * pitch * sizeof(Real)));
    MDAPY_SYNC_BLOCK();
    // every lane takes part in the sums of the lanes; past m with no pairs
    const bool here = i < r.m;
    const int ti = here ? r.species[i] : 0, types = m.types, kr = m.basis;
    const int wa = p.widths[1], l_max = p.l_max;
    const int na = here ? r.na[i] : 0, nq = na < r.cap ? na : r.cap;
    const int rp = radj_pitch(kr);
    constexpr int P = radj_pitch(K);
    const Real* radj = r.radj + (here ? i : 0) * types * rp;
    const Real dab = xb[m.xb_size];
    double own[3] = {0.0, 0.0, 0.0}, repulsion = 0.0;
    // the vector of each pair read one pair of the lane ahead
    Real4<Real> ahead{};
    if (lane < nq) ahead = r.angular[lane * n + i];
    for (int q = lane; q < nq; q += kGroup) {
        // the place of the reverse, its loads ahead of the work of the pair
        const std::int32_t place = __ldg(r.rj + q * n + i);
        const std::int32_t j = place % static_cast<std::int32_t>(n);
        const int back = r.where != nullptr ? __ldg(r.where + place) : -1;
        const Real4<Real> e = ahead;
        {
            // (the last pair again past the end: no condition on the load)
            const int next = q + kGroup < nq ? q + kGroup : q;
            ahead = r.angular[next * n + i];
        }
        const int tj = static_cast<int>(e.w), pair = ti * types + tj;
        const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
        const Real rca = angular_cutoff(m, pair, uniform);
        const Real inverse = Real(1) / length, irca = angular_inverse(m, pair, uniform);
        const Real u[3] = {e.x * inverse, e.y * inverse, e.z * inverse};
        Real dq, chi, slope, f[K], df[K];
        const Real re = effective(takeover, pair, length, dq);
        envelope(re, rca, irca, chi, slope);
        chebyshev_t<K, true>(re, rca, irca, f, df);
        // b = sum_c xb amp, sd = sum_c xb damp of each harmonic
        Real b[kY], sd[kY];
#pragma unroll
        for (int y = 0; y < kY; ++y) b[y] = sd[y] = 0;
        // the channels a piece of 16 bytes at a time, padded with zeros past wa
        // (every row of the table read, those past the basis zeros)
        constexpr int kQ = quad_of<Real>();
        const Real* coef = cang + pair * m.cang_stride;
        for (int c0 = 0; c0 < wa; c0 += kQ) {
            Real s[kQ], ds[kQ];
#pragma unroll
            for (int u = 0; u < kQ; ++u) s[u] = ds[u] = 0;
#pragma unroll
            for (int k = 0; k < K; ++k) {
                Real cq[kQ];
                load_channels(coef + k * m.cang_pitch + c0, cq);
#pragma unroll
                for (int u = 0; u < kQ; ++u) {
                    s[u] += f[k] * cq[u];
                    ds[u] += df[k] * cq[u];
                }
            }
            Real amp[kQ], damp[kQ];
#pragma unroll
            for (int u = 0; u < kQ; ++u) {
                amp[u] = chi * s[u];
                damp[u] = slope * s[u] + chi * ds[u];
            }
            // a piece of each row of the degrees with channels here (zeros
            // past the channels of the degree)
#pragma unroll
            for (int l = 1; l <= L; ++l) {
                const int xw = m.xb_width[l];
                if (l > l_max || c0 >= xw) continue;
#pragma unroll
                for (int mm = 0; mm < 2 * l + 1; ++mm) {
                    Real x[kQ];
                    load_channels(xb + m.xb_offset[l] + mm * xw + c0, x);
#pragma unroll
                    for (int u = 0; u < kQ; ++u) {
                        b[l * l + mm] += x[u] * amp[u];
                        sd[l * l + mm] += x[u] * damp[u];
                    }
                }
            }
        }
        Real gu[3] = {0, 0, 0}, along = 0;
        // (b and sd of degree 0 are zero)
        harmonics_t<L, true>(u[0], u[1], u[2], [&](int y, Real value, Real dx, Real dy, Real dz) {
            if (y == 0) return;
            gu[0] += b[y] * dx;
            gu[1] += b[y] * dy;
            gu[2] += b[y] * dz;
            along += sd[y] * value;
        });
        const Real ud = gu[0] * u[0] + gu[1] * u[1] + gu[2] * u[2];
        along = (along + dab * Real(2) * chi * slope) * dq;
        // the radial term of the pair, the functions again where the radial
        // cutoff is another, and the ZBL half
        const Real rc = radial_cutoff(m, pair, uniform);
        if (length < rc) {
            Real a[P];
            radj_row(radj + tj * rp, rp, a);
            if (rc != rca) {
                radial_functions<Real, K>(takeover, pair, length, rc,
                                          radial_inverse(m, pair, uniform), dq, chi, slope, f, df);
            }
            along += radial_slope<Real, K>(a, kr, dq, chi, slope, f, df);
        }
        if (zbl) along += zbl_half(m, pair, length, rca, &repulsion);
        Real4<Real> t;
        t.x = (gu[0] - ud * u[0]) * inverse + along * u[0];
        t.y = (gu[1] - ud * u[1]) * inverse + along * u[1];
        t.z = (gu[2] - ud * u[2]) * inverse + along * u[2];
        t.w = 0;
        own[0] += static_cast<double>(t.x);
        own[1] += static_cast<double>(t.y);
        own[2] += static_cast<double>(t.z);
        if (r.pulls != nullptr) {
            pull<Real>(r, j, t);
            if (r.keep) r.tb[q * n + i] = t;
            continue;
        }
        if (back >= 0) r.tb[static_cast<std::int64_t>(back) * n + j] = t;
        // a ghost has no terms of its own (Run::m): zeros at the place it leaves
        if (j >= r.m) r.tb[q * n + i] = Real4<Real>{};
    }
#pragma unroll
    for (int offset = kGroup / 2; offset > 0; offset /= 2) {
#pragma unroll
        for (int a = 0; a < 3; ++a) own[a] += MDAPY_SHUFFLE_DOWN(own[a], offset);
        if (zbl) repulsion += MDAPY_SHUFFLE_DOWN(repulsion, offset);
    }
    if (here && lane == 0) {
        for (int a = 0; a < 3; ++a) r.fa[a * n + i] = own[a];
        if (zbl && energies != nullptr) energies[i] += repulsion;
    }
}

// The force of each atom over the pairs of its list, F_i = sum_j tij - tji,
// tij = dE_i / d r_ij: those of its angular pairs from mirap_angular (the sum
// of i's own in fa, tji in tb), those of the message layers from
// mirap_message_pairs (fm, tmb) and, over the pairs set in forced, the radial
// terms of both ends past the angular cutoff (the rows of radj of i and of
// j); with V its virial sum_j r_ij (x) tji. With the sums of tji of each atom
// (Run::pulls) these for tb and tmb, and the virials of the pairs -sum_j r_ij
// (x) tij, whose sum over the atoms alone is the same. Without row (-1) the forces; with
// row, a centroid pass: radial and angular terms only, the force taken from
// that row of the virials. Unrolled to K radial functions; M with message
// layers; PL plain.
template <class Real, int K, bool M, bool V, bool PL>
__global__ void __launch_bounds__(kBlock) mirap_forces(Run<Real> r, Tables<Real> m, Lists list,
                                                       double* forces, double* virials, int row) {
    __shared__ double steps[81];
    __shared__ std::uint32_t held[kMaskWords * kBlock];  // MaskStream's
    fill_steps(list.images, steps);
    const std::int64_t i = atom_index();
    if (i >= r.n) return;
    const std::int64_t n = r.n;
    const bool uniform = uniform_of<PL>(m);
    const Real* takeover = takeover_of<PL>(m);
    const double4a xi = list.x[i];
    const int ti = static_cast<int>(xi.w), types = m.types, kr = m.basis;
    const int count = list.counts[i], rp = radj_pitch(kr);
    constexpr int P = radj_pitch(K);
    const Real* own = r.radj + i * types * rp;
    double force[3] = {0.0, 0.0, 0.0};
    [[maybe_unused]] double w[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    MaskStream stream(list, r.forced, held, n, i, count);
    int k;
    Real4<Real> e;
    std::int32_t j;
    while (stream.more()) {
        // i's row for the species of j (in the position of j, read a pair
        // ahead): its loads ahead of those of the stream
        const int tj = static_cast<int>(stream.x1.w), pair = ti * types + tj;
        const int back = tj * types + ti;
        Real a[P];
        radj_row(own + tj * rp, rp, a);
        stream.next<Real>(steps, xi, k, e, j);
        const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
        const Real rc = radial_cutoff(m, pair, uniform);
        const Real irc = radial_inverse(m, pair, uniform);
        Real dq, chi, slope, f[K], df[K];
        radial_functions<Real, K>(takeover, pair, length, rc, irc, dq, chi, slope, f, df);
        // dE_i / d|r_ij|, dE_j / d|r_ij|
        const Real mine = radial_slope<Real, K>(a, kr, dq, chi, slope, f, df);
        if (!PL && !m.mirror) {
            radial_functions<Real, K>(takeover, back, length, rc, irc, dq, chi, slope, f, df);
        }
        radj_row(r.radj + (static_cast<std::int64_t>(j) * types + ti) * rp, rp, a);
        const Real theirs = radial_slope<Real, K>(a, kr, dq, chi, slope, f, df);
        const Real inverse = Real(1) / length;
        const Real u[3] = {e.x * inverse, e.y * inverse, e.z * inverse};
        Real tij[3], tji[3];
        for (int a = 0; a < 3; ++a) {
            tij[a] = mine * u[a];
            tji[a] = -theirs * u[a];
        }
        for (int a = 0; a < 3; ++a) {
            force[a] += static_cast<double>(tij[a]) - static_cast<double>(tji[a]);
        }
        if constexpr (V) {
            const Real v[3] = {e.x, e.y, e.z};
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    w[3 * a + b] += static_cast<double>(v[a]) * static_cast<double>(tji[b]);
                }
            }
        }
    }
    // the angular pairs: i's own terms summed, tji at the places of the pairs
    const bool pulled = r.pulls != nullptr;
    const int na = pulled && !V ? 0 : r.na[i], nq = na < r.cap ? na : r.cap;
    const Real side = pulled ? Real(-1) : Real(1);
    for (int a = 0; a < 3; ++a) {
        force[a] += r.fa[a * n + i];
        if (pulled) force[a] -= static_cast<double>(static_cast<long long>(r.pulls[3 * i + a])) * kPullUnit;
    }
    for (int q = 0; q < nq; ++q) {
        const std::int64_t at = static_cast<std::int64_t>(q) * n + i;
        const Real4<Real> t = r.tb[at];
        const Real tji[3] = {side * t.x, side * t.y, side * t.z};
        if (!pulled) {
            for (int a = 0; a < 3; ++a) force[a] -= static_cast<double>(tji[a]);
        }
        if constexpr (V) {
            const Real4<Real> e = r.angular[at];
            const Real v[3] = {e.x, e.y, e.z};
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    w[3 * a + b] += static_cast<double>(v[a]) * static_cast<double>(tji[b]);
                }
            }
        }
    }
    // the pairs of the message layers, as the angular ones
    if (M && row < 0) {
        const int nm = pulled && !V ? 0 : r.nm[i], nq = nm < r.capm ? nm : r.capm;
        for (int a = 0; a < 3; ++a) force[a] += r.fm[a * n + i];
        for (int q = 0; q < nq; ++q) {
            const std::int64_t at = static_cast<std::int64_t>(q) * n + i;
            const Real4<Real> t = r.tmb[at];
            const Real tji[3] = {side * t.x, side * t.y, side * t.z};
            if (!pulled) {
                for (int a = 0; a < 3; ++a) force[a] -= static_cast<double>(tji[a]);
            }
            if constexpr (V) {
                const Real4<Real> e = r.mpairs[at];
                const Real v[3] = {e.x, e.y, e.z};
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        w[3 * a + b] += static_cast<double>(v[a]) * static_cast<double>(tji[b]);
                    }
                }
            }
        }
    }
    if (row >= 0) {
        for (int b = 0; b < 3; ++b) virials[(3 * row + b) * n + i] -= force[b];
        return;
    }
    for (int a = 0; a < 3; ++a) forces[3 * i + a] = force[a];
    if constexpr (V) {
        for (int k = 0; k < 9; ++k) virials[k * n + i] = w[k];
    }
}

}  // namespace

namespace mirap_detail {

template <class Real>
void launch_forces(const Run<Real>& r, const Tables<Real>& t, const Lists& list, double* forces,
                   double* virials, double* energies, int row, int l_max, int basis_size) {
    const unsigned g = blocks(r.n);
    constexpr int kAtoms = kBlock / kGroup;
    const int pitch = t.xb_pitch;  // (the padded rows, Tables::xb_dest)
    const auto groups = static_cast<unsigned>((r.m + kAtoms - 1) / kAtoms);
    const std::size_t shared =
        stage_offset(static_cast<std::size_t>(kAtoms) * pitch * sizeof(Real)) + staged_bytes(t);
    const bool zbl = t.zbl != nullptr && row < 0;
    with_pair_bounds(plain_tables(t), l_max, basis_size, [&](auto degree, auto basis, auto plain) {
        constexpr int L = decltype(degree)::value, K = decltype(basis)::value;
        constexpr bool PL = decltype(plain)::value;
        const auto launch = [&](auto kernel) {
            kernel<<<groups, kBlock, shared>>>(r, t, energies, pitch, zbl);
        };
        if (t.cang_staged) launch(mirap_angular<Real, L, K, PL, true>);
        if (!t.cang_staged) launch(mirap_angular<Real, L, K, PL, false>);
        MDAPY_LAUNCHED();
    });
    const bool messages = r.nm != nullptr, vectors = virials != nullptr && row < 0;
    // the degree is not the forces' (one kernel for each K and PL)
    with_pair_bounds(plain_tables(t), l_max, basis_size, [&](auto, auto basis, auto plain) {
        constexpr int K = decltype(basis)::value;
        constexpr bool PL = decltype(plain)::value;
        const auto launch = [&](auto kernel) {
            kernel<<<g, kBlock>>>(r, t, list, forces, virials, row);
        };
        if (messages && vectors) launch(mirap_forces<Real, K, true, true, PL>);
        if (messages && !vectors) launch(mirap_forces<Real, K, true, false, PL>);
        if (!messages && vectors) launch(mirap_forces<Real, K, false, true, PL>);
        if (!messages && !vectors) launch(mirap_forces<Real, K, false, false, PL>);
        MDAPY_LAUNCHED();
    });
}

template void launch_forces<float>(const Run<float>&, const Tables<float>&, const Lists&, double*,
                              double*, double*, int, int, int);
template void launch_forces<double>(const Run<double>&, const Tables<double>&, const Lists&,
                              double*, double*, double*, int, int, int);

}  // namespace mirap_detail

}  // namespace mdapy::cuda
