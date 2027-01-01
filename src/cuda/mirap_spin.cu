// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The magnetic moments of a MIRAP model on the device (cuda/mirap.cu), of a
// model (calculators/mirap.h, MirapSpin), in
// kernels of their own beside those of the geometry, which do not know them:
//   pack: each atom its pairs within the cutoffs of the moments, and the place
//     of the reverse of each among the pairs of the neighbor;
//   sums: a group of lanes for each atom, its sums over them;
//   readout: its features, into their columns of the input of the fitting net,
//     and back from dE / d input the derivatives by its sums, by the
//     normalized geometric moments (added to abar and radj) and by its moment;
//   pairs: a group of lanes for each atom, the derivatives of its energy by
//     the vectors of its pairs, or by the moments of its neighbors, each at
//     the place of the reverse;
//   gather: each atom its force and virial, or its field.
// The fields alone, with the atoms where they were, need none of the kernels
// of the geometry.

#include <cstdint>
#include <type_traits>

#include "cuda/mirap_detail.cuh"

namespace mdapy::cuda {

namespace {

// The cutoff of the pairs of the moments between two species.
template <class Real>
__device__ __forceinline__ Real spin_reach(const Magnetic<Real>& s, int pair) {
    const Real a = s.cuts[4 * pair], b = s.cuts[4 * pair + 2];
    return a > b ? a : b;
}

// The most pairs of any atom within the cutoffs of the moments and margin.
template <class Real>
__global__ void mirap_spin_count(std::int64_t n, Magnetic<Real> s, int types, Lists list,
                                 Real margin, int* most) {
    __shared__ double steps[81];
    fill_steps(list.images, steps);
    const std::int64_t i = atom_index();
    if (i >= n) return;
    const double4a xi = list.x[i];
    const int ti = static_cast<int>(xi.w), count = list.counts[i];
    int found = 0;
    for (int k = 0; k < count; ++k) {
        std::int32_t j;
        const Real4<Real> e =
            list_pair<Real>(list, steps, xi, list.indices[static_cast<std::int64_t>(k) * n + i], j);
        const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
        if (length < spin_reach(s, ti * types + static_cast<int>(e.w)) + margin) ++found;
    }
    if (found > *reinterpret_cast<volatile int*>(most)) atomicMax(most, found);
}

// The pairs of each atom within the cutoffs of the moments, up to cap; the
// place in where of the reverse of each into back, for mirap_spin_link. An
// atom of more pairs records its count in over.
template <class Real>
__global__ void mirap_spin_pack(std::int64_t n, Magnetic<Real> s, int types, Lists list,
                                int* over) {
    __shared__ double steps[81];
    fill_steps(list.images, steps);
    const std::int64_t i = atom_index();
    if (i >= n) return;
    const double4a xi = list.x[i];
    const int ti = static_cast<int>(xi.w), count = list.counts[i];
    int found = 0;
    ListStream stream(list, n, i, count);
    for (int q = 0; q < count; ++q) {
        std::int32_t j;
        const Real4<Real> e = stream.pair<Real>(q, steps, xi, j);
        const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
        std::int16_t place = -1;
        if (length < spin_reach(s, ti * types + static_cast<int>(e.w))) {
            if (found < s.cap) {
                const std::int64_t at = static_cast<std::int64_t>(found) * n + i;
                s.pairs[at] = e;
                s.neighbor[at] = j;
                s.back[at] = static_cast<std::int32_t>(stream.back * n + j);
                place = static_cast<std::int16_t>(found);
            }
            ++found;
        }
        s.where[static_cast<std::int64_t>(q) * n + i] = place;
    }
    s.count[i] = found < s.cap ? found : s.cap;
    if (found > s.cap) atomicMax(over, found);
}

// The places in where of the reverses to those in t.
template <class Real>
__global__ void mirap_spin_link(std::int64_t n, Magnetic<Real> s) {
    const std::int64_t i = atom_index();
    if (i >= n) return;
    for (int q = 0; q < s.count[i]; ++q) {
        const std::int64_t at = static_cast<std::int64_t>(q) * n + i;
        const int place = s.where[s.back[at]];
        s.back[at] =
            place < 0 ? -1 : static_cast<std::int32_t>(static_cast<std::int64_t>(place) * n +
                                                       s.neighbor[at]);
    }
}

// The moments as vectors in Real.
template <class Real>
__global__ void mirap_moments(std::int64_t n, const double* directions, const double* sizes,
                              Real4<Real>* moments) {
    const std::int64_t i = atom_index();
    if (i >= n) return;
    Real4<Real> m;
    m.x = static_cast<Real>(directions[3 * i] * sizes[i]);
    m.y = static_cast<Real>(directions[3 * i + 1] * sizes[i]);
    m.z = static_cast<Real>(directions[3 * i + 2] * sizes[i]);
    m.w = 0;
    moments[i] = m;
}

// The amplitudes chi sum_k C_kc f_k of C channels of a pair, and with D their
// slopes.
template <int K, int C, bool D, class Real>
__device__ __forceinline__ void spin_amplitudes(const Real* coef, Real r, const Real* cut,
                                                Real (&amp)[C], Real (&damp)[C]) {
    Real chi, slope, f[K], df[K];
    envelope(r, cut[0], cut[1], chi, slope);
    chebyshev_t<K, D>(r, cut[0], cut[1], f, df);
    Real s[C], ds[C];
#pragma unroll
    for (int c = 0; c < C; ++c) s[c] = ds[c] = 0;
#pragma unroll
    for (int k = 0; k < K; ++k) {
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const Real w = __ldg(coef + k * C + c);
            s[c] += f[k] * w;
            if constexpr (D) ds[c] += df[k] * w;
        }
    }
#pragma unroll
    for (int c = 0; c < C; ++c) {
        amp[c] = chi * s[c];
        damp[c] = D ? slope * s[c] + chi * ds[c] : Real(0);
    }
}

// The products m^a m^b: xx yy zz yz xz xy.
template <class Real>
__device__ __forceinline__ void spin_squares(const Real* m, Real* q) {
    q[0] = m[0] * m[0];
    q[1] = m[1] * m[1];
    q[2] = m[2] * m[2];
    q[3] = m[1] * m[2];
    q[4] = m[0] * m[2];
    q[5] = m[0] * m[1];
}

// The sums of the moments of the neighbors of each atom, kGroup lanes for
// each over its pairs, theirs added in a fixed tree.
template <class Real, class S, int K>
__global__ void __launch_bounds__(kBlock) mirap_spin_sums(Run<Real> r, Tables<Real> m,
                                                          Magnetic<Real> s) {
    const int group = static_cast<int>(threadIdx.x) / kGroup;
    const int lane = static_cast<int>(threadIdx.x) % kGroup;
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * (kBlock / kGroup) + group;
    const std::int64_t n = r.n;
    const bool here = i < n;
    const int ti = here ? r.species[i] : 0, count = here ? s.count[i] : 0;
    Real sum[S::kRow];
#pragma unroll
    for (int k = 0; k < S::kRow; ++k) sum[k] = 0;
    for (int q = lane; q < count; q += kGroup) {
        const std::int64_t at = static_cast<std::int64_t>(q) * n + i;
        const Real4<Real> e = s.pairs[at], mj = s.moments[s.neighbor[at]];
        const Real v[3] = {mj.x, mj.y, mj.z};
        const int pair = ti * m.types + static_cast<int>(e.w);
        const Real* cut = s.cuts + 4 * pair;
        const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
        Real dq;
        const Real re = effective(m.takeover, pair, length, dq);
        if (re < cut[0]) {
            Real amp[S::kChannels], none[S::kChannels], mm[6];
            spin_amplitudes<K, S::kChannels, false>(s.radial + pair * K * S::kChannels, re, cut,
                                                    amp, none);
#pragma unroll
            for (int c = 0; c < S::kW0; ++c) {
#pragma unroll
                for (int a = 0; a < 3; ++a) sum[3 * c + a] += amp[c] * v[a];
            }
            spin_squares(v, mm);
#pragma unroll
            for (int c = 0; c < S::kQ; ++c) {
#pragma unroll
                for (int k = 0; k < 6; ++k) sum[S::tensor(c) + k] += amp[S::kW0 + c] * mm[k];
            }
        }
        if (re < cut[2]) {
            Real amp[S::kW], none[S::kW];
            spin_amplitudes<K, S::kW, false>(s.angular + pair * K * S::kW, re, cut + 2, amp, none);
            Real am[S::kW][3];
#pragma unroll
            for (int c = 0; c < S::kW; ++c) {
#pragma unroll
                for (int a = 0; a < 3; ++a) am[c][a] = amp[c] * v[a];
            }
            const Real inverse = Real(1) / length;
            harmonics_t<S::kL, false>(e.x * inverse, e.y * inverse, e.z * inverse,
                                      [&](int y, Real value, Real, Real, Real) {
                                          if (y == 0) return;
#pragma unroll
                                          for (int c = 0; c < S::kW; ++c) {
#pragma unroll
                                              for (int a = 0; a < 3; ++a) {
                                                  sum[S::angular(y, c) + a] += value * am[c][a];
                                              }
                                          }
                                      });
        }
    }
#pragma unroll
    for (int k = 0; k < S::kRow; ++k) {
#pragma unroll
        for (int offset = kGroup / 2; offset > 0; offset /= 2) {
            sum[k] += MDAPY_SHUFFLE_DOWN(sum[k], offset);
        }
        if (here && lane == 0) s.sums[k * n + i] = sum[k];
    }
}

// sqrt(2) off the diagonal of a symmetric matrix of products, 1 on it.
template <class Real>
__device__ __forceinline__ Real spin_weight(int c, int d) {
    return c == d ? Real(1) : Real(1.4142135623730951);
}

// The scaled features of the moments of each atom into their columns of the
// input.
template <class Real, class S>
__global__ void mirap_spin_readout(Run<Real> r, Tables<Real> m, Magnetic<Real> s) {
    const std::int64_t i = atom_index();
    if (i >= r.n) return;
    const Program<Real>& p = m.p;
    const Column<Real> raw = column(r.raw, r.n, i), sums = column(s.sums, r.n, i);
    const Column<Real> input = column(r.input, r.pitch, i) + s.first;
    const Real is0 = Real(1) / sqrt(raw[p.angular_size] + Real(0.25));
    const Real isa = Real(1) / sqrt(raw[p.angular_size + 1] + Real(0.25));
    const Real4<Real> mi = s.moments[i];
    const Real v[3] = {mi.x, mi.y, mi.z};
    int f = 0;
    const auto emit = [&](Real value) {
        input[f] = (value - m.q_mean[s.first + f]) * m.q_inv_std[s.first + f];
        ++f;
    };
    const Real m2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    emit(m2);
    emit(m2 * m2);
    {
        const int w0 = s.widths[0];
        Real b[S::kW0][3];
#pragma unroll
        for (int c = 0; c < S::kW0; ++c) {
#pragma unroll
            for (int a = 0; a < 3; ++a) b[c][a] = sums[3 * c + a] * is0;
            if (c < w0) emit(v[0] * b[c][0] + v[1] * b[c][1] + v[2] * b[c][2]);
        }
#pragma unroll
        for (int c = 0; c < S::kW0; ++c) {
#pragma unroll
            for (int d = c; d < S::kW0; ++d) {
                if (d < w0) {
                    emit(spin_weight<Real>(c, d) *
                         (b[c][0] * b[d][0] + b[c][1] * b[d][1] + b[c][2] * b[d][2]));
                }
            }
        }
    }
    {
        Real along[S::kQ], mm[6];
        spin_squares(v, mm);
#pragma unroll
        for (int c = 0; c < S::kQ; ++c) {
            Real q[6];
#pragma unroll
            for (int k = 0; k < 6; ++k) q[k] = sums[S::tensor(c) + k] * is0;
            along[c] = q[0] * mm[0] + q[1] * mm[1] + q[2] * mm[2] +
                       Real(2) * (q[3] * mm[3] + q[4] * mm[4] + q[5] * mm[5]);
            if (c < s.quadrupole) emit(q[0] + q[1] + q[2]);
        }
#pragma unroll
        for (int c = 0; c < S::kQ; ++c) {
            if (c < s.quadrupole) emit(along[c]);
        }
    }
#pragma unroll
    for (int l = 1; l <= S::kL; ++l) {
        if (l > s.l_max) break;
        const int orders = 2 * l + 1, w = s.widths[l], wa = p.widths[l], xo = p.angular_offset[l];
        Real x[S::kW][2 * S::kL + 1][3], b[S::kW][2 * S::kL + 1];
#pragma unroll
        for (int c = 0; c < S::kW; ++c) {
#pragma unroll
            for (int k = 0; k < orders; ++k) {
#pragma unroll
                for (int a = 0; a < 3; ++a) x[c][k][a] = sums[S::angular(l * l + k, c) + a] * isa;
                b[c][k] = x[c][k][0] * v[0] + x[c][k][1] * v[1] + x[c][k][2] * v[2];
            }
        }
#pragma unroll
        for (int c = 0; c < S::kW; ++c) {
#pragma unroll
            for (int d = c; d < S::kW; ++d) {
                Real t = 0;
#pragma unroll
                for (int k = 0; k < orders; ++k) {
                    t += x[c][k][0] * x[d][k][0] + x[c][k][1] * x[d][k][1] + x[c][k][2] * x[d][k][2];
                }
                if (d < w) emit(spin_weight<Real>(c, d) * t);
            }
        }
#pragma unroll
        for (int c = 0; c < S::kW; ++c) {
#pragma unroll
            for (int d = c; d < S::kW; ++d) {
                Real t = 0;
#pragma unroll
                for (int k = 0; k < orders; ++k) t += b[c][k] * b[d][k];
                if (d < w) emit(spin_weight<Real>(c, d) * t);
            }
        }
        for (int c = 0; c < w; ++c) {
            for (int d = 0; d < s.geometric[l]; ++d) {
                Real t = 0;
#pragma unroll
                for (int k = 0; k < orders; ++k) t += b[c][k] * raw[xo + k * wa + d];
                emit(t * isa);
            }
        }
    }
}

// From bar = dE / d (scaled descriptor), the columns of the moments: the
// derivatives by the sums of each atom into s.bar and the part of dE / dm
// through its own moment into s.own; with geometry those through the
// normalized geometric moments and the normalizers, added to abar and to the
// rows of radj that mirap_readout_backward left.
template <class Real, class S>
__global__ void mirap_spin_readout_backward(Run<Real> r, Tables<Real> m, Magnetic<Real> s,
                                            const Real* bar_of, bool geometry) {
    const std::int64_t i = atom_index();
    if (i >= r.n) return;
    const std::int64_t n = r.n;
    const Program<Real>& p = m.p;
    const Column<Real> raw = column(r.raw, n, i), sums = column(s.sums, n, i);
    const Column<Real> out = column(s.bar, n, i), abar = column(r.abar, n, i);
    const Real* bar = bar_of + s.first * r.pitch + i;
    const Real is0 = Real(1) / sqrt(raw[p.angular_size] + Real(0.25));
    const Real isa = Real(1) / sqrt(raw[p.angular_size + 1] + Real(0.25));
    const Real4<Real> mi = s.moments[i];
    const Real v[3] = {mi.x, mi.y, mi.z};
    int f = 0;
    const auto take = [&]() {
        const Real value = bar[f * r.pitch] * m.q_inv_std[s.first + f];
        ++f;
        return value;
    };
    const Real m2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    Real mb[3];
    {
        const Real f0 = take(), f1 = take();
        const Real own = Real(2) * f0 + Real(4) * m2 * f1;
#pragma unroll
        for (int a = 0; a < 3; ++a) mb[a] = own * v[a];
    }
    // sum of (dE / d normalized sums) . (the sums), of each normalizer
    Real t0 = 0, ta = 0;
    {
        const int w0 = s.widths[0];
        Real x[S::kW0][3], xb[S::kW0][3];
#pragma unroll
        for (int c = 0; c < S::kW0; ++c) {
            const Real g = c < w0 ? take() : Real(0);
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                x[c][a] = sums[3 * c + a] * is0;
                xb[c][a] = g * v[a];
                mb[a] += g * x[c][a];
            }
        }
#pragma unroll
        for (int c = 0; c < S::kW0; ++c) {
#pragma unroll
            for (int d = c; d < S::kW0; ++d) {
                const Real g = d < w0 ? spin_weight<Real>(c, d) * take() : Real(0);
#pragma unroll
                for (int a = 0; a < 3; ++a) {
                    xb[c][a] += g * x[d][a];
                    xb[d][a] += g * x[c][a];
                }
            }
        }
#pragma unroll
        for (int c = 0; c < S::kW0; ++c) {
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                t0 += xb[c][a] * x[c][a];
                out[3 * c + a] = xb[c][a] * is0;
            }
        }
    }
    {
        Real trace[S::kQ], mm[6];
        spin_squares(v, mm);
#pragma unroll
        for (int c = 0; c < S::kQ; ++c) trace[c] = c < s.quadrupole ? take() : Real(0);
#pragma unroll
        for (int c = 0; c < S::kQ; ++c) {
            const Real along = c < s.quadrupole ? take() : Real(0);
            Real q[6];
#pragma unroll
            for (int k = 0; k < 6; ++k) q[k] = sums[S::tensor(c) + k] * is0;
            mb[0] += Real(2) * along * (q[0] * v[0] + q[5] * v[1] + q[4] * v[2]);
            mb[1] += Real(2) * along * (q[5] * v[0] + q[1] * v[1] + q[3] * v[2]);
            mb[2] += Real(2) * along * (q[4] * v[0] + q[3] * v[1] + q[2] * v[2]);
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                const Real qb = k < 3 ? trace[c] + along * mm[k] : Real(2) * along * mm[k];
                t0 += qb * q[k];
                out[S::tensor(c) + k] = qb * is0;
            }
        }
    }
#pragma unroll
    for (int l = 1; l <= S::kL; ++l) {
        const int orders = 2 * l + 1;
        if (l > s.l_max) {
            for (int k = S::angular(l * l, 0); k < S::kRow; ++k) out[k] = 0;
            break;
        }
        const int w = s.widths[l], wa = p.widths[l], xo = p.angular_offset[l];
        Real x[S::kW][2 * S::kL + 1][3], xb[S::kW][2 * S::kL + 1][3];
        Real b[S::kW][2 * S::kL + 1], bb[S::kW][2 * S::kL + 1];
#pragma unroll
        for (int c = 0; c < S::kW; ++c) {
#pragma unroll
            for (int k = 0; k < orders; ++k) {
#pragma unroll
                for (int a = 0; a < 3; ++a) {
                    x[c][k][a] = sums[S::angular(l * l + k, c) + a] * isa;
                    xb[c][k][a] = 0;
                }
                b[c][k] = x[c][k][0] * v[0] + x[c][k][1] * v[1] + x[c][k][2] * v[2];
                bb[c][k] = 0;
            }
        }
#pragma unroll
        for (int c = 0; c < S::kW; ++c) {
#pragma unroll
            for (int d = c; d < S::kW; ++d) {
                const Real g = d < w ? spin_weight<Real>(c, d) * take() : Real(0);
#pragma unroll
                for (int k = 0; k < orders; ++k) {
#pragma unroll
                    for (int a = 0; a < 3; ++a) {
                        xb[c][k][a] += g * x[d][k][a];
                        xb[d][k][a] += g * x[c][k][a];
                    }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < S::kW; ++c) {
#pragma unroll
            for (int d = c; d < S::kW; ++d) {
                const Real g = d < w ? spin_weight<Real>(c, d) * take() : Real(0);
#pragma unroll
                for (int k = 0; k < orders; ++k) {
                    bb[c][k] += g * b[d][k];
                    bb[d][k] += g * b[c][k];
                }
            }
        }
        // the products with the geometric moments, whose derivatives a warp
        // of rows holds until the last of them
        const int wg = s.geometric[l];
        Real ab[S::kG][2 * S::kL + 1];
#pragma unroll
        for (int d = 0; d < S::kG; ++d) {
#pragma unroll
            for (int k = 0; k < orders; ++k) ab[d][k] = 0;
        }
#pragma unroll
        for (int c = 0; c < S::kW; ++c) {
#pragma unroll
            for (int d = 0; d < S::kG; ++d) {
                if (c >= w || d >= wg) continue;
                const Real g = take();
#pragma unroll
                for (int k = 0; k < orders; ++k) {
                    bb[c][k] += g * raw[xo + k * wa + d] * isa;
                    ab[d][k] += g * b[c][k];
                }
            }
        }
        if (geometry) {
#pragma unroll
            for (int d = 0; d < S::kG; ++d) {
                if (d >= wg) continue;
#pragma unroll
                for (int k = 0; k < orders; ++k) {
                    const int at = xo + k * wa + d;
                    ta += ab[d][k] * raw[at] * isa;
                    abar[at] += ab[d][k] * isa;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < S::kW; ++c) {
#pragma unroll
            for (int k = 0; k < orders; ++k) {
#pragma unroll
                for (int a = 0; a < 3; ++a) {
                    const Real g = xb[c][k][a] + bb[c][k] * v[a];
                    mb[a] += bb[c][k] * x[c][k][a];
                    ta += g * x[c][k][a];
                    out[S::angular(l * l + k, c) + a] = g * isa;
                }
            }
        }
    }
#pragma unroll
    for (int a = 0; a < 3; ++a) s.own[a * n + i] = mb[a];
    if (geometry) {
        abar[p.angular_size] -= Real(0.5) * ta * isa * isa;
        const int rp = radj_pitch(m.basis);
        Real* radj = r.radj + i * m.types * rp;
        for (int b = 0; b < m.types; ++b) radj[b * rp] -= Real(0.5) * t0 * is0 * is0;
    }
}

// The terms of each atom i with its pairs, from s.bar: with F the derivatives
// dE_i / d r_ij, their sum into s.f, else dE_i / d m_j; each at the place of
// the reverse pair in s.t (written once each, as in mirap_angular).
template <class Real, class S, int K, bool F>
__global__ void __launch_bounds__(kBlock) mirap_spin_pairs(Run<Real> r, Tables<Real> m,
                                                           Magnetic<Real> s) {
    constexpr int kAtoms = kBlock / kGroup, kPitch = S::kRow | 1;
    __shared__ Real rows[kAtoms * kPitch];
    const int group = static_cast<int>(threadIdx.x) / kGroup;
    const int lane = static_cast<int>(threadIdx.x) % kGroup;
    const std::int64_t i0 = static_cast<std::int64_t>(blockIdx.x) * kAtoms, i = i0 + group;
    const std::int64_t n = r.n;
    for (int t = static_cast<int>(threadIdx.x); t < kAtoms * S::kRow; t += kBlock) {
        const int k = t / kAtoms, a = t % kAtoms;
        if (i0 + a < n) rows[a * kPitch + k] = s.bar[k * n + i0 + a];
    }
    MDAPY_SYNC_BLOCK();
    const Real* row = rows + group * kPitch;
    const bool here = i < n;
    const int ti = here ? r.species[i] : 0, count = here ? s.count[i] : 0;
    double own[3] = {0.0, 0.0, 0.0};
    for (int q = lane; q < count; q += kGroup) {
        const std::int64_t at = static_cast<std::int64_t>(q) * n + i;
        const Real4<Real> e = s.pairs[at], mj = s.moments[s.neighbor[at]];
        const std::int32_t back = s.back[at];
        const Real v[3] = {mj.x, mj.y, mj.z};
        const int pair = ti * m.types + static_cast<int>(e.w);
        const Real* cut = s.cuts + 4 * pair;
        const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
        const Real inverse = Real(1) / length;
        const Real u[3] = {e.x * inverse, e.y * inverse, e.z * inverse};
        Real dq;
        const Real re = effective(m.takeover, pair, length, dq);
        // with F dE_i / dr and the part across the pair, else dE_i / dm_j
        Real along = 0, g[3] = {0, 0, 0};
        if (re < cut[0]) {
            Real amp[S::kChannels], damp[S::kChannels], mm[6];
            spin_amplitudes<K, S::kChannels, F>(s.radial + pair * K * S::kChannels, re, cut, amp,
                                                damp);
#pragma unroll
            for (int c = 0; c < S::kW0; ++c) {
                const Real* b = row + 3 * c;
                if constexpr (F) {
                    along += damp[c] * (b[0] * v[0] + b[1] * v[1] + b[2] * v[2]);
                } else {
#pragma unroll
                    for (int a = 0; a < 3; ++a) g[a] += amp[c] * b[a];
                }
            }
            if constexpr (F) spin_squares(v, mm);
#pragma unroll
            for (int c = 0; c < S::kQ; ++c) {
                const Real* b = row + S::tensor(c);
                if constexpr (F) {
                    Real t = 0;
#pragma unroll
                    for (int k = 0; k < 6; ++k) t += b[k] * mm[k];
                    along += damp[S::kW0 + c] * t;
                } else {
                    const Real w = amp[S::kW0 + c];
                    g[0] += w * (Real(2) * b[0] * v[0] + b[5] * v[1] + b[4] * v[2]);
                    g[1] += w * (b[5] * v[0] + Real(2) * b[1] * v[1] + b[3] * v[2]);
                    g[2] += w * (b[4] * v[0] + b[3] * v[1] + Real(2) * b[2] * v[2]);
                }
            }
        }
        if (re < cut[2]) {
            Real amp[S::kW], damp[S::kW];
            spin_amplitudes<K, S::kW, F>(s.angular + pair * K * S::kW, re, cut + 2, amp, damp);
            harmonics_t<S::kL, F>(u[0], u[1], u[2], [&](int y, Real value, Real dx, Real dy,
                                                         Real dz) {
                if (y == 0) return;
                if constexpr (F) {
                    Real b = 0, d = 0;
#pragma unroll
                    for (int c = 0; c < S::kW; ++c) {
                        const Real* x = row + S::angular(y, c);
                        const Real t = x[0] * v[0] + x[1] * v[1] + x[2] * v[2];
                        b += amp[c] * t;
                        d += damp[c] * t;
                    }
                    along += d * value;
                    g[0] += b * dx;
                    g[1] += b * dy;
                    g[2] += b * dz;
                } else {
#pragma unroll
                    for (int a = 0; a < 3; ++a) {
                        Real t = 0;
#pragma unroll
                        for (int c = 0; c < S::kW; ++c) t += amp[c] * row[S::angular(y, c) + a];
                        g[a] += value * t;
                    }
                }
            });
        }
        if constexpr (F) {
            const Real ud = g[0] * u[0] + g[1] * u[1] + g[2] * u[2];
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                g[a] = (g[a] - ud * u[a]) * inverse + along * dq * u[a];
                own[a] += static_cast<double>(g[a]);
            }
        }
        if (back >= 0) {
            Real4<Real> t;
            t.x = g[0];
            t.y = g[1];
            t.z = g[2];
            t.w = 0;
            s.t[back] = t;
        }
    }
    if constexpr (F) {
#pragma unroll
        for (int offset = kGroup / 2; offset > 0; offset /= 2) {
#pragma unroll
            for (int a = 0; a < 3; ++a) own[a] += MDAPY_SHUFFLE_DOWN(own[a], offset);
        }
        if (here && lane == 0) {
            for (int a = 0; a < 3; ++a) s.f[a * n + i] = own[a];
        }
    }
}

// The terms of the moments added to the force of each atom and, if any, to
// its virial; row as in mirap_forces.
template <class Real>
__global__ void mirap_spin_forces(std::int64_t n, Magnetic<Real> s, double* forces,
                                  double* virials, int row) {
    const std::int64_t i = atom_index();
    if (i >= n) return;
    double force[3] = {s.f[i], s.f[n + i], s.f[2 * n + i]};
    double w[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const int count = s.count[i];
    for (int q = 0; q < count; ++q) {
        const std::int64_t at = static_cast<std::int64_t>(q) * n + i;
        const Real4<Real> t = s.t[at];
        const double tji[3] = {static_cast<double>(t.x), static_cast<double>(t.y),
                               static_cast<double>(t.z)};
        for (int a = 0; a < 3; ++a) force[a] -= tji[a];
        if (virials != nullptr && row < 0) {
            const Real4<Real> e = s.pairs[at];
            const double v[3] = {static_cast<double>(e.x), static_cast<double>(e.y),
                                 static_cast<double>(e.z)};
            for (int k = 0; k < 9; ++k) w[k] += v[k / 3] * tji[k % 3];
        }
    }
    if (row >= 0) {
        for (int b = 0; b < 3; ++b) virials[(3 * row + b) * n + i] -= force[b];
        return;
    }
    for (int a = 0; a < 3; ++a) forces[3 * i + a] += force[a];
    if (virials != nullptr) {
        for (int k = 0; k < 9; ++k) virials[k * n + i] += w[k];
    }
}

// The field -dE / dm on the moment of each atom, 0 for one whose moment has
// no rate.
template <class Real>
__global__ void mirap_spin_fields(std::int64_t n, Magnetic<Real> s, const double* rates,
                                  double* fields) {
    const std::int64_t i = atom_index();
    if (i >= n) return;
    double sum[3] = {0.0, 0.0, 0.0};
    if (rates[i] != 0.0) {
        for (int a = 0; a < 3; ++a) sum[a] = static_cast<double>(s.own[a * n + i]);
        const int count = s.count[i];
        for (int q = 0; q < count; ++q) {
            const Real4<Real> t = s.t[static_cast<std::int64_t>(q) * n + i];
            sum[0] += static_cast<double>(t.x);
            sum[1] += static_cast<double>(t.y);
            sum[2] += static_cast<double>(t.z);
        }
    }
    for (int a = 0; a < 3; ++a) fields[3 * i + a] = -sum[a];
}

}  // namespace

namespace mirap_detail {

template <class Real>
void launch_spin_count(std::int64_t n, const Magnetic<Real>& s, int types, const Lists& list,
                       Real margin, int* most) {
    mirap_spin_count<Real><<<blocks(n), kBlock>>>(n, s, types, list, margin, most);
    MDAPY_LAUNCHED();
}

template <class Real>
void launch_spin_place(std::int64_t n, const Magnetic<Real>& s, int types, const Lists& list,
                       int* over) {
    const unsigned g = blocks(n);
    mirap_spin_pack<Real><<<g, kBlock>>>(n, s, types, list, over);
    MDAPY_LAUNCHED();
    mirap_spin_link<Real><<<g, kBlock>>>(n, s);
    MDAPY_LAUNCHED();
}

template <class Real>
void launch_moments(std::int64_t n, const double* directions, const double* sizes,
                    Real4<Real>* moments) {
    mirap_moments<Real><<<blocks(n), kBlock>>>(n, directions, sizes, moments);
    MDAPY_LAUNCHED();
}

template <class Real>
void launch_spin_inputs(const Run<Real>& r, const Tables<Real>& t, const Magnetic<Real>& s,
                        bool tier) {
    const std::int64_t n = r.n;
    with_spin_bounds(tier, [&](auto shape, auto basis) {
        using S = decltype(shape);
        mirap_spin_sums<Real, S, decltype(basis)::value><<<groups(n), kBlock>>>(r, t, s);
        MDAPY_LAUNCHED();
        mirap_spin_readout<Real, S><<<blocks(n), kBlock>>>(r, t, s);
        MDAPY_LAUNCHED();
    });
}

template <class Real>
void launch_spin_readout_backward(const Run<Real>& r, const Tables<Real>& t,
                                  const Magnetic<Real>& s, const Real* bar, bool geometry,
                                  bool tier) {
    with_spin_bounds(tier, [&](auto shape, auto) {
        mirap_spin_readout_backward<Real, decltype(shape)><<<blocks(r.n), kBlock>>>(r, t, s, bar,
                                                                                   geometry);
    });
    MDAPY_LAUNCHED();
}

template <class Real>
void launch_spin_pairs(const Run<Real>& r, const Tables<Real>& t, const Magnetic<Real>& s,
                       bool forces, bool tier) {
    with_spin_bounds(tier, [&](auto shape, auto basis) {
        using S = decltype(shape);
        constexpr int K = decltype(basis)::value;
        if (forces) {
            mirap_spin_pairs<Real, S, K, true><<<groups(r.n), kBlock>>>(r, t, s);
        } else {
            mirap_spin_pairs<Real, S, K, false><<<groups(r.n), kBlock>>>(r, t, s);
        }
    });
    MDAPY_LAUNCHED();
}

template <class Real>
void launch_spin_forces(std::int64_t n, const Magnetic<Real>& s, double* forces, double* virials,
                        int row) {
    mirap_spin_forces<Real><<<blocks(n), kBlock>>>(n, s, forces, virials, row);
    MDAPY_LAUNCHED();
}

template <class Real>
void launch_spin_fields(std::int64_t n, const Magnetic<Real>& s, const double* rates,
                        double* fields) {
    mirap_spin_fields<Real><<<blocks(n), kBlock>>>(n, s, rates, fields);
    MDAPY_LAUNCHED();
}

template void launch_spin_count<float>(std::int64_t, const Magnetic<float>&, int, const Lists&,
                              float, int*);
template void launch_spin_count<double>(std::int64_t, const Magnetic<double>&, int, const Lists&,
                              double, int*);
template void launch_spin_place<float>(std::int64_t, const Magnetic<float>&, int, const Lists&,
                              int*);
template void launch_spin_place<double>(std::int64_t, const Magnetic<double>&, int, const Lists&,
                              int*);
template void launch_moments<float>(std::int64_t, const double*, const double*, Real4<float>*);
template void launch_moments<double>(std::int64_t, const double*, const double*, Real4<double>*);
template void launch_spin_inputs<float>(const Run<float>&, const Tables<float>&,
                              const Magnetic<float>&, bool);
template void launch_spin_inputs<double>(const Run<double>&, const Tables<double>&,
                              const Magnetic<double>&, bool);
template void launch_spin_readout_backward<float>(const Run<float>&, const Tables<float>&,
                              const Magnetic<float>&, const float*, bool, bool);
template void launch_spin_readout_backward<double>(const Run<double>&, const Tables<double>&,
                              const Magnetic<double>&, const double*, bool, bool);
template void launch_spin_pairs<float>(const Run<float>&, const Tables<float>&,
                              const Magnetic<float>&, bool, bool);
template void launch_spin_pairs<double>(const Run<double>&, const Tables<double>&,
                              const Magnetic<double>&, bool, bool);
template void launch_spin_forces<float>(std::int64_t, const Magnetic<float>&, double*, double*,
                              int);
template void launch_spin_forces<double>(std::int64_t, const Magnetic<double>&, double*, double*,
                              int);
template void launch_spin_fields<float>(std::int64_t, const Magnetic<float>&, const double*,
                              double*);
template void launch_spin_fields<double>(std::int64_t, const Magnetic<double>&, const double*,
                              double*);

}  // namespace mirap_detail

}  // namespace mdapy::cuda
