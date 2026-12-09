// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// MIRAP on the device: the passes of calculators/mirap.cpp, in the precision
// Real, the energies, forces and virials summed in double. The descriptors
// and message layers are kernels of one thread per atom, each atom with its
// buffers in rows of its own, laid out as on the processor; the fitting net
// is a product over all atoms for each layer (cuda/products.cuh), its sums
// (n, width) per layer. The derivatives of the energy by the vectors
// of the pairs, 3 planes of (most, n) by the slots of the neighbor list, are
// written by the atom of each slot alone, and each atom gathers its force and
// virial from its slots and their reverses.

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "calculators/mirap.h"
#include "cuda/atoms.cuh"
#include "cuda/neighbors.cuh"
#include "cuda/products.cuh"

namespace mdapy::cuda {

namespace {

using calculators::kMirapMaxL;
using calculators::kMirapMaxLayers;
using calculators::MirapMessage;
using calculators::MirapModel;
using calculators::MirapProgram;

constexpr double kPi = 3.14159265358979323846;
constexpr int kMaxHarmonics = (kMirapMaxL + 1) * (kMirapMaxL + 1);

// A readout on the device, as MirapProgram.
template <class Real>
struct Program {
    int l_max;
    int widths[kMirapMaxL + 1], ranks[kMirapMaxL + 1], probe_identity[kMirapMaxL + 1];
    int angular_size, angular_offset[kMirapMaxL + 1];
    int z_size, mixed_offset[kMirapMaxL + 1], probe_offset[kMirapMaxL + 1];
    int mix_start[kMirapMaxL + 1], probe_start[kMirapMaxL + 1];
    int dim, scalars, f_s0, f_sa;
    int quads, cubics, inter_terms, inter_size, squares;
    const Real *mix, *probe, *quad_c, *cub_c, *inter_c;
    const int *quad_f, *quad_u, *quad_v, *cub_f, *cub_u, *cub_v, *cub_w;
    const int *inter_k, *inter_u, *inter_v, *sq_f, *sq_k;
};

// A message layer on the device, as MirapMessage.
template <class Real>
struct Message {
    Program<Real> p;
    Real cutoff;
    int basis, channels, raw, hidden, features, inputs, offset;
    const Real *coef, *w1, *b1, *w2, *mean, *inv_std;
};

// The local descriptor and the fitting net on the device; null pointers for
// the parts a model has not.
template <class Real>
struct Tables {
    Program<Real> p;
    int types, basis, net_inputs, layers;
    int neurons[kMirapMaxLayers];
    const Real *rc_radial, *rc_angular, *coef_radial, *coef_angular, *q_mean, *q_inv_std;
    const Real* weights[kMirapMaxLayers];    // (inputs, width) of each layer
    const Real* weights_t[kMirapMaxLayers];  // (width, inputs)
    const Real* biases[kMirapMaxLayers];
    const Real *w_out, *e_ref, *linear, *zbl, *takeover;
};

// The places of the work space of a thread in its row.
struct Layout {
    int f, df, amp, damp, y, dy, a0, a0b, x, xb, z, zb, inter, ib, out, gb, g, hbar;
    int stride;
};

// The atoms, their list and the buffers of a computation.
template <class Real>
struct Run {
    std::int64_t n, plane;
    const Real4<Real>* x;     // the local positions; w: the species
    const double4a* xd;       // the local positions in double
    Images<double> images;    // the steps of the cells
    const std::int32_t* indices;
    const std::int32_t* counts;
    Real* work;       // (n, layout.stride)
    Real* raw;        // (n, local_raw): the sums of the local descriptor
    int local_raw;
    Real* input;      // (n, net_inputs): the input of the fitting net
    Real* input_bar;  // (n, net_inputs): dE / d input
    Real* t;          // 3 planes of (most, n): dE / d (vector of the pair)
    Layout layout;
};

// The buffers of a message layer: (n, n1), (n, features), and the raw
// moments with sum chi^2 and their derivatives, (n, raw + 1).
template <class Real>
struct Layer {
    Real *z1, *h, *raw, *bar;
};

__device__ inline std::int64_t atom_index() {
    return static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

template <class Real>
__device__ inline Real silu(Real z) {
    return z / (Real(1) + exp(-z));
}

template <class Real>
__device__ inline Real silu_slope(Real z) {
    const Real s = Real(1) / (Real(1) + exp(-z));
    return s * (Real(1) + z * (Real(1) - s));
}

template <class Real>
__device__ inline void envelope(Real r, Real rc, Real& chi, Real& slope) {
    if (r >= rc) {
        chi = slope = 0;
        return;
    }
    const Real a = Real(kPi) * r / rc;
    chi = Real(0.5) * cos(a) + Real(0.5);
    slope = -Real(0.5 * kPi) * sin(a) / rc;
}

template <class Real>
__device__ inline void chebyshev(Real r, Real rc, int count, Real* f, Real* df) {
    const Real t = r / rc - Real(1);
    const Real y = Real(2) * t * t - Real(1);
    const Real dy = Real(4) * t / rc;
    Real previous = 1, current = y, d_previous = 0, d_current = 1;
    f[0] = 1;
    df[0] = 0;
    if (count > 1) {
        f[1] = Real(0.5) * (y + Real(1));
        df[1] = Real(0.5) * dy;
    }
    for (int k = 2; k < count; ++k) {
        const Real next = Real(2) * y * current - previous;
        const Real d_next = Real(2) * current + Real(2) * y * d_current - d_previous;
        f[k] = Real(0.5) * (next + Real(1));
        df[k] = Real(0.5) * d_next * dy;
        previous = current;
        current = next;
        d_previous = d_current;
        d_current = d_next;
    }
}

// The distance the radial functions of a pair see under the ZBL takeover.
template <class Real>
__device__ inline Real effective(const Real* takeover, int pair, Real r, Real& dq) {
    dq = 1;
    if (takeover == nullptr) return r;
    const Real high = takeover[2 * pair + 1];
    if (r >= high) return r;
    const Real w = Real(0.5) * (high - takeover[2 * pair]), t = (high - r) / w;
    if (t >= Real(1)) {
        dq = 0;
        return high - Real(0.5) * w;
    }
    const Real t2 = t * t;
    dq = Real(1) - t2 * (Real(3) - Real(2) * t);
    return high - w * (t - t2 * (t - Real(0.5) * t2));
}

// Schmidt-normalized real harmonics as calculators/mirap.cpp orders them;
// dy may be null.
template <class Real>
__device__ inline void harmonics(int l_max, Real ux, Real uy, Real uz, Real* y, Real* dy) {
    Real cm[kMirapMaxL + 1], sm[kMirapMaxL + 1], cx[kMirapMaxL + 1], cy[kMirapMaxL + 1];
    Real sx[kMirapMaxL + 1], sy[kMirapMaxL + 1];
    cm[0] = 1;
    sm[0] = cx[0] = cy[0] = sx[0] = sy[0] = 0;
    for (int m = 0; m < l_max; ++m) {
        cm[m + 1] = ux * cm[m] - uy * sm[m];
        sm[m + 1] = ux * sm[m] + uy * cm[m];
        cx[m + 1] = cm[m] + ux * cx[m] - uy * sx[m];
        cy[m + 1] = ux * cy[m] - sm[m] - uy * sy[m];
        sx[m + 1] = sm[m] + ux * sx[m] + uy * cx[m];
        sy[m + 1] = ux * sy[m] + cm[m] + uy * cy[m];
    }
    for (int m = 0; m <= l_max; ++m) {
        double factorial = 1.0;
        for (int k = 1; k < 2 * m; k += 2) factorial *= k;
        Real q1 = static_cast<Real>(factorial), dq1 = 0, q2 = 0, dq2 = 0;
        for (int l = m; l <= l_max; ++l) {
            Real q, dq;
            if (l == m) {
                q = q1;
                dq = dq1;
            } else if (l == m + 1) {
                q = Real(2 * m + 1) * uz * q1;
                dq = Real(2 * m + 1) * (q1 + uz * dq1);
            } else {
                q = (Real(2 * l - 1) * uz * q1 - Real(l + m - 1) * q2) / Real(l - m);
                dq = (Real(2 * l - 1) * (q1 + uz * dq1) - Real(l + m - 1) * dq2) / Real(l - m);
            }
            if (l > m) {
                q2 = q1;
                dq2 = dq1;
                q1 = q;
                dq1 = dq;
            }
            double ratio = 1.0;
            for (int k = l - m + 1; k <= l + m; ++k) ratio /= k;
            const Real norm = static_cast<Real>(sqrt((m == 0 ? 1.0 : 2.0) * ratio));
            const int c = l * l + l + m;
            y[c] = norm * q * cm[m];
            if (dy != nullptr) {
                dy[3 * c] = norm * q * cx[m];
                dy[3 * c + 1] = norm * q * cy[m];
                dy[3 * c + 2] = norm * dq * cm[m];
            }
            if (m > 0) {
                const int s = l * l + l - m;
                y[s] = norm * q * sm[m];
                if (dy != nullptr) {
                    dy[3 * s] = norm * q * sx[m];
                    dy[3 * s + 1] = norm * q * sy[m];
                    dy[3 * s + 2] = norm * dq * sm[m];
                }
            }
        }
    }
}

template <class Real>
__device__ inline void mix_forward(const Program<Real>& p, const Real* x, Real* z, Real* inter) {
    for (int l = 1; l <= p.l_max; ++l) {
        const int w = p.widths[l], xo = p.angular_offset[l], zo = p.mixed_offset[l];
        const Real* mix = p.mix + p.mix_start[l];
        for (int m = 0; m < 2 * l + 1; ++m) {
            const Real* xm = x + xo + m * w;
            for (int c2 = 0; c2 < w; ++c2) {
                Real s = xm[c2];
                for (int c = 0; c < w; ++c) s += xm[c] * mix[c * w + c2];
                z[zo + m * w + c2] = s;
            }
        }
        if (!p.probe_identity[l]) {
            const int k_count = p.ranks[l], po = p.probe_offset[l];
            const Real* probe = p.probe + p.probe_start[l];
            for (int m = 0; m < 2 * l + 1; ++m) {
                for (int k = 0; k < k_count; ++k) {
                    Real s = 0;
                    for (int c = 0; c < w; ++c) s += z[zo + m * w + c] * probe[c * k_count + k];
                    z[po + m * k_count + k] = s;
                }
            }
        }
    }
    for (int k = 0; k < p.inter_size; ++k) inter[k] = 0;
    for (int t = 0; t < p.inter_terms; ++t) {
        inter[p.inter_k[t]] += p.inter_c[t] * z[p.inter_u[t]] * z[p.inter_v[t]];
    }
}

template <class Real>
__device__ inline void features_forward(const Program<Real>& p, const Real* a0, const Real* z,
                                        const Real* inter, Real* out) {
    for (int f = 0; f < p.dim; ++f) out[f] = 0;
    for (int f = 0; f < p.scalars; ++f) out[f] = a0[f];
    for (int t = 0; t < p.quads; ++t) {
        out[p.quad_f[t]] += p.quad_c[t] * z[p.quad_u[t]] * z[p.quad_v[t]];
    }
    for (int t = 0; t < p.cubics; ++t) {
        out[p.cub_f[t]] += p.cub_c[t] * z[p.cub_u[t]] * z[p.cub_v[t]] * z[p.cub_w[t]];
    }
    for (int t = 0; t < p.squares; ++t) {
        const Real v = inter[p.sq_k[t]];
        out[p.sq_f[t]] += v * v;
    }
}

template <class Real>
__device__ inline void features_backward(const Program<Real>& p, const Real* z, const Real* inter,
                                         const Real* ob, Real* zb, Real* ib, Real* xb) {
    for (int k = 0; k < p.z_size; ++k) zb[k] = 0;
    for (int k = 0; k < p.inter_size; ++k) ib[k] = 0;
    for (int t = 0; t < p.quads; ++t) {
        const Real w = p.quad_c[t] * ob[p.quad_f[t]];
        const int u = p.quad_u[t], v = p.quad_v[t];
        const Real zu = z[u], zv = z[v];
        zb[u] += w * zv;
        zb[v] += w * zu;
    }
    for (int t = 0; t < p.cubics; ++t) {
        const Real w = p.cub_c[t] * ob[p.cub_f[t]];
        const int u = p.cub_u[t], v = p.cub_v[t], s = p.cub_w[t];
        const Real zu = z[u], zv = z[v], zs = z[s];
        zb[u] += w * zv * zs;
        zb[v] += w * zu * zs;
        zb[s] += w * zu * zv;
    }
    for (int t = 0; t < p.squares; ++t) {
        const int k = p.sq_k[t];
        ib[k] += Real(2) * ob[p.sq_f[t]] * inter[k];
    }
    for (int t = 0; t < p.inter_terms; ++t) {
        const Real w = p.inter_c[t] * ib[p.inter_k[t]];
        const int u = p.inter_u[t], v = p.inter_v[t];
        const Real zu = z[u], zv = z[v];
        zb[u] += w * zv;
        zb[v] += w * zu;
    }
    for (int l = 1; l <= p.l_max; ++l) {
        const int w = p.widths[l], xo = p.angular_offset[l], zo = p.mixed_offset[l];
        const Real* mix = p.mix + p.mix_start[l];
        if (!p.probe_identity[l]) {
            const int k_count = p.ranks[l], po = p.probe_offset[l];
            const Real* probe = p.probe + p.probe_start[l];
            for (int m = 0; m < 2 * l + 1; ++m) {
                for (int c = 0; c < w; ++c) {
                    Real s = 0;
                    for (int k = 0; k < k_count; ++k) {
                        s += zb[po + m * k_count + k] * probe[c * k_count + k];
                    }
                    zb[zo + m * w + c] += s;
                }
            }
        }
        for (int m = 0; m < 2 * l + 1; ++m) {
            const Real* zm = zb + zo + m * w;
            for (int c = 0; c < w; ++c) {
                Real s = zm[c];
                for (int c2 = 0; c2 < w; ++c2) s += mix[c * w + c2] * zm[c2];
                xb[xo + m * w + c] = s;
            }
        }
    }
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

// The vector is the difference of the positions in double, with the step of
// the cells in double, then rounded to Real: a vector of float positions and
// steps carries their rounding, about 1e-6 A at cells of 7 A, ten times that
// of the vector itself.
template <class Real>
__device__ inline Pair<Real> pair_of(const Run<Real>& r, std::int64_t i, std::int32_t entry,
                                     const double* steps) {
    Pair<Real> p;
    const auto packed = static_cast<std::uint32_t>(entry);
    p.j = packed & kIndexMask;
    const double4a xj = r.xd[p.j], xi = r.xd[i];
    double v[3] = {xj.x - xi.x, xj.y - xi.y, xj.z - xi.z};
    add_step(steps, packed >> kIndexBits, v[0], v[1], v[2]);
    for (int a = 0; a < 3; ++a) p.v[a] = static_cast<Real>(v[a]);
    p.species = static_cast<int>(r.x[p.j].w);
    p.r = sqrt(p.v[0] * p.v[0] + p.v[1] * p.v[1] + p.v[2] * p.v[2]);
    return p;
}

// The normalized moments of atom i from its sums: a0, x, s0 and sa; z and
// inter.
template <class Real>
__device__ inline void local_state(const Run<Real>& r, const Tables<Real>& m, std::int64_t i,
                                   Real* w, Real& s0, Real& sa) {
    const Program<Real>& p = m.p;
    const int ti = static_cast<int>(r.x[i].w), types = m.types, kr = m.basis, w0 = p.widths[0];
    const Real* raw = r.raw + i * r.local_raw;
    const Real* sums = raw + p.angular_size + 2;
    Real *a0 = w + r.layout.a0, *x = w + r.layout.x;
    for (int c = 0; c < w0; ++c) a0[c] = 0;
    for (int b = 0; b < types; ++b) {
        const Real* coef = m.coef_radial + static_cast<std::int64_t>(ti * types + b) * kr * w0;
        for (int k = 0; k < kr; ++k) {
            const Real g = sums[b * kr + k];
            if (g == Real(0)) continue;
            for (int c = 0; c < w0; ++c) a0[c] += g * coef[k * w0 + c];
        }
    }
    s0 = sqrt(raw[p.angular_size] + Real(0.25));
    sa = sqrt(raw[p.angular_size + 1] + Real(0.25));
    for (int c = 0; c < w0; ++c) a0[c] /= s0;
    for (int k = 0; k < p.angular_size; ++k) x[k] = raw[k] / sa;
    mix_forward(p, x, w + r.layout.z, w + r.layout.inter);
}

// The sums of the local descriptor of each atom and its scaled descriptor,
// the first dim columns of its input.
template <class Real>
__global__ void mirap_local_forward(Run<Real> r, Tables<Real> m) {
    __shared__ double steps[81];
    fill_steps(r.images, steps);
    const std::int64_t i = atom_index();
    if (i >= r.n) return;
    const Program<Real>& p = m.p;
    const Layout& L = r.layout;
    Real* w = r.work + i * L.stride;
    Real *f = w + L.f, *df = w + L.df, *amp = w + L.amp, *y = w + L.y;
    const Real4<Real> xi = r.x[i];
    const int ti = static_cast<int>(xi.w), types = m.types, kr = m.basis, wa = p.widths[1];
    Real* raw = r.raw + i * r.local_raw;
    for (int k = 0; k < r.local_raw; ++k) raw[k] = 0;
    Real* sums = raw + p.angular_size + 2;
    Real d0 = 0, da = 0;
    for (int k = 0; k < r.counts[i]; ++k) {
        const Pair<Real> q = pair_of(r, i, r.indices[k * r.n + i], steps);
        const int tj = q.species, pair = ti * types + tj;
        const Real rcr = m.rc_radial[pair], rca = m.rc_angular[pair];
        if (q.r >= rcr && q.r >= rca) continue;
        Real dq, chi, slope;
        const Real re = effective(m.takeover, pair, q.r, dq);
        if (q.r < rcr) {
            envelope(re, rcr, chi, slope);
            chebyshev(re, rcr, kr, f, df);
            for (int b = 0; b < kr; ++b) sums[tj * kr + b] += chi * f[b];
            d0 += chi * chi;
        }
        if (q.r < rca) {
            envelope(re, rca, chi, slope);
            chebyshev(re, rca, kr, f, df);
            const Real* coef = m.coef_angular + static_cast<std::int64_t>(pair) * kr * wa;
            for (int c = 0; c < wa; ++c) {
                Real s = 0;
                for (int b = 0; b < kr; ++b) s += f[b] * coef[b * wa + c];
                amp[c] = chi * s;
            }
            harmonics<Real>(p.l_max, q.v[0] / q.r, q.v[1] / q.r, q.v[2] / q.r, y, nullptr);
            for (int l = 1; l <= p.l_max; ++l) {
                const int wl = p.widths[l], xo = p.angular_offset[l];
                for (int mm = 0; mm < 2 * l + 1; ++mm) {
                    const Real yv = y[l * l + mm];
                    for (int c = 0; c < wl; ++c) raw[xo + mm * wl + c] += yv * amp[c];
                }
            }
            da += chi * chi;
        }
    }
    raw[p.angular_size] = d0;
    raw[p.angular_size + 1] = da;
    Real s0, sa;
    local_state(r, m, i, w, s0, sa);
    Real* out = w + L.out;
    features_forward(p, w + L.a0, w + L.z, w + L.inter, out);
    if (p.f_s0 >= 0) {
        out[p.f_s0] = s0;
        out[p.f_sa] = sa;
    }
    Real* input = r.input + i * m.net_inputs;
    for (int k = 0; k < p.dim; ++k) input[k] = (out[k] - m.q_mean[k]) * m.q_inv_std[k];
}

// From bar = dE / d (scaled descriptor) of atom i, the derivatives of its
// pairs added to t.
template <class Real>
__device__ inline void local_backward(const Run<Real>& r, const Tables<Real>& m, std::int64_t i,
                                      const Real* bar, const double* steps) {
    const Program<Real>& p = m.p;
    const Layout& L = r.layout;
    Real* w = r.work + i * L.stride;
    const Real4<Real> xi = r.x[i];
    const int ti = static_cast<int>(xi.w), types = m.types, kr = m.basis, w0 = p.widths[0];
    const int wa = p.widths[1];
    Real s0, sa;
    local_state(r, m, i, w, s0, sa);
    Real *out = w + L.out, *a0 = w + L.a0, *a0b = w + L.a0b, *x = w + L.x, *xb = w + L.xb;
    Real *gb = w + L.gb, *f = w + L.f, *df = w + L.df, *amp = w + L.amp, *damp = w + L.damp;
    Real *y = w + L.y, *dy = w + L.dy;
    for (int k = 0; k < p.dim; ++k) out[k] = bar[k] * m.q_inv_std[k];
    features_backward(p, w + L.z, w + L.inter, out, w + L.zb, w + L.ib, xb);
    for (int c = 0; c < w0; ++c) a0b[c] = c < p.scalars ? out[c] : Real(0);
    Real s0b = p.f_s0 >= 0 ? out[p.f_s0] : Real(0);
    Real sab = p.f_sa >= 0 ? out[p.f_sa] : Real(0);
    Real t0 = 0, ta = 0;
    for (int c = 0; c < w0; ++c) t0 += a0b[c] * a0[c];
    for (int k = 0; k < p.angular_size; ++k) ta += xb[k] * x[k];
    s0b -= t0 / s0;
    sab -= ta / sa;
    for (int c = 0; c < w0; ++c) a0b[c] /= s0;
    for (int k = 0; k < p.angular_size; ++k) xb[k] /= sa;
    const Real d0b = Real(0.5) * s0b / s0, dab = Real(0.5) * sab / sa;
    for (int b = 0; b < types; ++b) {
        const Real* coef = m.coef_radial + static_cast<std::int64_t>(ti * types + b) * kr * w0;
        for (int k = 0; k < kr; ++k) {
            Real s = 0;
            for (int c = 0; c < w0; ++c) s += a0b[c] * coef[k * w0 + c];
            gb[b * kr + k] = s;
        }
    }
    for (int k = 0; k < r.counts[i]; ++k) {
        const std::int64_t slot = k * r.n + i;
        const Pair<Real> q = pair_of(r, i, r.indices[slot], steps);
        const int tj = q.species, pair = ti * types + tj;
        const Real rcr = m.rc_radial[pair], rca = m.rc_angular[pair];
        if (q.r >= rcr && q.r >= rca) continue;
        const Real u[3] = {q.v[0] / q.r, q.v[1] / q.r, q.v[2] / q.r};
        Real dq, chi, slope;
        const Real re = effective(m.takeover, pair, q.r, dq);
        Real g[3] = {0, 0, 0};
        if (q.r < rcr) {
            envelope(re, rcr, chi, slope);
            chebyshev(re, rcr, kr, f, df);
            Real de = Real(2) * d0b * chi * slope;
            for (int b = 0; b < kr; ++b) de += gb[tj * kr + b] * (slope * f[b] + chi * df[b]);
            for (int a = 0; a < 3; ++a) g[a] += de * dq * q.v[a] / q.r;
        }
        if (q.r < rca) {
            envelope(re, rca, chi, slope);
            chebyshev(re, rca, kr, f, df);
            const Real* coef = m.coef_angular + static_cast<std::int64_t>(pair) * kr * wa;
            for (int c = 0; c < wa; ++c) {
                Real s = 0, ds = 0;
                for (int b = 0; b < kr; ++b) {
                    s += f[b] * coef[b * wa + c];
                    ds += df[b] * coef[b * wa + c];
                }
                amp[c] = chi * s;
                damp[c] = slope * s + chi * ds;
            }
            harmonics<Real>(p.l_max, u[0], u[1], u[2], y, dy);
            Real gu[3] = {0, 0, 0}, along = 0;
            for (int l = 1; l <= p.l_max; ++l) {
                const int wl = p.widths[l], xo = p.angular_offset[l];
                for (int mm = 0; mm < 2 * l + 1; ++mm) {
                    Real b = 0, sd = 0;
                    for (int c = 0; c < wl; ++c) {
                        const Real e = xb[xo + mm * wl + c];
                        b += e * amp[c];
                        sd += e * damp[c];
                    }
                    const int iy = l * l + mm;
                    for (int a = 0; a < 3; ++a) gu[a] += b * dy[3 * iy + a];
                    along += sd * y[iy];
                }
            }
            const Real ud = gu[0] * u[0] + gu[1] * u[1] + gu[2] * u[2];
            along = (along + dab * Real(2) * chi * slope) * dq;
            for (int a = 0; a < 3; ++a) g[a] += (gu[a] - ud * u[a]) / q.r + along * u[a];
        }
        for (int a = 0; a < 3; ++a) r.t[a * r.plane + slot] += g[a];
    }
}

template <class Real>
__global__ void mirap_local_backward(Run<Real> r, Tables<Real> m) {
    __shared__ double steps[81];
    fill_steps(r.images, steps);
    const std::int64_t i = atom_index();
    if (i >= r.n) return;
    local_backward(r, m, i, r.input_bar + i * m.net_inputs, steps);
}

// The layers of the fitting net after the first read the activations of the
// layer before.
struct Activated {
    template <class Real>
    __device__ Real operator()(Real v) const {
        return silu(v);
    }
};

// z of a layer: the sum and the bias, that of the first layer by the type of
// the atom.
template <class Real>
struct AddBias {
    Real* z;
    const Real* bias;
    const Real4<Real>* x;
    int width;
    bool typed;
    __device__ void operator()(Real s, std::int64_t i, int c) const {
        const int row = typed ? static_cast<int>(x[i].w) * width : 0;
        z[i * width + c] = s + bias[row + c];
    }
};

// dE / dz of the layer below, in place of its z.
template <class Real>
struct BySlope {
    Real* z;
    int width;
    __device__ void operator()(Real s, std::int64_t i, int c) const {
        Real& v = z[i * width + c];
        v = s * silu_slope(v);
    }
};

// dE / d input, with the linear term of the type of the atom.
template <class Real>
struct ToInputs {
    Real* xbar;
    const Real* linear;
    const Real4<Real>* x;
    int inputs;
    __device__ void operator()(Real s, std::int64_t i, int c) const {
        xbar[i * inputs + c] =
            linear != nullptr ? s + linear[static_cast<int>(x[i].w) * inputs + c] : s;
    }
};

// The output layer, a group of lanes per atom: its energy with the reference
// energy and the linear term, and dE / dz of the last layer in place of its z.
template <class Real>
__global__ void mirap_fit_top(Run<Real> r, Tables<Real> m, Real* z, double* energies) {
    const std::int64_t i =
        (static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / kLanes;
    const int lane = static_cast<int>(threadIdx.x % kLanes);
    if (i >= r.n) return;  // (the whole group of lanes)
    const int ti = static_cast<int>(r.x[i].w), last = m.neurons[m.layers - 1];
    const Real* wo = m.w_out + ti * last;
    Real* row = z + i * last;
    Real e = 0;
    for (int o = lane; o < last; o += kLanes) {
        const Real v = row[o];
        e += silu(v) * wo[o];
        row[o] = wo[o] * silu_slope(v);
    }
    if (m.linear != nullptr) {
        const int inputs = m.net_inputs;
        const Real *v = m.linear + ti * inputs, *x = r.input + i * inputs;
        for (int q = lane; q < inputs; q += kLanes) e += v[q] * x[q];
    }
    for (int d = kLanes / 2; d > 0; d /= 2) e += MDAPY_SHUFFLE_DOWN(e, d);
    if (lane == 0) energies[i] = static_cast<double>(m.e_ref[ti] + e);
}

// ZBL on the angular pairs within the outer radius, half to each atom: its
// energy added to that of the atom, its derivatives to t.
template <class Real>
__global__ void mirap_zbl(Run<Real> r, Tables<Real> m, double* energies) {
    __shared__ double steps[81];
    fill_steps(r.images, steps);
    const std::int64_t i = atom_index();
    if (i >= r.n) return;
    const Real4<Real> xi = r.x[i];
    const int ti = static_cast<int>(xi.w);
    double repulsion = 0.0;
    for (int k = 0; k < r.counts[i]; ++k) {
        const std::int64_t slot = k * r.n + i;
        const Pair<Real> q = pair_of(r, i, r.indices[slot], steps);
        const int pair = ti * m.types + q.species;
        const Real* z = m.zbl + 12 * pair;
        const Real outer = z[3], rca = m.rc_angular[pair];
        if (q.r >= (outer < rca ? outer : rca)) continue;
        const Real zz = z[0], inverse_length = z[1], inner = z[2];
        const Real xr = q.r * inverse_length;
        Real phi = 0, dphi = 0;
        for (int b = 0; b < 4; ++b) {
            const Real beta = z[5 + 2 * b];
            const Real ex = z[4 + 2 * b] * exp(-beta * xr);
            phi += ex;
            dphi -= beta * ex;
        }
        dphi *= inverse_length;
        const Real width = Real(1) / (outer - inner);
        Real u = (q.r - inner) * width;
        u = u < Real(0) ? Real(0) : (u > Real(1) ? Real(1) : u);
        const Real fc = Real(0.5) * cos(Real(kPi) * u) + Real(0.5);
        const Real dfc = -Real(0.5 * kPi) * sin(Real(kPi) * u) * width;
        repulsion += static_cast<double>(Real(0.5) * zz * phi * fc / q.r);
        const Real s = Real(0.5) * zz * (dphi * fc + phi * dfc - phi * fc / q.r) / (q.r * q.r);
        for (int a = 0; a < 3; ++a) r.t[a * r.plane + slot] += s * q.v[a];
    }
    energies[i] += repulsion;
}

// Message layer: the features h of each atom from its input.
template <class Real>
__global__ void mirap_message_features(Run<Real> r, Tables<Real> m, Message<Real> s,
                                       Layer<Real> layer) {
    const std::int64_t j = atom_index();
    if (j >= r.n) return;
    const int tj = static_cast<int>(r.x[j].w), n1 = s.hidden > 0 ? s.hidden : s.features;
    const Real* x = r.input + j * m.net_inputs;
    Real* z1 = layer.z1 + j * n1;
    for (int o = 0; o < n1; ++o) z1[o] = s.b1[tj * n1 + o];
    for (int q = 0; q < s.inputs; ++q) {
        const Real xq = x[q];
        const Real* row = s.w1 + static_cast<std::int64_t>(q) * n1;
        for (int o = 0; o < n1; ++o) z1[o] += xq * row[o];
    }
    Real* h = layer.h + j * s.features;
    if (s.hidden == 0) {
        for (int c = 0; c < s.features; ++c) h[c] = z1[c];
        return;
    }
    for (int c = 0; c < s.features; ++c) h[c] = 0;
    for (int o = 0; o < s.hidden; ++o) {
        const Real a = silu(z1[o]);
        const Real* row = s.w2 + static_cast<std::int64_t>(o) * s.features;
        for (int c = 0; c < s.features; ++c) h[c] += a * row[c];
    }
}

// Phi_c = chi sum_k C_kc f_k of the pair (i, j) of types (ti, tj) at r into
// amp, its slope into damp; dq of the takeover; chi and its slope.
template <class Real>
__device__ inline void message_radial(const Tables<Real>& m, const Message<Real>& s, int ti,
                                      int tj, Real r, Real* f, Real* df, Real* amp, Real* damp,
                                      Real& dq, Real& chi, Real& slope) {
    const int pair = ti * m.types + tj;
    const Real re = effective(m.takeover, pair, r, dq);
    envelope(re, s.cutoff, chi, slope);
    chebyshev(re, s.cutoff, s.basis, f, df);
    const Real* coef = s.coef + static_cast<std::int64_t>(pair) * s.basis * s.channels;
    for (int c = 0; c < s.channels; ++c) {
        Real v = 0, dv = 0;
        for (int q = 0; q < s.basis; ++q) {
            v += f[q] * coef[q * s.channels + c];
            dv += df[q] * coef[q * s.channels + c];
        }
        amp[c] = chi * v;
        damp[c] = slope * v + chi * dv;
    }
}

// Message layer: the moments of each atom and their scaled readout into its
// input.
template <class Real>
__global__ void mirap_message_forward(Run<Real> r, Tables<Real> m, Message<Real> s,
                                      Layer<Real> layer) {
    __shared__ double steps[81];
    fill_steps(r.images, steps);
    const std::int64_t i = atom_index();
    if (i >= r.n) return;
    const Program<Real>& p = s.p;
    const Layout& L = r.layout;
    Real* w = r.work + i * L.stride;
    Real *f = w + L.f, *df = w + L.df, *amp = w + L.amp, *damp = w + L.damp, *y = w + L.y;
    const Real4<Real> xi = r.x[i];
    const int ti = static_cast<int>(xi.w), w0 = p.widths[0];
    Real* raw = layer.raw + i * (s.raw + 1);
    for (int k = 0; k <= s.raw; ++k) raw[k] = 0;
    for (int k = 0; k < r.counts[i]; ++k) {
        const Pair<Real> q = pair_of(r, i, r.indices[k * r.n + i], steps);
        if (q.r >= s.cutoff) continue;
        Real dq, chi, slope;
        message_radial(m, s, ti, q.species, q.r, f, df, amp, damp, dq, chi, slope);
        const Real* h = layer.h + q.j * s.features;
        for (int c = 0; c < s.channels; ++c) amp[c] *= h[c];
        for (int c = 0; c < w0; ++c) raw[c] += amp[c];
        if (p.l_max > 0) {
            harmonics<Real>(p.l_max, q.v[0] / q.r, q.v[1] / q.r, q.v[2] / q.r, y, nullptr);
            for (int l = 1; l <= p.l_max; ++l) {
                const int wl = p.widths[l], o = w0 + p.angular_offset[l];
                for (int mm = 0; mm < 2 * l + 1; ++mm) {
                    const Real yv = y[l * l + mm];
                    for (int c = 0; c < wl; ++c) raw[o + mm * wl + c] += yv * amp[c];
                }
            }
        }
        raw[s.raw] += chi * chi;
    }
    const Real is = Real(1) / sqrt(raw[s.raw] + Real(0.25));
    Real *a0 = w + L.a0, *x = w + L.x, *out = w + L.out;
    for (int c = 0; c < w0; ++c) a0[c] = raw[c] * is;
    for (int k = 0; k < p.angular_size; ++k) x[k] = raw[w0 + k] * is;
    mix_forward(p, x, w + L.z, w + L.inter);
    features_forward(p, a0, w + L.z, w + L.inter, out);
    Real* input = r.input + i * m.net_inputs + s.offset;
    for (int k = 0; k < p.dim; ++k) input[k] = (out[k] - s.mean[k]) * s.inv_std[k];
}

// Message layer backwards, each atom i: dE / d (raw moments, sum chi^2)
// from dE / dm in its input_bar, and the derivatives of its pairs, the
// features of the neighbors held, added to t.
template <class Real>
__global__ void mirap_message_backward(Run<Real> r, Tables<Real> m, Message<Real> s,
                                       Layer<Real> layer) {
    __shared__ double steps[81];
    fill_steps(r.images, steps);
    const std::int64_t i = atom_index();
    if (i >= r.n) return;
    const Program<Real>& p = s.p;
    const Layout& L = r.layout;
    Real* w = r.work + i * L.stride;
    Real *f = w + L.f, *df = w + L.df, *amp = w + L.amp, *damp = w + L.damp;
    Real *y = w + L.y, *dy = w + L.dy, *a0 = w + L.a0, *x = w + L.x, *xb = w + L.xb;
    Real* out = w + L.out;
    const Real4<Real> xi = r.x[i];
    const int ti = static_cast<int>(xi.w), w0 = p.widths[0];
    const Real* raw = layer.raw + i * (s.raw + 1);
    Real* bar = layer.bar + i * (s.raw + 1);
    const Real is = Real(1) / sqrt(raw[s.raw] + Real(0.25));
    for (int c = 0; c < w0; ++c) a0[c] = raw[c] * is;
    for (int k = 0; k < p.angular_size; ++k) x[k] = raw[w0 + k] * is;
    mix_forward(p, x, w + L.z, w + L.inter);
    const Real* qbar = r.input_bar + i * m.net_inputs + s.offset;
    for (int k = 0; k < p.dim; ++k) out[k] = qbar[k] * s.inv_std[k];
    features_backward(p, w + L.z, w + L.inter, out, w + L.zb, w + L.ib, xb);
    Real total = 0;
    for (int c = 0; c < w0; ++c) {
        const Real ab = c < p.scalars ? out[c] : Real(0);
        total += ab * a0[c];
        bar[c] = ab * is;
    }
    for (int k = 0; k < p.angular_size; ++k) {
        total += xb[k] * x[k];
        bar[w0 + k] = xb[k] * is;
    }
    bar[s.raw] = -Real(0.5) * total * is * is;
    for (int k = 0; k < r.counts[i]; ++k) {
        const std::int64_t slot = k * r.n + i;
        const Pair<Real> q = pair_of(r, i, r.indices[slot], steps);
        if (q.r >= s.cutoff) continue;
        const Real u[3] = {q.v[0] / q.r, q.v[1] / q.r, q.v[2] / q.r};
        Real dq, chi, slope;
        message_radial(m, s, ti, q.species, q.r, f, df, amp, damp, dq, chi, slope);
        if (p.l_max > 0) harmonics<Real>(p.l_max, u[0], u[1], u[2], y, dy);
        Real de = Real(2) * bar[s.raw] * chi * slope;
        Real gu[3] = {0, 0, 0};
        const Real* h = layer.h + q.j * s.features;
        for (int c = 0; c < s.channels; ++c) {
            Real eb = c < w0 ? bar[c] : Real(0);
            Real b[3] = {0, 0, 0};
            for (int l = 1; l <= p.l_max; ++l) {
                const int wl = p.widths[l];
                if (c >= wl) continue;
                const int o = w0 + p.angular_offset[l];
                for (int mm = 0; mm < 2 * l + 1; ++mm) {
                    const Real a = bar[o + mm * wl + c];
                    const int iy = l * l + mm;
                    eb += a * y[iy];
                    for (int d = 0; d < 3; ++d) b[d] += a * dy[3 * iy + d];
                }
            }
            de += eb * h[c] * damp[c];
            const Real e = amp[c] * h[c];
            for (int d = 0; d < 3; ++d) gu[d] += e * b[d];
        }
        const Real ud = gu[0] * u[0] + gu[1] * u[1] + gu[2] * u[2];
        for (int d = 0; d < 3; ++d) {
            r.t[d * r.plane + slot] += (gu[d] - ud * u[d]) / q.r + de * dq * u[d];
        }
    }
}

// The feature net of a message layer backwards for atom j: from hbar =
// dE / dh, dE / d input (its first inputs columns) added to xbar; zb work
// space.
template <class Real>
__device__ inline void feature_net_backward(const Message<Real>& s, const Layer<Real>& layer,
                                            std::int64_t j, const Real* hbar, Real* zb,
                                            Real* xbar) {
    const int n1 = s.hidden > 0 ? s.hidden : s.features;
    if (s.hidden > 0) {
        const Real* z1 = layer.z1 + j * n1;
        for (int o = 0; o < s.hidden; ++o) {
            const Real* row = s.w2 + static_cast<std::int64_t>(o) * s.features;
            Real a = 0;
            for (int c = 0; c < s.features; ++c) a += row[c] * hbar[c];
            zb[o] = a * silu_slope(z1[o]);
        }
    } else {
        for (int c = 0; c < s.features; ++c) zb[c] = hbar[c];
    }
    for (int q = 0; q < s.inputs; ++q) {
        const Real* row = s.w1 + static_cast<std::int64_t>(q) * n1;
        Real a = 0;
        for (int o = 0; o < n1; ++o) a += row[o] * zb[o];
        xbar[q] += a;
    }
}

// Message layer: dE / dh of each atom j, the sum of dE_i / dh_j over the
// atoms i whose moments it enters, and from it dE / d input of j; with
// directions (n, 3, features), also g^a_j = sum_i (x_i - x_j)^a dE_i / dh_j.
template <class Real>
__global__ void mirap_feature_bar(Run<Real> r, Tables<Real> m, Message<Real> s,
                                  Layer<Real> layer, Real* directions) {
    __shared__ double steps[81];
    fill_steps(r.images, steps);
    const std::int64_t j = atom_index();
    if (j >= r.n) return;
    const Program<Real>& p = s.p;
    const Layout& L = r.layout;
    Real* w = r.work + j * L.stride;
    Real *f = w + L.f, *df = w + L.df, *amp = w + L.amp, *damp = w + L.damp, *y = w + L.y;
    Real* hbar = w + L.hbar;
    const Real4<Real> xj = r.x[j];
    const int tj = static_cast<int>(xj.w), w0 = p.widths[0];
    Real* g = directions != nullptr ? directions + j * 3 * s.features : nullptr;
    for (int c = 0; c < s.features; ++c) hbar[c] = 0;
    if (g != nullptr) {
        for (int c = 0; c < 3 * s.features; ++c) g[c] = 0;
    }
    for (int k = 0; k < r.counts[j]; ++k) {
        const Pair<Real> q = pair_of(r, j, r.indices[k * r.n + j], steps);  // x_i - x_j
        if (q.r >= s.cutoff) continue;
        Real dq, chi, slope;
        message_radial(m, s, q.species, tj, q.r, f, df, amp, damp, dq, chi, slope);
        if (p.l_max > 0) {  // the harmonics of r_ij = -r_ji
            harmonics<Real>(p.l_max, -q.v[0] / q.r, -q.v[1] / q.r, -q.v[2] / q.r, y, nullptr);
        }
        const Real* bar = layer.bar + q.j * (s.raw + 1);
        for (int c = 0; c < s.channels; ++c) {
            Real eb = c < w0 ? bar[c] : Real(0);
            for (int l = 1; l <= p.l_max; ++l) {
                const int wl = p.widths[l];
                if (c >= wl) continue;
                const int o = w0 + p.angular_offset[l];
                for (int mm = 0; mm < 2 * l + 1; ++mm) eb += bar[o + mm * wl + c] * y[l * l + mm];
            }
            const Real value = eb * amp[c];
            hbar[c] += value;
            if (g != nullptr) {
                for (int a = 0; a < 3; ++a) g[a * s.features + c] += q.v[a] * value;
            }
        }
    }
    feature_net_backward(s, layer, j, hbar, w + L.g, r.input_bar + j * m.net_inputs);
}

// The centroid virials, direction a: from g^a_j the derivatives of each atom
// j by its input, held in xbar (n, net_inputs), then by its pairs into t.
template <class Real>
__global__ void mirap_centroid(Run<Real> r, Tables<Real> m, Message<Real> s, Layer<Real> layer,
                               const Real* directions, int a, Real* xbar) {
    __shared__ double steps[81];
    fill_steps(r.images, steps);
    const std::int64_t j = atom_index();
    if (j >= r.n) return;
    Real* xb = xbar + j * m.net_inputs;
    for (int q = 0; q < m.net_inputs; ++q) xb[q] = 0;
    const Real* g = directions + (j * 3 + a) * s.features;
    feature_net_backward(s, layer, j, g, r.work + j * r.layout.stride + r.layout.g, xb);
    local_backward(r, m, j, xb, steps);
}

// The force of each atom from the derivatives of its pairs and of their
// reverses, and its virial, x_j - x_i times the derivatives of the reverses;
// with row >= 0 (the centroid passes) the force taken from that row of the
// virials instead.
template <class Real>
__global__ void mirap_gather(Run<Real> r, const std::int32_t* reverse, double* forces,
                             double* virials, int row) {
    __shared__ double steps[81];
    fill_steps(r.images, steps);
    const std::int64_t i = atom_index();
    if (i >= r.n) return;
    double force[3] = {0.0, 0.0, 0.0};
    double w[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int k = 0; k < r.counts[i]; ++k) {
        const std::int64_t slot = k * r.n + i;
        const Pair<Real> q = pair_of(r, i, r.indices[slot], steps);
        const std::int64_t back = static_cast<std::int64_t>(reverse[slot]) * r.n + q.j;
        double tji[3];
        for (int a = 0; a < 3; ++a) {
            tji[a] = static_cast<double>(r.t[a * r.plane + back]);
            force[a] += static_cast<double>(r.t[a * r.plane + slot]) - tji[a];
        }
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) w[3 * a + b] += static_cast<double>(q.v[a]) * tji[b];
        }
    }
    if (row >= 0) {
        for (int b = 0; b < 3; ++b) virials[(3 * row + b) * r.n + i] -= force[b];
        return;
    }
    for (int a = 0; a < 3; ++a) forces[3 * i + a] = force[a];
    if (virials != nullptr) {
        for (int k = 0; k < 9; ++k) virials[k * r.n + i] = w[k];
    }
}

// The weights of a layer, (inputs, width) row-major, as (width, inputs).
std::vector<double> transposed(const std::vector<double>& w, int width) {
    if (width == 0) return {};
    const std::size_t inputs = w.size() / static_cast<std::size_t>(width);
    std::vector<double> t(w.size());
    for (std::size_t q = 0; q < inputs; ++q) {
        for (std::size_t o = 0; o < static_cast<std::size_t>(width); ++o) t[o * inputs + q] = w[q * width + o];
    }
    return t;
}

// Device copies of the model's tables, packed into one buffer of numbers and
// one of indices, and the pointers of the views into them.
template <class Real>
class Packed {
public:
    void add(const Real** target, const std::vector<double>& values) {
        if (values.empty()) {
            *target = nullptr;
            return;
        }
        reals_.push_back({target, real_host_.size()});
        real_host_.insert(real_host_.end(), values.begin(), values.end());
    }
    void add(const int** target, const std::vector<int>& values) {
        if (values.empty()) {
            *target = nullptr;
            return;
        }
        ints_.push_back({target, int_host_.size()});
        int_host_.insert(int_host_.end(), values.begin(), values.end());
    }
    void upload() {
        real_.upload(real_host_.data(), real_host_.size());
        int_.upload(int_host_.data(), int_host_.size());
        for (const auto& [target, offset] : reals_) *target = real_.data() + offset;
        for (const auto& [target, offset] : ints_) *target = int_.data() + offset;
        real_host_ = {};
        int_host_ = {};
        reals_ = {};
        ints_ = {};
    }

private:
    std::vector<Real> real_host_;
    std::vector<int> int_host_;
    std::vector<std::pair<const Real**, std::size_t>> reals_;
    std::vector<std::pair<const int**, std::size_t>> ints_;
    Buffer<Real> real_;
    Buffer<int> int_;
};

template <class Real>
void describe(const MirapProgram& source, Program<Real>& p, Packed<Real>& packed) {
    p.l_max = source.l_max;
    for (int l = 0; l <= kMirapMaxL; ++l) {
        p.widths[l] = source.widths[l];
        p.ranks[l] = source.ranks[l];
        p.probe_identity[l] = source.probe_identity[l] ? 1 : 0;
        p.angular_offset[l] = source.angular_offset[l];
        p.mixed_offset[l] = source.mixed_offset[l];
        p.probe_offset[l] = source.probe_offset[l];
        p.mix_start[l] = source.mix_start[l];
        p.probe_start[l] = source.probe_start[l];
    }
    p.angular_size = source.angular_size;
    p.z_size = source.z_size;
    p.dim = source.dim;
    p.scalars = source.scalars;
    p.f_s0 = source.f_s0;
    p.f_sa = source.f_sa;
    p.quads = static_cast<int>(source.quad_f.size());
    p.cubics = static_cast<int>(source.cub_f.size());
    p.inter_terms = static_cast<int>(source.inter_k.size());
    p.inter_size = source.inter_size;
    p.squares = static_cast<int>(source.sq_f.size());
    packed.add(&p.mix, source.mix);
    packed.add(&p.probe, source.probe);
    packed.add(&p.quad_c, source.quad_c);
    packed.add(&p.cub_c, source.cub_c);
    packed.add(&p.inter_c, source.inter_c);
    packed.add(&p.quad_f, source.quad_f);
    packed.add(&p.quad_u, source.quad_u);
    packed.add(&p.quad_v, source.quad_v);
    packed.add(&p.cub_f, source.cub_f);
    packed.add(&p.cub_u, source.cub_u);
    packed.add(&p.cub_v, source.cub_v);
    packed.add(&p.cub_w, source.cub_w);
    packed.add(&p.inter_k, source.inter_k);
    packed.add(&p.inter_u, source.inter_u);
    packed.add(&p.inter_v, source.inter_v);
    packed.add(&p.sq_f, source.sq_f);
    packed.add(&p.sq_k, source.sq_k);
}

// The work space of a thread in its row.
Layout layout_of(const MirapModel& m) {
    int basis = m.basis, z_size = m.z_size, coupled = m.inter_size, angular = m.angular_size;
    int dim = m.dim, w0 = m.widths[0], widest = m.widths[1], features = 0;
    for (const MirapMessage& message : m.messages) {
        features = std::max(features, message.features);
        basis = std::max(basis, message.basis);
        z_size = std::max(z_size, message.readout.z_size);
        coupled = std::max(coupled, message.readout.inter_size);
        angular = std::max(angular, message.readout.angular_size);
        dim = std::max(dim, message.readout.dim);
        w0 = std::max(w0, message.readout.widths[0]);
        widest = std::max(widest, message.channels);
        widest = std::max(widest, message.hidden > 0 ? message.hidden : message.features);
    }
    Layout L{};
    int at = 0;
    const auto take = [&](int size) {
        const int place = at;
        at += std::max(size, 1);
        return place;
    };
    L.f = take(basis);
    L.df = take(basis);
    L.amp = take(widest);
    L.damp = take(widest);
    L.y = take(kMaxHarmonics);
    L.dy = take(3 * kMaxHarmonics);
    L.a0 = take(w0);
    L.a0b = take(w0);
    L.x = take(angular);
    L.xb = take(angular);
    L.z = take(z_size);
    L.zb = take(z_size);
    L.inter = take(coupled);
    L.ib = take(coupled);
    L.out = take(dim);
    L.gb = take(m.types * m.basis);
    L.g = take(widest);
    L.hbar = take(features);
    L.stride = at;
    return L;
}

template <class Real>
class Mirap final : public Potential {
public:
    explicit Mirap(MirapModel model) : model_(std::move(model)) {
        const MirapModel& m = model_;
        cutoff_ = m.cutoff();
        layout_ = layout_of(m);
        Tables<Real>& t = tables_;
        describe(m, t.p, packed_);
        t.types = m.types;
        t.basis = m.basis;
        t.net_inputs = m.net_inputs;
        t.layers = m.layers;
        for (int n = 0; n < kMirapMaxLayers; ++n) {
            t.neurons[n] = n < m.layers ? m.neurons[n] : 0;
            packed_.add(&t.weights[n], m.weights[n]);
            packed_.add(&t.weights_t[n], transposed(m.weights[n], n < m.layers ? m.neurons[n] : 0));
            packed_.add(&t.biases[n], m.biases[n]);
        }
        packed_.add(&t.rc_radial, m.rc_radial_pair);
        packed_.add(&t.rc_angular, m.rc_angular_pair);
        packed_.add(&t.coef_radial, m.coef_radial);
        packed_.add(&t.coef_angular, m.coef_angular);
        packed_.add(&t.q_mean, m.q_mean);
        packed_.add(&t.q_inv_std, m.q_inv_std);
        packed_.add(&t.w_out, m.w_out);
        packed_.add(&t.e_ref, m.e_ref);
        packed_.add(&t.linear, m.linear);
        packed_.add(&t.zbl, m.zbl);
        packed_.add(&t.takeover, m.takeover);
        messages_.resize(m.messages.size());
        for (std::size_t k = 0; k < m.messages.size(); ++k) {
            const MirapMessage& source = m.messages[k];
            Message<Real>& s = messages_[k];
            describe(source.readout, s.p, packed_);
            s.cutoff = static_cast<Real>(source.cutoff);
            s.basis = source.basis;
            s.channels = source.channels;
            s.raw = source.raw;
            s.hidden = source.hidden;
            s.features = source.features;
            s.inputs = source.inputs;
            s.offset = source.offset;
            packed_.add(&s.coef, source.coef);
            packed_.add(&s.w1, source.w1);
            packed_.add(&s.b1, source.b1);
            packed_.add(&s.w2, source.w2);
            packed_.add(&s.mean, source.mean);
            packed_.add(&s.inv_std, source.inv_std);
        }
        packed_.upload();
        layers_ = std::make_unique<LayerBuffers[]>(m.messages.size());
    }

    double cutoff() const override { return cutoff_; }
    int species() const override { return model_.types; }

    void compute(Atoms& atoms, Neighbors& neighbors, const Box& box, bool energy, bool virial,
                 bool atomic) override {
        (void)energy;  // the energies come with the forces
        (void)atomic;  // the virial of each atom is that of the processor
        Atoms::Impl& a = atoms.impl();
        Neighbors::Impl& l = neighbors.impl();
        if (l.n != a.n || l.builds == 0 || l.cutoff + 1e-12 < cutoff_) {
            throw std::logic_error("the neighbor list does not fit the atoms or the cutoff");
        }
        if (a.active() != a.n) {
            throw std::invalid_argument("MIRAP on the device takes no ghost atoms");
        }
        const MirapModel& m = model_;
        const std::int64_t n = a.n;
        const auto un = static_cast<std::size_t>(n);
        const std::int64_t plane = static_cast<std::int64_t>(l.most) * n;
        const int local_raw = m.angular_size + 2 + m.types * m.basis;
        work_.resize(un * layout_.stride);
        raw_.resize(un * local_raw);
        input_.resize(un * m.net_inputs);
        input_bar_.resize(un * m.net_inputs);
        input_bar_.zero();
        t_.resize(3 * static_cast<std::size_t>(plane));
        t_.zero();
        if (virial) a.virials.resize(9 * un);
        const Run<Real> r{n,
                          plane,
                          l.local<Real>(a, box),
                          l.local<double>(a, box),
                          l.steps<double>(box),
                          l.indices.data(),
                          l.counts.data(),
                          work_.data(),
                          raw_.data(),
                          local_raw,
                          input_.data(),
                          input_bar_.data(),
                          t_.data(),
                          layout_};
        std::vector<Layer<Real>> views(m.messages.size());
        for (std::size_t k = 0; k < m.messages.size(); ++k) {
            const MirapMessage& s = m.messages[k];
            const auto n1 = static_cast<std::size_t>(s.hidden > 0 ? s.hidden : s.features);
            LayerBuffers& b = layers_[k];
            b.z1.resize(un * n1);
            b.h.resize(un * s.features);
            b.raw.resize(un * (s.raw + 1));
            b.bar.resize(un * (s.raw + 1));
            views[k] = {b.z1.data(), b.h.data(), b.raw.data(), b.bar.data()};
        }
        const bool centroid = virial && m.messages.size() == 1;
        if (centroid) directions_.resize(un * 3 * m.messages[0].features);
        const unsigned g = blocks(n);
        const Tables<Real>& t = tables_;
        mirap_local_forward<Real><<<g, kBlock>>>(r, t);
        MDAPY_LAUNCHED();
        for (std::size_t k = 0; k < views.size(); ++k) {
            mirap_message_features<Real><<<g, kBlock>>>(r, t, messages_[k], views[k]);
            MDAPY_LAUNCHED();
            mirap_message_forward<Real><<<g, kBlock>>>(r, t, messages_[k], views[k]);
            MDAPY_LAUNCHED();
        }
        fit(r, a.energies.data());
        for (std::size_t k = views.size(); k-- > 0;) {
            mirap_message_backward<Real><<<g, kBlock>>>(r, t, messages_[k], views[k]);
            MDAPY_LAUNCHED();
            mirap_feature_bar<Real><<<g, kBlock>>>(r, t, messages_[k], views[k],
                                                   centroid ? directions_.data() : nullptr);
            MDAPY_LAUNCHED();
        }
        mirap_local_backward<Real><<<g, kBlock>>>(r, t);
        MDAPY_LAUNCHED();
        const std::int32_t* reverse = l.reversed();
        double* virials = virial ? a.virials.data() : nullptr;
        mirap_gather<Real><<<g, kBlock>>>(r, reverse, a.forces.data(), virials, -1);
        MDAPY_LAUNCHED();
        if (centroid) {
            // E_i depends on h_j, h_j on the pairs (j, k): with g^a_j =
            // sum_i (x_i - x_j)^a dE_i / dh_j and Phi^a = sum_j g^a_j . h_j,
            // the virial of each atom k gains -F^a_k, F^a = -dPhi^a / dx, in
            // row a; input_bar, done with, holds dPhi^a / d input
            for (int row = 0; row < 3; ++row) {
                t_.zero();
                mirap_centroid<Real><<<g, kBlock>>>(r, t, messages_[0], views[0],
                                                    directions_.data(), row, input_bar_.data());
                MDAPY_LAUNCHED();
                mirap_gather<Real><<<g, kBlock>>>(r, reverse, nullptr, virials, row);
                MDAPY_LAUNCHED();
            }
        }
        a.has_energies = true;
        a.has_virials = virial;
    }

private:
    struct LayerBuffers {
        Buffer<Real> z1, h, raw, bar;
    };

    MirapModel model_;
    double cutoff_ = 0.0;
    Layout layout_{};
    Packed<Real> packed_;
    Tables<Real> tables_{};
    std::vector<Message<Real>> messages_;
    std::unique_ptr<LayerBuffers[]> layers_;
    // The fitting net: z of each layer, (n, width), then dE / dz in its place;
    // the energies of the atoms, dE / d input into input_bar and the
    // derivatives of ZBL into t.
    void fit(const Run<Real>& r, double* energies) {
        const MirapModel& m = model_;
        const Tables<Real>& t = tables_;
        const std::int64_t n = r.n;
        std::size_t size = 0;
        for (int k = 0; k < m.layers; ++k) size += static_cast<std::size_t>(m.neurons[k]);
        fit_.resize(static_cast<std::size_t>(n) * size);
        Real* z[kMirapMaxLayers];
        z[0] = fit_.data();
        for (int k = 1; k < m.layers; ++k) z[k] = z[k - 1] + n * m.neurons[k - 1];
        product(n, m.neurons[0], m.net_inputs, r.input, t.weights[0], Unchanged{},
                   AddBias<Real>{z[0], t.biases[0], r.x, m.neurons[0], true});
        for (int k = 1; k < m.layers; ++k) {
            product(n, m.neurons[k], m.neurons[k - 1], z[k - 1], t.weights[k], Activated{},
                       AddBias<Real>{z[k], t.biases[k], r.x, m.neurons[k], false});
        }
        mirap_fit_top<Real><<<blocks(kLanes * n), kBlock>>>(r, t, z[m.layers - 1], energies);
        MDAPY_LAUNCHED();
        if (!m.zbl.empty()) {
            mirap_zbl<Real><<<blocks(n), kBlock>>>(r, t, energies);
            MDAPY_LAUNCHED();
        }
        for (int k = m.layers - 1; k > 0; --k) {
            product(n, m.neurons[k - 1], m.neurons[k], z[k], t.weights_t[k], Unchanged{},
                       BySlope<Real>{z[k - 1], m.neurons[k - 1]});
        }
        product(n, m.net_inputs, m.neurons[0], z[0], t.weights_t[0], Unchanged{},
                   ToInputs<Real>{r.input_bar, t.linear, r.x, m.net_inputs});
    }

    Buffer<Real> work_, raw_, input_, input_bar_, t_, directions_, fit_;
};

}  // namespace

std::unique_ptr<Potential> make_mirap(const calculators::MirapModel& model, Precision precision) {
    if (precision == Precision::Mixed) {
        return std::make_unique<Mirap<float>>(model);
    }
    return std::make_unique<Mirap<double>>(model);
}

}  // namespace mdapy::cuda
