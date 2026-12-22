// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// MIRAP potentials on the processor, in double precision. Each atom gathers
// the derivatives t_p = dE / dr_p of the energy by the vector of each of its
// pairs p, and the forces come from them and those of the reverse pairs.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "calculators/many_body.h"
#include "calculators/mirap.h"
#include "neighbor/frame.h"

namespace mdapy::calculators {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kSqrt2 = 1.41421356237309504880;
constexpr int kMaxHarmonics = (kMirapMaxL + 1) * (kMirapMaxL + 1);

double silu(double z) { return z / (1.0 + std::exp(-z)); }

// d silu / dz
double silu_slope(double z) {
    const double s = 1.0 / (1.0 + std::exp(-z));
    return s * (1.0 + z * (1.0 - s));
}

// The cosine envelope 0.5 cos(pi r / rc) + 0.5 and its slope.
void envelope(double r, double rc, double& chi, double& slope) {
    if (r >= rc) {
        chi = slope = 0.0;
        return;
    }
    const double a = kPi * r / rc;
    chi = 0.5 * std::cos(a) + 0.5;
    slope = -0.5 * kPi * std::sin(a) / rc;
}

// f_k = (T_k(y) + 1) / 2, y = 2 (r / rc - 1)^2 - 1, and df_k / dr.
void chebyshev(double r, double rc, int count, double* f, double* df) {
    const double t = r / rc - 1.0;
    const double y = 2.0 * t * t - 1.0;
    const double dy = 4.0 * t / rc;
    double previous = 1.0, current = y, d_previous = 0.0, d_current = 1.0;
    f[0] = 1.0;
    df[0] = 0.0;
    if (count > 1) {
        f[1] = 0.5 * (y + 1.0);
        df[1] = 0.5 * dy;
    }
    for (int k = 2; k < count; ++k) {
        const double next = 2.0 * y * current - previous;
        const double d_next = 2.0 * current + 2.0 * y * d_current - d_previous;
        f[k] = 0.5 * (next + 1.0);
        df[k] = 0.5 * d_next * dy;
        previous = current;
        current = next;
        d_previous = d_current;
        d_current = d_next;
    }
}

// The ZBL takeover: below r_out of the window of the pair its radial
// functions see r_eff = r_out - w q(t), q = t - t^3 + t^4 / 2,
// t = min((r_out - r) / w, 1), w = (r_out - r_in) / 2; dq = dr_eff / dr.
double effective(const std::vector<double>& takeover, std::size_t pair, double r, double& dq) {
    dq = 1.0;
    if (takeover.empty()) {
        return r;
    }
    const double high = takeover[2 * pair + 1];
    if (r >= high) {
        return r;
    }
    const double w = 0.5 * (high - takeover[2 * pair]), t = (high - r) / w;
    if (t >= 1.0) {
        dq = 0.0;
        return high - 0.5 * w;
    }
    const double t2 = t * t;
    dq = 1.0 - t2 * (3.0 - 2.0 * t);
    return high - w * (t - t2 * (t - 0.5 * t2));
}

// Schmidt-normalized real harmonics of the unit vector u, degrees 0..l_max,
// at l^2 + l + m (cosine) and l^2 + l - m (sine); dy (may be null) the
// gradients of the polynomials in u, whose tangential part alone is used.
void harmonics(int l_max, double ux, double uy, double uz, double* y, double* dy) {
    double cm[kMirapMaxL + 1], sm[kMirapMaxL + 1], cx[kMirapMaxL + 1], cy[kMirapMaxL + 1];
    double sx[kMirapMaxL + 1], sy[kMirapMaxL + 1];
    cm[0] = 1.0;
    sm[0] = cx[0] = cy[0] = sx[0] = sy[0] = 0.0;
    for (int m = 0; m < l_max; ++m) {
        cm[m + 1] = ux * cm[m] - uy * sm[m];
        sm[m + 1] = ux * sm[m] + uy * cm[m];
        cx[m + 1] = cm[m] + ux * cx[m] - uy * sx[m];
        cy[m + 1] = ux * cy[m] - sm[m] - uy * sy[m];
        sx[m + 1] = sm[m] + ux * sx[m] + uy * cx[m];
        sy[m + 1] = ux * sy[m] + cm[m] + uy * cy[m];
    }
    for (int m = 0; m <= l_max; ++m) {
        double factorial = 1.0;  // (2m - 1)!!
        for (int k = 1; k < 2 * m; k += 2) {
            factorial *= k;
        }
        double q1 = factorial, dq1 = 0.0, q2 = 0.0, dq2 = 0.0;
        for (int l = m; l <= l_max; ++l) {
            double q, dq;
            if (l == m) {
                q = q1;
                dq = dq1;
            } else if (l == m + 1) {
                q = (2 * m + 1) * uz * q1;
                dq = (2 * m + 1) * (q1 + uz * dq1);
            } else {
                q = ((2 * l - 1) * uz * q1 - (l + m - 1) * q2) / (l - m);
                dq = ((2 * l - 1) * (q1 + uz * dq1) - (l + m - 1) * dq2) / (l - m);
            }
            if (l > m) {
                q2 = q1;
                dq2 = dq1;
                q1 = q;
                dq1 = dq;
            }
            // sqrt((m == 0 ? 1 : 2) (l - m)! / (l + m)!)
            double ratio = 1.0;
            for (int k = l - m + 1; k <= l + m; ++k) {
                ratio /= k;
            }
            const double norm = std::sqrt((m == 0 ? 1.0 : 2.0) * ratio);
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

// The mixed moments and probes z (z_size) and the coupled components inter
// (inter_size) of the normalized angular moments x of a readout.
void mix_forward(const MirapProgram& p, const double* x, double* z, double* inter) {
    for (int l = 1; l <= p.l_max; ++l) {
        const int w = p.widths[l], xo = p.angular_offset[l], zo = p.mixed_offset[l];
        const double* mix = p.mix.data() + p.mix_start[l];
        for (int m = 0; m < 2 * l + 1; ++m) {
            const double* xm = x + xo + m * w;
            for (int c2 = 0; c2 < w; ++c2) {
                double s = xm[c2];
                for (int c = 0; c < w; ++c) {
                    s += xm[c] * mix[c * w + c2];
                }
                z[zo + m * w + c2] = s;
            }
        }
        if (!p.probe_identity[l]) {
            const int k_count = p.ranks[l], po = p.probe_offset[l];
            const double* probe = p.probe.data() + p.probe_start[l];
            for (int m = 0; m < 2 * l + 1; ++m) {
                for (int k = 0; k < k_count; ++k) {
                    double s = 0.0;
                    for (int c = 0; c < w; ++c) {
                        s += z[zo + m * w + c] * probe[c * k_count + k];
                    }
                    z[po + m * k_count + k] = s;
                }
            }
        }
    }
    std::fill(inter, inter + p.inter_size, 0.0);
    for (std::size_t t = 0; t < p.inter_k.size(); ++t) {
        inter[p.inter_k[t]] += p.inter_c[t] * z[p.inter_u[t]] * z[p.inter_v[t]];
    }
}

// The features (dim) of a readout but the coordination ones (left 0), the
// scalars from a0.
void features_forward(const MirapProgram& p, const double* a0, const double* z,
                      const double* inter, double* out) {
    std::fill(out, out + p.dim, 0.0);
    std::copy(a0, a0 + p.scalars, out);
    for (std::size_t t = 0; t < p.quad_f.size(); ++t) {
        out[p.quad_f[t]] += p.quad_c[t] * z[p.quad_u[t]] * z[p.quad_v[t]];
    }
    for (std::size_t t = 0; t < p.cub_f.size(); ++t) {
        out[p.cub_f[t]] += p.cub_c[t] * z[p.cub_u[t]] * z[p.cub_v[t]] * z[p.cub_w[t]];
    }
    for (std::size_t t = 0; t < p.sq_f.size(); ++t) {
        const double v = inter[p.sq_k[t]];
        out[p.sq_f[t]] += v * v;
    }
}

// The readout backwards: from ob = dE / d features to xb = dE / dx of the
// normalized angular moments; zb (z_size) and ib (inter_size) work space.
void features_backward(const MirapProgram& p, const double* z, const double* inter,
                       const double* ob, double* zb, double* ib, double* xb) {
    std::fill(zb, zb + p.z_size, 0.0);
    std::fill(ib, ib + p.inter_size, 0.0);
    for (std::size_t t = 0; t < p.quad_f.size(); ++t) {
        const double w = p.quad_c[t] * ob[p.quad_f[t]];
        const int u = p.quad_u[t], v = p.quad_v[t];
        const double zu = z[u], zv = z[v];
        zb[u] += w * zv;
        zb[v] += w * zu;
    }
    for (std::size_t t = 0; t < p.cub_f.size(); ++t) {
        const double w = p.cub_c[t] * ob[p.cub_f[t]];
        const int u = p.cub_u[t], v = p.cub_v[t], s = p.cub_w[t];
        const double zu = z[u], zv = z[v], zs = z[s];
        zb[u] += w * zv * zs;
        zb[v] += w * zu * zs;
        zb[s] += w * zu * zv;
    }
    for (std::size_t t = 0; t < p.sq_f.size(); ++t) {
        const int k = p.sq_k[t];
        ib[k] += 2.0 * ob[p.sq_f[t]] * inter[k];
    }
    for (std::size_t t = 0; t < p.inter_k.size(); ++t) {
        const double w = p.inter_c[t] * ib[p.inter_k[t]];
        const int u = p.inter_u[t], v = p.inter_v[t];
        const double zu = z[u], zv = z[v];
        zb[u] += w * zv;
        zb[v] += w * zu;
    }
    for (int l = 1; l <= p.l_max; ++l) {
        const int w = p.widths[l], xo = p.angular_offset[l], zo = p.mixed_offset[l];
        const double* mix = p.mix.data() + p.mix_start[l];
        if (!p.probe_identity[l]) {
            const int k_count = p.ranks[l], po = p.probe_offset[l];
            const double* probe = p.probe.data() + p.probe_start[l];
            for (int m = 0; m < 2 * l + 1; ++m) {
                for (int c = 0; c < w; ++c) {
                    double s = 0.0;
                    for (int k = 0; k < k_count; ++k) {
                        s += zb[po + m * k_count + k] * probe[c * k_count + k];
                    }
                    zb[zo + m * w + c] += s;
                }
            }
        }
        for (int m = 0; m < 2 * l + 1; ++m) {
            const double* zm = zb + zo + m * w;
            for (int c = 0; c < w; ++c) {
                double s = zm[c];
                for (int c2 = 0; c2 < w; ++c2) {
                    s += mix[c * w + c2] * zm[c2];
                }
                xb[xo + m * w + c] = s;
            }
        }
    }
}

// The upper triangle of the products of w vectors of size components, x [c]
// apart by stride and their components by step: features g x_c . x_c' and,
// backwards, from their derivatives f those of the vectors, added to xb.
double* products_forward(const double* x, int w, int size, int stride, int step, double* out) {
    for (int c = 0; c < w; ++c) {
        for (int d = c; d < w; ++d) {
            double s = 0.0;
            for (int k = 0; k < size; ++k) {
                s += x[c * stride + k * step] * x[d * stride + k * step];
            }
            *out++ = c == d ? s : kSqrt2 * s;
        }
    }
    return out;
}

const double* products_backward(const double* x, int w, int size, int stride, int step,
                                const double* f, double* xb) {
    for (int c = 0; c < w; ++c) {
        for (int d = c; d < w; ++d) {
            const double g = (c == d ? 1.0 : kSqrt2) * *f++;
            for (int k = 0; k < size; ++k) {
                xb[c * stride + k * step] += g * x[d * stride + k * step];
                xb[d * stride + k * step] += g * x[c * stride + k * step];
            }
        }
    }
    return f;
}

// The products m^a m^b: xx yy zz yz xz xy.
void squares(const double* m, double* q) {
    q[0] = m[0] * m[0];
    q[1] = m[1] * m[1];
    q[2] = m[2] * m[2];
    q[3] = m[1] * m[2];
    q[4] = m[0] * m[2];
    q[5] = m[0] * m[1];
}

// The vector Q v of a symmetric matrix Q as squares() orders it.
void symmetric_times(const double* q, const double* v, double* out) {
    out[0] = q[0] * v[0] + q[5] * v[1] + q[4] * v[2];
    out[1] = q[5] * v[0] + q[1] * v[1] + q[3] * v[2];
    out[2] = q[4] * v[0] + q[3] * v[1] + q[2] * v[2];
}

// b^l [M][c] = sum_a m^a B^l [M][c][a] of the normalized sums x of degree l.
void along_moment(const double* x, int size, const double* m, double* b) {
    for (int k = 0; k < size; ++k) {
        b[k] = x[3 * k] * m[0] + x[3 * k + 1] * m[1] + x[3 * k + 2] * m[2];
    }
}

// The spin features of an atom of moment m (see MirapSpin) from its normalized
// sums x and geometric moments a (of the readout p); b: work space.
void spin_forward(const MirapSpin& s, const MirapProgram& p, const double* m, const double* x,
                  const double* a, double* b, double* out) {
    const double m2 = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
    *out++ = m2;
    *out++ = m2 * m2;
    const int w0 = s.widths[0];
    along_moment(x, w0, m, out);
    out = products_forward(x, w0, 3, 3, 1, out + w0);
    const double* q = x + 3 * w0;
    for (int c = 0; c < s.quadrupole; ++c) {
        const double* qc = q + 6 * c;
        double v[3];
        symmetric_times(qc, m, v);
        out[c] = qc[0] + qc[1] + qc[2];
        out[s.quadrupole + c] = m[0] * v[0] + m[1] * v[1] + m[2] * v[2];
    }
    out += 2 * s.quadrupole;
    for (int l = 1; l <= s.l_max; ++l) {
        const int w = s.widths[l], orders = 2 * l + 1, wa = p.widths[l];
        const double* xl = x + s.offset[l];
        const double* al = a + p.angular_offset[l];
        along_moment(xl, orders * w, m, b);
        for (int c = 0; c < w; ++c) {
            for (int d = c; d < w; ++d) {
                double sum = 0.0;
                for (int k = 0; k < orders; ++k) {
                    const double *u = xl + 3 * (k * w + c), *v = xl + 3 * (k * w + d);
                    sum += u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
                }
                *out++ = c == d ? sum : kSqrt2 * sum;
            }
        }
        out = products_forward(b, w, orders, 1, w, out);
        for (int c = 0; c < w; ++c) {
            for (int d = 0; d < s.geometric[l]; ++d) {
                double sum = 0.0;
                for (int k = 0; k < orders; ++k) {
                    sum += b[k * w + c] * al[k * wa + d];
                }
                *out++ = sum;
            }
        }
    }
}

// The spin features backwards: from f = dE / d features, dE / dx into xb (set),
// dE / da added to ab, and the part of dE / dm through the atom's own moment
// into mb (set); b, bb: work space.
void spin_backward(const MirapSpin& s, const MirapProgram& p, const double* m, const double* x,
                   const double* a, const double* f, double* b, double* bb, double* xb, double* ab,
                   double* mb) {
    std::fill(xb, xb + s.raw, 0.0);
    const double m2 = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
    const double own = 2.0 * f[0] + 4.0 * m2 * f[1];
    for (int d = 0; d < 3; ++d) {
        mb[d] = own * m[d];
    }
    f += 2;
    const int w0 = s.widths[0];
    for (int c = 0; c < w0; ++c) {
        for (int d = 0; d < 3; ++d) {
            mb[d] += f[c] * x[3 * c + d];
            xb[3 * c + d] += f[c] * m[d];
        }
    }
    f = products_backward(x, w0, 3, 3, 1, f + w0, xb);
    double mm[6];
    squares(m, mm);
    for (int c = 0; c < s.quadrupole; ++c) {
        const double* qc = x + 3 * w0 + 6 * c;
        double* qb = xb + 3 * w0 + 6 * c;
        const double trace = f[c], along = f[s.quadrupole + c];
        double v[3];
        symmetric_times(qc, m, v);
        for (int d = 0; d < 3; ++d) {
            mb[d] += 2.0 * along * v[d];
            qb[d] += trace + along * mm[d];
            qb[3 + d] += 2.0 * along * mm[3 + d];
        }
    }
    f += 2 * s.quadrupole;
    for (int l = 1; l <= s.l_max; ++l) {
        const int w = s.widths[l], orders = 2 * l + 1, wa = p.widths[l];
        const double* xl = x + s.offset[l];
        double* xlb = xb + s.offset[l];
        const double* al = a + p.angular_offset[l];
        double* alb = ab + p.angular_offset[l];
        along_moment(xl, orders * w, m, b);
        std::fill(bb, bb + orders * w, 0.0);
        for (int c = 0; c < w; ++c) {
            for (int d = c; d < w; ++d) {
                const double g = (c == d ? 1.0 : kSqrt2) * *f++;
                for (int k = 0; k < orders; ++k) {
                    const int u = 3 * (k * w + c), v = 3 * (k * w + d);
                    for (int e = 0; e < 3; ++e) {
                        xlb[u + e] += g * xl[v + e];
                        xlb[v + e] += g * xl[u + e];
                    }
                }
            }
        }
        f = products_backward(b, w, orders, 1, w, f, bb);
        for (int c = 0; c < w; ++c) {
            for (int d = 0; d < s.geometric[l]; ++d) {
                const double g = *f++;
                for (int k = 0; k < orders; ++k) {
                    bb[k * w + c] += g * al[k * wa + d];
                    alb[k * wa + d] += g * b[k * w + c];
                }
            }
        }
        for (int k = 0; k < orders * w; ++k) {
            for (int e = 0; e < 3; ++e) {
                xlb[3 * k + e] += bb[k] * m[e];
                mb[e] += bb[k] * xl[3 * k + e];
            }
        }
    }
}

// The work space of one thread.
struct Work {
    std::vector<double> f, df, amp, damp, y, dy, a0, x, z, inter, out, zb, ib, xb, a0b, gb;
    std::vector<double> act[kMirapMaxLayers], pre[kMirapMaxLayers], g, gin, hbar;
    // of the magnetic moments: amplitudes, sums, their derivatives, b^l
    std::vector<double> sa, sda, sx, sxb, sb, sbb;

    explicit Work(const MirapModel& m) {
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
        int net = m.net_inputs;
        for (int n = 0; n < m.layers; ++n) {
            act[n].resize(static_cast<std::size_t>(m.neurons[n]));
            pre[n].resize(static_cast<std::size_t>(m.neurons[n]));
            net = std::max(net, m.neurons[n]);
        }
        f.resize(static_cast<std::size_t>(basis));
        df.resize(f.size());
        amp.resize(static_cast<std::size_t>(widest));
        damp.resize(amp.size());
        y.resize(kMaxHarmonics);
        dy.resize(3 * kMaxHarmonics);
        a0.resize(static_cast<std::size_t>(std::max(w0, 1)));
        a0b.resize(a0.size());
        x.resize(static_cast<std::size_t>(std::max(angular, 1)));
        xb.resize(x.size());
        z.resize(static_cast<std::size_t>(std::max(z_size, 1)));
        zb.resize(z.size());
        inter.resize(static_cast<std::size_t>(std::max(coupled, 1)));
        ib.resize(inter.size());
        out.resize(static_cast<std::size_t>(std::max(dim, 1)));
        gb.resize(static_cast<std::size_t>(m.types) * m.basis);
        g.resize(static_cast<std::size_t>(std::max(net, widest)));
        gin.resize(g.size());
        hbar.resize(static_cast<std::size_t>(features));
        const MirapSpin& s = m.spin;
        if (s.features) {
            sa.resize(static_cast<std::size_t>(std::max(s.widths[0] + s.quadrupole, s.widths[1])));
            sda.resize(sa.size());
            sx.resize(static_cast<std::size_t>(s.raw));
            sxb.resize(sx.size());
            int size = 1;
            for (int l = 1; l <= s.l_max; ++l) {
                size = std::max(size, (2 * l + 1) * s.widths[l]);
            }
            sb.resize(static_cast<std::size_t>(size));
            sbb.resize(sb.size());
        }
    }
};

class Mirap {
public:
    Mirap(const MirapModel& m, std::int64_t n, const std::int32_t* species, const double* positions,
          const double* matrix, const std::int64_t* offsets, const index_t* neighbors,
          const std::int8_t* shifts, const double* moments)
        : m_(m), species_(species), positions_(positions), matrix_(matrix),
          offsets_(offsets), neighbors_(neighbors), shifts_(shifts), moments_(moments) {
        spin_raw_ = m.angular_size + 2 + m.types * m.basis;
        local_raw_ = spin_raw_ + m.spin.raw;
        raw_.resize(static_cast<std::size_t>(n) * local_raw_);
        input_.resize(static_cast<std::size_t>(n) * m.net_inputs);
        input_bar_.resize(input_.size());
        for (const MirapMessage& message : m.messages) {
            Layer layer;
            const int n1 = message.hidden > 0 ? message.hidden : message.features;
            layer.z1.resize(static_cast<std::size_t>(n) * n1);
            layer.h.resize(static_cast<std::size_t>(n) * message.features);
            layer.raw.resize(static_cast<std::size_t>(n) * (message.raw + 1));
            layer.bar.resize(layer.raw.size());
            layers_.push_back(std::move(layer));
        }
    }

    // pair p of atom i: its vector and length
    double vector(std::int64_t i, std::int64_t p, double* v) const {
        const double r2 = neighbor::pair_vector(
            positions_ + 3 * i, positions_ + 3 * static_cast<std::int64_t>(neighbors_[p]),
            shifts_ + 3 * p, matrix_, v);
        return std::sqrt(r2);
    }

    // The amplitudes chi sum_k C_kc f_k (channels) of one table of the spin
    // section at the distance re, with the functions of the cutoff rc, into
    // w.sa and their slopes into w.sda.
    void spin_radial(const double* coef, int channels, double re, double rc, Work& w) const {
        double chi, slope;
        envelope(re, rc, chi, slope);
        chebyshev(re, rc, m_.basis, w.f.data(), w.df.data());
        for (int c = 0; c < channels; ++c) {
            double v = 0.0, dv = 0.0;
            for (int k = 0; k < m_.basis; ++k) {
                v += w.f[static_cast<std::size_t>(k)] * coef[k * channels + c];
                dv += w.df[static_cast<std::size_t>(k)] * coef[k * channels + c];
            }
            w.sa[static_cast<std::size_t>(c)] = chi * v;
            w.sda[static_cast<std::size_t>(c)] = slope * v + chi * dv;
        }
    }

    // The pair's terms of the sums of the magnetic moments, added to raw: of
    // the radial list, and of the angular one with its harmonics in w.y.
    void spin_radial_sums(std::size_t pair, double re, double rc, const double* mj, Work& w,
                          double* raw) const {
        const MirapSpin& s = m_.spin;
        const int channels = s.widths[0] + s.quadrupole;
        spin_radial(&s.coef_radial[pair * m_.basis * channels], channels, re, rc, w);
        for (int c = 0; c < s.widths[0]; ++c) {
            for (int a = 0; a < 3; ++a) {
                raw[3 * c + a] += w.sa[static_cast<std::size_t>(c)] * mj[a];
            }
        }
        double mm[6];
        squares(mj, mm);
        for (int c = 0; c < s.quadrupole; ++c) {
            const double v = w.sa[static_cast<std::size_t>(s.widths[0] + c)];
            for (int k = 0; k < 6; ++k) {
                raw[3 * s.widths[0] + 6 * c + k] += v * mm[k];
            }
        }
    }

    void spin_angular_sums(std::size_t pair, double re, double rc, const double* mj, Work& w,
                           double* raw) const {
        const MirapSpin& s = m_.spin;
        spin_radial(&s.coef_angular[pair * m_.basis * s.widths[1]], s.widths[1], re, rc, w);
        for (int l = 1; l <= s.l_max; ++l) {
            const int wl = s.widths[l];
            for (int mm = 0; mm < 2 * l + 1; ++mm) {
                const double yv = w.y[static_cast<std::size_t>(l * l + mm)];
                double* row = raw + s.offset[l] + 3 * mm * wl;
                for (int c = 0; c < wl; ++c) {
                    const double v = yv * w.sa[static_cast<std::size_t>(c)];
                    for (int a = 0; a < 3; ++a) {
                        row[3 * c + a] += v * mj[a];
                    }
                }
            }
        }
    }

    // The normalized sums of the magnetic moments of atom i, into w.sx.
    void spin_state(std::int64_t i, Work& w, double s0, double sa) const {
        const MirapSpin& s = m_.spin;
        const double* raw = &raw_[static_cast<std::size_t>(i) * local_raw_ + spin_raw_];
        const int radial = 3 * s.widths[0] + 6 * s.quadrupole;
        for (int k = 0; k < s.raw; ++k) {
            w.sx[static_cast<std::size_t>(k)] = raw[k] / (k < radial ? s0 : sa);
        }
    }

    // The descriptor sums of atom i: [X (angular_size) | sum chi^2 radial |
    // angular | radial sums of each element (types basis) | those of the
    // magnetic moments (spin.raw)].
    void local_sums(std::int64_t i, Work& w) {
        const MirapModel& m = m_;
        const int ti = species_[i], t = m.types, kr = m.basis, wa = m.widths[1];
        double* raw = &raw_[static_cast<std::size_t>(i) * local_raw_];
        std::fill(raw, raw + local_raw_, 0.0);
        double* sums = raw + m.angular_size + 2;
        double d0 = 0.0, da = 0.0;
        for (std::int64_t p = offsets_[i]; p < offsets_[i + 1]; ++p) {
            double v[3];
            const double r = vector(i, p, v);
            const int tj = species_[neighbors_[p]];
            const auto pair = static_cast<std::size_t>(ti * t + tj);
            const double rcr = m.rc_radial_pair[pair], rca = m.rc_angular_pair[pair];
            if (r >= rcr && r >= rca) {
                continue;
            }
            double dq, chi, slope;
            const double re = effective(m.takeover, pair, r, dq);
            if (r < rcr) {
                envelope(re, rcr, chi, slope);
                chebyshev(re, rcr, kr, w.f.data(), w.df.data());
                for (int k = 0; k < kr; ++k) {
                    sums[tj * kr + k] += chi * w.f[static_cast<std::size_t>(k)];
                }
                d0 += chi * chi;
                const double rcs = std::min(rcr, m.spin.cutoff);
                if (m.spin.features && re < rcs) {
                    spin_radial_sums(pair, re, rcs, moments_ + 3 * static_cast<std::int64_t>(neighbors_[p]),
                                     w, raw + spin_raw_);
                }
            }
            if (r < rca) {
                envelope(re, rca, chi, slope);
                chebyshev(re, rca, kr, w.f.data(), w.df.data());
                const double* coef = &m.coef_angular[pair * kr * wa];
                for (int c = 0; c < wa; ++c) {
                    double s = 0.0;
                    for (int k = 0; k < kr; ++k) {
                        s += w.f[static_cast<std::size_t>(k)] * coef[k * wa + c];
                    }
                    w.amp[static_cast<std::size_t>(c)] = chi * s;
                }
                harmonics(m.l_max, v[0] / r, v[1] / r, v[2] / r, w.y.data(), nullptr);
                for (int l = 1; l <= m.l_max; ++l) {
                    const int wl = m.widths[l], xo = m.angular_offset[l];
                    for (int mm = 0; mm < 2 * l + 1; ++mm) {
                        const double yv = w.y[static_cast<std::size_t>(l * l + mm)];
                        for (int c = 0; c < wl; ++c) {
                            raw[xo + mm * wl + c] += yv * w.amp[static_cast<std::size_t>(c)];
                        }
                    }
                }
                da += chi * chi;
                const double rcs = std::min(rca, m.spin.cutoff);
                if (m.spin.l_max > 0 && re < rcs) {
                    spin_angular_sums(pair, re, rcs, moments_ + 3 * static_cast<std::int64_t>(neighbors_[p]),
                                      w, raw + spin_raw_);
                }
            }
        }
        raw[m.angular_size] = d0;
        raw[m.angular_size + 1] = da;
    }

    // The normalized moments of atom i from its sums: w.a0 (W_0), w.x
    // (angular_size), s0 and sa; w.z and w.inter.
    void local_state(std::int64_t i, Work& w, double& s0, double& sa) const {
        const MirapModel& m = m_;
        const int ti = species_[i], t = m.types, kr = m.basis, w0 = m.widths[0];
        const double* raw = &raw_[static_cast<std::size_t>(i) * local_raw_];
        const double* sums = raw + m.angular_size + 2;
        std::fill(w.a0.begin(), w.a0.begin() + w0, 0.0);
        for (int b = 0; b < t; ++b) {
            const double* coef = &m.coef_radial[static_cast<std::size_t>(ti * t + b) * kr * w0];
            for (int k = 0; k < kr; ++k) {
                const double g = sums[b * kr + k];
                if (g == 0.0) {
                    continue;
                }
                for (int c = 0; c < w0; ++c) {
                    w.a0[static_cast<std::size_t>(c)] += g * coef[k * w0 + c];
                }
            }
        }
        s0 = std::sqrt(raw[m.angular_size] + 0.25);
        sa = std::sqrt(raw[m.angular_size + 1] + 0.25);
        for (int c = 0; c < w0; ++c) {
            w.a0[static_cast<std::size_t>(c)] /= s0;
        }
        for (int k = 0; k < m.angular_size; ++k) {
            w.x[static_cast<std::size_t>(k)] = raw[k] / sa;
        }
        mix_forward(m, w.x.data(), w.z.data(), w.inter.data());
    }

    // The scaled descriptor of atom i into the first dim columns of its input.
    void local_forward(std::int64_t i, Work& w) {
        const MirapModel& m = m_;
        double s0, sa;
        local_sums(i, w);
        local_state(i, w, s0, sa);
        features_forward(m, w.a0.data(), w.z.data(), w.inter.data(), w.out.data());
        if (m.f_s0 >= 0) {
            w.out[static_cast<std::size_t>(m.f_s0)] = s0;
            w.out[static_cast<std::size_t>(m.f_sa)] = sa;
        }
        if (m.spin.features) {
            spin_state(i, w, s0, sa);
            spin_forward(m.spin, m, moments_ + 3 * i, w.sx.data(), w.x.data(), w.sb.data(),
                         w.out.data() + m.spin.first);
        }
        double* q = &input_[static_cast<std::size_t>(i) * m.net_inputs];
        for (int f = 0; f < m.dim; ++f) {
            q[f] = (w.out[static_cast<std::size_t>(f)] - m.q_mean[static_cast<std::size_t>(f)]) *
                   m.q_inv_std[static_cast<std::size_t>(f)];
        }
    }

    // From bar = dE / d (scaled descriptor) of atom i, the derivatives of its
    // pairs added to t (3 per pair). With magnetic moments and own not null,
    // the derivatives by the moment of the neighbor of each pair into tm (3
    // per pair) and those by the atom's own moment into own (3).
    void local_backward(std::int64_t i, const double* bar, Work& w, double* t, double* tm = nullptr,
                        double* own = nullptr) const {
        const MirapModel& m = m_;
        const int ti = species_[i], types = m.types, kr = m.basis, w0 = m.widths[0];
        const int wa = m.widths[1];
        double s0, sa;
        local_state(i, w, s0, sa);
        for (int f = 0; f < m.dim; ++f) {
            w.out[static_cast<std::size_t>(f)] = bar[f] * m.q_inv_std[static_cast<std::size_t>(f)];
        }
        features_backward(m, w.z.data(), w.inter.data(), w.out.data(), w.zb.data(), w.ib.data(),
                          w.xb.data());
        const MirapSpin& spin = m.spin;
        const int spin_radial_size = 3 * spin.widths[0] + 6 * spin.quadrupole;
        double spin0 = 0.0, spina = 0.0;
        if (spin.features) {
            double mb[3];
            spin_state(i, w, s0, sa);
            spin_backward(spin, m, moments_ + 3 * i, w.sx.data(), w.x.data(), w.out.data() + spin.first,
                          w.sb.data(), w.sbb.data(), w.sxb.data(), w.xb.data(), mb);
            for (int k = 0; k < spin.raw; ++k) {
                const auto uk = static_cast<std::size_t>(k);
                (k < spin_radial_size ? spin0 : spina) += w.sxb[uk] * w.sx[uk];
                w.sxb[uk] /= k < spin_radial_size ? s0 : sa;
            }
            for (int a = 0; a < 3 && own != nullptr; ++a) {
                own[a] = mb[a];
            }
        }
        for (int c = 0; c < w0; ++c) {
            w.a0b[static_cast<std::size_t>(c)] = c < m.scalars ? w.out[static_cast<std::size_t>(c)] : 0.0;
        }
        double s0b = m.f_s0 >= 0 ? w.out[static_cast<std::size_t>(m.f_s0)] : 0.0;
        double sab = m.f_sa >= 0 ? w.out[static_cast<std::size_t>(m.f_sa)] : 0.0;
        double t0 = spin0, ta = spina;
        for (int c = 0; c < w0; ++c) {
            t0 += w.a0b[static_cast<std::size_t>(c)] * w.a0[static_cast<std::size_t>(c)];
        }
        for (int k = 0; k < m.angular_size; ++k) {
            ta += w.xb[static_cast<std::size_t>(k)] * w.x[static_cast<std::size_t>(k)];
        }
        s0b -= t0 / s0;
        sab -= ta / sa;
        for (int c = 0; c < w0; ++c) {
            w.a0b[static_cast<std::size_t>(c)] /= s0;
        }
        for (int k = 0; k < m.angular_size; ++k) {
            w.xb[static_cast<std::size_t>(k)] /= sa;
        }
        const double d0b = 0.5 * s0b / s0, dab = 0.5 * sab / sa;
        // the radial sums: gb[b][k] = sum_c a0b[c] C[ti][b][k][c]
        for (int b = 0; b < types; ++b) {
            const double* coef = &m.coef_radial[static_cast<std::size_t>(ti * types + b) * kr * w0];
            for (int k = 0; k < kr; ++k) {
                double s = 0.0;
                for (int c = 0; c < w0; ++c) {
                    s += w.a0b[static_cast<std::size_t>(c)] * coef[k * w0 + c];
                }
                w.gb[static_cast<std::size_t>(b * kr + k)] = s;
            }
        }
        for (std::int64_t p = offsets_[i]; p < offsets_[i + 1]; ++p) {
            double v[3];
            const double r = vector(i, p, v);
            const int tj = species_[neighbors_[p]];
            const auto pair = static_cast<std::size_t>(ti * types + tj);
            const double rcr = m.rc_radial_pair[pair], rca = m.rc_angular_pair[pair];
            if (r >= rcr && r >= rca) {
                continue;
            }
            const double ux = v[0] / r, uy = v[1] / r, uz = v[2] / r;
            double dq, chi, slope;
            const double re = effective(m.takeover, pair, r, dq);
            double g[3] = {0.0, 0.0, 0.0};
            if (r < rcr) {
                envelope(re, rcr, chi, slope);
                chebyshev(re, rcr, kr, w.f.data(), w.df.data());
                double de = 2.0 * d0b * chi * slope;
                for (int k = 0; k < kr; ++k) {
                    const auto uk = static_cast<std::size_t>(k);
                    de += w.gb[static_cast<std::size_t>(tj * kr + k)] * (slope * w.f[uk] + chi * w.df[uk]);
                }
                const double rcs = std::min(rcr, spin.cutoff);
                if (spin.features && re < rcs) {
                    de += spin_radial_pair(pair, re, rcs, moments_ + 3 * static_cast<std::int64_t>(neighbors_[p]),
                                           w, own == nullptr ? nullptr : tm + 3 * p);
                }
                for (int a = 0; a < 3; ++a) {
                    g[a] += de * dq * v[a] / r;
                }
            }
            if (r < rca) {
                envelope(re, rca, chi, slope);
                chebyshev(re, rca, kr, w.f.data(), w.df.data());
                const double* coef = &m.coef_angular[pair * kr * wa];
                for (int c = 0; c < wa; ++c) {
                    double s = 0.0, ds = 0.0;
                    for (int k = 0; k < kr; ++k) {
                        s += w.f[static_cast<std::size_t>(k)] * coef[k * wa + c];
                        ds += w.df[static_cast<std::size_t>(k)] * coef[k * wa + c];
                    }
                    w.amp[static_cast<std::size_t>(c)] = chi * s;
                    w.damp[static_cast<std::size_t>(c)] = slope * s + chi * ds;
                }
                harmonics(m.l_max, ux, uy, uz, w.y.data(), w.dy.data());
                double gu[3] = {0.0, 0.0, 0.0}, along = 0.0;
                for (int l = 1; l <= m.l_max; ++l) {
                    const int wl = m.widths[l], xo = m.angular_offset[l];
                    for (int mm = 0; mm < 2 * l + 1; ++mm) {
                        double b = 0.0, sd = 0.0;
                        for (int c = 0; c < wl; ++c) {
                            const double xb = w.xb[static_cast<std::size_t>(xo + mm * wl + c)];
                            b += xb * w.amp[static_cast<std::size_t>(c)];
                            sd += xb * w.damp[static_cast<std::size_t>(c)];
                        }
                        const auto iy = static_cast<std::size_t>(l * l + mm);
                        for (int a = 0; a < 3; ++a) {
                            gu[a] += b * w.dy[3 * iy + static_cast<std::size_t>(a)];
                        }
                        along += sd * w.y[iy];
                    }
                }
                const double rcs = std::min(rca, spin.cutoff);
                if (spin.l_max > 0 && re < rcs) {
                    along += spin_angular_pair(pair, re, rcs,
                                               moments_ + 3 * static_cast<std::int64_t>(neighbors_[p]), w, gu,
                                               own == nullptr ? nullptr : tm + 3 * p);
                }
                const double ud = gu[0] * ux + gu[1] * uy + gu[2] * uz;
                along = (along + dab * 2.0 * chi * slope) * dq;
                const double u[3] = {ux, uy, uz};
                for (int a = 0; a < 3; ++a) {
                    g[a] += (gu[a] - ud * u[a]) / r + along * u[a];
                }
            }
            for (int a = 0; a < 3; ++a) {
                t[3 * p + a] += g[a];
            }
        }
    }

    // The derivative of the energy by the distance of a pair through the radial
    // sums of the magnetic moments, from w.sxb; the one by the moment mj of the
    // neighbor added to tm (3, or null).
    double spin_radial_pair(std::size_t pair, double re, double rc, const double* mj, Work& w,
                            double* tm) const {
        const MirapSpin& s = m_.spin;
        const int channels = s.widths[0] + s.quadrupole;
        spin_radial(&s.coef_radial[pair * m_.basis * channels], channels, re, rc, w);
        double de = 0.0, g[3] = {0.0, 0.0, 0.0};
        for (int c = 0; c < s.widths[0]; ++c) {
            const double* xb = &w.sxb[static_cast<std::size_t>(3 * c)];
            de += w.sda[static_cast<std::size_t>(c)] * (xb[0] * mj[0] + xb[1] * mj[1] + xb[2] * mj[2]);
            for (int a = 0; a < 3; ++a) {
                g[a] += w.sa[static_cast<std::size_t>(c)] * xb[a];
            }
        }
        double mm[6];
        squares(mj, mm);
        for (int c = 0; c < s.quadrupole; ++c) {
            const auto channel = static_cast<std::size_t>(s.widths[0] + c);
            const double* qb = &w.sxb[static_cast<std::size_t>(3 * s.widths[0] + 6 * c)];
            for (int k = 0; k < 6; ++k) {
                de += w.sda[channel] * qb[k] * mm[k];
            }
            g[0] += w.sa[channel] * (2.0 * qb[0] * mj[0] + qb[5] * mj[1] + qb[4] * mj[2]);
            g[1] += w.sa[channel] * (qb[5] * mj[0] + 2.0 * qb[1] * mj[1] + qb[3] * mj[2]);
            g[2] += w.sa[channel] * (qb[4] * mj[0] + qb[3] * mj[1] + 2.0 * qb[2] * mj[2]);
        }
        for (int a = 0; a < 3 && tm != nullptr; ++a) {
            tm[a] += g[a];
        }
        return de;
    }

    // The same through the angular sums, with the harmonics and gradients in
    // w.y and w.dy: the part of the slopes of the amplitudes is returned, that
    // of the gradients of the harmonics added to gu.
    double spin_angular_pair(std::size_t pair, double re, double rc, const double* mj, Work& w,
                             double* gu, double* tm) const {
        const MirapSpin& s = m_.spin;
        spin_radial(&s.coef_angular[pair * m_.basis * s.widths[1]], s.widths[1], re, rc, w);
        double along = 0.0;
        for (int l = 1; l <= s.l_max; ++l) {
            const int wl = s.widths[l];
            for (int mm = 0; mm < 2 * l + 1; ++mm) {
                const double* row = &w.sxb[static_cast<std::size_t>(s.offset[l] + 3 * mm * wl)];
                double v[3] = {0.0, 0.0, 0.0}, dv[3] = {0.0, 0.0, 0.0};
                for (int c = 0; c < wl; ++c) {
                    for (int a = 0; a < 3; ++a) {
                        v[a] += w.sa[static_cast<std::size_t>(c)] * row[3 * c + a];
                        dv[a] += w.sda[static_cast<std::size_t>(c)] * row[3 * c + a];
                    }
                }
                const auto iy = static_cast<std::size_t>(l * l + mm);
                const double b = v[0] * mj[0] + v[1] * mj[1] + v[2] * mj[2];
                along += w.y[iy] * (dv[0] * mj[0] + dv[1] * mj[1] + dv[2] * mj[2]);
                for (int a = 0; a < 3; ++a) {
                    gu[a] += b * w.dy[3 * iy + static_cast<std::size_t>(a)];
                    if (tm != nullptr) {
                        tm[a] += w.y[iy] * v[a];
                    }
                }
            }
        }
        return along;
    }

    // ZBL on the angular pairs of atom i within the outer radius of the pair:
    // half the pair energy to each atom; its energy, the derivatives added.
    double zbl(std::int64_t i, double* t) const {
        const MirapModel& m = m_;
        if (m.zbl.empty()) {
            return 0.0;
        }
        const int ti = species_[i], types = m.types;
        double e = 0.0;
        for (std::int64_t p = offsets_[i]; p < offsets_[i + 1]; ++p) {
            double v[3];
            const double r = vector(i, p, v);
            const auto pair = static_cast<std::size_t>(ti * types + species_[neighbors_[p]]);
            const double* z = &m.zbl[12 * pair];
            const double outer = z[3], rca = m.rc_angular_pair[pair];
            if (r >= std::min(outer, rca)) {
                continue;
            }
            const double zz = z[0], inverse_length = z[1], inner = z[2];
            const double xr = r * inverse_length;
            double phi = 0.0, dphi = 0.0;
            for (int k = 0; k < 4; ++k) {
                const double b = z[5 + 2 * k];
                const double ex = z[4 + 2 * k] * std::exp(-b * xr);
                phi += ex;
                dphi -= b * ex;
            }
            dphi *= inverse_length;
            const double width = 1.0 / (outer - inner);
            const double u = std::clamp((r - inner) * width, 0.0, 1.0);
            const double fc = 0.5 * std::cos(kPi * u) + 0.5;
            const double dfc = -0.5 * kPi * std::sin(kPi * u) * width;
            e += 0.5 * zz * phi * fc / r;
            const double s = 0.5 * zz * (dphi * fc + phi * dfc - phi * fc / r) / (r * r);
            for (int a = 0; a < 3; ++a) {
                t[3 * p + a] += s * v[a];
            }
        }
        return e;
    }

    // Message layer k: the features h of atom j from its input.
    void message_features(std::size_t k, std::int64_t j) {
        const MirapMessage& s = m_.messages[k];
        Layer& layer = layers_[k];
        const int tj = species_[j], n1 = s.hidden > 0 ? s.hidden : s.features;
        const double* x = &input_[static_cast<std::size_t>(j) * m_.net_inputs];
        double* z1 = &layer.z1[static_cast<std::size_t>(j) * n1];
        for (int o = 0; o < n1; ++o) {
            z1[o] = s.b1[static_cast<std::size_t>(tj * n1 + o)];
        }
        for (int q = 0; q < s.inputs; ++q) {
            const double xq = x[q];
            const double* row = &s.w1[static_cast<std::size_t>(q) * n1];
            for (int o = 0; o < n1; ++o) {
                z1[o] += xq * row[o];
            }
        }
        double* h = &layer.h[static_cast<std::size_t>(j) * s.features];
        if (s.hidden == 0) {
            std::copy(z1, z1 + s.features, h);
            return;
        }
        std::fill(h, h + s.features, 0.0);
        for (int o = 0; o < s.hidden; ++o) {
            const double a = silu(z1[o]);
            const double* row = &s.w2[static_cast<std::size_t>(o) * s.features];
            for (int c = 0; c < s.features; ++c) {
                h[c] += a * row[c];
            }
        }
    }

    // Phi_c = chi sum_k C_kc f_k of the pair (i, j) of types (ti, tj) at r,
    // into w.amp, and its slope into w.damp; chi^2 returned through chi2.
    void message_radial(const MirapMessage& s, int ti, int tj, double r, Work& w, double& dq,
                        double& chi2) const {
        const auto pair = static_cast<std::size_t>(ti * m_.types + tj);
        double chi, slope;
        const double re = effective(m_.takeover, pair, r, dq);
        envelope(re, s.cutoff, chi, slope);
        chebyshev(re, s.cutoff, s.basis, w.f.data(), w.df.data());
        const double* coef = &s.coef[pair * s.basis * s.channels];
        for (int c = 0; c < s.channels; ++c) {
            double v = 0.0, dv = 0.0;
            for (int q = 0; q < s.basis; ++q) {
                v += w.f[static_cast<std::size_t>(q)] * coef[q * s.channels + c];
                dv += w.df[static_cast<std::size_t>(q)] * coef[q * s.channels + c];
            }
            w.amp[static_cast<std::size_t>(c)] = chi * v;
            w.damp[static_cast<std::size_t>(c)] = slope * v + chi * dv;
        }
        chi2 = chi * chi;
    }

    // Message layer k: the moments of atom i and their scaled readout into
    // its input.
    void message_forward(std::size_t k, std::int64_t i, Work& w) {
        const MirapMessage& s = m_.messages[k];
        const MirapProgram& p = s.readout;
        Layer& layer = layers_[k];
        const int ti = species_[i], w0 = p.widths[0];
        double* raw = &layer.raw[static_cast<std::size_t>(i) * (s.raw + 1)];
        std::fill(raw, raw + s.raw + 1, 0.0);
        for (std::int64_t pp = offsets_[i]; pp < offsets_[i + 1]; ++pp) {
            double v[3];
            const double r = vector(i, pp, v);
            if (r >= s.cutoff) {
                continue;
            }
            const std::int64_t j = neighbors_[pp];
            double dq, chi2;
            message_radial(s, ti, species_[j], r, w, dq, chi2);
            const double* h = &layer.h[static_cast<std::size_t>(j) * s.features];
            for (int c = 0; c < s.channels; ++c) {
                w.amp[static_cast<std::size_t>(c)] *= h[c];
            }
            for (int c = 0; c < w0; ++c) {
                raw[c] += w.amp[static_cast<std::size_t>(c)];
            }
            if (p.l_max > 0) {
                harmonics(p.l_max, v[0] / r, v[1] / r, v[2] / r, w.y.data(), nullptr);
                for (int l = 1; l <= p.l_max; ++l) {
                    const int wl = p.widths[l], o = w0 + p.angular_offset[l];
                    for (int mm = 0; mm < 2 * l + 1; ++mm) {
                        const double yv = w.y[static_cast<std::size_t>(l * l + mm)];
                        for (int c = 0; c < wl; ++c) {
                            raw[o + mm * wl + c] += yv * w.amp[static_cast<std::size_t>(c)];
                        }
                    }
                }
            }
            raw[s.raw] += chi2;
        }
        const double is = 1.0 / std::sqrt(raw[s.raw] + 0.25);
        for (int c = 0; c < w0; ++c) {
            w.a0[static_cast<std::size_t>(c)] = raw[c] * is;
        }
        for (int q = 0; q < p.angular_size; ++q) {
            w.x[static_cast<std::size_t>(q)] = raw[w0 + q] * is;
        }
        mix_forward(p, w.x.data(), w.z.data(), w.inter.data());
        features_forward(p, w.a0.data(), w.z.data(), w.inter.data(), w.out.data());
        double* q = &input_[static_cast<std::size_t>(i) * m_.net_inputs + s.offset];
        for (int f = 0; f < p.dim; ++f) {
            const auto uf = static_cast<std::size_t>(f);
            q[f] = (w.out[uf] - s.mean[uf]) * s.inv_std[uf];
        }
    }

    // The fitting net of atom i: its energy, and dE / d input into input_bar.
    double fit(std::int64_t i, Work& w) {
        const MirapModel& m = m_;
        const int ti = species_[i], inputs = m.net_inputs;
        const double* x = &input_[static_cast<std::size_t>(i) * inputs];
        for (int n = 0; n < m.layers; ++n) {
            const int width = m.neurons[n], in = n ? m.neurons[n - 1] : inputs;
            const double* source = n ? w.act[n - 1].data() : x;
            const double* bias = &m.biases[n][n == 0 ? static_cast<std::size_t>(ti) * width : 0];
            double* z = w.pre[n].data();
            std::copy(bias, bias + width, z);
            for (int q = 0; q < in; ++q) {
                const double s = source[q];
                const double* row = &m.weights[n][static_cast<std::size_t>(q) * width];
                for (int o = 0; o < width; ++o) {
                    z[o] += s * row[o];
                }
            }
            for (int o = 0; o < width; ++o) {
                w.act[n][static_cast<std::size_t>(o)] = silu(z[o]);
            }
        }
        const int last = m.neurons[m.layers - 1];
        const double* wo = &m.w_out[static_cast<std::size_t>(ti) * last];
        double e = m.e_ref[static_cast<std::size_t>(ti)];
        for (int o = 0; o < last; ++o) {
            e += w.act[m.layers - 1][static_cast<std::size_t>(o)] * wo[o];
        }
        std::copy(wo, wo + last, w.g.begin());
        double* xbar = &input_bar_[static_cast<std::size_t>(i) * inputs];
        for (int n = m.layers - 1; n >= 0; --n) {
            const int width = m.neurons[n], in = n ? m.neurons[n - 1] : inputs;
            for (int o = 0; o < width; ++o) {
                w.g[static_cast<std::size_t>(o)] *= silu_slope(w.pre[n][static_cast<std::size_t>(o)]);
            }
            double* target = n ? w.gin.data() : xbar;
            // eight sums at once, each in the order of the one alone: a sum of
            // its own waits for each addition before the next
            constexpr int kRows = 8;
            int q = 0;
            for (; q + kRows <= in; q += kRows) {
                const double* rows = &m.weights[n][static_cast<std::size_t>(q) * width];
                double s[kRows] = {};
                for (int o = 0; o < width; ++o) {
                    const double go = w.g[static_cast<std::size_t>(o)];
                    for (int k = 0; k < kRows; ++k) {
                        s[k] += rows[k * width + o] * go;
                    }
                }
                std::copy(s, s + kRows, target + q);
            }
            for (; q < in; ++q) {
                const double* row = &m.weights[n][static_cast<std::size_t>(q) * width];
                double s = 0.0;
                for (int o = 0; o < width; ++o) {
                    s += row[o] * w.g[static_cast<std::size_t>(o)];
                }
                target[q] = s;
            }
            if (n) {
                std::copy(w.gin.begin(), w.gin.begin() + in, w.g.begin());
            }
        }
        if (!m.linear.empty()) {
            const double* v = &m.linear[static_cast<std::size_t>(ti) * inputs];
            for (int q = 0; q < inputs; ++q) {
                e += v[q] * x[q];
                xbar[q] += v[q];
            }
        }
        return e;
    }

    // Message layer k backwards, atom i: dE / d (raw moments, sum chi^2)
    // from dE / dm in its input_bar, and the derivatives of its pairs (the
    // features of the neighbors held) added to t.
    void message_backward(std::size_t k, std::int64_t i, Work& w, double* t) {
        const MirapMessage& s = m_.messages[k];
        const MirapProgram& p = s.readout;
        Layer& layer = layers_[k];
        const int ti = species_[i], w0 = p.widths[0];
        const double* raw = &layer.raw[static_cast<std::size_t>(i) * (s.raw + 1)];
        double* bar = &layer.bar[static_cast<std::size_t>(i) * (s.raw + 1)];
        const double is = 1.0 / std::sqrt(raw[s.raw] + 0.25);
        for (int c = 0; c < w0; ++c) {
            w.a0[static_cast<std::size_t>(c)] = raw[c] * is;
        }
        for (int q = 0; q < p.angular_size; ++q) {
            w.x[static_cast<std::size_t>(q)] = raw[w0 + q] * is;
        }
        mix_forward(p, w.x.data(), w.z.data(), w.inter.data());
        const double* qbar = &input_bar_[static_cast<std::size_t>(i) * m_.net_inputs + s.offset];
        for (int f = 0; f < p.dim; ++f) {
            w.out[static_cast<std::size_t>(f)] = qbar[f] * s.inv_std[static_cast<std::size_t>(f)];
        }
        features_backward(p, w.z.data(), w.inter.data(), w.out.data(), w.zb.data(), w.ib.data(),
                          w.xb.data());
        double total = 0.0;
        for (int c = 0; c < w0; ++c) {
            const double ab = c < p.scalars ? w.out[static_cast<std::size_t>(c)] : 0.0;
            total += ab * w.a0[static_cast<std::size_t>(c)];
            bar[c] = ab * is;
        }
        for (int q = 0; q < p.angular_size; ++q) {
            total += w.xb[static_cast<std::size_t>(q)] * w.x[static_cast<std::size_t>(q)];
            bar[w0 + q] = w.xb[static_cast<std::size_t>(q)] * is;
        }
        bar[s.raw] = -0.5 * total * is * is;
        for (std::int64_t pp = offsets_[i]; pp < offsets_[i + 1]; ++pp) {
            double v[3];
            const double r = vector(i, pp, v);
            if (r >= s.cutoff) {
                continue;
            }
            const std::int64_t j = neighbors_[pp];
            const double ux = v[0] / r, uy = v[1] / r, uz = v[2] / r;
            double dq, chi2;
            message_radial(s, ti, species_[j], r, w, dq, chi2);
            if (p.l_max > 0) {
                harmonics(p.l_max, ux, uy, uz, w.y.data(), w.dy.data());
            }
            // d (sum chi^2) / dr = 2 chi dchi: from the envelope again
            double chi, slope;
            double dq2;
            const double re = effective(m_.takeover, static_cast<std::size_t>(ti * m_.types + species_[j]), r, dq2);
            envelope(re, s.cutoff, chi, slope);
            double de = 2.0 * bar[s.raw] * chi * slope;
            double gu[3] = {0.0, 0.0, 0.0};
            const double* h = &layer.h[static_cast<std::size_t>(j) * s.features];
            for (int c = 0; c < s.channels; ++c) {
                double eb = c < w0 ? bar[c] : 0.0;
                double b[3] = {0.0, 0.0, 0.0};
                for (int l = 1; l <= p.l_max; ++l) {
                    const int wl = p.widths[l];
                    if (c >= wl) {
                        continue;
                    }
                    const int o = w0 + p.angular_offset[l];
                    for (int mm = 0; mm < 2 * l + 1; ++mm) {
                        const double a = bar[o + mm * wl + c];
                        const auto iy = static_cast<std::size_t>(l * l + mm);
                        eb += a * w.y[iy];
                        for (int d = 0; d < 3; ++d) {
                            b[d] += a * w.dy[3 * iy + static_cast<std::size_t>(d)];
                        }
                    }
                }
                de += eb * h[c] * w.damp[static_cast<std::size_t>(c)];
                const double e = w.amp[static_cast<std::size_t>(c)] * h[c];
                for (int d = 0; d < 3; ++d) {
                    gu[d] += e * b[d];
                }
            }
            const double ud = gu[0] * ux + gu[1] * uy + gu[2] * uz;
            const double u[3] = {ux, uy, uz};
            for (int d = 0; d < 3; ++d) {
                t[3 * pp + d] += (gu[d] - ud * u[d]) / r + de * dq * u[d];
            }
        }
    }

    // Message layer k: dE / dh of atom j, the sum of dE_i / dh_j over the
    // atoms i whose moments it enters, into hbar (features); with directions,
    // also g^a_j = sum_i (x_i - x_j)^a dE_i / dh_j into directions (3 features).
    void message_feature_bar(std::size_t k, std::int64_t j, Work& w, double* hbar,
                             double* directions) const {
        const MirapMessage& s = m_.messages[k];
        const MirapProgram& p = s.readout;
        const Layer& layer = layers_[k];
        const int tj = species_[j], w0 = p.widths[0];
        std::fill(hbar, hbar + s.features, 0.0);
        if (directions != nullptr) {
            std::fill(directions, directions + 3 * s.features, 0.0);
        }
        for (std::int64_t pp = offsets_[j]; pp < offsets_[j + 1]; ++pp) {
            double v[3];  // r_ji = x_i - x_j
            const double r = vector(j, pp, v);
            if (r >= s.cutoff) {
                continue;
            }
            const std::int64_t i = neighbors_[pp];
            const int ti = species_[i];
            double dq, chi2;
            message_radial(s, ti, tj, r, w, dq, chi2);
            if (p.l_max > 0) {  // the harmonics of r_ij = -r_ji
                harmonics(p.l_max, -v[0] / r, -v[1] / r, -v[2] / r, w.y.data(), nullptr);
            }
            const double* bar = &layer.bar[static_cast<std::size_t>(i) * (s.raw + 1)];
            for (int c = 0; c < s.channels; ++c) {
                double eb = c < w0 ? bar[c] : 0.0;
                for (int l = 1; l <= p.l_max; ++l) {
                    const int wl = p.widths[l];
                    if (c >= wl) {
                        continue;
                    }
                    const int o = w0 + p.angular_offset[l];
                    for (int mm = 0; mm < 2 * l + 1; ++mm) {
                        eb += bar[o + mm * wl + c] * w.y[static_cast<std::size_t>(l * l + mm)];
                    }
                }
                const double value = eb * w.amp[static_cast<std::size_t>(c)];
                hbar[c] += value;
                if (directions != nullptr) {
                    for (int a = 0; a < 3; ++a) {
                        directions[a * s.features + c] += v[a] * value;
                    }
                }
            }
        }
    }

    // The feature net of message layer k backwards for atom j: from hbar =
    // dE / dh, dE / d input (its first inputs columns) added to xbar.
    void feature_net_backward(std::size_t k, std::int64_t j, const double* hbar, Work& w,
                              double* xbar) const {
        const MirapMessage& s = m_.messages[k];
        const Layer& layer = layers_[k];
        const int n1 = s.hidden > 0 ? s.hidden : s.features;
        double* zb = w.g.data();
        if (s.hidden > 0) {
            const double* z1 = &layer.z1[static_cast<std::size_t>(j) * n1];
            for (int o = 0; o < s.hidden; ++o) {
                const double* row = &s.w2[static_cast<std::size_t>(o) * s.features];
                double a = 0.0;
                for (int c = 0; c < s.features; ++c) {
                    a += row[c] * hbar[c];
                }
                zb[o] = a * silu_slope(z1[o]);
            }
        } else {
            std::copy(hbar, hbar + s.features, zb);
        }
        for (int q = 0; q < s.inputs; ++q) {
            const double* row = &s.w1[static_cast<std::size_t>(q) * n1];
            double a = 0.0;
            for (int o = 0; o < n1; ++o) {
                a += row[o] * zb[o];
            }
            xbar[q] += a;
        }
    }

    double* input_bar(std::int64_t i) { return &input_bar_[static_cast<std::size_t>(i) * m_.net_inputs]; }
    const double* input(std::int64_t i) const {
        return &input_[static_cast<std::size_t>(i) * m_.net_inputs];
    }

private:
    struct Layer {
        std::vector<double> z1, h, raw, bar;
    };

    const MirapModel& m_;
    const std::int32_t* species_;
    const double* positions_;
    const double* matrix_;
    const std::int64_t* offsets_;
    const index_t* neighbors_;
    const std::int8_t* shifts_;
    const double* moments_;  // the magnetic moments (n x 3), or null
    int local_raw_ = 0, spin_raw_ = 0;
    std::vector<double> raw_, input_, input_bar_;
    std::vector<Layer> layers_;
};

// The forces (n x 3) from the derivatives t of the pairs; with virials
// (n x 9), the virial of each derivative to the neighbor, added (add) or set.
void gather(std::int64_t n, const std::int64_t* offsets, const index_t* neighbors,
            const std::int8_t* shifts, const double* positions, const double* matrix,
            const double* t, const std::int64_t* reverse, double* forces, double* virials,
            const Control& control) {
    parallel_for(
        n, 0,
        [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                double force[3] = {0.0, 0.0, 0.0};
                double w[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
                for (std::int64_t p = offsets[i]; p < offsets[i + 1]; ++p) {
                    double v[3];
                    neighbor::pair_vector(positions + 3 * i,
                                          positions + 3 * static_cast<std::int64_t>(neighbors[p]),
                                          shifts + 3 * p, matrix, v);
                    const double* t_ij = t + 3 * p;
                    const double* t_ji = t + 3 * reverse[p];
                    for (int a = 0; a < 3; ++a) {
                        force[a] += t_ij[a] - t_ji[a];
                        for (int b = 0; b < 3; ++b) {
                            w[3 * a + b] += v[a] * t_ji[b];
                        }
                    }
                }
                for (int a = 0; a < 3; ++a) {
                    forces[3 * i + a] = force[a];
                }
                if (virials != nullptr) {
                    for (int k = 0; k < 9; ++k) {
                        virials[9 * i + k] = w[k];
                    }
                }
            }
        },
        control);
}

}  // namespace

void compute_mirap(const MirapModel& model, std::int64_t n, const std::int32_t* species,
                   const double* positions, const double* matrix, const std::int64_t* offsets,
                   const index_t* neighbors, const std::int8_t* shifts, double* energies,
                   double* forces, double* virials, const Control& control,
                   const std::int64_t* given, const double* moments, double* fields) {
    if (model.spin.features && moments == nullptr) {
        throw InvalidInput("MIRAP: a magnetic model needs the moments of the atoms");
    }
    const std::size_t layers = model.messages.size();
    for (std::int64_t i = 0; i < n; ++i) {
        if (species[i] < 0 || species[i] >= model.types) {
            throw InvalidInput("MIRAP: a species outside the model's elements");
        }
    }
    Mirap mirap(model, n, species, positions, matrix, offsets, neighbors, shifts, moments);
    const std::int64_t count = offsets[n];
    std::vector<double> t(3 * static_cast<std::size_t>(count), 0.0);
    // dE_i / dm_j of each pair, and dE_i / dm_i
    const bool magnetic = model.spin.features && fields != nullptr;
    std::vector<double> tm(magnetic ? t.size() : 0, 0.0);
    std::vector<double> own(magnetic ? 3 * static_cast<std::size_t>(n) : 0, 0.0);
    // the stages: the descriptor; per message layer its features and moments;
    // the net; per layer its backward and its features' backward; the
    // descriptor's backward; the forces; with virials and a message layer the
    // three passes of its centroid virials
    const bool centroid = virials != nullptr && layers == 1;
    const std::int64_t stages = 4 + 4 * static_cast<std::int64_t>(layers) + (centroid ? 6 : 0);
    std::int64_t stage_now = 0;
    const auto next = [&]() { return stage(control, stage_now++, stages); };
    const auto each = [&](auto&& body) {
        parallel_for(
            n, 0,
            [&](std::int64_t begin, std::int64_t end) {
                Work w(model);
                for (std::int64_t i = begin; i < end; ++i) {
                    body(i, w);
                }
            },
            next());
    };
    each([&](std::int64_t i, Work& w) { mirap.local_forward(i, w); });
    for (std::size_t k = 0; k < layers; ++k) {
        each([&](std::int64_t j, Work&) { mirap.message_features(k, j); });
        each([&](std::int64_t i, Work& w) { mirap.message_forward(k, i, w); });
    }
    each([&](std::int64_t i, Work& w) {
        const double e = mirap.fit(i, w) + mirap.zbl(i, t.data());
        if (energies != nullptr) {
            energies[i] = e;
        }
    });
    // per layer, last first: its pairs, then dE / dh into the inputs
    std::vector<double> directions;
    if (centroid) {
        directions.resize(static_cast<std::size_t>(n) * 3 * model.messages[0].features);
    }
    for (std::size_t k = layers; k-- > 0;) {
        each([&](std::int64_t i, Work& w) { mirap.message_backward(k, i, w, t.data()); });
        const int features = model.messages[k].features;
        each([&](std::int64_t j, Work& w) {
            double* g = centroid ? &directions[static_cast<std::size_t>(j) * 3 * features] : nullptr;
            mirap.message_feature_bar(k, j, w, w.hbar.data(), g);
            mirap.feature_net_backward(k, j, w.hbar.data(), w, mirap.input_bar(j));
        });
    }
    each([&](std::int64_t i, Work& w) {
        mirap.local_backward(i, mirap.input_bar(i), w, t.data(), magnetic ? tm.data() : nullptr,
                             magnetic ? &own[3 * static_cast<std::size_t>(i)] : nullptr);
    });
    std::vector<std::int64_t> found;
    if (given == nullptr) {
        found = reverse_pairs(n, offsets, neighbors, shifts, {control.cancel, {}});
        given = found.data();
    }
    if (fields != nullptr) {
        parallel_for(n, 0, [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                for (int a = 0; a < 3; ++a) {
                    double s = magnetic ? own[3 * static_cast<std::size_t>(i) + a] : 0.0;
                    for (std::int64_t p = offsets[i]; magnetic && p < offsets[i + 1]; ++p) {
                        s += tm[3 * static_cast<std::size_t>(given[p]) + a];
                    }
                    fields[3 * i + a] = -s;
                }
            }
        }, {control.cancel, {}});
    }
    std::vector<double> scratch;
    double* f = forces;
    if (f == nullptr) {
        scratch.resize(3 * static_cast<std::size_t>(n));
        f = scratch.data();
    }
    gather(n, offsets, neighbors, shifts, positions, matrix, t.data(), given, f, virials, next());
    if (!centroid) {
        return;
    }
    // The centroid virials through the features of a message layer: E_i
    // depends on h_j, h_j on the pairs (j, k); with g^a_j = sum_i
    // (x_i - x_j)^a dE_i / dh_j and Phi^a = sum_j g^a_j . h_j, the virial of
    // each atom k gains -F^a_k, F^a = -dPhi^a / dx, in row a.
    const int features = model.messages[0].features;
    const auto inputs = static_cast<std::size_t>(model.net_inputs);
    std::vector<double> bar(static_cast<std::size_t>(n) * inputs), fa(3 * static_cast<std::size_t>(n));
    for (int a = 0; a < 3; ++a) {
        std::fill(t.begin(), t.end(), 0.0);
        each([&](std::int64_t j, Work& w) {
            double* xb = &bar[static_cast<std::size_t>(j) * inputs];
            std::fill(xb, xb + inputs, 0.0);
            const double* g = &directions[(static_cast<std::size_t>(j) * 3 + a) * features];
            mirap.feature_net_backward(0, j, g, w, xb);
            mirap.local_backward(j, xb, w, t.data());
        });
        gather(n, offsets, neighbors, shifts, positions, matrix, t.data(), given, fa.data(),
               nullptr, next());
        for (std::int64_t k = 0; k < n; ++k) {
            for (int b = 0; b < 3; ++b) {
                virials[9 * k + 3 * a + b] -= fa[3 * static_cast<std::size_t>(k) + b];
            }
        }
    }
}

void mirap_descriptors(const MirapModel& model, std::int64_t n, const std::int32_t* species,
                       const double* positions, const double* matrix, const std::int64_t* offsets,
                       const index_t* neighbors, const std::int8_t* shifts, double* descriptors,
                       const Control& control, const double* moments) {
    if (model.spin.features && moments == nullptr) {
        throw InvalidInput("MIRAP: a magnetic model needs the moments of the atoms");
    }
    const std::size_t layers = model.messages.size();
    for (std::int64_t i = 0; i < n; ++i) {
        if (species[i] < 0 || species[i] >= model.types) {
            throw InvalidInput("MIRAP: a species outside the model's elements");
        }
    }
    Mirap mirap(model, n, species, positions, matrix, offsets, neighbors, shifts, moments);
    // the stages: the descriptor, per message layer its features and moments,
    // the copy
    const std::int64_t stages = 2 + 2 * static_cast<std::int64_t>(layers);
    std::int64_t stage_now = 0;
    const auto each = [&](auto&& body) {
        parallel_for(
            n, 0,
            [&](std::int64_t begin, std::int64_t end) {
                Work w(model);
                for (std::int64_t i = begin; i < end; ++i) {
                    body(i, w);
                }
            },
            stage(control, stage_now++, stages));
    };
    each([&](std::int64_t i, Work& w) { mirap.local_forward(i, w); });
    for (std::size_t k = 0; k < layers; ++k) {
        each([&](std::int64_t j, Work&) { mirap.message_features(k, j); });
        each([&](std::int64_t i, Work& w) { mirap.message_forward(k, i, w); });
    }
    const auto inputs = static_cast<std::size_t>(model.net_inputs);
    each([&](std::int64_t i, Work&) {
        const double* x = mirap.input(i);
        std::copy(x, x + inputs, descriptors + static_cast<std::size_t>(i) * inputs);
    });
}

}  // namespace mdapy::calculators
