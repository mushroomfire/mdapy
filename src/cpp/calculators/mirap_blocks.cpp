// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "calculators/mirap_blocks.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

#define R MDAPY_RESTRICT

namespace mdapy::calculators {

namespace {

constexpr int V = kMirapLanes;
constexpr double kPi = 3.14159265358979323846;

constexpr double inverse_factorial(int n) {
    double f = 1.0;
    for (int k = 2; k <= n; ++k) f *= k;
    return 1.0 / f;
}

// (-1)^k / (2k + 1)! and (-1)^k / (2k)!, k = 0 .. 11
struct Trigonometric {
    double sine[12] = {}, cosine[12] = {};
    constexpr Trigonometric() {
        for (int k = 0; k < 12; ++k) {
            const double sign = k % 2 == 0 ? 1.0 : -1.0;
            sine[k] = sign * inverse_factorial(2 * k + 1);
            cosine[k] = sign * inverse_factorial(2 * k);
        }
    }
};
constexpr Trigonometric kTrigonometric;

struct Exponential {
    double c[13] = {};
    constexpr Exponential() {
        for (int k = 0; k < 13; ++k) c[k] = inverse_factorial(k);
    }
};
constexpr Exponential kExponential;

// chi = 1/2 - sin(s) / 2 and its derivative -pi / (2 rc) cos(s), with
// s = pi (r / rc - 1/2) in [-pi/2, pi/2], where the series end at rounding.
void envelope(const double* R r, const double* R cutoff, int n, double* R chi, double* R slope) {
    const double* c = kTrigonometric.sine;
    const double* d = kTrigonometric.cosine;
    for (int p = 0; p < n; ++p) {
        const double t = r[p] / cutoff[p];
        const double s = kPi * (t - 0.5), q = s * s;
        double sine = c[11], cosine = d[11];
        sine = sine * q + c[10], cosine = cosine * q + d[10];
        sine = sine * q + c[9], cosine = cosine * q + d[9];
        sine = sine * q + c[8], cosine = cosine * q + d[8];
        sine = sine * q + c[7], cosine = cosine * q + d[7];
        sine = sine * q + c[6], cosine = cosine * q + d[6];
        sine = sine * q + c[5], cosine = cosine * q + d[5];
        sine = sine * q + c[4], cosine = cosine * q + d[4];
        sine = sine * q + c[3], cosine = cosine * q + d[3];
        sine = sine * q + c[2], cosine = cosine * q + d[2];
        sine = sine * q + c[1], cosine = cosine * q + d[1];
        sine = sine * q + c[0], cosine = cosine * q + d[0];
        const double inside = r[p] < cutoff[p] ? 1.0 : 0.0;
        chi[p] = inside * (0.5 - 0.5 * s * sine);
        slope[p] = inside * (-0.5 * kPi * cosine / cutoff[p]);
    }
}

// The recursion of the harmonics in l for each m, r_l = a u_z r_(l-1) - b
// r_(l-2), and their norms, sqrt((m == 0 ? 1 : 2) (l - m)! / (l + m)!)
// (2m - 1)!!.
struct Recursion {
    std::array<std::array<double, kMirapMaxL + 1>, kMirapMaxL + 1> a{}, b{}, norm{};  // [m][l]
    Recursion() {
        for (int m = 0; m <= kMirapMaxL; ++m) {
            double start = 1.0;
            for (int k = 1; k < 2 * m; k += 2) start *= k;
            for (int l = m; l <= kMirapMaxL; ++l) {
                double ratio = 1.0;
                for (int k = l - m + 1; k <= l + m; ++k) ratio /= k;
                norm[m][l] = start * std::sqrt((m == 0 ? 1.0 : 2.0) * ratio);
                if (l > m) {
                    a[m][l] = static_cast<double>(2 * l - 1) / (l - m);
                    b[m][l] = static_cast<double>(l + m - 1) / (l - m);
                }
            }
        }
    }
};

// z += w x of a block, w in panels of kMirapPanel outputs, [panel][in][output].
// Kept to indices into w and x: with pointers that move along, clang makes it
// an eighth slower.
void multiply(const double* R w, int in, int out, const double* R x, double* R z) {
    const auto size = static_cast<std::size_t>(in);
    for (int o = 0; o < out; o += kMirapPanel, w += size * kMirapPanel) {
        double sum[kMirapPanel][V] = {};
        for (std::size_t q = 0; q < size; ++q) {
            for (std::size_t a = 0; a < kMirapPanel; ++a) {
                const double c = w[q * kMirapPanel + a];
                for (std::size_t b = 0; b < V; ++b) sum[a][b] += c * x[q * V + b];
            }
        }
        for (int a = 0; a < std::min(kMirapPanel, out - o); ++a) {
            double* R to = z + lanes(o + a);
            for (int b = 0; b < V; ++b) to[b] += sum[a][b];
        }
    }
}

// out[o] = sum over i of m[i * inner + o * outer] in[i], or that added to it,
// for the small matrices of the readout.
void combine(const double* R m, int inner, int outer, const double* R in, int in_count,
             double* R out, int out_count, bool add) {
    for (int o = 0; o < out_count; ++o) {
        double sum[V] = {};
        for (int i = 0; i < in_count; ++i) {
            const double c = m[i * inner + o * outer];
            const double* R xi = in + lanes(i);
            for (int b = 0; b < V; ++b) sum[b] += c * xi[b];
        }
        double* R to = out + lanes(o);
        for (int b = 0; b < V; ++b) to[b] = add ? to[b] + sum[b] : sum[b];
    }
}

// The derivatives of a term w z_u z_v, given w of each lane, to both.
void product_backward(const double* w, const double* zu, const double* zv, double* bu,
                      double* bv) {
    double to_u[V], to_v[V];  // u and v may be the same
    for (int b = 0; b < V; ++b) {
        to_u[b] = w[b] * zv[b];
        to_v[b] = w[b] * zu[b];
    }
    for (int b = 0; b < V; ++b) bu[b] += to_u[b];
    for (int b = 0; b < V; ++b) bv[b] += to_v[b];
}

}  // namespace

void MirapRadial::compute(const double* R r, const double* R cutoff, int n, int stride,
                          int basis) {
    chi.resize(1, stride);
    slope.resize(1, stride);
    f.resize(std::max(basis, 2), stride);
    df.resize(std::max(basis, 2), stride);
    envelope(r, cutoff, n, chi[0], slope[0]);
    // the polynomials T_k(y) and their derivatives first
    double *R t0 = f[0], *R d0 = df[0], *R y = f[1], *R dy = df[1];
    for (int p = 0; p < n; ++p) {
        const double t = r[p] / cutoff[p] - 1.0;
        t0[p] = 1.0;
        d0[p] = 0.0;
        y[p] = 2.0 * t * t - 1.0;
        dy[p] = 4.0 * t / cutoff[p];
    }
    for (int k = 2; k < basis; ++k) {
        const double *a = f[k - 1], *b = f[k - 2], *da = df[k - 1], *db = df[k - 2];
        double *R c = f[k], *R dc = df[k];
        for (int p = 0; p < n; ++p) {
            c[p] = 2.0 * y[p] * a[p] - b[p];
            dc[p] = 2.0 * (dy[p] * a[p] + y[p] * da[p]) - db[p];
        }
    }
    for (int k = 0; k < basis; ++k) {
        double *R c = f[k], *R dc = df[k];
        for (int p = 0; p < n; ++p) {
            c[p] = 0.5 * (c[p] + 1.0);
            dc[p] *= 0.5;
        }
    }
}

void MirapRadial::chain(const double* R derivative, int n, int basis) {
    double* R s = slope[0];
    for (int p = 0; p < n; ++p) s[p] *= derivative[p];
    for (int k = 0; k < basis; ++k) {
        double* R d = df[k];
        for (int p = 0; p < n; ++p) d[p] *= derivative[p];
    }
}

void mirap_amplitudes(const MirapRadial& radial, const double* coef, std::ptrdiff_t step,
                      int basis, int channels, const std::vector<MirapGroup>& groups, int n,
                      int stride, Columns& amp, Columns& damp) {
    amp.resize(channels, stride);
    damp.resize(channels, stride);
    const double *chi = radial.chi[0], *slope = radial.slope[0];
    for (int c = 0; c < channels; ++c) {
        double *R a = amp[c], *R d = damp[c];
        std::fill(a, a + n, 0.0);
        std::fill(d, d + n, 0.0);
        for (const MirapGroup& group : groups) {
            const double* table = coef + step * group.element + c;
            int k = 0;
            for (; k + 3 <= basis; k += 3) {  // three at once: fewer passes over a and d
                const double w0 = table[k * channels], w1 = table[(k + 1) * channels],
                             w2 = table[(k + 2) * channels];
                const double *R f0 = radial.f[k], *R f1 = radial.f[k + 1], *R f2 = radial.f[k + 2];
                const double *R g0 = radial.df[k], *R g1 = radial.df[k + 1],
                             *R g2 = radial.df[k + 2];
                for (int p = group.begin; p < group.end; ++p) {
                    a[p] = a[p] + w0 * f0[p] + w1 * f1[p] + w2 * f2[p];
                    d[p] = d[p] + w0 * g0[p] + w1 * g1[p] + w2 * g2[p];
                }
            }
            for (; k < basis; ++k) {
                const double w = table[k * channels];
                const double *R f = radial.f[k], *R g = radial.df[k];
                for (int p = group.begin; p < group.end; ++p) {
                    a[p] += w * f[p];
                    d[p] += w * g[p];
                }
            }
        }
        for (int p = 0; p < n; ++p) {
            d[p] = slope[p] * a[p] + chi[p] * d[p];
            a[p] *= chi[p];
        }
    }
}

void mirap_harmonics(int l_max, const Columns& u, int n, int stride, Columns& y, Columns& dy,
                     Columns& work) {
    static const Recursion recursion;
    const int count = (l_max + 1) * (l_max + 1);
    y.resize(count, stride);
    dy.resize(3 * count, stride);
    work.resize(10, stride);
    const double *R ux = u[0], *R uy = u[1], *R uz = u[2];
    // Re and Im of (u_x + i u_y)^m, and their derivatives by u_x and u_y
    double *R re = work[0], *R im = work[1];
    double *R re_x = work[2], *R re_y = work[3], *R im_x = work[4], *R im_y = work[5];
    // the polynomials in u_z of l - 1 and l - 2, and their derivatives
    double *R q1 = work[6], *R d1 = work[7], *R q2 = work[8], *R d2 = work[9];
    for (int p = 0; p < n; ++p) {
        re[p] = 1.0;
        im[p] = re_x[p] = re_y[p] = im_x[p] = im_y[p] = 0.0;
    }
    for (int m = 0; m <= l_max; ++m) {
        if (m > 0) {
            for (int p = 0; p < n; ++p) {
                const double c = re[p], s = im[p], cx = re_x[p], cy = re_y[p], sx = im_x[p],
                             sy = im_y[p];
                re[p] = ux[p] * c - uy[p] * s;
                im[p] = ux[p] * s + uy[p] * c;
                re_x[p] = c + ux[p] * cx - uy[p] * sx;
                re_y[p] = ux[p] * cy - s - uy[p] * sy;
                im_x[p] = s + ux[p] * sx + uy[p] * cx;
                im_y[p] = ux[p] * sy + c + uy[p] * cy;
            }
        }
        for (int p = 0; p < n; ++p) {
            q1[p] = 1.0;
            d1[p] = q2[p] = d2[p] = 0.0;
        }
        for (int l = m; l <= l_max; ++l) {
            if (l > m) {
                const double a = recursion.a[m][l], b = recursion.b[m][l];
                for (int p = 0; p < n; ++p) {
                    const double q = a * uz[p] * q1[p] - b * q2[p];
                    const double d = a * (q1[p] + uz[p] * d1[p]) - b * d2[p];
                    q2[p] = q1[p];
                    d2[p] = d1[p];
                    q1[p] = q;
                    d1[p] = d;
                }
            }
            const double norm = recursion.norm[m][l];
            const auto write = [&](int row, const double* R t, const double* R tx,
                                   const double* R ty) {
                double *R out = y[row], *R gx = dy[3 * row], *R gy = dy[3 * row + 1],
                       *R gz = dy[3 * row + 2];
                for (int p = 0; p < n; ++p) {
                    const double q = norm * q1[p];
                    out[p] = q * t[p];
                    gx[p] = q * tx[p];
                    gy[p] = q * ty[p];
                    gz[p] = norm * d1[p] * t[p];
                }
            };
            write(l * l + l + m, re, re_x, re_y);
            if (m > 0) write(l * l + l - m, im, im_x, im_y);
        }
    }
}

// Eight sums side by side, then their sum: the same order with any vectors.
double sum_of(const double* R a, int n) {
    double sum[8] = {}, rest = 0.0;
    int p = 0;
    for (; p + 8 <= n; p += 8) {
        for (int k = 0; k < 8; ++k) sum[k] += a[p + k];
    }
    for (; p < n; ++p) rest += a[p];
    for (double s : sum) rest += s;
    return rest;
}

double sum_of(const double* R a, const double* R b, int n) {
    double sum[8] = {}, rest = 0.0;
    int p = 0;
    for (; p + 8 <= n; p += 8) {
        for (int k = 0; k < 8; ++k) sum[k] += a[p + k] * b[p + k];
    }
    for (; p < n; ++p) rest += a[p] * b[p];
    for (double s : sum) rest += s;
    return rest;
}

double mirap_effective(const double* window, double r, double& dq) {
    dq = 1.0;
    const double high = window[1];
    if (r >= high) {
        return r;
    }
    const double w = 0.5 * (high - window[0]), t = (high - r) / w;
    if (t >= 1.0) {
        dq = 0.0;
        return high - 0.5 * w;
    }
    const double t2 = t * t;
    dq = 1.0 - t2 * (3.0 - 2.0 * t);
    return high - w * (t - t2 * (t - 0.5 * t2));
}

double mirap_zbl(const double* z, double r, double& slope) {
    const double zz = z[0], inverse_length = z[1], inner = z[2], outer = z[3];
    double phi = 0.0, dphi = 0.0;
    for (int k = 0; k < 4; ++k) {
        const double c = z[5 + 2 * k];
        const double ex = z[4 + 2 * k] * std::exp(-c * r * inverse_length);
        phi += ex;
        dphi -= c * ex;
    }
    dphi *= inverse_length;
    const double width = 1.0 / (outer - inner);
    const double u = std::clamp((r - inner) * width, 0.0, 1.0);
    const double fc = 0.5 * std::cos(kPi * u) + 0.5;
    const double dfc = -0.5 * kPi * std::sin(kPi * u) * width;
    slope = 0.5 * zz * (dphi * fc + phi * dfc - phi * fc / r) / r;
    return 0.5 * zz * phi * fc / r;
}

void mirap_mix(const MirapProgram& p, const double* x, double* z, double* inter) {
    for (int l = 1; l <= p.l_max; ++l) {
        const int w = p.widths[l], k = p.ranks[l];
        const double* mix = p.mix.data() + p.mix_start[l];
        const double* probe = p.probe.data() + p.probe_start[l];
        for (int m = 0; m < 2 * l + 1; ++m) {
            const double* from = x + lanes(p.angular_offset[l] + m * w);
            double* mixed = z + lanes(p.mixed_offset[l] + m * w);
            std::copy(from, from + lanes(w), mixed);
            combine(mix, w, 1, from, w, mixed, w, true);
            if (!p.probe_identity[l]) {
                combine(probe, k, 1, mixed, w, z + lanes(p.probe_offset[l] + m * k), k, false);
            }
        }
    }
    std::fill(inter, inter + lanes(p.inter_size), 0.0);
    for (std::size_t t = 0; t < p.inter_k.size(); ++t) {
        const double c = p.inter_c[t];
        const double *R u = z + lanes(p.inter_u[t]), *R v = z + lanes(p.inter_v[t]);
        double* R to = inter + lanes(p.inter_k[t]);
        for (int b = 0; b < V; ++b) to[b] += c * u[b] * v[b];
    }
}

void mirap_features(const MirapProgram& p, const double* a0, const double* z, const double* inter,
                    double* out) {
    std::fill(out, out + lanes(p.dim), 0.0);
    std::copy(a0, a0 + lanes(p.scalars), out);
    // the terms of a feature follow each other: its sum stays in registers
    for (std::size_t t = 0; t < p.quad_f.size();) {
        const int f = p.quad_f[t];
        double sum[V] = {};
        for (; t < p.quad_f.size() && p.quad_f[t] == f; ++t) {
            const double c = p.quad_c[t];
            const double *R u = z + lanes(p.quad_u[t]), *R v = z + lanes(p.quad_v[t]);
            for (int b = 0; b < V; ++b) sum[b] += c * u[b] * v[b];
        }
        double* R to = out + lanes(f);
        for (int b = 0; b < V; ++b) to[b] += sum[b];
    }
    for (std::size_t t = 0; t < p.cub_f.size();) {
        const int f = p.cub_f[t];
        double sum[V] = {};
        for (; t < p.cub_f.size() && p.cub_f[t] == f; ++t) {
            const double c = p.cub_c[t];
            const double *R u = z + lanes(p.cub_u[t]), *R v = z + lanes(p.cub_v[t]),
                         *R w = z + lanes(p.cub_w[t]);
            for (int b = 0; b < V; ++b) sum[b] += c * u[b] * v[b] * w[b];
        }
        double* R to = out + lanes(f);
        for (int b = 0; b < V; ++b) to[b] += sum[b];
    }
    for (std::size_t t = 0; t < p.sq_f.size(); ++t) {
        const double* R v = inter + lanes(p.sq_k[t]);
        double* R to = out + lanes(p.sq_f[t]);
        for (int b = 0; b < V; ++b) to[b] += v[b] * v[b];
    }
}

void mirap_features_backward(const MirapProgram& p, const double* z, const double* inter,
                             const double* ob, double* zb, double* ib, double* xb) {
    std::fill(zb, zb + lanes(p.z_size), 0.0);
    std::fill(ib, ib + lanes(p.inter_size), 0.0);
    double w[V];
    for (std::size_t t = 0; t < p.quad_f.size(); ++t) {
        const std::size_t u = lanes(p.quad_u[t]), v = lanes(p.quad_v[t]);
        const double c = p.quad_c[t];
        const double* o = ob + lanes(p.quad_f[t]);
        for (int b = 0; b < V; ++b) w[b] = c * o[b];
        product_backward(w, z + u, z + v, zb + u, zb + v);
    }
    for (std::size_t t = 0; t < p.cub_f.size(); ++t) {
        const std::size_t u = lanes(p.cub_u[t]), v = lanes(p.cub_v[t]), s = lanes(p.cub_w[t]);
        const double c = p.cub_c[t];
        const double *o = ob + lanes(p.cub_f[t]), *zu = z + u, *zv = z + v, *zs = z + s;
        double to_s[V];
        for (int b = 0; b < V; ++b) {
            w[b] = c * o[b] * zs[b];
            to_s[b] = c * o[b] * zu[b] * zv[b];
        }
        product_backward(w, zu, zv, zb + u, zb + v);
        double* bs = zb + s;
        for (int b = 0; b < V; ++b) bs[b] += to_s[b];
    }
    for (std::size_t t = 0; t < p.sq_f.size(); ++t) {
        const double *R o = ob + lanes(p.sq_f[t]), *R v = inter + lanes(p.sq_k[t]);
        double* R to = ib + lanes(p.sq_k[t]);
        for (int b = 0; b < V; ++b) to[b] += 2.0 * o[b] * v[b];
    }
    for (std::size_t t = 0; t < p.inter_k.size(); ++t) {
        const std::size_t u = lanes(p.inter_u[t]), v = lanes(p.inter_v[t]);
        const double c = p.inter_c[t];
        const double* o = ib + lanes(p.inter_k[t]);
        for (int b = 0; b < V; ++b) w[b] = c * o[b];
        product_backward(w, z + u, z + v, zb + u, zb + v);
    }
    for (int l = 1; l <= p.l_max; ++l) {
        const int width = p.widths[l], k = p.ranks[l];
        const double* mix = p.mix.data() + p.mix_start[l];
        const double* probe = p.probe.data() + p.probe_start[l];
        for (int m = 0; m < 2 * l + 1; ++m) {
            double* mixed = zb + lanes(p.mixed_offset[l] + m * width);
            if (!p.probe_identity[l]) {
                combine(probe, 1, k, zb + lanes(p.probe_offset[l] + m * k), k, mixed, width, true);
            }
            double* to = xb + lanes(p.angular_offset[l] + m * width);
            std::copy(mixed, mixed + lanes(width), to);
            combine(mix, 1, width, mixed, width, to, width, true);
        }
    }
}

void mirap_forward(const MirapPanels& w, const double* x, double* z) {
    multiply(w.forward.data(), w.in, w.out, x, z);
}

void mirap_backward(const MirapPanels& w, const double* z, double* x) {
    multiply(w.backward.data(), w.out, w.in, z, x);
}

void mirap_silu(double* R z, double* R slope, std::size_t n) {
    // exp(x) = 2^k exp(x - k ln 2), k the integer nearest to x / ln 2. Added
    // to 1.5 * 2^52, x / ln 2 is rounded to k, which is then in the low bits of
    // the sum; ln 2 in two parts, the first times k exact.
    constexpr double kShift = 6755399441055744.0;
    constexpr double kInverse = 1.4426950408889634074;
    constexpr double kLn2High = 6.93145751953125e-1, kLn2Low = 1.42860682030941723212e-6;
    const double* c = kExponential.c;
    for (std::size_t i = 0; i < n; ++i) {
        double x = -z[i];
        x = x > 708.0 ? 708.0 : x;
        x = x < -708.0 ? -708.0 : x;
        const double shifted = x * kInverse + kShift;
        const double k = shifted - kShift;
        const double r = (x - k * kLn2High) - k * kLn2Low;
        double e = c[12];
        e = e * r + c[11];
        e = e * r + c[10];
        e = e * r + c[9];
        e = e * r + c[8];
        e = e * r + c[7];
        e = e * r + c[6];
        e = e * r + c[5];
        e = e * r + c[4];
        e = e * r + c[3];
        e = e * r + c[2];
        e = e * r + c[1];
        e = e * r + c[0];
        std::uint64_t bits;
        std::memcpy(&bits, &shifted, sizeof bits);
        bits = (bits + 1023) << 52;
        double power;
        std::memcpy(&power, &bits, sizeof power);
        const double s = 1.0 / (1.0 + e * power);
        slope[i] = s * (1.0 + z[i] * (1.0 - s));
        z[i] *= s;
    }
}

}  // namespace mdapy::calculators

#undef R
