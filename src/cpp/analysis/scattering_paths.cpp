// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The closed paths absorber -> atoms -> absorber with curved waves. The free
// propagator between two atoms is a sum over lambda = (mu, nu) of a product of
// what leaves the one and what arrives at the other, in a frame whose z axis is the
// bond. An atom is then a matrix F of few rows, and a path the trace of a product:
//
//   F(lambda, lambda') = sum_l source_l(lambda) t_l d^l(mu, mu') receiver_l(lambda')
//
// with the turn d^l from the frame of the bond that arrives to that of the one that
// leaves. Six lambda, 2 nu + |mu| <= 2, are kept. source and receiver are derivatives
// of the polynomial part of the Hankel function of l.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <utility>

#include "analysis/fine_structure.h"
#include "core/index.h"

namespace mdapy::analysis {

namespace {

using Complex = std::complex<double>;
using Frame = std::array<Vector3, 3>;  // its axes as rows, the last along the bond

constexpr std::size_t kTerms = 6;
constexpr int kMost = 2;      // of |mu|
constexpr int kOrders = 2 * kMost + 1;
constexpr std::size_t kSides = 4;  // different sources and receivers: |mu| = 0, 1, 2 and nu = 1

struct Term {
    int mu, nu;
    constexpr std::size_t side() const { return nu == 1 ? 3 : static_cast<std::size_t>(mu < 0 ? -mu : mu); }
};
constexpr std::array<Term, kTerms> kTerm{{{-2, 0}, {-1, 0}, {0, 0}, {1, 0}, {2, 0}, {0, 1}}};

double dot(const Vector3& a, const Vector3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Vector3 minus(const Vector3& a, const Vector3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vector3 opposite(const Vector3& a) { return {-a[0], -a[1], -a[2]}; }
Vector3 scaled(const Vector3& a, double s) { return {s * a[0], s * a[1], s * a[2]}; }
Vector3 cross(const Vector3& a, const Vector3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double length(const Vector3& a) { return std::sqrt(dot(a, a)); }
double cosine(const Vector3& a, const Vector3& b) { return dot(a, b) / std::sqrt(dot(a, a) * dot(b, b)); }

Frame frame_of(const Vector3& bond) {
    const Vector3 z = scaled(bond, 1.0 / length(bond));
    std::size_t least = 0;
    for (std::size_t d = 1; d < 3; ++d) {
        if (std::abs(z[d]) < std::abs(z[least])) least = d;
    }
    Vector3 axis{};
    axis[least] = 1.0;
    const Vector3 x = cross(axis, z);
    const Vector3 unit = scaled(x, 1.0 / length(x));
    return {unit, cross(z, unit), z};
}

// Numbers at every momentum for a list of things: real parts, then imaginary parts.
class Waves {
public:
    Waves(std::size_t count, std::size_t momenta) : momenta_(momenta), data_(2 * count * momenta) {}
    std::span<double> real(std::size_t i) { return std::span(data_).subspan(2 * i * momenta_, momenta_); }
    std::span<double> imag(std::size_t i) { return std::span(data_).subspan((2 * i + 1) * momenta_, momenta_); }
    std::span<const double> real(std::size_t i) const { return std::span(data_).subspan(2 * i * momenta_, momenta_); }
    std::span<const double> imag(std::size_t i) const {
        return std::span(data_).subspan((2 * i + 1) * momenta_, momenta_);
    }
    void clear() { std::ranges::fill(data_, 0.0); }
    void clear(std::size_t i) { std::ranges::fill(std::span(data_).subspan(2 * i * momenta_, 2 * momenta_), 0.0); }

private:
    std::size_t momenta_;
    std::vector<double> data_;
};

// out += factor a b, from a momentum on
void add_product(std::span<double> out_real, std::span<double> out_imag, double factor, std::span<const double> ar,
                 std::span<const double> ai, std::span<const double> br, std::span<const double> bi,
                 std::size_t from = 0) {
    double *const re = out_real.data(), *const im = out_imag.data();
    const double *const a = ar.data(), *const b = ai.data(), *const c = br.data(), *const d = bi.data();
    for (std::size_t k = from; k < out_real.size(); ++k) {
        re[k] += factor * (a[k] * c[k] - b[k] * d[k]);
        im[k] += factor * (a[k] * d[k] + b[k] * c[k]);
    }
}

// What all absorbers share.
class Scatterers {
public:
    explicit Scatterers(const PathOptions& options)
        : o(options),
          momenta(static_cast<std::size_t>(options.momenta)),
          waves(static_cast<std::size_t>(options.waves)),
          t(static_cast<std::size_t>(options.kinds) * waves, momenta),
          norm(3 * waves),
          first(waves, 0),
          strengths_(static_cast<std::size_t>(options.kinds) * kAngles * options.probes.size()) {
        const auto kinds = static_cast<std::size_t>(o.kinds);
        // waves that hardly scatter at any atom at this momentum and below
        constexpr double kSmall = 1e-4;
        std::vector<double> largest(momenta * waves);
        for (std::size_t s = 0; s < kinds; ++s) {
            for (std::size_t k = 0; k < momenta; ++k) {
                for (std::size_t l = 0; l < waves; ++l) {
                    const Complex value = o.t[(s * momenta + k) * waves + l];
                    t.real(s * waves + l)[k] = value.real();
                    t.imag(s * waves + l)[k] = value.imag();
                    double& most = largest[k * waves + l];
                    most = std::max(most, (2.0 * static_cast<double>(l) + 1.0) * std::abs(value));
                }
            }
        }
        for (std::size_t l = 0; l < waves; ++l) {
            std::size_t k = 0;
            const auto matters = [&](std::size_t at) {
                for (std::size_t m = l; m < waves; ++m) {
                    if (largest[at * waves + m] > kSmall) return true;
                }
                return false;
            };
            while (k < momenta && !matters(k)) ++k;
            first[l] = k;
        }
        for (std::size_t q = 0; q < 3; ++q) {
            for (std::size_t l = q; l < waves; ++l) {
                const double a = static_cast<double>(l - q) + 1.0, b = static_cast<double>(l + q) + 1.0;
                double ratio = 2.0 * static_cast<double>(l) + 1.0;
                for (double f = a; f < b; f += 1.0) ratio /= f;  // (l - q)! / (l + q)!
                norm[q * waves + l] = std::sqrt(ratio);
            }
        }
        // |sum_l (2 l + 1) t_l P_l(cos)| on even angles
        std::vector<double> legendre(waves);
        for (std::size_t a = 0; a < kAngles; ++a) {
            const double x = std::cos(std::numbers::pi * static_cast<double>(a) / (kAngles - 1));
            for (std::size_t l = 0; l < waves; ++l) {
                const auto n = static_cast<double>(l);
                legendre[l] = l < 2 ? std::pow(x, n)
                                    : ((2.0 * n - 1.0) * x * legendre[l - 1] - (n - 1.0) * legendre[l - 2]) / n;
            }
            for (std::size_t s = 0; s < kinds; ++s) {
                for (std::size_t e = 0; e < o.probes.size(); ++e) {
                    const auto k = static_cast<std::size_t>(o.probes[e]);
                    Complex sum = 0.0;
                    for (std::size_t l = 0; l < waves; ++l) {
                        sum += (2.0 * static_cast<double>(l) + 1.0) * legendre[l] * o.t[(s * momenta + k) * waves + l];
                    }
                    strengths_[(s * kAngles + a) * o.probes.size() + e] = std::abs(sum);
                }
            }
        }
    }

    // The strength of a path of plane waves, the mean over the probes.
    double strength(std::span<const std::int32_t> kinds, std::span<const double> cosines, double half,
                    double lengths) const {
        const std::size_t probes = o.probes.size();
        std::array<std::size_t, 3> row{};
        std::array<double, 3> part{};
        for (std::size_t i = 0; i < kinds.size(); ++i) {
            const double a = std::acos(std::clamp(cosines[i], -1.0, 1.0)) / std::numbers::pi * (kAngles - 1);
            const std::size_t at = std::min(static_cast<std::size_t>(a), kAngles - 2);
            row[i] = (static_cast<std::size_t>(kinds[i]) * kAngles + at) * probes;
            part[i] = a - static_cast<double>(at);
        }
        double total = 0.0;
        for (std::size_t e = 0; e < probes; ++e) {
            const Complex p = o.momentum[static_cast<std::size_t>(o.probes[e])];
            double value = std::exp(-2.0 * p.imag() * half) / (lengths * p.real());
            for (std::size_t i = 0; i < kinds.size(); ++i) {
                value *= std::lerp(strengths_[row[i] + e], strengths_[row[i] + probes + e], part[i]) / p.real();
            }
            total += value;
        }
        return total / static_cast<double>(probes);
    }

    const PathOptions& o;
    std::size_t momenta, waves;
    Waves t;                         // (kinds, waves)
    std::vector<double> norm;        // (|mu|, waves)
    std::vector<std::size_t> first;  // per wave the momentum from which it matters

private:
    static constexpr std::size_t kAngles = 181;
    std::vector<double> strengths_;  // (kinds, angles, probes)
};

// A bond: what its first atom sends out and what its second receives.
struct Bond {
    explicit Bond(const Scatterers& s) : source(kSides * s.waves, s.momenta), receiver(kSides * s.waves, s.momenta) {}
    double size = 0.0;
    Frame frame{};
    Waves source, receiver;  // (sides, waves)
};

using Matrix = Waves;  // (kTerms, kTerms)

// The sum over the paths of some absorbers.
class Walker {
public:
    explicit Walker(const Scatterers& scatterers)
        : s_(scatterers),
          polynomials_(3 * s_.waves, s_.momenta),
          arriving_(kSides * s_.waves, s_.momenta),
          inverse_(1, s_.momenta),
          trace_(1, s_.momenta),
          closing_(1, s_.momenta),
          turns_(static_cast<std::size_t>(kOrders * kOrders) * s_.waves),
          bins_(static_cast<std::size_t>(s_.o.longest / s_.o.bin) + 2),
          sums_(bins_, s_.momenta),
          used_(bins_, 0),
          middle_(s_),
          next_(s_),
          f1_(kTerms * kTerms, s_.momenta),
          f2_(f1_),
          f3_(f1_),
          a_(f1_),
          b_(f1_) {}

    void absorber(std::span<const Vector3> at, std::span<const std::int32_t> kind) {
        const std::size_t n = at.size();
        const double longest = s_.o.longest;
        const std::int32_t self = s_.o.kinds - 1;
        while (leave_.size() < n) {
            leave_.emplace_back(s_);
            back_.emplace_back(s_);
        }
        std::vector<char> ready(n, 0);
        std::vector<double> far(n);
        std::ranges::transform(at, far.begin(), length);
        const auto need = [&](std::size_t i) {
            if (ready[i]) return;
            ready[i] = 1;
            set(leave_[i], at[i]);
            set(back_[i], opposite(at[i]));
        };
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                if (i == j) continue;
                const Vector3 ij = minus(at[j], at[i]);
                const double rij = length(ij);
                if (far[i] + rij > 2.0 * longest) continue;
                const double half = 0.5 * (far[i] + rij + far[j]), turn = cosine(at[i], ij);
                bool begun = false;
                const auto begin = [&] {
                    if (begun) return;
                    begun = true;
                    need(i);
                    set(middle_, ij);
                    scatter(f1_, middle_, leave_[i], kind[i]);
                };
                // a path and the same walked backwards are equal
                if (i < j && half <= longest) {
                    const double lengths = far[i] * rij * far[j];
                    const std::array kinds{kind[i], kind[j]};
                    const std::array cosines{turn, cosine(ij, opposite(at[j]))};
                    if (2.0 * s_.strength(kinds, cosines, half, lengths) > s_.o.weakest) {
                        begin();
                        need(j);
                        scatter(f2_, back_[j], middle_, kind[j]);
                        multiply(a_, f2_, f1_);
                        collect(a_, leave_[i], back_[j], half, 2.0 / lengths, 2);
                    }
                }
                for (std::size_t k = i; k < n; ++k) {  // k = i: back over the same atom
                    if (k == j) continue;
                    const Vector3 jk = minus(at[k], at[j]);
                    const double rjk = length(jk), total = 0.5 * (far[i] + rij + rjk + far[k]);
                    if (total > longest) continue;
                    const double times = k == i ? 1.0 : 2.0, lengths = far[i] * rij * rjk * far[k];
                    const std::array kinds{kind[i], kind[j], kind[k]};
                    const std::array cosines{turn, cosine(ij, jk), cosine(jk, opposite(at[k]))};
                    if (times * s_.strength(kinds, cosines, total, lengths) < s_.o.weakest) continue;
                    begin();
                    need(k);
                    set(next_, jk);
                    scatter(f2_, next_, middle_, kind[j]);
                    scatter(f3_, back_[k], next_, kind[k]);
                    multiply(a_, f2_, f1_);
                    multiply(b_, f3_, a_);
                    collect(b_, leave_[i], back_[k], total, times / lengths, 3);
                }
            }
        }
        // over the absorber itself
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t k = i; k < n; ++k) {
                const double total = far[i] + far[k];
                if (total > longest) continue;
                const double times = k == i ? 1.0 : 2.0, lengths = far[i] * far[i] * far[k] * far[k];
                const std::array kinds{kind[i], self, kind[k]};
                const std::array cosines{-1.0, cosine(opposite(at[i]), at[k]), -1.0};
                if (times * s_.strength(kinds, cosines, total, lengths) < s_.o.weakest) continue;
                need(i);
                need(k);
                scatter(f1_, back_[i], leave_[i], kind[i]);
                scatter(f2_, leave_[k], back_[i], self);
                scatter(f3_, back_[k], leave_[k], kind[k]);
                multiply(a_, f2_, f1_);
                multiply(b_, f3_, a_);
                collect(b_, leave_[i], back_[k], total, times / lengths, 3);
            }
        }
    }

    // The sum so far at the momenta of the result, with the phases of the lengths.
    void finish(std::span<Complex> out) const {
        const PathOptions& o = s_.o;
        std::vector<Complex> cubes(s_.momenta);  // 1 / p^3 of three bonds
        for (std::size_t k = 0; k < s_.momenta; ++k) cubes[k] = 1.0 / (o.momentum[k] * o.momentum[k] * o.momentum[k]);
        std::vector<Complex> amplitude(s_.momenta);
        for (std::size_t bin = 0; bin < bins_; ++bin) {
            if (!used_[bin]) continue;
            const double half = static_cast<double>(bin) * o.bin;
            double share = 1.0;
            if (half > o.longest - o.fade) {
                const double c = std::cos(0.5 * std::numbers::pi * std::min((half - o.longest) / o.fade + 1.0, 1.0));
                share = c * c;
            }
            const std::span<const double> re = sums_.real(bin), im = sums_.imag(bin);
            for (std::size_t k = 0; k < s_.momenta; ++k) amplitude[k] = share * cubes[k] * Complex(re[k], im[k]);
            for (std::size_t f = 0; f < out.size(); ++f) {
                const std::span<const double> weights = o.interpolation.subspan(f * s_.momenta, s_.momenta);
                double real = 0.0, imag = 0.0;
                for (std::size_t k = 0; k < s_.momenta; ++k) {
                    real += weights[k] * amplitude[k].real();
                    imag += weights[k] * amplitude[k].imag();
                }
                const Complex p = o.fine[f];
                out[f] += Complex(real, imag) * std::polar(std::exp(-2.0 * p.imag() * half), 2.0 * p.real() * half);
            }
        }
    }

    std::array<std::int64_t, 2> paths{};

private:
    // The polynomials C_l of h_l and their first two derivatives by z = 1 / (i p r),
    // times z^n / n!, by C_(l+1)^(n) = C_(l-1)^(n) - (2 l + 1) z (C_l^(n) + C_l^(n-1)).
    void set(Bond& bond, const Vector3& v) {
        bond.size = length(v);
        bond.frame = frame_of(v);
        const std::size_t momenta = s_.momenta, waves = s_.waves;
        const std::span<double> zr = inverse_.real(0), zi = inverse_.imag(0);
        for (std::size_t n = 0; n < 3; ++n) {
            polynomials_.clear(n * waves);
            polynomials_.clear(n * waves + 1);
        }
        for (std::size_t k = 0; k < momenta; ++k) {
            const Complex z = 1.0 / (Complex(0.0, bond.size) * s_.o.momentum[k]);
            zr[k] = z.real();
            zi[k] = z.imag();
            polynomials_.real(0)[k] = 1.0;
            polynomials_.real(1)[k] = 1.0 - zr[k];
            polynomials_.imag(1)[k] = -zi[k];
            polynomials_.real(waves + 1)[k] = -zr[k];
            polynomials_.imag(waves + 1)[k] = -zi[k];
        }
        for (std::size_t l = 1; l + 1 < waves; ++l) {
            const double factor = -(2.0 * static_cast<double>(l) + 1.0);
            for (std::size_t n = 0; n < 3; ++n) {
                const std::size_t at = n * waves + l;
                const auto out = polynomials_.real(at + 1), out_imag = polynomials_.imag(at + 1);
                std::ranges::copy(polynomials_.real(at - 1), out.begin());
                std::ranges::copy(polynomials_.imag(at - 1), out_imag.begin());
                add_product(out, out_imag, factor, zr, zi, polynomials_.real(at), polynomials_.imag(at));
                if (n == 0) continue;
                add_product(out, out_imag, factor, zr, zi, polynomials_.real(at - waves),
                            polynomials_.imag(at - waves));
            }
        }
        const auto fill = [](std::span<double> to, double factor, std::span<const double> from) {
            std::ranges::transform(from, to.begin(), [factor](double x) { return factor * x; });
        };
        for (std::size_t side = 0; side < kSides; ++side) {
            const std::size_t mu = side < 3 ? side : 0, nu = side < 3 ? 0 : 1;
            for (std::size_t l = 0; l < waves; ++l) {
                const double norm = s_.norm[mu * waves + l];
                const double out = mu == 1 ? -norm : norm;
                const double in = norm > 0.0 ? (2.0 * static_cast<double>(l) + 1.0) / norm : 0.0;
                const std::size_t to = side * waves + l, a = (mu + nu) * waves + l, b = nu * waves + l;
                fill(bond.source.real(to), out, polynomials_.real(a));
                fill(bond.source.imag(to), out, polynomials_.imag(a));
                fill(bond.receiver.real(to), in, polynomials_.real(b));
                fill(bond.receiver.imag(to), in, polynomials_.imag(b));
            }
        }
    }

    std::size_t turn_at(int m, int n) const {
        return static_cast<std::size_t>((m + kMost) * kOrders + n + kMost) * s_.waves;
    }

    // The elements d^l(m, n) of the turn by an angle about y, by recurrence in l from
    // the sum at the least l.
    void turn(double x, std::size_t waves) {
        constexpr std::array<double, 5> factorial{1.0, 1.0, 2.0, 6.0, 24.0};
        const auto f = [&](int i) { return factorial[static_cast<std::size_t>(i)]; };
        const double c = std::sqrt(std::max(0.0, 0.5 * (1.0 + x))), s = std::sqrt(std::max(0.0, 0.5 * (1.0 - x)));
        std::ranges::fill(turns_, 0.0);
        for (int m = -kMost; m <= kMost; ++m) {
            for (int n = -kMost; n <= kMost; ++n) {
                const int least = std::max(std::abs(m), std::abs(n));
                if (static_cast<std::size_t>(least) >= waves) continue;
                double now = 0.0, before = 0.0;
                const double size = std::sqrt(f(least + m) * f(least - m) * f(least + n) * f(least - n));
                for (int i = std::max(0, n - m); i <= std::min(least + n, least - m); ++i) {
                    double value = size / (f(least + n - i) * f(i) * f(m - n + i) * f(least - m - i));
                    for (int q = 0; q < 2 * least + n - m - 2 * i; ++q) value *= c;
                    for (int q = 0; q < m - n + 2 * i; ++q) value *= s;
                    now += (m - n + i) % 2 != 0 ? -value : value;
                }
                const std::size_t row = turn_at(m, n);
                turns_[row + static_cast<std::size_t>(least)] = now;
                for (std::size_t at = static_cast<std::size_t>(least); at + 1 < waves; ++at) {
                    const auto l = static_cast<double>(at);
                    double next = x * now;
                    if (at > 0) {
                        const double up = (l + 1.0) * (l + 1.0);
                        const double a = std::sqrt((up - m * m) * (up - n * n));
                        const double b = std::sqrt((l * l - m * m) * (l * l - n * n));
                        next = ((2.0 * l + 1.0) * (l * (l + 1.0) * x - m * n) * now - (l + 1.0) * b * before) / (l * a);
                    }
                    before = now;
                    now = next;
                    turns_[row + at + 1] = now;
                }
            }
        }
    }

    // The turn from the frame in to the frame to: the cosine of its angle about y, and
    // the phases of the turns about z before and after it.
    struct Phases {
        double cosine;
        std::array<Complex, kOrders> after, before;
    };
    static Phases between(const Frame& to, const Frame& in) {
        Phases out{.cosine = std::clamp(dot(to[2], in[2]), -1.0, 1.0), .after = {}, .before = {}};
        double a = 0.0, c = 0.0;
        if (std::abs(out.cosine) > 1.0 - 1e-12) {
            const double side = out.cosine > 0.0 ? 1.0 : -1.0;
            a = std::atan2(side * dot(to[1], in[0]), side * dot(to[0], in[0]));
        } else {
            a = std::atan2(dot(to[1], in[2]), dot(to[0], in[2]));
            c = std::atan2(dot(to[2], in[1]), -dot(to[2], in[0]));
        }
        for (int m = -kMost; m <= kMost; ++m) {
            out.after[static_cast<std::size_t>(m + kMost)] = std::polar(1.0, -m * a);
            out.before[static_cast<std::size_t>(m + kMost)] = std::polar(1.0, -m * c);
        }
        return out;
    }

    void scatter(Matrix& f, const Bond& out, const Bond& in, std::int32_t kind) {
        const std::size_t waves = s_.waves;
        const Phases phases = between(out.frame, in.frame);
        turn(phases.cosine, waves);
        arriving_.clear();
        for (std::size_t side = 0; side < kSides; ++side) {
            for (std::size_t l = 0; l < waves; ++l) {
                const std::size_t at = side * waves + l, t = static_cast<std::size_t>(kind) * waves + l;
                add_product(arriving_.real(at), arriving_.imag(at), 1.0, s_.t.real(t), s_.t.imag(t),
                            in.receiver.real(at), in.receiver.imag(at), s_.first[l]);
            }
        }
        f.clear();
        for (std::size_t u = 0; u < kTerms; ++u) {
            for (std::size_t v = 0; v < kTerms; ++v) {
                const Term a = kTerm[u], b = kTerm[v];
                const std::span<double> re = f.real(u * kTerms + v), im = f.imag(u * kTerms + v);
                const std::size_t row = turn_at(a.mu, b.mu);
                for (auto l = static_cast<std::size_t>(std::max(std::abs(a.mu), std::abs(b.mu))); l < waves; ++l) {
                    const std::size_t from = a.side() * waves + l, to = b.side() * waves + l;
                    add_product(re, im, turns_[row + l], out.source.real(from), out.source.imag(from),
                                arriving_.real(to), arriving_.imag(to), s_.first[l]);
                }
                const Complex phase = phases.after[static_cast<std::size_t>(a.mu + kMost)] *
                                      phases.before[static_cast<std::size_t>(b.mu + kMost)];
                for (std::size_t k = 0; k < re.size(); ++k) {
                    const double x = re[k], y = im[k];
                    re[k] = phase.real() * x - phase.imag() * y;
                    im[k] = phase.real() * y + phase.imag() * x;
                }
            }
        }
    }

    static void multiply(Matrix& out, const Matrix& a, const Matrix& b) {
        out.clear();
        for (std::size_t u = 0; u < kTerms; ++u) {
            for (std::size_t w = 0; w < kTerms; ++w) {
                for (std::size_t v = 0; v < kTerms; ++v) {
                    const std::size_t to = u * kTerms + v, x = u * kTerms + w, y = w * kTerms + v;
                    add_product(out.real(to), out.imag(to), 1.0, a.real(x), a.imag(x), b.real(y), b.imag(y));
                }
            }
        }
    }

    // Closes a path at the absorber, the trace of the product of its atoms with the final
    // waves, and adds it to the bins of half the length, shared by two of them.
    void collect(const Matrix& path, const Bond& leaves, const Bond& returns, double half, double factor, int atoms) {
        const PathOptions& o = s_.o;
        const Phases phases = between(leaves.frame, returns.frame);
        turn(phases.cosine, kMost + 1);
        trace_.clear();
        for (std::size_t channel = 0; channel < o.final_waves.size(); ++channel) {
            const int wave = o.final_waves[channel];
            const auto l = static_cast<std::size_t>(wave);
            const std::span<const Complex> final = o.finals.subspan(channel * s_.momenta, s_.momenta);
            for (std::size_t u = 0; u < kTerms; ++u) {
                for (std::size_t v = 0; v < kTerms; ++v) {
                    const Term a = kTerm[u], b = kTerm[v];
                    if (std::max(std::abs(a.mu), std::abs(b.mu)) > wave) continue;
                    const Complex share = phases.after[static_cast<std::size_t>(a.mu + kMost)] *
                                          phases.before[static_cast<std::size_t>(b.mu + kMost)] *
                                          turns_[turn_at(a.mu, b.mu) + l] / (2.0 * wave + 1.0);
                    const std::size_t from = a.side() * s_.waves + l, to = b.side() * s_.waves + l;
                    closing_.clear();
                    const std::span<double> cr = closing_.real(0), ci = closing_.imag(0);
                    add_product(cr, ci, 1.0, leaves.source.real(from), leaves.source.imag(from),
                                returns.receiver.real(to), returns.receiver.imag(to));
                    for (std::size_t k = 0; k < cr.size(); ++k) {
                        const Complex value = share * final[k];
                        const double x = cr[k], y = ci[k];
                        cr[k] = value.real() * x - value.imag() * y;
                        ci[k] = value.real() * y + value.imag() * x;
                    }
                    const std::size_t other = v * kTerms + u;
                    add_product(trace_.real(0), trace_.imag(0), 1.0, cr, ci, path.real(other), path.imag(other));
                }
            }
        }
        const std::span<double> re = trace_.real(0), im = trace_.imag(0);
        if (atoms == 3) {  // a bond more than in finish
            for (std::size_t k = 0; k < re.size(); ++k) {
                const Complex value = Complex(re[k], im[k]) / s_.o.momentum[k];
                re[k] = value.real();
                im[k] = value.imag();
            }
        }
        const double place = half / s_.o.bin;
        const auto bin = static_cast<std::size_t>(place);
        const double part = place - static_cast<double>(bin);
        for (const auto& [at, share] : {std::pair{bin, 1.0 - part}, std::pair{bin + 1, part}}) {
            used_[at] = 1;
            const std::span<double> to = sums_.real(at), to_imag = sums_.imag(at);
            for (std::size_t k = 0; k < re.size(); ++k) {
                to[k] += factor * share * re[k];
                to_imag[k] += factor * share * im[k];
            }
        }
        ++paths[static_cast<std::size_t>(atoms - 2)];
    }

    const Scatterers& s_;
    Waves polynomials_;  // (n, waves)
    Waves arriving_;     // (sides, waves): t times what arrives
    Waves inverse_, trace_, closing_;
    std::vector<double> turns_;  // (mu, mu', waves)
    std::size_t bins_;
    Waves sums_;  // (bins)
    std::vector<char> used_;
    Bond middle_, next_;
    std::vector<Bond> leave_, back_;
    Matrix f1_, f2_, f3_, a_, b_;
};

}  // namespace

template <class Index>
DistanceBins bin_distances(std::span<const std::int64_t> offsets, std::span<const Index> neighbors,
                           std::span<const double> distances, std::span<const std::int32_t> type, int types,
                           double width, int bins, const Control& control) {
    const auto atoms = static_cast<std::int64_t>(type.size());
    const auto n = static_cast<std::size_t>(types), m = static_cast<std::size_t>(bins);
    // whole numbers, so that the order of the sum does not matter
    constexpr std::int64_t kParts = 16;
    const DistanceBins nothing{};
    return parallel_reduce(
        atoms, atoms / kParts + 1, nothing,
        [&](std::int64_t begin, std::int64_t end) {
            const std::vector<std::int64_t> zeros(n * n * m);
            DistanceBins part{.counts = zeros, .places = zeros};
            for (auto i = static_cast<std::size_t>(begin); i < static_cast<std::size_t>(end); ++i) {
                const auto last = static_cast<std::size_t>(offsets[i + 1]);
                for (auto q = static_cast<std::size_t>(offsets[i]); q < last; ++q) {
                    const double place = distances[q] / width;
                    const auto bin = static_cast<std::size_t>(place);
                    if (bin >= m) continue;
                    const auto a = static_cast<std::size_t>(type[i]);
                    const auto b = static_cast<std::size_t>(type[static_cast<std::size_t>(neighbors[q])]);
                    const std::size_t at = (a * n + b) * m + bin;
                    ++part.counts[at];
                    part.places[at] += static_cast<std::int64_t>((place - static_cast<double>(bin)) * kPlaceUnit);
                }
            }
            return part;
        },
        [](DistanceBins sum, const DistanceBins& part) {
            if (sum.counts.empty()) return part;
            for (std::size_t i = 0; i < part.counts.size(); ++i) {
                sum.counts[i] += part.counts[i];
                sum.places[i] += part.places[i];
            }
            return sum;
        },
        control);
}

template DistanceBins bin_distances<index_t>(std::span<const std::int64_t>, std::span<const index_t>,
                                             std::span<const double>, std::span<const std::int32_t>, int, double, int,
                                             const Control&);

PathSums scattering_paths(const Neighborhoods& around, const PathOptions& options, const Control& control) {
    const Scatterers scatterers(options);
    const std::size_t absorbers = around.starts.size() - 1, fine = options.fine.size();
    const auto blocks = static_cast<std::size_t>(options.blocks);
    PathSums out{.values = std::vector<Complex>(blocks * fine)};
    std::vector<std::array<std::int64_t, 2>> paths(blocks);
    parallel_for(
        options.blocks, 1,
        [&](std::int64_t begin, std::int64_t end) {
            for (auto block = static_cast<std::size_t>(begin); block < static_cast<std::size_t>(end); ++block) {
                Walker walker(scatterers);
                const std::size_t from = block * absorbers / blocks, to = (block + 1) * absorbers / blocks;
                for (std::size_t a = from; a < to; ++a) {
                    const auto start = static_cast<std::size_t>(around.starts[a]);
                    const std::size_t count = static_cast<std::size_t>(around.starts[a + 1]) - start;
                    if (control.cancel != nullptr && control.cancel->cancelled()) throw Cancelled();
                    walker.absorber(around.positions.subspan(start, count), around.kinds.subspan(start, count));
                }
                const std::span<Complex> values = std::span(out.values).subspan(block * fine, fine);
                walker.finish(values);
                for (Complex& value : values) value /= static_cast<double>(to - from);
                paths[block] = walker.paths;
            }
        },
        control);
    for (const auto& part : paths) {
        out.paths[0] += part[0];
        out.paths[1] += part[1];
    }
    return out;
}

}  // namespace mdapy::analysis
