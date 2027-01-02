// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <utility>

#include "analysis/fine_structure.h"

namespace mdapy::analysis {

namespace {

using Complex = std::complex<double>;
constexpr double kPi = std::numbers::pi;
constexpr double kLight = 137.035999084;

// ----- the self energy -----

// The electron gas of a Fermi momentum: its plasmon.
struct Gas {
    explicit Gas(double fermi)
        : kf(fermi), wp2(4.0 * fermi * fermi * fermi / (3.0 * kPi)), wp(std::sqrt(wp2)), a(fermi * fermi / 3.0) {}

    double plasmon(double q) const { return std::sqrt(wp2 + q * q * (a + 0.25 * q * q)); }
    // the q of the plasmon whose energy is that of k above the Fermi level, or 0
    double longest(double k) const {
        const double above = 0.5 * (k * k - kf * kf);
        return above > wp ? std::sqrt(2.0 * (std::sqrt(a * a + above * above - wp2) - a)) : 0.0;
    }

    double kf, wp2, wp, a;
};

struct Roots {
    std::array<double, 3> q{};
    int count = 0;
};

// The positive roots of q^3 + b q^2 + d, in rising order.
Roots positive_roots(double b, double d) {
    Roots out;
    const auto keep = [&](double t) {
        if (const double q = t - b / 3.0; q > 0.0) out.q[static_cast<std::size_t>(out.count++)] = q;
    };
    const double p = -b * b / 3.0, half = b * b * b / 27.0 + 0.5 * d;  // t^3 + p t + 2 half
    const double discriminant = half * half + p * p * p / 27.0;
    if (discriminant > 0.0) {
        const double s = std::sqrt(discriminant);
        keep(std::cbrt(-half + s) + std::cbrt(-half - s));
    } else if (p < 0.0) {
        const double size = std::sqrt(-p / 3.0);
        const double angle = std::acos(std::clamp(-half / (size * size * size), -1.0, 1.0)) / 3.0;
        for (const int j : {2, 1, 0}) keep(2.0 * size * std::cos(angle - 2.0 * kPi * j / 3.0));
    }
    return out;
}

// Points and weights of Gauss and Legendre on (0, 1).
struct Gauss {
    static constexpr int kPoints = 24;
    std::array<double, kPoints> at{}, weight{};

    Gauss() {
        for (int i = 0; i < kPoints; ++i) {
            double x = std::cos(kPi * (i + 0.75) / (kPoints + 0.5)), slope = 0.0;
            for (int step = 0; step < 50; ++step) {
                double before = 1.0, now = x;
                for (int l = 1; l < kPoints; ++l) {
                    const double next = ((2 * l + 1) * x * now - l * before) / (l + 1);
                    before = now;
                    now = next;
                }
                slope = kPoints * (x * now - before) / (x * x - 1.0);
                const double change = now / slope;
                x -= change;
                if (std::abs(change) < 1e-15) break;
            }
            at[static_cast<std::size_t>(i)] = 0.5 * (1.0 + x);
            weight[static_cast<std::size_t>(i)] = 1.0 / ((1.0 - x * x) * slope * slope);
        }
    }
};

// self_energy_real / fermi on even steps of ln r_s and of a measure of k / fermi that
// is fine on both sides of where the electron begins to excite plasmons: a cusp.
class SelfEnergyTable {
public:
    SelfEnergyTable() : values_(static_cast<std::size_t>(kDensities) * kMomenta) {
        for (int i = 0; i < kDensities; ++i) {
            const double fermi = kFermiRadius / std::exp(kFirst + i * kStep), start = threshold(fermi);
            for (int j = 0; j < kMomenta; ++j) {
                double x = 0.0;
                if (j < kBelow) {
                    const double u = 1.0 - static_cast<double>(j) / kBelow;
                    x = start - (start - 1.0) * u * u;
                } else {
                    const double u = static_cast<double>(j - kBelow) / (kMomenta - 1 - kBelow);
                    x = start + kRange * u * u * u;
                }
                values_[index(i, j)] = self_energy_real(fermi * std::max(x, 1.0 + 1e-9), fermi) / fermi;
            }
        }
    }

    // that at k less that at the Fermi momentum
    double excess(double k, double fermi) const {
        const double y = std::clamp((std::log(kFermiRadius / fermi) - kFirst) / kStep, 0.0, kDensities - 1.0);
        const double x = std::max(k / fermi, 1.0), start = threshold(fermi);
        constexpr int kAbove = kMomenta - 1 - kBelow;
        const double at = x < start ? kBelow * (1.0 - std::sqrt((start - x) / (start - 1.0)))
                                    : kBelow + kAbove * std::cbrt(std::min((x - start) / kRange, 1.0));
        const int i = std::min(static_cast<int>(y), kDensities - 2);
        const int j = std::min(static_cast<int>(at), kMomenta - 2);
        const double s = y - i, t = at - j;
        const auto row = [&](int of) {
            return (1.0 - t) * values_[index(of, j)] + t * values_[index(of, j + 1)] - values_[index(of, 0)];
        };
        return fermi * ((1.0 - s) * row(i) + s * row(i + 1));
    }

private:
    static constexpr int kDensities = 100, kMomenta = 260, kBelow = 60;
    static constexpr double kFirst = -3.9, kStep = 6.4 / (kDensities - 1);  // r_s 0.02 to 12
    static constexpr double kRange = 99.0;
    static constexpr double kFermiRadius = 1.9191582926775128;  // (9 pi / 4)^(1/3)

    static std::size_t index(int i, int j) {
        return static_cast<std::size_t>(i) * static_cast<std::size_t>(kMomenta) + static_cast<std::size_t>(j);
    }
    // k / fermi of the least energy that a plasmon takes
    static double threshold(double fermi) { return std::sqrt(1.0 + 2.0 * Gas(fermi).wp / (fermi * fermi)); }

    std::vector<double> values_;
};

}  // namespace

double self_energy_real(double k, double fermi) {
    static const Gauss gauss;
    const Gas gas(fermi);
    const double x = k / fermi;
    const double log = x == 1.0 ? 0.0 : std::log(std::abs((1.0 + x) / (1.0 - x)));
    const double exchange = -fermi / kPi * (1.0 + (1.0 - x * x) / (2.0 * x) * log);

    // where the logarithms below are singular or their limits change
    std::array<double, 14> marks{0.0, std::abs(k - fermi), k + fermi, gas.longest(k)};
    std::size_t count = 4;
    for (const double sign : {1.0, -1.0}) {
        const Roots roots = positive_roots((gas.a - k * k) / (sign * k), gas.wp2 / (sign * k));
        for (int i = 0; i < roots.count; ++i) marks[count++] = roots.q[static_cast<std::size_t>(i)];
    }
    const double last = *std::max_element(marks.begin(), marks.begin() + static_cast<std::ptrdiff_t>(count));
    for (const double more : {2.0, 10.0, 100.0, 1000.0}) marks[count++] = last + more * fermi;
    // by insertion: GCC warns of std::sort on so short an array
    for (std::size_t i = 1; i < count; ++i) {
        for (std::size_t j = i; j > 0 && marks[j] < marks[j - 1]; --j) std::swap(marks[j], marks[j - 1]);
    }

    const double energy = 0.5 * k * k, f2 = fermi * fermi;
    double sum = 0.0;
    for (std::size_t m = 0; m + 1 < count; ++m) {
        const double low = marks[m], width = marks[m + 1] - low;
        if (width < 1e-12) continue;
        for (std::size_t i = 0; i < gauss.at.size(); ++i) {
            // a change of variable that takes the logarithms away at both ends
            const double t = gauss.at[i];
            const double q = low + width * t * t * t * (10.0 + t * (6.0 * t - 15.0));
            const double jacobian = 30.0 * t * t * (1.0 - t) * (1.0 - t) * width;
            const double w = gas.plasmon(q);
            const double least = (k - q) * (k - q), most = (k + q) * (k + q);
            double logs = 0.0;
            if (most > f2) {
                const double from = std::max(least, f2);
                logs -= 2.0 * std::log(std::abs((energy - w - 0.5 * most) / (energy - w - 0.5 * from)));
            }
            if (least < f2) {
                const double to = std::min(most, f2);
                logs -= 2.0 * std::log(std::abs((energy + w - 0.5 * to) / (energy + w - 0.5 * least)));
            }
            sum += gauss.weight[i] * jacobian * logs / (w * q);
        }
    }
    return exchange + gas.wp2 / (4.0 * kPi * k) * sum;
}

double self_energy_imaginary(double k, double fermi) {
    const Gas gas(fermi);
    const double top = gas.longest(k);
    if (top == 0.0) return 0.0;
    const Roots roots = positive_roots((gas.a - k * k) / k, gas.wp2 / k);
    if (roots.count < 2) return 0.0;
    const double low = roots.q[0], high = std::min(roots.q[1], top);
    if (high <= low) return 0.0;
    const auto log = [&](double q) {
        return std::log((2.0 * gas.wp2 + gas.a * q * q + 2.0 * gas.wp * gas.plasmon(q)) / (q * q));
    };
    return -gas.wp / (4.0 * k) * (log(low) - log(high));
}

std::complex<double> self_energy_excess(double k, double fermi) {
    static const SelfEnergyTable table;
    return {table.excess(k, fermi), self_energy_imaginary(k, fermi)};
}

// ----- a muffin tin -----

void riccati_bessel(Complex z, std::span<Complex> j, std::span<Complex> h, std::span<Complex> dj,
                    std::span<Complex> dh) {
    const int top = static_cast<int>(j.size()) - 1;
    const Complex inverse = 1.0 / z, i(0.0, 1.0);
    const auto at = [](int l) { return static_cast<std::size_t>(l); };
    h[0] = -i * std::exp(i * z);
    if (top > 0) h[1] = h[0] * (inverse - i);
    for (int l = 1; l < top; ++l) h[at(l + 1)] = (2.0 * l + 1.0) * inverse * h[at(l)] - h[at(l - 1)];
    // downwards from where j is negligible
    Complex above = 0.0, now = 1e-280, one = 0.0;
    for (int l = top + 40 + static_cast<int>(std::abs(z)); l >= 0; --l) {
        const Complex below = (2.0 * l + 3.0) * inverse * now - above;
        above = now;
        now = below;
        if (l <= top) j[at(l)] = now;
        if (l == 1) one = now;
        if (std::abs(now) > 1e200) {
            above *= 1e-200;
            now *= 1e-200;
            one *= 1e-200;
            for (int m = l; m <= top; ++m) j[at(m)] *= 1e-200;
        }
    }
    const Complex sine = std::sin(z), cosine = std::cos(z), first = sine * inverse - cosine;
    const Complex scale = std::abs(sine) > std::abs(first) ? sine / now : first / one;
    for (Complex& value : j) value *= scale;
    dj[0] = cosine;
    dh[0] = i * h[0];
    for (int l = 1; l <= top; ++l) {
        dj[at(l)] = j[at(l - 1)] - static_cast<double>(l) * inverse * j[at(l)];
        dh[at(l)] = h[at(l - 1)] - static_cast<double>(l) * inverse * h[at(l)];
    }
}

void scatter_muffin_tin(const MuffinTin& tin, std::span<const int> kappas, std::span<Complex> t,
                        std::span<const double> weight, std::span<Complex> overlap, const Control& control) {
    const std::size_t points = tin.radius.size(), waves = kappas.size();
    const double edge = tin.radius[points - 1], charge = tin.charge / kLight;
    int top = 0;
    for (const int kappa : kappas) top = std::max(top, kappa > 0 ? kappa : -kappa - 1);

    parallel_for(
        static_cast<std::int64_t>(tin.momentum.size()), 1,
        [&](std::int64_t begin, std::int64_t end) {
            std::vector<Complex> j(static_cast<std::size_t>(top) + 1), h(j), dj(j), dh(j);
            std::vector<Complex> large(waves), small(waves), sum(waves), mass(points);
            for (auto k = static_cast<std::size_t>(begin); k < static_cast<std::size_t>(end); ++k) {
                // (P, Q) with P' = -kappa P / r + 2 M Q and Q' = kappa Q / r - (E - V) P
                const std::span<const Complex> kinetic = tin.kinetic.subspan(k * points, points);
                for (std::size_t i = 0; i < points; ++i) {
                    mass[i] = tin.stretch[i] * (2.0 + kinetic[i] / (kLight * kLight));
                }
                for (std::size_t w = 0; w < waves; ++w) {
                    // r^g at the nucleus; g + kappa without loss of digits
                    const double kappa = kappas[w], g = std::sqrt(kappa * kappa - charge * charge);
                    const double both = kappa > 0.0 ? g + kappa : -charge * charge / (g - kappa);
                    large[w] = 1.0;
                    small[w] = both / tin.radius[0] * tin.stretch[0] / mass[0];
                    sum[w] = 0.0;
                }
                const double d = 2.0 * tin.step;
                for (std::size_t i = 0; i + 2 < points; i += 2) {
                    const Complex m0 = mass[i], m1 = mass[i + 1], m2 = mass[i + 2];
                    const Complex e0 = tin.stretch[i] * kinetic[i], e1 = tin.stretch[i + 1] * kinetic[i + 1],
                                  e2 = tin.stretch[i + 2] * kinetic[i + 2];
                    const double s0 = tin.stretch[i] / tin.radius[i], s1 = tin.stretch[i + 1] / tin.radius[i + 1],
                                 s2 = tin.stretch[i + 2] / tin.radius[i + 2];
                    for (std::size_t w = 0; w < waves; ++w) {
                        const double kappa = kappas[w];
                        const Complex p = large[w], q = small[w];
                        const auto slope = [kappa](double s, Complex m, Complex e, Complex a, Complex b) {
                            return std::array<Complex, 2>{-kappa * s * a + m * b, kappa * s * b - e * a};
                        };
                        const auto a = slope(s0, m0, e0, p, q);
                        const auto b = slope(s1, m1, e1, p + 0.5 * d * a[0], q + 0.5 * d * a[1]);
                        const auto c = slope(s1, m1, e1, p + 0.5 * d * b[0], q + 0.5 * d * b[1]);
                        const auto f = slope(s2, m2, e2, p + d * c[0], q + d * c[1]);
                        large[w] = p + d / 6.0 * (a[0] + 2.0 * (b[0] + c[0]) + f[0]);
                        small[w] = q + d / 6.0 * (a[1] + 2.0 * (b[1] + c[1]) + f[1]);
                        if (!weight.empty()) {
                            // Simpson, the middle by the cubic through both ends and slopes
                            const auto past = slope(s2, m2, e2, large[w], small[w]);
                            const Complex middle = 0.5 * (p + large[w]) + d / 8.0 * (a[0] - past[0]);
                            const auto share = [&](std::size_t at) { return weight[at] * tin.stretch[at]; };
                            sum[w] += d / 6.0 *
                                      (share(i) * p + 4.0 * share(i + 1) * middle + share(i + 2) * large[w]);
                        }
                        if (i % 16 == 0) {
                            const double size = 1.0 / (std::abs(large[w]) + std::abs(small[w]));
                            large[w] *= size;
                            small[w] *= size;
                            sum[w] *= size;
                        }
                    }
                }
                const Complex momentum = tin.momentum[k];
                const Complex outside = 2.0 + tin.outside[k] / (kLight * kLight);
                riccati_bessel(momentum * edge, j, h, dj, dh);
                for (std::size_t w = 0; w < waves; ++w) {
                    const auto l = static_cast<std::size_t>(kappas[w] > 0 ? kappas[w] : -kappas[w] - 1);
                    const Complex slope = outside * small[w] / large[w] - static_cast<double>(kappas[w]) / edge;
                    const Complex value = Complex(0.0, 1.0) * (slope * j[l] - momentum * dj[l]) /
                                          (slope * h[l] - momentum * dh[l]);
                    t[k * waves + w] = value;
                    if (!weight.empty()) {
                        overlap[k * waves + w] = sum[w] * (j[l] + Complex(0.0, 1.0) * value * h[l]) / large[w];
                    }
                }
            }
        },
        control);
}

}  // namespace mdapy::analysis
