// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "analysis/positron.h"

#include <array>
#include <type_traits>

#include "analysis/fourier_lines.h"

namespace mdapy::analysis {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline std::size_t size(std::int64_t n) { return static_cast<std::size_t>(n); }

// The fields on a grid and what the steps do to them.
template <class Real>
class Space {
public:
    Space(const PositronSample& s, const PositronGrid& grid, const PositronBins& bins,
          const Control& control)
        : grid_(grid), n0_(grid.n[0]), n1_(grid.n[1]), n2_(grid.n[2]), half_(grid.n[2] / 2),
          lines0_(grid.n[0]), lines1_(grid.n[1]), lines2_(grid.n[2] / 2), control_{control.cancel, {}},
          potential_(size(grid.points())), x_(potential_.size()),
          h_(potential_.size()), p_(potential_.size()), q_(potential_.size()),
          waves_(size(static_cast<std::int64_t>(n0_) * n1_) * size(half_ + 1) * 2) {
        for (int k = 0; k <= half_; ++k) {
            turn_.push_back(static_cast<Real>(std::cos(2.0 * kPi * k / n2_)));
            turn_.push_back(static_cast<Real>(-std::sin(2.0 * kPi * k / n2_)));
        }
        each_row([&](std::int64_t row) {
            for (int k = 0; k < n2_; ++k) {
                double v = 0.0, w = 0.0;
                field(s, bins, row, k, v, w);
                potential_[size(row * n2_ + k)] = static_cast<Real>(v);
            }
        });
    }

    // Where the potential is low there is the positron.
    void guess() {
        Real least = potential_[0];
        for (const Real v : potential_) least = std::min(least, v);
        each_row([&](std::int64_t row) {
            for (int k = 0; k < n2_; ++k) {
                const std::size_t i = size(row * n2_ + k);
                x_[i] = static_cast<Real>(
                    std::exp(-2.0 * std::min(20.0, static_cast<double>(potential_[i] - least))));
            }
        });
    }
    // From the grid of every second point, linear between its points.
    void guess(const PositronGrid& coarse, const std::vector<Real>& state) {
        each_row([&](std::int64_t row) {
            const int i = static_cast<int>(row / n1_), j = static_cast<int>(row % n1_);
            for (int k = 0; k < n2_; ++k) {
                double sum = 0.0;
                for (int c = 0; c < 8; ++c) {
                    const int a = ((i + (c & 1)) / 2) % coarse.n[0];
                    const int b = ((j + (c >> 1 & 1)) / 2) % coarse.n[1];
                    const int d = ((k + (c >> 2)) / 2) % coarse.n[2];
                    sum += state[size((static_cast<std::int64_t>(a) * coarse.n[1] + b) * coarse.n[2] + d)];
                }
                x_[size(row * n2_ + k)] = static_cast<Real>(0.125 * sum);
            }
        });
    }

    std::vector<Real>& state() { return x_; }

    double apply() {
        const double norm = std::sqrt(sum<1>([&](std::size_t i, std::array<double, 1>& s) {
            s[0] += static_cast<double>(x_[i]) * x_[i];
        })[0]);
        const Real over = static_cast<Real>(1.0 / norm);
        each_row([&](std::int64_t row) {
            for (int k = 0; k < n2_; ++k) x_[size(row * n2_ + k)] *= over;
            std::copy_n(&x_[size(row * n2_)], n2_, wave_row(row));
        });
        filter([&](int a, int b, int c) { return positron_kinetic(grid_, a, b, c); });
        return sum<1>([&](std::size_t i, std::array<double, 1>& s, const Real w) {
            h_[i] = w + potential_[i] * x_[i];
            s[0] += static_cast<double>(x_[i]) * h_[i];
        })[0];
    }

    double residual(double energy) {
        const Real e = static_cast<Real>(energy);
        std::vector<double> parts(size(rows()));
        each_row([&](std::int64_t row) {
            double s = 0.0;
            Real* w = wave_row(row);
            for (int k = 0; k < n2_; ++k) {
                const std::size_t i = size(row * n2_ + k);
                w[k] = h_[i] - e * x_[i];
                s += static_cast<double>(w[k]) * w[k];
            }
            parts[size(row)] = s;
        });
        double total = 0.0;
        for (const double s : parts) total += s;
        return std::sqrt(total);
    }

    void precondition(double shift) {
        filter([&](int a, int b, int c) { return 1.0 / (positron_kinetic(grid_, a, b, c) + shift); });
    }

    PositronProducts products(double energy, double shift, bool last) {
        const Real e = static_cast<Real>(energy), s = static_cast<Real>(shift);
        const auto all = sum<kPositronProducts>(
            [&](std::size_t i, std::array<double, kPositronProducts>& t, const Real w) {
                const double x = x_[i], h = h_[i], v = w;
                const double g = h_[i] - e * x_[i] + (potential_[i] - s) * w;  // H w
                t[0] += x * v;
                t[2] += v * v;
                t[5] += x * h;
                t[6] += h * v;
                t[8] += v * g;
                if (!last) return;
                const double p = p_[i], q = q_[i];
                t[1] += x * p;
                t[3] += v * p;
                t[4] += p * p;
                t[7] += h * p;
                t[9] += v * q;
                t[10] += p * q;
            });
        return {all[0], all[1], all[2], all[3], all[4], all[5], all[6], all[7], all[8], all[9], all[10]};
    }

    double mix(double energy, double shift, const PositronMixture& m, bool last) {
        const Real e = static_cast<Real>(energy), s = static_cast<Real>(shift);
        const Real a = static_cast<Real>(m.a), b = static_cast<Real>(m.b);
        const Real c = static_cast<Real>(last ? m.c : 0.0);
        const auto all = sum<2>([&](std::size_t i, std::array<double, 2>& t, const Real w) {
            const Real g = h_[i] - e * x_[i] + (potential_[i] - s) * w;
            p_[i] = b * w + (last ? c * p_[i] : Real(0));
            q_[i] = b * g + (last ? c * q_[i] : Real(0));
            x_[i] = a * x_[i] + p_[i];
            h_[i] = a * h_[i] + q_[i];
            t[0] += static_cast<double>(x_[i]) * h_[i];
            t[1] += static_cast<double>(x_[i]) * x_[i];
        });
        return all[0] / all[1];
    }

    // The density of the positron per volume, and what of it each atom meets.
    void results(const PositronSample& s, const PositronBins& bins, double* density, double* shares) {
        double norm = 0.0;
        for (const Real x : x_) norm += static_cast<double>(x) * x;
        const double* c = grid_.cell;
        const double volume = std::abs(c[0] * (c[4] * c[8] - c[5] * c[7]) - c[1] * (c[3] * c[8] - c[5] * c[6]) +
                                       c[2] * (c[3] * c[7] - c[4] * c[6]));
        const double over = static_cast<double>(grid_.points()) / (volume * norm);
        each_row([&](std::int64_t row) {
            for (int k = 0; k < n2_; ++k) {
                const std::size_t i = size(row * n2_ + k);
                density[i] = over * x_[i] * x_[i];
                double v = 0.0, w = 0.0;
                field(s, bins, row, k, v, w);
                h_[i] = static_cast<Real>(w);  // of no more use else
            }
        });
        parallel_for(
            s.count, 1,
            [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t a = begin; a < end; ++a) {
                    share(s, a, norm, shares + 2 * a);
                }
            },
            control_);
    }

private:
    std::int64_t rows() const { return static_cast<std::int64_t>(n0_) * n1_; }
    Real* wave_row(std::int64_t row) { return &waves_[size(row) * size(half_ + 1) * 2]; }

    template <class Body>
    void each_row(Body body) const {
        parallel_for(
            rows(), 16,
            [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t row = begin; row < end; ++row) body(row);
            },
            control_);
    }

    // The sums over the points of what body adds up, a row after the other so that
    // they are the same with any number of threads; body(i, sums[, w]).
    template <std::size_t Count, class Body>
    std::array<double, Count> sum(Body body) {
        std::vector<std::array<double, Count>> parts(size(rows()), std::array<double, Count>{});
        each_row([&](std::int64_t row) {
            const Real* w = wave_row(row);
            std::array<double, Count> t{};
            for (int k = 0; k < n2_; ++k) {
                if constexpr (std::is_invocable_v<Body, std::size_t, std::array<double, Count>&, const Real>) {
                    body(size(row * n2_ + k), t, w[k]);
                } else {
                    body(size(row * n2_ + k), t);
                }
            }
            parts[size(row)] = t;
        });
        std::array<double, Count> out{};
        for (const auto& part : parts) {
            for (std::size_t c = 0; c < Count; ++c) out[c] += part[c];
        }
        return out;
    }

    // The waves of the real function in waves_ times what of(a, b, c) is for each,
    // and back.
    template <class Of>
    void filter(Of of) {
        constexpr std::size_t W = Lines<Real>::kLanes;
        const std::size_t columns = size(half_ + 1);
        parallel_for(
            n0_, 1,
            [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t i = begin; i < end; ++i) {
                    along_last(i, false);
                    along_second(i, false);
                }
            },
            control_);
        const double scale = 1.0 / (static_cast<double>(rows()) * half_);
        const std::size_t pitch = size(n1_) * columns, blocks = (pitch + W - 1) / W;
        parallel_for(
            static_cast<std::int64_t>(blocks), 4,
            [&](std::int64_t begin, std::int64_t end) {
                std::vector<Real> line(lines0_.block()), other(lines0_.block());
                for (std::int64_t b = begin; b < end; ++b) {
                    const std::size_t from = size(b) * W, lanes = std::min(W, pitch - from);
                    Real* at = waves_.data() + 2 * from;
                    take(lines0_, at, pitch, lanes, line.data());
                    lines0_.transform(line.data(), other.data(), false);
                    for (int a = 0; a < n0_; ++a) {
                        Real* point = line.data() + 2 * W * size(a);
                        for (std::size_t l = 0; l < lanes; ++l) {
                            const std::size_t column = from + l;
                            const Real f = static_cast<Real>(
                                scale * of(a, static_cast<int>(column / columns), static_cast<int>(column % columns)));
                            point[l] *= f;
                            point[W + l] *= f;
                        }
                    }
                    lines0_.transform(line.data(), other.data(), true);
                    give(lines0_, line.data(), pitch, lanes, at);
                }
            },
            control_);
        parallel_for(
            n0_, 1,
            [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t i = begin; i < end; ++i) {
                    along_second(i, true);
                    along_last(i, true);
                }
            },
            control_);
    }

    // Lines of points pitch complex numbers apart, and back.
    static void take(const Lines<Real>& plan, const Real* from, std::size_t pitch, std::size_t lanes, Real* line) {
        constexpr std::size_t W = Lines<Real>::kLanes;
        for (std::size_t j = 0; j < size(plan.size()); ++j) {
            for (std::size_t l = 0; l < lanes; ++l) {
                line[2 * W * j + l] = from[2 * (j * pitch + l)];
                line[2 * W * j + W + l] = from[2 * (j * pitch + l) + 1];
            }
        }
    }
    static void give(const Lines<Real>& plan, const Real* line, std::size_t pitch, std::size_t lanes, Real* to) {
        constexpr std::size_t W = Lines<Real>::kLanes;
        for (std::size_t j = 0; j < size(plan.size()); ++j) {
            for (std::size_t l = 0; l < lanes; ++l) {
                to[2 * (j * pitch + l)] = line[2 * W * j + l];
                to[2 * (j * pitch + l) + 1] = line[2 * W * j + W + l];
            }
        }
    }

    // The lines of a plane of the first direction along the second.
    void along_second(std::int64_t plane, bool inverse) {
        constexpr std::size_t W = Lines<Real>::kLanes;
        const std::size_t columns = size(half_ + 1);
        std::vector<Real> line(lines1_.block()), other(lines1_.block());
        for (std::size_t c = 0; c < columns; c += W) {
            Real* at = wave_row(plane * n1_) + 2 * c;
            const std::size_t lanes = std::min(W, columns - c);
            take(lines1_, at, columns, lanes, line.data());
            lines1_.transform(line.data(), other.data(), inverse);
            give(lines1_, line.data(), columns, lanes, at);
        }
    }

    // Real lines along the last direction to their waves 0 to n / 2, or back: the
    // even points as real and the odd ones as imaginary parts of a line of half the
    // length, whose waves z_k = e_k + i o_k give x_k = e_k + exp(-2 pi i k / n) o_k.
    void along_last(std::int64_t plane, bool inverse) {
        constexpr std::size_t W = Lines<Real>::kLanes;
        const std::size_t m = size(half_);
        std::vector<Real> line(lines2_.block()), other(lines2_.block());
        for (std::int64_t j = 0; j < n1_; j += static_cast<std::int64_t>(W)) {
            const std::size_t lanes = std::min(W, size(n1_ - j));
            Real* rows_at = wave_row(plane * n1_ + j);
            const std::size_t pitch = 2 * (m + 1);
            const auto pair = [&](std::size_t k, auto body) {
                for (std::size_t l = 0; l < lanes; ++l) body(rows_at + l * pitch + 2 * k, rows_at + l * pitch + 2 * (m - k), l);
            };
            if (!inverse) {
                for (std::size_t k = 0; k < m; ++k) {
                    for (std::size_t l = 0; l < lanes; ++l) {
                        line[2 * W * k + l] = rows_at[l * pitch + 2 * k];
                        line[2 * W * k + W + l] = rows_at[l * pitch + 2 * k + 1];
                    }
                }
                lines2_.transform(line.data(), other.data(), false);
                for (std::size_t k = 0; 2 * k <= m; ++k) {
                    const Real c = turn_[2 * k], d = turn_[2 * k + 1];
                    pair(k, [&](Real* one, Real* two, std::size_t l) {
                        const Real* a = &line[2 * W * k + l];
                        const Real* b = &line[2 * W * ((m - k) % m) + l];
                        const Real er = Real(0.5) * (a[0] + b[0]), ei = Real(0.5) * (a[W] - b[W]);
                        const Real or_ = Real(0.5) * (a[W] + b[W]), oi = Real(0.5) * (b[0] - a[0]);
                        const Real tr = c * or_ - d * oi, ti = c * oi + d * or_;
                        one[0] = er + tr;
                        one[1] = ei + ti;
                        two[0] = er - tr;
                        two[1] = ti - ei;
                    });
                }
                continue;
            }
            for (std::size_t k = 0; 2 * k <= m; ++k) {
                const Real c = turn_[2 * k], d = turn_[2 * k + 1];
                pair(k, [&](const Real* one, const Real* two, std::size_t l) {
                    const Real er = Real(0.5) * (one[0] + two[0]), ei = Real(0.5) * (one[1] - two[1]);
                    const Real tr = Real(0.5) * (one[0] - two[0]), ti = Real(0.5) * (one[1] + two[1]);
                    const Real or_ = c * tr + d * ti, oi = c * ti - d * tr;
                    Real* a = &line[2 * W * k + l];
                    a[0] = er - oi;
                    a[W] = ei + or_;
                    if (k > 0) {
                        Real* b = &line[2 * W * (m - k) + l];
                        b[0] = er + oi;
                        b[W] = or_ - ei;
                    }
                });
            }
            lines2_.transform(line.data(), other.data(), true);
            for (std::size_t k = 0; k < m; ++k) {
                for (std::size_t l = 0; l < lanes; ++l) {
                    rows_at[l * pitch + 2 * k] = line[2 * W * k + l];
                    rows_at[l * pitch + 2 * k + 1] = line[2 * W * k + W + l];
                }
            }
        }
    }

    void field(const PositronSample& s, const PositronBins& bins, std::int64_t row, int k,
               double& potential, double& enhancement) const {
        double f[3], at[3];
        positron_point(grid_, static_cast<int>(row / n1_), static_cast<int>(row % n1_), k, f, at);
        positron_field(s.functional, grid_, s.tables, bins, f, at, potential, enhancement);
    }

    // What an atom has of the electrons that the positron meets: the sum over the
    // points around it.
    void share(const PositronSample& s, std::int64_t atom, double norm, double* out) const {
        const double* at = s.positions + 3 * atom;
        const int kind = s.kinds[atom];
        const double cutoff = s.tables.cutoffs[kind];
        int from[3], to[3];
        for (int d = 0; d < 3; ++d) {
            double f = 0.0, across = 0.0;
            for (int c = 0; c < 3; ++c) {
                f += at[c] * grid_.inverse[3 * c + d];
                across += grid_.inverse[3 * c + d] * grid_.inverse[3 * c + d];
            }
            const double reach = cutoff * std::sqrt(across);
            from[d] = static_cast<int>(std::ceil((f - reach) * grid_.n[d]));
            to[d] = static_cast<int>(std::floor((f + reach) * grid_.n[d]));
            if (!s.images) {
                from[d] = std::max(from[d], 0);
                to[d] = std::min(to[d], grid_.n[d] - 1);
            }
        }
        const auto wrap = [](int i, int n) { return ((i % n) + n) % n; };
        double all = 0.0, core = 0.0;
        for (int i = from[0]; i <= to[0]; ++i) {
            for (int j = from[1]; j <= to[1]; ++j) {
                const std::int64_t row = static_cast<std::int64_t>(wrap(i, n0_)) * n1_ + wrap(j, n1_);
                for (int k = from[2]; k <= to[2]; ++k) {
                    double f[3], p[3], r2 = 0.0;
                    positron_point(grid_, i, j, k, f, p);
                    for (int d = 0; d < 3; ++d) r2 += (p[d] - at[d]) * (p[d] - at[d]);
                    if (!(r2 < cutoff * cutoff)) continue;
                    const std::size_t point = size(row * n2_ + wrap(k, n2_));
                    const PositronValues v =
                        positron_atom(s.tables, kind, std::max(std::sqrt(r2), grid_.nearest));
                    const double w = static_cast<double>(x_[point]) * x_[point] * h_[point];
                    all += w * v.density;
                    core += w * v.core;
                }
            }
        }
        out[0] = all / norm;
        out[1] = core / norm;
    }

    PositronGrid grid_;
    int n0_, n1_, n2_, half_;
    Lines<Real> lines0_, lines1_, lines2_;
    Control control_;
    std::vector<Real> turn_;
    std::vector<Real> potential_, x_, h_, p_, q_;
    std::vector<Real> waves_;  // complex, n0 x n1 x (n2 / 2 + 1); a real row of n2 at the head of each
};

}  // namespace

template <class Real>
PositronResult positron_state(const PositronSample& s, double* density, double* shares,
                              const Control& control) {
    const PositronAtoms atoms(s.grid, s.tables, s.count, s.positions, s.kinds, s.images);
    const PositronBins bins = atoms.view();
    std::vector<Real> start;
    if (can_coarsen(s.grid)) {
        Space<Real> coarse(s, coarser(s.grid), bins, control);
        coarse.guess();
        positron_ground(coarse, std::max(s.tolerance, 1e-4), s.steps, {control.cancel, {}});
        start.swap(coarse.state());
    }
    Space<Real> space(s, s.grid, bins, control);
    if (!start.empty()) {
        space.guess(coarser(s.grid), start);
    } else {
        space.guess();
    }
    const PositronResult result = positron_ground(space, s.tolerance, s.steps, control);
    space.results(s, bins, density, shares);
    return result;
}

template PositronResult positron_state<float>(const PositronSample&, double*, double*, const Control&);
template PositronResult positron_state<double>(const PositronSample&, double*, double*, const Control&);

}  // namespace mdapy::analysis
