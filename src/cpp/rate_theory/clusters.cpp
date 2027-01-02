// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "rate_theory/clusters.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <numeric>
#include <ranges>
#include <utility>

#include "rate_theory/band.h"

namespace mdapy::rate_theory {

namespace {

constexpr double kBoltzmann = 8.617333262e-5;  // eV/K

// The class of a size, kNothing for 0 and kBelow or kAbove outside.
std::int32_t class_of(std::int64_t size, std::span<const std::int64_t> low,
                      std::span<const std::int64_t> high) {
    if (size == 0) return kNothing;
    if (size < low.front()) return kBelow;
    if (size > high.back()) return kAbove;
    const auto next = std::ranges::upper_bound(low, size);
    return static_cast<std::int32_t>(next - low.begin()) - 1;
}

// Calls add(offset, weight) for the points that sum a polynomial up to degree 9 over
// `count` consecutive integers exactly, offsets from their middle: every integer up to
// 5, else the Gauss points of the discrete measure (Gram polynomials).
template <std::invocable<double, double> Add>
void sum_points(std::int64_t count, Add add) {
    const auto n = static_cast<double>(count);
    if (count <= 5) {
        for (std::int64_t i = 0; i < count; ++i) add(static_cast<double>(i) - (n - 1) / 2, 1.0);
        return;
    }
    // the squares of the off-diagonal elements of the Jacobi matrix
    const auto b = [n](double k) { return k * k * (n * n - k * k) / (4 * (4 * k * k - 1)); };
    const double b1 = b(1), b2 = b(2), b3 = b(3), b4 = b(4);
    const double half = (b1 + b2 + b3 + b4) / 2, product = b1 * b3 + b1 * b4 + b2 * b4;
    const double far = half + std::sqrt(half * half - product), near = product / far;
    // the weights from the sums of offset^2 and offset^4
    const double second = n * b1 / 2, fourth = second * (b1 + b2);
    const double far_weight = (fourth - near * second) / (far * (far - near));
    const double near_weight = (far * second - fourth) / (near * (far - near));
    add(0.0, n - 2 * (far_weight + near_weight));
    for (const double sign : {-1.0, 1.0}) {
        add(sign * std::sqrt(near), near_weight);
        add(sign * std::sqrt(far), far_weight);
    }
}

struct Strength {
    double value, slope;  // in 1/A^2, and with the strength of the other sinks
};

// A sink at the surface of a body whose other sinks have the strength k2, defined by
// loss = D value <c> with the mean concentration. size2: the square of the length L
// with u = L sqrt(k2); alone: value of the body alone times size2; a, b: of its series
// in u^2; filled: 1 - c/c(infinity) averaged over the body, T(u), and its derivative.
template <std::invocable<double> Filled>
Strength surface(double k2, double size2, double alone, double a, double b, Filled filled) {
    const double x = std::max(k2, 0.0) * size2;
    if (x < 1e-2) {
        return {alone / size2 * (1 + a * x - b * x * x), alone * (a - 2 * b * x)};
    }
    const double u = std::sqrt(x);
    const auto [t, slope] = filled(u);
    const double rest = 1 - t;
    return {x / size2 * t / rest, t / rest + u * slope / (2 * rest * rest)};
}

Strength foil(double k2, double thickness) {
    return surface(k2, thickness * thickness / 4, 3.0, 1.0 / 15, 1.0 / 525, [](double u) {
        const double h = std::tanh(u), t = h / u;
        return std::pair(t, (1 - h * h - t) / u);
    });
}

Strength grain(double k2, double radius) {
    return surface(k2, radius * radius, 15.0, 1.0 / 35, 1.0 / 2205, [](double u) {
        const double c = 1 / std::tanh(u), t = 3 * (u * c - 1) / (u * u);
        return std::pair(t, 3 * (c + u * (1 - c * c)) / (u * u) - 2 * t / u);
    });
}

// RODAS4 of Hairer and Wanner (Solving Ordinary Differential Equations II): linearly
// implicit, six stages, order 4 with an error estimate of order 3, L-stable.
constexpr std::size_t kStages = 6;
constexpr double kGamma = 0.25;
constexpr double kTime[kStages] = {0.0, 0.386, 0.21, 0.63, 1.0, 1.0};
constexpr double kTimeSlope[kStages] = {0.25, -0.1043, 0.1035, -0.0362, 0.0, 0.0};
constexpr double kArgument[kStages][kStages] = {
    {},
    {1.544},
    {0.9466785280815826, 0.2557011698983284},
    {3.314825187068521, 2.896124015972201, 0.9986419139977817},
    {1.221224509226641, 6.019134481288629, 12.53708333932087, -0.6878860361058950},
    {1.221224509226641, 6.019134481288629, 12.53708333932087, -0.6878860361058950, 1.0}};
constexpr double kSlope[kStages][kStages] = {
    {},
    {-5.6688},
    {-2.430093356833875, -0.2063599157091915},
    {-0.1073529058151375, -9.594562251023355, -20.47028614809616},
    {7.496443313967647, -10.24680431464352, -33.99990352819905, 11.70890893206160},
    {8.083246795921522, -7.981132988064893, -31.52159432874371, 16.31930543123136,
     -6.058818238834054}};

constexpr double kAbsolute = 1e-25;  // concentrations below it count as this
constexpr double kTail = 1e-10;      // classes below this part of the clusters count as it

}  // namespace

Nodes reaction_nodes(std::span<const std::int64_t> low, std::span<const std::int64_t> high,
                     std::span<const std::int64_t> mobile) {
    Nodes nodes;
    for (std::size_t i = 0; i < mobile.size(); ++i) {
        const std::int64_t m = mobile[i];
        for (std::size_t k = 0; k < low.size(); ++k) {
            if (std::ranges::find(mobile, low[k]) != mobile.end()) continue;
            for (std::int64_t first = low[k], last = 0; first <= high[k]; first = last + 1) {
                const std::int32_t to = class_of(first + m, low, high);
                last = high[k];
                if (to >= 0) last = std::min(last, high[static_cast<std::size_t>(to)] - m);
                if (to == kNothing) last = first;
                if (to == kBelow) last = std::min(last, low.front() - 1 - m);
                const double middle = static_cast<double>(first) +
                                      static_cast<double>(last - first) / 2;
                sum_points(last - first + 1, [&](double offset, double weight) {
                    nodes.mobile.push_back(static_cast<std::int32_t>(i));
                    nodes.from.push_back(static_cast<std::int32_t>(k));
                    nodes.to.push_back(to);
                    nodes.size.push_back(middle + offset);
                    nodes.weight.push_back(weight);
                });
            }
        }
    }
    return nodes;
}

// The unknowns are those of the immobile classes in the order of the sizes, then the
// mobile clusters, and the six accounts after them where a vector has room for them.
class RateEquations::System {
public:
    explicit System(const Sample& sample);

    void set_temperature(double temperature);
    // change of the unknowns in a second; with `slopes` also the derivatives of it
    Accounts evaluate(std::span<const double> y, double dose_rate, std::span<double> f,
                      bool slopes);
    // factors g - J; balance: the mobile cluster whose equation gives way to that of
    // the content
    bool factor(double g, std::size_t balance);
    // solves (g - J) x = r, content: the right-hand side of the balance
    void solve(std::span<const double> r, double content, std::span<double> x);

    Report run(const Stage& stage, double tolerance, std::int64_t max_steps,
               std::span<double> y, std::span<const double> times, std::span<double> saved,
               const Control& control);

    std::vector<double> unknowns(std::span<const double> state) const;
    void expand(std::span<const double> y, std::span<double> state) const;

    std::size_t size() const { return count_; }
    std::size_t classes() const { return at_.size(); }

private:
    // The reactions of one mobile cluster that take a class to another. The elements
    // [a][b] are sums over the nodes of psi_a phi_b: what the unknown b of a class
    // adds to the change of the number (a = 0), of the moment of the class left
    // (a = 1) and of the class reached (a = 2).
    struct Flow {
        std::size_t mobile, from;
        std::ptrdiff_t to;  // unknown, or one of kNothing, kBelow, kAbove
        int from_width, to_width;
        std::size_t first_node, last_node;
        double forward[3][2];
        double reverse[3][2];
        double content[2];  // of what outgrows the largest size
    };
    struct Pair {
        std::size_t first, second;
        std::ptrdiff_t to;
        double first_absorption, second_absorption, energy;
        double forward, reverse;
    };
    struct Shape {  // of a class
        double middle, count, deviation;
        int width;
        // the concentration of a size per unit of each unknown
        double part(int b, double x) const {
            return b == 0 ? 1 / count : (x - middle) / (count * deviation);
        }
        double moment(double x) const { return (x - middle) / deviation; }
    };

    double flux_gain(const Flow& flow, int a, std::span<const double> y) const {
        double value = 0.0;
        for (int b = 0; b < flow.from_width; ++b) {
            value += flow.forward[a][b] * y[flow.from + static_cast<std::size_t>(b)];
        }
        return value;
    }
    // adds to the element (row, column) of the Jacobian, of unknowns
    void add(std::size_t row, std::size_t column, double value) {
        if (row < immobile_ && column < immobile_) {
            band_(row, column) += value;
        } else if (row < immobile_) {
            columns_[row * mobile_ + column - immobile_] += value;
        } else {
            rows_[(row - immobile_) * count_ + column] += value;
        }
    }
    double error(std::span<const double> before, std::span<const double> after,
                 std::span<const double> difference, double tolerance) const;

    std::size_t immobile_ = 0, mobile_, count_;
    std::vector<std::size_t> at_;  // first unknown of each class
    std::vector<Shape> shapes_;
    std::vector<std::size_t> number_;  // of each unknown, that of the number of its class
    std::vector<double> content_;      // signed defects of a unit of each unknown
    std::vector<double> production_;   // of each unknown per displaced atom
    std::vector<double> prefactor_, barrier_, energy_, line_;
    double thickness_, radius_;
    std::vector<Flow> flows_;
    std::vector<Pair> pairs_;
    std::vector<double> node_energy_;
    std::vector<std::array<double, 3>> node_moment_;  // psi_a times the absorption and weight
    std::vector<std::array<double, 2>> node_part_;    // phi_b of the class reached

    std::vector<double> diffusion_, equilibrium_;  // at the temperature
    Band band_, factored_;
    std::vector<double> columns_, rows_;  // (immobile, mobile) and (mobile, unknowns)
    std::vector<double> loss_, loss_slope_;
    std::array<std::vector<double>, kAccounts> account_slope_;  // of absorbed and outgrown
    std::vector<double> border_;  // the factored matrix applied to the columns
    std::vector<double> bottom_;  // the rows with the balance in its place
    std::vector<double> small_;   // factors of what is left for the mobile clusters
    std::vector<std::size_t> order_;
};

namespace {

std::size_t immobile_unknowns(const Sample& s) {
    std::size_t n = 0;
    for (std::size_t k = 0; k < s.low.size(); ++k) {
        if (std::ranges::find(s.mobile, s.low[k]) == s.mobile.end()) {
            n += s.high[k] > s.low[k] ? 2 : 1;
        }
    }
    return n;
}

// The most unknowns between two that react: with groups two per class.
std::size_t half_width(const Sample& s) {
    std::vector<std::size_t> at(s.low.size());
    std::size_t n = 0;
    for (std::size_t k = 0; k < s.low.size(); ++k) {
        at[k] = n;
        if (std::ranges::find(s.mobile, s.low[k]) == s.mobile.end()) {
            n += s.high[k] > s.low[k] ? 2 : 1;
        }
    }
    std::size_t half = 1;
    for (std::size_t i = 0; i < s.node_to.size(); ++i) {
        if (s.node_to[i] < 0) continue;
        const auto to = static_cast<std::size_t>(s.node_to[i]);
        if (std::ranges::find(s.mobile, s.low[to]) != s.mobile.end()) continue;
        const auto [a, b] = std::minmax(at[static_cast<std::size_t>(s.node_from[i])], at[to]);
        half = std::max(half, b - a + 1);
    }
    return half;
}

}  // namespace

RateEquations::System::System(const Sample& s)
    : immobile_(immobile_unknowns(s)),
      mobile_(s.mobile.size()),
      count_(immobile_ + mobile_),
      prefactor_(s.prefactor.begin(), s.prefactor.end()),
      barrier_(s.barrier.begin(), s.barrier.end()),
      energy_(s.energy.begin(), s.energy.end()),
      line_(s.line.begin(), s.line.end()),
      thickness_(s.thickness),
      radius_(s.radius),
      node_energy_(s.node_energy.begin(), s.node_energy.end()),
      diffusion_(mobile_),
      equilibrium_(mobile_),
      band_(immobile_, half_width(s)),
      factored_(band_),
      columns_(immobile_ * mobile_),
      rows_(mobile_ * count_),
      loss_(mobile_),
      loss_slope_(mobile_ * count_),
      border_(immobile_ * mobile_),
      bottom_(mobile_ * count_),
      small_(mobile_ * mobile_),
      order_(mobile_) {
    for (auto& slope : account_slope_) slope.resize(count_);
    number_.resize(count_);
    content_.resize(count_);
    production_.resize(count_);
    std::size_t next = 0;
    for (std::size_t k = 0; k < s.low.size(); ++k) {
        const auto n = static_cast<double>(s.high[k] - s.low[k] + 1);
        const Shape shape{.middle = static_cast<double>(s.low[k]) + (n - 1) / 2,
                          .count = n,
                          .deviation = std::sqrt((n * n - 1) / 12),
                          .width = n > 1 ? 2 : 1};
        const auto found = std::ranges::find(s.mobile, s.low[k]);
        std::size_t at = next;
        if (found != s.mobile.end()) {
            at = immobile_ + static_cast<std::size_t>(found - s.mobile.begin());
        } else {
            next += static_cast<std::size_t>(shape.width);
        }
        at_.push_back(at);
        shapes_.push_back(shape);
        number_[at] = at;
        content_[at] = shape.middle;
        production_[at] = s.production[k];
        if (shape.width == 2) {
            number_[at + 1] = at;
            content_[at + 1] = shape.deviation;
        }
    }

    const auto unknown = [&](std::int32_t to) {
        return to < 0 ? static_cast<std::ptrdiff_t>(to)
                      : static_cast<std::ptrdiff_t>(at_[static_cast<std::size_t>(to)]);
    };
    const std::size_t nodes = s.node_size.size();
    node_moment_.resize(nodes);
    node_part_.resize(nodes);
    for (std::size_t i = 0; i < nodes; ++i) {
        const auto k = static_cast<std::size_t>(s.node_from[i]);
        const bool new_flow = i == 0 || s.node_mobile[i] != s.node_mobile[i - 1] ||
                              s.node_from[i] != s.node_from[i - 1] ||
                              s.node_to[i] != s.node_to[i - 1];
        const Shape& from = shapes_[k];
        if (new_flow) {
            flows_.push_back({.mobile = static_cast<std::size_t>(s.node_mobile[i]),
                              .from = at_[k],
                              .to = unknown(s.node_to[i]),
                              .from_width = from.width,
                              .to_width = 1,
                              .first_node = i,
                              .last_node = i,
                              .forward = {},
                              .reverse = {},
                              .content = {}});
        }
        Flow& flow = flows_.back();
        flow.last_node = i + 1;
        const double x = s.node_size[i];
        const double reached = x + static_cast<double>(s.mobile[flow.mobile]);
        const double rate = s.node_weight[i] * s.node_absorption[i];
        std::array<double, 3> moment{rate, from.width == 2 ? rate * from.moment(x) : 0.0, 0.0};
        node_part_[i] = {1.0, 0.0};  // of the perfect crystal
        if (flow.to >= 0) {
            const Shape& to = shapes_[static_cast<std::size_t>(s.node_to[i])];
            flow.to_width = to.width;
            node_part_[i][0] = to.part(0, reached);
            if (to.width == 2) {
                moment[2] = rate * to.moment(reached);
                node_part_[i][1] = to.part(1, reached);
            }
        }
        node_moment_[i] = moment;
        for (int b = 0; b < from.width; ++b) {
            const double part = from.part(b, x);
            for (std::size_t a = 0; a < 3; ++a) flow.forward[a][b] += moment[a] * part;
            flow.content[b] += rate * part * std::abs(reached);
        }
    }
    for (std::size_t i = 0; i < s.pair_to.size(); ++i) {
        pairs_.push_back({.first = static_cast<std::size_t>(s.pair_first[i]),
                          .second = static_cast<std::size_t>(s.pair_second[i]),
                          .to = unknown(s.pair_to[i]),
                          .first_absorption = s.pair_first_absorption[i],
                          .second_absorption = s.pair_second_absorption[i],
                          .energy = s.pair_energy[i],
                          .forward = 0.0,
                          .reverse = 0.0});
    }
}

std::vector<double> RateEquations::System::unknowns(std::span<const double> state) const {
    std::vector<double> y(count_ + kAccounts);
    for (std::size_t k = 0; k < at_.size(); ++k) {
        for (int b = 0; b < shapes_[k].width; ++b) {
            const auto i = static_cast<std::size_t>(b);
            y[at_[k] + i] = state[2 * k + i];
        }
    }
    return y;
}

void RateEquations::System::expand(std::span<const double> y, std::span<double> state) const {
    for (std::size_t k = 0; k < at_.size(); ++k) {
        state[2 * k] = y[at_[k]];
        state[2 * k + 1] = shapes_[k].width == 2 ? y[at_[k] + 1] : 0.0;
    }
}

void RateEquations::System::set_temperature(double temperature) {
    const double beta = 1 / (kBoltzmann * temperature);
    for (std::size_t i = 0; i < mobile_; ++i) {
        diffusion_[i] = prefactor_[i] * std::exp(-barrier_[i] * beta);
        equilibrium_[i] = std::exp(-energy_[i] * beta);
    }
    for (Flow& flow : flows_) {
        for (auto& row : flow.reverse) std::ranges::fill(row, 0.0);
        if (flow.to == kBelow || flow.to == kAbove) continue;
        for (std::size_t i = flow.first_node; i < flow.last_node; ++i) {
            const double back = diffusion_[flow.mobile] * std::exp(-node_energy_[i] * beta);
            for (std::size_t a = 0; a < 3; ++a) {
                const double value = back * node_moment_[i][a];
                flow.reverse[a][0] += value * node_part_[i][0];
                flow.reverse[a][1] += value * node_part_[i][1];
            }
        }
    }
    for (Pair& pair : pairs_) {
        pair.forward = (pair.first_absorption * diffusion_[pair.first] +
                        pair.second_absorption * diffusion_[pair.second]) /
                       (pair.first == pair.second ? 2 : 1);
        pair.reverse = pair.forward * std::exp(-pair.energy * beta);
    }
}

Accounts RateEquations::System::evaluate(std::span<const double> y, double dose_rate,
                                         std::span<double> f, bool slopes) {
    Accounts accounts{};
    for (std::size_t i = 0; i < count_; ++i) {
        f[i] = production_[i] * dose_rate;
        accounts[content_[i] < 0 ? 0 : 1] += f[i] * std::abs(content_[i]);
    }
    std::ranges::fill(loss_, 0.0);
    if (slopes) {
        band_.clear();
        std::ranges::fill(columns_, 0.0);
        std::ranges::fill(rows_, 0.0);
        std::ranges::fill(loss_slope_, 0.0);
        for (auto& slope : account_slope_) std::ranges::fill(slope, 0.0);
    }

    for (const Flow& flow : flows_) {
        const std::size_t mobile = immobile_ + flow.mobile;
        const double diffusion = diffusion_[flow.mobile], c = y[mobile];
        double gain[3], change[3];
        for (int a = 0; a < 3; ++a) {
            gain[a] = diffusion * flux_gain(flow, a, y);
            change[a] = c * gain[a];
            if (flow.to == kNothing) change[a] -= flow.reverse[a][0];
            for (int b = 0; flow.to >= 0 && b < flow.to_width; ++b) {
                change[a] -= flow.reverse[a][b] * y[static_cast<std::size_t>(flow.to + b)];
            }
        }
        loss_[flow.mobile] += gain[0];
        // the unknowns that change: the sign and the row of the sums of each
        struct Target {
            std::size_t unknown;
            double sign;
            int a;
        };
        std::array<Target, 5> targets;
        std::size_t used = 0;
        targets[used++] = {flow.from, -1.0, 0};
        targets[used++] = {mobile, -1.0, 0};
        if (flow.from_width == 2) targets[used++] = {flow.from + 1, -1.0, 1};
        if (flow.to >= 0) {
            const auto to = static_cast<std::size_t>(flow.to);
            targets[used++] = {to, 1.0, 0};
            if (flow.to_width == 2) targets[used++] = {to + 1, 1.0, 2};
        }
        const auto active = std::span(targets).first(used);
        for (const auto& [unknown, sign, a] : active) f[unknown] += sign * change[a];

        const bool outgrown = flow.to == kBelow || flow.to == kAbove;
        const std::size_t account = flow.to == kBelow ? 4 : 5;
        double content = 0.0;
        for (int b = 0; outgrown && b < flow.from_width; ++b) {
            content += diffusion * flow.content[b] * y[flow.from + static_cast<std::size_t>(b)];
        }
        if (outgrown) accounts[account] += c * content;
        if (!slopes) continue;
        for (const auto& [unknown, sign, a] : active) {
            add(unknown, mobile, sign * gain[a]);
            for (int b = 0; b < flow.from_width; ++b) {
                add(unknown, flow.from + static_cast<std::size_t>(b),
                    sign * c * diffusion * flow.forward[a][b]);
            }
            for (int b = 0; flow.to >= 0 && b < flow.to_width; ++b) {
                add(unknown, static_cast<std::size_t>(flow.to + b), -sign * flow.reverse[a][b]);
            }
        }
        for (int b = 0; b < flow.from_width; ++b) {
            const std::size_t column = flow.from + static_cast<std::size_t>(b);
            loss_slope_[flow.mobile * count_ + column] += diffusion * flow.forward[0][b];
            if (outgrown) account_slope_[account][column] += c * diffusion * flow.content[b];
        }
        if (outgrown) account_slope_[account][mobile] += content;
    }

    for (const Pair& pair : pairs_) {
        const std::size_t first = immobile_ + pair.first, second = immobile_ + pair.second;
        const double a = y[first], b = y[second];
        const double back = pair.to >= 0 ? y[static_cast<std::size_t>(pair.to)] : 1.0;
        const double change = pair.forward * a * b - pair.reverse * back;
        f[first] -= change;
        f[second] -= change;
        if (pair.to >= 0) f[static_cast<std::size_t>(pair.to)] += change;
        loss_[pair.first] += pair.forward * b;
        loss_[pair.second] += pair.forward * a;
        if (!slopes) continue;
        loss_slope_[pair.first * count_ + second] += pair.forward;
        loss_slope_[pair.second * count_ + first] += pair.forward;
        const auto derive = [&](std::size_t row, double sign) {
            add(row, first, sign * pair.forward * b);
            add(row, second, sign * pair.forward * a);
            if (pair.to >= 0) add(row, static_cast<std::size_t>(pair.to), -sign * pair.reverse);
        };
        derive(first, -1.0);
        derive(second, -1.0);
        if (pair.to >= 0) derive(static_cast<std::size_t>(pair.to), 1.0);
    }

    // the fixed sinks; those at a surface depend on all other losses
    for (std::size_t i = 0; i < mobile_; ++i) {
        const std::size_t mobile = immobile_ + i;
        const double diffusion = diffusion_[i], over = y[mobile] - equilibrium_[i];
        double strength = line_[i], slope = 0.0;
        if (diffusion > 0.0) {
            const double others = line_[i] + loss_[i] / diffusion;
            for (const auto& [size, law] : {std::pair(thickness_, &foil), std::pair(radius_, &grain)}) {
                if (size == 0.0) continue;
                const Strength sink = law(others, size);
                strength += sink.value;
                slope += sink.slope;
            }
        }
        const double defects = std::abs(content_[mobile]);
        const std::size_t account = content_[mobile] < 0 ? 2 : 3;
        f[mobile] -= diffusion * strength * over;
        accounts[account] += defects * diffusion * strength * over;
        if (!slopes) continue;
        add(mobile, mobile, -diffusion * strength);
        account_slope_[account][mobile] += defects * diffusion * strength;
        if (slope == 0.0) continue;
        for (std::size_t j = 0; j < count_; ++j) {
            const double value = over * slope * loss_slope_[i * count_ + j];
            rows_[i * count_ + j] -= value;
            account_slope_[account][j] += defects * value;
        }
    }
    return accounts;
}

// The equation of one mobile cluster is replaced by the sum of all equations weighted
// with the content. The reactions cancel in this sum exactly and not by rounding, so
// that no content is lost in a long time. What is left for the mobile clusters is then
// eliminated with this equation last: their concentrations differ by many orders, and
// rounding of the largest must not reach the others.
bool RateEquations::System::factor(double g, std::size_t balance) {
    factored_.shifted(g, band_);
    if (!factored_.factor()) return false;
    std::ranges::transform(columns_, border_.begin(), [](double v) { return -v; });
    factored_.solve(border_, mobile_);
    std::ranges::transform(rows_, bottom_.begin(), [](double v) { return -v; });
    for (std::size_t i = 0; i < mobile_; ++i) bottom_[i * count_ + immobile_ + i] += g;
    for (std::size_t j = 0; j < count_; ++j) {
        bottom_[balance * count_ + j] = g * content_[j] + account_slope_[3][j] +
                                        account_slope_[5][j] - account_slope_[2][j] -
                                        account_slope_[4][j];
    }
    std::iota(order_.begin(), order_.end(), std::size_t{0});
    std::rotate(order_.begin() + static_cast<std::ptrdiff_t>(balance),
                order_.begin() + static_cast<std::ptrdiff_t>(balance) + 1, order_.end());
    for (std::size_t i = 0; i < mobile_; ++i) {
        const auto row = std::span(bottom_).subspan(order_[i] * count_, count_);
        for (std::size_t j = 0; j < mobile_; ++j) {
            double value = row[immobile_ + order_[j]];
            for (std::size_t k = 0; k < immobile_; ++k) {
                value -= row[k] * border_[k * mobile_ + order_[j]];
            }
            small_[i * mobile_ + j] = value;
        }
    }
    for (std::size_t k = 0; k < mobile_; ++k) {
        const double pivot = small_[k * mobile_ + k];
        if (pivot == 0.0 || !std::isfinite(pivot)) return false;
        for (std::size_t i = k + 1; i < mobile_; ++i) {
            const double f = small_[i * mobile_ + k] /= pivot;
            for (std::size_t j = k + 1; j < mobile_; ++j) {
                small_[i * mobile_ + j] -= f * small_[k * mobile_ + j];
            }
        }
    }
    return true;
}

void RateEquations::System::solve(std::span<const double> r, double content,
                                  std::span<double> x) {
    std::ranges::copy(r.first(immobile_), x.begin());
    factored_.solve(x.first(immobile_), 1);
    const auto z = x.subspan(immobile_, mobile_);
    std::vector<double> b(mobile_);
    for (std::size_t i = 0; i < mobile_; ++i) {
        b[i] = i + 1 == mobile_ ? content : r[immobile_ + order_[i]];
        const auto row = std::span(bottom_).subspan(order_[i] * count_, immobile_);
        b[i] -= std::inner_product(row.begin(), row.end(), x.begin(), 0.0);
        for (std::size_t k = 0; k < i; ++k) b[i] -= small_[i * mobile_ + k] * b[k];
    }
    for (std::size_t i = mobile_; i-- > 0;) {
        for (std::size_t j = i + 1; j < mobile_; ++j) b[i] -= small_[i * mobile_ + j] * b[j];
        b[i] /= small_[i * mobile_ + i];
        z[order_[i]] = b[i];
    }
    for (std::size_t k = 0; k < immobile_; ++k) {
        const auto row = std::span(border_).subspan(k * mobile_, mobile_);
        x[k] -= std::inner_product(row.begin(), row.end(), z.begin(), 0.0);
    }
}

// The error of a step in units of what the tolerance allows: the mean square of all
// unknowns, and a third of the largest of the mobile clusters. The moment of a class is
// judged by its number, classes with few clusters by the whole population.
double RateEquations::System::error(std::span<const double> before,
                                    std::span<const double> after,
                                    std::span<const double> difference, double tolerance) const {
    const auto largest = [&](std::size_t i) {
        return std::max(std::abs(before[i]), std::abs(after[i]));
    };
    double population = 0.0;
    for (std::size_t i = 0; i < immobile_; ++i) {
        if (number_[i] == i) population += std::abs(after[i]);
    }
    double sum = 0.0, most = 0.0;
    for (std::size_t i = 0; i < count_; ++i) {
        const double least = i < immobile_ ? kTail * population : 0.0;
        const double allowed =
            tolerance * std::max({largest(i), largest(number_[i]), least}) + kAbsolute;
        const double part = std::abs(difference[i]) / allowed;
        sum += part * part;
        if (i >= immobile_) most = std::max(most, part);
    }
    return std::max(std::sqrt(sum / static_cast<double>(count_)), most / 3);
}

Report RateEquations::System::run(const Stage& stage, double tolerance, std::int64_t max_steps,
                                  std::span<double> y, std::span<const double> times,
                                  std::span<double> saved, const Control& control) {
    const bool ramp = stage.first_temperature != stage.last_temperature;
    const auto set_time = [&](double t) {
        set_temperature(stage.first_temperature + (stage.last_temperature -
                                                   stage.first_temperature) *
                                                      (t / stage.duration));
    };
    const std::size_t total = count_ + kAccounts;
    std::vector<double> f(count_), later(count_), r(count_), argument(total), after(total);
    std::array<std::vector<double>, kStages> parts;
    for (auto& part : parts) part.resize(total);
    std::size_t next_time = 0;
    const auto save = [&](double t) {
        for (; next_time < times.size() && times[next_time] <= t; ++next_time) {
            const auto row =
                saved.subspan(next_time * (2 * classes() + kAccounts), 2 * classes() + kAccounts);
            expand(y, row);
            std::ranges::copy(y.subspan(count_, kAccounts),
                              row.subspan(2 * classes()).begin());
        }
    };

    Report report{.outcome = Outcome::finished, .time = 0.0, .steps = 0, .rejected = 0};
    double& t = report.time;
    save(0.0);
    set_time(0.0);
    double h = std::min(1e-6 * stage.duration, 1e-9);
    while (t < stage.duration) {
        if (control.cancel != nullptr && control.cancel->cancelled()) throw Cancelled();
        if (control.monitor && (report.steps + report.rejected) % 16 == 0 &&
            !control.monitor(static_cast<std::int64_t>(1000 * (t / stage.duration)), 1000)) {
            throw Cancelled();
        }
        if (report.steps + report.rejected == max_steps) {
            report.outcome = Outcome::too_many_steps;
            return report;
        }
        // a step that would pass the next time, or nearly reach it, ends there
        const double target = next_time < times.size() ? times[next_time] : stage.duration;
        const bool reaches = t + 1.0001 * h >= target;
        const double step = reaches ? target - t : h;
        if (!(t + step > t) || !(h > 1e-40)) {
            report.outcome = Outcome::step_too_small;
            return report;
        }

        const Accounts rates = evaluate(y, stage.dose_rate, f, true);
        Accounts later_rates{};
        if (ramp) {  // the derivative with the time at fixed concentrations
            const double shift = 1e-7 * stage.duration;
            set_time(t + shift);
            later_rates = evaluate(y, stage.dose_rate, later, false);
            for (std::size_t i = 0; i < count_; ++i) later[i] = (later[i] - f[i]) / shift;
            for (std::size_t i = 0; i < kAccounts; ++i) {
                later_rates[i] = (later_rates[i] - rates[i]) / shift;
            }
        }
        std::size_t balance = 0;
        for (std::size_t i = 1; i < mobile_; ++i) {
            const auto defects = [&](std::size_t j) {
                return std::abs(content_[immobile_ + j] * y[immobile_ + j]);
            };
            if (defects(i) > defects(balance)) balance = i;
        }
        double size = std::numeric_limits<double>::infinity();
        if (factor(1 / (step * kGamma), balance)) {
            for (std::size_t s = 0; s < kStages; ++s) {
                Accounts stage_rates = rates;
                if (s == 0) {
                    std::ranges::copy(f, r.begin());
                } else {
                    std::ranges::copy(y, argument.begin());
                    for (std::size_t q = 0; q < s; ++q) {
                        for (std::size_t i = 0; i < total; ++i) {
                            argument[i] += kArgument[s][q] * parts[q][i];
                        }
                    }
                    if (ramp) set_time(t + kTime[s] * step);
                    stage_rates = evaluate(argument, stage.dose_rate, r, false);
                }
                for (std::size_t q = 0; q < s; ++q) {
                    const double slope = kSlope[s][q] / step;
                    for (std::size_t i = 0; i < count_; ++i) r[i] += slope * parts[q][i];
                    for (std::size_t i = 0; i < kAccounts; ++i) {
                        stage_rates[i] += slope * parts[q][count_ + i];
                    }
                }
                if (ramp) {
                    const double slope = step * kTimeSlope[s];
                    for (std::size_t i = 0; i < count_; ++i) r[i] += slope * later[i];
                    for (std::size_t i = 0; i < kAccounts; ++i) {
                        stage_rates[i] += slope * later_rates[i];
                    }
                }
                const auto& a = stage_rates;
                solve(r, a[1] - a[0] - a[3] + a[2] - a[5] + a[4], parts[s]);
                for (std::size_t i = 0; i < kAccounts; ++i) {
                    const auto& slope = account_slope_[i];
                    stage_rates[i] += std::inner_product(slope.begin(), slope.end(),
                                                         parts[s].begin(), 0.0);
                    parts[s][count_ + i] = stage_rates[i] * step * kGamma;
                }
            }
            // the argument of the last stage is the solution of order 3
            for (std::size_t i = 0; i < total; ++i) {
                after[i] = argument[i] + parts[5][i];
            }
            size = error(y, after, std::span(parts[5]).first(count_), tolerance);
        }
        if (!std::isfinite(size)) {
            ++report.rejected;
            h = 0.1 * step;
        } else {
            const double factor_h =
                size > 0 ? std::clamp(0.9 * std::pow(size, -0.25), 0.2, 5.0) : 5.0;
            if (size <= 1) {
                ++report.steps;
                t = reaches ? target : t + step;
                std::ranges::copy(after, y.begin());
                // a step cut short does not shorten the next one
                h = reaches ? std::max(h, step * factor_h) : step * factor_h;
                save(t);
            } else {
                ++report.rejected;
                h = step * factor_h;
            }
        }
        if (ramp) set_time(t);
    }
    if (control.monitor && !control.monitor(1000, 1000)) throw Cancelled();
    return report;
}

RateEquations::RateEquations(const Sample& sample) : system_(std::make_unique<System>(sample)) {}
RateEquations::~RateEquations() = default;

std::size_t RateEquations::classes() const { return system_->classes(); }

Accounts RateEquations::change(std::span<const double> state, double temperature,
                               double dose_rate, std::span<double> changes) {
    const std::vector<double> y = system_->unknowns(state);
    std::vector<double> f(y.size());
    system_->set_temperature(temperature);
    const Accounts accounts = system_->evaluate(y, dose_rate, f, false);
    system_->expand(f, changes);
    return accounts;
}

Report RateEquations::run(const Stage& stage, double tolerance, std::int64_t max_steps,
                          std::span<double> state, Accounts& accounts,
                          std::span<const double> times, std::span<double> saved,
                          const Control& control) {
    std::vector<double> y = system_->unknowns(state);
    std::ranges::copy(accounts, y.end() - static_cast<std::ptrdiff_t>(kAccounts));
    const Report report =
        system_->run(stage, tolerance, max_steps, y, times, saved, control);
    system_->expand(y, state);
    std::copy(y.end() - static_cast<std::ptrdiff_t>(kAccounts), y.end(), accounts.begin());
    return report;
}

}  // namespace mdapy::rate_theory
