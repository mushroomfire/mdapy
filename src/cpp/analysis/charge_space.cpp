// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The charges of a needle on the processor. Every sum runs over the charges in
// the order of their slots, so that the results do not depend on the threads.

// a square root here never has a negative argument: without errno it goes into vectors
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-math-errno")
#endif

#include <algorithm>
#include <cmath>
#include <limits>

#include "analysis/field_evaporation.h"

namespace mdapy::analysis {

namespace {

inline std::size_t at(std::int64_t i) { return static_cast<std::size_t>(i); }

constexpr std::int64_t kTargets = 256;  // points whose sums run together
constexpr int kLanes = 8;

// Adds what the charges q (m) at (sx, sy, sz) do at the points begin to begin +
// count: to potentials p, and with kField to the fields.
template <bool kField>
void add_charges(const double* x, const double* y, const double* z, std::int64_t begin,
                 std::int64_t count, const double* sx, const double* sy, const double* sz,
                 const double* q, std::int64_t m, double* p, double* ex, double* ey, double* ez) {
    double px[kTargets], py[kTargets], pz[kTargets];
    double sum[kTargets] = {}, fx[kTargets] = {}, fy[kTargets] = {}, fz[kTargets] = {};
    for (std::int64_t i = 0; i < count; ++i) {
        px[i] = x[begin + i];
        py[i] = y[begin + i];
        pz[i] = z[begin + i];
    }
    for (std::int64_t k = 0; k < m; ++k) {
        const double ax = sx[k], ay = sy[k], az = sz[k], charge = q[k];
        if (charge == 0.0) continue;
        for (std::int64_t i = 0; i < count; ++i) {
            const double dx = px[i] - ax, dy = py[i] - ay, dz = pz[i] - az;
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double own = r2 == 0.0 ? 1.0 : 0.0;
            const double inverse = (1.0 - own) / std::sqrt(r2 + own);
            const double u = charge * inverse;
            sum[i] += u;
            if constexpr (kField) {
                const double w = u * inverse * inverse;
                fx[i] += w * dx;
                fy[i] += w * dy;
                fz[i] += w * dz;
            }
        }
    }
    for (std::int64_t i = 0; i < count; ++i) {
        p[begin + i] += sum[i];
        if constexpr (kField) {
            ex[begin + i] += fx[i];
            ey[begin + i] += fy[i];
            ez[begin + i] += fz[i];
        }
    }
}

// The field of n charges at a point.
void field_at(const double* x, const double* y, const double* z, const double* q, std::int64_t n,
              const double at_point[3], double out[3]) {
    double ex[kLanes] = {}, ey[kLanes] = {}, ez[kLanes] = {};
    const double ax = at_point[0], ay = at_point[1], az = at_point[2];
    const std::int64_t whole = n - n % kLanes;
    for (std::int64_t k = 0; k < whole; k += kLanes) {
        for (int l = 0; l < kLanes; ++l) {
            const double dx = ax - x[k + l], dy = ay - y[k + l], dz = az - z[k + l];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double own = r2 == 0.0 ? 1.0 : 0.0;  // where the ion was
            const double w = (1.0 - own) * q[k + l] / ((r2 + own) * std::sqrt(r2 + own));
            ex[l] += w * dx;
            ey[l] += w * dy;
            ez[l] += w * dz;
        }
    }
    for (std::int64_t k = whole; k < n; ++k) {
        const double dx = ax - x[k], dy = ay - y[k], dz = az - z[k];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 == 0.0) continue;
        const double w = q[k] / (r2 * std::sqrt(r2));
        ex[0] += w * dx;
        ey[0] += w * dy;
        ez[0] += w * dz;
    }
    out[0] = out[1] = out[2] = 0.0;
    for (int l = 0; l < kLanes; ++l) {
        out[0] += ex[l];
        out[1] += ey[l];
        out[2] += ez[l];
    }
}

template <class T>
std::vector<T> selected(const std::vector<T>& v, const std::vector<std::int64_t>& slots) {
    std::vector<T> out(slots.size());
    for (std::size_t k = 0; k < slots.size(); ++k) out[k] = v[at(slots[k])];
    return out;
}

double norm(const double v[3]) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }

// The flight by the method of Dormand and Prince of fifth order, with steps that
// keep its difference from fourth order within the tolerance. Returns false when
// the ion does not arrive.
template <class Field>
bool fly_one(const IonStart& ion, const FlightLimits& limits, Field&& field, double direction[3]) {
    constexpr double kTable[7][6] = {
        {},
        {1.0 / 5},
        {3.0 / 40, 9.0 / 40},
        {44.0 / 45, -56.0 / 15, 32.0 / 9},
        {19372.0 / 6561, -25360.0 / 2187, 64448.0 / 6561, -212.0 / 729},
        {9017.0 / 3168, -355.0 / 33, 46732.0 / 5247, 49.0 / 176, -5103.0 / 18656},
        {35.0 / 384, 0.0, 500.0 / 1113, 125.0 / 192, -2187.0 / 6784, 11.0 / 84}};
    constexpr double kError[7] = {71.0 / 57600,      0.0,          -71.0 / 16695, 71.0 / 1920,
                                  -17253.0 / 339200, 22.0 / 525, -1.0 / 40};
    constexpr int kMost = 5000;
    double y[6], k[7][6], next[6];
    for (int d = 0; d < 3; ++d) {
        y[d] = ion.position[d];
        y[3 + d] = ion.velocity[d];
    }
    const auto derive = [&](const double state[6], double out[6]) {
        for (int d = 0; d < 3; ++d) out[d] = state[3 + d];
        field(state, out + 3);
    };
    derive(y, k[0]);
    double step = 0.01 * std::sqrt(limits.scale / std::max(norm(k[0] + 3), 1e-300));
    for (int turn = 0; turn < kMost; ++turn) {
        for (int stage = 1; stage < 7; ++stage) {
            for (int c = 0; c < 6; ++c) {
                double sum = 0.0;
                for (int s = 0; s < stage; ++s) sum += kTable[stage][s] * k[s][c];
                next[c] = y[c] + step * sum;
            }
            derive(next, k[stage]);
        }
        double error[6];
        for (int c = 0; c < 6; ++c) {
            error[c] = 0.0;
            for (int s = 0; s < 7; ++s) error[c] += kError[s] * k[s][c];
            error[c] *= step;
        }
        double out[3], old[3];
        for (int d = 0; d < 3; ++d) {
            out[d] = next[d] - limits.center[d];
            old[d] = next[d] - ion.position[d];
        }
        const double size = std::max(norm(error) / (limits.scale + norm(old)),
                                     norm(error + 3) / std::max(norm(next + 3), 1e-300)) /
                            limits.tolerance;
        if (!std::isfinite(size)) return false;
        if (size <= 1.0) {
            for (int c = 0; c < 6; ++c) {
                y[c] = next[c];
                k[0][c] = k[6][c];
            }
            if (norm(out) > limits.far) {
                const double speed = norm(y + 3);
                for (int d = 0; d < 3; ++d) direction[d] = y[3 + d] / speed;
                return true;
            }
        }
        step *= std::clamp(0.9 * std::pow(size + 1e-30, -0.2), 0.2, 4.0);
    }
    return false;
}

class HostCharges final : public ChargeSpace {
public:
    void load(const ChargeSites& sites, const std::vector<double>& charges) override {
        s_ = sites;
        q_ = charges;
        before_ = charges;
        p_.assign(q_.size(), 0.0);
        ex_ = ey_ = ez_ = p_;
        changed_.clear();
        by_.clear();
    }

    int solve(double tolerance, int most, const Control& control) override {
        const std::size_t n = q_.size();
        std::vector<double> r(n), z(n), p(n), ap(n);
        potentials(q_, ap, control);
        double rz = 0.0, worst = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            r[i] = 1.0 - ap[i];
            z[i] = r[i] / s_.self[i];
            p[i] = z[i];
            rz += r[i] * z[i];
            worst = std::max(worst, std::abs(r[i]));
        }
        int step = 0;
        while (worst > tolerance) {
            if (step == most) return -1;
            potentials(p, ap, control);
            double curvature = 0.0;
            for (std::size_t i = 0; i < n; ++i) curvature += p[i] * ap[i];
            if (!(curvature > 0.0)) return -1;
            const double alpha = rz / curvature, old = rz;
            rz = worst = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                q_[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
                z[i] = r[i] / s_.self[i];
                rz += r[i] * z[i];
                worst = std::max(worst, std::abs(r[i]));
            }
            for (std::size_t i = 0; i < n; ++i) p[i] = z[i] + rz / old * p[i];
            ++step;
        }
        before_ = q_;
        changed_.clear();
        by_.clear();
        std::fill(p_.begin(), p_.end(), 0.0);
        ex_ = ey_ = ez_ = p_;
        add<true>(s_.x.data(), s_.y.data(), s_.z.data(), q_.data(), s_.count, control);
        return step;
    }

    void append(const ChargeSites& sites, std::int64_t first) override {
        const std::int64_t fresh = sites.count - first;
        s_ = sites;
        for (auto* v : {&q_, &before_, &p_, &ex_, &ey_, &ez_}) v->resize(at(s_.count), 0.0);
        add_charges<true>(s_.x.data(), s_.y.data(), s_.z.data(), first, fresh, s_.x.data(),
                          s_.y.data(), s_.z.data(), q_.data(), first, p_.data(), ex_.data(),
                          ey_.data(), ez_.data());
    }

    void renew(const ChargeSites& sites, const std::vector<std::int64_t>& slots) override {
        for (const std::int64_t slot : slots) {
            const std::size_t i = at(slot);
            s_.nx[i] = sites.nx[i];
            s_.ny[i] = sites.ny[i];
            s_.nz[i] = sites.nz[i];
            s_.weight[i] = sites.weight[i];
        }
    }

    void keep(const std::vector<std::int64_t>& slots) override {
        s_ = selected(s_, slots);
        for (auto* v : {&q_, &p_, &ex_, &ey_, &ez_}) *v = selected(*v, slots);
        before_ = q_;
    }

    void read(const std::vector<std::int64_t>& slots, double* charges,
              double* potentials) const override {
        for (std::size_t k = 0; k < slots.size(); ++k) {
            charges[k] = q_[at(slots[k])];
            potentials[k] = p_[at(slots[k])];
        }
    }

    void change(const std::vector<std::int64_t>& slots, const std::vector<double>& by) override {
        std::vector<double> x(slots.size()), y(slots.size()), z(slots.size());
        for (std::size_t k = 0; k < slots.size(); ++k) {
            const std::size_t i = at(slots[k]);
            x[k] = s_.x[i];
            y[k] = s_.y[i];
            z[k] = s_.z[i];
            q_[i] += by[k];
            changed_.push_back(slots[k]);
            by_.push_back(by[k]);
        }
        add<true>(x.data(), y.data(), z.data(), by.data(), static_cast<std::int64_t>(slots.size()),
                  {});
    }

    Choice choose(double steepness, double draw) const override {
        const std::size_t n = q_.size();
        const auto field = [&](std::size_t i) {
            return 2.0 * (s_.nx[i] * ex_[i] + s_.ny[i] * ey_[i] + s_.nz[i] * ez_[i]);
        };
        Choice out;
        for (std::size_t i = 0; i < n; ++i) {
            const double ratio = field(i) * std::abs(s_.weight[i]);
            double& most = s_.weight[i] > 0.0 ? out.largest : out.held;
            most = std::max(most, ratio);
        }
        if (!(out.largest > 0.0)) return out;
        if (steepness > 0.0) {
            const auto chance = [&](std::size_t i) {
                if (!(s_.weight[i] > 0.0)) return 0.0;
                return std::exp(-steepness * (1.0 - field(i) * s_.weight[i] / out.largest));
            };
            double total = 0.0;
            for (std::size_t i = 0; i < n; ++i) total += chance(i);
            double left = draw * total;
            for (std::size_t i = 0; i < n && left > 0.0; ++i) {
                const double c = chance(i);
                if (c > 0.0) out.slot = static_cast<std::int64_t>(i);
                left -= c;
            }
            return out;
        }
        for (std::size_t i = 0; i < n; ++i) {
            if (!(s_.weight[i] > 0.0)) continue;
            if (field(i) * s_.weight[i] < out.largest * (1.0 - 1e-7)) continue;
            if (out.slot < 0 || s_.atom[i] < s_.atom[at(out.slot)]) {
                out.slot = static_cast<std::int64_t>(i);
            }
        }
        return out;
    }

    void fly(const std::vector<IonStart>& ions, const FlightLimits& limits,
             double* directions) override {
        parallel_for(
            static_cast<std::int64_t>(ions.size()), 1,
            [&](std::int64_t begin, std::int64_t end) {
                std::vector<double> q = before_;
                std::int64_t done = 0;
                for (std::int64_t i = begin; i < end; ++i) {
                    for (; done < ions[at(i)].changes; ++done) q[at(changed_[at(done)])] += by_[at(done)];
                    const auto field = [&](const double* x, double* out) {
                        field_at(s_.x.data(), s_.y.data(), s_.z.data(), q.data(), s_.count, x, out);
                    };
                    double* out = directions + 3 * i;
                    if (!fly_one(ions[at(i)], limits, field, out)) {
                        out[0] = out[1] = out[2] = std::numeric_limits<double>::quiet_NaN();
                    }
                }
            });
        before_ = q_;
        changed_.clear();
        by_.clear();
    }

    void charges(std::vector<double>& out) const override { out = q_; }

    void fields(double* potentials, double* fields) const override {
        for (std::size_t i = 0; i < q_.size(); ++i) {
            potentials[i] = p_[i];
            fields[3 * i] = ex_[i];
            fields[3 * i + 1] = ey_[i];
            fields[3 * i + 2] = ez_[i];
        }
    }

private:
    // Adds what m charges do to the potentials, and with kField to the fields.
    template <bool kField>
    void add(const double* x, const double* y, const double* z, const double* q, std::int64_t m,
             const Control& control) {
        const std::int64_t blocks = (s_.count + kTargets - 1) / kTargets;
        parallel_for(
            blocks, 1,
            [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t b = begin; b < end; ++b) {
                    const std::int64_t from = b * kTargets;
                    add_charges<kField>(s_.x.data(), s_.y.data(), s_.z.data(), from,
                                        std::min(kTargets, s_.count - from), x, y, z, q, m,
                                        p_.data(), ex_.data(), ey_.data(), ez_.data());
                }
            },
            control);
    }

    // The matrix of the charges times v.
    void potentials(const std::vector<double>& v, std::vector<double>& out,
                    const Control& control) const {
        for (std::size_t i = 0; i < v.size(); ++i) out[i] = s_.self[i] * v[i];
        const std::int64_t blocks = (s_.count + kTargets - 1) / kTargets;
        parallel_for(
            blocks, 1,
            [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t b = begin; b < end; ++b) {
                    const std::int64_t from = b * kTargets;
                    add_charges<false>(s_.x.data(), s_.y.data(), s_.z.data(), from,
                                       std::min(kTargets, s_.count - from), s_.x.data(),
                                       s_.y.data(), s_.z.data(), v.data(), s_.count, out.data(),
                                       nullptr, nullptr, nullptr);
                }
            },
            control);
    }

    ChargeSites s_;
    std::vector<double> q_, before_;  // now, and at the start of the batch
    std::vector<double> p_, ex_, ey_, ez_;
    std::vector<std::int64_t> changed_;
    std::vector<double> by_;
};

}  // namespace

ChargeSites selected(const ChargeSites& sites, const std::vector<std::int64_t>& slots) {
    ChargeSites out;
    out.count = static_cast<std::int64_t>(slots.size());
    for (auto v : {&ChargeSites::x, &ChargeSites::y, &ChargeSites::z, &ChargeSites::self,
                   &ChargeSites::nx, &ChargeSites::ny, &ChargeSites::nz, &ChargeSites::weight}) {
        out.*v = selected(sites.*v, slots);
    }
    out.atom = selected(sites.atom, slots);
    return out;
}

std::unique_ptr<ChargeSpace> host_charges() { return std::make_unique<HostCharges>(); }

}  // namespace mdapy::analysis
