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

#include "analysis/ion_flight.h"

namespace mdapy::analysis {

namespace {

inline std::size_t at(std::int64_t i) { return static_cast<std::size_t>(i); }

constexpr std::int64_t kTargets = 256;  // points whose sums run together
constexpr int kLanes = 8;

constexpr std::vector<double> ChargeSites::* kReals[] = {
    &ChargeSites::x,  &ChargeSites::y,  &ChargeSites::z,  &ChargeSites::self,
    &ChargeSites::nx, &ChargeSites::ny, &ChargeSites::nz, &ChargeSites::weight};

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
        const auto more = [first](auto& to, const auto& from) {
            to.insert(to.end(), from.begin() + first, from.end());
        };
        for (auto v : kReals) more(s_.*v, sites.*v);
        more(s_.atom, sites.atom);
        s_.count = sites.count;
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
            if (field(i) * s_.weight[i] < out.largest * (1.0 - kEqual)) continue;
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
                    flight::Ion ion;
                    flight::place(ions[at(i)], ion);
                    double e[3];
                    field(ion.next, e);
                    flight::begin(ion, limits, e);
                    while (ion.state == flight::kFlies) {
                        for (int stage = 1; stage < 7; ++stage) {
                            field(ion.next, e);
                            flight::stage(ion, limits, stage, e);
                        }
                    }
                    flight::direction(ion, directions + 3 * i);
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
    for (auto v : kReals) out.*v = selected(sites.*v, slots);
    out.atom = selected(sites.atom, slots);
    return out;
}

std::unique_ptr<ChargeSpace> host_charges() { return std::make_unique<HostCharges>(); }

}  // namespace mdapy::analysis
