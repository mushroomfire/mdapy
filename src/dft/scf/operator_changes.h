// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// How far the density of a hybrid functional still is from its end, from the
// changes c_1, c_2, ... that the exact exchange, made again from the bands
// each time, has made to it. All sizes are squares, (c, c) in the metric of
// the residual of the density.
//
// Changes of one sign, each q^(1/2) of the one before, still add up to
// q^(1/2) / (1 - q^(1/2)) of the last; at least the last itself is taken and
// at most 20 times it, where they no longer fall.
//
// Changes that turn over each time take each other away instead. What stays
// of two in a row, c_k + c_(k-1), is the part that goes on in one direction,
// and is taken 20 times, as where changes of one sign no longer fall; the
// rest swings about the end by no more than the last change:
//   |c_k| + 20 |c_k + c_(k-1)|.
// That counts only after two turns in a row between whole operators, and only
// where it is less than the first rule. A swing that grows, drifts, or turns
// only now and then so falls to the first rule by itself.

#pragma once

#include <algorithm>
#include <cmath>

namespace mdapy::dft {

class OperatorChanges {
public:
    // of the change of the last operator, (c_k, c_k) and with that before it,
    // (c_(k-1), c_(k-1)) and the square of c_k - c_(k-1)
    struct Pair {
        double now, before, apart;
    };

    // The square of what may remain after an operator whose first step has the
    // residual accuracy; pair, null where there are no two changes, or not of
    // whole operators.
    double remaining(double accuracy, const Pair* pair) {
        const double before = earlier_ > 0.0 ? earlier_ : last_;
        double q = before > 0.0 ? accuracy / before : 0.1;
        if (earlier_ > 0.0) q = std::sqrt(q);
        ratio_ = std::clamp(q, 0.01, 1.0);
        const double root = std::sqrt(ratio_), left = std::clamp(root / std::max(1.0 - root, 1e-3), 1.0, kMost);
        one_sign_ = accuracy * left * left;
        earlier_ = last_;
        last_ = accuracy;
        const bool turned = pair != nullptr && pair->apart > pair->now + pair->before;  // (c_k, c_(k-1)) < 0
        double result = one_sign_;
        if (turned && turned_) {
            const double drift = std::max(2.0 * (pair->now + pair->before) - pair->apart, 0.0);
            const double reach = std::sqrt(std::max(accuracy, pair->now)) + kMost * std::sqrt(drift);
            result = std::min(result, reach * reach);
        }
        turned_ = turned;
        return result;
    }
    // that of the next operator, by the rule of changes of one sign
    double expected() const { return one_sign_ * ratio_; }

private:
    static constexpr double kMost = 20.0;
    double last_ = 0.0, earlier_ = 0.0, ratio_ = 0.1, one_sign_ = 0.0;
    bool turned_ = false;
};

}  // namespace mdapy::dft
