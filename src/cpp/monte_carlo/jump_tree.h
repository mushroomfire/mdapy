// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// How a walk leaves a set of states that are joined as a tree: each but the first
// was reached by one jump from one before it. A state here is the path of jumps that
// led to it, so that a loop of jumps gives a second node for the arrangement where it
// began, and the walk on the tree is the walk itself.
//
// With k the rates of a node i, D_i is that of leaving i for its parent or out of the
// set without coming back to i from above, and q_i the chance that it is out:
//
//   D_i = k(parent) + sum of k(exits) + sum over the children c of k_ic q_c,
//   q_i = (D_i - k(parent)) / D_i, summed without the difference.
//
// From the first node the mean time in i is t_i = t_parent k(parent to i) / D_i, and
// the exit by a rate k of i has the share t_i k. Given that exit, with h_i the chance
// to leave by it from i, the mean time is t_i h_i / h_0 and the mean number of jumps
// from i to j is t_i k_ij h_j / h_0. Only positive numbers are added, multiplied and
// divided, so that no spread of the rates harms the result.

#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace mdapy::monte_carlo {

class JumpTree {
public:
    static constexpr std::size_t kMostJumps = 12;
    static constexpr int kNone = -1;
    struct Node {
        int parent = kNone, jump = kNone;  // the jump of the parent that led here
        int back = kNone;                  // the jump that leads to the parent
        int depth = 0;
        std::array<double, kMostJumps> rates{};
        std::array<int, kMostJumps> children{};  // kNone for an exit
        double leaving = 0.0, out = 0.0, time = 0.0;
        double chance = 0.0;       // to leave by the exit of given()
        double given_time = 0.0;   // in this node, given that exit
        double down = 0.0, up = 0.0;  // jumps from the parent and back to it, given it
    };
    struct Exit {
        int node = kNone, jump = kNone;
        double share = 0.0;
    };

    void clear() { nodes_.clear(); }
    std::size_t size() const { return nodes_.size(); }
    const Node& operator[](int i) const { return nodes_[static_cast<std::size_t>(i)]; }
    std::span<const Node> nodes() const { return nodes_; }
    // Joins the state behind a jump of a node, or the first one: its rates, and which
    // of them leads back.
    int add(int parent, int jump, int back, std::span<const double> rates);
    // The times and the shares of the exits.
    void solve();
    Exit largest_exit() const;
    Exit exit_at(double share) const;  // where the sum of the shares passes this one
    void given(const Exit& exit);

private:
    template <class F>
    void each_exit(F&& visit) const;  // until it returns false
    std::vector<Node> nodes_;
    std::size_t jumps_ = 0;
};

}  // namespace mdapy::monte_carlo
