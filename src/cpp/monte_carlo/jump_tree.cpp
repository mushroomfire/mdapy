// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "monte_carlo/jump_tree.h"

#include <algorithm>
#include <ranges>

namespace mdapy::monte_carlo {

int JumpTree::add(int parent, int jump, int back, std::span<const double> rates) {
    const int number = static_cast<int>(nodes_.size());
    Node node{.parent = parent, .jump = jump, .back = back};
    jumps_ = rates.size();
    std::ranges::copy(rates, node.rates.begin());
    node.children.fill(kNone);
    if (parent != kNone) {
        Node& above = nodes_[static_cast<std::size_t>(parent)];
        above.children[static_cast<std::size_t>(jump)] = number;
        node.depth = above.depth + 1;
    }
    nodes_.push_back(node);
    return number;
}

void JumpTree::solve() {
    for (Node& n : nodes_ | std::views::reverse) {  // the children come after their parent
        double out = 0.0, back = 0.0;
        for (std::size_t d = 0; d < jumps_; ++d) {
            if (static_cast<int>(d) == n.back) {
                back = n.rates[d];
            } else if (n.children[d] == kNone) {
                out += n.rates[d];
            } else {
                out += n.rates[d] * (*this)[n.children[d]].out;
            }
        }
        n.leaving = out + back;
        n.out = out / n.leaving;
    }
    for (Node& n : nodes_) {
        double arrivals = 1.0;
        if (n.parent != kNone) {
            const Node& above = (*this)[n.parent];
            arrivals = above.time * above.rates[static_cast<std::size_t>(n.jump)];
        }
        n.time = arrivals / n.leaving;
    }
}

template <class F>
void JumpTree::each_exit(F&& visit) const {
    for (std::size_t i = 0; i < nodes_.size(); ++i) {
        const Node& n = nodes_[i];
        for (std::size_t d = 0; d < jumps_; ++d) {
            if (static_cast<int>(d) == n.back || n.children[d] != kNone) continue;
            if (!visit(Exit{static_cast<int>(i), static_cast<int>(d), n.time * n.rates[d]})) return;
        }
    }
}

JumpTree::Exit JumpTree::largest_exit() const {
    Exit best;
    each_exit([&](const Exit& e) {
        if (e.share > best.share) best = e;
        return true;
    });
    return best;
}

JumpTree::Exit JumpTree::exit_at(double share) const {
    Exit found;
    double sum = 0.0;
    each_exit([&](const Exit& e) {
        if (e.share > 0.0 || found.node == kNone) found = e;
        sum += e.share;
        return sum <= share;
    });
    return found;
}

void JumpTree::given(const Exit& exit) {
    // first the chances to leave by the exit before going back to the parent, which are
    // zero but from the node of the exit up
    for (Node& n : nodes_) n.chance = 0.0;
    double chance = (*this)[exit.node].rates[static_cast<std::size_t>(exit.jump)];
    for (int i = exit.node; i != kNone; i = (*this)[i].parent) {
        Node& n = nodes_[static_cast<std::size_t>(i)];
        n.chance = chance / n.leaving;
        if (n.parent == kNone) break;
        chance = (*this)[n.parent].rates[static_cast<std::size_t>(n.jump)] * n.chance;
    }
    for (Node& n : nodes_) {
        if (n.parent == kNone) continue;
        const double back = n.rates[static_cast<std::size_t>(n.back)];
        n.chance += back / n.leaving * (*this)[n.parent].chance;
    }
    const double first = nodes_.front().chance;
    for (Node& n : nodes_) {
        n.given_time = n.time * n.chance / first;
        if (n.parent == kNone) continue;
        const Node& above = (*this)[n.parent];
        n.down = above.time * above.rates[static_cast<std::size_t>(n.jump)] * n.chance / first;
        n.up = n.time * n.rates[static_cast<std::size_t>(n.back)] * above.chance / first;
    }
}

}  // namespace mdapy::monte_carlo
