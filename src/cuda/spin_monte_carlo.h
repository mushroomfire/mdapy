// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Monte Carlo of classical spins on the device. No CUDA syntax.

#pragma once

#include <cstdint>
#include <memory>

#include "monte_carlo/spins.h"

namespace mdapy::cuda {

// As monte_carlo::SpinChain, with the same random numbers: a thread for each spin of a
// color, the colors one after the other. In double precision.
class SpinChain {
public:
    explicit SpinChain(const monte_carlo::SpinSample& sample);
    ~SpinChain();

    void run(std::int64_t sweeps, std::int64_t first, const monte_carlo::SpinSweep& sweep,
             std::int64_t* counts);
    void hold(std::int64_t sweeps, std::int64_t first, const monte_carlo::PairSweep& sweep,
              std::int64_t* counts);
    void measure(double* out) const;
    int measures() const;
    std::int64_t size() const;
    void spins(double* out) const;

private:
    struct Memory;
    std::unique_ptr<Memory> memory_;
};

}  // namespace mdapy::cuda
