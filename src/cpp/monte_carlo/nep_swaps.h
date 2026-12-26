// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.


#pragma once

#include <cstdint>
#include <vector>

#include "calculators/nep.h"
#include "monte_carlo/swap.h"

namespace mdapy::monte_carlo {

// Neuroevolution potentials. The energy of an atom depends on its element and
// on those of its neighbors, so a swap of a and b changes the energies of the
// two and of the atoms of their rows, and no other. The rows must be within the
// largest cutoff of the model, not that of the elements at hand: what a swap
// claims must not depend on the elements. Kept of each atom are its radial
// descriptors, its sums of harmonics, the inputs of its neurons and the energy
// of its network, so that of the atoms around a and b only their pairs with
// the two are computed again. The ZBL repulsion is that of the pairs of a and
// b, and needs nothing kept.
class NepSwaps final : public SwapEnergy {
public:
    // The list the rows were made from, for the directions of the pairs.
    NepSwaps(const calculators::NepModel& model, const Rows& rows, const double* positions,
             const double* matrix, const std::int64_t* offsets, const index_t* neighbors,
             const std::int8_t* shifts);
    double refresh(const std::int32_t* species, const Control& control) override;
    void changes(const std::int32_t* species, const Move* moves, std::int64_t count,
                 Trial* trials, bool apart) override {
        std::int32_t* slot = own_or(slot_, apart, std::int32_t{-1});
        for (std::int64_t k = 0; k < count; ++k) {
            trials[k].energy = change(species, moves[k], trials[k], slot);
        }
    }
    void accept(const Trial& trial) override;
    std::int64_t grain() const override { return 1; }

private:
    struct Work;
    double change(const std::int32_t* species, const Move& move, Trial& trial,
                  std::int32_t* slot);
    double radial_cutoff(int a, int b) const {
        return 0.5 * (model_.rc_radial[a] + model_.rc_radial[b]);
    }
    double angular_cutoff(int a, int b) const {
        return 0.5 * (model_.rc_angular[a] + model_.rc_angular[b]);
    }
    double repulsion(int a, int b, double r) const;
    void add_row(const std::int32_t* species, std::int64_t i, const Move& move, double* own,
                 Work& work, double* repulsion, std::int32_t* slot);
    double finish(int species, double* kept, Work& work) const;

    const calculators::NepModel& model_;
    const Rows& rows_;
    int radial_, angular_, harmonics_, neurons_;
    // of what is kept of an atom: the radial descriptors, the sums of
    // harmonics from sums_ on, the inputs from inputs_ on and the energy, the
    // last of stride_
    std::size_t sums_, inputs_, stride_;
    double near_;  // the largest angular cutoff
    Directions directions_;  // of the pairs closer than near_
    std::vector<double> kept_;
    std::vector<std::int32_t> slot_;  // of an atom in a trial, else -1
};

}  // namespace mdapy::monte_carlo
