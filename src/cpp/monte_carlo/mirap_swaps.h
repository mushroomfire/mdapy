// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include <cstdint>
#include <vector>

#include "calculators/mirap_blocks.h"
#include "monte_carlo/swap.h"

namespace mdapy::monte_carlo {

// MIRAP potentials without message layers and magnetic moments. The energy of
// an atom depends on its element and on those of its neighbors, so a swap of a
// and b changes the energies of the two and of the atoms of their rows, and no
// other. Kept of each atom are, before their normalization, its moments and
// the sums of the squared envelopes that normalize them; the inputs of its
// first layer of neurons; and its energy.
//
// A swap computes anew all of what is kept of a and b, from their rows; of an
// atom around them the change by its pairs with the two, each pair with the
// tables, the cutoffs and the ZBL takeover of its own elements. So nothing is
// asked of the tables. An atom whose pairs with a and b are all beyond the
// angular cutoff, before and after the swap, keeps its angular moments and
// their normalizer: of its features only the scalars and the radial normalizer
// change, and its neurons are corrected by those columns alone.
//
// The ZBL repulsion is that of the pairs of a and b, and needs nothing kept.
// The composition of the model's experts is that of all the atoms, which
// swaps keep; a move of one atom needs a model without them.
//
// Most of the time goes into the nets, about two thirds for a small model and
// more for a large one, in blocks of kMirapLanes atoms. One swap has some twenty
// blocks: the threads share those of all the swaps at hand.
class MirapSwaps final : public SwapEnergy {
public:
    // The list the rows were made from, for the directions of the pairs.
    MirapSwaps(const calculators::MirapModel& model, const Rows& rows, const double* positions,
               const double* matrix, const std::int64_t* offsets, const index_t* neighbors,
               const std::int8_t* shifts);
    double refresh(const std::int32_t* species, const Control& control) override;
    void changes(const std::int32_t* species, const Move* moves, std::int64_t count,
                 Trial* trials, bool apart) override;
    void accept(const Trial& trial) override;
    std::int64_t grain() const override { return 0; }

private:
    struct Terms;
    struct Work;
    // Which atom of a pair of the row of an atom is the one whose moments the
    // pair enters: that atom, or its neighbor.
    enum class Center { row, neighbor };

    std::size_t pair_of(int center, int neighbor) const {
        return static_cast<std::size_t>(center) * static_cast<std::size_t>(model_.types) +
               static_cast<std::size_t>(neighbor);
    }
    double repulsion(int center, int neighbor, double r) const;
    void load(const std::int32_t* species, std::int64_t i, const Move& move, Work& work) const;
    void functions(const std::vector<double>& cutoffs, int element, Center center,
                   const std::vector<calculators::MirapGroup>& groups, int count, Work& work,
                   calculators::MirapRadial& out) const;
    void terms(int element, Center center, const Terms* alike, Work& work, Terms& out) const;
    void add_row(const std::int32_t* species, std::int64_t i, const Move& move, double* own,
                 Work& work, double* repulsion, std::int32_t* slot);
    void add_around(const std::int32_t* species, int from, int to, const Move& move, Work& work,
                    std::int32_t* slot);
    void gather(const std::int32_t* species, const Move& move, Trial& trial, std::int32_t* slot);
    void evaluate_block(const std::int32_t* species, const Move& move, Trial& trial,
                        std::int64_t block) const;
    void evaluate(int count, const int* elements, double* const* kept,
                  const double* const* before, Work& work) const;

    const calculators::MirapModel& model_;
    const Rows& rows_;
    // whether the radial functions of a pair depend on its distance alone
    bool alike_;
    // of what is kept of an atom, stride_ numbers: the radial moments; from
    // angular_ on the angular ones; from norms_ on the sums of the squared
    // envelopes, radial and angular; from inputs_ on the inputs of the first
    // layer; and the energies of the net and of the linear term, the last two
    std::size_t angular_, norms_, inputs_, stride_;
    // the features that change when only the radial moments and their
    // normalizer do, and the weights of the first layer from them
    std::vector<int> few_;
    calculators::MirapPanels few_weights_;
    Directions directions_;  // of the pairs closer than the largest angular cutoff
    std::vector<double> kept_;
    std::vector<std::int32_t> slot_;  // of an atom in a trial, else -1
};

}  // namespace mdapy::monte_carlo
