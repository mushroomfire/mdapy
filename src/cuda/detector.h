// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The pictures of a flat detector (analysis/detector.h) on the GPU.

#pragma once

#include <cstdint>
#include <memory>

#include "analysis/detector.h"

namespace mdapy::cuda {

// The atoms, those of element t from first[t] to first[t + 1], and the grid of
// the sums at the modes around a tile.
struct DetectorAtoms {
    const double* fractional;  // (n, 3) in units of the box, from -1/2 to 1/2
    const double* strength;    // (n)
    const std::int64_t* first;
    int grid[3];               // points of the box, twice the modes at least
    int half[3];               // the modes of a tile are its middle -half to half
    const double* factors[3];  // (2 half + 1) one over the transform of the kernel
    int width;                 // of the kernel, 7
    double beta;
};

template <class Real>
class DetectorPicture {
public:
    // Throws std::invalid_argument when a line of the grid is longer than the shared
    // memory of a block of the device. The pointers need not outlive the call.
    DetectorPicture(const analysis::DetectorPlan& plan, const analysis::DetectorTiles& tiles,
                    const DetectorAtoms& atoms);
    ~DetectorPicture();

    // As analysis::detector_mark.
    void mark(std::uint8_t* marks, const Control& control) const;
    // Adds the nodes of a tile.
    void add(const std::int64_t* tile, const std::int64_t* middle, const Control& control);
    // Adds the sums of the tiles to intensity (ny nx).
    void intensity(double* out) const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

// As analysis::detector_direct; the waves of the atoms in Real, their sums in double
// precision.
template <class Real>
void detector_direct(const analysis::DetectorPlan& plan, const double* positions, const double* strength,
                     const std::int64_t* first, double* intensity, const Control& control);

extern template class DetectorPicture<float>;
extern template class DetectorPicture<double>;
extern template void detector_direct<float>(const analysis::DetectorPlan&, const double*, const double*,
                                            const std::int64_t*, double*, const Control&);
extern template void detector_direct<double>(const analysis::DetectorPlan&, const double*, const double*,
                                             const std::int64_t*, double*, const Control&);

}  // namespace mdapy::cuda
