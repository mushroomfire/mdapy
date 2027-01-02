// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The distance of the scattering of the atoms from measured curves as an
// energy on the device, as calculators/_scattering.py computes it on the
// processor; the kernels are in measured_scattering.cu.

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "calculators/scattering.h"
#include "cuda/cuda.h"

namespace mdapy::cuda {

// What the energy is made of: the curves, whose rows of q follow one another.
struct ScatteringModel {
    std::vector<std::string> elements;  // of the species, in their order, at most 128
    double cutoff = 0.0;                // of the pairs in Å
    double each = 0.0;  // the weight in eV per atom over the points of all curves
    std::int64_t rows = 0;      // q of all curves
    std::int64_t knots = 0;     // those of calculators::ScatteringPairs
    std::vector<double> kernel;   // rows x knots, what a pair at each knot adds to S
    std::vector<double> weights;  // rows x elements, of an atom; not a number for none
    std::vector<calculators::ScatteringCurve> curves;
};

// It finds its pairs itself, in a box periodic in every direction and at least
// twice the cutoff thick, and throws calculators::NotScattering for others; one
// process only.
class ScatteringPotential : public Potential {
public:
    // What the pairs added to S at each q in the last computation (rows).
    virtual const std::vector<double>& sums() const = 0;
};

std::unique_ptr<ScatteringPotential> make_scattering(const ScatteringModel& model,
                                                     Precision precision);

}  // namespace mdapy::cuda
