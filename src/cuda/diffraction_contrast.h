// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// A few beams through a crystal on the device, step by step as
// analysis/diffraction_contrast.h computes them on the processor. No CUDA syntax.

#pragma once

#include <complex>
#include <memory>

#include "analysis/diffraction_contrast.h"

namespace mdapy::cuda {

template <class Real>
class FewBeams {
public:
    // Throws std::invalid_argument when a line of the grid is longer than the shared
    // memory of a block of the device.
    explicit FewBeams(const analysis::BeamSample& sample);
    ~FewBeams();

    std::size_t beams() const;
    std::size_t rows() const;
    std::size_t columns() const;
    void start();
    void advance(int first, int count);
    void spectra(std::complex<Real>* out) const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

extern template class FewBeams<float>;
extern template class FewBeams<double>;

}  // namespace mdapy::cuda
