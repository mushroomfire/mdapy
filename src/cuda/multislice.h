// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The multislice method on the device, step by step as analysis/multislice.h
// computes it on the processor. No CUDA syntax.

#pragma once

#include <complex>
#include <cstdint>
#include <memory>

#include "analysis/multislice.h"

namespace mdapy::cuda {

template <class Real>
class Multislice {
public:
    // Throws std::invalid_argument when a line of the grid of the potentials
    // is longer than the shared memory of a block of the device.
    explicit Multislice(const analysis::SliceSample& sample);
    ~Multislice();

    std::int64_t count() const;
    std::size_t rows() const;
    std::size_t columns() const;
    void load(int first, int count);
    int points_x() const;
    int points_y() const;
    void start(std::int64_t count, const std::complex<Real>* spectra);
    void probes(std::int64_t count, const std::complex<Real>* spectrum, const double* places,
                const std::int32_t* corners);
    void propagate(int first, int count);
    void spectra(std::complex<Real>* out) const;
    void detect(std::int64_t detectors, const double* weights, double* out) const;
    void hold(std::int64_t beams, std::int64_t stops);
    void keep(std::int64_t stop, std::int64_t first);
    void combine(std::int64_t stop, const analysis::BeamSum& sum, double* signals, float* patterns) const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

// As analysis::lens_image.
void lens_image(int nx, int ny, int reach_x, int reach_y, const std::complex<double>* spectrum,
                const analysis::LensSample& lens, double* image);

extern template class Multislice<float>;
extern template class Multislice<double>;

}  // namespace mdapy::cuda
