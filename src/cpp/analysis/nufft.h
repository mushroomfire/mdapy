// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The spreading step of a type-1 non-uniform fast Fourier transform with the
// "exponential of semicircle" kernel of Barnett, Magland and af Klinteberg
// (2019, https://github.com/flatironinstitute/finufft): point strengths are
// spread onto a periodic grid, whose discrete Fourier transform, divided by
// that of the kernel, gives the sums over the points at the low modes.

#pragma once

#include <cstdint>

#include "core/parallel.h"

namespace mdapy::analysis {

// Adds each of n points, at fractional coordinates f (n x 3, in units of the
// box, any value: they are taken modulo 1) with a real strength, times the
// phase exp(-2 pi i shift . f), to a periodic grid of grid[0] x grid[1] x
// grid[2] points, by the kernel exp(beta (sqrt(1 - z^2) - 1)) over width
// points along each axis, z the distance from the point over half the width
// in steps of the grid. values: 2 x grid[0] x grid[1] x grid[2] doubles, the
// real and imaginary parts of each point of the grid in C order, overwritten.
// The sums run in an order that depends only on the points and the grid, not
// on the number of threads: points in slabs along the first axis, alternate
// slabs at once, each its points in order.
void spread_es(const double* fractional, std::int64_t n, const double* strength,
               const std::int64_t* shift, const std::int64_t* grid, int width, double beta,
               double* values, const Control& control = {});

}  // namespace mdapy::analysis
