// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The expansion of exp(-i z x), -1 <= x <= 1, in Chebyshev polynomials (Tal-Ezer
// and Kosloff, J. Chem. Phys. 81, 3967 (1984)):
//   exp(-i z x) = sum_k (2 - delta_k0) (-i)^k J_k(z) T_k(x),
// cut where the terms left out add up to less than a tolerance.

#pragma once

#include <vector>

namespace mdapy::dft {

// J_0(z) .. J_last(z), z >= 0, by the recurrence downwards (Miller).
std::vector<double> bessel_j(double z, int last);

// The factors (2 - delta_k0) J_k(|z|) of k = 0, 1, ... until the sum of the
// absolute values of those after is below tolerance, at least two of them; the
// phases (-i)^k, or i^k of a negative z, are left to the caller.
std::vector<double> chebyshev_factors(double z, double tolerance);

}  // namespace mdapy::dft
