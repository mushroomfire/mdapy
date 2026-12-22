// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/propagation/chebyshev.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace mdapy::dft {

std::vector<double> bessel_j(double z, int last) {
    if (!(z >= 0.0) || !std::isfinite(z) || last < 0) throw std::invalid_argument("J_k(z) of a finite z >= 0");
    std::vector<double> j(static_cast<std::size_t>(last) + 1, 0.0);
    if (z < 1e-150) {
        j[0] = 1.0;
        return j;
    }
    // from an even order far above both z and last, where J is negligible
    const double most = std::fmax(z, static_cast<double>(last));
    int start = static_cast<int>(most + 20.0 + 12.0 * std::cbrt(most));
    start += start % 2;
    double above = 0.0, here = 1e-280, sum = 0.0;
    for (int k = start; k >= 0; --k) {
        if (k <= last) j[static_cast<std::size_t>(k)] = here;
        if (k % 2 == 0) sum += (k == 0 ? 1.0 : 2.0) * here;
        const double below = 2.0 * k / z * here - above;
        above = here;
        here = below;
        if (std::fabs(here) > 1e200) {  // far up the recurrence: scaled back
            here *= 1e-250;
            above *= 1e-250;
            sum *= 1e-250;
            for (double& x : j) x *= 1e-250;
        }
    }
    for (double& x : j) x /= sum;  // J_0 + 2 sum J_2k = 1
    return j;
}

std::vector<double> chebyshev_factors(double z, double tolerance) {
    if (!(tolerance > 0.0)) throw std::invalid_argument("a tolerance above zero");
    const double size = std::fabs(z);
    const int last = static_cast<int>(size + 40.0 + 12.0 * std::cbrt(size));
    std::vector<double> f = bessel_j(size, last);
    for (std::size_t k = 1; k < f.size(); ++k) f[k] *= 2.0;
    std::size_t count = f.size();
    double left = 0.0;
    while (count > 2 && left + std::fabs(f[count - 1]) < tolerance) left += std::fabs(f[--count]);
    f.resize(count);
    return f;
}

}  // namespace mdapy::dft
