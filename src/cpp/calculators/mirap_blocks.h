// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The kernels of MIRAP on the processor, for eight atoms, or for all the
// pairs of an atom, at once.
//
// Lanes: the readout and the nets take the atoms in blocks of kMirapLanes, the
// atom the innermost index: value q of atom b of a block at [q * kMirapLanes +
// b]. Every innermost loop then does the same to the lanes, which compilers
// turn into vector instructions of any width, and no sum runs across lanes, so
// that an atom's results do not depend on the others of its block. The lanes
// that a last block has over hold zeros.
//
// Columns: the terms of the pairs of one atom are arrays over the pairs, the
// pair the innermost index.
//
// Exponential, sine and cosine are polynomials here, written as plain loops:
// a call of the library for each number would keep the loops from vectors.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "calculators/mirap.h"

#if defined(_MSC_VER)
#define MDAPY_RESTRICT __restrict
#else
#define MDAPY_RESTRICT __restrict__
#endif

namespace mdapy::calculators {

constexpr int kMirapLanes = 8;

inline std::size_t lanes(int count) { return static_cast<std::size_t>(count) * kMirapLanes; }

// Arrays over the pairs of an atom, one per row, stride apart. resize keeps
// nothing and only ever grows the memory.
class Columns {
public:
    void resize(int rows, int stride) {
        stride_ = static_cast<std::size_t>(stride);
        const std::size_t size = static_cast<std::size_t>(rows) * stride_;
        if (values_.size() < size) values_.resize(size);
    }
    double* operator[](int row) { return values_.data() + static_cast<std::size_t>(row) * stride_; }
    const double* operator[](int row) const {
        return values_.data() + static_cast<std::size_t>(row) * stride_;
    }

private:
    std::vector<double> values_;
    std::size_t stride_ = 0;
};

// The radial functions of n pairs at the cutoff of each: the envelope
// chi = cos(pi r / rc) / 2 + 1 / 2 and f_k = (T_k(y) + 1) / 2, y = 2 (r / rc -
// 1)^2 - 1, with their derivatives by r; chi and its derivative are zero from
// rc on.
struct MirapRadial {
    Columns chi, slope;  // one row
    Columns f, df;       // basis rows
    void compute(const double* r, const double* cutoff, int n, int stride, int basis);
    // The derivatives by another distance s, given dr / ds of each pair.
    void chain(const double* derivative, int n, int basis);
};

// The pairs begin .. end - 1 of an atom, whose neighbors are of one element.
struct MirapGroup {
    int element, begin, end;
};

// The amplitudes amp[c] = chi sum_k C_kc f_k of the channels c and their
// derivatives by r. The coefficients [k][c] of a group at coef + step * its
// element.
void mirap_amplitudes(const MirapRadial& radial, const double* coef, std::ptrdiff_t step,
                      int basis, int channels, const std::vector<MirapGroup>& groups, int n,
                      int stride, Columns& amp, Columns& damp);

// Schmidt-normalized real harmonics of the unit vectors u (3 rows) of n
// pairs, degrees 0 .. l_max, at rows l^2 + l + m (cosine) and l^2 + l - m
// (sine), and the gradients dy (3 rows each) of the polynomials in u, whose
// tangential part alone is used. work: resized here.
void mirap_harmonics(int l_max, const Columns& u, int n, int stride, Columns& y, Columns& dy,
                     Columns& work);

// The sums over n pairs of a, and of a b.
double sum_of(const double* a, int n);
double sum_of(const double* a, const double* b, int n);

// The ZBL takeover: below r_out of the window of the pair its radial
// functions see r_eff = r_out - w q(t), q = t - t^3 + t^4 / 2,
// t = min((r_out - r) / w, 1), w = (r_out - r_in) / 2; dq = dr_eff / dr. window:
// r_in, r_out. r_eff is never below r.
double mirap_effective(const double* window, double r, double& dq);

// Half the ZBL energy of a pair at r below the outer radius, z its 12 numbers
// (MirapModel::zbl), and the derivative of it by r.
double mirap_zbl(const double* z, double r, double& slope);

// The readout of a block, all in lanes: from the normalized moments a0
// (widths[0]) and x (angular_size), the mixed moments and probes z (z_size)
// and the coupled components inter (inter_size); from these the features out
// (dim), the coordination ones left 0; and backwards from ob = dE / dout to
// xb = dE / dx, with zb and ib as z and inter for work space.
void mirap_mix(const MirapProgram& p, const double* x, double* z, double* inter);
void mirap_features(const MirapProgram& p, const double* a0, const double* z,
                    const double* inter, double* out);
void mirap_features_backward(const MirapProgram& p, const double* z, const double* inter,
                             const double* ob, double* zb, double* ib, double* xb);

// z += x W and x += z W^T of a block, for the weights W [in][out] in panels.
void mirap_forward(const MirapPanels& w, const double* x, double* z);
void mirap_backward(const MirapPanels& w, const double* z, double* x);

// n values z become silu(z) = z / (1 + exp(-z)), slope its derivatives.
void mirap_silu(double* z, double* slope, std::size_t n);

}  // namespace mdapy::calculators
