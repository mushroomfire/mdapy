// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The box as the neighbor searches see it, and the vector of a pair.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "core/index.h"
#include "core/parallel.h"

namespace mdapy::neighbor {

// The vector r = x_j - x_i + shift . H of a pair, H with the lattice vectors
// as rows, and its squared length. Every search and list computes it in this
// order, so a distance has the same bits whichever code finds the pair.
template <class Shift>
inline double pair_vector(const double* xi, const double* xj, const Shift* shift,
                          const double* h, double* r) {
    double r2 = 0.0;
    // most pairs cross no boundary: their shift is left out, which adds
    // nothing to the difference
    if ((shift[0] | shift[1] | shift[2]) == 0) {
        for (int e = 0; e < 3; ++e) {
            r[e] = xj[e] - xi[e];
            r2 += r[e] * r[e];
        }
        return r2;
    }
    for (int e = 0; e < 3; ++e) {
        r[e] = xj[e] - xi[e] + shift[0] * h[e] + shift[1] * h[3 + e] + shift[2] * h[6 + e];
        r2 += r[e] * r[e];
    }
    return r2;
}

// The same, given whether the pair may have a shift: without one, the test of
// it and the shifts themselves are left out.
template <bool kShifted, class Shift>
inline double pair_vector_of(const double* xi, const double* xj, const Shift* shift,
                             const double* h, double* r) {
    if constexpr (kShifted) {
        return pair_vector(xi, xj, shift, h, r);
    } else {
        double r2 = 0.0;
        for (int e = 0; e < 3; ++e) {
            r[e] = xj[e] - xi[e];
            r2 += r[e] * r[e];
        }
        return r2;
    }
}

// Calls row(std::true_type or std::false_type) for the pairs from begin to end
// of a list, as one of them has a shift or none has: the atoms away from the
// boundaries have none, and their loop goes without.
template <class Row>
inline void by_shift(const std::int8_t* shifts, std::int64_t begin, std::int64_t end,
                     const Row& row) {
    int any = 0;
    for (std::int64_t k = 3 * begin; k < 3 * end; ++k) any |= shifts[k];
    if (any != 0) {
        row(std::true_type{});
    } else {
        row(std::false_type{});
    }
}

// Throws std::overflow_error when a shift does not fit the int8 of a list.
inline void check_shift(const std::int32_t* shift) {
    for (int e = 0; e < 3; ++e) {
        if (shift[e] < -127 || shift[e] > 127) {
            throw std::overflow_error(
                "a periodic image shift of " + std::to_string(shift[e]) +
                " is outside the int8 range [-127, 127]; wrap the positions into the box "
                "(Box.wrap) or use a box thicker than 1/127 of the cutoff");
        }
    }
}

// The lattice vectors, the inverse matrix and the periodic directions.
struct Frame {
    double h[9];          // rows a, b, c
    double inverse[9];    // fractional coordinate d of x is (x - origin) . inverse[3d:3d+3]
    double origin[3];
    double thickness[3];  // distance between the faces across each lattice direction
    double lengths[3];    // largest component of each lattice vector, for rounding bounds
    bool pbc[3];

    // Throws std::invalid_argument for a singular box.
    Frame(const double* matrix, const double* box_origin, const bool* periodic) {
        const double* a = matrix;
        const double* b = matrix + 3;
        const double* c = matrix + 6;
        // rows of the adjugate: b x c, c x a, a x b
        const double cross[9] = {b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2],
                                 b[0] * c[1] - b[1] * c[0], c[1] * a[2] - c[2] * a[1],
                                 c[2] * a[0] - c[0] * a[2], c[0] * a[1] - c[1] * a[0],
                                 a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                                 a[0] * b[1] - a[1] * b[0]};
        const double det = a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2];
        if (!(std::abs(det) > 0.0) || !std::isfinite(det)) {
            throw std::invalid_argument("the box is singular");
        }
        for (int d = 0; d < 3; ++d) {
            const double* n = cross + 3 * d;
            thickness[d] = std::abs(det) / std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            lengths[d] = 0.0;
            for (int e = 0; e < 3; ++e) {
                h[3 * d + e] = matrix[3 * d + e];
                inverse[3 * d + e] = n[e] / det;
                lengths[d] = std::max(lengths[d], std::abs(matrix[3 * d + e]));
            }
            origin[d] = box_origin[d];
            pbc[d] = periodic[d];
        }
    }

    // The fractional coordinates f of x, wrapped into [0, 1] along periodic
    // directions by w periodic images: x - w . H is in the box. Throws
    // std::invalid_argument for a position that is not finite or is more
    // than 1e9 box lengths away.
    void wrap(const double* x, double* f, std::int32_t* w) const {
        const double r[3] = {x[0] - origin[0], x[1] - origin[1], x[2] - origin[2]};
        for (int d = 0; d < 3; ++d) {
            f[d] = r[0] * inverse[3 * d] + r[1] * inverse[3 * d + 1] + r[2] * inverse[3 * d + 2];
            if (!(std::abs(f[d]) < 1e9)) {
                throw InvalidInput(
                    "positions must be finite and within 1e9 box lengths of the box");
            }
            w[d] = 0;
            if (pbc[d]) {
                const double k = std::floor(f[d]);
                f[d] -= k;
                w[d] = static_cast<std::int32_t>(k);
            }
        }
    }

    // The image y = x - w . H of x.
    void image(const double* x, const std::int32_t* w, double* y) const {
        for (int e = 0; e < 3; ++e) {
            y[e] = x[e] - (w[0] * h[e] + w[1] * h[3 + e] + w[2] * h[6 + e]);
        }
    }
};

// Up to kBlock pairs of an atom: the vectors x_j - x_i of each, its squared
// length and j.
struct Near {
    static constexpr std::int64_t kBlock = 64;
    double x[kBlock], y[kBlock], z[kBlock], r2[kBlock];
    index_t j[kBlock];
    std::int64_t count;
};

// The rows of a neighbor list and the places its vectors are made of. A loop
// over the pairs that writes to arrays is a function of its own that takes
// this, and the pointers it writes to, by value: in a closure they would be
// read again after every number that is written.
struct Rows {
    const double* positions;
    const double* matrix;
    const std::int64_t* offsets;
    const index_t* neighbors;
    const std::int8_t* shifts;

    // Calls block(near) for the pairs of atom i closer than the root of
    // cutoff2, in the order of the list, a block of them at a time. Each pair
    // is measured and written, and the next over it where it is not close: in
    // a list with a skin no processor guesses which are close, and a branch
    // guessed wrong costs more than the pair.
    template <class Block>
    void blocks(std::int64_t i, double cutoff2, const Block& block) const {
        const std::int64_t end = offsets[i + 1];
        by_shift(shifts, offsets[i], end, [&](auto shifted) {
            Near near;
            for (std::int64_t p = offsets[i]; p < end;) {
                std::int64_t count = 0;
                for (const std::int64_t to = std::min(end, p + Near::kBlock); p < to; ++p) {
                    const index_t j = neighbors[p];
                    double v[3];
                    const double r2 = pair_vector_of<decltype(shifted)::value>(
                        positions + 3 * i, positions + 3 * static_cast<std::int64_t>(j),
                        shifts + 3 * p, matrix, v);
                    near.x[count] = v[0];
                    near.y[count] = v[1];
                    near.z[count] = v[2];
                    near.r2[count] = r2;
                    near.j[count] = j;
                    count += r2 < cutoff2 ? 1 : 0;
                }
                near.count = count;
                block(static_cast<const Near&>(near));
            }
        });
    }
    // Calls pair(j, v, r^2) for each of them, v = x_j - x_i.
    template <class Pair>
    void each(std::int64_t i, double cutoff2, const Pair& pair) const {
        blocks(i, cutoff2, [&](const Near& near) {
            for (std::int64_t k = 0; k < near.count; ++k) {
                const double v[3] = {near.x[k], near.y[k], near.z[k]};
                pair(static_cast<std::int64_t>(near.j[k]), v, near.r2[k]);
            }
        });
    }
};

}  // namespace mdapy::neighbor
