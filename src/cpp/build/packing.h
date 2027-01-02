// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Rigid molecules packed into a region without overlaps, as in Packmol: a
// smooth penalty of the overlaps is minimized over the centers and the
// rotations of the molecules, and the molecules that stay stuck are moved
// elsewhere. J. M. Martínez and L. Martínez, J. Comput. Chem. 24, 819 (2003);
// L. Martínez, R. Andrade, E. G. Birgin and J. M. Martínez, J. Comput. Chem.
// 30, 2157 (2009).

#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "core/parallel.h"

namespace mdapy::build {

using Vec3 = std::array<double, 3>;

// Where the atoms may be. Coordinates k of a block is the distance along the
// normal of the faces that do not hold box vector k, x, y and z in an
// orthogonal box.
struct Region {
    enum class Shape : int { whole = 0, sphere = 1, cylinder = 2, block = 3 };
    Shape shape = Shape::whole;
    bool outside = false;
    Vec3 center{};  // of a sphere or a cylinder
    int axis = 2;   // the box vector along a cylinder
    double radius = 0.0;
    Vec3 low{};  // of a block
    Vec3 high{};
};

// A region in a box: the distance of points outside what is allowed. A box
// that is not periodic along a vector has walls at its two faces. Points inside
// a region are in its own periodic image only; outside a region, every image of
// it counts.
class Space {
public:
    Space(std::span<const double, 9> matrix, std::span<const double, 3> origin,
          std::span<const bool, 3> pbc, const Region& region);

    // Half the sum of the squares of the distances of r beyond the walls and
    // the region, each moved inwards by margin; adds its gradient to force.
    double penalty(const double* r, double margin, double* gradient) const;

    // Whether r is allowed.
    bool holds(const double* r) const {
        Vec3 unused{};
        return penalty(r, 0.0, unused.data()) == 0.0;
    }

    const double* matrix() const { return matrix_.data(); }
    const double* origin() const { return origin_.data(); }
    const bool* pbc() const { return pbc_.data(); }

private:
    Vec3 from_center(const double* r) const;

    std::array<double, 9> matrix_{};
    std::array<double, 9> normals_{};  // unit, of the faces that do not hold vector k
    std::array<double, 9> inverse_{};  // fractional k = d . column k
    Vec3 origin_{};
    Vec3 thickness_{};
    Vec3 wall_{};  // the lower face along each normal
    std::array<bool, 3> pbc_{};
    Region region_;
    Vec3 direction_{};         // unit, of a cylinder
    std::vector<Vec3> steps_;  // to the images next to the nearest by its fractions
};

// The molecules: molecule m has atoms offsets[m] to offsets[m + 1] of local,
// their positions about its center.
struct Bodies {
    std::span<const std::int64_t> offsets;  // molecules + 1
    std::span<const double> local;          // 3 per atom
    std::int64_t count() const { return static_cast<std::int64_t>(offsets.size()) - 1; }
    std::int64_t atoms() const { return offsets.back(); }
};

struct Packed {
    std::vector<double> positions;    // 3 per atom, each molecule whole
    std::int64_t fitted = 0;          // molecules without an overlap at the end; all on success
};

// Packs the molecules, which start at centers (3 each) with the unit
// quaternions turns (w, x, y, z). fixed are atoms that stay, sites (3 each)
// points where a stuck molecule may be tried. On success no two atoms of
// different molecules, or of a molecule and another periodic image of it, are
// closer than tolerance, and every atom is in space. If that fails after a bounded
// effort, molecules are removed until the others fit, and fitted tells how
// many did. The result does not depend on the number of threads.
// The monitor sees the molecules without an overlap.
Packed pack(const Bodies& bodies, std::span<const double> centers, std::span<const double> turns,
            std::span<const double> fixed, std::span<const double> sites, const Space& space,
            double tolerance, std::uint64_t seed, const Control& control = {});

// The penalty of the molecules at centers and turns, and its gradient (6 per
// molecule): with respect to the center, and to a small rotation about it.
double packing_penalty(const Bodies& bodies, std::span<const double> centers,
                       std::span<const double> turns, std::span<const double> fixed,
                       const Space& space, double tolerance, std::span<double> gradient);

}  // namespace mdapy::build
