// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The path of fast electrons through a crystal as a few beams, each a plane wave
// times an amplitude psi_b that varies slowly across the image: the multislice
// method with the waves limited to a disc around each beam. The sample is cut into
// slabs. In the middle of each the amplitudes change by exp(i M), with
//     M_ab(r) = sum over the atoms j of the slab, of their waves q of the potential,
//               w(|G_a - G_b + q|) exp(2 pi i ((q . (r - r_j)) - (G_a - G_b) . r_j)),
// w the phase shift of a wave by an atom, its imaginary part the absorption, and they
// go on freely by half a slab before and after. No lattice enters: G_a are waves of
// the box, the same everywhere.
//
// M takes the waves out of their discs; they are cut after every product with it, so
// that without absorption no electron is lost: exp(i M) psi = psi + C i M psi +
// C (sum of the higher powers of the cut C i M psi), an error of the third order in M.
//
// A function of the plane is periodic over nx x ny points, y first. Spectra are
// (2 reach_y + 1) x (2 reach_x + 1) numbers, the waves in the order 0, 1, ...,
// reach, -reach, ..., -1.

#pragma once

#include <complex>
#include <cstdint>
#include <vector>

#include "analysis/electron_tables.h"
#include "analysis/fourier_lines.h"
#include "core/parallel.h"

namespace mdapy::analysis {

// The most beams of a calculation.
constexpr int kMostBeams = 64;

// What a calculation takes; the arrays are read by the constructors alone but for
// the positions and the kinds, which must stay.
struct BeamSample {
    int nx, ny;                        // points of the grid
    int reach_x, reach_y;              // largest waves of a beam
    const std::int32_t* limits;        // (reach_x + 1): the largest |k| at each |h|
    int field_x, field_y;              // largest waves of M
    const std::int32_t* field_limits;  // (field_x + 1)
    // (field_x + 1) and (field_y + 1): one over the transform of the kernel that
    // spreads the atoms on the grid
    const double* unspread_x;
    const double* unspread_y;
    double lx, ly;          // Å
    double wavelength;      // Å
    double tilt_x, tilt_y;  // the wave of the incident beam across the box, 1/Å
    int slabs;
    double step;  // their thickness in Å
    int beams;
    const std::int32_t* waves;  // (beams x 2) of the box along x and y; the first is (0, 0)
    const double* shares;       // (beams): one over the root of the cosine to the normal
    // The differences of the waves of two beams, one of each pair of opposite ones,
    // the first (0, 0), and their waves along the beam in 1/Å
    int differences;
    const std::int32_t* steps;  // (differences x 2)
    const double* along;        // (differences)
    // (beams x beams): of the waves of beam a less those of b, d + 1 for the
    // difference d and -(d + 1) for its opposite
    const std::int32_t* pairs;
    int elements, radii;
    double radius;            // distance of the points of the tables, 1/Å
    const double* phases;     // (elements x radii): w, real part
    const double* absorption;  // (elements x radii): imaginary part, or nullptr
    int width;                // of the spreading of the atoms, in points
    double beta;              // the shape of its kernel exp(beta (sqrt(1 - z^2) - 1))
    std::int64_t atoms;
    const double* positions;    // (atoms x 3) Å
    const std::int32_t* kinds;  // (atoms)
    // x and y of the image and the direction to the source, unit vectors; the
    // corner of the box, the height of the entrance surface and the thickness, Å
    double axes[9];
    double corner[2];
    double top, thickness;
    bool periodic;  // along the beam: atoms outside are moved into the sample
    // By how much the line along which atoms are moved to the middle of their slab
    // leans along x and y, Å per Å
    double lean[2];
};

// An atom in its slab: its place on the grid in points, moved to the middle plane.
struct PlacedAtom {
    int slab;
    double x, y;
};

MDAPY_HOST_DEVICE inline PlacedAtom placed(const BeamSample& s, const double* p) {
    double depth = s.top - (p[0] * s.axes[6] + p[1] * s.axes[7] + p[2] * s.axes[8]);
    if (s.periodic) {
        const double slack = 1e-6 * s.thickness;
        if (depth < -slack || depth > s.thickness + slack) {
            depth -= s.thickness * std::floor(depth / s.thickness);
        }
    }
    depth = depth < 0.0 ? 0.0 : depth > s.thickness ? s.thickness : depth;
    PlacedAtom a;
    // an atom on the plane between two slabs but for rounding belongs to the second
    a.slab = static_cast<int>(depth / s.step + 1e-9);
    if (a.slab > s.slabs - 1) a.slab = s.slabs - 1;
    const double ahead = (a.slab + 0.5) * s.step - depth;
    a.x = (p[0] * s.axes[0] + p[1] * s.axes[1] + p[2] * s.axes[2] - s.corner[0] + s.lean[0] * ahead) / s.lx;
    a.y = (p[0] * s.axes[3] + p[1] * s.axes[4] + p[2] * s.axes[5] - s.corner[1] + s.lean[1] * ahead) / s.ly;
    a.x = (a.x - std::floor(a.x)) * s.nx;
    a.y = (a.y - std::floor(a.y)) * s.ny;
    return a;
}

// The first of the points that the kernel of an atom at a place reaches, and a point
// in the periods of the grid.
MDAPY_HOST_DEVICE inline double first_point(double at, int width) { return std::ceil(at - 0.5 * width); }
MDAPY_HOST_DEVICE inline int wrapped(double point, int n) {
    const int i = static_cast<int>(point - n * std::floor(point / n));
    return i >= n ? i - n : i;
}

// The atoms by slab and within it by tile, stripes along y times across along x, in
// which the first point that an atom reaches lies: point x is in tile
// floor(x across / nx); then as they came.
struct AtomOrder {
    int stripes, across;
    std::vector<std::int64_t> offsets;  // (slabs stripes across + 1)
    std::vector<std::uint32_t> atoms;
};
AtomOrder atom_order(const BeamSample& s, int stripes, int across, const Control& control);

// The parts of M: w of the difference d is field d, and for its opposite, which
// differs only where there is absorption, the conjugate of field differences + d - 1.
MDAPY_HOST_DEVICE inline int field_count(const BeamSample& s) {
    return s.absorption == nullptr ? s.differences : 2 * s.differences - 1;
}

// The factor of the wave (h, k) of a field for the atoms of an element, over the
// transform of the kernel of the spreading.
MDAPY_HOST_DEVICE inline void field_factor(const BeamSample& s, int field, int element, int h,
                                           int k, double& re, double& im) {
    const int ah = h < 0 ? -h : h, ak = k < 0 ? -k : k;
    re = im = 0.0;
    if (ak > s.field_limits[ah]) return;
    const int d = field < s.differences ? field : field - s.differences + 1;
    const double x = (s.steps[2 * d] + h) / s.lx, y = (s.steps[2 * d + 1] + k) / s.ly;
    const double u = std::sqrt(x * x + y * y + s.along[d] * s.along[d]) / s.radius;
    const double over = s.unspread_x[ah] * s.unspread_y[ak];
    const std::int64_t row = static_cast<std::int64_t>(element) * s.radii;
    re = over * at_radius(s.phases + row, u);
    if (s.absorption != nullptr) {
        im = over * at_radius(s.absorption + row, u);
        if (field >= s.differences) im = -im;
    }
}

// The factor of the wave (h, k) of a beam over half a slab, cut to the disc.
MDAPY_HOST_DEVICE inline double half_slab_phase(const BeamSample& s, int beam, int h, int k) {
    return 3.14159265358979323846 * s.step *
           along_beam(s.wavelength, s.tilt_x, s.tilt_y, (s.waves[2 * beam] + h) / s.lx,
                      (s.waves[2 * beam + 1] + k) / s.ly);
}

template <class Real>
class FewBeams {
public:
    using Complex = std::complex<Real>;

    FewBeams(const BeamSample& sample, const Control& control);

    std::size_t beams() const { return static_cast<std::size_t>(beams_); }
    std::size_t rows() const { return static_cast<std::size_t>(2 * reach_y_ + 1); }
    std::size_t columns() const { return static_cast<std::size_t>(2 * reach_x_ + 1); }
    // The incident beam before the first slab.
    void start();
    // Takes the beams through count slabs from first on.
    void advance(int first, int count, const Control& control);
    // Their spectra (beams x rows x columns) now.
    void spectra(Complex* out) const;

private:
    void make_fields(int slab, const Control& control);
    void spread(std::int64_t begin, std::int64_t end);
    void to_waves(bool on, const Control& control);
    void multiply(bool first, const Control& control);

    BeamSample sample_;
    int nx_, ny_, reach_x_, reach_y_, field_x_, field_y_, beams_, differences_, elements_, fields_;
    int width_;
    double beta_;
    std::vector<std::int32_t> limits_, field_limits_, steps_, pairs_;
    std::vector<Real> shares_;
    std::vector<Complex> factors_;  // fields x elements x rows x columns of the fields
    std::vector<Complex> halves_;   // beams x rows x columns
    AtomOrder order_;
    Lines<Real> lines_x_, lines_y_;
    std::vector<Complex> grid_;      // elements x differences x ny x nx
    std::vector<Complex> atoms_;     // the same along x, (.. x ny x columns of the fields)
    std::vector<Complex> half_;      // fields x ny x columns: back along y
    std::vector<Real> field_;        // fields at the points, by blocks of rows
    std::vector<Real> bounds_;       // of the fields in each block of rows
    std::vector<Complex> mixed_;     // beams x ny x columns
    std::vector<Complex> psi_;       // beams x rows x columns
};

extern template class FewBeams<float>;
extern template class FewBeams<double>;

}  // namespace mdapy::analysis
