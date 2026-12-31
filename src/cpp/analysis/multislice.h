// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The path of fast electrons through a sample by the multislice method: thin
// planes of projected potential, and free propagation from each to the next.
//
// A function of the plane perpendicular to the beam is periodic over nx x ny
// points, y first, and holds the waves (h, k), |h| <= reach_x, |k| <= limits(h),
// a disc. n > 3 reach along each axis: then the waves that the product of two
// such functions has beyond half of the grid fold back outside the disc, where
// they are cut. The spectra are stored as (2 reach_y + 1) x (2 reach_x + 1)
// complex numbers, the waves in the order 0, 1, ..., reach, -reach, ..., -1.
//
// Between two planes the waves are kept transformed along y alone (point y, wave
// h). A step along x (back to the points of x, times the transmission of the
// plane, forward to the waves h) and one along y (forward to the waves k, times
// the propagator, back to y) go from plane to plane, each through memory once.

#pragma once

#include <complex>
#include <cstdint>
#include <vector>

#include "analysis/electron_tables.h"
#include "analysis/fourier_lines.h"
#include "core/parallel.h"

namespace mdapy::analysis {

// What a calculation takes; the arrays are read by the constructors alone.
struct SliceSample {
    int nx, ny;            // points of the grid
    int reach_x, reach_y;  // largest waves
    const int* limits;     // (reach_x + 1): the largest |k| at each |h|
    int planes, elements;
    int fine_reach_x, fine_reach_y;  // largest waves of the potentials
    const int* fine_limits;          // (fine_reach_x + 1), of these
    double lx, ly;                  // Å
    double wavelength;              // Å
    double tilt_x, tilt_y;          // the wave of the beam across the planes, 1/Å
    double step;                    // from a plane to the next, Å
    // elements x radii: the phase shift of a wave of the potential by an atom of
    // the element at the origin, at the waves 0, radius, 2 radius, ... (1/Å)
    const double* phases;
    int radii;
    double radius;
    int width;    // of the spreading of the atoms, in points
    double beta;  // the shape of its kernel exp(beta (sqrt(1 - z^2) - 1))
    // (fine_reach_x + 1) and (fine_reach_y + 1): one over the transform of the kernel
    const double* unspread_x;
    const double* unspread_y;
    // the atoms by plane and within it by element: those of element e of plane
    // p are offsets[p elements + e] up to the next
    std::int64_t atoms;
    const double* x;  // in points of the grid twice as fine, any image
    const double* y;
    const double* weights;
    const std::int64_t* offsets;  // (planes elements + 1)
    // The waves go on a grid of these points, as far apart as those of the
    // sample, and see the part of it that starts at a corner of their own: all
    // of it, or a window as wide as a probe needs. Their reach and limits as
    // those above.
    int wave_nx, wave_ny, wave_reach_x, wave_reach_y;
    const int* wave_limits;
};

// The phase shift of the wave |k|, |h| of the potential by an atom of an element
// at the origin, over the transform of the kernel of the spreading. The limits
// and the tables are given apart, for on a GPU they lie in its memory.
MDAPY_HOST_DEVICE inline double atom_phase(const SliceSample& s, const int* fine_limits,
                                           const double* phases, const double* unspread_x,
                                           const double* unspread_y, int element, int k, int h) {
    if (k > fine_limits[h]) return 0.0;
    const double x = h / s.lx, y = k / s.ly;
    return at_radius(phases + static_cast<std::int64_t>(element) * s.radii,
                     std::sqrt(x * x + y * y) / s.radius) *
           unspread_x[h] * unspread_y[k];
}

// The incoherent sum of images of a wave through a lens.
struct LensSample {
    double lx, ly;      // Å
    double wavelength;  // Å
    double aperture;    // the largest wave that passes, 1/Å; infinity for all
    // (terms x 4): n, m, the coefficient in Å and its angle in radians
    std::int64_t terms;
    const double* aberrations;
    // (points x 4): the weight, what is added to C10 in Å, and the wave (1/Å)
    // of the illumination, of each image of the sum
    std::int64_t points;
    const double* illumination;
};

template <class Real>
class Multislice {
public:
    using Complex = std::complex<Real>;

    explicit Multislice(const SliceSample& sample);

    // The points of the sample, the waves started, and the shape of their spectra.
    int points_x() const { return nx_; }
    int points_y() const { return ny_; }
    std::int64_t count() const { return count_; }
    std::size_t rows() const { return static_cast<std::size_t>(2 * wave_reach_y_ + 1); }
    std::size_t columns() const { return static_cast<std::size_t>(2 * wave_reach_x_ + 1); }
    // Computes and keeps the transmission of count planes from first on, instead
    // of those kept before.
    void load(int first, int count, const Control& control);
    // Starts count waves from their spectra at the first plane, on the whole
    // sample or the window at its corner.
    void start(std::int64_t count, const Complex* spectra);
    // Starts count probes of one spectrum: each at a place (x, y) from the corner
    // of its window, in points, the corner (column, row) a point of the sample.
    void probes(std::int64_t count, const Complex* spectrum, const double* places,
                const std::int32_t* corners);
    // Takes the waves through count planes from first on, all loaded, and after
    // each but the last of the sample to the place of the next.
    void propagate(int first, int count, const Control& control);
    // Their spectra now.
    void spectra(Complex* out, const Control& control) const;
    // The sums (count x detectors) of their intensities times the weights
    // (detectors x rows x columns) of each wave.
    void detect(std::int64_t detectors, const double* weights, double* out,
                const Control& control) const;

private:
    // The largest |k| of a column of waves h.
    int limit(std::size_t column) const {
        return wave_limits_[column <= static_cast<std::size_t>(wave_reach_x_) ? column
                                                                             : columns() - column];
    }
    void enter(std::int64_t count, const Complex* spectra, const Complex* along_x,
               const Complex* along_y);
    bool empty(int plane) const;
    void spread(int plane, int element, int part, std::vector<Complex>& grid) const;
    void transmission(int first, int parts, Complex* out, const Control& control);

    int nx_, ny_, reach_x_, reach_y_, fine_reach_x_, fine_reach_y_, planes_, elements_, width_;
    int wave_nx_, wave_ny_, wave_reach_x_, wave_reach_y_;
    double beta_;
    std::vector<int> limits_, fine_limits_, wave_limits_;
    std::vector<Real> factors_;  // elements x (fine_reach_y + 1) x (fine_reach_x + 1)
    std::vector<double> x_, y_, weights_;
    std::vector<std::int64_t> offsets_;
    std::vector<Complex> propagator_;  // over the points along y
    Lines<Real> lines_x_, lines_y_, fine_x_, fine_y_, wave_x_, wave_y_;
    int first_ = 0, loaded_ = 0;
    std::vector<Complex> transmissions_;  // (loaded x ny x nx), unset of empty planes
    std::int64_t count_ = 0;
    std::vector<std::int32_t> corners_;  // (count x 2), columns and rows
    std::vector<Complex> waves_;         // (count x wave_ny x columns)
};

// image (ny x nx), overwritten: the sum over the points of the illumination of
// weight |wave|^2, the wave of a spectrum through the lens, for unit electrons
// a point when the squares of the spectrum sum to 1.
void lens_image(int nx, int ny, int reach_x, int reach_y, const std::complex<double>* spectrum,
                const LensSample& lens, double* image, const Control& control);

// The phase of the lens at the wave (kx, ky), 1/Å.
double lens_phase(const LensSample& lens, double defocus, double kx, double ky);

extern template class Multislice<float>;
extern template class Multislice<double>;

}  // namespace mdapy::analysis
