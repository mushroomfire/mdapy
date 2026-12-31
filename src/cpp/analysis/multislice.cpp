// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "analysis/multislice.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <utility>

namespace mdapy::analysis {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline std::size_t size(std::int64_t n) { return static_cast<std::size_t>(n); }

// The place on a grid of n points of the column c of the waves 0, ..., reach,
// -reach, ..., -1.
inline std::size_t place(std::size_t c, int reach, int n) {
    const std::size_t kept = size(2 * reach + 1);
    return c <= size(reach) ? c : c + size(n) - kept;
}

// The lines of a block of a plan and room for their transform: neighbouring
// rows of an array, or neighbouring columns. The room is that of an earlier block
// of the thread where it can be, for blocks are many and short-lived; what it holds
// is undefined.
template <class Real>
class Block {
public:
    static constexpr std::size_t W = Lines<Real>::kLanes;
    using Complex = std::complex<Real>;

    explicit Block(const Lines<Real>& plan)
        : plan_(plan), data_(taken(plan.block())), other_(taken(plan.block())) {}
    ~Block() {
        spare().push_back(std::move(other_));
        spare().push_back(std::move(data_));
    }
    Block(const Block&) = delete;
    Block& operator=(const Block&) = delete;

    Real* point(std::size_t j) { return data_.data() + 2 * W * j; }
    void zero() { std::fill(data_.begin(), data_.end(), Real(0)); }
    void transform(bool inverse) { plan_.transform(data_.data(), other_.data(), inverse); }

    static void put(Real* at, const Complex& value) {
        at[0] = value.real();
        at[W] = value.imag();
    }
    static Complex get(const Real* at) { return Complex(at[0], at[W]); }

    // The waves of rows of kept columns, zero beyond them.
    void take_rows(const Complex* from, std::size_t lines, std::size_t kept, int reach) {
        zero();
        for (std::size_t c = 0; c < kept; ++c) {
            Real* to = point(place(c, reach, plan_.size()));
            for (std::size_t l = 0; l < lines; ++l) put(to + l, from[l * kept + c]);
        }
    }
    void give_rows(Complex* to, std::size_t lines, std::size_t kept, int reach) {
        for (std::size_t c = 0; c < kept; ++c) {
            const Real* from = point(place(c, reach, plan_.size()));
            for (std::size_t l = 0; l < lines; ++l) to[l * kept + c] = get(from + l);
        }
    }
    // Every point of columns of an array of pitch columns, from the first on.
    void take_columns(const Complex* from, std::size_t lines, std::size_t pitch) {
        if (lines < W) zero();
        for (std::size_t y = 0; y < size(plan_.size()); ++y, from += pitch) {
            Real* to = point(y);
            for (std::size_t l = 0; l < lines; ++l) put(to + l, from[l]);
        }
    }
    void give_columns(Complex* to, std::size_t lines, std::size_t pitch) {
        for (std::size_t y = 0; y < size(plan_.size()); ++y, to += pitch) {
            const Real* from = point(y);
            for (std::size_t l = 0; l < lines; ++l) to[l] = get(from + l);
        }
    }

private:
    static std::vector<std::vector<Real>>& spare() {
        thread_local std::vector<std::vector<Real>> room;
        return room;
    }
    static std::vector<Real> taken(std::size_t n) {
        if (spare().empty()) return std::vector<Real>(n);
        std::vector<Real> room = std::move(spare().back());
        spare().pop_back();
        room.resize(n);
        return room;
    }

    const Lines<Real>& plan_;
    std::vector<Real> data_, other_;
};

// Calls body(array, first, lines, block, second) for each block of the n lines
// of each of count arrays, with two blocks of the plan to work in.
template <class Real, class Body>
void each_block(const Lines<Real>& plan, std::int64_t count, std::size_t n, const Control& control,
                Body body) {
    constexpr std::size_t W = Block<Real>::W;
    const auto blocks = static_cast<std::int64_t>((n + W - 1) / W);
    parallel_for(
        count * blocks, 1,
        [&](std::int64_t begin, std::int64_t end) {
            Block<Real> block(plan), second(plan);
            for (std::int64_t b = begin; b < end; ++b) {
                const std::size_t first = size(b % blocks) * W;
                body(size(b / blocks), first, std::min(W, n - first), block, second);
            }
        },
        control);
}

}  // namespace

template <class Real>
typename Multislice<Real>::Part Multislice<Real>::part_of(const SliceSample& s, const AtomPart& a,
                                                          int first_kind, int finer) {
    Part part{a.reach_x, a.reach_y, finer * s.nx, finer * s.ny, {a.limits, a.limits + a.reach_x + 1},
              {}};
    const std::int64_t rows = a.reach_y + 1;
    const std::size_t columns = size(a.reach_x + 1);
    part.factors.resize(size(s.elements * rows) * columns);
    parallel_for(s.elements * rows, 16, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t r = begin; r < end; ++r) {
            const int kind = first_kind + static_cast<int>(r / rows), k = static_cast<int>(r % rows);
            for (int h = 0; h <= a.reach_x; ++h) {
                part.factors[size(r) * columns + size(h)] =
                    static_cast<Real>(atom_phase(s, a, kind, k, h));
            }
        }
    });
    return part;
}

template <class Real>
Multislice<Real>::Multislice(const SliceSample& s)
    : nx_(s.nx), ny_(s.ny), reach_x_(s.reach_x), reach_y_(s.reach_y), planes_(s.planes),
      elements_(s.elements), width_(s.width), wave_nx_(s.wave_nx), wave_ny_(s.wave_ny),
      wave_reach_x_(s.wave_reach_x), wave_reach_y_(s.wave_reach_y), beta_(s.beta),
      limits_(s.limits, s.limits + s.reach_x + 1), slow_(part_of(s, s.slow, 0, 1)),
      rest_(part_of(s, s.rest, s.elements, 2)),
      wave_limits_(s.wave_limits, s.wave_limits + s.wave_reach_x + 1), x_(s.x, s.x + s.atoms), y_(s.y, s.y + s.atoms),
      weights_(s.weights, s.weights + s.atoms),
      offsets_(s.offsets, s.offsets + static_cast<std::ptrdiff_t>(s.planes) * 2 * s.elements + 1),
      lines_x_(s.nx), lines_y_(s.ny), fine_x_(2 * s.nx), fine_y_(2 * s.ny), wave_x_(s.wave_nx),
      wave_y_(s.wave_ny) {
    const double lx = s.lx * wave_nx_ / nx_, ly = s.ly * wave_ny_ / ny_;
    propagator_.resize(rows() * columns());
    parallel_for(static_cast<std::int64_t>(rows()), 16, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t r = begin; r < end; ++r) {
            const double ky = static_cast<double>(r <= wave_reach_y_ ? r : r - 2 * wave_reach_y_ - 1) / ly;
            for (int c = 0; c <= 2 * wave_reach_x_; ++c) {
                const double kx = (c <= wave_reach_x_ ? c : c - 2 * wave_reach_x_ - 1) / lx;
                const double angle = 2.0 * kPi * s.step *
                                     along_beam(s.wavelength, s.tilt_x, s.tilt_y, kx, ky);
                propagator_[size(r) * columns() + size(c)] =
                    Complex(std::polar(1.0 / wave_ny_, angle));
            }
        }
    });
}

template <class Real>
std::int64_t Multislice<Real>::atoms_of(int plane, int kind) const {
    const std::size_t block = size(static_cast<std::int64_t>(plane) * 2 * elements_ + kind);
    return offsets_[block + 1] - offsets_[block];
}

template <class Real>
bool Multislice<Real>::empty(int plane) const {
    const std::int64_t first = static_cast<std::int64_t>(plane) * 2 * elements_;
    return offsets_[size(first)] == offsets_[size(first + 2 * elements_)];
}

// The atoms of a kind of a plane, their weights spread over the points of the
// grid of the part near them, into the real numbers (side 0) or the imaginary (1).
template <class Real>
void Multislice<Real>::spread(int plane, int kind, int side, const Part& part,
                              std::vector<Complex>& grid) const {
    const std::size_t block = size(static_cast<std::int64_t>(plane) * 2 * elements_ + kind);
    // the places are in points of the finer grid
    const double finer = static_cast<double>(part.nx) / (2 * nx_);
    std::vector<double> fx(size(width_)), fy(size(width_));
    std::vector<std::size_t> ix(size(width_)), iy(size(width_));
    const double half = 0.5 * width_;
    const auto along = [&](double at, int n, std::vector<double>& f,
                           std::vector<std::size_t>& index) {
        const double first = std::ceil(at - half);
        for (std::size_t i = 0; i < f.size(); ++i) {
            const double point = first + static_cast<double>(i), z = (point - at) / half;
            f[i] = std::exp(beta_ * (std::sqrt(std::max(0.0, 1.0 - z * z)) - 1.0));
            index[i] = static_cast<std::size_t>(point - n * std::floor(point / n)) % size(n);
        }
    };
    // a complex number is its two parts one after the other
    Real* data = reinterpret_cast<Real*>(grid.data()) + side;
    for (std::int64_t atom = offsets_[block]; atom < offsets_[block + 1]; ++atom) {
        along(finer * x_[size(atom)], part.nx, fx, ix);
        along(finer * y_[size(atom)], part.ny, fy, iy);
        for (std::size_t j = 0; j < fy.size(); ++j) {
            const double f = weights_[size(atom)] * fy[j];
            Real* line = data + 2 * iy[j] * size(part.nx);
            for (std::size_t k = 0; k < fx.size(); ++k) {
                line[2 * ix[k]] += static_cast<Real>(f * fx[k]);
            }
        }
    }
}

// atoms (ny x columns of the part): the atoms of a kind of one or two planes from
// first on, transformed along x; false without any.
template <class Real>
bool Multislice<Real>::along_x(int first, int planes, int kind, const Part& part,
                               const Lines<Real>& lines, std::vector<Complex>& grid,
                               std::vector<Complex>& atoms, const Control& control) const {
    std::int64_t count = 0;
    for (int p = first; p < first + planes; ++p) count += atoms_of(p, kind);
    if (count == 0) return false;
    const std::size_t nx = size(part.nx), ny = size(part.ny), kept = part.columns();
    grid.assign(nx * ny, Complex(0));
    for (int p = 0; p < planes; ++p) spread(first + p, kind, p, part, grid);
    atoms.resize(ny * kept);
    const auto forward = [&](std::size_t, std::size_t y, std::size_t wide, Block<Real>& block,
                             Block<Real>&) {
        block.zero();
        for (std::size_t l = 0; l < wide; ++l) {
            const Complex* from = grid.data() + (y + l) * nx;
            for (std::size_t x = 0; x < nx; ++x) block.put(block.point(x) + l, from[x]);
        }
        block.transform(false);
        block.give_rows(atoms.data() + y * kept, wide, kept, part.reach_x);
    };
    each_block(lines, 1, ny, control, forward);
    return true;
}

// The transmission of the plane first, and with parts 2 of the next, whose
// potentials go through the transforms as the real and the imaginary part. The
// potentials hold waves far beyond the reach, on a grid twice as fine: the waves
// of exp(i phase) within the reach come from products of these too, all the more
// the closer to a heavy nucleus.
template <class Real>
void Multislice<Real>::transmission(int first, int parts, Complex* out, const Control& control) {
    constexpr std::size_t W = Block<Real>::W;
    using Work = Block<Real>;
    const std::size_t nx = size(nx_), ny = size(ny_), kept = size(2 * reach_x_ + 1);
    const std::size_t fine_nx = 2 * nx, fine_ny = 2 * ny, fine_kept = rest_.columns();
    const int fine_reach_x = rest_.reach_x;
    std::vector<Complex> grid, along;
    // the waves of the slow part: the sum of the elements times their factors
    const std::size_t slow_kept = slow_.columns();
    std::vector<Complex> slow(size(2 * slow_.reach_y + 1) * slow_kept);
    for (int e = 0; e < elements_; ++e) {
        if (!along_x(first, parts, e, slow_, lines_x_, grid, along, control)) continue;
        const Real* factors =
            slow_.factors.data() + size(e) * size(slow_.reach_y + 1) * size(slow_.reach_x + 1);
        const auto add = [&](std::size_t, std::size_t c, std::size_t lines, Work& block, Work&) {
            block.take_columns(along.data() + c, lines, slow_kept);
            block.transform(false);
            for (std::size_t l = 0; l < lines; ++l) {
                const std::size_t h = std::min(c + l, slow_kept - (c + l));
                const int most = slow_.limits[h];
                for (int k = -most; k <= most; ++k) {
                    const std::size_t row = size(k < 0 ? k + 2 * slow_.reach_y + 1 : k);
                    slow[row * slow_kept + c + l] +=
                        factors[size(std::abs(k)) * size(slow_.reach_x + 1) + h] *
                        Work::get(block.point(size(k < 0 ? k + ny_ : k)) + l);
                }
            }
        };
        each_block(lines_y_, 1, slow_kept, control, add);
    }
    // the atoms of each element in the rest
    std::vector<std::vector<Complex>> atoms(size(elements_));
    std::vector<int> present;
    for (int e = 0; e < elements_; ++e) {
        if (along_x(first, parts, elements_ + e, rest_, fine_x_, grid, atoms[size(e)], control)) {
            present.push_back(e);
        }
    }
    // the potential, back along y
    std::vector<Complex> potential(fine_ny * fine_kept);
    const auto weigh = [&](std::size_t, std::size_t c, std::size_t lines, Work& block, Work& sum) {
        sum.zero();
        for (std::size_t l = 0; l < lines; ++l) {
            const std::size_t h = std::min(c + l, fine_kept - (c + l));
            if (h > size(slow_.reach_x)) continue;
            const std::size_t column = c + l == h ? h : slow_kept - h;
            for (int k = -slow_.limits[h]; k <= slow_.limits[h]; ++k) {
                const std::size_t row = size(k < 0 ? k + 2 * slow_.reach_y + 1 : k);
                Work::put(sum.point(size(k < 0 ? k + 2 * ny_ : k)) + l,
                          slow[row * slow_kept + column]);
            }
        }
        for (const int e : present) {
            block.take_columns(atoms[size(e)].data() + c, lines, fine_kept);
            block.transform(false);
            const Real* factors =
                rest_.factors.data() + size(e) * size(rest_.reach_y + 1) * size(fine_reach_x + 1);
            for (std::size_t l = 0; l < lines; ++l) {
                const std::size_t h = std::min(c + l, fine_kept - (c + l));
                const int most = rest_.limits[h];
                for (int k = -most; k <= most; ++k) {
                    const Real f = factors[size(std::abs(k)) * size(fine_reach_x + 1) + h];
                    const Real* from = block.point(size(k < 0 ? k + 2 * ny_ : k)) + l;
                    Real* to = sum.point(size(k < 0 ? k + 2 * ny_ : k)) + l;
                    to[0] += f * from[0];
                    to[W] += f * from[W];
                }
            }
        }
        sum.transform(true);
        sum.give_columns(potential.data() + c, lines, fine_kept);
    };
    each_block(fine_y_, 1, fine_kept, control, weigh);
    // exp(i phase) of each plane, transformed along x
    std::vector<Complex> phases[2];
    for (int p = 0; p < parts; ++p) phases[p].resize(fine_ny * kept);
    const auto turn = [&](std::size_t, std::size_t y, std::size_t lines, Work& block, Work& both) {
        both.take_rows(potential.data() + y * fine_kept, lines, fine_kept, fine_reach_x);
        both.transform(true);
        for (int p = 0; p < parts; ++p) {
            for (std::size_t x = 0; x < fine_nx; ++x) {
                const Real* phase = both.point(x) + size(p) * W;
                Real* to = block.point(x);
                for (std::size_t l = 0; l < W; ++l) {
                    to[l] = std::cos(phase[l]);
                    to[W + l] = std::sin(phase[l]);
                }
            }
            block.transform(false);
            block.give_rows(phases[p].data() + y * kept, lines, kept, reach_x_);
        }
    };
    each_block(fine_x_, 1, fine_ny, control, turn);
    // only the waves within the reach, back to the points of the waves
    const Real scale = static_cast<Real>(0.25 / (static_cast<double>(nx_) * ny_));
    for (int p = 0; p < parts; ++p) {
        std::vector<Complex>& phase = phases[p];
        std::vector<Complex> within(ny * kept);
        const auto cut = [&](std::size_t, std::size_t c, std::size_t lines, Work& block, Work&) {
            Work in(lines_y_);
            in.zero();
            block.take_columns(phase.data() + c, lines, kept);
            block.transform(false);
            for (std::size_t l = 0; l < lines; ++l) {
                const int most = limits_[std::min(c + l, kept - (c + l))];
                for (int k = -most; k <= most; ++k) {
                    const Real* from = block.point(size(k < 0 ? k + 2 * ny_ : k)) + l;
                    Work::put(in.point(size(k < 0 ? k + ny_ : k)) + l, scale * Work::get(from));
                }
            }
            in.transform(true);
            in.give_columns(within.data() + c, lines, kept);
        };
        each_block(fine_y_, 1, kept, control, cut);
        Complex* result = out + size(p) * nx * ny;
        const auto back = [&](std::size_t, std::size_t y, std::size_t lines, Work& block, Work&) {
            block.take_rows(within.data() + y * kept, lines, kept, reach_x_);
            block.transform(true);
            for (std::size_t l = 0; l < lines; ++l) {
                Complex* to = result + (y + l) * nx;
                for (std::size_t x = 0; x < nx; ++x) to[x] = Work::get(block.point(x) + l);
            }
        };
        each_block(lines_x_, 1, ny, control, back);
    }
}

template <class Real>
void Multislice<Real>::load(int first, int count, const Control& control) {
    if (first < 0 || count < 0 || first + count > planes_) {
        throw std::invalid_argument("multislice: no such planes");
    }
    const std::size_t plane = size(nx_) * size(ny_);
    loaded_ = 0;
    transmissions_.resize(size(count) * plane);
    for (int p = 0; p < count; p += 2) {
        const int parts = std::min(2, count - p);
        if (empty(first + p) && empty(first + p + parts - 1)) continue;
        transmission(first + p, parts, transmissions_.data() + size(p) * plane, control);
    }
    first_ = first;
    loaded_ = count;
}

// The spectra, one of each wave, or the same times along_x and along_y, (count x
// columns) and (count x rows), back along y.
template <class Real>
void Multislice<Real>::enter(std::int64_t count, const Complex* spectra, const Complex* along_x,
                             const Complex* along_y) {
    const std::size_t ny = size(wave_ny_), kept = columns(), all = rows();
    waves_.resize(size(count) * ny * kept);
    const auto back = [&](std::size_t wave, std::size_t c, std::size_t lines, Block<Real>& block,
                          Block<Real>&) {
        block.zero();
        const Complex* spectrum = along_x ? spectra : spectra + wave * all * kept;
        for (std::size_t r = 0; r < all; ++r) {
            const Complex* from = spectrum + r * kept + c;
            const int k = static_cast<int>(std::min(r, all - r));
            Real* to = block.point(place(r, wave_reach_y_, wave_ny_));
            for (std::size_t l = 0; l < lines; ++l) {
                if (k > limit(c + l) || from[l] == Complex(0)) continue;
                block.put(to + l, along_x ? from[l] * (along_x[wave * kept + c + l] *
                                                       along_y[wave * all + r])
                                          : from[l]);
            }
        }
        block.transform(true);
        block.give_columns(waves_.data() + wave * ny * kept + c, lines, kept);
    };
    each_block(wave_y_, count, kept, {}, back);
    count_ = count;
}

template <class Real>
void Multislice<Real>::start(std::int64_t count, const Complex* spectra) {
    corners_.assign(size(2 * count), 0);
    enter(count, spectra, nullptr, nullptr);
}

template <class Real>
void Multislice<Real>::probes(std::int64_t count, const Complex* spectrum, const double* places,
                              const std::int32_t* corners) {
    corners_.assign(corners, corners + 2 * count);
    std::vector<Complex> along[2];
    for (int axis = 0; axis < 2; ++axis) {
        const int reach = axis == 0 ? wave_reach_x_ : wave_reach_y_;
        const int n = axis == 0 ? wave_nx_ : wave_ny_;
        for (std::int64_t w = 0; w < count; ++w) {
            for (int c = 0; c <= 2 * reach; ++c) {
                const int k = c <= reach ? c : c - 2 * reach - 1;
                along[axis].push_back(
                    Complex(std::polar(1.0, -2.0 * kPi * k * places[2 * w + axis] / n)));
            }
        }
    }
    enter(count, spectrum, along[0].data(), along[1].data());
}

template <class Real>
void Multislice<Real>::propagate(int first, int count, const Control& control) {
    constexpr std::size_t W = Block<Real>::W;
    if (first < first_ || count < 0 || first + count > first_ + loaded_) {
        throw std::invalid_argument("multislice: the planes are not loaded");
    }
    const std::size_t nx = size(wave_nx_), ny = size(wave_ny_), kept = columns();
    const std::size_t wide = size(nx_), high = size(ny_);
    const Real over_nx = static_cast<Real>(1.0 / wave_nx_);
    for (int p = first; p < first + count; ++p) {
        const Complex* transmission = transmissions_.data() + size(p - first_) * wide * high;
        const auto through = [&](std::size_t wave, std::size_t y, std::size_t lines,
                                 Block<Real>& block, Block<Real>&) {
            Complex* at = waves_.data() + (wave * ny + y) * kept;
            const std::size_t left = size(corners_[2 * wave]), low = size(corners_[2 * wave + 1]);
            block.take_rows(at, lines, kept, wave_reach_x_);
            block.transform(true);
            for (std::size_t x = 0, column = left; x < nx; ++x) {
                Real* value = block.point(x);
                for (std::size_t l = 0; l < lines; ++l) {
                    const std::size_t row = low + y + l;
                    const Complex t = transmission[(row < high ? row : row - high) * wide + column];
                    const Real re = value[l], im = value[W + l];
                    value[l] = over_nx * (re * t.real() - im * t.imag());
                    value[W + l] = over_nx * (re * t.imag() + im * t.real());
                }
                if (++column == wide) column = 0;
            }
            block.transform(false);
            block.give_rows(at, lines, kept, wave_reach_x_);
        };
        const bool last = p + 1 == planes_;  // with nowhere to go on to
        const auto onward = [&](std::size_t wave, std::size_t c, std::size_t lines,
                                Block<Real>& block, Block<Real>& turned) {
            Complex* at = waves_.data() + wave * ny * kept + c;
            block.take_columns(at, lines, kept);
            block.transform(false);
            turned.zero();
            for (std::size_t l = 0; l < lines; ++l) {
                const int most = limit(c + l);
                for (int k = -most; k <= most; ++k) {
                    const std::size_t row = size(k < 0 ? k + 2 * wave_reach_y_ + 1 : k);
                    const Complex f = last ? Complex(static_cast<Real>(1.0 / wave_ny_))
                                           : propagator_[row * kept + c + l];
                    const Real fr = f.real(), fi = f.imag();
                    const Real* from = block.point(size(k < 0 ? k + wave_ny_ : k)) + l;
                    Real* to = turned.point(size(k < 0 ? k + wave_ny_ : k)) + l;
                    to[0] = from[0] * fr - from[W] * fi;
                    to[W] = from[0] * fi + from[W] * fr;
                }
            }
            turned.transform(true);
            turned.give_columns(at, lines, kept);
        };
        const std::int64_t done = 2 * static_cast<std::int64_t>(p - first);
        if (!empty(p)) each_block(wave_x_, count_, ny, stage(control, done, 2 * count), through);
        each_block(wave_y_, count_, kept, stage(control, done + 1, 2 * count), onward);
    }
}

template <class Real>
void Multislice<Real>::spectra(Complex* out, const Control& control) const {
    const std::size_t ny = size(wave_ny_), kept = columns(), all = rows();
    const Real scale = static_cast<Real>(1.0 / wave_ny_);
    const auto forward = [&](std::size_t wave, std::size_t c, std::size_t lines, Block<Real>& block,
                             Block<Real>&) {
        block.take_columns(waves_.data() + wave * ny * kept + c, lines, kept);
        block.transform(false);
        for (std::size_t r = 0; r < all; ++r) {
            const Real* from = block.point(place(r, wave_reach_y_, wave_ny_));
            Complex* to = out + (wave * all + r) * kept + c;
            const int k = static_cast<int>(std::min(r, all - r));
            for (std::size_t l = 0; l < lines; ++l) {
                to[l] = k <= limit(c + l) ? scale * block.get(from + l) : Complex(0);
            }
        }
    };
    each_block(wave_y_, count_, kept, control, forward);
}

template <class Real>
void Multislice<Real>::detect(std::int64_t detectors, const double* weights, double* out,
                              const Control& control) const {
    const std::size_t waves = rows() * columns();
    std::vector<Complex> all(size(count_) * waves);
    spectra(all.data(), control);
    parallel_for(count_ * detectors, 1, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) {
            const Complex* wave = all.data() + size(i / detectors) * waves;
            const double* weight = weights + size(i % detectors) * waves;
            double sum = 0.0;
            for (std::size_t k = 0; k < waves; ++k) {
                sum += weight[k] * std::norm(std::complex<double>(wave[k]));
            }
            out[i] = sum;
        }
    });
}

template <class Real>
void Multislice<Real>::hold(std::int64_t beams, std::int64_t stops) {
    disc_.clear();
    for (std::size_t r = 0; r < rows(); ++r) {
        for (std::size_t c = 0; c < columns(); ++c) {
            if (static_cast<int>(std::min(r, rows() - r)) <= limit(c)) {
                disc_.push_back(static_cast<std::int64_t>(r * columns() + c));
            }
        }
    }
    beams_ = beams;
    stops_ = stops;
    matrix_.resize(size(beams * stops) * disc_.size());
}

template <class Real>
void Multislice<Real>::keep(std::int64_t stop, std::int64_t first, const Control& control) {
    if (stop < 0 || stop >= stops_ || first < 0 || first + count_ > beams_) {
        throw std::invalid_argument("multislice: no room for these beams");
    }
    const std::size_t waves = rows() * columns();
    std::vector<Complex> all(size(count_) * waves);
    spectra(all.data(), control);
    parallel_for(count_, 1, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) {
            const Complex* from = all.data() + size(i) * waves;
            Complex* to = matrix_.data() + size(stop * beams_ + first + i) * disc_.size();
            for (std::size_t k = 0; k < disc_.size(); ++k) to[k] = from[disc_[k]];
        }
    });
}

template <class Real>
void Multislice<Real>::combine(std::int64_t stop, const BeamSum& sum, double* signals,
                               float* patterns, const Control& control) const {
    if (stop < 0 || stop >= stops_ || sum.beams != beams_) {
        throw std::invalid_argument("multislice: these beams were not kept");
    }
    // so many waves at a time, side by side, their real and imaginary parts apart
    constexpr std::size_t kSide = 512;
    const std::size_t nx = size(sum.nx), ny = size(sum.ny);
    const std::size_t mx = size(sum.waves_x), my = size(sum.waves_y);
    const std::size_t waves = disc_.size(), detectors = size(sum.detectors);
    const Complex* matrix = matrix_.data() + size(stop * beams_) * waves;
    std::fill(signals, signals + nx * ny * detectors, 0.0);
    std::vector<std::vector<std::int64_t>> of_row(my);
    for (std::int64_t b = 0; b < beams_; ++b) of_row[size(sum.rows[b])].push_back(b);
    const auto add = [](Real* to, const Real* re, const Real* im, std::complex<double> f,
                        std::size_t n) {
        const Real fr = static_cast<Real>(f.real()), fi = static_cast<Real>(f.imag());
        for (std::size_t k = 0; k < n; ++k) {
            to[k] += re[k] * fr - im[k] * fi;
            to[kSide + k] += re[k] * fi + im[k] * fr;
        }
    };
    std::vector<Real> half(my * nx * 2 * kSide);  // summed along x, (my x nx x 2 x kSide)
    for (std::size_t first = 0; first < waves; first += kSide) {
        const std::size_t n = std::min(kSide, waves - first);
        const Control silent{control.cancel, {}};
        std::fill(half.begin(), half.end(), Real(0));
        parallel_for(
            sum.waves_y, 1,
            [&](std::int64_t begin, std::int64_t end) {
                std::vector<Real> beam(2 * kSide);
                for (std::int64_t row = begin; row < end; ++row) {
                    for (const std::int64_t b : of_row[size(row)]) {
                        const Complex* from = matrix + size(b) * waves + first;
                        for (std::size_t k = 0; k < n; ++k) {
                            beam[k] = from[k].real();
                            beam[kSide + k] = from[k].imag();
                        }
                        for (std::size_t x = 0; x < nx; ++x) {
                            add(half.data() + (size(row) * nx + x) * 2 * kSide, beam.data(),
                                beam.data() + kSide,
                                sum.amplitudes[b] * sum.along_x[x * mx + size(sum.columns[b])], n);
                        }
                    }
                }
            },
            silent);
        parallel_for(
            static_cast<std::int64_t>(nx * ny), 8,
            [&](std::int64_t begin, std::int64_t end) {
                std::vector<Real> wave(2 * kSide);
                std::vector<double> square(kSide);
                for (std::size_t i = size(begin); i < size(end); ++i) {
                    const std::size_t y = i / nx, x = i % nx;
                    std::fill(wave.begin(), wave.end(), Real(0));
                    for (std::size_t row = 0; row < my; ++row) {
                        const Real* from = half.data() + (row * nx + x) * 2 * kSide;
                        add(wave.data(), from, from + kSide, sum.along_y[y * my + row], n);
                    }
                    for (std::size_t k = 0; k < n; ++k) {
                        const double re = wave[k], im = wave[kSide + k];
                        square[k] = re * re + im * im;
                    }
                    for (std::size_t k = 0; k < n && patterns != nullptr; ++k) {
                        const std::int32_t place = sum.places[disc_[first + k]];
                        if (place >= 0) {
                            patterns[size(place) * nx * ny + i] = static_cast<float>(square[k]);
                        }
                    }
                    for (std::size_t d = 0; d < detectors; ++d) {
                        const double* weight = sum.weights + d * rows() * columns();
                        double part = 0.0;
                        for (std::size_t k = 0; k < n; ++k) {
                            part += weight[disc_[first + k]] * square[k];
                        }
                        signals[i * detectors + d] += part;
                    }
                }
            },
            silent);
    }
}

double lens_phase(const LensSample& lens, double defocus, double kx, double ky) {
    // C (λk)^(n + 1) cos(m (φ - φ_nm)) / (n + 1), by powers of w = λ (kx + i ky)
    const std::complex<double> w(lens.wavelength * kx, lens.wavelength * ky);
    const double w2 = std::norm(w);
    double sum = 0.5 * defocus * w2;
    for (std::int64_t t = 0; t < lens.terms; ++t) {
        const double* a = lens.aberrations + 4 * t;
        const int n = static_cast<int>(a[0]), m = static_cast<int>(a[1]);
        std::complex<double> power(std::cos(m * a[3]), -std::sin(m * a[3]));
        for (int i = 0; i < m; ++i) power *= w;
        double term = a[2] / (n + 1) * power.real();
        for (int i = 0; i < (n + 1 - m) / 2; ++i) term *= w2;
        sum += term;
    }
    return 2.0 * kPi / lens.wavelength * sum;
}

void lens_image(int nx, int ny, int reach_x, int reach_y, const std::complex<double>* spectrum,
                const LensSample& lens, double* image, const Control& control) {
    constexpr std::size_t W = Block<double>::W;
    using Work = Block<double>;
    const Lines<double> lines_x(nx), lines_y(ny);
    const std::size_t width = size(nx), height = size(ny);
    const std::size_t kept = size(2 * reach_x + 1), rows = size(2 * reach_y + 1);
    const auto wave = [](std::size_t c, int reach) {
        const int h = static_cast<int>(c);
        return static_cast<double>(h <= reach ? h : h - (2 * reach + 1));
    };
    std::vector<std::complex<double>> mixed(height * kept);
    std::fill(image, image + width * height, 0.0);
    for (std::int64_t s = 0; s < lens.points; ++s) {
        const double* at = lens.illumination + 4 * s;
        const auto pass = [&](std::size_t, std::size_t c, std::size_t lines, Work& block, Work&) {
            block.zero();
            for (std::size_t r = 0; r < rows; ++r) {
                const double ky = wave(r, reach_y) / lens.ly + at[3];
                double* to = block.point(place(r, reach_y, ny));
                for (std::size_t l = 0; l < lines; ++l) {
                    const std::complex<double> value = spectrum[r * kept + c + l];
                    const double kx = wave(c + l, reach_x) / lens.lx + at[2];
                    if (value == 0.0 || std::sqrt(kx * kx + ky * ky) > lens.aperture) continue;
                    const double phase = lens_phase(lens, at[1], kx, ky);
                    const std::complex<double> turn(std::cos(phase), -std::sin(phase));
                    Work::put(to + l, value * turn);
                }
            }
            block.transform(true);
            block.give_columns(mixed.data() + c, lines, kept);
        };
        each_block(lines_y, 1, kept, stage(control, 2 * s, 2 * lens.points), pass);
        const auto add = [&](std::size_t, std::size_t y, std::size_t lines, Work& block, Work&) {
            block.take_rows(mixed.data() + y * kept, lines, kept, reach_x);
            block.transform(true);
            for (std::size_t x = 0; x < width; ++x) {
                const double* from = block.point(x);
                for (std::size_t l = 0; l < lines; ++l) {
                    const double re = from[l], im = from[W + l];
                    image[(y + l) * width + x] += at[0] * (re * re + im * im);
                }
            }
        };
        each_block(lines_x, 1, height, stage(control, 2 * s + 1, 2 * lens.points), add);
    }
}

template class Multislice<float>;
template class Multislice<double>;

}  // namespace mdapy::analysis
