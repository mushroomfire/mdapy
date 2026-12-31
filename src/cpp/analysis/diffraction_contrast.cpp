// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "analysis/diffraction_contrast.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>

#include "analysis/line_blocks.h"

namespace mdapy::analysis {

namespace {

constexpr double kTwoPi = 6.28318530717958647692528676656;

// The wave of a row or a column of a spectrum.
inline int wave_at(std::size_t c, int reach) {
    const int h = static_cast<int>(c);
    return h <= reach ? h : h - (2 * reach + 1);
}

// The first of the points that the kernel of an atom at a place reaches.
inline double first_point(double at, int width) { return std::ceil(at - 0.5 * width); }
inline int wrapped(double point, int n) {
    const int i = static_cast<int>(point - n * std::floor(point / n));
    return i >= n ? i - n : i;
}

// Rows by stripes: a stripe has at least as many as the kernel, so that an atom
// reaches its own and the next, and their number is even: of neighbours, one of the
// two is even.
int stripes_of(int ny, int width) {
    const int most = ny / width / 2 * 2;
    return most < 2 ? 1 : most;
}

}  // namespace

AtomOrder atom_order(const BeamSample& s, int stripes, const Control& control) {
    if (s.atoms > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument("diffraction contrast: more than 4e9 atoms");
    }
    const std::int64_t bins = static_cast<std::int64_t>(s.slabs) * stripes;
    const auto bin = [&](std::int64_t i) {
        const PlacedAtom a = placed(s, s.positions + 3 * i);
        std::int64_t stripe = 0;
        if (stripes > 1) {
            stripe = static_cast<std::int64_t>(wrapped(first_point(a.y, s.width), s.ny)) * stripes / s.ny;
        }
        return a.slab * static_cast<std::int64_t>(stripes) + stripe;
    };
    // the atoms of a chunk that come into each bin; the order does not depend on
    // the number of chunks
    const std::int64_t chunks = std::clamp<std::int64_t>(s.atoms / std::max<std::int64_t>(bins, 4096), 1, 64);
    const std::int64_t grain = std::max<std::int64_t>(1, (s.atoms + chunks - 1) / chunks);
    std::vector<std::int64_t> counts(size(chunks * bins), 0);
    const auto counted = [&](std::int64_t begin, std::int64_t end) {
        std::int64_t* mine = counts.data() + begin / grain * bins;
        for (std::int64_t i = begin; i < end; ++i) ++mine[bin(i)];
    };
    parallel_for(s.atoms, grain, counted, control);
    AtomOrder order{stripes, std::vector<std::int64_t>(size(bins + 1), 0), {}};
    std::int64_t sum = 0;
    for (std::int64_t b = 0; b < bins; ++b) {
        for (std::int64_t c = 0; c < chunks; ++c) {
            const std::int64_t here = counts[size(c * bins + b)];
            counts[size(c * bins + b)] = sum;
            sum += here;
        }
        order.offsets[size(b + 1)] = sum;
    }
    order.atoms.resize(size(s.atoms));
    const auto put = [&](std::int64_t begin, std::int64_t end) {
        std::int64_t* mine = counts.data() + begin / grain * bins;
        for (std::int64_t i = begin; i < end; ++i) {
            order.atoms[size(mine[bin(i)]++)] = static_cast<std::uint32_t>(i);
        }
    };
    parallel_for(s.atoms, grain, put, control);
    return order;
}

template <class Real>
FewBeams<Real>::FewBeams(const BeamSample& s, const Control& control)
    : sample_(s), nx_(s.nx), ny_(s.ny), reach_x_(s.reach_x), reach_y_(s.reach_y),
      field_x_(s.field_x), field_y_(s.field_y), beams_(s.beams), differences_(s.differences),
      elements_(s.elements), fields_(field_count(s)), width_(s.width), beta_(s.beta),
      limits_(s.limits, s.limits + s.reach_x + 1),
      field_limits_(s.field_limits, s.field_limits + s.field_x + 1),
      steps_(s.steps, s.steps + 2 * static_cast<std::ptrdiff_t>(s.differences)),
      pairs_(s.pairs, s.pairs + static_cast<std::ptrdiff_t>(s.beams) * s.beams),
      shares_(s.shares, s.shares + s.beams), order_(atom_order(s, stripes_of(s.ny, s.width), control)),
      lines_x_(s.nx), lines_y_(s.ny) {
    const std::size_t high = size(2 * field_y_ + 1), wide = size(2 * field_x_ + 1);
    factors_.resize(size(fields_) * size(elements_) * high * wide);
    parallel_for(static_cast<std::int64_t>(size(fields_) * size(elements_) * high), 16,
                 [&](std::int64_t begin, std::int64_t end) {
                     for (std::size_t r = size(begin); r < size(end); ++r) {
                         const int k = wave_at(r % high, field_y_);
                         const int kind = static_cast<int>(r / high);
                         for (std::size_t c = 0; c < wide; ++c) {
                             double re, im;
                             field_factor(s, kind / elements_, kind % elements_, wave_at(c, field_x_), k, re, im);
                             factors_[r * wide + c] = Complex(static_cast<Real>(re), static_cast<Real>(im));
                         }
                     }
                 });
    halves_.resize(beams() * rows() * columns());
    parallel_for(static_cast<std::int64_t>(beams() * rows()), 16, [&](std::int64_t begin, std::int64_t end) {
        for (std::size_t r = size(begin); r < size(end); ++r) {
            const int k = wave_at(r % rows(), reach_y_), b = static_cast<int>(r / rows());
            for (std::size_t c = 0; c < columns(); ++c) {
                const int h = wave_at(c, reach_x_);
                if (std::abs(k) > limits_[size(std::abs(h))]) continue;
                halves_[r * columns() + c] = Complex(std::polar(1.0, half_slab_phase(s, b, h, k)));
            }
        }
    });
    // what is needed only here
    sample_.limits = sample_.field_limits = sample_.waves = sample_.steps = sample_.pairs = nullptr;
    sample_.unspread_x = sample_.unspread_y = sample_.shares = sample_.along = nullptr;
    sample_.phases = sample_.absorption = nullptr;
    const std::size_t points = size(nx_) * size(ny_), kept = size(ny_) * columns();
    grid_.resize(size(elements_) * size(differences_) * points);
    atoms_.resize(size(elements_) * size(differences_) * size(ny_) * wide);
    half_.resize(size(fields_) * size(ny_) * wide);
    constexpr std::size_t W = Block<Real>::W;
    const std::size_t blocks = (size(ny_) + W - 1) / W;
    field_.resize(size(fields_) * blocks * lines_x_.block());
    bounds_.resize(size(fields_) * blocks);
    mixed_.resize(beams() * kept);
    start();
}

template <class Real>
void FewBeams<Real>::start() {
    psi_.assign(beams() * rows() * columns(), Complex(0));
    psi_[0] = Complex(1);
}

// The atoms begin, ..., end - 1 of the order, each times the wave of each
// difference at its place, spread over the points of the grid of its element.
template <class Real>
void FewBeams<Real>::spread(std::int64_t begin, std::int64_t end) {
    const std::size_t width = size(width_), nx = size(nx_), points = nx * size(ny_);
    std::vector<double> fx(width), fy(width);
    std::vector<std::size_t> ix(width);
    const double half = 0.5 * width_;
    const auto shape = [&](double at, double first, std::vector<double>& f) {
        for (std::size_t i = 0; i < width; ++i) {
            const double z = (first + static_cast<double>(i) - at) / half;
            f[i] = std::exp(beta_ * (std::sqrt(std::max(0.0, 1.0 - z * z)) - 1.0));
        }
    };
    for (std::int64_t n = begin; n < end; ++n) {
        const std::size_t atom = order_.atoms[size(n)];
        const PlacedAtom a = placed(sample_, sample_.positions + 3 * atom);
        const double first_x = first_point(a.x, width_), first_y = first_point(a.y, width_);
        shape(a.x, first_x, fx);
        shape(a.y, first_y, fy);
        std::size_t x = size(wrapped(first_x, nx_));
        for (std::size_t i = 0; i < width; ++i) {
            ix[i] = x;
            x = x + 1 == nx ? 0 : x + 1;
        }
        Complex* grid = grid_.data() + size(sample_.kinds[atom]) * size(differences_) * points;
        for (int d = 0; d < differences_; ++d, grid += points) {
            const double turns = steps_[size(2 * d)] * (a.x / nx_) + steps_[size(2 * d + 1)] * (a.y / ny_);
            const double angle = -kTwoPi * (turns - std::floor(turns));
            const double re = std::cos(angle), im = std::sin(angle);
            std::size_t y = size(wrapped(first_y, ny_));
            for (std::size_t j = 0; j < width; ++j) {
                Real* line = reinterpret_cast<Real*>(grid + y * nx);
                for (std::size_t i = 0; i < width; ++i) {
                    const double f = fy[j] * fx[i];
                    line[2 * ix[i]] += static_cast<Real>(f * re);
                    line[2 * ix[i] + 1] += static_cast<Real>(f * im);
                }
                y = y + 1 == size(ny_) ? 0 : y + 1;
            }
        }
    }
}

// M of a slab at the points, a field after the other.
template <class Real>
void FewBeams<Real>::make_fields(int slab, const Control& control) {
    using Work = Block<Real>;
    constexpr std::size_t W = Work::W;
    const std::size_t nx = size(nx_), ny = size(ny_), points = nx * ny;
    const std::size_t wide = size(2 * field_x_ + 1), high = size(2 * field_y_ + 1);
    const std::size_t arrays = size(elements_) * size(differences_);
    parallel_for(static_cast<std::int64_t>(arrays * ny), 16, [&](std::int64_t begin, std::int64_t end) {
        std::fill(grid_.begin() + begin * nx_, grid_.begin() + end * nx_, Complex(0));
    });
    // every second stripe at a time, for an atom reaches into the next one
    const int stripes = order_.stripes;
    const std::int64_t* offsets = order_.offsets.data() + static_cast<std::ptrdiff_t>(slab) * stripes;
    for (int side = 0; side < std::min(2, stripes); ++side) {
        parallel_for(
            (stripes + 1) / 2, 1,
            [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t i = begin; i < end; ++i) spread(offsets[2 * i + side], offsets[2 * i + side + 1]);
            },
            control);
    }
    const auto forward = [&](std::size_t array, std::size_t y, std::size_t lines, Work& block, Work&) {
        if (lines < W) block.zero();
        const Complex* from = grid_.data() + array * points + y * nx;
        for (std::size_t x = 0; x < nx; ++x) {
            for (std::size_t l = 0; l < lines; ++l) Work::put(block.point(x) + l, from[l * nx + x]);
        }
        block.transform(false);
        block.give_rows(atoms_.data() + (array * ny + y) * wide, lines, wide, field_x_);
    };
    each_block(lines_x_, static_cast<std::int64_t>(arrays), ny, control, forward);
    // along y, times the factors, summed over the elements, and back
    const auto weigh = [&](std::size_t d, std::size_t c, std::size_t lines, Work& block, Work& sum) {
        Work opposite(lines_y_);
        const std::size_t other = d == 0 ? 0 : size(differences_) + d - 1;
        const bool two = d > 0 && fields_ > differences_;
        sum.zero();
        if (two) opposite.zero();
        for (std::size_t e = 0; e < size(elements_); ++e) {
            block.take_columns(atoms_.data() + (e * size(differences_) + d) * ny * wide + c, lines, wide);
            block.transform(false);
            const auto add = [&](std::size_t field, Work& to) {
                const Complex* factor = factors_.data() + (field * size(elements_) + e) * high * wide + c;
                for (std::size_t r = 0; r < high; ++r) {
                    const std::size_t j = place(r, field_y_, ny_);
                    const Real* from = block.point(j);
                    Real* sums = to.point(j);
                    for (std::size_t l = 0; l < lines; ++l) {
                        const Complex f = factor[r * wide + l];
                        sums[l] += f.real() * from[l] - f.imag() * from[W + l];
                        sums[W + l] += f.real() * from[W + l] + f.imag() * from[l];
                    }
                }
            };
            add(d, sum);
            if (two) add(other, opposite);
        }
        sum.transform(true);
        sum.give_columns(half_.data() + d * ny * wide + c, lines, wide);
        if (two) {
            opposite.transform(true);
            opposite.give_columns(half_.data() + other * ny * wide + c, lines, wide);
        }
    };
    each_block(lines_y_, differences_, wide, control, weigh);
    const std::size_t blocks = (ny + W - 1) / W, room = lines_x_.block();
    const auto back = [&](std::size_t f, std::size_t y, std::size_t lines, Work& block, Work&) {
        block.take_rows(half_.data() + (f * ny + y) * wide, lines, wide, field_x_);
        block.transform(true);
        const Real* from = block.point(0);
        Real* to = field_.data() + (f * blocks + y / W) * room;
        Real most = 0;
        for (std::size_t i = 0; i < room; i += 2 * W) {
            for (std::size_t l = 0; l < W; ++l) {
                to[i + l] = from[i + l];
                to[i + W + l] = from[i + W + l];
                most = std::max(most, std::abs(from[i + l]) + std::abs(from[i + W + l]));
            }
        }
        bounds_[f * blocks + y / W] = most;
    };
    each_block(lines_x_, fields_, ny, control, back);
}

// The waves of mixed_, still transformed along y alone, at the points; first: times
// i M; otherwise, these being i M psi cut to the discs, the sum of the higher terms
// of the exponential, times (i M)^(k - 1) / k!; and back along x.
template <class Real>
void FewBeams<Real>::multiply(bool first, const Control& control) {
    using Work = Block<Real>;
    constexpr std::size_t W = Work::W;
    const std::size_t ny = size(ny_), kept = columns(), count = beams(), room = lines_x_.block();
    const std::size_t blocks = (ny + W - 1) / W;
    const auto body = [&](std::int64_t begin, std::int64_t end) {
        std::deque<Work> in, out;
        for (std::size_t b = 0; b < count; ++b) {
            in.emplace_back(lines_x_);
            out.emplace_back(lines_x_);
        }
        std::vector<Real> sums(first ? 0 : count * room);
        // out = i M in / over
        const auto product = [&](std::size_t block, Real over) {
            for (std::size_t a = 0; a < count; ++a) {
                Real* to = out[a].point(0);
                std::fill(to, to + room, Real(0));
                for (std::size_t b = 0; b < count; ++b) {
                    const int pair = pairs_[a * count + b];
                    int f = std::abs(pair) - 1;
                    const Real sign = pair < 0 ? Real(-1) : Real(1);
                    if (pair < -1 && fields_ > differences_) f += differences_ - 1;
                    const Real share = shares_[a] * shares_[b] / over;
                    const Real* m = field_.data() + (size(f) * blocks + block) * room;
                    const Real* from = in[b].point(0);
                    for (std::size_t i = 0; i < room; i += 2 * W) {
                        for (std::size_t l = 0; l < W; ++l) {
                            const Real re = share * m[i + l], im = share * sign * m[i + W + l];
                            to[i + l] -= re * from[i + W + l] + im * from[i + l];
                            to[i + W + l] += re * from[i + l] - im * from[i + W + l];
                        }
                    }
                }
            }
        };
        for (std::int64_t n = begin; n < end; ++n) {
            const std::size_t block = size(n), y = block * W, lines = std::min(W, ny - y);
            for (std::size_t b = 0; b < count; ++b) {
                in[b].take_rows(mixed_.data() + (b * ny + y) * kept, lines, kept, reach_x_);
                in[b].transform(true);
            }
            if (first) {
                product(block, Real(1));
            } else {
                // the most that M makes of waves of size 1
                double most = 0.0;
                for (std::size_t a = 0; a < count; ++a) {
                    double sum = 0.0;
                    for (std::size_t b = 0; b < count; ++b) {
                        const int f = std::abs(pairs_[a * count + b]) - 1;
                        double m = bounds_[size(f) * blocks + block];
                        if (f > 0 && fields_ > differences_) {
                            m = std::max<double>(m, bounds_[size(f + differences_ - 1) * blocks + block]);
                        }
                        sum += m * shares_[a] * shares_[b];
                    }
                    most = std::max(most, sum);
                }
                std::fill(sums.begin(), sums.end(), Real(0));
                double left = most;
                for (int k = 2; left > 0.1 * std::numeric_limits<Real>::epsilon(); ++k) {
                    left *= most / k;
                    product(block, static_cast<Real>(k));
                    for (std::size_t b = 0; b < count; ++b) {
                        const Real* term = out[b].point(0);
                        for (std::size_t i = 0; i < room; ++i) sums[b * room + i] += term[i];
                    }
                    in.swap(out);
                }
                for (std::size_t b = 0; b < count; ++b) {
                    std::copy_n(sums.data() + b * room, room, out[b].point(0));
                }
            }
            for (std::size_t b = 0; b < count; ++b) {
                out[b].transform(false);
                out[b].give_rows(mixed_.data() + (b * ny + y) * kept, lines, kept, reach_x_);
            }
        }
    };
    parallel_for(static_cast<std::int64_t>(blocks), 1, body, control);
}

// The spectra of mixed_ added to those of the beams, cut to the discs; on leaves
// what was added in mixed_, back along y.
template <class Real>
void FewBeams<Real>::to_waves(bool on, const Control& control) {
    using Work = Block<Real>;
    constexpr std::size_t W = Work::W;
    const std::size_t kept = columns(), ny = size(ny_);
    const Real over = static_cast<Real>(1.0 / (static_cast<double>(nx_) * ny_));
    const auto add = [&](std::size_t b, std::size_t c, std::size_t lines, Work& block, Work& cut) {
        block.take_columns(mixed_.data() + b * ny * kept + c, lines, kept);
        block.transform(false);
        if (on) cut.zero();
        Complex* to = psi_.data() + b * rows() * kept + c;
        for (std::size_t r = 0; r < rows(); ++r) {
            const std::size_t j = place(r, reach_y_, ny_);
            const Real* from = block.point(j);
            for (std::size_t l = 0; l < lines; ++l) {
                if (std::abs(wave_at(r, reach_y_)) > limits_[size(std::abs(wave_at(c + l, reach_x_)))]) continue;
                const Complex value(over * from[l], over * from[W + l]);
                to[r * kept + l] += value;
                if (on) Work::put(cut.point(j) + l, value);
            }
        }
        if (on) {
            cut.transform(true);
            cut.give_columns(mixed_.data() + b * ny * kept + c, lines, kept);
        }
    };
    each_block(lines_y_, beams_, kept, control, add);
}

template <class Real>
void FewBeams<Real>::advance(int first, int count, const Control& control) {
    if (first < 0 || count < 0 || first + count > sample_.slabs) {
        throw std::invalid_argument("diffraction contrast: no such slabs");
    }
    using Work = Block<Real>;
    const std::size_t kept = columns(), ny = size(ny_);
    const auto onward = [&]() {
        for (std::size_t i = 0; i < psi_.size(); ++i) psi_[i] *= halves_[i];
    };
    const auto enter = [&](std::size_t b, std::size_t c, std::size_t lines, Work& block, Work&) {
        block.zero();
        const Complex* from = psi_.data() + b * rows() * kept + c;
        for (std::size_t r = 0; r < rows(); ++r) {
            Real* to = block.point(place(r, reach_y_, ny_));
            for (std::size_t l = 0; l < lines; ++l) Work::put(to + l, from[r * kept + l]);
        }
        block.transform(true);
        block.give_columns(mixed_.data() + b * ny * kept + c, lines, kept);
    };
    for (int slab = first; slab < first + count; ++slab) {
        onward();
        const std::int64_t* offsets = order_.offsets.data() + static_cast<std::ptrdiff_t>(slab) * order_.stripes;
        if (offsets[order_.stripes] > offsets[0]) {
            make_fields(slab, control);
            each_block(lines_y_, beams_, kept, control, enter);
            multiply(true, control);
            to_waves(true, control);
            multiply(false, control);
            to_waves(false, control);
        }
        onward();
    }
}

template <class Real>
void FewBeams<Real>::spectra(Complex* out) const {
    std::copy(psi_.begin(), psi_.end(), out);
}

template class FewBeams<float>;
template class FewBeams<double>;

}  // namespace mdapy::analysis
