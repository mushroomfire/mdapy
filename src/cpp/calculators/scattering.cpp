// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "calculators/scattering.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace mdapy::calculators {

namespace {

// Cells across the cutoff: smaller cells hold fewer atoms beyond it.
constexpr double kCellsPerCutoff = 3.0;

// The sums of whole numbers stay below 2^62, and no term is finer than 2^-44
// of its unit: a double has no more digits to give.
constexpr int kSumBits = 62;
constexpr int kFinestBits = 44;

// The sums of each thread: a part of a parallel region takes one that no
// other part holds and gives it back, so there are as many as threads.
class Sums {
public:
    explicit Sums(std::size_t size) : size_(size) {}

    template <class Body>
    void with(const Body& body) {
        std::unique_ptr<std::vector<std::int64_t>> own;
        {
            const std::scoped_lock lock(mutex_);
            if (!spare_.empty()) {
                own = std::move(spare_.back());
                spare_.pop_back();
            }
        }
        if (!own) own = std::make_unique<std::vector<std::int64_t>>(size_, 0);
        body(own->data());
        const std::scoped_lock lock(mutex_);
        spare_.push_back(std::move(own));
    }

    // The sums of all threads together.
    std::vector<std::int64_t> total(const Control& control) {
        std::vector<std::int64_t> out(size_, 0);
        parallel_for(
            static_cast<std::int64_t>(size_), 0,
            [&](std::int64_t begin, std::int64_t end) {
                for (const auto& part : spare_) {
                    for (std::int64_t k = begin; k < end; ++k) out[k] += (*part)[k];
                }
            },
            control);
        return out;
    }

private:
    std::size_t size_;
    std::mutex mutex_;
    std::vector<std::unique_ptr<std::vector<std::int64_t>>> spare_;
};

// The channel of each pair of species, types x types.
std::vector<std::int64_t> channel_table(int types) {
    std::vector<std::int64_t> table(static_cast<std::size_t>(types) * types);
    std::int64_t next = 0;
    for (int a = 0; a < types; ++a) {
        for (int b = a; b < types; ++b) {
            table[static_cast<std::size_t>(a) * types + b] = next;
            table[static_cast<std::size_t>(b) * types + a] = next++;
        }
    }
    return table;
}

}  // namespace

int scattering_digits(double largest, std::int64_t count) {
    int exponent = 0;  // largest < 2^exponent
    std::frexp(largest, &exponent);
    const int terms = std::bit_width(static_cast<std::uint64_t>(count));  // count < 2^terms
    return std::min(kFinestBits, kSumBits - 1 - terms) - exponent;
}

// Up to kPairs pairs of an atom with the atoms of a row of cells: their slots,
// the vectors to them and the squared lengths.
struct ScatteringPairs::Block {
    static constexpr std::int64_t kPairs = 256;
    double x[kPairs], y[kPairs], z[kPairs], r2[kPairs];
    std::int64_t slot[kPairs];
    std::int64_t count;
    int image;  // the image of the cells, 9 (z + 1) + 3 (y + 1) + x + 1
};

ScatteringPairs::ScatteringPairs(std::span<const double> positions,
                                 std::span<const std::int32_t> species, int types,
                                 const double* matrix, const double* origin, double cutoff,
                                 int intervals, const Control& control)
    : types_(types),
      intervals_(intervals),
      atoms_(static_cast<std::int64_t>(species.size())),
      frame_(matrix, origin, std::array<bool, 3>{true, true, true}.data()),
      cutoff_(cutoff) {
    if (!(cutoff > 0.0) || !std::isfinite(cutoff) || intervals < 1 || types < 1 ||
        positions.size() != 3 * species.size()) {
        throw std::invalid_argument("inconsistent input of the scattering pairs");
    }
    std::array<double, 3> width;
    std::array<std::int64_t, 3> reach;
    for (int d = 0; d < 3; ++d) {
        const double thickness = frame_.thickness[d];
        if (thickness < 2.0 * cutoff * (1.0 - 1e-12)) {
            throw NotScattering("the box is thinner than twice the cutoff");
        }
        // no more cells than atoms along a direction: an empty box of any
        // size has few
        cells_[d] = std::clamp<std::int64_t>(
            static_cast<std::int64_t>(std::min(1e6, thickness * kCellsPerCutoff / cutoff)), 1,
            std::max<std::int64_t>(
                6, static_cast<std::int64_t>(2.0 * std::cbrt(static_cast<double>(atoms_)))));
        width[d] = thickness / static_cast<double>(cells_[d]);
        // a little farther, for the rounding of the places in cells
        reach[d] = static_cast<std::int64_t>(std::ceil(cutoff * (1.0 + 1e-10) / width[d]));
    }

    // Two cells k steps apart along a direction have at least k - 1 widths
    // between them; across a box of right angles the distances add up.
    const double* h = matrix;
    const double skew = std::abs(h[0] * h[3] + h[1] * h[4] + h[2] * h[5]) +
                        std::abs(h[0] * h[6] + h[1] * h[7] + h[2] * h[8]) +
                        std::abs(h[3] * h[6] + h[4] * h[7] + h[5] * h[8]);
    const bool right = skew <= 1e-12 * cutoff * cutoff;
    const auto near = [&](std::int64_t dx, std::int64_t dy, std::int64_t dz) {
        double sum = 0.0;
        const std::array<std::int64_t, 3> steps{dx, dy, dz};
        for (int d = 0; d < 3; ++d) {
            const double gap =
                static_cast<double>(std::max<std::int64_t>(0, std::abs(steps[d]) - 1)) * width[d];
            sum = right ? sum + gap * gap : std::max(sum, gap * gap);
        }
        return sum < cutoff * cutoff * (1.0 + 1e-10);
    };
    for (std::int64_t dz = 0; dz <= reach[2]; ++dz) {
        for (std::int64_t dy = dz == 0 ? 0 : -reach[1]; dy <= reach[1]; ++dy) {
            std::int64_t first = reach[0] + 1, last = -first;
            for (std::int64_t dx = dz == 0 && dy == 0 ? 0 : -reach[0]; dx <= reach[0]; ++dx) {
                if (near(dx, dy, dz)) {
                    first = std::min(first, dx);
                    last = std::max(last, dx);
                }
            }
            if (first <= last) rows_.push_back({.y = dy, .z = dz, .first = first, .last = last});
        }
    }

    const auto n = static_cast<std::size_t>(atoms_);
    std::vector<double> images(3 * n);
    std::vector<std::int64_t> cell(n);
    parallel_for(
        atoms_, 0,
        [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                double f[3];
                std::int32_t w[3];
                frame_.wrap(&positions[3 * i], f, w);
                frame_.image(&positions[3 * i], w, &images[3 * i]);
                std::int64_t index = 0;
                for (int d = 2; d >= 0; --d) {
                    const auto k =
                        static_cast<std::int64_t>(f[d] * static_cast<double>(cells_[d]));
                    index = index * cells_[d] + std::min(k, cells_[d] - 1);
                }
                cell[i] = index;
            }
        },
        control);
    starts_.assign(static_cast<std::size_t>(cells_[0] * cells_[1] * cells_[2]) + 1, 0);
    for (const std::int64_t c : cell) ++starts_[c + 1];
    std::partial_sum(starts_.begin(), starts_.end(), starts_.begin());
    std::vector<std::int64_t> next(starts_.begin(), starts_.end() - 1);
    order_.resize(n);
    for (std::int64_t i = 0; i < atoms_; ++i) order_[next[cell[i]]++] = i;
    x_.resize(n);
    y_.resize(n);
    z_.resize(n);
    species_.resize(n);
    for (std::size_t s = 0; s < n; ++s) {
        const std::int64_t i = order_[s];
        x_[s] = images[3 * i];
        y_[s] = images[3 * i + 1];
        z_[s] = images[3 * i + 2];
        species_[s] = species[i];
        if (species[i] < 0 || species[i] >= types) {
            throw std::invalid_argument("a species out of range");
        }
    }

    // every pair of atoms in cells that are searched together
    for (std::int64_t c = 0; c < static_cast<std::int64_t>(starts_.size()) - 1; ++c) {
        const std::int64_t own = starts_[c + 1] - starts_[c];
        if (own == 0) continue;
        const std::int64_t cx = c % cells_[0], cy = c / cells_[0] % cells_[1],
                           cz = c / cells_[0] / cells_[1];
        for (const Row& row : rows_) {
            const std::int64_t at = (((cz + row.z) % cells_[2]) * cells_[1] +
                                     (cy + row.y + cells_[1]) % cells_[1]) *
                                    cells_[0];
            for (std::int64_t k = row.first; k <= row.last; ++k) {
                const std::int64_t other = at + (cx + k + cells_[0]) % cells_[0];
                most_pairs_ += own * (starts_[other + 1] - starts_[other]);
            }
        }
    }
}

// Calls visit(slot, block) for the pairs of the atoms of a cell, each pair in
// one cell only.
template <class Visit>
void ScatteringPairs::visit(std::int64_t cell, const Visit& visit) const {
    const std::int64_t cx = cell % cells_[0], cy = cell / cells_[0] % cells_[1],
                       cz = cell / cells_[0] / cells_[1];
    const double* h = frame_.h;
    const double cutoff2 = cutoff_ * cutoff_;
    // the cell k and its image of a cell that may lie in the next box
    const auto wrapped = [](std::int64_t k, std::int64_t cells) {
        const std::int64_t image = k < 0 ? -1 : (k >= cells ? 1 : 0);
        return std::pair{k - image * cells, image};
    };
    Block block;
    for (const Row& row : rows_) {
        const auto [ky, wy] = wrapped(cy + row.y, cells_[1]);
        const auto [kz, wz] = wrapped(cz + row.z, cells_[2]);
        const std::int64_t line = (kz * cells_[1] + ky) * cells_[0];
        for (std::int64_t k = cx + row.first; k <= cx + row.last;) {
            // the cells of the row in one image, one after another
            const auto [kx, wx] = wrapped(k, cells_[0]);
            const std::int64_t run = std::min(cx + row.last - k, cells_[0] - 1 - kx);
            k += run + 1;
            const std::int64_t first = starts_[line + kx], end = starts_[line + kx + run + 1];
            const bool own = row.y == 0 && row.z == 0 && wx == 0 && kx == cx;
            block.image = static_cast<int>(9 * (wz + 1) + 3 * (wy + 1) + wx + 1);
            const auto fx = static_cast<double>(wx), fy = static_cast<double>(wy),
                       fz = static_cast<double>(wz);
            const double shift[3] = {fx * h[0] + fy * h[3] + fz * h[6],
                                     fx * h[1] + fy * h[4] + fz * h[7],
                                     fx * h[2] + fy * h[5] + fz * h[8]};
            for (std::int64_t i = starts_[cell]; i < starts_[cell + 1]; ++i) {
                const double xi = x_[i] - shift[0], yi = y_[i] - shift[1], zi = z_[i] - shift[2];
                for (std::int64_t s = own ? i + 1 : first; s < end; s += Block::kPairs) {
                    const std::int64_t length = std::min(end - s, Block::kPairs);
                    double near[Block::kPairs];
                    const double *px = &x_[s], *py = &y_[s], *pz = &z_[s];
                    for (std::int64_t u = 0; u < length; ++u) {
                        const double x = px[u] - xi, y = py[u] - yi, z = pz[u] - zi;
                        near[u] = x * x + y * y + z * z;
                    }
                    std::int64_t count = 0;
                    for (std::int64_t u = 0; u < length; ++u) {
                        block.slot[count] = s + u;
                        block.r2[count] = near[u];
                        count += near[u] < cutoff2 ? 1 : 0;
                    }
                    for (std::int64_t u = 0; u < count; ++u) {
                        const std::int64_t j = block.slot[u];
                        block.x[u] = x_[j] - xi;
                        block.y[u] = y_[j] - yi;
                        block.z[u] = z_[j] - zi;
                    }
                    block.count = count;
                    visit(i, static_cast<const Block&>(block));
                }
            }
        }
    }
}

PairCounts ScatteringPairs::histogram(const Control& control) const {
    const std::vector<std::int64_t> table = channel_table(types_);
    const std::int64_t width = knots();
    const double inverse = intervals_ / cutoff_;
    // the four weights of a pair sum to 1, none above 2/3
    const int bits = scattering_digits(1.0, most_pairs_);
    const double scale = std::ldexp(1.0, bits);
    Sums sums(static_cast<std::size_t>(channels() * width));
    parallel_for(
        static_cast<std::int64_t>(starts_.size()) - 1, 0,
        [&](std::int64_t begin, std::int64_t end) {
            sums.with([&](std::int64_t* own) {
                const auto add = [&](std::int64_t i, const Block& block) {
                    const std::int64_t* row =
                        table.data() + static_cast<std::int64_t>(species_[i]) * types_;
                    std::int64_t weights[Block::kPairs][4], interval[Block::kPairs];
                    const double sixth = scale / 6.0;
                    for (std::int64_t k = 0; k < block.count; ++k) {
                        const double s = std::sqrt(block.r2[k]) * inverse;
                        const std::int64_t b = std::min<std::int64_t>(static_cast<std::int64_t>(s),
                                                                      intervals_ - 1);
                        const double f = s - static_cast<double>(b), o = 1.0 - f;
                        interval[k] = b;
                        weights[k][0] = static_cast<std::int64_t>(o * o * o * sixth + 0.5);
                        weights[k][1] = static_cast<std::int64_t>(
                            (4.0 - 3.0 * f * f * (2.0 - f)) * sixth + 0.5);
                        weights[k][2] = static_cast<std::int64_t>(
                            (4.0 - 3.0 * o * o * (2.0 - o)) * sixth + 0.5);
                        weights[k][3] = static_cast<std::int64_t>(f * f * f * sixth + 0.5);
                    }
                    for (std::int64_t k = 0; k < block.count; ++k) {
                        std::int64_t* to =
                            own + row[species_[block.slot[k]]] * width + interval[k];
                        for (int w = 0; w < 4; ++w) to[w] += weights[k][w];
                    }
                };
                for (std::int64_t c = begin; c < end; ++c) visit(c, add);
            });
        },
        control);
    return {.counts = sums.total({}), .unit = 1.0 / scale};
}

void ScatteringPairs::forces(std::span<const double> splines, std::span<double> forces,
                             std::span<double, 9> virial, const Control& control) const {
    const std::int64_t width = knots(), total = channels() * width;
    if (static_cast<std::int64_t>(splines.size()) != total ||
        static_cast<std::int64_t>(forces.size()) != 3 * atoms_) {
        throw std::invalid_argument("inconsistent arrays of the scattering forces");
    }
    const std::vector<std::int64_t> table = channel_table(types_);
    const double inverse = intervals_ / cutoff_;
    // the derivative with the distance in each interval, a + f (b + f c), and
    // the largest it can be
    std::vector<double> slopes(static_cast<std::size_t>(3 * total), 0.0);
    double largest = 0.0;
    for (int c = 0; c < channels(); ++c) {
        for (std::int64_t k = 0; k < intervals_; ++k) {
            const double* u = &splines[c * width + k];
            double* to = &slopes[3 * (c * width + k)];
            to[0] = 0.5 * inverse * (u[2] - u[0]);
            to[1] = inverse * (u[0] - 2.0 * u[1] + u[2]);
            to[2] = 0.5 * inverse * (u[3] - u[0] + 3.0 * (u[1] - u[2]));
            largest = std::max(largest, std::abs(to[0]) + std::abs(to[1]) + std::abs(to[2]));
        }
    }
    if (!std::isfinite(largest)) throw std::invalid_argument("the pair potentials are not finite");
    const int bits = scattering_digits(largest, most_pairs_);
    const double scale = std::ldexp(1.0, bits), unit = std::ldexp(1.0, -bits);
    // the force on each slot, and that across each image of the box
    const auto n = static_cast<std::size_t>(atoms_);
    Sums sums(3 * n + 3 * 27);
    parallel_for(
        static_cast<std::int64_t>(starts_.size()) - 1, 0,
        [&](std::int64_t begin, std::int64_t end) {
            sums.with([&](std::int64_t* own) {
                const auto add = [&](std::int64_t i, const Block& block) {
                    const std::int64_t* row =
                        table.data() + static_cast<std::int64_t>(species_[i]) * types_;
                    double a[Block::kPairs], b[Block::kPairs], c[Block::kPairs],
                        f[Block::kPairs], over[Block::kPairs];
                    std::int64_t interval[Block::kPairs];
                    for (std::int64_t k = 0; k < block.count; ++k) {
                        const double r = std::sqrt(block.r2[k]), s = r * inverse;
                        const std::int64_t at = std::min<std::int64_t>(static_cast<std::int64_t>(s),
                                                                       intervals_ - 1);
                        // two atoms at one place push each other nowhere
                        over[k] = r > 0.0 ? scale / r : 0.0;
                        interval[k] = at;
                        f[k] = s - static_cast<double>(at);
                    }
                    for (std::int64_t k = 0; k < block.count; ++k) {
                        const double* from =
                            &slopes[3 * (row[species_[block.slot[k]]] * width + interval[k])];
                        a[k] = from[0];
                        b[k] = from[1];
                        c[k] = from[2];
                    }
                    std::int64_t x[Block::kPairs], y[Block::kPairs], z[Block::kPairs];
                    for (std::int64_t k = 0; k < block.count; ++k) {
                        const double slope = (a[k] + f[k] * (b[k] + f[k] * c[k])) * over[k];
                        x[k] = static_cast<std::int64_t>(slope * block.x[k]);
                        y[k] = static_cast<std::int64_t>(slope * block.y[k]);
                        z[k] = static_cast<std::int64_t>(slope * block.z[k]);
                    }
                    std::int64_t sx = 0, sy = 0, sz = 0;
                    for (std::int64_t k = 0; k < block.count; ++k) {
                        std::int64_t* to = own + 3 * block.slot[k];
                        to[0] -= x[k];
                        to[1] -= y[k];
                        to[2] -= z[k];
                        sx += x[k];
                        sy += y[k];
                        sz += z[k];
                    }
                    std::int64_t* to = own + 3 * i;
                    to[0] += sx;
                    to[1] += sy;
                    to[2] += sz;
                    std::int64_t* across = own + 3 * static_cast<std::int64_t>(n) + 3 * block.image;
                    across[0] -= sx;
                    across[1] -= sy;
                    across[2] -= sz;
                };
                for (std::int64_t c = begin; c < end; ++c) visit(c, add);
            });
        },
        control);
    const std::vector<std::int64_t> sum = sums.total({});
    // The virial, the sum over the pairs of x_j + shift - x_i times the force
    // on j, is that over the atoms of their places times their forces and that
    // over the images of their shifts times the forces across them.
    double w[9] = {};
    const auto outer = [&](const std::array<double, 3>& place, const std::int64_t* force) {
        for (int p = 0; p < 3; ++p) {
            for (int q = 0; q < 3; ++q) {
                w[3 * p + q] += place[p] * (static_cast<double>(force[q]) * unit);
            }
        }
    };
    for (std::size_t s = 0; s < n; ++s) {
        outer({x_[s] - frame_.origin[0], y_[s] - frame_.origin[1], z_[s] - frame_.origin[2]},
              &sum[3 * s]);
        for (std::size_t e = 0; e < 3; ++e) {
            forces[3 * static_cast<std::size_t>(order_[s]) + e] =
                static_cast<double>(sum[3 * s + e]) * unit;
        }
    }
    const double* h = frame_.h;
    for (int image = 0; image < 27; ++image) {
        const double a = image % 3 - 1, b = image / 3 % 3 - 1, c = image / 9 - 1;
        outer({a * h[0] + b * h[3] + c * h[6], a * h[1] + b * h[4] + c * h[7],
               a * h[2] + b * h[5] + c * h[8]},
              &sum[3 * n + 3 * static_cast<std::size_t>(image)]);
    }
    // of central forces, symmetric
    for (int p = 0; p < 3; ++p) {
        for (int q = 0; q < 3; ++q) virial[3 * p + q] = 0.5 * (w[3 * p + q] + w[3 * q + p]);
    }
}

namespace {

void check_sizes(std::size_t kernel, std::size_t weights, std::size_t by_channel,
                 std::size_t by_row, std::int64_t rows, std::int64_t columns,
                 std::int64_t channels) {
    if (static_cast<std::int64_t>(kernel) != rows * columns ||
        static_cast<std::int64_t>(weights) != rows * channels ||
        static_cast<std::int64_t>(by_channel) != channels * columns ||
        static_cast<std::int64_t>(by_row) != rows) {
        throw std::invalid_argument("inconsistent sizes of a projection");
    }
}

}  // namespace

void project(std::span<const double> kernel, std::span<const double> weights,
             std::span<const double> values, std::int64_t rows, std::int64_t columns,
             std::int64_t channels, std::span<double> out, const Control& control) {
    check_sizes(kernel.size(), weights.size(), values.size(), out.size(), rows, columns, channels);
    parallel_for(
        rows, 0,
        [&](std::int64_t begin, std::int64_t end) {
            constexpr std::int64_t kLanes = 8;  // sums side by side, for the vector units
            for (std::int64_t i = begin; i < end; ++i) {
                const double* k = kernel.data() + i * columns;
                double sum = 0.0;
                for (std::int64_t c = 0; c < channels; ++c) {
                    const double* v = values.data() + c * columns;
                    double lanes[kLanes] = {};
                    std::int64_t at = 0;
                    for (; at + kLanes <= columns; at += kLanes) {
                        for (std::int64_t l = 0; l < kLanes; ++l) lanes[l] += k[at + l] * v[at + l];
                    }
                    for (; at < columns; ++at) lanes[0] += k[at] * v[at];
                    sum += weights[i * channels + c] * std::accumulate(lanes, lanes + kLanes, 0.0);
                }
                out[i] = sum;
            }
        },
        control);
}

void project_back(std::span<const double> kernel, std::span<const double> weights,
                  std::span<const double> row, std::int64_t rows, std::int64_t columns,
                  std::int64_t channels, std::span<double> out, const Control& control) {
    check_sizes(kernel.size(), weights.size(), out.size(), row.size(), rows, columns, channels);
    std::ranges::fill(out, 0.0);
    parallel_for(
        channels * columns, std::max<std::int64_t>(default_grain(channels * columns), 512),
        [&](std::int64_t begin, std::int64_t end) {
            // of each channel the columns of this part, a row at a time
            while (begin < end) {
                const std::int64_t c = begin / columns, first = begin % columns;
                const std::int64_t count = std::min(end - begin, columns - first);
                double* to = out.data() + begin;
                for (std::int64_t i = 0; i < rows; ++i) {
                    const double factor = row[i] * weights[i * channels + c];
                    const double* from = kernel.data() + i * columns + first;
                    for (std::int64_t k = 0; k < count; ++k) to[k] += factor * from[k];
                }
                begin += count;
            }
        },
        control);
}

ScatteringFit fit_scattering(const ScatteringCurve& curve, std::span<const double> model) {
    const auto points = static_cast<std::size_t>(curve.points());
    if (model.size() != points || curve.error.size() != points) {
        throw std::invalid_argument("inconsistent sizes of a scattering fit");
    }
    ScatteringFit fit;
    if (!curve.scale && !curve.offset) return fit;
    // the sums over the points, each weighed by 1 / error²
    double total = 0.0, mx = 0.0, my = 0.0;
    for (std::size_t i = 0; i < points; ++i) {
        const double w = 1.0 / (curve.error[i] * curve.error[i]);
        total += w;
        mx += w * model[i];
        my += w * curve.target[i];
    }
    mx /= total;
    my /= total;
    if (curve.scale) {
        // without a constant, about zero instead of the means
        const double x0 = curve.offset ? mx : 0.0, y0 = curve.offset ? my : 0.0;
        double xx = 0.0, xy = 0.0;
        for (std::size_t i = 0; i < points; ++i) {
            const double w = 1.0 / (curve.error[i] * curve.error[i]);
            xx += w * (model[i] - x0) * (model[i] - x0);
            xy += w * (model[i] - x0) * (curve.target[i] - y0);
        }
        fit.scale = xx > 0.0 ? xy / xx : 0.0;
        if (!(fit.scale > 0.0)) {
            std::array<char, 32> number{};
            std::snprintf(number.data(), number.size(), "%.3g", fit.scale);
            throw NothingInCommon("the fitted scale of " + curve.name + " is " + number.data() +
                                  ": the structure has nothing in common with the measurement; "
                                  "leave the scale out until it has");
        }
    }
    if (curve.offset) fit.offset = my - fit.scale * mx;
    return fit;
}

ScatteringEnergy scattering_energy(std::span<const ScatteringCurve> curves,
                                   std::span<const double> pairs, double density, double each,
                                   std::span<double> by_q) {
    std::size_t rows = 0;
    for (const ScatteringCurve& curve : curves) rows += curve.uniform.size();
    if (pairs.size() != rows || by_q.size() != rows) {
        throw std::invalid_argument("inconsistent sizes of a scattering energy");
    }
    std::ranges::fill(by_q, 0.0);
    ScatteringEnergy out;
    for (const ScatteringCurve& curve : curves) {
        const std::size_t width = curve.uniform.size();
        const auto points = static_cast<std::size_t>(curve.points());
        const std::span<const double> own = pairs.first(width);
        const std::span<double> slopes = by_q.first(width);
        pairs = pairs.subspan(width);
        by_q = by_q.subspan(width);
        std::vector<double> less(width), model(points);
        for (std::size_t q = 0; q < width; ++q) less[q] = own[q] - density * curve.uniform[q];
        const bool transformed = !curve.transform.empty();
        for (std::size_t i = 0; i < points; ++i) {
            model[i] = transformed
                           ? std::inner_product(less.begin(), less.end(),
                                                curve.transform.data() + i * width, 0.0)
                           : 1.0 + less[static_cast<std::size_t>(curve.used[i])];
        }
        const ScatteringFit fit = fit_scattering(curve, model);
        for (std::size_t i = 0; i < points; ++i) {
            const double left =
                (fit.scale * model[i] + fit.offset - curve.target[i]) / curve.error[i];
            out.energy += 0.5 * each * left * left;
            // the factor and the constant make the energy least, so that it
            // does not change with them to first order
            const double slope = each * fit.scale * left / curve.error[i];
            if (transformed) {
                const double* row = curve.transform.data() + i * width;
                for (std::size_t q = 0; q < width; ++q) slopes[q] += slope * row[q];
            } else {
                slopes[static_cast<std::size_t>(curve.used[i])] = slope;
            }
        }
        // the uniform part is as the inverse of the volume
        out.uniform -= density * std::inner_product(slopes.begin(), slopes.end(),
                                                    curve.uniform.begin(), 0.0);
    }
    return out;
}

void scattering_pair_weights(std::span<const double> elements,
                             std::span<const std::int64_t> numbers, std::span<double> out) {
    const std::size_t count = numbers.size(), channels = count * (count + 1) / 2;
    const std::size_t rows = count > 0 ? elements.size() / count : 0;
    if (count == 0 || elements.size() != rows * count || out.size() != rows * channels) {
        throw std::invalid_argument("inconsistent sizes of the weights of pairs");
    }
    const auto atoms = static_cast<double>(std::reduce(numbers.begin(), numbers.end()));
    for (std::size_t i = 0; i < rows; ++i) {
        const std::span<const double> w = elements.subspan(i * count, count);
        double total = 0.0;
        for (std::size_t a = 0; a < count; ++a) total += static_cast<double>(numbers[a]) * w[a];
        if (total == 0.0) throw NotScattering("the mean weight of the atoms is zero");
        const double norm = 2.0 * atoms / (total * total);
        double* to = out.data() + i * channels;
        for (std::size_t a = 0; a < count; ++a) {
            for (std::size_t b = a; b < count; ++b) *to++ = norm * w[a] * w[b];
        }
    }
}

}  // namespace mdapy::calculators
