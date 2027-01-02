// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Checks of the thread pool and the parallel text kernels, without Python.
// CI builds this program with ThreadSanitizer, which cannot run the Python
// test suite on Linux (polars crashes on import under it):
//
//   g++ -std=c++20 -O1 -g -fsanitize=thread -Isrc/cpp -pthread -o thread_checks
//       src/cpp/core/parallel.cpp src/cpp/io/text.cpp src/cpp/neighbor/cell_list.cpp
//       src/cpp/neighbor/kd_tree.cpp src/cpp/calculators/eam.cpp src/cpp/calculators/nep.cpp
//       tests/cpp/thread_checks.cpp
//
// Every check also verifies its result; the program exits with 1 on a failure.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

#include "analysis/distribution.h"
#include "analysis/dislocations.h"
#include "analysis/geometry.h"
#include "analysis/detector.h"
#include "analysis/diffraction_contrast.h"
#include "analysis/multislice.h"
#include "analysis/field_evaporation.h"
#include "analysis/fine_structure.h"
#include "analysis/positron.h"
#include "analysis/nufft.h"
#include "analysis/wave_modes.h"
#include "analysis/quests.h"
#include "analysis/level_surfaces.h"
#include "analysis/scaled_basis.h"
#include "analysis/steinhardt.h"
#include "analysis/strain.h"
#include "analysis/surface_mesh.h"
#include "analysis/tessellation.h"
#include "analysis/voronoi.h"
#include "build/crystal.h"
#include "build/packing.h"
#include "build/dislocation_loop.h"
#include "build/enumerate.h"
#include "build/polycrystal.h"
#include "calculators/adp.h"
#include "calculators/eam.h"
#include "calculators/meam.h"
#include "calculators/once.h"
#include "calculators/nep.h"
#include "calculators/pair.h"
#include "calculators/stillinger_weber.h"
#include "calculators/tersoff.h"
#include "core/parallel.h"
#include "core/wrap.h"
#include "identify/planar_faults.h"
#include "identify/ptm.h"
#include "identify/structure.h"
#include "io/text.h"
#include "monte_carlo/exchange.h"
#include "monte_carlo/nep_swaps.h"
#include "monte_carlo/nothing.h"
#include "monte_carlo/objects.h"
#include "monte_carlo/semi_grand.h"
#include "monte_carlo/spins.h"
#include "monte_carlo/swap.h"
#include "neighbor/cell_list.h"
#include "neighbor/frames.h"
#include "neighbor/kd_tree.h"
#include "neighbor/list_view.h"
#include "orbital_free/host.h"
#include "rate_theory/clusters.h"
#include "visualization/render.h"

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAILED: %s\n", what);
        ++failures;
    }
}

const int kThreads[] = {1, 2, 3, 8};

void loops_and_reductions() {
    const std::int64_t n = 100000;
    std::vector<double> values(n);
    std::mt19937_64 random(1);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    for (double& v : values) {
        v = uniform(random);
    }
    double reference = 0.0;
    bool first = true;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        for (std::int64_t grain : {std::int64_t{0}, std::int64_t{7}, n}) {
            std::vector<std::int64_t> out(n, -1);
            mdapy::parallel_for(n, grain, [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t i = begin; i < end; ++i) {
                    out[i] = i * i;
                }
            });
            bool ok = true;
            for (std::int64_t i = 0; i < n; ++i) {
                ok = ok && out[i] == i * i;
            }
            check(ok, "parallel_for writes every item once");
        }
        const double sum = mdapy::parallel_reduce(
            n, 0, 0.0,
            [&](std::int64_t begin, std::int64_t end) {
                double s = 0.0;
                for (std::int64_t i = begin; i < end; ++i) {
                    s += values[i];
                }
                return s;
            },
            [](double a, double b) { return a + b; });
        if (first) {
            reference = sum;
            first = false;
        }
        check(std::memcmp(&sum, &reference, sizeof(sum)) == 0,
              "parallel_reduce gives the same bits for any thread count");
        for (std::int64_t count : {std::int64_t{0}, std::int64_t{1}, std::int64_t{1000}, n, std::int64_t{300007}}) {
            std::vector<std::int64_t> sums(static_cast<std::size_t>(count));
            for (std::int64_t i = 0; i < count; ++i) {
                sums[i] = i % 7 + 1;
            }
            std::vector<std::int64_t> expected = sums;
            for (std::int64_t i = 1; i < count; ++i) {
                expected[i] += expected[i - 1];
            }
            mdapy::prefix_sum(sums.data(), count);
            check(sums == expected, "prefix_sum gives the running sums for any thread count");
        }
    }
}

void idle_and_partial_pools() {
    // Regions right after each other, after the workers fall asleep, with
    // fewer chunks than workers, with the pool resized in between, and with more
    // threads than cores, where most regions end before many workers begin.
    for (int threads : {8, 3, 64, 8}) {
        mdapy::set_num_threads(threads);
        for (int round = 0; round < 300; ++round) {
            const std::int64_t n = 1 + round % 17;
            std::vector<std::int64_t> out(static_cast<std::size_t>(n), -1);
            mdapy::parallel_for(n, 1 + round % 3, [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t i = begin; i < end; ++i) {
                    out[static_cast<std::size_t>(i)] = i + round;
                }
            });
            bool ok = true;
            for (std::int64_t i = 0; i < n; ++i) {
                ok = ok && out[static_cast<std::size_t>(i)] == i + round;
            }
            check(ok, "regions of a few chunks write every item once");
            if (round % 50 == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        }
    }
}

void progress_cancellation_and_errors() {
    mdapy::set_num_threads(4);
    const auto pause = std::chrono::microseconds(200);
    auto slow = [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) {
            std::this_thread::sleep_for(pause);
        }
    };

    // The monitor runs on the calling thread and ends with done == total.
    std::int64_t calls = 0, last_done = -1, last_total = -1;
    const std::thread::id caller = std::this_thread::get_id();
    bool on_caller = true;
    mdapy::Control control;
    control.monitor = [&](std::int64_t done, std::int64_t total) {
        ++calls;
        on_caller = on_caller && std::this_thread::get_id() == caller;
        last_done = done;
        last_total = total;
        return true;
    };
    mdapy::parallel_for(2000, 1, slow, control);
    check(calls > 0 && on_caller, "the monitor runs on the calling thread");
    check(last_done == last_total && last_total == 2000, "the last report is complete");

    // A token set from another thread cancels the region.
    mdapy::CancelToken token;
    std::thread canceller([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        token.cancel();
    });
    mdapy::Control cancelled;
    cancelled.cancel = &token;
    bool thrown = false;
    try {
        mdapy::parallel_for(100000, 1, slow, cancelled);
    } catch (const mdapy::Cancelled&) {
        thrown = true;
    }
    canceller.join();
    check(thrown, "a cancelled region throws Cancelled");

    // A monitor that returns false cancels too.
    mdapy::Control stop;
    stop.monitor = [](std::int64_t, std::int64_t) { return false; };
    thrown = false;
    try {
        mdapy::parallel_for(100000, 1, slow, stop);
    } catch (const mdapy::Cancelled&) {
        thrown = true;
    }
    check(thrown, "a monitor returning false cancels");

    // Exceptions of the body reach the caller.
    thrown = false;
    try {
        mdapy::parallel_for(1000, 3, [](std::int64_t begin, std::int64_t end) {
            if (begin <= 500 && 500 < end) {
                throw std::runtime_error("item 500");
            }
        });
    } catch (const std::runtime_error& e) {
        thrown = std::string(e.what()) == "item 500";
    }
    check(thrown, "an exception of the body is rethrown");
}

void nested_and_concurrent_regions() {
    mdapy::set_num_threads(4);
    const std::int64_t outer = 50, inner = 200;
    std::int64_t expected = 0;
    for (std::int64_t i = 0; i < outer; ++i) {
        for (std::int64_t j = 0; j < inner; ++j) {
            expected += i * j;
        }
    }
    auto nested = [&] {
        return mdapy::parallel_reduce(
            outer, 1, std::int64_t{0},
            [&](std::int64_t begin, std::int64_t end) {
                std::int64_t sum = 0;
                for (std::int64_t i = begin; i < end; ++i) {
                    sum += mdapy::parallel_reduce(
                        inner, 1, std::int64_t{0},
                        [&](std::int64_t b, std::int64_t e) {
                            std::int64_t s = 0;
                            for (std::int64_t j = b; j < e; ++j) {
                                s += i * j;
                            }
                            return s;
                        },
                        [](std::int64_t a, std::int64_t b) { return a + b; });
                }
                return sum;
            },
            [](std::int64_t a, std::int64_t b) { return a + b; });
    };
    check(nested() == expected, "nested regions run inline and are correct");

    // Two threads start regions at once; the busy pool runs one inline.
    std::int64_t results[2] = {0, 0};
    std::thread a([&] { results[0] = nested(); });
    std::thread b([&] { results[1] = nested(); });
    a.join();
    b.join();
    check(results[0] == expected && results[1] == expected,
          "concurrent regions from two threads are correct");
}

void text_tables() {
    using mdapy::io::Column;
    using mdapy::io::Kind;
    const std::int64_t rows = 20000;
    std::mt19937_64 random(2);
    std::uniform_real_distribution<double> uniform(-1e3, 1e3);
    std::vector<double> floats(rows * 3);
    std::vector<std::int64_t> ints(rows);
    std::vector<std::uint32_t> codes(rows);
    for (std::int64_t i = 0; i < rows; ++i) {
        for (int k = 0; k < 3; ++k) {
            floats[i * 3 + k] = uniform(random);
        }
        ints[i] = static_cast<std::int64_t>(random() % 1000000) - 500000;
        codes[i] = static_cast<std::uint32_t>(random() % 3);
    }
    std::vector<Column> out(3);
    out[0].kind = Kind::String;
    out[0].data = codes.data();
    out[0].categories = {"Cu", "Zr", "Al"};
    out[1].kind = Kind::Float;
    out[1].width = 3;
    out[1].data = floats.data();
    out[1].shift = -3;
    out[2].kind = Kind::Int;
    out[2].data = ints.data();
    std::string text;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        const std::string formatted = mdapy::io::format_table(rows, out);
        if (text.empty()) {
            text = formatted;
        }
        check(formatted == text, "format_table gives the same text for any thread count");
    }

    std::vector<std::string> first_categories;
    std::vector<std::uint32_t> first_codes;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        std::vector<double> f(rows * 3);
        std::vector<std::int64_t> n(rows);
        std::vector<std::uint32_t> c(rows);
        std::vector<Column> in(3);
        in[0].kind = Kind::String;
        in[0].data = c.data();
        in[1].kind = Kind::Float;
        in[1].width = 3;
        in[1].data = f.data();
        in[1].shift = 3;
        in[2].kind = Kind::Int;
        in[2].data = n.data();
        const std::int64_t end = mdapy::io::parse_table(
            text.data(), static_cast<std::int64_t>(text.size()), 0, rows, in, '\0');
        check(end == static_cast<std::int64_t>(text.size()), "parse_table reads every line");
        check(std::memcmp(f.data(), floats.data(), f.size() * sizeof(double)) == 0,
              "floats read back exactly");
        check(n == ints, "integers read back");
        if (first_categories.empty()) {
            first_categories = in[0].categories;
            first_codes = c;
        }
        check(in[0].categories == first_categories && c == first_codes,
              "string codes are the same for any thread count");
        bool same = true;
        for (std::int64_t i = 0; i < rows; ++i) {
            same = same && in[0].categories[c[i]] == out[0].categories[codes[i]];
        }
        check(same, "strings read back");
    }

    // The first bad line is reported, whichever thread finds a bad line
    // first: lines that start with the comment character have no values.
    std::string bad = text;
    for (std::int64_t row : {std::int64_t{15000}, std::int64_t{4000}, std::int64_t{4001}}) {
        std::size_t position = 0;
        for (std::int64_t r = 0; r < row; ++r) {
            position = bad.find('\n', position) + 1;
        }
        bad[position] = '?';
    }
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        std::vector<double> f(rows * 3);
        std::vector<std::int64_t> n(rows);
        std::vector<std::uint32_t> c(rows);
        std::vector<Column> in(3);
        in[0].kind = Kind::String;
        in[0].data = c.data();
        in[1].kind = Kind::Float;
        in[1].width = 3;
        in[1].data = f.data();
        in[2].kind = Kind::Int;
        in[2].data = n.data();
        std::int64_t row = -1;
        try {
            mdapy::io::parse_table(bad.data(), static_cast<std::int64_t>(bad.size()), 0, rows,
                                   in, '?');
        } catch (const mdapy::io::ParseError& e) {
            row = e.row;
        }
        check(row == 4000, "the first bad row is reported for any thread count");
    }
}

void neighbor_search() {
    const std::int64_t n = 3000;
    std::mt19937_64 random(3);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const double matrix[9] = {20.0, 0.0, 0.0, 3.0, 18.0, 0.0, -2.0, 1.5, 22.0};
    const double origin[3] = {1.0, -2.0, 0.5};
    const bool pbc[3] = {true, true, false};
    std::vector<double> positions(n * 3);
    for (std::int64_t i = 0; i < n; ++i) {
        const double f[3] = {uniform(random), uniform(random), uniform(random)};
        for (int e = 0; e < 3; ++e) {
            positions[3 * i + e] =
                origin[e] + f[0] * matrix[e] + f[1] * matrix[3 + e] + f[2] * matrix[6 + e];
        }
    }
    // the pairs of each atom as a sorted list, to compare lists in any order
    using Key = std::tuple<mdapy::index_t, int, int, int, double>;
    const auto keys = [&](const mdapy::neighbor::NeighborPairs& pairs) {
        std::vector<std::vector<Key>> atoms(static_cast<std::size_t>(n));
        for (std::int64_t i = 0; i < n; ++i) {
            for (std::int64_t p = pairs.offsets[i]; p < pairs.offsets[i + 1]; ++p) {
                const std::int8_t* s = &pairs.shifts[3 * p];
                atoms[i].emplace_back(pairs.neighbors[p], s[0], s[1], s[2], pairs.distances[p]);
            }
            std::sort(atoms[i].begin(), atoms[i].end());
        }
        return atoms;
    };
    mdapy::neighbor::NeighborPairs first, first_near;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        mdapy::neighbor::NeighborPairs pairs = mdapy::neighbor::build(
            positions.data(), n, matrix, origin, pbc, 3.5);
        if (threads == kThreads[0]) {
            first = pairs;
        }
        check(pairs.offsets == first.offsets && pairs.neighbors == first.neighbors &&
                  pairs.shifts == first.shifts && pairs.distances == first.distances,
              "the neighbor search gives the same pairs for any thread count");
        check(pairs.offsets.back() > 0, "the neighbor search finds pairs");
        std::vector<std::int64_t> order, kept;
        mdapy::neighbor::order_by_distance(positions.data(), n, pairs.offsets.data(),
                                           pairs.neighbors.data(), pairs.shifts.data(),
                                           matrix, 12, order, kept);
        bool sorted = kept.back() == 12 * n;
        for (std::int64_t i = 0; i < n && sorted; ++i) {
            for (std::int64_t k = kept[i] + 1; k < kept[i + 1]; ++k) {
                sorted = sorted && pairs.distances[order[k - 1]] <= pairs.distances[order[k]];
            }
        }
        check(sorted, "the nearest neighbors come in order of distance");
        const mdapy::neighbor::NeighborPairs near =
            mdapy::neighbor::nearest(positions.data(), n, matrix, origin, pbc, 12);
        if (threads == kThreads[0]) {
            first_near = near;
        }
        check(near.neighbors == first_near.neighbors && near.shifts == first_near.shifts &&
                  near.distances == first_near.distances,
              "the k-d tree gives the same neighbors for any thread count");
        bool same = true;
        for (std::int64_t i = 0; i < n && same; ++i) {
            for (int k = 0; k < 12; ++k) {
                same = same && near.distances[12 * i + k] == pairs.distances[order[kept[i] + k]];
            }
        }
        check(same, "the k-d tree finds the first pairs of the ordered list");
        std::vector<double> vectors(3 * pairs.neighbors.size());
        mdapy::neighbor::pair_vectors(positions.data(), n, pairs.offsets.data(),
                                      pairs.neighbors.data(), pairs.shifts.data(), matrix,
                                      vectors.data());
        bool lengths = true;
        for (std::size_t p = 0; p < pairs.neighbors.size(); ++p) {
            const double* v = &vectors[3 * p];
            lengths = lengths && std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) ==
                                     pairs.distances[p];
        }
        check(lengths, "the pair vectors have the lengths of the distances");
        // the pairs within 3 of a list within 3.5, as a new search finds them
        const mdapy::neighbor::NeighborPairs followed = mdapy::neighbor::follow(
            positions.data(), n, pairs.offsets.data(), pairs.neighbors.data(),
            pairs.shifts.data(), matrix, 3.0);
        const mdapy::neighbor::NeighborPairs shorter =
            mdapy::neighbor::build(positions.data(), n, matrix, origin, pbc, 3.0);
        check(followed.offsets == shorter.offsets && keys(followed) == keys(shorter),
              "following a longer list gives the pairs of a new search");
        // every atom is the nearest atom to its own position
        const mdapy::neighbor::KdTree tree(positions.data(), n, matrix, origin, pbc);
        std::vector<mdapy::index_t> j(static_cast<std::size_t>(n));
        std::vector<std::int8_t> shifts(3 * static_cast<std::size_t>(n));
        std::vector<double> distances(static_cast<std::size_t>(n));
        tree.nearest_points(positions.data(), n, 1, j.data(), shifts.data(), distances.data());
        bool own = true;
        for (std::int64_t i = 0; i < n; ++i) {
            own = own && j[i] == i && distances[i] == 0.0;
        }
        check(own, "every atom is the nearest atom to its position");
    }
    {
        // a tree wide enough that its top levels are split by all threads together
        const std::int64_t m = 40000;
        std::vector<double> many(m * 3);
        for (std::int64_t i = 0; i < m; ++i) {
            const double f[3] = {uniform(random), uniform(random), uniform(random)};
            for (int e = 0; e < 3; ++e) {
                many[3 * i + e] =
                    origin[e] + f[0] * matrix[e] + f[1] * matrix[3 + e] + f[2] * matrix[6 + e];
            }
        }
        mdapy::neighbor::NeighborPairs reference;
        for (int threads : kThreads) {
            mdapy::set_num_threads(threads);
            const mdapy::neighbor::NeighborPairs near =
                mdapy::neighbor::nearest(many.data(), m, matrix, origin, pbc, 6);
            if (threads == kThreads[0]) {
                reference = near;
            }
            check(near.neighbors == reference.neighbors && near.shifts == reference.shifts &&
                      near.distances == reference.distances,
                  "a wide k-d tree gives the same neighbors for any thread count");
        }
    }
    bool thrown = sizeof(mdapy::index_t) == 8;
    try {
        mdapy::check_atom_count(std::int64_t{1} << 31);
    } catch (const std::overflow_error&) {
        thrown = true;
    }
    check(thrown, "2^31 atoms need 64-bit indices");
}

// A small binary alloy and its full neighbor list as pair vectors.
struct Pairs {
    std::int64_t n = 0;
    std::vector<std::int32_t> species;
    std::vector<double> positions;
    double matrix[9];
    mdapy::neighbor::NeighborPairs pairs;
};

Pairs alloy_pairs(double cutoff) {
    Pairs p;
    const int cells = 6;
    const double a = 3.0;
    const double matrix[9] = {cells * a, 0.0, 0.0, 0.0, cells * a, 0.0, 0.0, 0.0, cells * a};
    std::copy(matrix, matrix + 9, p.matrix);
    const double origin[3] = {0.0, 0.0, 0.0};
    const bool pbc[3] = {true, true, true};
    const double basis[4][3] = {{0, 0, 0}, {0.5, 0.5, 0}, {0.5, 0, 0.5}, {0, 0.5, 0.5}};
    std::mt19937_64 random(5);
    std::normal_distribution<double> jitter(0.0, 0.2);
    for (int x = 0; x < cells; ++x) {
        for (int y = 0; y < cells; ++y) {
            for (int z = 0; z < cells; ++z) {
                for (const auto& b : basis) {
                    p.positions.push_back((x + b[0]) * a + jitter(random));
                    p.positions.push_back((y + b[1]) * a + jitter(random));
                    p.positions.push_back((z + b[2]) * a + jitter(random));
                    p.species.push_back(static_cast<std::int32_t>(random() % 2));
                }
            }
        }
    }
    p.n = static_cast<std::int64_t>(p.species.size());
    p.pairs = mdapy::neighbor::build(p.positions.data(), p.n, matrix, origin, pbc, cutoff);
    return p;
}

void many_frames(const mdapy::calculators::NepModel& nep);
void classic_potentials(const Pairs& p, const mdapy::calculators::EamPotential& eam);

// The Monte Carlo of swaps: the same atoms and energies for any thread count,
// the energy kept that of the species.
// make: the chain of a seed and a distance.
template <class Make>
void swaps(Make&& make) {
    for (double max_distance : {0.0, 3.0}) {  // atoms at any distance, neighbors
        std::vector<std::int32_t> first;
        std::int64_t first_accepted = 0;
        for (int threads : kThreads) {
            mdapy::set_num_threads(threads);
            mdapy::monte_carlo::SwapChain chain = make(max_distance);
            chain.set_size(64);  // many overlap, so that the claims are contested
            const double before = chain.energy();
            const mdapy::monte_carlo::SwapCounts counts = chain.run(200, 0, 0.1);
            check(counts.attempted < counts.drawn && counts.accepted > 0,
                  "swaps are dropped, and some accepted");
            check(std::abs(chain.energy() - before - counts.energy) < 1e-7,
                  "the changes of the swaps add up to that of the energy");
            if (first.empty()) {
                first = chain.species();
                first_accepted = counts.accepted;
            }
            check(chain.species() == first && counts.accepted == first_accepted,
                  "swaps are the same for any thread count");
        }
    }
}

// Each atom alone turned into the other species: the same energies for any
// thread count.
void singles(const Pairs& p, double reach, const mdapy::monte_carlo::MakeEnergy& make) {
    std::vector<std::int64_t> atoms(static_cast<std::size_t>(p.n));
    std::vector<std::int32_t> to(atoms.size());
    for (std::size_t i = 0; i < atoms.size(); ++i) {
        atoms[i] = static_cast<std::int64_t>(i);
        to[i] = 1 - p.species[i];
    }
    std::vector<double> first;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        std::vector<double> changes(atoms.size());
        mdapy::monte_carlo::single_changes(
            reach, make, p.n, p.species.data(), p.positions.data(), p.matrix,
            p.pairs.offsets.data(), p.pairs.neighbors.data(), p.pairs.shifts.data(), p.n,
            atoms.data(), to.data(), changes.data());
        if (first.empty()) first = changes;
        check(changes == first, "changes of single atoms are the same for any thread count");
    }
}

// The Monte Carlo of changes of element, with a number held: the same atoms and
// energies for any thread count, the energy kept that of the species.
void changes(const Pairs& p, int types, double reach, const mdapy::monte_carlo::MakeEnergy& make) {
    const mdapy::monte_carlo::Weights weights{{0.0, 0.1}, {0.0, 0.01}, {0.0, 0.3 * p.n}};
    std::vector<std::int32_t> first;
    std::int64_t first_accepted = 0;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        mdapy::monte_carlo::ChangeChain chain(
            types, reach, make, p.n, p.species.data(), p.positions.data(), p.matrix,
            p.pairs.offsets.data(), p.pairs.neighbors.data(), p.pairs.shifts.data(), {0, 1},
            nullptr, 3);
        chain.set_size(64);  // many overlap, so that the claims are contested
        const double before = chain.energy();
        const mdapy::monte_carlo::ChangeCounts counts = chain.run(200, 0, 0.1, weights);
        check(counts.attempted < counts.drawn && counts.accepted > 0,
              "changes are dropped, and some accepted");
        check(std::abs(chain.energy() - before - counts.energy) < 1e-7,
              "the changes of element add up to that of the energy");
        if (first.empty()) {
            first = chain.members();
            first_accepted = counts.accepted;
        }
        check(chain.members() == first && counts.accepted == first_accepted,
              "changes of element are the same for any thread count");
    }
}

// Rounds of atoms that come and go, species 1 of a potential whose last is nothing,
// from places half of which are free: the same for any thread count.
template <class Swaps, class Model>
void exchanges(const Pairs& p, const Model& model, double reach) {
    const Model with = mdapy::monte_carlo::with_nothing(model);
    const mdapy::monte_carlo::MakeEnergy make = [&](const mdapy::monte_carlo::Rows& rows) {
        std::unique_ptr<mdapy::monte_carlo::SwapEnergy> energy;
        if constexpr (std::is_same_v<Swaps, mdapy::monte_carlo::EamSwaps>) {
            energy = std::make_unique<Swaps>(with, rows);
        } else {
            energy = std::make_unique<Swaps>(with, rows, p.positions.data(), p.matrix,
                                             p.pairs.offsets.data(), p.pairs.neighbors.data(),
                                             p.pairs.shifts.data());
        }
        energy->set_nothing(2);
        return energy;
    };
    std::vector<std::int32_t> species = p.species;
    std::vector<std::uint8_t> points(species.size());
    for (std::size_t i = 0; i < species.size(); ++i) {
        points[i] = species[i] == 1;
        if (points[i] != 0 && i % 4 < 2) species[i] = 2;
    }
    const double origin[3] = {0.0, 0.0, 0.0};
    const bool pbc[3] = {true, true, true};
    std::vector<std::int32_t> first;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        mdapy::monte_carlo::ExchangeChain chain(
            3, reach, make, p.n, species.data(), p.positions.data(), p.matrix, origin, pbc,
            p.pairs.offsets.data(), p.pairs.neighbors.data(), p.pairs.shifts.data(), 1,
            points.data(), 3);
        double energy = chain.energy();
        std::int64_t made = 0;
        for (std::uint64_t round = 0; round < 3; ++round) {
            const auto counts = chain.round(round, 1.0, 0.0, 0.5);
            energy += counts.energy;
            made += counts.inserted + counts.removed;
        }
        check(made > 0, "atoms come and go");
        check(std::abs(chain.energy() - energy) < 1e-7,
              "the changes of the atoms that come and go add up to that of the energy");
        if (first.empty()) first = chain.species();
        check(chain.species() == first, "atoms come and go alike for any thread count");
    }
}

void calculators() {
    // EAM with smooth analytic tables
    const double cutoff = 4.5;
    const Pairs p = alloy_pairs(cutoff);
    mdapy::calculators::EamPotential eam;
    eam.elements = 2;
    eam.cutoff = cutoff;
    const int nr = 500, nrho = 500;
    const double dr = 0.01, drho = 0.05;
    eam.rho_max = (nrho - 1) * drho;
    for (int e = 0; e < 2; ++e) {
        std::vector<double> f(nrho), rho(nr);
        for (int k = 0; k < nrho; ++k) {
            f[k] = -std::sqrt(k * drho + 0.1 * e);
        }
        for (int k = 0; k < nr; ++k) {
            const double r = k * dr;
            rho[k] = r < cutoff ? (1.0 + e) * std::exp(-r) * (cutoff - r) * (cutoff - r) : 0.0;
        }
        eam.embedding.emplace_back(f.data(), nrho, drho);
        eam.density.emplace_back(rho.data(), nr, dr);
    }
    for (int k = 0; k < 3; ++k) {
        std::vector<double> z(nr);
        for (int m = 0; m < nr; ++m) {
            const double r = m * dr;
            z[m] = r < cutoff ? (1.0 + 0.1 * k) * std::exp(-2.0 * r) * (cutoff - r) : 0.0;
        }
        eam.pair.emplace_back(z.data(), nr, dr);
    }
    const auto chain_of = [&](int types, double reach, const auto& make, double max_distance) {
        return mdapy::monte_carlo::SwapChain(
            types, reach, make, p.n, p.species.data(), p.positions.data(), p.matrix,
            p.pairs.offsets.data(), p.pairs.neighbors.data(), p.pairs.shifts.data(), {{0, 1}},
            nullptr, 3, max_distance);
    };
    const mdapy::monte_carlo::MakeEnergy of_eam = [&](const mdapy::monte_carlo::Rows& rows) {
        return std::make_unique<mdapy::monte_carlo::EamSwaps>(eam, rows);
    };
    swaps([&](double max_distance) {
        return chain_of(eam.elements, eam.cutoff, of_eam, max_distance);
    });
    singles(p, eam.cutoff, of_eam);
    changes(p, eam.elements, eam.cutoff, of_eam);
    exchanges<mdapy::monte_carlo::EamSwaps>(p, eam, eam.cutoff);

    // NEP with random parameters and ZBL
    mdapy::calculators::NepModel nep;
    nep.types = 2;
    nep.n_radial = 4;
    nep.n_angular = 3;
    nep.k_radial = 6;
    nep.k_angular = 5;
    nep.l_max = 4;
    nep.four_body = true;
    nep.five_body = true;
    nep.neurons = 5;
    nep.dim = nep.n_radial + 1 + (nep.n_angular + 1) * (nep.l_max + 2);
    std::mt19937_64 random(7);
    std::normal_distribution<double> normal(0.0, 0.3);
    auto fill = [&](std::vector<double>& v, std::size_t size) {
        v.resize(size);
        for (double& x : v) {
            x = normal(random);
        }
    };
    nep.rc_radial = {4.5, 4.0};
    nep.rc_angular = {3.5, 3.0};
    fill(nep.w0, 2 * 5 * static_cast<std::size_t>(nep.dim));
    fill(nep.b0, 10);
    fill(nep.w1, 10);
    fill(nep.c_radial, 4 * 5 * 7);
    fill(nep.c_angular, 4 * 4 * 6);
    nep.q_scaler.assign(static_cast<std::size_t>(nep.dim), 0.5);
    for (int pair = 0; pair < 4; ++pair) {
        const double row[12] = {1.0, 2.0, 14.4 * 29 * 28, 2.1 * 4.3, 0.18175, 3.1998,
                                0.50986, 0.94229, 0.28022, 0.4029, 0.02817, 0.20162};
        nep.zbl.insert(nep.zbl.end(), row, row + 12);
    }
    nep.prepare();
    const mdapy::monte_carlo::MakeEnergy of_nep = [&](const mdapy::monte_carlo::Rows& rows) {
        return std::make_unique<mdapy::monte_carlo::NepSwaps>(
            nep, rows, p.positions.data(), p.matrix, p.pairs.offsets.data(),
            p.pairs.neighbors.data(), p.pairs.shifts.data());
    };
    swaps([&](double max_distance) {
        return chain_of(nep.types, nep.cutoff(), of_nep, max_distance);
    });
    singles(p, nep.cutoff(), of_nep);
    changes(p, nep.types, nep.cutoff(), of_nep);
    exchanges<mdapy::monte_carlo::NepSwaps>(p, nep, nep.cutoff());

    const std::size_t n = static_cast<std::size_t>(p.n);
    std::vector<double> first[2][3];
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        std::vector<double> results[2][3];
        for (int c = 0; c < 2; ++c) {
            results[c][0].resize(n);
            results[c][1].resize(3 * n);
            results[c][2].resize(9 * n);
        }
        const mdapy::neighbor::NeighborPairs& q = p.pairs;
        mdapy::calculators::compute_eam(eam, p.n, p.species.data(), p.positions.data(), p.matrix,
                                        q.offsets.data(), q.neighbors.data(), q.shifts.data(),
                                        results[0][0].data(), results[0][1].data(),
                                        results[0][2].data());
        std::vector<double> full(static_cast<std::size_t>(n) * nep.dim);
        std::vector<double> alone(static_cast<std::size_t>(n) * nep.dim);
        mdapy::calculators::compute_nep(nep, p.n, p.species.data(), p.positions.data(), p.matrix,
                                        q.offsets.data(), q.neighbors.data(), q.shifts.data(),
                                        results[1][0].data(), results[1][1].data(),
                                        results[1][2].data(), full.data());
        mdapy::calculators::compute_nep(nep, p.n, p.species.data(), p.positions.data(), p.matrix,
                                        q.offsets.data(), q.neighbors.data(), q.shifts.data(),
                                        nullptr, nullptr, nullptr, alone.data());
        check(alone == full, "NEP descriptors alone are those of the full computation");
        for (int c = 0; c < 2; ++c) {
            if (threads == kThreads[0]) {
                for (int k = 0; k < 3; ++k) {
                    first[c][k] = results[c][k];
                }
            }
            check(results[c][0] == first[c][0] && results[c][1] == first[c][1] &&
                      results[c][2] == first[c][2],
                  c == 0 ? "EAM gives the same results for any thread count"
                         : "NEP gives the same results for any thread count");
        }
    }
    // each pair once on one thread, and rows in its order on any number
    const auto summed = [&](const mdapy::calculators::OncePairs& q, bool once) {
        std::vector<double> e(n), f(3 * n), w(9 * n);
        mdapy::calculators::compute_eam(eam, p.n, p.species.data(), p.positions.data(), p.matrix,
                                        q.offsets.data(), q.neighbors.data(), q.shifts.data(),
                                        e.data(), f.data(), w.data(), {}, false, once);
        e.insert(e.end(), f.begin(), f.end());
        e.insert(e.end(), w.begin(), w.end());
        return e;
    };
    const auto half = summed(
        mdapy::calculators::later_halves(p.n, p.pairs.offsets.data(), p.pairs.neighbors.data(),
                                         p.pairs.shifts.data()),
        true);
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        const auto rows =
            mdapy::calculators::rows_in_order(p.n, p.pairs.offsets.data(),
                                              p.pairs.neighbors.data(), p.pairs.shifts.data());
        check(summed(rows, false) == half, "EAM of each pair once is that of the rows in order");
    }
    many_frames(nep);
    classic_potentials(p, eam);
}

// Lennard-Jones, Tersoff, Stillinger-Weber, ADP and MEAM on the alloy: the
// same results for any thread count.
void classic_potentials(const Pairs& p, const mdapy::calculators::EamPotential& eam) {
    namespace c = mdapy::calculators;
    c::PairPotential lj;
    lj.species = 2;
    lj.cutoff = 4.5;
    lj.cutsq.assign(4, 4.5 * 4.5);
    lj.offset.assign(4, 0.0);
    for (int k = 0; k < 4; ++k) {
        const double e = 0.01 * (1 + k), s = 2.3 + 0.05 * k;
        const double row[4] = {48 * e * std::pow(s, 12.0), 24 * e * std::pow(s, 6.0),
                               4 * e * std::pow(s, 12.0), 4 * e * std::pow(s, 6.0)};
        lj.coefficients.insert(lj.coefficients.end(), row, row + 4);
    }
    // Si of Tersoff, its triplets alike, cut off at 3 Å
    std::vector<double> rows;
    for (int t = 0; t < 8; ++t) {
        const double row[14] = {3.0,   1.0,  0.0,   1.0039e5, 16.217, -0.59825 + 0.01 * t, 0.78734,
                                1.1e-6, 1.7322, 471.18, 2.85,   0.15,  2.4799, 1830.8};
        rows.insert(rows.end(), row, row + 14);
    }
    const c::TersoffPotential tersoff = c::make_tersoff(2, rows.data());
    // Si of Stillinger and Weber, cos theta0 apart between the triplets
    rows.clear();
    for (int t = 0; t < 8; ++t) {
        const double row[11] = {2.1683, 2.0951, 1.8, 21.0, 1.2, -1.0 / 3.0 + 0.01 * t,
                                7.049556277, 0.6022245584, 4.0, 0.0, 0.0};
        rows.insert(rows.end(), row, row + 11);
    }
    const c::StillingerWeberPotential sw = c::make_stillinger_weber(2, rows.data());
    // ADP: the EAM with dipoles and quadrupoles
    c::AdpPotential adp;
    adp.elements = 2;
    adp.cutoff = eam.cutoff;
    adp.embedding = eam.embedding;
    adp.density = eam.density;
    adp.pair = eam.pair;
    const int nr = 500;
    const double dr = 0.01;
    for (int k = 0; k < 3; ++k) {
        std::vector<double> u(nr), w(nr);
        for (int m = 0; m < nr; ++m) {
            const double r = m * dr, f = r < adp.cutoff ? (adp.cutoff - r) * (adp.cutoff - r) : 0.0;
            u[m] = 0.01 * (1 + k) * std::exp(-r) * f;
            w[m] = -0.005 * (1 + k) * std::exp(-r) * f;
        }
        adp.dipole.emplace_back(u.data(), nr, dr);
        adp.quadrupole.emplace_back(w.data(), nr, dr);
    }
    // MEAM of two fcc elements, partly screened, a smooth pair table
    c::MeamPotential meam;
    meam.elements = 2;
    meam.rc = 3.5;
    meam.cutoff = 3.7;
    meam.nr = 400;
    meam.dr = 1.1 * meam.rc / meam.nr;
    for (int row = 0; row < 17; ++row) {
        for (int e = 0; e < 2; ++e) {
            const double values[17] = {1.0, 3.6, 2.2, 6.0, 2.2, 3.1, 2.5, 2.9, 1.07, 3.5,
                                       2.5 + 0.05 * e, 12.0, 12.0, 3.0, 0.0, 0.0, 0.0};
            meam.element.push_back(values[row]);
        }
    }
    meam.ebound.assign(4, 2.8 * 2.8 / (4.0 * 1.8));
    meam.cmin.assign(8, 0.8);
    meam.cmax.assign(8, 2.8);
    for (int pair = 0; pair < 3; ++pair) {
        std::vector<double> phi(static_cast<std::size_t>(meam.nr)), s1(phi.size()), s2(phi.size()),
            s3(phi.size());
        for (int m = 0; m < meam.nr; ++m) {
            const double r = m * meam.dr;
            phi[static_cast<std::size_t>(m)] = (0.2 + 0.05 * pair) * std::exp(-1.5 * (r - 2.5)) - 0.4 * std::exp(-0.75 * (r - 2.5));
        }
        for (int m = 0; m + 1 < meam.nr; ++m) {
            s1[static_cast<std::size_t>(m)] = phi[static_cast<std::size_t>(m + 1)] - phi[static_cast<std::size_t>(m)];
        }
        meam.table.insert(meam.table.end(), phi.begin(), phi.end());
        meam.table.insert(meam.table.end(), s1.begin(), s1.end());
        meam.table.insert(meam.table.end(), s2.begin(), s2.end());
        meam.table.insert(meam.table.end(), s3.begin(), s3.end());
        for (std::size_t m = 0; m < phi.size(); ++m) {
            s1[m] /= meam.dr;
        }
        meam.table.insert(meam.table.end(), s1.begin(), s1.end());
        meam.table.insert(meam.table.end(), s2.begin(), s2.end());
        meam.table.insert(meam.table.end(), s3.begin(), s3.end());
        const double* built = meam.table.data() + meam.table.size() - 7 * phi.size();
        for (std::size_t m = 0; m < phi.size(); ++m) {
            for (std::size_t row = 0; row < 7; ++row) {
                meam.knots.push_back(built[row * phi.size() + m]);
            }
        }
    }

    const std::size_t n = static_cast<std::size_t>(p.n);
    const mdapy::neighbor::NeighborPairs& q = p.pairs;
    const char* names[5] = {"Lennard-Jones", "Tersoff", "Stillinger-Weber", "ADP", "MEAM"};
    std::vector<double> first[5][3];
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        std::vector<double> results[5][3];
        for (int k = 0; k < 5; ++k) {
            results[k][0].resize(n);
            results[k][1].resize(3 * n);
            results[k][2].resize(9 * n);
        }
        const auto args = [&](int k) { return std::make_tuple(results[k][0].data(), results[k][1].data(), results[k][2].data()); };
        auto [e0, f0, w0] = args(0);
        c::compute_pair(lj, p.n, p.species.data(), p.positions.data(), p.matrix, q.offsets.data(),
                        q.neighbors.data(), q.shifts.data(), e0, f0, w0);
        auto [e1, f1, w1] = args(1);
        c::compute_tersoff(tersoff, p.n, p.species.data(), p.positions.data(), p.matrix,
                           q.offsets.data(), q.neighbors.data(), q.shifts.data(), e1, f1, w1);
        auto [e2, f2, w2] = args(2);
        c::compute_stillinger_weber(sw, p.n, p.species.data(), p.positions.data(), p.matrix,
                                    q.offsets.data(), q.neighbors.data(), q.shifts.data(), e2, f2,
                                    w2);
        auto [e3, f3, w3] = args(3);
        c::compute_adp(adp, p.n, p.species.data(), p.positions.data(), p.matrix, q.offsets.data(),
                       q.neighbors.data(), q.shifts.data(), e3, f3, w3);
        auto [e4, f4, w4] = args(4);
        c::compute_meam(meam, p.n, p.species.data(), p.positions.data(), p.matrix,
                        q.offsets.data(), q.neighbors.data(), q.shifts.data(), e4, f4, w4);
        for (int k = 0; k < 5; ++k) {
            if (threads == kThreads[0]) {
                for (int m = 0; m < 3; ++m) {
                    first[k][m] = results[k][m];
                }
            }
            check(results[k][0] == first[k][0] && results[k][1] == first[k][1] &&
                      results[k][2] == first[k][2],
                  (std::string(names[k]) + " gives the same results for any thread count").c_str());
        }
    }
}

// Many small frames, a frame on a thread: the same for any thread count, and
// each frame as it is alone.
void many_frames(const mdapy::calculators::NepModel& nep) {
    std::mt19937_64 random(11);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::vector<std::int64_t> starts = {0};
    std::vector<double> positions, matrices, origins, radii;
    std::vector<std::int32_t> species;
    std::vector<char> flags;  // pbc as bytes: std::vector<bool> has no data()
    for (int k = 0; k < 60; ++k) {
        const int n = k % 7 == 0 ? 1 : 5 + k % 30;
        const double side = 4.0 + 0.1 * k;
        const double matrix[9] = {side, 0.0, 0.0, 0.3, side, 0.0, 0.0, 0.2, side};
        for (int i = 0; i < n; ++i) {
            const double f[3] = {uniform(random), uniform(random), uniform(random)};
            for (int e = 0; e < 3; ++e) {
                positions.push_back(f[0] * matrix[e] + f[1] * matrix[3 + e] + f[2] * matrix[6 + e]);
            }
            species.push_back(i % 2);
            radii.push_back(1.2 + 0.1 * (i % 3));
        }
        starts.push_back(starts.back() + n);
        matrices.insert(matrices.end(), matrix, matrix + 9);
        origins.insert(origins.end(), {0.0, 0.0, 0.0});
        flags.insert(flags.end(), {1, 1, static_cast<char>(k % 2)});
    }
    mdapy::neighbor::Frames frames;
    frames.count = 60;
    frames.starts = starts.data();
    frames.positions = positions.data();
    frames.matrices = matrices.data();
    frames.origins = origins.data();
    frames.pbc = reinterpret_cast<const bool*>(flags.data());
    const std::size_t n = species.size(), dim = static_cast<std::size_t>(nep.dim);
    std::vector<double> first[5];
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        std::vector<double> found[5] = {std::vector<double>(n), std::vector<double>(3 * n),
                                        std::vector<double>(9 * 60), std::vector<double>(dim * 60),
                                        mdapy::neighbor::closest_pairs(frames, radii.data(), 0.8)};
        mdapy::calculators::compute_nep_frames(nep, frames, species.data(), 4.5, found[0].data(),
                                               found[1].data(), found[2].data(), nullptr);
        mdapy::calculators::compute_nep_frames(nep, frames, species.data(), 4.5, nullptr, nullptr,
                                               nullptr, found[3].data());
        if (threads == kThreads[0]) {
            for (int c = 0; c < 5; ++c) {
                first[c] = found[c];
            }
        }
        bool same = true;
        for (int c = 0; c < 5; ++c) {
            same = same && std::memcmp(found[c].data(), first[c].data(), found[c].size() * sizeof(double)) == 0;
        }
        check(same, "many frames give the same results for any thread count");
    }
    // a frame alone
    const std::int64_t k = 9, s = starts[k], count = starts[k + 1] - starts[k];
    const mdapy::neighbor::NeighborPairs pairs = frames.pairs(k, 4.5);
    std::vector<double> e(count), f(3 * count), w(9 * count);
    mdapy::calculators::compute_nep(nep, count, species.data() + s, positions.data() + 3 * s,
                                    matrices.data() + 9 * k, pairs.offsets.data(),
                                    pairs.neighbors.data(), pairs.shifts.data(), e.data(), f.data(),
                                    w.data(), nullptr);
    check(std::memcmp(e.data(), first[0].data() + s, e.size() * sizeof(double)) == 0 &&
              std::memcmp(f.data(), first[1].data() + 3 * s, f.size() * sizeof(double)) == 0,
          "a frame of many is computed as it is alone");
}

void structure_identification() {
    // a jittered fcc crystal: some atoms stay fcc, others do not
    const int cells = 6;
    const double a = 3.6;
    const double matrix[9] = {cells * a, 0.0, 0.0, 0.0, cells * a, 0.0, 0.0, 0.0, cells * a};
    const double origin[3] = {0.0, 0.0, 0.0};
    const bool pbc[3] = {true, true, true};
    const double basis[4][3] = {{0, 0, 0}, {0.5, 0.5, 0}, {0.5, 0, 0.5}, {0, 0.5, 0.5}};
    std::mt19937_64 random(9);
    std::normal_distribution<double> jitter(0.0, 0.12);
    std::vector<double> positions;
    for (int x = 0; x < cells; ++x) {
        for (int y = 0; y < cells; ++y) {
            for (int z = 0; z < cells; ++z) {
                for (const auto& b : basis) {
                    positions.push_back((x + b[0]) * a + jitter(random));
                    positions.push_back((y + b[1]) * a + jitter(random));
                    positions.push_back((z + b[2]) * a + jitter(random));
                }
            }
        }
    }
    const auto n = static_cast<std::int64_t>(positions.size() / 3);
    const mdapy::neighbor::NeighborPairs pairs =
        mdapy::neighbor::build(positions.data(), n, matrix, origin, pbc, 3.07);
    // the list read where it is, and the same with a cutoff, as within keeps it
    const mdapy::neighbor::ListView all{positions.data(),        matrix,
                                        pairs.offsets.data(),    pairs.neighbors.data(),
                                        pairs.shifts.data(),     pairs.distances.data()};
    mdapy::neighbor::ListView within = all;
    within.cutoff = 3.07;
    // a wider list with the 14 nearest neighbors of every atom first, nearest
    // first, sorted in place: in the order order_by_distance gives
    mdapy::neighbor::NeighborPairs wide =
        mdapy::neighbor::build(positions.data(), n, matrix, origin, pbc, 4.2);
    std::vector<std::int64_t> nearest_order, nearest_offsets;
    mdapy::neighbor::order_by_distance(positions.data(), n, wide.offsets.data(),
                                       wide.neighbors.data(), wide.shifts.data(), matrix, 14,
                                       nearest_order, nearest_offsets);
    const std::vector<mdapy::index_t> unsorted(wide.neighbors.begin(), wide.neighbors.end());
    const std::vector<double> unsorted_distances(wide.distances.begin(), wide.distances.end());
    mdapy::neighbor::sort_nearest(positions.data(), n, wide.offsets.data(), wide.neighbors.data(),
                                  wide.shifts.data(), wide.distances.data(), matrix, 14);
    bool in_order = true;
    for (std::int64_t i = 0; i < n; ++i) {
        for (std::int64_t q = 0; q < 14; ++q) {
            const std::int64_t p = nearest_order[nearest_offsets[i] + q];
            in_order = in_order && wide.neighbors[wide.offsets[i] + q] == unsorted[p] &&
                       wide.distances[wide.offsets[i] + q] == unsorted_distances[p];
        }
    }
    check(in_order, "a list sorted in place has the nearest neighbors of order_by_distance");
    const auto nearest = [&](std::int64_t count) {
        return mdapy::neighbor::ListView{positions.data(),       matrix,
                                         wide.offsets.data(),    wide.neighbors.data(),
                                         wide.shifts.data(),     wide.distances.data(),
                                         count};
    };
    std::vector<double> masses(static_cast<std::size_t>(n)), velocities(3 * static_cast<std::size_t>(n));
    std::normal_distribution<double> thermal(0.0, 3.0);
    for (std::int64_t i = 0; i < n; ++i) {
        masses[i] = i % 2 == 0 ? 63.5 : 58.7;
        for (int e = 0; e < 3; ++e) {
            velocities[3 * i + e] = thermal(random);
        }
    }
    std::vector<double> first_temperature, first_searched, first_searched_temperature;
    std::vector<std::int8_t> first_types, first_water, first_aja;
    std::vector<std::int32_t> first_solid;
    std::vector<double> first_turned;
    std::vector<double> first_csp, first_q, first_entropy, first_factor, first_modes;
    std::vector<double> first_cnp;
    std::vector<double> first_volumes, first_areas, first_vertices;
    std::vector<double> first_strain;
    std::vector<std::int64_t> first_angles, first_histogram;
    std::vector<std::int32_t> first_images;
    const std::vector<int> degrees = {4, 6, 12};
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        std::vector<std::int8_t> types(static_cast<std::size_t>(n));
        std::vector<double> csp(static_cast<std::size_t>(n));
        mdapy::identify::common_neighbor_analysis(within, n, types.data());
        std::vector<std::int8_t> searched_types(static_cast<std::size_t>(n));
        mdapy::identify::common_neighbor_analysis_search(positions.data(), n, matrix, origin, pbc,
                                                         3.07, searched_types.data());
        check(searched_types == types, "common neighbor analysis on the grid is that of the list");
        mdapy::neighbor::ListView first_eight = all;
        first_eight.count = 8;
        mdapy::identify::centro_symmetry(first_eight, n, 8, csp.data());
        std::vector<double> cnp(static_cast<std::size_t>(n));
        mdapy::identify::common_neighbor_parameter(all, n, 3.07, cnp.data());
        if (threads == kThreads[0]) {
            first_cnp = cnp;
        }
        check(cnp == first_cnp, "the common neighbor parameter is the same for any thread count");
        std::vector<double> searched_cnp(static_cast<std::size_t>(n));
        mdapy::identify::common_neighbor_parameter_search(positions.data(), n, matrix, origin, pbc,
                                                          3.07, searched_cnp.data());
        bool cnp_near = true;
        for (std::int64_t i = 0; i < n; ++i) {
            cnp_near = cnp_near &&
                       std::abs(searched_cnp[i] - cnp[i]) <= 1e-12 * std::abs(cnp[i]) + 1e-12;
        }
        check(cnp_near, "the common neighbor parameter on the grid is that of the list");
        std::vector<double> temperature(static_cast<std::size_t>(n));
        mdapy::analysis::atomic_temperature(all, n, masses.data(), velocities.data(), 1.0, 1.0,
                                            temperature.data());
        if (threads == kThreads[0]) {
            first_temperature = temperature;
        }
        check(temperature == first_temperature,
              "the atomic temperature is the same for any thread count");
        std::vector<double> searched_temperature(static_cast<std::size_t>(n));
        mdapy::analysis::atomic_temperature_search(positions.data(), n, matrix, origin, pbc, 3.07,
                                                   masses.data(), velocities.data(), 1.0, 1.0,
                                                   searched_temperature.data());
        if (threads == kThreads[0]) {
            first_searched_temperature = searched_temperature;
        }
        bool near = searched_temperature == first_searched_temperature;
        for (std::int64_t i = 0; i < n; ++i) {
            near = near && std::abs(searched_temperature[i] - temperature[i]) <=
                               1e-12 * std::abs(temperature[i]);
        }
        check(near, "the atomic temperature on the grid is the same for any thread count");
        std::vector<double> q(static_cast<std::size_t>(n) * degrees.size());
        mdapy::analysis::steinhardt(all, n, pairs.distances.data(), degrees, true, q.data());
        std::vector<std::int8_t> water(static_cast<std::size_t>(n));
        mdapy::identify::chill_plus(all, n, water.data());
        if (threads == kThreads[0]) {
            first_water = water;
        }
        check(water == first_water, "CHILL+ gives the same types for any thread count");
        std::vector<std::int8_t> aja(static_cast<std::size_t>(n));
        mdapy::identify::ackland_jones(nearest(14), n, aja.data());
        if (threads == kThreads[0]) {
            first_aja = aja;
        }
        check(aja == first_aja && std::count(aja.begin(), aja.end(), mdapy::identify::kFcc) > 0,
              "Ackland-Jones gives the same types for any thread count, some of them fcc");
        // the nearest neighbors found as the analyses go give what the list gives
        std::vector<std::int8_t> found_types(static_cast<std::size_t>(n)),
            listed_types(static_cast<std::size_t>(n));
        mdapy::identify::ackland_jones_nearest(positions.data(), n, matrix, origin, pbc, 14,
                                               found_types.data());
        check(found_types == aja, "Ackland-Jones finds the nearest neighbors as the list has them");
        mdapy::identify::common_neighbor_analysis(nearest(14), n, listed_types.data());
        mdapy::identify::common_neighbor_analysis_nearest(positions.data(), n, matrix, origin,
                                                          pbc, 14, found_types.data());
        check(found_types == listed_types,
              "adaptive common neighbor analysis finds the nearest neighbors as the list has them");
        std::vector<double> listed_csp(static_cast<std::size_t>(n)),
            found_csp(static_cast<std::size_t>(n));
        mdapy::identify::centro_symmetry(nearest(8), n, 8, listed_csp.data());
        mdapy::identify::centro_symmetry_nearest(positions.data(), n, matrix, origin, pbc, 8,
                                                 found_csp.data());
        check(found_csp == listed_csp,
              "the centro-symmetry parameter finds the nearest neighbors as the list has them");
        std::vector<double> listed_q(static_cast<std::size_t>(n) * degrees.size()),
            found_q(listed_q.size());
        mdapy::analysis::steinhardt(nearest(12), n, nullptr, degrees, false, listed_q.data());
        mdapy::analysis::steinhardt_nearest(positions.data(), n, matrix, origin, pbc, 12, degrees,
                                            found_q.data());
        check(found_q == listed_q,
              "Steinhardt parameters find the nearest neighbors as the list has them");
        std::vector<double> turned(degrees.size() * 20), squares(degrees.size());
        std::vector<std::int64_t> apart(20);
        mdapy::analysis::bond_correlation(nearest(12), n, nullptr, degrees, positions.data(),
                                          matrix, origin, pbc, 8.0, 20, turned.data(),
                                          apart.data(), squares.data());
        if (threads == kThreads[0]) {
            first_turned = turned;
        }
        check(turned == first_turned,
              "the correlation of bond orientations is the same for any thread count");
        std::vector<std::int32_t> solid(static_cast<std::size_t>(n));
        mdapy::analysis::solid_bonds(nearest(12), n, nullptr, 6, 0.7, solid.data());
        if (threads == kThreads[0]) {
            first_solid = solid;
        }
        check(solid == first_solid && solid[0] > 0,
              "the solid-like bonds are the same for any thread count, some of them found");
        std::vector<std::int8_t> diamond(static_cast<std::size_t>(n));
        mdapy::identify::identify_diamond(nearest(4), n, diamond.data());
        check(diamond == std::vector<std::int8_t>(static_cast<std::size_t>(n), 0),
              "no atom of fcc is diamond");
        std::vector<double> entropy(static_cast<std::size_t>(n));
        mdapy::analysis::pair_entropy(all, n, 3.07, 0.2, 0.08, entropy.data());
        if (threads == kThreads[0]) {
            first_entropy = entropy;
        }
        check(entropy == first_entropy, "the pair entropy is the same for any thread count");
        std::vector<double> searched(static_cast<std::size_t>(n));
        mdapy::analysis::pair_entropy_search(positions.data(), n, matrix, origin, pbc, 3.07, 0.2,
                                             0.08, searched.data());
        if (threads == kThreads[0]) {
            first_searched = searched;
        }
        bool close = searched == first_searched;
        for (std::int64_t i = 0; i < n; ++i) {
            close = close && std::abs(searched[i] - entropy[i]) <= 1e-12 * std::abs(entropy[i]);
        }
        check(close, "the pair entropy on the grid is the same for any thread count and as listed");
        const std::vector<std::int32_t> species(static_cast<std::size_t>(n), 0);
        const std::vector<std::int64_t> histogram = mdapy::analysis::pair_histogram(
            positions.data(), n, matrix, origin, pbc, 6.0, 60, species.data(), 1);
        // the neighbors within 3.07 counted on the grid are those of the list
        std::vector<std::int64_t> counted(static_cast<std::size_t>(n));
        const double limit = 3.07;
        mdapy::analysis::count_neighbors(positions.data(), n, matrix, origin, pbc,
                                         species.data(), 1, &limit, false, counted.data());
        bool counts_match = true;
        for (std::int64_t i = 0; i < n; ++i) {
            counts_match = counts_match && counted[i] == pairs.offsets[i + 1] - pairs.offsets[i];
        }
        check(counts_match, "neighbors counted on the grid are those of the list");
        std::vector<std::int64_t> counted_listed(static_cast<std::size_t>(n));
        mdapy::analysis::count_neighbors_list(n, pairs.offsets.data(), pairs.neighbors.data(),
                                              pairs.distances.data(), species.data(), 1, &limit,
                                              counted_listed.data());
        check(counted_listed == counted, "neighbors counted from a list are those of the grid");
        // a wider list: its histogram is that of the grid, and the pairs of it
        // within 3.07 are those of a search within 3.07
        const mdapy::neighbor::NeighborPairs longer =
            mdapy::neighbor::build(positions.data(), n, matrix, origin, pbc, 6.5);
        check(mdapy::analysis::pair_histogram_list(n, longer.offsets.data(), longer.neighbors.data(),
                                                   longer.distances.data(), 6.0, 60,
                                                   species.data(), 1) == histogram,
              "the pair histogram of a list is that of the grid");
        const mdapy::neighbor::NeighborPairs cut = mdapy::neighbor::within(
            n, longer.offsets.data(), longer.neighbors.data(), longer.shifts.data(),
            longer.distances.data(), nullptr, 1, &limit);
        check(cut.offsets == pairs.offsets, "the pairs of a list within a cutoff are found");
        // the wider list read with the cutoff gives what the list of the cutoff gives
        mdapy::neighbor::ListView wider{positions.data(),       matrix,
                                        longer.offsets.data(),  longer.neighbors.data(),
                                        longer.shifts.data(),   longer.distances.data()};
        wider.cutoff = 3.07;
        std::vector<std::int8_t> wider_types(static_cast<std::size_t>(n));
        mdapy::identify::common_neighbor_analysis(wider, n, wider_types.data());
        std::vector<double> wider_entropy(static_cast<std::size_t>(n)),
            wider_temperature(static_cast<std::size_t>(n));
        mdapy::analysis::pair_entropy(wider, n, 3.07, 0.2, 0.08, wider_entropy.data());
        mdapy::analysis::atomic_temperature(wider, n, masses.data(), velocities.data(), 1.0, 1.0,
                                            wider_temperature.data());
        bool wider_close = wider_types == types;
        for (std::int64_t i = 0; i < n; ++i) {
            wider_close = wider_close &&
                          std::abs(wider_entropy[i] - entropy[i]) <= 1e-12 * std::abs(entropy[i]) &&
                          std::abs(wider_temperature[i] - temperature[i]) <=
                              1e-12 * std::abs(temperature[i]);
        }
        check(wider_close, "a wider list read with a cutoff gives what the list of it gives");
        // the sorted wider list stops at the first sorted pair beyond the cutoff
        mdapy::neighbor::ListView ordered = nearest(0);
        ordered.sorted = 14;
        ordered.cutoff = 3.07;
        std::vector<std::int8_t> ordered_types(static_cast<std::size_t>(n));
        mdapy::identify::common_neighbor_analysis(ordered, n, ordered_types.data());
        std::vector<double> ordered_temperature(static_cast<std::size_t>(n));
        mdapy::analysis::atomic_temperature(ordered, n, masses.data(), velocities.data(), 1.0,
                                            1.0, ordered_temperature.data());
        bool same_set = ordered_types == types;
        for (std::int64_t i = 0; i < n; ++i) {
            same_set = same_set && std::abs(ordered_temperature[i] - temperature[i]) <=
                                       1e-12 * std::abs(temperature[i]);
        }
        check(same_set, "a sorted list read with a cutoff stops where the cutoff ends its pairs");
        // clusters of bonds shorter than 2.6, on the grid and from the list
        const double bond = 2.6;
        const mdapy::neighbor::NeighborPairs bonded =
            mdapy::neighbor::build(positions.data(), n, matrix, origin, pbc, bond);
        std::vector<std::int64_t> listed(static_cast<std::size_t>(n)),
            searched_clusters(static_cast<std::size_t>(n)), listed_sizes(static_cast<std::size_t>(n)),
            searched_sizes(static_cast<std::size_t>(n));
        std::vector<std::int32_t> listed_images(3 * static_cast<std::size_t>(n)),
            searched_images(3 * static_cast<std::size_t>(n));
        std::vector<std::uint8_t> listed_spanning(static_cast<std::size_t>(n)),
            searched_spanning(static_cast<std::size_t>(n));
        const mdapy::neighbor::ListView bonds{positions.data(),         matrix,
                                              bonded.offsets.data(),    bonded.neighbors.data(),
                                              bonded.shifts.data(),     bonded.distances.data()};
        const std::int64_t listed_count =
            mdapy::analysis::clusters(bonds, n, listed.data(), listed_sizes.data(),
                                      listed_images.data(), listed_spanning.data());
        const std::int64_t searched_count = mdapy::analysis::clusters_search(
            positions.data(), n, matrix, origin, pbc, species.data(), 1, &bond, false,
            searched_clusters.data(), searched_sizes.data(), searched_images.data(),
            searched_spanning.data());
        check(listed_count == searched_count && listed == searched_clusters &&
                  listed_sizes == searched_sizes && listed_spanning == searched_spanning,
              "clusters on the grid are those of the list for any thread count");
        if (threads == kThreads[0]) {
            first_images = searched_images;
        }
        check(searched_images == first_images,
              "the images of the clusters on the grid are the same for any thread count");
        // bond angles on the grid and from the list
        std::vector<std::int64_t> listed_angles(90), searched_angles(90);
        mdapy::analysis::bond_angles(bonds, n, species.data(), 1, 90, listed_angles.data());
        mdapy::analysis::bond_angles_search(positions.data(), n, matrix, origin, pbc,
                                            species.data(), 1, &bond, false, 90,
                                            searched_angles.data());
        check(listed_angles == searched_angles, "bond angles on the grid are those of the list");
        if (threads == kThreads[0]) {
            first_histogram = histogram;
        }
        check(histogram == first_histogram, "the pair histogram is the same for any thread count");
        std::vector<double> factor;
        std::vector<std::int64_t> shells;
        mdapy::analysis::structure_factor(positions.data(), n, matrix, species.data(), nullptr, 1, 3.0, 30,
                                          factor, shells, 100);
        if (threads == kThreads[0]) {
            first_factor = factor;
        }
        check(factor == first_factor, "the structure factor is the same for any thread count");
        // the modes of two frames, the second the first with its atoms as strengths
        const std::int32_t waves[6] = {1, 0, 0, -2, 1, 3};
        std::vector<double> twice(positions), modes(2 * 2 * 4 * 2);
        twice.insert(twice.end(), positions.begin(), positions.end());
        mdapy::analysis::wave_modes(twice.data(), 2, n, species.data(), 1, waves, 2, twice.data(),
                                    3, true, modes.data());
        if (threads == kThreads[0]) {
            first_modes = modes;
        }
        check(modes == first_modes, "the wave modes are the same for any thread count");
        // the strain of the crystal against itself moved by its jitter again
        std::vector<double> current(positions.size()), inverse(9, 0.0);
        for (std::size_t k = 0; k < positions.size(); ++k) {
            current[k] = positions[k] + 0.01 * (cells * a);
        }
        inverse[0] = inverse[4] = inverse[8] = 1.0 / (cells * a);
        const mdapy::analysis::StrainInput strain_input{
            n, positions.data(), inverse.data(), origin, current.data(), inverse.data(),
            origin, pbc, matrix, matrix};
        const auto n_size = static_cast<std::size_t>(n);
        std::vector<double> strain(9 * n_size), shear(n_size), volumetric(n_size), d2(n_size);
        std::vector<double> searched_strain(9 * n_size), searched_shear(n_size),
            searched_volumetric(n_size), searched_d2(n_size), bare_shear(n_size),
            bare_volumetric(n_size);
        mdapy::analysis::atomic_strain_list(
            pairs.offsets.data(), pairs.neighbors.data(), pairs.shifts.data(),
            pairs.distances.data(), 3.07, strain_input,
            {strain.data(), shear.data(), volumetric.data(), d2.data()});
        mdapy::analysis::atomic_strain_search(
            3.07, strain_input,
            {searched_strain.data(), searched_shear.data(), searched_volumetric.data(),
             searched_d2.data()});
        mdapy::analysis::atomic_strain_search(
            3.07, strain_input, {nullptr, bare_shear.data(), bare_volumetric.data(), nullptr});
        if (threads == kThreads[0]) {
            first_strain = strain;
        }
        check(strain == first_strain, "the atomic strain is the same for any thread count");
        check(searched_strain == strain && searched_d2 == d2,
              "the atomic strain on the grid is that of the list");
        check(bare_shear == shear && bare_volumetric == volumetric,
              "the shear and volumetric strain do not depend on the other outputs");
        std::vector<std::int32_t> two_types(static_cast<std::size_t>(n));
        for (std::int64_t i = 0; i < n; ++i) {
            two_types[i] = static_cast<std::int32_t>(i % 2);
        }
        std::vector<std::int64_t> angles(2 * 3 * 90);
        mdapy::analysis::bond_angles(all, n, two_types.data(), 2, 90, angles.data());
        const mdapy::analysis::VoronoiCells voronoi =
            mdapy::analysis::voronoi(positions.data(), n, matrix, origin, pbc, {0.0, 0.01, 0.1},
                                     true, true);
        if (threads == kThreads[0]) {
            first_volumes = voronoi.volumes;
            first_areas = voronoi.areas;
            first_vertices = voronoi.vertices;
        }
        const mdapy::analysis::VoronoiCells bare = mdapy::analysis::voronoi(
            positions.data(), n, matrix, origin, pbc, {0.0, 0.01, 0.1}, false, false);
        check(bare.volumes == voronoi.volumes && bare.coordination == voronoi.coordination &&
                  bare.neighbors.empty() && bare.vertices.empty(),
              "Voronoi cells without faces have the same volumes and coordination");
        check(voronoi.volumes == first_volumes && voronoi.areas == first_areas &&
                  voronoi.vertices == first_vertices,
              "the Voronoi cells are the same for any thread count");
        if (threads == kThreads[0]) {
            first_types = types;
            first_csp = csp;
            first_q = q;
            first_angles = angles;
        }
        check(types == first_types && csp == first_csp && q == first_q && angles == first_angles,
              "structure identification gives the same results for any thread count");
        check(std::count(types.begin(), types.end(), mdapy::identify::kFcc) > 0,
              "common neighbor analysis finds fcc atoms");
    }
}

// The surface mesh of a void: Voronoi vertices, Delaunay tetrahedra, the
// alpha shape, its regions and smoothing.
void surface_mesh() {
    // fcc of 6 x 6 x 6 cubic cells, displaced at random, without the atoms
    // within 5 A of the center
    const double a = 3.6;
    std::vector<double> positions;
    std::mt19937 rng(12);
    std::normal_distribution<double> noise(0.0, 0.05);
    const double basis[4][3] = {{0, 0, 0}, {0.5, 0.5, 0}, {0.5, 0, 0.5}, {0, 0.5, 0.5}};
    for (int x = 0; x < 6; ++x) {
        for (int y = 0; y < 6; ++y) {
            for (int z = 0; z < 6; ++z) {
                for (const auto& b : basis) {
                    const double p[3] = {a * (x + b[0]), a * (y + b[1]), a * (z + b[2])};
                    const double d[3] = {p[0] - 3 * a, p[1] - 3 * a, p[2] - 3 * a};
                    if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < 25.0) {
                        continue;
                    }
                    for (const double c : p) {
                        positions.push_back(c + noise(rng));
                    }
                }
            }
        }
    }
    const auto n = static_cast<std::int64_t>(positions.size() / 3);
    const double matrix[9] = {6 * a, 0, 0, 0, 6 * a, 0, 0, 0, 6 * a};
    const double origin[3] = {0, 0, 0};
    const bool pbc[3] = {true, true, true};
    std::vector<double> first_vertices;
    std::vector<std::int64_t> first_faces, first_region;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        const mdapy::analysis::Tetrahedra tetrahedra = mdapy::analysis::delaunay(
            mdapy::analysis::voronoi_vertices(positions.data(), n, matrix, origin, pbc));
        mdapy::analysis::SurfaceMesh mesh = mdapy::analysis::alpha_shape(
            tetrahedra, n, positions.data(), positions.data(), matrix, 4.0);
        const mdapy::analysis::Regions regions = mdapy::analysis::surface_regions(tetrahedra, mesh);
        mdapy::analysis::smooth_mesh(mesh, matrix, 8);
        if (threads == kThreads[0]) {
            first_vertices = mesh.vertices;
            first_faces = mesh.faces;
            first_region = regions.region;
        }
        check(mesh.vertices == first_vertices && mesh.faces == first_faces &&
                  regions.region == first_region,
              "the surface mesh is the same for any thread count");
        double total = 0.0;
        for (const double v : regions.volumes) {
            total += v;
        }
        check(!tetrahedra.repeated && regions.volumes.size() == 2 && !mesh.faces.empty() &&
                  std::abs(total - 216 * a * a * a) < 1e-6,
              "the void and the solid around it fill the box");
    }
}

// The dislocation analysis of the crystal around a void: structures,
// clusters, the elastic mapping, the meshes and the circuits.
void dislocations() {
    // fcc of 6 x 6 x 6 cubic cells, displaced at random, without the atoms
    // within 5 A of the center
    const double a = 3.6;
    std::vector<double> positions;
    std::mt19937 rng(13);
    std::normal_distribution<double> noise(0.0, 0.03);
    const double basis[4][3] = {{0, 0, 0}, {0.5, 0.5, 0}, {0.5, 0, 0.5}, {0, 0.5, 0.5}};
    for (int x = 0; x < 6; ++x) {
        for (int y = 0; y < 6; ++y) {
            for (int z = 0; z < 6; ++z) {
                for (const auto& b : basis) {
                    const double p[3] = {a * (x + b[0]), a * (y + b[1]), a * (z + b[2])};
                    const double d[3] = {p[0] - 3 * a, p[1] - 3 * a, p[2] - 3 * a};
                    if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < 25.0) {
                        continue;
                    }
                    for (const double c : p) {
                        positions.push_back(c + noise(rng));
                    }
                }
            }
        }
    }
    const auto n = static_cast<std::int64_t>(positions.size() / 3);
    const double matrix[9] = {6 * a, 0, 0, 0, 6 * a, 0, 0, 0, 6 * a};
    const double inverse[9] = {1 / (6 * a), 0, 0, 0, 1 / (6 * a), 0, 0, 0, 1 / (6 * a)};
    const double origin[3] = {0, 0, 0};
    const bool pbc[3] = {true, true, true};
    mdapy::analysis::DislocationOptions options;
    options.crystal = mdapy::identify::kPtmFcc;
    options.core = true;
    std::vector<std::int8_t> first_structure;
    std::vector<double> first_vertices;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        const mdapy::analysis::Dislocations found = mdapy::analysis::dislocation_analysis(
            positions.data(), positions.data(), n, matrix, inverse, origin, pbc, options);
        if (threads == kThreads[0]) {
            first_structure = found.structures.structure;
            first_vertices = found.defects.vertices;
        }
        check(found.structures.structure == first_structure &&
                  found.defects.vertices == first_vertices,
              "the dislocation analysis is the same for any thread count");
        check(found.network.segments.empty() && !found.defects.faces.empty() &&
                  found.clusters.size.size() == 1,
              "a void in a crystal is a defect without dislocations");
        check(found.core == std::vector<std::int64_t>(static_cast<std::size_t>(n), -1),
              "no atom is in the core of a line without lines");
    }
}

// Polyhedral template matching: data built once from the templates, shared
// by the threads.
void polyhedral_template_matching() {
    // fcc of 5 x 5 x 5 cubic cells, displaced at random
    const double a = 3.6;
    std::vector<double> positions;
    std::mt19937 rng(11);
    std::normal_distribution<double> noise(0.0, 0.08);
    const double basis[4][3] = {{0, 0, 0}, {0.5, 0.5, 0}, {0.5, 0, 0.5}, {0, 0.5, 0.5}};
    for (int x = 0; x < 5; ++x) {
        for (int y = 0; y < 5; ++y) {
            for (int z = 0; z < 5; ++z) {
                for (const auto& b : basis) {
                    positions.push_back(a * (x + b[0]) + noise(rng));
                    positions.push_back(a * (y + b[1]) + noise(rng));
                    positions.push_back(a * (z + b[2]) + noise(rng));
                }
            }
        }
    }
    const auto n = static_cast<std::int64_t>(positions.size() / 3);
    const double matrix[9] = {5 * a, 0, 0, 0, 5 * a, 0, 0, 0, 5 * a};
    const double origin[3] = {0, 0, 0};
    const bool pbc[3] = {true, true, true};
    const mdapy::neighbor::NeighborPairs nearest =
        mdapy::neighbor::nearest(positions.data(), n, matrix, origin, pbc, 18);
    mdapy::identify::PtmInput input;
    input.n = n;
    input.positions = positions.data();
    input.matrix = matrix;
    input.offsets = nearest.offsets.data();
    input.j = nearest.neighbors.data();
    input.shifts = nearest.shifts.data();
    input.structures = 0xff;
    input.deformation = true;
    std::vector<std::int8_t> first_types;
    std::vector<double> first_rmsd, first_deformation;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        std::vector<std::int8_t> types(static_cast<std::size_t>(n));
        std::vector<double> rmsd(static_cast<std::size_t>(n)),
            deformation(9 * static_cast<std::size_t>(n));
        mdapy::identify::PtmOutput output;
        output.structure = types.data();
        output.rmsd = rmsd.data();
        output.deformation = deformation.data();
        mdapy::identify::polyhedral_template_matching(input, output);
        if (threads == kThreads[0]) {
            first_types = types;
            first_rmsd = rmsd;
            first_deformation = deformation;
        }
        check(types == first_types && rmsd == first_rmsd && deformation == first_deformation,
              "polyhedral template matching is the same for any thread count");
        check(std::count(types.begin(), types.end(), mdapy::identify::kPtmFcc) > n / 2,
              "polyhedral template matching finds fcc");
    }
    // the neighbors found in a tree as they are needed, in one pass (fcc,
    // hcp and bcc) or two (every structure): as from the list
    const mdapy::neighbor::KdTree tree(positions.data(), n, matrix, origin, pbc);
    for (const std::int32_t structures : {0xff, 0x7}) {
        std::vector<std::int8_t> listed(static_cast<std::size_t>(n));
        std::vector<double> listed_rmsd(static_cast<std::size_t>(n));
        mdapy::identify::PtmOutput listed_output;
        listed_output.structure = listed.data();
        listed_output.rmsd = listed_rmsd.data();
        input.structures = structures;
        mdapy::set_num_threads(kThreads[0]);
        mdapy::identify::polyhedral_template_matching(input, listed_output);
        mdapy::identify::PtmInput searched = input;
        searched.offsets = nullptr;
        searched.j = nullptr;
        searched.shifts = nullptr;
        searched.tree = &tree;
        searched.k = 18;
        for (int threads : kThreads) {
            mdapy::set_num_threads(threads);
            std::vector<std::int8_t> types(static_cast<std::size_t>(n));
            std::vector<double> rmsd(static_cast<std::size_t>(n));
            mdapy::identify::PtmOutput output;
            output.structure = types.data();
            output.rmsd = rmsd.data();
            mdapy::identify::polyhedral_template_matching(searched, output);
            check(types == listed && rmsd == listed_rmsd,
                  "polyhedral template matching without a list is the same as with one");
        }
    }
    input.structures = 0xff;
    // a slip of a/6 [11-2] above a (111) plane: stacking faults of hcp atoms
    for (std::int64_t i = 0; i < n; ++i) {
        double* x = positions.data() + 3 * i;
        if (x[0] + x[1] + x[2] > 7.5 * a) {
            x[0] += a / 6;
            x[1] += a / 6;
            x[2] -= a / 3;
        }
    }
    const mdapy::neighbor::NeighborPairs slipped =
        mdapy::neighbor::nearest(positions.data(), n, matrix, origin, pbc, 18);
    input.offsets = slipped.offsets.data();
    input.j = slipped.neighbors.data();
    input.shifts = slipped.shifts.data();
    input.deformation = false;
    std::vector<std::int8_t> types(static_cast<std::size_t>(n));
    std::vector<double> rmsd(static_cast<std::size_t>(n));
    std::vector<mdapy::index_t> neighbors(16 * static_cast<std::size_t>(n));
    mdapy::identify::PtmOutput output;
    output.structure = types.data();
    output.rmsd = rmsd.data();
    output.neighbors = neighbors.data();
    mdapy::identify::polyhedral_template_matching(input, output);
    check(std::count(types.begin(), types.end(), mdapy::identify::kPtmHcp) > 0,
          "polyhedral template matching finds hcp atoms of a slip");
    std::vector<std::int8_t> first_faults;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        std::vector<std::int8_t> faults(static_cast<std::size_t>(n));
        mdapy::identify::planar_faults(types.data(), neighbors.data(), n, true, faults.data());
        if (threads == kThreads[0]) {
            first_faults = faults;
        }
        check(faults == first_faults, "planar faults are the same for any thread count");
    }
}

void trajectories() {
    // atoms vibrating about random sites, the trajectory of each in a row
    const std::int64_t n = 60, frames = 12;
    std::mt19937_64 rng(11);
    std::uniform_real_distribution<double> site(0.0, 10.0);
    std::normal_distribution<double> noise(0.0, 0.1);
    std::vector<double> positions(static_cast<std::size_t>(n * frames * 3));
    for (std::int64_t i = 0; i < n; ++i) {
        const double x[3] = {site(rng), site(rng), site(rng)};
        for (std::int64_t t = 0; t < frames; ++t) {
            for (int e = 0; e < 3; ++e) {
                positions[static_cast<std::size_t>((i * frames + t) * 3 + e)] = x[e] + noise(rng);
            }
        }
    }
    std::vector<double> first_atomic, first_running;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        std::vector<double> atomic(static_cast<std::size_t>(n));
        std::vector<double> running(static_cast<std::size_t>(frames));
        mdapy::analysis::lindemann(n, frames, positions.data(), atomic.data(), running.data());
        if (threads == kThreads[0]) {
            first_atomic = atomic;
            first_running = running;
        }
        check(atomic == first_atomic && running == first_running,
              "the Lindemann index is the same for any thread count");
    }
    check(first_running[0] == 0.0 && first_running[frames - 1] > 0.0,
          "the Lindemann index starts at zero and grows");
}

// The spreading of the non-uniform transform: random points, some outside
// the box, onto a grid of many slabs; the same grid for any thread count,
// and without a shift, all its points add up to the strengths times the
// sums of the kernel along each axis.
void nonuniform_transform() {
    const std::int64_t n = 3000;
    const std::int64_t grid[3] = {64, 30, 20};
    const std::int64_t none[3] = {0, 0, 0};
    const std::int64_t shift[3] = {17, -3, 40};
    const int width = 5;
    const double beta = 2.30 * width;
    std::mt19937_64 rng(5);
    std::uniform_real_distribution<double> where(-1.0, 2.0);
    std::normal_distribution<double> strength_of(0.0, 1.0);
    std::vector<double> fractional(static_cast<std::size_t>(3 * n));
    std::vector<double> strength(static_cast<std::size_t>(n));
    for (auto& f : fractional) {
        f = where(rng);
    }
    for (auto& c : strength) {
        c = strength_of(rng);
    }
    const auto size = static_cast<std::size_t>(2 * grid[0] * grid[1] * grid[2]);
    // the sums of the kernel of each point along each axis
    double expected = 0.0;
    for (std::int64_t j = 0; j < n; ++j) {
        double product = strength[static_cast<std::size_t>(j)];
        for (int e = 0; e < 3; ++e) {
            double f = fractional[static_cast<std::size_t>(3 * j + e)];
            f -= std::floor(f);
            const double u = f * static_cast<double>(grid[e]);
            const double first = std::ceil(u - 0.5 * width);
            double total = 0.0;
            for (int a = 0; a < width; ++a) {
                const double z = (first + a - u) / (0.5 * width);
                total += 1.0 - z * z > 0.0 ? std::exp(beta * (std::sqrt(1.0 - z * z) - 1.0)) : 0.0;
            }
            product *= total;
        }
        expected += product;
    }
    std::vector<double> first_plain, first_shifted;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        std::vector<double> plain(size), shifted(size);
        mdapy::analysis::spread_es(fractional.data(), n, strength.data(), none, grid, width, beta,
                                   plain.data());
        mdapy::analysis::spread_es(fractional.data(), n, strength.data(), shift, grid, width, beta,
                                   shifted.data());
        if (threads == kThreads[0]) {
            first_plain = plain;
            first_shifted = shifted;
        }
        check(plain == first_plain && shifted == first_shifted,
              "the spreading is the same for any thread count");
    }
    double real = 0.0, imaginary = 0.0;
    for (std::size_t k = 0; k < size; k += 2) {
        real += first_plain[k];
        imaginary += first_plain[k + 1];
    }
    check(std::abs(real - expected) <= 1e-9 * std::abs(expected) && imaginary == 0.0,
          "the spread grid adds up to the strengths times the sums of the kernel");
    bool refused = false;
    try {
        mdapy::analysis::spread_es(fractional.data(), n, strength.data(), none, grid, 17, beta,
                                   first_plain.data());
    } catch (const mdapy::InvalidInput&) {
        refused = true;
    }
    check(refused, "a kernel wider than 16 points is refused");
}

void detector_pictures() {
    // one atom at the middle of a grid of modes filled with its own sums, by
    // the transform and directly, for every kind of node
    const double half[2] = {-0.25, 0.25}, one[2] = {0.5, 0.5};
    const double beams[6] = {0.0, 0.0, 1.0, 0.0, 0.01, 0.99995}, axes[6] = {1.0, 0.0, 0.0, 1.0, 0.0, 0.0};
    const double waves[3] = {4.9, 5.0, 5.1}, shares[3] = {0.25, 0.5, 0.25};
    double form[mdapy::analysis::kDetectorForm] = {0.0};
    form[0] = 20.0;
    form[5] = 1.0;
    form[10] = 9.0;
    form[11] = 0.5;
    std::vector<std::int32_t> group(40 * 30, 0);
    const std::int64_t begin[2] = {0, 3};
    mdapy::analysis::DetectorPlan p{};
    p.first[0] = -20.0;
    p.first[1] = -15.0;
    p.first[2] = 100.0;
    p.step_x[0] = p.step_y[1] = p.normal[2] = 1.0;
    p.nx = 40;
    p.ny = 30;
    p.nu = p.nv = p.ne = 2;
    p.u = p.v = half;
    p.wu = p.wv = p.we = one;
    p.e = beams;
    p.axis = axes;
    p.groups = 1;
    p.group = group.data();
    p.begin = begin;
    p.k = waves;
    p.wk = shares;
    p.polarization = 2;
    p.types = 1;
    p.form = form;
    const double atom[3] = {0.0, 0.0, 0.0}, strength = 1.0;
    const std::int64_t atoms[2] = {0, 1};
    std::vector<double> first_direct, first_grid, first_span;
    for (const int threads : kThreads) {
        mdapy::set_num_threads(threads);
        std::vector<double> span(7), direct(group.size(), 0.0), grid(group.size(), 0.0);
        mdapy::analysis::detector_span(p, span.data());
        mdapy::analysis::DetectorTiles t{};
        for (std::size_t a = 0; a < 3; ++a) {
            t.scale[a] = 3.0;
            t.low[a] = static_cast<std::int64_t>(std::floor(span[a] * 3.0));
            t.inner[a] = static_cast<std::int64_t>(std::floor(span[3 + a] * 3.0)) - t.low[a] + 2;
            t.count[a] = 1;
        }
        std::uint8_t mark = 0;
        mdapy::analysis::detector_mark(p, t, &mark);
        check(mark == 1, "the only tile of the wave vectors has nodes");
        mdapy::analysis::detector_direct(p, atom, &strength, atoms, direct.data());
        mdapy::analysis::DetectorModes around{};
        around.width = 7;
        around.beta = 16.1;
        std::int64_t count = 2;
        for (int a = 0; a < 3; ++a) {
            around.corner[a] = t.low[a] - 4;
            around.size[a] = t.inner[a] + 9;
            count *= around.size[a];
        }
        std::vector<double> modes(static_cast<std::size_t>(count), 0.0);
        for (std::size_t i = 0; i < modes.size(); i += 2) modes[i] = 1.0;
        mdapy::analysis::detector_gather(p, t, around, modes.data(), grid.data());
        if (threads == kThreads[0]) {
            first_direct = direct;
            first_grid = grid;
            first_span = span;
        }
        check(direct == first_direct && grid == first_grid && span == first_span,
              "the picture of a detector is the same for any thread count");
    }
    // the kernel of 7 points adds up to the same nearly everywhere
    const double factor = first_grid[0] / first_direct[0];
    bool even = factor > 0.0;
    for (std::size_t i = 0; i < first_grid.size(); ++i) {
        even = even && std::abs(first_grid[i] / first_direct[i] / factor - 1.0) < 1e-4;
    }
    check(even, "constant modes give the scattering of one atom");
}

void pictures() {
    // random spheres, cylinders and see-through triangles, with every
    // effect of the renderer on
    std::mt19937_64 rng(12);
    std::uniform_real_distribution<float> place(0.0f, 10.0f), unit(0.0f, 1.0f);
    mdapy::visualization::Scene scene;
    for (int i = 0; i < 300; ++i) {
        for (int e = 0; e < 3; ++e) {
            scene.sphere_center.push_back(place(rng));
            scene.sphere_color.push_back(unit(rng));
        }
        scene.sphere_radius.push_back(0.3f + unit(rng));
        scene.sphere_id.push_back(i);
    }
    for (int i = 0; i < 40; ++i) {
        for (int e = 0; e < 6; ++e) {
            scene.cylinder_end.push_back(place(rng));
        }
        for (int e = 0; e < 3; ++e) {
            scene.cylinder_color.push_back(unit(rng));
        }
        scene.cylinder_radius.push_back(0.2f);
        scene.cylinder_id.push_back(1000);
    }
    for (int i = 0; i < 20; ++i) {
        for (int e = 0; e < 9; ++e) {
            scene.triangle_vertex.push_back(place(rng));
        }
        for (int e = 0; e < 3; ++e) {
            scene.triangle_color.push_back(unit(rng));
        }
        scene.triangle_alpha.push_back(0.5f);
        scene.triangle_id.push_back(2000 + i);
    }
    mdapy::visualization::Camera camera;
    camera.center = {5, 5, 5};
    camera.forward = {-1, -1, -1};
    camera.up = {0, 0, 1};
    camera.half_width = camera.half_height = 9;
    mdapy::visualization::Style style;
    style.outline_width = 1.5f;
    style.fog = 0.3f;
    std::vector<std::uint8_t> first;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        const std::vector<std::uint8_t> image =
            mdapy::visualization::render(scene, camera, style, 96, 64);
        if (threads == kThreads[0]) {
            first = image;
        }
        check(image == first, "a picture is the same for any thread count");
    }
}

// A table of several batches goes out while the threads format the next one, and
// comes back cut at lines far from where it was cut going out.
void large_text_tables() {
    using mdapy::io::Column;
    using mdapy::io::Kind;
    const std::int64_t rows = 400000;
    std::vector<double> floats(static_cast<std::size_t>(rows) * 2);
    std::vector<std::int64_t> ints(static_cast<std::size_t>(rows));
    std::mt19937_64 random(3);
    std::uniform_real_distribution<double> uniform(-1e3, 1e3);
    for (double& value : floats) {
        value = uniform(random);
    }
    for (std::int64_t i = 0; i < rows; ++i) {
        ints[static_cast<std::size_t>(i)] = i;
    }
    std::vector<Column> out(2);
    out[0].kind = Kind::Int;
    out[0].data = ints.data();
    out[1].kind = Kind::Float;
    out[1].width = 2;
    out[1].data = floats.data();
    std::string first;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        std::string text;
        mdapy::io::write_table(
            rows, out, [&text](const char* data, std::size_t size) { text.append(data, size); });
        if (first.empty()) {
            first = text;
        }
        check(text == first, "a large table is the same for any thread count");
        std::vector<std::int64_t> n(static_cast<std::size_t>(rows));
        std::vector<double> f(static_cast<std::size_t>(rows) * 2);
        std::vector<Column> in(2);
        in[0].kind = Kind::Int;
        in[0].data = n.data();
        in[1].kind = Kind::Float;
        in[1].width = 2;
        in[1].data = f.data();
        const std::int64_t end = mdapy::io::parse_table(
            text.data(), static_cast<std::int64_t>(text.size()), 0, rows, in, '\0');
        check(end == static_cast<std::int64_t>(text.size()), "a large table is read to its end");
        check(n == ints && f == floats, "a large table reads back exactly");
        check(mdapy::io::skip_lines(text.data(), static_cast<std::int64_t>(text.size()), 0, rows) ==
                  end,
              "skipping a large table ends where reading it does");
    }
}

// Two grains of fcc in a box of 30 Å, the planes between them at 7.5 and 22.5 Å,
// and the positions mapped back into the box.
void polycrystals() {
    const double seeds[6] = {0, 0, 0, 15, 0, 0};
    const double rotations[18] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double radii[2] = {30, 30};
    const std::int64_t spans[6] = {9, 9, 9, 9, 9, 9};
    const std::int64_t offsets[3] = {0, 6, 12};
    const double faces[36] = {15,  0,   0, -15, 0, 0, 0, 30, 0, 0, -30, 0, 0, 0, 30, 0, 0, -30,
                              -15, 0,   0, 15,  0, 0, 0, 30, 0, 0, -30, 0, 0, 0, 30, 0, 0, -30};
    const double a = 3.6;
    const double cell[9] = {a, 0, 0, 0, a, 0, 0, 0, a};
    const double origin[3] = {0, 0, 0};
    const double sites[12] = {0, 0, 0, 0.5, 0.5, 0, 0.5, 0, 0.5, 0, 0.5, 0.5};
    const std::int64_t centers_of[4] = {0, 1, 2, 3};
    mdapy::build::GrainFill fill;
    fill.grains = 2;
    fill.seeds = seeds;
    fill.rotations = rotations;
    fill.radii = radii;
    fill.spans = spans;
    fill.offsets = offsets;
    fill.faces = faces;
    fill.cell = cell;
    fill.origin = origin;
    fill.sites = 4;
    fill.site_positions = sites;
    fill.centers_of = centers_of;
    fill.centers = 4;
    fill.center_positions = sites;
    fill.tolerance = 1e-9;
    fill.copies = true;
    fill.margin = 1.0;
    const double matrix[9] = {30, 0, 0, 0, 30, 0, 0, 0, 30};
    const double inverse[9] = {1.0 / 30, 0, 0, 0, 1.0 / 30, 0, 0, 0, 1.0 / 30};
    const bool pbc[3] = {true, true, true};
    mdapy::build::GrainAtoms first;
    std::vector<double> first_wrapped;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        mdapy::build::GrainAtoms atoms = mdapy::build::fill_grains(fill);
        const auto n = static_cast<std::int64_t>(atoms.grain.size());
        std::vector<double> wrapped(atoms.positions.size());
        std::vector<std::int64_t> image(atoms.positions.size());
        mdapy::wrap(atoms.positions.data(), n, matrix, inverse, origin, pbc, wrapped.data(),
                    image.data());
        if (threads == kThreads[0]) {
            first = std::move(atoms);
            first_wrapped = std::move(wrapped);
            check(n > 0, "the grains hold atoms");
            continue;
        }
        check(atoms.positions == first.positions, "the atoms are the same for any thread count");
        check(atoms.grain == first.grain, "the grains are the same for any thread count");
        check(atoms.site == first.site, "the sites are the same for any thread count");
        check(atoms.copy == first.copy, "the copies are the same for any thread count");
        check(atoms.edge == first.edge, "the edges are the same for any thread count");
        check(wrapped == first_wrapped, "wrapping is the same for any thread count");
    }
}

// Molecules of three atoms packed until none overlap, some of them moved on the way.
void packed_molecules() {
    constexpr std::int64_t kCount = 980;
    constexpr double kSide = 24.2;
    std::vector<std::int64_t> offsets{0};
    std::vector<double> local, centers, turns, sites;
    for (std::int64_t m = 0; m < kCount; ++m) {
        offsets.push_back(3 * (m + 1));
        local.insert(local.end(), {0.0, -0.39, 0.0, 0.76, 0.20, 0.0, -0.76, 0.20, 0.0});
        const auto k = static_cast<double>(m);
        for (const double step : {0.819173, 0.671044, 0.549700}) {
            centers.push_back(kSide * std::fmod(k * step, 1.0));
        }
        const double angle = 2.399963 * k;
        turns.insert(turns.end(), {std::cos(angle), 0.0, 0.6 * std::sin(angle), 0.8 * std::sin(angle)});
    }
    sites = centers;
    const double matrix[9] = {kSide, 0, 0, 0, kSide, 0, 0, 0, kSide};
    const double origin[3] = {0, 0, 0};
    const bool pbc[3] = {true, true, true};
    const mdapy::build::Space space(matrix, origin, pbc, {});
    const mdapy::build::Bodies bodies{.offsets = offsets, .local = local};
    mdapy::build::Packed first;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        mdapy::build::Packed packed =
            mdapy::build::pack(bodies, centers, turns, {}, sites, space, 2.0, 1);
        if (threads == kThreads[0]) {
            first = std::move(packed);
            check(first.fitted > kCount * 9 / 10, "the molecules find room");
            continue;
        }
        check(packed.positions == first.positions, "packing is the same for any thread count");
        check(packed.fitted == first.fitted, "as many molecules fit for any thread count");
    }
}

// The displacements of two loops and their images, and the points inside a cube.
void dislocation_loops() {
    const std::vector<double> corners{0, 0, 0, 9, 0, 0, 0, 9, 0, 5, 5, 5, 9, 5, 5, 9, 9, 5, 5, 9, 5};
    const std::vector<std::int64_t> offsets{0, 3, 7};
    const std::vector<double> burgers{0, 0, 2, 1, 1, 0};
    const std::vector<double> shifts{0, 0, 0, 40, 0, 0, -40, 0, 0};
    const mdapy::build::DislocationLoops loops{
        .corners = corners, .offsets = offsets, .burgers = burgers, .shifts = shifts};
    // a cube of side 10 about the origin, its faces as two triangles each
    std::vector<double> cube;
    for (int axis = 0; axis < 3; ++axis) {
        for (const double side : {-5.0, 5.0}) {
            for (const auto& [u, v] : {std::pair{-5.0, -5.0}, {5.0, -5.0}, {5.0, 5.0}, {-5.0, -5.0},
                                       {5.0, 5.0}, {-5.0, 5.0}}) {
                double corner[3];
                corner[axis] = side;
                corner[(axis + 1) % 3] = side > 0 ? u : v;
                corner[(axis + 2) % 3] = side > 0 ? v : u;
                cube.insert(cube.end(), corner, corner + 3);
            }
        }
    }
    std::vector<double> points;
    for (int i = 0; i < 6000; ++i) {
        points.push_back(17.0 * std::fmod(0.819173 * i, 1.0) - 7.0);
    }
    std::vector<double> first;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        std::vector<double> u(points.size(), 0.0);
        mdapy::build::add_loop_displacements(loops, points, u);
        if (first.empty()) {
            first = u;
        }
        check(u == first, "dislocation loops are the same for any thread count");
        std::vector<std::uint8_t> inside(points.size() / 3);
        mdapy::build::points_inside(cube, points, inside);
        bool right = true;
        for (std::size_t i = 0; i < inside.size(); ++i) {
            const double* p = points.data() + 3 * i;
            const double far = std::max({std::abs(p[0]), std::abs(p[1]), std::abs(p[2])});
            right = right && (inside[i] == 1) == (far < 5.0);
        }
        check(right, "the points inside a cube");
    }
}

// Binary necklaces of 12 sites without a shorter period, (4096 - 64 - 16 + 4) / 12
// of them, in many searches at once.
void arrangements() {
    constexpr std::int64_t sites = 12;
    std::vector<std::int32_t> turns;
    for (std::int64_t t = 0; t < sites; ++t) {
        for (std::int64_t i = 0; i < sites; ++i) {
            turns.push_back(static_cast<std::int32_t>((i + t) % sites));
        }
    }
    const std::vector<std::uint8_t> allowed(2 * sites, 1);
    const std::int64_t lowest[2] = {0, 0};
    const std::int64_t highest[2] = {sites, sites};
    const std::int32_t exchanges[2] = {0, 1};
    const std::vector<mdapy::build::Superlattice> lattices(64, {.permutations = turns,
                                                                .sites = sites,
                                                                .translations = sites,
                                                                .allowed = allowed,
                                                                .lowest = lowest,
                                                                .highest = highest});
    std::vector<mdapy::build::Arrangements> first;
    for (int threads : {1, 4}) {
        mdapy::set_num_threads(threads);
        const auto found = mdapy::build::enumerate_labelings(lattices, 2, exchanges, 1000);
        if (first.empty()) {
            first = found;
        }
        for (std::size_t i = 0; i < found.size(); ++i) {
            check(found[i].complete && found[i].stabilizers.size() == 335 &&
                      found[i].labels == first[i].labels,
                  "enumeration of labelings");
        }
    }
}

// A crystal of fcc, of two kinds, against plain loops.
void crystals() {
    const std::int64_t counts[3] = {40, 30, 20};
    const double a = 3.6;
    const double vectors[9] = {a, 0, 0, 0, a, 0, 0, 0, a};
    const std::int64_t plane_rows[3] = {0, 2, 4};
    const std::int64_t row_atoms[5] = {0, 1, 2, 3, 4};
    const double fractional[12] = {0, 0, 0, 0.5, 0.5, 0, 0.5, 0, 0.5, 0, 0.5, 0.5};
    const std::int64_t kinds[4] = {0, 1, 1, 0};
    std::vector<double> positions;
    std::vector<std::uint32_t> kind;
    for (std::int64_t k3 = 0; k3 < counts[2]; ++k3) {
        for (int p = 0; p < 2; ++p) {
            for (std::int64_t k2 = 0; k2 < counts[1]; ++k2) {
                for (std::int64_t r = plane_rows[p]; r < plane_rows[p + 1]; ++r) {
                    for (std::int64_t k1 = 0; k1 < counts[0]; ++k1) {
                        const double* f = fractional + 3 * r;
                        positions.push_back((static_cast<double>(k1) + f[0]) * a);
                        positions.push_back((static_cast<double>(k2) + f[1]) * a);
                        positions.push_back((static_cast<double>(k3) + f[2]) * a);
                        kind.push_back(static_cast<std::uint32_t>(kinds[r]));
                    }
                }
            }
        }
    }
    mdapy::build::CrystalFill fill;
    fill.counts = counts;
    fill.vectors = vectors;
    fill.planes = 2;
    fill.plane_rows = plane_rows;
    fill.row_atoms = row_atoms;
    fill.fractional = fractional;
    fill.kinds = kinds;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        const mdapy::build::CrystalAtoms atoms = mdapy::build::fill_crystal(fill);
        check(std::equal(positions.begin(), positions.end(), atoms.positions.begin(),
                         atoms.positions.end()),
              "the atoms of a crystal are those of plain loops");
        check(std::equal(kind.begin(), kind.end(), atoms.kind.begin(), atoms.kind.end()),
              "the kinds of a crystal are those of plain loops");
    }
}

void coverage() {
    // a jittered fcc crystal; the descriptor of QUESTS and the Gaussian sums
    // of its rows must not depend on the number of threads
    const int cells = 5;
    const double a = 4.05;
    const double matrix[9] = {cells * a, 0.0, 0.0, 0.0, cells * a, 0.0, 0.0, 0.0, cells * a};
    const double origin[3] = {0.0, 0.0, 0.0};
    const bool pbc[3] = {true, true, true};
    const double basis[4][3] = {{0, 0, 0}, {0.5, 0.5, 0}, {0.5, 0, 0.5}, {0, 0.5, 0.5}};
    std::mt19937_64 random(21);
    std::normal_distribution<double> jitter(0.0, 0.1);
    std::vector<double> positions;
    for (int x = 0; x < cells; ++x) {
        for (int y = 0; y < cells; ++y) {
            for (int z = 0; z < cells; ++z) {
                for (const auto& b : basis) {
                    positions.push_back((x + b[0]) * a + jitter(random));
                    positions.push_back((y + b[1]) * a + jitter(random));
                    positions.push_back((z + b[2]) * a + jitter(random));
                }
            }
        }
    }
    const auto n = static_cast<std::int64_t>(positions.size() / 3);
    const mdapy::neighbor::NeighborPairs pairs =
        mdapy::neighbor::build(positions.data(), n, matrix, origin, pbc, 5.0);
    // two elements by the parity of the atoms, for the descriptor of the
    // generation of structures
    std::vector<std::int32_t> species(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        species[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(i % 2);
    }
    const double radii[2] = {1.21, 1.32};
    const mdapy::analysis::ScaledBasis scaled_basis;
    std::vector<double> first_descriptor, first_sums, first_basis;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        const std::vector<double> descriptor =
            mdapy::analysis::quests(32, 5.0, n, positions.data(), matrix, pairs.offsets.data(),
                                    pairs.neighbors.data(), pairs.shifts.data());
        const std::vector<double> sums =
            mdapy::analysis::log_gaussian_sums(n, descriptor.data(), n, descriptor.data(), 63, 0.015);
        if (first_descriptor.empty()) {
            first_descriptor = descriptor;
            first_sums = sums;
            bool positive = true;
            for (double v : sums) {
                positive = positive && v >= 0.0;  // each row has its own kernel, one
            }
            check(positive, "the Gaussian sum of a point among the references is at least one");
        }
        const std::vector<double> scaled = mdapy::analysis::scaled_basis(
            scaled_basis, 2, species.data(), radii, n, positions.data(), matrix, pairs.offsets.data(),
            pairs.neighbors.data(), pairs.shifts.data());
        if (first_basis.empty()) {
            first_basis = scaled;
        }
        check(scaled == first_basis, "scaled-basis descriptors are the same for any thread count");
        check(descriptor == first_descriptor, "QUESTS descriptors are the same for any thread count");
        check(sums == first_sums, "Gaussian sums are the same for any thread count");
    }
}

// The surfaces of a band in many tetrahedra.
void surfaces_of_a_band() {
    const std::int64_t points = 4000;
    std::vector<double> values(static_cast<std::size_t>(points));
    const std::vector<double> ones(static_cast<std::size_t>(points), 1.0);
    std::vector<std::int64_t> corners;
    for (std::int64_t i = 0; i < points; ++i) {
        values[static_cast<std::size_t>(i)] = std::sin(0.7 * static_cast<double>(i));
        for (std::int64_t j = 0; j < 40; ++j) {
            corners.push_back((i * (1 + j / 4) + 37 * j) % points);
        }
    }
    std::vector<double> first;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        const std::vector<double> density = mdapy::analysis::level_surfaces(
            values.data(), ones.data(), 1, corners.data(), 10 * points, -1.0, 0.01, 201);
        if (first.empty()) {
            first = density;
        }
        check(density == first, "surfaces in tetrahedra are the same for any thread count");
    }
}

// A few beams through a slab of atoms are the same with any number of threads.
void few_beams() {
    const int reach = 8, field = 16, n = 40;
    std::vector<int> limits, field_limits;
    for (int h = 0; h <= field; ++h) {
        if (h <= reach) limits.push_back(static_cast<int>(std::sqrt(reach * reach - h * h)));
        field_limits.push_back(static_cast<int>(std::sqrt(field * field - h * h)));
    }
    const std::vector<double> unspread(static_cast<std::size_t>(field + 1), 1.0), phases(800, 1e-5),
        absorption(800, 1e-6), shares(3, 1.0), along(3, 0.0);
    const std::int32_t waves[6] = {0, 0, 20, 0, -20, 0}, steps[6] = {0, 0, 20, 0, 40, 0};
    const std::int32_t pairs[9] = {1, -2, 2, 2, 1, 3, -2, -3, 1};
    std::vector<double> positions;
    std::vector<std::int32_t> kinds;
    for (int i = 0; i < 2000; ++i) {
        positions.push_back(std::fmod(17.31 * i, 50.0));
        positions.push_back(std::fmod(31.77 * i, 50.0));
        positions.push_back(std::fmod(7.13 * i, 20.0));
        kinds.push_back(i % 2);
    }
    mdapy::analysis::BeamSample s{};
    s.nx = s.ny = n;
    s.reach_x = s.reach_y = reach;
    s.limits = limits.data();
    s.field_x = s.field_y = field;
    s.field_limits = field_limits.data();
    s.unspread_x = s.unspread_y = unspread.data();
    s.lx = s.ly = 50.0;
    s.wavelength = 0.025;
    s.slabs = 8;
    s.step = 2.5;
    s.beams = s.differences = 3;
    s.waves = waves;
    s.shares = shares.data();
    s.steps = steps;
    s.along = along.data();
    s.pairs = pairs;
    s.elements = 2;
    s.radii = 400;
    s.radius = 0.01;
    s.phases = phases.data();
    s.absorption = absorption.data();
    s.width = 8;
    s.beta = 14.0;
    s.atoms = 2000;
    s.positions = positions.data();
    s.kinds = kinds.data();
    s.axes[0] = s.axes[4] = s.axes[8] = 1.0;
    s.top = s.thickness = 20.0;
    s.periodic = true;
    std::vector<std::complex<float>> first;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        mdapy::analysis::FewBeams<float> beams(s, {});
        beams.start();
        beams.advance(0, 3, {});
        beams.advance(3, 5, {});
        std::vector<std::complex<float>> out(beams.beams() * beams.rows() * beams.columns());
        beams.spectra(out.data());
        if (first.empty()) first = out;
        check(first == out, "few beams do not depend on the number of threads");
        check(std::abs(first[0]) > 0.5F, "most electrons stay in the first beam");
    }
}

// A wave through planes of atoms.
void electron_waves() {
    using Complex = std::complex<double>;
    const int n = 50, reach = 16, planes = 3, kept = 2 * reach + 1;
    std::vector<int> limits, rest;
    for (int h = 0; h <= 2 * reach; ++h) {
        if (h <= reach) {
            limits.push_back(static_cast<int>(std::sqrt(reach * reach - h * h)));
        }
        rest.push_back(static_cast<int>(std::sqrt(4 * reach * reach - h * h)));
    }
    const std::vector<double> phases(800, 1e-5), unspread(static_cast<std::size_t>(kept), 1.0);
    std::vector<double> x, y;
    for (int i = 0; i < 300; ++i) {
        x.push_back(std::fmod(17.3 * i, 100.0));
        y.push_back(std::fmod(31.7 * i, 100.0));
    }
    const std::vector<double> weights(300, 1.0);
    // the kinds of each plane: an element twice and a site with bonds
    const std::vector<std::int64_t> offsets{0, 40, 80, 100, 140, 180, 200, 240, 280, 300};
    const std::vector<std::complex<float>> bonds(15, {1e-5F, 0.0F});
    mdapy::analysis::SliceSample sample{};
    sample.nx = sample.ny = n;
    sample.reach_x = sample.reach_y = reach;
    sample.limits = limits.data();
    sample.planes = planes;
    sample.elements = 1;
    sample.slow = {reach, reach, limits.data(), unspread.data(), unspread.data()};
    sample.rest = {2 * reach, 2 * reach, rest.data(), unspread.data(), unspread.data()};
    sample.lx = sample.ly = 10.0;
    sample.wavelength = 0.025;
    sample.step = 2.0;
    sample.phases = phases.data();
    sample.radii = 400;
    sample.radius = 0.01;
    sample.width = 8;
    sample.beta = 16.0;
    sample.sites = 1;
    sample.bond_x = 2;
    sample.bond_y = 1;
    sample.bonds = bonds.data();
    sample.atoms = 300;
    sample.x = x.data();
    sample.y = y.data();
    sample.weights = weights.data();
    sample.offsets = offsets.data();
    sample.wave_nx = sample.wave_ny = n;
    sample.wave_reach_x = sample.wave_reach_y = reach;
    sample.wave_limits = limits.data();
    std::vector<Complex> start(static_cast<std::size_t>(kept * kept)), first;
    start[0] = 1.0;
    const std::vector<std::complex<float>> entering(start.begin(), start.end());
    std::vector<double> first_image, first_sums, first_signals;
    // Probes at five places, their windows at corners of the sample
    const double places[10] = {25.0, 25.0, 24.5, 25.5, 25.25, 24.0, 25.0, 25.0, 25.5, 24.5};
    const std::int32_t corners[10] = {0, 0, 7, 3, 49, 20, 13, 41, 30, 30};
    std::vector<double> detectors(static_cast<std::size_t>(2 * kept * kept), 1.0);
    for (std::size_t i = 0; i < detectors.size() / 2; ++i) {
        detectors[i] = static_cast<double>(i % 3);
    }
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        mdapy::analysis::Multislice<float> waves(sample);
        waves.load(0, planes, {});
        waves.start(1, entering.data());
        waves.propagate(0, planes, {});
        std::vector<std::complex<float>> leaving(start.size());
        waves.spectra(leaving.data(), {});
        waves.probes(5, entering.data(), places, corners);
        waves.propagate(0, planes, {});
        std::vector<double> sums(10);
        waves.detect(2, detectors.data(), sums.data(), {});
        waves.hold(5, 1);
        waves.keep(0, 0, {});
        const std::int32_t beam_x[5] = {0, 1, 2, 0, 1}, beam_y[5] = {0, 0, 0, 1, 1};
        const std::vector<Complex> turns(24, Complex(0.6, 0.8));
        const std::vector<std::int32_t> nowhere(static_cast<std::size_t>(kept * kept), -1);
        const mdapy::analysis::BeamSum sum{5, beam_x, beam_y, turns.data(), 3, 2, 8, 7, turns.data(),
                                           turns.data(), 2, detectors.data(), 0, nowhere.data()};
        std::vector<double> signals(112);
        waves.combine(0, sum, signals.data(), nullptr, {});
        const std::vector<Complex> spectra(leaving.begin(), leaving.end());
        const double aberrations[4] = {1.0, 0.0, -100.0, 0.0};
        const double illumination[8] = {0.5, 0.0, 0.0, 0.0, 0.5, 10.0, 0.01, 0.0};
        const mdapy::analysis::LensSample lens{10.0, 10.0, 0.025, 1.0, 1, aberrations, 2,
                                               illumination};
        std::vector<double> image(70 * 70);
        mdapy::analysis::lens_image(70, 70, reach, reach, spectra.data(), lens, image.data(), {});
        if (first.empty()) {
            first = spectra;
            first_image = image;
            first_sums = sums;
            first_signals = signals;
        }
        check(signals == first_signals, "sums of beams are the same for any thread count");
        check(sums == first_sums, "signals of probes are the same for any thread count");
        check(spectra == first, "electron waves are the same for any thread count");
        check(image == first_image, "images of a lens are the same for any thread count");
    }
}

// The density of electrons under two ions of soft potentials
void density_of_electrons() {
    namespace of = mdapy::dft::orbital_free;
    std::vector<double> table(4000);
    for (std::size_t i = 0; i < table.size(); ++i) {
        const double q = 0.01 * static_cast<double>(i);
        table[i] = 10.0 * std::exp(-0.25 * q * q);
    }
    of::Options options;
    options.grid = {10, 9, 12};
    options.kinetic = of::Kinetic::WangTeter;
    options.functional = mdapy::dft::Functional::PbePw;
    const std::array<double, 9> cell{7.0, 0.1, 0.0, 0.0, 7.2, 0.3, 0.2, 0.0, 7.1};
    const std::vector<double> places{0.01, 0.02, 0.97, 0.52, 0.49, 0.45};
    std::vector<double> first;
    for (int threads : kThreads) {
        mdapy::set_num_threads(threads);
        const auto solver = mdapy::orbital_free::make_host(options, {{table, 3.0, 12.0}});
        solver->place(cell, places, {0, 0}, 0.0);
        const of::Outcome found = solver->minimize(0, 1e-9, 60, {});
        solver->keep();
        std::vector<double> values = solver->forces();
        for (const double each : solver->strain()) values.push_back(each);
        values.push_back(found.parts.total());
        if (first.empty()) first = values;
        check(found.converged, "the density of the electrons is found");
        check(values == first, "electrons without orbitals are the same for any thread count");
    }
}

// The state of a positron in a crystal of soft atoms, one left out.
void positron_states() {
    constexpr int points = 200, sites = 3;
    constexpr double cutoff = 6.0, length = 12.0;
    const double step = std::sqrt(cutoff) * 1.01 / (points - 1);
    std::vector<double> table;
    for (int i = 0; i < points; ++i) {
        const double r = (i * step) * (i * step), n = 0.1 * std::exp(-r), v = 3.0 * r * std::exp(-r);
        const double by = 2.0 * i * step * step;
        for (const double f : {n, -n * by, 0.5 * n, -0.5 * n * by, v, (3.0 * std::exp(-r) - v) * by}) {
            table.push_back(f);
        }
    }
    std::vector<double> positions;
    for (int i = 1; i < sites * sites * sites; ++i) {
        for (const int c : {i / 9, i / 3 % 3, i % 3}) positions.push_back(c * length / sites);
    }
    const std::vector<int> kinds(positions.size() / 3, 0);
    mdapy::analysis::PositronSample sample{};
    for (int d = 0; d < 3; ++d) {
        sample.grid.n[d] = 24;
        sample.grid.cell[4 * d] = length;
        sample.grid.inverse[4 * d] = 1.0 / length;
        sample.grid.metric[4 * d] = 2.0 * 9.869604401089358 / (length * length);
    }
    sample.grid.nearest = 1e-3;
    sample.tables = {points, step, table.data(), &cutoff};
    sample.functional = {2, 0.063, 1.0};
    sample.count = static_cast<std::int64_t>(kinds.size());
    sample.positions = positions.data();
    sample.kinds = kinds.data();
    sample.images = true;
    sample.tolerance = 1e-5;
    sample.steps = 200;
    std::vector<double> first, first_shares;
    for (const int threads : {1, 4, 7}) {
        mdapy::set_num_threads(threads);
        std::vector<double> density(24 * 24 * 24), shares(2 * kinds.size());
        const auto result = mdapy::analysis::positron_state<float>(sample, density.data(), shares.data(), {});
        check(result.converged, "the state of a positron converges");
        if (threads == 1) {
            first = density;
            first_shares = shares;
        }
        check(density == first && shares == first_shares,
              "the state of a positron is the same for any thread count");
    }
}

void field_evaporation() {
    // a ball of a simple cubic crystal, whose lowest atoms stay
    constexpr double spacing = 3.0;
    constexpr int cells = 6;
    std::vector<double> positions;
    for (int i = -cells; i <= cells; ++i) {
        for (int j = -cells; j <= cells; ++j) {
            for (int k = -cells; k <= cells; ++k) {
                if (i * i + j * j + k * k > cells * cells) continue;
                for (const int c : {i, j, k}) positions.push_back(c * spacing);
            }
        }
    }
    const std::size_t count = positions.size() / 3;
    const std::vector<double> ones(count, 1.0);
    const auto fixed = std::make_unique<bool[]>(count), end = std::make_unique<bool[]>(count);
    for (std::size_t i = 0; i < count; ++i) fixed[i] = positions[3 * i + 2] < -2.0 * spacing;
    mdapy::analysis::EvaporationSample sample{};
    sample.count = static_cast<std::int64_t>(count);
    sample.positions = positions.data();
    sample.inverse_fields = sample.ion_charges = ones.data();
    sample.fixed = fixed.get();
    sample.end = end.get();
    sample.shell = 1.2 * spacing;
    sample.around = 2.6 * spacing;
    sample.reach = 5.0 * spacing;
    sample.exposed = 0.25 * spacing;
    sample.area = spacing * spacing;
    sample.steepness = 100.0;
    sample.emission = mdapy::analysis::Emission::roll_up;
    sample.energy = sample.spread = 1e-3;
    sample.distance = spacing;
    sample.voltage = 1.0;
    sample.flight = {{0.0, 0.0, 0.0}, 50.0 * cells * spacing, spacing, 1e-5};
    mdapy::analysis::EvaporationResult first;
    for (const int threads : {1, 4, 7}) {
        mdapy::set_num_threads(threads);
        const auto space = mdapy::analysis::host_charges();
        const auto result = mdapy::analysis::evaporate(sample, 100, *space, {});
        check(result.converged && result.atoms.size() == 100, "atoms leave a tip");
        if (threads == 1) first = result;
        check(result.atoms == first.atoms && result.directions == first.directions &&
                  result.fields == first.fields,
              "the evaporation of a tip is the same for any thread count");
    }
}

// The Monte Carlo of the spins of a simple cubic box with an axis: the same spins,
// counts and energy for any thread count, and no two of a color beside each other.
void spins_of_a_box() {
    constexpr std::int64_t kSide = 12, n = kSide * kSide * kSide;
    std::vector<std::int64_t> offsets, order, place(static_cast<std::size_t>(n));
    std::vector<mdapy::index_t> neighbors;
    std::vector<std::int32_t> colors(static_cast<std::size_t>(n));
    const auto at = [](std::int64_t x, std::int64_t y, std::int64_t z) {
        return (x + kSide) % kSide + kSide * ((y + kSide) % kSide + kSide * ((z + kSide) % kSide));
    };
    const auto bonds = [&](std::int64_t i) {
        const std::int64_t x = i % kSide, y = i / kSide % kSide, z = i / kSide / kSide;
        return std::vector<std::int64_t>{at(x - 1, y, z), at(x + 1, y, z), at(x, y - 1, z),
                                         at(x, y + 1, z), at(x, y, z - 1), at(x, y, z + 1)};
    };
    offsets.push_back(0);
    for (std::int64_t i = 0; i < n; ++i) {
        order.push_back(i);
        for (const std::int64_t j : bonds(i)) neighbors.push_back(static_cast<mdapy::index_t>(j));
        offsets.push_back(static_cast<std::int64_t>(neighbors.size()));
    }
    const int count = mdapy::monte_carlo::color_spins(n, offsets.data(), neighbors.data(),
                                                      order.data(), colors.data());
    check(count == 2, "a simple cubic box of even sides has two colors");
    std::stable_sort(order.begin(), order.end(), [&](std::int64_t a, std::int64_t b) {
        return colors[static_cast<std::size_t>(a)] < colors[static_cast<std::size_t>(b)];
    });
    for (std::size_t k = 0; k < order.size(); ++k) {
        place[static_cast<std::size_t>(order[k])] = static_cast<std::int64_t>(k);
    }
    std::vector<mdapy::index_t> sorted;
    for (const std::int64_t i : order) {
        for (const std::int64_t j : bonds(i)) {
            sorted.push_back(static_cast<mdapy::index_t>(place[static_cast<std::size_t>(j)]));
        }
    }
    const std::vector<double> couplings(sorted.size(), 0.01), table(9, 0.0), ones(order.size(), 1.0),
        anisotropy(order.size(), 0.005), fields(3 * order.size(), 0.0);
    std::vector<double> axes(3 * order.size(), 0.0);
    for (std::size_t i = 0; i < order.size(); ++i) axes[3 * i + 2] = 1.0;
    const std::vector<std::int32_t> groups(order.size(), 0);
    mdapy::monte_carlo::SpinSample sample{};
    sample.colors = {0, n / 2, n};
    sample.offsets = offsets.data();
    sample.neighbors = sorted.data();
    sample.couplings = couplings.data();
    sample.table = table.data();
    sample.rows = 1;
    sample.fields = fields.data();
    sample.anisotropy = anisotropy.data();
    sample.axes = sample.spins = axes.data();
    sample.sizes = ones.data();
    sample.groups = groups.data();
    sample.group_count = 1;
    sample.ids = order.data();
    std::vector<double> first;
    for (const int threads : kThreads) {
        mdapy::set_num_threads(threads);
        mdapy::monte_carlo::SpinChain chain(sample);
        std::int64_t counts[2 * mdapy::monte_carlo::kSpinMoves] = {};
        chain.run(20, 0, {30.0, 2, 1.0}, counts);
        std::vector<double> end(3 * order.size() + static_cast<std::size_t>(chain.measures()));
        chain.spins(end.data());
        chain.measure(end.data() + 3 * order.size());
        for (const std::int64_t c : counts) end.push_back(static_cast<double>(c));
        check(counts[0] == 20 * n && counts[1] < counts[0], "every spin is tried, some stay");
        // and with the moment held, in pairs of both colors too
        std::int64_t pairs[2] = {};
        chain.hold(20, 20, {30.0, 1.0, 2}, pairs);
        check(pairs[1] > 0 && pairs[1] < pairs[0], "some pairs move, some stay");
        std::vector<double> held(3 * order.size());
        chain.spins(held.data());
        end.insert(end.end(), held.begin(), held.end());
        if (first.empty()) first = end;
        check(end == first, "the spins are the same for any thread count");
    }
}

void paths_of_an_electron() {
    using Complex = std::complex<double>;
    constexpr int momenta = 5, waves = 6, absorbers = 9;
    std::mt19937_64 random(3);
    std::uniform_real_distribution<double> number(-1.0, 1.0);
    std::vector<mdapy::analysis::Vector3> positions;
    std::vector<std::int64_t> starts{0};
    for (int a = 0; a < absorbers; ++a) {
        for (const int i : {-1, 0, 1}) {
            for (const int j : {-1, 0, 1}) {
                if (i == 0 && j == 0) continue;
                const double x = 4.5 * i + 0.3 * number(random), y = 4.5 * j + 0.3 * number(random);
                positions.push_back({x, y, 0.3 * number(random)});
            }
        }
        starts.push_back(static_cast<std::int64_t>(positions.size()));
    }
    const std::vector<std::int32_t> kinds(positions.size(), 0);
    std::vector<Complex> t, momentum, finals;
    for (int s = 0; s < 2; ++s) {
        for (int k = 0; k < momenta; ++k) {
            for (int l = 0; l < waves; ++l) {
                const double delta = 1.0 / (1.0 + l + s);
                t.push_back(std::polar(std::sin(delta), delta));
            }
        }
    }
    std::vector<double> interpolation(momenta * momenta);
    for (int k = 0; k < momenta; ++k) {
        momentum.emplace_back(2.0 + k, 0.05);
        finals.emplace_back(1.0, 0.0);
        interpolation[static_cast<std::size_t>(k * (momenta + 1))] = 1.0;
    }
    const std::vector<int> ends{1}, probes{1, 3};
    const mdapy::analysis::PathOptions options{.kinds = 2, .momenta = momenta, .waves = waves, .final_waves = ends,
                                               .finals = finals, .t = t, .momentum = momentum, .probes = probes,
                                               .longest = 11.0, .fade = 2.0, .weakest = 0.0, .bin = 0.004,
                                               .blocks = 3, .fine = momentum, .interpolation = interpolation};
    std::vector<std::int32_t> type(positions.size());
    std::vector<std::int64_t> offsets{0};
    std::vector<mdapy::index_t> neighbors;
    std::vector<double> distances;
    for (std::size_t i = 0; i < positions.size(); ++i) {
        type[i] = static_cast<std::int32_t>(i % 2);
        for (std::size_t j = 0; j < 20; ++j) {
            neighbors.push_back(static_cast<mdapy::index_t>(j));
            distances.push_back(2.0 + number(random));
        }
        offsets.push_back(static_cast<std::int64_t>(neighbors.size()));
    }
    mdapy::analysis::PathSums first;
    mdapy::analysis::DistanceBins first_bins;
    for (const int threads : kThreads) {
        mdapy::set_num_threads(threads);
        const auto sums = mdapy::analysis::scattering_paths(
            {.starts = starts, .positions = positions, .kinds = kinds}, options, {});
        const auto bins = mdapy::analysis::bin_distances<mdapy::index_t>(offsets, neighbors, distances, type, 2, 0.01,
                                                                         290, {});
        if (first.values.empty()) {
            first = sums;
            first_bins = bins;
        }
        check(sums.paths[0] > 0 && sums.paths[1] > 0, "there are paths over two and three atoms");
        check(sums.values == first.values && sums.paths == first.paths, "the paths are the same for any thread count");
        check(bins.counts == first_bins.counts && bins.places == first_bins.places,
              "the bins of distances are the same for any thread count");
    }
}

// Vacancies that gather in clusters of up to 40, two runs at the same time; another
// thread cancels a third one.
void clusters_in_time() {
    using namespace mdapy::rate_theory;
    std::vector<std::int64_t> sizes;
    for (std::int64_t n = 40; n > 0; --n) sizes.push_back(-n);
    const std::vector<std::int64_t> mobile{-1};
    const Nodes nodes = reaction_nodes(sizes, sizes, mobile);
    const std::size_t count = nodes.size.size();
    const std::vector<double> absorption(count, 2.0), energy(count, 0.8), one{1.0}, pair{0.5},
        barrier{0.6}, prefactor{1e13}, line{0.0}, production(sizes.size());
    const std::vector<std::int32_t> mobile_class{0}, dimer{38};
    const Sample sample{.low = sizes,
                        .high = sizes,
                        .mobile = mobile,
                        .prefactor = prefactor,
                        .barrier = barrier,
                        .energy = one,
                        .line = line,
                        .node_mobile = nodes.mobile,
                        .node_from = nodes.from,
                        .node_to = nodes.to,
                        .node_size = nodes.size,
                        .node_weight = nodes.weight,
                        .node_absorption = absorption,
                        .node_energy = energy,
                        .pair_first = mobile_class,
                        .pair_second = mobile_class,
                        .pair_to = dimer,
                        .pair_first_absorption = one,
                        .pair_second_absorption = one,
                        .pair_energy = pair,
                        .production = production};
    const Stage stage{
        .duration = 1.0, .first_temperature = 600, .last_temperature = 700, .dose_rate = 0};
    const auto run = [&](std::vector<double>& state, const mdapy::Control& control) {
        RateEquations equations(sample);
        state.assign(2 * equations.classes(), 0.0);
        state[2 * 39] = 1e-6;
        Accounts accounts{};
        const std::vector<double> times{1.0};
        std::vector<double> saved(state.size() + kAccounts);
        const Report report =
            equations.run(stage, 1e-5, 100000, state, accounts, times, saved, control);
        double content = accounts[4];
        for (std::size_t k = 0; k < sizes.size(); ++k) {
            content -= static_cast<double>(sizes[k]) * state[2 * k];
        }
        return report.outcome == Outcome::finished && std::abs(content / 1e-6 - 1) < 1e-10;
    };
    std::vector<double> first, second, third;
    bool kept = false;
    std::thread other([&] { kept = run(second, {}); });
    check(run(first, {}), "the vacancies are kept");
    other.join();
    check(kept && first == second, "two runs at the same time agree");

    mdapy::CancelToken token;
    std::thread stopper([&] { token.cancel(); });
    try {
        run(third, {.cancel = &token, .monitor = {}});
    } catch (const mdapy::Cancelled&) {
    }
    stopper.join();
}

// Boxes of vacancies and interstitials under irradiation, several at the same time;
// another thread cancels the last ones.
void objects_of_damage() {
    using namespace mdapy::monte_carlo;
    ObjectModel model{.sides = {200, 200, 200}, .film = true, .volume = 12, .contact = 3, .recombination = 6};
    for (ObjectKind& kind : model.kinds) {
        kind = {.energies = std::vector<double>(50, 2.0),
                .prefactors = {1e14, 1e13},
                .barriers = {0.6, 0.6},
                .burgers = 2.5,
                .lines = 1e-6};
    }
    model.starts = {0, 2};
    model.places = {{-5, 0, 0}, {5, 0, 0}};
    model.sizes = {-2, 2};
    model.prepare();
    const auto shared = std::make_shared<const ObjectModel>(std::move(model));
    const double beta = 1 / (8.617e-5 * 600);
    const ObjectStage stage{
        .duration = 1e-5, .beta = {beta, beta, beta}, .weight = {0.25, 0.5, 0.25}, .damage = 2e7};
    std::vector<Vector> first;
    for (const int threads : kThreads) {
        mdapy::set_num_threads(threads);
        std::vector<ObjectBox> boxes;
        for (std::uint64_t run = 0; run < 6; ++run) boxes.emplace_back(shared, 1, run);
        std::vector<ObjectBox*> all;
        for (ObjectBox& box : boxes) all.push_back(&box);
        const auto good = run_boxes(all, std::vector<ObjectStage>{stage, stage}, {});
        check(std::ranges::count(good, 1) == 6, "no cluster outgrows the largest size");
        std::vector<Vector> places;
        for (const ObjectBox& box : boxes) {
            for (const auto& one : box.objects()) places.push_back(one.place);
        }
        if (first.empty()) first = places;
        check(!places.empty() && places == first, "the objects are the same for any thread count");

        mdapy::CancelToken token;
        std::thread stopper([&] { token.cancel(); });
        try {
            run_boxes(all, std::vector<ObjectStage>(100, stage), {.cancel = &token, .monitor = {}});
        } catch (const mdapy::Cancelled&) {
        }
        stopper.join();
    }
}

}  // namespace

int main() {
    objects_of_damage();
    loops_and_reductions();
    density_of_electrons();
    surfaces_of_a_band();
    electron_waves();
    few_beams();
    positron_states();
    field_evaporation();
    spins_of_a_box();
    paths_of_an_electron();
    clusters_in_time();
    idle_and_partial_pools();
    progress_cancellation_and_errors();
    nested_and_concurrent_regions();
    text_tables();
    large_text_tables();
    neighbor_search();
    structure_identification();
    polyhedral_template_matching();
    surface_mesh();
    dislocations();
    calculators();
    trajectories();
    nonuniform_transform();
    detector_pictures();
    pictures();
    polycrystals();
    packed_molecules();
    dislocation_loops();
    crystals();
    arrangements();
    coverage();
    if (failures == 0) {
        std::printf("all checks passed\n");
    }
    return failures == 0 ? 0 : 1;
}
