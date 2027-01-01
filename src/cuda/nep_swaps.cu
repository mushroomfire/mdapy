// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The swaps of NEP on the device, as monte_carlo/nep_swaps.h explains them: of
// each atom its radial descriptors, its sums of harmonics, the inputs of its
// neurons and the energy of its network are kept, so that of the atoms around
// the two of a swap only their pairs with the two are computed again.
//
// A block of threads takes a swap. It writes the pairs of the two atoms one
// after the other, those within the largest angular cutoff, the near ones, also
// in a list of their own, and then goes from step to step, the threads sharing
// the work of each: the functions and the harmonics of the pairs; the sums of
// the two atoms; the changes of the atoms around; the networks; the energy. An
// atom that several pairs reach, as one near both atoms, belongs to the first of
// them, which gathers the changes of all. The values of a trial are written
// beside those kept, in the room of the swap, and take their place when it is
// accepted. Threads that follow each other work on neurons, functions or
// harmonics that do, whose numbers are beside each other in every table.

#include <algorithm>
#include <vector>

#include "calculators/nep.h"
#include "cuda/nep_terms.cuh"
#include "cuda/swap.cuh"

namespace mdapy::cuda {

namespace {

constexpr int kTeam = 512;  // threads of a swap
constexpr int kAtOnce = 1 << 16;  // atoms whose invariants are held together in refresh

struct NepView {
    int types, nr, na, kr, ka, l_max, harmonics, neurons;
    int invariants;  // angular descriptors
    bool four_body, five_body, zbl;
    // of what is kept of an atom: the radial descriptors, the sums of harmonics
    // (na, harmonics) from sums on, the inputs from inputs on and the energy,
    // the last of stride
    int sums, inputs, stride;
    double nearest;            // the largest angular cutoff
    const double* rc_radial;   // (types)
    const double* rc_angular;  // (types)
    const double* c_radial;    // (types, types, kr, nr), of the Chebyshev polynomials alone
    const double* c_angular;   // (types, types, ka, na)
    const double* w0;          // (types, nr + invariants, neurons), scaled
    const double* b0;          // (types, neurons)
    const double* w1;          // (types, neurons)
    double b1;
    const double* zbl_rows;  // (types, types, 12)
    double* kept;            // (n, stride)
    // the first pair, and the first near pair, of a trial that reaches the atom,
    // else kNoOwner
    int* owner;
    int* near_owner;
    // the room of each swap, for pairs_most pairs and near_most near ones; the
    // whole atoms change all they keep, the two of the swap and then those near
    // one of them, and the far ones their radial parts only, each with the pair
    // it belongs to, a near one or one of all
    int pairs_most, near_most;
    std::int32_t* atoms;       // (pairs)
    double* distances;         // (pairs)
    std::int32_t* next;        // (pairs), the next pair of the same atom, else -1
    std::int32_t* near_atoms;  // (near)
    double4a* near_vectors;    // (near), the unit vector and the distance
    std::int32_t* near_next;   // (near)
    std::int32_t* whole_atoms;  // (2 + near)
    std::int32_t* whole_pairs;  // (2 + near), of the two of the swap unused
    std::int32_t* far_atoms;    // (pairs)
    std::int32_t* far_pairs;    // (pairs)
    double* radial_own;        // (pairs, nr), what the pair gives the atom of the swap
    double* radial_change;     // (pairs, nr), and by how much its share of the other changes
    double* angular_own;       // (near, na)
    double* angular_change;    // (near, na)
    double* harmonic;          // (near, harmonics)
    double* now;               // (2 + near, stride)
    double* invariant;         // (2 + near, invariants)
    double* terms;             // (neurons, 2 + near), of the energy
    double* light;             // (pairs, neurons + 1), inputs and energy
    double* light_terms;       // (neurons, pairs)
    int* counts;               // (2), of a change of a single atom its whole and far atoms
};

__device__ inline double mean_cutoff(const double* rc, int a, int b) {
    return nep::mean<double>(rc, a, b);
}

// use(k, T_k(x)) for k < count. The loops over tables here are unrolled so that
// a thread asks for several numbers before it needs the first.
template <class Use>
__device__ __forceinline__ void for_polynomials(double x, int count, Use&& use) {
    double t0 = x, t1 = 1.0;
#pragma unroll 4
    for (int k = 0; k < count; ++k) {
        use(k, t1);
        const double t2 = 2.0 * x * t1 - t0;
        t0 = t1;
        t1 = t2;
    }
}

// The sum over k < count of c_k T_k fc, 0 beyond the cutoff; c_k stride apart.
__device__ inline double function_at(const double* c, int stride, int count, double r,
                                     double rc) {
    if (!(r < rc)) return 0.0;
    const nep::Radial<double> at(r, rc, 1.0 / rc);
    double sum = 0.0;
    for_polynomials(at.x, count, [&](int k, double tk) { sum += c[k * stride] * tk; });
    return sum * at.fc;
}

// A function n of a pair, of coefficients (types, types, count, functions): own,
// of an atom of species to for a neighbor of species after; and change, how much
// that of a neighbor of species before, around the two, changes when the atom of
// species from becomes to.
__device__ inline void functions_of(const NepView& m, const double* c, const double* rc,
                                    int functions, int count, int n, double r, int from, int to,
                                    int before, int after, bool around, double& own,
                                    double& change) {
    const auto row = [&](int one, int other) {
        return c + (one * m.types + other) * functions * count + n;
    };
    const double* first = row(to, after);
    const double rc_first = mean_cutoff(rc, to, after);
    change = 0.0;
    if (!around) {
        own = function_at(first, functions, count, r, rc_first);
        return;
    }
    const double *now = row(before, to), *then = row(before, from);
    const double rc_now = mean_cutoff(rc, before, to), rc_then = mean_cutoff(rc, before, from);
    if (rc_now == rc_first && rc_then == rc_first) {  // one basis for the three
        own = 0.0;
        if (!(r < rc_first)) return;
        const nep::Radial<double> at(r, rc_first, 1.0 / rc_first);
        for_polynomials(at.x, count, [&](int k, double tk) {
            own += first[k * functions] * tk;
            change += (now[k * functions] - then[k * functions]) * tk;
        });
        own *= at.fc;
        change *= at.fc;
        return;
    }
    own = function_at(first, functions, count, r, rc_first);
    change = function_at(now, functions, count, r, rc_now) -
             function_at(then, functions, count, r, rc_then);
}

__device__ inline double repulsion(const NepView& m, int a, int b, double r) {
    if (!m.zbl || !(r < mean_cutoff(m.rc_angular, a, b))) return 0.0;
    double energy, slope;
    nep::zbl_pair(m.zbl_rows + (a * m.types + b) * 12, r, energy, slope);
    return energy;
}

// Whether the harmonics h of an l that is odd, which turn their sign with the
// vector.
__device__ inline bool odd(int h) {
    int l = 1;
    while ((l + 1) * (l + 1) - 1 <= h) ++l;
    return l % 2 == 1;
}

// -- what is kept, from the species -------------------------------------------

// A radial descriptor of an atom on each thread.
__global__ void keep_radial(SwapView v, NepView m) {
    const std::int64_t thread = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t i = thread / m.nr;
    const int n = static_cast<int>(thread % m.nr);
    if (i >= v.n) return;
    const int si = v.species[i];
    const SwapRow row = row_of(v, i);
    double sum = 0.0;
    for (std::int64_t p = row.begin; p < row.end; ++p) {
        std::int32_t j;
        double r;
        if (!pair_at(v, row, p, j, r) || !felt(v, i, j)) continue;
        const int sj = v.species[j];
        sum += function_at(m.c_radial + (si * m.types + sj) * m.kr * m.nr + n, m.nr, m.kr, r,
                           mean_cutoff(m.rc_radial, si, sj));
    }
    m.kept[i * m.stride + n] = sum;
}

// The sums of harmonics of an angular function of an atom on each thread; the
// first writes the energy of the repulsion.
template <int L>
__global__ void keep_sums(SwapView v, NepView m, double* energies) {
    constexpr int kH = (L + 1) * (L + 1) - 1;
    const std::int64_t thread = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t i = thread / m.na;
    const int k = static_cast<int>(thread % m.na);
    if (i >= v.n) return;
    const int si = v.species[i];
    const SwapRow row = row_of(v, i);
    double sums[kH], energy = 0.0;
#pragma unroll
    for (int h = 0; h < kH; ++h) sums[h] = 0.0;
    for (std::int64_t p = row.begin; p < row.end; ++p) {
        std::int32_t j;
        double d[3], r;
        if (!vector_at(v, row, p, j, d, r) || !felt(v, i, j)) continue;
        const int sj = v.species[j];
        const double rc = mean_cutoff(m.rc_angular, si, sj);
        if (!(r < rc)) continue;
        const double g =
            function_at(m.c_angular + (si * m.types + sj) * m.ka * m.na + k, m.na, m.ka, r, rc);
        const double u[3] = {d[0] / r, d[1] / r, d[2] / r};
        nep::for_harmonics<double, L>(m.l_max, nep::Powers<double, L>(u),
                                      [&](int h, double y) { sums[h] += g * y; });
        if (k == 0) energy += 0.5 * repulsion(m, si, sj, r);
    }
    double* out = m.kept + i * m.stride + m.sums + k * m.harmonics;
#pragma unroll
    for (int h = 0; h < kH; ++h) {
        if (h < m.harmonics) out[h] = sums[h];
    }
    if (k == 0) energies[i] = energy;
}

// Of count atoms from first on, into q (count, invariants), an angular function
// of an atom on each thread.
template <int L>
__global__ void keep_invariants(NepView m, std::int64_t first, std::int64_t count, double* q) {
    const std::int64_t thread = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t i = thread / m.na;
    const int k = static_cast<int>(thread % m.na);
    if (i >= count) return;
    nep::for_invariants<double, L>(
        m.l_max, m.four_body, m.five_body,
        m.kept + (first + i) * m.stride + m.sums + k * m.harmonics,
        [&](int b, double value) { q[i * m.invariants + b * m.na + k] = value; });
}

// The input of a neuron: from the radial descriptors and the invariants.
__device__ inline double input_of(const NepView& m, int species, int k, const double* radial,
                                  const double* q) {
    const double* w = m.w0 + species * (m.nr + m.invariants) * m.neurons + k;
    double input = -m.b0[species * m.neurons + k];
#pragma unroll 4
    for (int d = 0; d < m.nr; ++d) input += w[d * m.neurons] * radial[d];
    w += m.nr * m.neurons;
#pragma unroll 8
    for (int d = 0; d < m.invariants; ++d) input += w[d * m.neurons] * q[d];
    return input;
}

__global__ void keep_inputs(SwapView v, NepView m, std::int64_t first, std::int64_t count,
                            const double* q) {
    const std::int64_t thread = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t i = thread / m.neurons;
    const int k = static_cast<int>(thread % m.neurons);
    if (i >= count) return;
    double* kept = m.kept + (first + i) * m.stride;
    kept[m.inputs + k] = input_of(m, v.species[first + i], k, kept, q + i * m.invariants);
}

__global__ void keep_energy(SwapView v, NepView m, double* energies) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= v.n) return;
    double* kept = m.kept + i * m.stride;
    const double* w1 = m.w1 + v.species[i] * m.neurons;
    double energy = -m.b1;
    for (int k = 0; k < m.neurons; ++k) energy += w1[k] * tanh(kept[m.inputs + k]);
    kept[m.stride - 1] = energy;
    energies[i] += energy;
}

// The number of pairs of each atom, or of those closer than distance.
__global__ void count_near(SwapView v, double distance, double* counts) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= v.n) return;
    const SwapRow row = row_of(v, i);
    int count = 0;
    for (std::int64_t p = row.begin; p < row.end; ++p) {
        std::int32_t j;
        double r;
        count += pair_at(v, row, p, j, r) && r < distance;
    }
    counts[i] = count;
}

// -- the swaps -----------------------------------------------------------------

// What is kept after swap index of a batch, or change of a single atom, from its
// room, with so many whole and far atoms.
__device__ __forceinline__ void keep_trial(const NepView& m, int index, int wholes, int fars) {
    const int t = static_cast<int>(threadIdx.x);
    const std::int64_t room = static_cast<std::int64_t>(index) * m.pairs_most;
    const std::int64_t slot_room = static_cast<std::int64_t>(index) * (m.near_most + 2);
    const std::int32_t* whole_atoms = m.whole_atoms + slot_room;
    const std::int32_t* far_atoms = m.far_atoms + room;
    const std::int32_t* far_pairs = m.far_pairs + room;
    const double* radial_change = m.radial_change + room * m.nr;
    const double* now = m.now + slot_room * m.stride;
    const double* light = m.light + room * (m.neurons + 1);
    for (int task = t; task < wholes * m.stride; task += kTeam) {
        m.kept[static_cast<std::int64_t>(whole_atoms[task / m.stride]) * m.stride +
               task % m.stride] = now[task];
    }
    for (int task = t; task < fars * m.nr; task += kTeam) {
        const int slot = task / m.nr, n = task % m.nr;
        m.kept[static_cast<std::int64_t>(far_atoms[slot]) * m.stride + n] +=
            radial_change[far_pairs[slot] * m.nr + n];
    }
    for (int task = t; task < fars * (m.neurons + 1); task += kTeam) {
        m.kept[static_cast<std::int64_t>(far_atoms[task / (m.neurons + 1)]) * m.stride +
               m.inputs + task % (m.neurons + 1)] = light[task];
    }
}

// The swaps of DeviceSwapEnergy::decide, or, for Single, the changes of single
// atoms of DeviceSwapEnergy::single: these claim nothing, so that they find the
// first pair of an atom among their own.
template <int L, bool Single>
__global__ void nep_decide(SwapView v, NepView m, double beta, std::uint64_t round,
                           bool claimed) {
    constexpr int kMoved = Single ? 1 : 2;
    __shared__ double parts[kTeam];
    __shared__ unsigned masks[kTeam / kLanes];
    __shared__ int lost, shared_atoms;
    const int index = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const std::int32_t a = v.first[index], b = Single ? -1 : v.second[index];
    if (Single && a < 0) return;
    const SwapRow rows[2] = {row_of(v, a), row_of(v, Single ? a : b)};
    const std::int64_t room = static_cast<std::int64_t>(index) * m.pairs_most;
    const std::int64_t near_room = static_cast<std::int64_t>(index) * m.near_most;
    const std::int64_t slot_room = static_cast<std::int64_t>(index) * (m.near_most + 2);
    std::int32_t* atoms = m.atoms + room;
    double* distances = m.distances + room;
    std::int32_t* near_atoms = m.near_atoms + near_room;
    double4a* near_vectors = m.near_vectors + near_room;

    // the pairs of a, then those of b, in the order of their rows; and whether
    // the swap holds all it claimed
    if (t == 0) lost = shared_atoms = 0;
    MDAPY_SYNC_BLOCK();
    const Word mine = monte_carlo::claim_of(round, index);
    bool missed = !Single && claimed && (v.claims[a] != mine || v.claims[b] != mine);
    int pairs = 0, nears = 0, pairs_a = 0, nears_a = 0;
    for (int side = 0; side < kMoved; ++side) {
        for (std::int64_t from = rows[side].begin; from < rows[side].end; from += kTeam) {
            std::int32_t j = 0;
            double d[3] = {0.0, 0.0, 0.0}, r = 0.0;
            const bool inside =
                from + t < rows[side].end && vector_at(v, rows[side], from + t, j, d, r) &&
                (!Single || felt_by_changing(v, a, j));
            const bool near = inside && r < m.nearest;
            const int place = listed<kTeam>(inside, masks, pairs);
            const int near_place = listed<kTeam>(near, masks, nears);
            if (inside) {
                atoms[place] = j;
                distances[place] = r;
                missed = missed || (!Single && claimed && v.claims[j] != mine);
            }
            if (near) {
                near_atoms[near_place] = j;
                near_vectors[near_place] = double4a{d[0] / r, d[1] / r, d[2] / r, r};
            }
        }
        if (side == 0) {
            pairs_a = pairs;
            nears_a = nears;
        }
    }
    if (missed) lost = 1;
    together();
    if (lost != 0) return;
    const int kinds[2] = {v.species[a], Single ? v.second[index] : v.species[b]};
    if constexpr (!Single) {
        if (t == 0) ++v.kept[index];
        if (v.trade[kinds[0] * v.elements + kinds[1]] == 0) return;
    }

    double* radial_own = m.radial_own + room * m.nr;
    double* radial_change = m.radial_change + room * m.nr;
    double* angular_own = m.angular_own + near_room * m.na;
    double* angular_change = m.angular_change + near_room * m.na;
    double* harmonic = m.harmonic + near_room * m.harmonics;
    const auto after_of = [&](std::int32_t j) {
        return j == a ? kinds[1] : j == b ? kinds[0] : v.species[j];
    };
    const auto around = [&](std::int32_t j) { return j != a && j != b; };
    double energy = 0.0;

    // the functions and the harmonics of the pairs, and the repulsion: a pair of
    // a with b, or of either with an image of itself, is in both rows or twice in
    // one, half of it each time
    for (int e = t; e < pairs; e += kTeam) {
        if (!Single && around(atoms[e])) atomicMin(&m.owner[atoms[e]], e);
    }
    for (int task = t; task < pairs * m.nr; task += kTeam) {
        const int e = task / m.nr, side = e >= pairs_a ? 1 : 0;
        const std::int32_t j = atoms[e];
        functions_of(m, m.c_radial, m.rc_radial, m.nr, m.kr, task % m.nr, distances[e],
                     kinds[side], kinds[1 - side], v.species[j], after_of(j), around(j),
                     radial_own[task], radial_change[task]);
    }
    for (int task = t; task < nears * m.na; task += kTeam) {
        const int e = task / m.na, side = e >= nears_a ? 1 : 0;
        const std::int32_t j = near_atoms[e];
        functions_of(m, m.c_angular, m.rc_angular, m.na, m.ka, task % m.na, near_vectors[e].w,
                     kinds[side], kinds[1 - side], v.species[j], after_of(j), around(j),
                     angular_own[task], angular_change[task]);
    }
    for (int e = t; e < nears; e += kTeam) {
        const int side = e >= nears_a ? 1 : 0;
        const std::int32_t j = near_atoms[e];
        const double4a at = near_vectors[e];
        const double u[3] = {at.x, at.y, at.z};
        nep::for_harmonics<double, L>(
            m.l_max, nep::Powers<double, L>(u),
            [&](int h, double y) { harmonic[e * m.harmonics + h] = y; });
        if (!Single && around(j)) atomicMin(&m.near_owner[j], e);
        if (m.zbl) {
            energy += (around(j) ? 1.0 : 0.5) *
                      (repulsion(m, kinds[1 - side], after_of(j), at.w) -
                       repulsion(m, kinds[side], v.species[j], at.w));
        }
    }
    together();

    // the atoms around, each by its first pair; where several reach one, its
    // pairs one after the other
    std::int32_t* whole_atoms = m.whole_atoms + slot_room;
    std::int32_t* whole_pairs = m.whole_pairs + slot_room;
    std::int32_t* far_atoms = m.far_atoms + room;
    std::int32_t* far_pairs = m.far_pairs + room;
    if (t < kMoved) whole_atoms[t] = t == 0 ? a : b;
    int wholes = kMoved, fars = 0;
    // the first pair with the atom of pair e, and whether that of near pair e is
    const auto owner_of = [&](std::int32_t j) {
        if constexpr (Single) {
            int f = 0;
            while (atoms[f] != j) ++f;
            return f;
        } else {
            return m.owner[j];
        }
    };
    const auto owns_near = [&](int e) {
        if constexpr (Single) {
            return first_of(near_atoms, e);
        } else {
            return m.near_owner[near_atoms[e]] == e;
        }
    };
    const auto is_near = [&](std::int32_t j) {
        if constexpr (Single) {
            for (int f = 0; f < nears; ++f) {
                if (near_atoms[f] == j) return true;
            }
            return false;
        } else {
            return m.near_owner[j] != kNoOwner;
        }
    };
    for (int from = 0; from < nears; from += kTeam) {
        const int e = from + t;
        const std::int32_t j = e < nears ? near_atoms[e] : a;
        const bool owns = around(j) && owns_near(e);
        const int place = listed<kTeam>(owns, masks, wholes);
        if (owns) {
            whole_atoms[place] = j;
            whole_pairs[place] = e;
        }
    }
    for (int from = 0; from < pairs; from += kTeam) {
        const int e = from + t;
        const std::int32_t j = e < pairs ? atoms[e] : a;
        const bool there = around(j);
        const bool first = there && owner_of(j) == e;
        if (there && !first) shared_atoms = 1;
        const bool owns = first && !is_near(j);
        const int place = listed<kTeam>(owns, masks, fars);
        if (owns) {
            far_atoms[place] = j;
            far_pairs[place] = e;
        }
    }
    together();
    const bool several = shared_atoms != 0;
    std::int32_t* next = m.next + room;
    std::int32_t* near_next = m.near_next + near_room;
    if (several) {
        for (int e = t; e < pairs; e += kTeam) next[e] = next_of(atoms, e, pairs);
        for (int e = t; e < nears; e += kTeam) near_next[e] = next_of(near_atoms, e, nears);
        together();
        // the changes of the radial descriptors gathered by the first pair of
        // each atom, which no other reads
        for (int task = t; task < pairs * m.nr; task += kTeam) {
            const int e = task / m.nr, n = task % m.nr;
            const std::int32_t j = atoms[e];
            if (!around(j) || next[e] < 0 || owner_of(j) != e) continue;
            double sum = radial_change[task];
            for (int f = next[e]; f >= 0; f = next[f]) sum += radial_change[f * m.nr + n];
            radial_change[task] = sum;
        }
        together();
    }

    // the radial descriptors and the sums of harmonics of the whole atoms
    double* now = m.now + slot_room * m.stride;
    const int sums = m.na * m.harmonics;
    for (int task = t; task < wholes * m.nr; task += kTeam) {
        const int slot = task / m.nr, n = task % m.nr;
        double sum = 0.0;
        if (slot < kMoved) {
            const int end = slot == 0 ? pairs_a : pairs;
#pragma unroll 8
            for (int e = slot == 0 ? 0 : pairs_a; e < end; ++e) sum += radial_own[e * m.nr + n];
        } else {
            const std::int64_t j = whole_atoms[slot];
            sum = m.kept[j * m.stride + n] + radial_change[owner_of(static_cast<std::int32_t>(j)) * m.nr + n];
        }
        now[slot * m.stride + n] = sum;
    }
    for (int task = t; task < wholes * sums; task += kTeam) {
        const int slot = task / sums, x = task % sums, k = x / m.harmonics, h = x % m.harmonics;
        double sum = 0.0;
        if (slot < kMoved) {
            const int end = slot == 0 ? nears_a : nears;
#pragma unroll 8
            for (int e = slot == 0 ? 0 : nears_a; e < end; ++e) {
                sum += angular_own[e * m.na + k] * harmonic[e * m.harmonics + h];
            }
        } else {
            for (int e = whole_pairs[slot]; e >= 0; e = several ? near_next[e] : -1) {
                sum += angular_change[e * m.na + k] * harmonic[e * m.harmonics + h];
            }
            // the vectors from the atom around to those of the swap
            if (odd(h)) sum = -sum;
            sum += m.kept[static_cast<std::int64_t>(whole_atoms[slot]) * m.stride + m.sums + x];
        }
        now[slot * m.stride + m.sums + x] = sum;
    }
    together();

    // the networks
    double* invariant = m.invariant + slot_room * m.invariants;
    double* terms = m.terms + slot_room * m.neurons;
    double* light = m.light + room * (m.neurons + 1);
    double* light_terms = m.light_terms + room * m.neurons;
    for (int task = t; task < wholes * m.na; task += kTeam) {
        const int slot = task / m.na, k = task % m.na;
        nep::for_invariants<double, L>(
            m.l_max, m.four_body, m.five_body,
            now + slot * m.stride + m.sums + k * m.harmonics, [&](int which, double value) {
                invariant[slot * m.invariants + which * m.na + k] = value;
            });
    }
    together();
    for (int task = t; task < wholes * m.neurons; task += kTeam) {
        const int slot = task / m.neurons, k = task % m.neurons;
        const int species = slot < kMoved ? kinds[1 - slot] : v.species[whole_atoms[slot]];
        double* own = now + slot * m.stride;
        const double input = input_of(m, species, k, own, invariant + slot * m.invariants);
        own[m.inputs + k] = input;
        terms[k * wholes + slot] = m.w1[species * m.neurons + k] * tanh(input);
    }
    for (int task = t; task < fars * m.neurons; task += kTeam) {
        const int slot = task / m.neurons, k = task % m.neurons;
        const std::int64_t j = far_atoms[slot];
        const int species = v.species[j];
        const double* change = radial_change + far_pairs[slot] * m.nr;
        const double* w = m.w0 + species * (m.nr + m.invariants) * m.neurons + k;
        double input = m.kept[j * m.stride + m.inputs + k];
#pragma unroll 4
        for (int n = 0; n < m.nr; ++n) input += w[n * m.neurons] * change[n];
        light[slot * (m.neurons + 1) + k] = input;
        light_terms[k * fars + slot] = m.w1[species * m.neurons + k] * tanh(input);
    }
    together();

    // the energy
    for (int slot = t; slot < wholes; slot += kTeam) {
        double sum = -m.b1;
#pragma unroll 8
        for (int k = 0; k < m.neurons; ++k) sum += terms[k * wholes + slot];
        now[(slot + 1) * m.stride - 1] = sum;
        energy += sum - m.kept[(static_cast<std::int64_t>(whole_atoms[slot]) + 1) * m.stride - 1];
    }
    for (int slot = t; slot < fars; slot += kTeam) {
        double sum = -m.b1;
#pragma unroll 8
        for (int k = 0; k < m.neurons; ++k) sum += light_terms[k * fars + slot];
        light[(slot + 1) * (m.neurons + 1) - 1] = sum;
        energy += sum - m.kept[(static_cast<std::int64_t>(far_atoms[slot]) + 1) * m.stride - 1];
    }
    __threadfence_block();
    energy = block_sum<kTeam>(parts, energy);
    if constexpr (Single) {
        if (t == 0) {
            v.changes[index] = energy;
            m.counts[2 * index] = wholes;
            m.counts[2 * index + 1] = fars;
        }
    } else {
        const bool accept = accepts(v, index, beta, energy);
        if (accept) keep_trial(m, index, wholes, fars);
        MDAPY_SYNC_BLOCK();
        for (int e = t; e < pairs; e += kTeam) {
            m.owner[atoms[e]] = m.near_owner[atoms[e]] = kNoOwner;
        }
        if (t == 0) settle(v, index, accept, energy);
    }
}

// What is kept after the changes of single atoms made.
__global__ void nep_keep(NepView m, const std::uint8_t* made) {
    const int index = static_cast<int>(blockIdx.x);
    if (made[index] != 0) keep_trial(m, index, m.counts[2 * index], m.counts[2 * index + 1]);
}

class NepSwaps final : public DeviceSwapEnergy {
public:
    explicit NepSwaps(const calculators::NepModel& model) {
        view_.types = model.types;
        view_.nr = model.n_radial + 1;
        view_.na = model.n_angular + 1;
        view_.kr = model.k_radial + 1;
        view_.ka = model.k_angular + 1;
        view_.l_max = model.l_max;
        view_.harmonics = model.harmonic_count();
        view_.neurons = model.neurons;
        view_.invariants = model.dim - view_.nr;
        view_.four_body = model.four_body;
        view_.five_body = model.five_body;
        view_.zbl = !model.zbl.empty();
        view_.sums = view_.nr;
        view_.inputs = view_.sums + view_.na * view_.harmonics;
        view_.stride = view_.inputs + view_.neurons + 1;
        view_.nearest = *std::max_element(model.rc_angular.begin(), model.rc_angular.end());
        view_.b1 = model.b1;
        const auto up = [](Buffer<double>& to, const std::vector<double>& from) {
            to.upload(from.data(), from.size());
            return to.data();
        };
        const auto series = [&](Buffer<double>& to, const std::vector<double>& swapped,
                                int functions, int count) {
            const std::size_t size = static_cast<std::size_t>(functions) * count;
            std::vector<double> c(swapped.size());
            for (std::size_t pair = 0; pair * size < c.size(); ++pair) {
                for (int n = 0; n < functions; ++n) {
                    const std::size_t at = pair * size + n;
                    nep::chebyshev_series(
                        swapped.data() + at, functions, count,
                        [&](int k, double value) { c[at + k * functions] = value; });
                }
            }
            return up(to, c);
        };
        view_.rc_radial = up(rc_radial_, model.rc_radial);
        view_.rc_angular = up(rc_angular_, model.rc_angular);
        view_.c_radial = series(c_radial_, model.c_radial_swapped, view_.nr, view_.kr);
        view_.c_angular = series(c_angular_, model.c_angular_swapped, view_.na, view_.ka);
        std::vector<double> w0(model.w0_swapped);
        for (std::size_t k = 0; k < w0.size(); ++k) {
            w0[k] *= model.q_scaler[k / model.neurons % model.dim];
        }
        view_.w0 = up(w0_, w0);
        view_.b0 = up(b0_, model.b0);
        view_.w1 = up(w1_, model.w1);
        view_.zbl_rows = up(zbl_, model.zbl);
    }

    bool directions() const override { return true; }

    void start(const SwapView& v, double* room) override {
        const auto n = static_cast<std::size_t>(v.n);
        kept_.resize(n * static_cast<std::size_t>(view_.stride));
        view_.kept = kept_.data();
        for (Buffer<int>* owner : {&owner_, &near_owner_}) {
            owner->resize(n);
            MDAPY_CUDA(cudaMemset(owner->data(), kNoOwner & 0xff, n * sizeof(int)));
        }
        view_.owner = owner_.data();
        view_.near_owner = near_owner_.data();
        const auto most = [&](double distance) {
            count_near<<<blocks(v.n), kBlock>>>(v, distance, room);
            MDAPY_LAUNCHED();
            return std::max(1, 2 * static_cast<int>(largest(room, v.n)));
        };
        pairs_most_ = most(2.0 * sqrt(v.cutsq));
        near_most_ = most(view_.nearest);
        swaps_ = 0;
    }

    void refresh(const SwapView& v, double* energies) override {
        const NepView m = view_;
        keep_radial<<<blocks(v.n * m.nr), kBlock>>>(v, m);
        MDAPY_LAUNCHED();
        if (m.l_max > 4) {
            keep_sums<8><<<blocks(v.n * m.na), kBlock>>>(v, m, energies);
        } else {
            keep_sums<4><<<blocks(v.n * m.na), kBlock>>>(v, m, energies);
        }
        MDAPY_LAUNCHED();
        const std::int64_t most = std::min<std::int64_t>(v.n, kAtOnce);
        invariants_.resize(static_cast<std::size_t>(most * m.invariants));
        double* q = invariants_.data();
        for (std::int64_t first = 0; first < v.n; first += most) {
            const std::int64_t count = std::min(most, v.n - first);
            if (m.l_max > 4) {
                keep_invariants<8><<<blocks(count * m.na), kBlock>>>(m, first, count, q);
            } else {
                keep_invariants<4><<<blocks(count * m.na), kBlock>>>(m, first, count, q);
            }
            MDAPY_LAUNCHED();
            keep_inputs<<<blocks(count * m.neurons), kBlock>>>(v, m, first, count, q);
            MDAPY_LAUNCHED();
        }
        keep_energy<<<blocks(v.n), kBlock>>>(v, m, energies);
        MDAPY_LAUNCHED();
    }

    void decide(const SwapView& v, unsigned swaps, double beta, std::uint64_t round,
                bool claimed) override {
        make_room(swaps, 2);
        if (view_.l_max > 4) {
            nep_decide<8, false><<<swaps, kTeam>>>(v, view_, beta, round, claimed);
        } else {
            nep_decide<4, false><<<swaps, kTeam>>>(v, view_, beta, round, claimed);
        }
    }

    void single(const SwapView& v, unsigned count, const Decisions& decided) override {
        make_room(count, 1);
        if (view_.l_max > 4) {
            nep_decide<8, true><<<count, kTeam>>>(v, view_, 0.0, 0, false);
        } else {
            nep_decide<4, true><<<count, kTeam>>>(v, view_, 0.0, 0, false);
        }
        MDAPY_LAUNCHED();
        if (!decided) return;
        if (const std::uint8_t* made = decided(0, count)) {
            nep_keep<<<count, kTeam>>>(view_, made);
            MDAPY_LAUNCHED();
        }
    }

private:
    // For so many swaps, or changes of so many atoms each, 2 or 1, which reach
    // half the pairs.
    void make_room(unsigned swaps, int moved) {
        if (swaps == swaps_ && moved == moved_) return;
        NepView& m = view_;
        m.pairs_most = std::max(1, pairs_most_ * moved / 2);
        m.near_most = std::max(1, near_most_ * moved / 2);
        const std::size_t pairs = static_cast<std::size_t>(swaps) * m.pairs_most;
        const std::size_t near = static_cast<std::size_t>(swaps) * m.near_most;
        const std::size_t slots = near + 2 * static_cast<std::size_t>(swaps);
        const auto of = [](auto& buffer, std::size_t size) {
            buffer.resize(size);
            return buffer.data();
        };
        m.atoms = of(atoms_, pairs);
        m.distances = of(distances_, pairs);
        m.next = of(next_, pairs);
        m.near_atoms = of(near_atoms_, near);
        m.near_vectors = of(near_vectors_, near);
        m.near_next = of(near_next_, near);
        m.whole_atoms = of(whole_atoms_, slots);
        m.whole_pairs = of(whole_pairs_, slots);
        m.far_atoms = of(far_atoms_, pairs);
        m.far_pairs = of(far_pairs_, pairs);
        m.radial_own = of(radial_own_, pairs * m.nr);
        m.radial_change = of(radial_change_, pairs * m.nr);
        m.angular_own = of(angular_own_, near * m.na);
        m.angular_change = of(angular_change_, near * m.na);
        m.harmonic = of(harmonic_, near * m.harmonics);
        m.now = of(now_, slots * m.stride);
        m.invariant = of(invariant_, slots * m.invariants);
        m.terms = of(terms_, slots * m.neurons);
        m.light = of(light_, pairs * (m.neurons + 1));
        m.light_terms = of(light_terms_, pairs * m.neurons);
        if (moved == 1) m.counts = of(counts_, 2 * static_cast<std::size_t>(swaps));
        swaps_ = swaps;
        moved_ = moved;
    }

    NepView view_{};
    unsigned swaps_ = 0;  // that the room is for
    int moved_ = 2;
    int pairs_most_ = 1, near_most_ = 1;  // of two atoms
    Buffer<double> rc_radial_, rc_angular_, c_radial_, c_angular_, w0_, b0_, w1_, zbl_;
    Buffer<double> kept_, invariants_;
    Buffer<int> owner_, near_owner_, counts_;
    Buffer<std::int32_t> atoms_, next_, near_atoms_, near_next_, whole_atoms_, whole_pairs_,
        far_atoms_, far_pairs_;
    Buffer<double4a> near_vectors_;
    Buffer<double> distances_, radial_own_, radial_change_, angular_own_, angular_change_,
        harmonic_, now_, invariant_, terms_, light_, light_terms_;
};

}  // namespace

std::unique_ptr<DeviceSwapEnergy> make_nep_swaps(const calculators::NepModel& model) {
    return std::make_unique<NepSwaps>(model);
}

}  // namespace mdapy::cuda
