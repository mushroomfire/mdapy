// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The loss of a batch of frames and its gradient by the parameters of a local
// MIRAP model (S, M, L: no message layers), written once over a Backend: the
// processor (mirap_gradient.cpp, the reference of the tests) or the GPU
// (train/gradient.cu).
//
// With S^b_klm = sum_j chi f_k Y_lm and R^b_k = sum_j chi f_k over the
// neighbors j of element b, the moments are A_clm = sum_bk C^b_kc S^b_klm over
// sqrt(sum chi^2 + 1/4), the scalar ones from R alike, and
//   C^b_kc = (1 + gamma_bc) W_kc + sum_m U_bcm V_km + delta_k0 beta_bc.
// S and R do not depend on the parameters. The steps:
//   1. S, R; the energy of each atom and, in reverse, dE/dS, dE/dR; the forces
//      F and the virials W = -sum r^T dE/dr from the pairs.
//   2. The loss L; w = dL/dE and Q = dL/dW of each frame, v = dL/dF.
//   3. The same energy and reverse pass on the numbers x + eps x', the tangents
//      x' those of the pair vectors r' = v_i - v_j - r Q, from the seed
//      1 + eps w. For a linear map y = x P, dL/dP is the part in eps of
//      sum x^T (dE/dy), over the atoms.
//
// Real is the number of the products over the atoms, float or double. The
// energies, the virials, the loss and its slopes by them are double in both.
//
// A Backend has
//   Memory         moved with its address: reserve(bytes) keeps it where it is
//                  large enough, its values lost where not; address()
//   upload(p, from, n), download(p, to, n), fill_zero(p, n), wait()
//   each(n, f)     f(i) for i < n, in any order and at once
//   teams<Real>(n, scratch, f)
//                  f(i, team) for i < n on every thread of a Team with scratch
//                  numbers in common, at most kScratch bytes
//   multiply(ta, tb, rows, columns, depth, a, a_row, b, b_row, c, c_row, add)
//                  C = op(A) op(B), or C += with add, row-major, the rows a_row,
//                  b_row, c_row apart
//   multiply_each(count, a_step, b_step, c_step, ta, ...)
//                  the same for count matrices A, B, C, each a_step, b_step, c_step
//                  numbers after the one before

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "calculators/mirap_gradient_terms.h"
#include "calculators/mirap_optimizer.h"

namespace mdapy::calculators::training {

// The architecture. The readout as the lists of calculators/mirap.h over
// Z = [mixed moments of l = 1..l_max | probes], here of one atom: degree l at
// mixed[l] + m widths[l] + c, its probes at probes[l] + m ranks[l] + k (the
// mixed moments themselves where ranks[l] = widths[l]).
struct Architecture {
    int types = 0, basis = 0, modes = 0, l_max = 0;
    std::vector<int> widths, ranks;
    int embedding = 0;
    std::vector<int> neurons;
    int experts = 0;  // 0: none
    int gate_embedding = 0, gate_hidden = 0;
    double rc_radial = 0, rc_angular = 0;
    int features = 0;  // widths[0] scalars, the invariants, then the two normalizers
    int inter_size = 0;
    std::vector<int> quad, cubic, inter, square;     // rows (f, u, v), (f, u, v, w), (k, u, v), (f, k)
    std::vector<double> quad_c, cubic_c, inter_c;
    std::vector<double> zbl;  // (types^2, 4), or empty: zbl_energy

    // checked and completed by complete()
    int z_size = 0, moments = 0;  // the entries of Z, the mixed moments among them
    int mixed[kMaxL + 1] = {}, probes[kMaxL + 1] = {};

    void complete() {
        if (l_max < 1 || l_max > kMaxL || basis < 1 || basis > kMaxBasis || types < 1 ||
            static_cast<int>(widths.size()) != l_max + 1 ||
            static_cast<int>(ranks.size()) != l_max + 1 || neurons.empty() ||
            static_cast<int>(neurons.size()) > kMaxLayers) {
            throw std::invalid_argument("a MIRAP model this training does not support");
        }
        for (int l = 2; l <= l_max; ++l) {
            if (widths[l] > widths[1]) throw std::invalid_argument("widths[l] > widths[1]");
        }
        z_size = 0;
        for (int l = 1; l <= l_max; ++l) {
            mixed[l] = z_size;
            z_size += (2 * l + 1) * widths[l];
        }
        moments = z_size;
        for (int l = 1; l <= l_max; ++l) {
            probes[l] = mixed[l];
            if (ranks[l] == widths[l]) continue;
            probes[l] = z_size;
            z_size += (2 * l + 1) * ranks[l];
        }
        const auto check = [](const std::vector<int>& list, std::size_t row, std::size_t terms,
                              int first, int rest) {
            if (list.size() != row * terms) throw std::invalid_argument("a list of the readout");
            for (std::size_t k = 0; k < list.size(); ++k) {
                if (list[k] < 0 || list[k] >= (k % row == 0 ? first : rest)) {
                    throw std::invalid_argument("an index of the readout");
                }
            }
        };
        check(quad, 3, quad_c.size(), features, z_size);
        check(cubic, 4, cubic_c.size(), features, z_size);
        check(inter, 3, inter_c.size(), inter_size, z_size);
        check(square, 2, square.size() / 2, features, inter_size);
        if (!zbl.empty() && zbl.size() != 4u * types * types) {
            throw std::invalid_argument("the ZBL table");
        }
    }
};

// A parameter: its name in mirap, its shape and its place in the flat vector
// of all of them.
struct Parameter {
    std::string name;
    std::vector<std::int64_t> shape;
    std::int64_t offset = 0, size = 0;
};

// The places of the parameters.
struct Layout {
    std::vector<Parameter> list;
    std::int64_t size = 0;
    std::int64_t w[2], v[2], gamma[2], beta[2], u[2];  // radial, angular
    std::int64_t mix[kMaxL + 1] = {}, probe[kMaxL + 1] = {};
    std::int64_t emb = 0, hidden_w[kMaxLayers] = {}, hidden_b[kMaxLayers] = {};
    std::int64_t w_out = 0, linear = 0;
    std::int64_t gate_emb = 0, gate_w1 = 0, gate_b1 = 0, gate_w2 = 0, gate_b2 = 0;

    explicit Layout(const Architecture& a) {
        const char* tags[2] = {"rad", "ang"};
        for (int s = 0; s < 2; ++s) {
            const std::string tag = tags[s];
            const int width = a.widths[s];
            w[s] = add("w_" + tag, {a.basis, width});
            v[s] = add("v_" + tag, {a.basis, a.modes});
            gamma[s] = add("gamma_" + tag, {a.types, width});
            beta[s] = add("beta_" + tag, {a.types, width});
            u[s] = add("u_" + tag, {a.types, width, a.modes});
        }
        for (int l = 1; l <= a.l_max; ++l) {
            mix[l] = add("readout.mix." + std::to_string(l), {a.widths[l], a.widths[l]});
        }
        for (int l = 1; l <= a.l_max; ++l) {
            if (a.ranks[l] == a.widths[l]) continue;
            probe[l] = add("readout.probe." + std::to_string(l), {a.widths[l], a.ranks[l]});
        }
        emb = add("type_emb", {a.types, a.embedding});
        int in = a.features + a.embedding;
        for (std::size_t i = 0; i < a.neurons.size(); ++i) {
            const int out = a.neurons[i];
            const std::string index = std::to_string(i);
            hidden_w[i] = a.experts ? add("w_hidden." + index, {a.experts, in, out})
                                    : add("w_hidden." + index, {in, out});
            hidden_b[i] = a.experts ? add("b_hidden." + index, {a.experts, out})
                                    : add("b_hidden." + index, {out});
            in = out;
        }
        w_out = add("w_out", {a.types, in});
        linear = add("lin_w", {a.types, a.features});
        if (a.experts) {
            gate_emb = add("mole_emb", {a.types, a.gate_embedding});
            gate_w1 = add("mole_w1", {a.gate_embedding, a.gate_hidden});
            gate_b1 = add("mole_b1", {a.gate_hidden});
            gate_w2 = add("mole_w2", {a.gate_hidden, a.experts});
            gate_b2 = add("mole_b2", {a.experts});
        }
    }

private:
    std::int64_t add(const std::string& name, std::vector<std::int64_t> shape) {
        Parameter p;
        p.name = name;
        p.shape = std::move(shape);
        p.offset = size;
        p.size = 1;
        for (const std::int64_t n : p.shape) p.size *= n;
        size += p.size;
        list.push_back(p);
        return p.offset;
    }
};

// The numbers of a model: the parameters in the places of its Layout, and
// those that are not trained by the gradient.
struct Numbers {
    const double *parameters, *e_ref, *q_mean, *q_inv_std;
};

// Frames one after the other: the atoms of frame f are frames[f] ..
// frames[f + 1] - 1, and their pairs in the order of FrameBatch
// (calculators/mirap_batch.h), the vectors in the Real of the session. Labels: the
// energy of a frame, the forces of an atom and the virial of a frame
// (-sum r^T dE/dr, 9 numbers) count where has_ is not zero.
struct Batch {
    std::int64_t atoms = 0, frames_count = 0;
    int slots = 0;
    std::int64_t most = 0, most_near = 0;
    const std::int32_t* species = nullptr;
    const std::int64_t *frames = nullptr, *first = nullptr, *near = nullptr;
    const std::int32_t* neighbors = nullptr;
    const void* vectors = nullptr;
    const double *energy = nullptr, *forces = nullptr, *virial = nullptr, *weight = nullptr;
    const std::uint8_t *has_energy = nullptr, *has_forces = nullptr, *has_virial = nullptr;
    double lambda_e = 0, lambda_f = 0, lambda_v = 0;
};

// A batch in the memory of a session's backend.
struct Prepared {
    virtual ~Prepared() = default;
};

struct Outcome {
    double loss = 0;
    std::vector<double> energies, forces, virials;  // of the frames, the atoms, the frames
    std::vector<double> gradient;                   // as the parameters
};

// The matrices of the parameters, which Muon trains, and the ranges of the
// rest: the modulation by the element, the embeddings, the gate, the biases, the
// linear term, and what has a single row or column.
inline void parameter_groups(const Layout& at, std::vector<Matrices>& matrices, std::vector<Range>& rest) {
    for (const Parameter& p : at.list) {
        bool matrix = p.shape.size() > 1 && p.shape.back() > 1 && p.shape[p.shape.size() - 2] > 1;
        for (const char* start : {"gamma_", "beta_", "u_", "type_emb", "b_hidden", "lin_w", "mole_"}) {
            if (p.name.rfind(start, 0) == 0) matrix = false;
        }
        if (matrix) {
            const int rows = static_cast<int>(p.shape[p.shape.size() - 2]), columns = static_cast<int>(p.shape.back());
            matrices.push_back({p.offset, static_cast<int>(p.size / rows / columns), rows, columns});
        } else if (!rest.empty() && rest.back().last == p.offset) {
            rest.back().last += p.size;
        } else {
            rest.push_back({p.offset, p.offset + p.size});
        }
    }
}

// The state of the optimizer in the places of the parameters.
struct OptimizerState {
    std::vector<double> states[3];
    std::int64_t steps = 0;
};

// The mean, the least and the largest value of each feature over the atoms.
struct FeatureRanges {
    std::vector<double> mean, least, most;
};

// The gradients of one architecture, its memory and tables kept from step to
// step.
struct Session {
    virtual ~Session() = default;
    virtual void set_model(const Numbers& numbers) = 0;
    // puts a batch into memory of its own, on any thread, also while another one
    // is in a step
    virtual std::unique_ptr<Prepared> prepare(const Batch& batch) = 0;
    virtual void load(std::unique_ptr<Prepared> batch) = 0;  // the batch of the next steps
    virtual double step() = 0;       // the loss of the batch; its gradient stays in the session
    virtual double evaluate() = 0;   // the loss without its gradient, of which outcome has none then
    virtual void wait() = 0;         // until the work of step is done
    virtual Outcome outcome() = 0;   // of the last step
    virtual const std::vector<double>& energies() const = 0;  // of its frames
    // changes the parameters by the gradient of the last step; its norm before it
    // was scaled down
    virtual double update(double rate, double decay) = 0;
    virtual std::vector<double> parameters() = 0;
    virtual void set_references(const double* e_ref) = 0;
    virtual OptimizerState optimizer_state() = 0;
    virtual void set_optimizer_state(const double* const* states, std::int64_t steps) = 0;
    virtual FeatureRanges feature_ranges() = 0;  // of the batch, not standardized
};

// 1 of Real, 2 of Jet<Real, 1>
template <class Num>
constexpr int numbers_in = sizeof(Num) / sizeof(real_of<Num>);

// The threads that share the work on one atom, or one thread for all of it.
template <class Real>
struct Team {
    int rank, size;
    Real* scratch;
    // the numbers the threads wrote before it can be read by all after it
    MDAPY_HD void barrier() const {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        MDAPY_SYNC_BLOCK();  // cuda/portable.cuh
#endif
    }
};
constexpr int kLanes = 32, kCrews = 4, kTeam = kLanes * kCrews;  // threads of a warp, warps, threads

// Sums of products of three numbers, sum_t c_t x[a_t] x[b_t] x[d_t], for a team:
// a long sum is cut into parts, the parts sorted by their length and dealt in
// slices of 32, one for each lane of a warp, to its four warps. Term t of the
// lane is at start[slice] + 32 t + lane.
struct ProductList {
    struct Term {
        std::uint16_t a, b, d, unused;
    };
    std::vector<Term> terms;
    std::vector<double> c;
    std::vector<int> crews, start, length, part;  // slices of a warp; of a slice; of a lane; its part or -1
    std::vector<int> parts;                       // the parts of sum u: parts[u] .. parts[u + 1] - 1

    struct Product {
        int a, b, d;
        double c;
    };
    explicit ProductList(const std::vector<std::vector<Product>>& sums) {
        std::size_t total = 0;
        for (const auto& sum : sums) total += sum.size();
        const std::size_t most = std::max<std::size_t>(16, total / (2 * kTeam));
        struct Part {
            std::size_t sum, first, size;
            int id;
        };
        std::vector<Part> all;
        for (std::size_t u = 0; u < sums.size(); ++u) {
            parts.push_back(static_cast<int>(all.size()));
            for (std::size_t first = 0; first < sums[u].size(); first += most) {
                all.push_back({u, first, std::min(most, sums[u].size() - first), static_cast<int>(all.size())});
            }
        }
        parts.push_back(static_cast<int>(all.size()));
        std::stable_sort(all.begin(), all.end(), [](const Part& x, const Part& y) { return x.size > y.size; });
        std::vector<std::vector<std::size_t>> dealt(kCrews);
        std::vector<std::size_t> load(kCrews);
        for (std::size_t first = 0; first < all.size(); first += kLanes) {
            const auto crew = std::min_element(load.begin(), load.end()) - load.begin();
            dealt[crew].push_back(first);
            load[crew] += all[first].size;
        }
        crews.push_back(0);
        for (const auto& mine : dealt) {
            for (const std::size_t first : mine) {
                const std::size_t at = terms.size();
                start.push_back(static_cast<int>(at));
                terms.resize(at + kLanes * all[first].size);
                c.resize(terms.size());
                for (std::size_t lane = 0; lane < static_cast<std::size_t>(kLanes); ++lane) {
                    const bool used = first + lane < all.size();
                    length.push_back(used ? static_cast<int>(all[first + lane].size) : 0);
                    part.push_back(used ? all[first + lane].id : -1);
                    if (!used) continue;
                    const Part& p = all[first + lane];
                    for (std::size_t t = 0; t < p.size; ++t) {
                        const Product& x = sums[p.sum][p.first + t];
                        terms[at + kLanes * t + lane] = {static_cast<std::uint16_t>(x.a),
                                                         static_cast<std::uint16_t>(x.b),
                                                         static_cast<std::uint16_t>(x.d), 0};
                        c[at + kLanes * t + lane] = x.c;
                    }
                }
            }
            crews.push_back(static_cast<int>(start.size()));
        }
    }
};

// A sum that several atoms may add to at once.
template <class Real>
MDAPY_HD inline void add_shared(Real* to, Real x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    atomicAdd(to, x);
#else
    *to += x;
#endif
}

// Numbers of which each is a Num: the values, and with a Jet the derivatives
// after them.
template <class Real>
struct Pair {
    Real* p = nullptr;
    std::int64_t half = 0;
};
template <class Num, class Real>
MDAPY_HD inline Num get(const Pair<Real>& a, std::int64_t i) {
    if constexpr (std::is_same_v<Num, Real>) {
        return a.p[i];
    } else {
        Num x;
        x.v = a.p[i];
        x.d[0] = a.p[a.half + i];
        return x;
    }
}
template <class Num, class Real>
MDAPY_HD inline void put(const Pair<Real>& a, std::int64_t i, const Num& x) {
    if constexpr (std::is_same_v<Num, Real>) {
        a.p[i] = x;
    } else {
        a.p[i] = x.v;
        a.p[a.half + i] = x.d[0];
    }
}

// A ProductList where the threads read it.
template <class Real>
struct Products {
    const ProductList::Term* terms;
    const Real* c;
    const int *crews, *start, *length, *part, *parts;

    // the parts of the sums over x, to out
    template <class Num>
    MDAPY_HD void run(const Team<Real>& team, const Pair<Real>& x, const Pair<Real>& out) const {
        const bool alone = team.size == 1;
        const int crew = alone ? 0 : team.rank / kLanes, own = alone ? 0 : team.rank % kLanes;
        const int last = alone ? kCrews : crew + 1, lanes = alone ? kLanes : own + 1;
        for (int slice = crews[crew]; slice < crews[last]; ++slice) {
            for (int lane = own; lane < lanes; ++lane) {
                const int at = start[slice] + lane, count = length[slice * kLanes + lane];
                Num sum(Real(0));
                for (int t = 0; t < count; ++t) {
                    const ProductList::Term term = terms[at + kLanes * t];
                    sum = sum + get<Num>(x, term.a) * get<Num>(x, term.b) * (get<Num>(x, term.d) * c[at + kLanes * t]);
                }
                if (part[slice * kLanes + lane] >= 0) put<Num>(out, part[slice * kLanes + lane], sum);
            }
        }
    }
    // sum u from its parts
    template <class Num>
    MDAPY_HD Num total(const Pair<Real>& out, int u) const {
        Num sum(Real(0));
        for (int p = parts[u]; p < parts[u + 1]; ++p) sum = sum + get<Num>(out, p);
        return sum;
    }
};

// What the steps read and write. Blocks of a degree l lie one after the other,
// each over all atoms, so that a matrix product can sum over the atoms and m:
// S at ((slot n + i) (2l + 1) + m) basis + k from n slots (l^2 - 1) basis;
// moments at (i (2l + 1) + m) width + c from n mixed[l] (or n probes[l]). A
// slot is an element of the frame, by its place among those of its group.
template <class Real>
struct Work {
    std::int64_t n, frames_count;
    int types, slots, basis, l_max, features, embedding, z_size, inter_size;
    int widths[kMaxL + 1], ranks[kMaxL + 1], mixed[kMaxL + 1], probes[kMaxL + 1];
    Real rc_radial, rc_angular;
    const Real* zbl;
    // The products of the readout over the entries of Z, then 1, then the
    // coupled components (z_all in number): these from Z, the features from all;
    // and their reverse to dE/dZ, over those entries and then the derivatives by
    // the features and by the coupled components.
    Products<Real> coupling, invariants, reverse;
    int z_all, forward_parts, reverse_parts;
    const int* square;  // the feature of each coupled component
    // of each entry of Z its degree, m and channel, its block, the entries of the
    // block for an atom, the place in them
    const int *z_l, *z_m, *z_c, *z_block, *z_stride, *z_place;
    const Real *c_radial, *c_angular;  // (types, basis, width)
    const Real *mix[kMaxL + 1], *probe[kMaxL + 1];
    const Real *emb, *w_out, *linear, *q_mean, *q_inv_std;
    const double* e_ref;
    const std::int32_t *species, *frame, *slot;  // slot: the place of the atom's own element
    const std::int32_t *elements, *slot_of;      // (frames, slots), -1 for none; (frames, types)
    const std::int64_t* frames;
    // The pairs of atom i with neighbors in slot b: pair_first[i slots + b] ..
    // pair_first[i slots + b + 1] - 1, those within the angular cutoff first, up
    // to angular_last[i slots + b]; the most pairs a team takes at a time, of all
    // and within the angular cutoff.
    const std::int64_t *pair_first, *angular_last;
    int most_radial, most_angular;
    const std::int32_t* neighbors;
    const Real* vectors;
    const Real *labels, *weight;  // of the forces; of the frames
    const std::uint8_t* has_forces;
    Real force_factor;
    double *energies, *forces_norm, *frame_energies, *frame_virials;
    Real *forces, *virials;
    const Real *seed, *q;  // w and Q of the frames
    Real* v;
    Pair<Real> r, s, count_r, count_a;           // R, S, the sums of chi^2
    Pair<Real> a0, x, z, coupled, input;         // moments and the input of the net
    int moments;
    Pair<Real> a0_bar, x_bar, z_bar, input_bar;  // a0_bar, x_bar: of the sums before the norm
    Pair<Real> one_hot;
    Real *r_bar, *s_bar, *count_r_bar, *count_a_bar;

    MDAPY_HD std::int64_t at_z(int u, std::int64_t i) const {
        return n * z_block[u] + i * z_stride[u] + z_place[u];
    }
    MDAPY_HD std::int64_t at_s(int l, int b, std::int64_t i, int m) const {
        return (n * slots * (l * l - 1) + (b * n + i) * (2 * l + 1) + m) * basis;
    }
    MDAPY_HD std::int64_t at_x(int l, std::int64_t i, int m) const {
        return n * mixed[l] + (i * (2 * l + 1) + m) * widths[l];
    }
    MDAPY_HD std::int64_t at_p(int l, std::int64_t i, int m) const {
        return n * probes[l] + (i * (2 * l + 1) + m) * ranks[l];
    }
};

// l of the harmonic l^2 + l + m
MDAPY_HD inline int degree_of(int lm) {
    int l = 0;
    while ((l + 1) * (l + 1) <= lm) ++l;
    return l;
}

// The vector of pair p of atom i.
template <class Num, class Real>
MDAPY_HD inline void pair_vector(const Work<Real>& w, std::int64_t i, std::int64_t p, Num* e) {
    const Real* d = w.vectors + 3 * p;
    for (int a = 0; a < 3; ++a) {
        e[a] = Num(d[a]);
        if constexpr (!std::is_same_v<Num, Real>) {
            const std::int64_t j = w.neighbors[p];
            const Real* q = w.q + 9 * std::int64_t(w.frame[i]);
            e[a].d[0] = w.v[3 * i + a] - w.v[3 * j + a] - (d[0] * q[a] + d[1] * q[3 + a] + d[2] * q[6 + a]);
        }
    }
}

// The sums over the neighbors of an atom. A thread takes a pair and writes its
// functions to the scratch, then takes sums and adds the pairs of each.
template <class Num, class Real>
struct PairSums {
    Work<Real> w;
    static int half(const Work<Real>& w) {
        const int harmonics_count = (w.l_max + 1) * (w.l_max + 1) - 1;
        return std::max(w.most_radial * (w.basis + 1), w.most_angular * (w.basis + harmonics_count + 1));
    }
    static int scratch(const Work<Real>& w) { return numbers_in<Num> * half(w); }
    int half_size;

    // the sum over pairs first .. last - 1 of the scratch of function f, times
    // function g where it is not negative; added to the sum at `to` but for the
    // first ones
    MDAPY_HD void add(const Pair<Real>& of, int most, int f, int g, int first, int last, bool more,
                      const Pair<Real>& to, std::int64_t at) const {
        Num sum = more ? get<Num>(to, at) : Num(Real(0));
        for (int p = first; p < last; ++p) {
            const Num x = get<Num>(of, f * most + p);
            sum = sum + (g < 0 ? x : x * get<Num>(of, g * most + p));
        }
        put<Num>(to, at, sum);
    }

    MDAPY_HD void operator()(std::int64_t i, const Team<Real>& team) const {
        const Pair<Real> of{team.scratch, half_size};
        const std::int64_t* first = w.pair_first + i * w.slots;
        const std::int64_t* angular = w.angular_last + i * w.slots;
        const int harmonics_count = (w.l_max + 1) * (w.l_max + 1) - 1, all = harmonics_count * w.basis;
        Num e[3], f[kMaxBasis];
        // the radial functions, over the pairs of all slots
        const int pairs = static_cast<int>(first[w.slots] - first[0]);
        for (int start = 0; start == 0 || start < pairs; start += w.most_radial) {
            const int count = pairs - start < w.most_radial ? pairs - start : w.most_radial;
            team.barrier();
            for (int p = team.rank; p < count; p += team.size) {
                pair_vector(w, i, first[0] + start + p, e);
                const Num r = root(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
                Num chi(Real(0));
                if (value_of(r) < w.rc_radial) chi = envelope(r, w.rc_radial);
                radial_functions(r, w.rc_radial, w.basis, f);
                for (int k = 0; k < w.basis; ++k) put<Num>(of, k * w.most_radial + p, chi * f[k]);
                put<Num>(of, w.basis * w.most_radial + p, chi * chi);
            }
            team.barrier();
            for (int t = team.rank; t <= w.slots * w.basis; t += team.size) {
                if (t == w.slots * w.basis) {
                    add(of, w.most_radial, w.basis, -1, 0, count, start > 0, w.count_r, i);
                    continue;
                }
                const int b = t / w.basis, k = t % w.basis;
                const int from = static_cast<int>(first[b] - first[0]) - start;
                const int to = static_cast<int>(first[b + 1] - first[0]) - start;
                add(of, w.most_radial, k, -1, from > 0 ? from : 0, to < count ? to : count, start > 0, w.r,
                    (b * w.n + i) * w.basis + k);
            }
        }
        // the angular ones, slot by slot
        bool counted = false;
        for (int b = 0; b < w.slots; ++b) {
            const int near = static_cast<int>(angular[b] - first[b]);
            for (int start = 0; start == 0 || start < near; start += w.most_angular) {
                const int count = near - start < w.most_angular ? near - start : w.most_angular;
                team.barrier();
                for (int p = team.rank; p < count; p += team.size) {
                    Num y[(kMaxL + 1) * (kMaxL + 1)];
                    pair_vector(w, i, first[b] + start + p, e);
                    const Num r = root(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]), one = inverse(r);
                    const Num chi = envelope(r, w.rc_angular);
                    radial_functions(r, w.rc_angular, w.basis, f);
                    harmonics(e[0] * one, e[1] * one, e[2] * one, w.l_max, y);
                    for (int k = 0; k < w.basis; ++k) put<Num>(of, k * w.most_angular + p, chi * f[k]);
                    for (int lm = 0; lm < harmonics_count; ++lm) {
                        put<Num>(of, (w.basis + lm) * w.most_angular + p, y[lm + 1]);
                    }
                    put<Num>(of, (w.basis + harmonics_count) * w.most_angular + p, chi * chi);
                }
                team.barrier();
                for (int t = team.rank; t <= all; t += team.size) {
                    if (t == all) {
                        add(of, w.most_angular, w.basis + harmonics_count, -1, 0, count, counted, w.count_a, i);
                        continue;
                    }
                    const int lm = t / w.basis, k = t % w.basis, l = degree_of(lm + 1);
                    add(of, w.most_angular, k, w.basis + lm, 0, count, start > 0, w.s,
                        w.at_s(l, b, i, lm + 1 - l * l) + k);
                }
                counted = true;
            }
        }
    }
};

// The moments of an atom, its invariants and the input of the net. In the
// scratch: the entries of the products, then x, then the parts of the sums.
template <class Num, class Real>
struct Moments {
    Work<Real> w;
    static int scratch(const Work<Real>& w) { return numbers_in<Num> * (w.z_all + w.moments + w.forward_parts); }

    MDAPY_HD void operator()(std::int64_t i, const Team<Real>& team) const {
        const Pair<Real> z{team.scratch, w.z_all + w.moments + w.forward_parts};
        const Pair<Real> x{team.scratch + w.z_all, z.half}, sums{x.p + w.moments, z.half};
        const std::int32_t* elements = w.elements + std::int64_t(w.frame[i]) * w.slots;
        const Num s0 = root(get<Num>(w.count_r, i) + Real(0.25));
        const Num sa = root(get<Num>(w.count_a, i) + Real(0.25));
        const Num inverse_0 = inverse(s0), inverse_a = inverse(sa);
        const std::int64_t row = i * (w.features + w.embedding);
        const auto feature = [&](int f, const Num& value) {
            put<Num>(w.input, row + f, (value - w.q_mean[f]) * w.q_inv_std[f]);
        };
        for (int c = team.rank; c < w.widths[0]; c += team.size) {
            Num sum(Real(0));
            for (int b = 0; b < w.slots && elements[b] >= 0; ++b) {
                const Real* coef = w.c_radial + std::int64_t(elements[b]) * w.basis * w.widths[0] + c;
                for (int k = 0; k < w.basis; ++k) {
                    sum = sum + get<Num>(w.r, (b * w.n + i) * w.basis + k) * coef[k * w.widths[0]];
                }
            }
            sum = sum * inverse_0;
            put<Num>(w.a0, i * w.widths[0] + c, sum);
            feature(c, sum);
        }
        for (int u = team.rank; u < w.moments; u += team.size) {
            const int l = w.z_l[u], m = w.z_m[u], c = w.z_c[u];
            Num sum(Real(0));
            for (int b = 0; b < w.slots && elements[b] >= 0; ++b) {
                const Real* coef = w.c_angular + std::int64_t(elements[b]) * w.basis * w.widths[1] + c;
                const std::int64_t from = w.at_s(l, b, i, m);
                for (int k = 0; k < w.basis; ++k) {
                    sum = sum + get<Num>(w.s, from + k) * coef[k * w.widths[1]];
                }
            }
            sum = sum * inverse_a;
            put<Num>(x, u, sum);
            put<Num>(w.x, w.at_z(u, i), sum);
        }
        if (team.rank == 0) put<Num>(z, w.z_size, Num(Real(1)));
        team.barrier();
        for (int u = team.rank; u < w.moments; u += team.size) {
            const int l = w.z_l[u], c = w.z_c[u], width = w.widths[l];
            Num sum = get<Num>(x, u);
            for (int a = 0; a < width; ++a) sum = sum + get<Num>(x, u - c + a) * w.mix[l][a * width + c];
            put<Num>(z, u, sum);
            put<Num>(w.z, w.at_z(u, i), sum);
        }
        team.barrier();
        for (int u = w.moments + team.rank; u < w.z_size; u += team.size) {
            const int l = w.z_l[u], width = w.widths[l], first = w.mixed[l] + w.z_m[u] * width;
            Num sum(Real(0));
            for (int a = 0; a < width; ++a) {
                sum = sum + get<Num>(z, first + a) * w.probe[l][a * w.ranks[l] + w.z_c[u]];
            }
            put<Num>(z, u, sum);
            put<Num>(w.z, w.at_z(u, i), sum);
        }
        team.barrier();
        w.coupling.template run<Num>(team, z, sums);
        team.barrier();
        for (int k = team.rank; k < w.inter_size; k += team.size) {
            const Num sum = w.coupling.template total<Num>(sums, k);
            put<Num>(z, w.z_size + 1 + k, sum);
            put<Num>(w.coupled, i * w.inter_size + k, sum);
        }
        team.barrier();
        w.invariants.template run<Num>(team, z, sums);
        team.barrier();
        for (int f = w.widths[0] + team.rank; f < w.features - 2; f += team.size) {
            feature(f, w.invariants.template total<Num>(sums, f));
        }
        if (team.rank == 0) {
            feature(w.features - 2, s0);
            feature(w.features - 1, sa);
        }
        const Real* emb = w.emb + std::int64_t(w.species[i]) * w.embedding;
        for (int e = team.rank; e < w.embedding; e += team.size) {
            put<Num>(w.input, row + w.features + e, Num(emb[e]));
        }
    }
};

// The reverse of Moments, from input_bar; with Real, to dE/dR, dE/dS too. In
// the scratch: the entries of the products, then the parts of the sums; at the
// end dE/dZ, then dE/dx.
template <class Num, class Real>
struct MomentsReverse {
    Work<Real> w;
    static int half(const Work<Real>& w) {
        return std::max(w.z_all + w.features + w.inter_size + w.reverse_parts, w.z_size + w.moments + 2 * kTeam);
    }
    static int scratch(const Work<Real>& w) { return numbers_in<Num> * half(w); }
    int half_size;

    MDAPY_HD void operator()(std::int64_t i, const Team<Real>& team) const {
        const Pair<Real> z{team.scratch, half_size}, bar{team.scratch + w.z_all, half_size};
        const Pair<Real> sums{bar.p + w.features + w.inter_size, half_size};
        const std::int32_t* elements = w.elements + std::int64_t(w.frame[i]) * w.slots;
        const std::int64_t row = i * (w.features + w.embedding);
        for (int u = team.rank; u < w.z_size; u += team.size) put<Num>(z, u, get<Num>(w.z, w.at_z(u, i)));
        for (int f = team.rank; f < w.features; f += team.size) {
            put<Num>(bar, f, get<Num>(w.input_bar, row + f) * w.q_inv_std[f]);
        }
        if (team.rank == 0) put<Num>(z, w.z_size, Num(Real(1)));
        for (int k = team.rank; k < w.inter_size; k += team.size) {
            const Num value = get<Num>(w.coupled, i * w.inter_size + k);
            const int f = w.square[k];
            put<Num>(bar, w.features + k, get<Num>(w.input_bar, row + f) * w.q_inv_std[f] * value * Real(2));
        }
        team.barrier();
        w.reverse.template run<Num>(team, z, sums);
        const Num inverse_0 = inverse(root(get<Num>(w.count_r, i) + Real(0.25)));
        const Num inverse_a = inverse(root(get<Num>(w.count_a, i) + Real(0.25)));
        Num along_0(Real(0)), along_a(Real(0));  // sum A dE/dA
        for (int c = team.rank; c < w.widths[0]; c += team.size) {
            const Num y = get<Num>(w.input_bar, row + c) * w.q_inv_std[c];
            along_0 = along_0 + y * get<Num>(w.a0, i * w.widths[0] + c);
            put<Num>(w.a0_bar, i * w.widths[0] + c, y * inverse_0);
        }
        team.barrier();
        // from the parts at the end of the scratch to dE/dZ at its beginning: by
        // way of the memory of the atoms, where they may overlap
        for (int u = team.rank; u < w.z_size; u += team.size) {
            put<Num>(w.z_bar, w.at_z(u, i), w.reverse.template total<Num>(sums, u));
        }
        team.barrier();
        for (int u = team.rank; u < w.z_size; u += team.size) put<Num>(z, u, get<Num>(w.z_bar, w.at_z(u, i)));
        team.barrier();
        for (int u = team.rank; u < w.moments; u += team.size) {
            const int l = w.z_l[u], rank = w.ranks[l];
            if (w.probe[l] == nullptr) continue;
            Num sum = get<Num>(z, u);
            for (int k = 0; k < rank; ++k) {
                sum = sum + get<Num>(z, w.probes[l] + w.z_m[u] * rank + k) * w.probe[l][w.z_c[u] * rank + k];
            }
            put<Num>(z, u, sum);
            put<Num>(w.z_bar, w.at_z(u, i), sum);
        }
        team.barrier();
        const Pair<Real> x_bar{team.scratch + w.z_size, half_size};
        for (int u = team.rank; u < w.moments; u += team.size) {
            const int l = w.z_l[u], c = w.z_c[u], width = w.widths[l];
            Num sum = get<Num>(z, u);
            for (int a = 0; a < width; ++a) sum = sum + get<Num>(z, u - c + a) * w.mix[l][c * width + a];
            along_a = along_a + sum * get<Num>(w.x, w.at_z(u, i));
            sum = sum * inverse_a;
            put<Num>(x_bar, u, sum);
            put<Num>(w.x_bar, w.at_z(u, i), sum);
        }
        if constexpr (std::is_same_v<Num, Real>) {
            Real* along = x_bar.p + w.moments;
            along[team.rank] = along_0;
            along[kTeam + team.rank] = along_a;
            team.barrier();
            if (team.rank == 0) {
                for (int t = 1; t < team.size; ++t) {
                    along_0 += along[t];
                    along_a += along[kTeam + t];
                }
                const auto last = [&](int f) { return w.input_bar.p[row + f] * w.q_inv_std[f]; };
                w.count_r_bar[i] = Real(0.5) * inverse_0 * (last(w.features - 2) - along_0 * inverse_0);
                w.count_a_bar[i] = Real(0.5) * inverse_a * (last(w.features - 1) - along_a * inverse_a);
            }
            const int harmonics = (w.l_max + 1) * (w.l_max + 1) - 1;
            for (int b = 0; b < w.slots && elements[b] >= 0; ++b) {
                const Real* c0 = w.c_radial + std::int64_t(elements[b]) * w.basis * w.widths[0];
                const Real* c1 = w.c_angular + std::int64_t(elements[b]) * w.basis * w.widths[1];
                for (int k = team.rank; k < w.basis; k += team.size) {
                    Real sum = 0;
                    for (int c = 0; c < w.widths[0]; ++c) {
                        sum += w.a0_bar.p[i * w.widths[0] + c] * c0[k * w.widths[0] + c];
                    }
                    w.r_bar[(b * w.n + i) * w.basis + k] = sum;
                }
                for (int t = team.rank; t < harmonics * w.basis; t += team.size) {
                    const int lm = t / w.basis + 1, k = t % w.basis, l = degree_of(lm);
                    const int m = lm - l * l, first = w.mixed[l] + m * w.widths[l];
                    Real sum = 0;
                    for (int c = 0; c < w.widths[l]; ++c) sum += x_bar.p[first + c] * c1[k * w.widths[1] + c];
                    w.s_bar[w.at_s(l, b, i, m) + k] = sum;
                }
            }
        }
    }
};

// The forces and the virial of the pairs of an atom, and ZBL; a thread takes a
// pair. In the scratch, what the threads add up for the atom.
template <class Real>
struct PairForces {
    Work<Real> w;
    static constexpr int kSums = 13;  // the force, the virial, ZBL
    static int scratch() { return kSums * kTeam; }

    MDAPY_HD void operator()(std::int64_t i, const Team<Real>& team) const {
        using Radial = Jet<Real, 1>;
        using Vector = Jet<Real, 3>;
        const std::int64_t* first = w.pair_first + i * w.slots;
        Real sums[kSums] = {};
        Radial f[kMaxBasis];
        Vector y[(kMaxL + 1) * (kMaxL + 1)];
        int b = 0;
        for (std::int64_t p = first[0] + team.rank; p < first[w.slots]; p += team.size) {
            while (p >= first[b + 1]) ++b;
            const std::int64_t j = w.neighbors[p];
            const Real* d = w.vectors + 3 * p;
            Radial r(root(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]));
            r.d[0] = 1;
            const Real one = inverse(r.v);
            Real along = 0, slope[3] = {0, 0, 0};  // dE/dr, and dE/d(r / |r|)
            if (r.v < w.rc_radial) {
                const Radial chi = envelope(r, w.rc_radial);
                radial_functions(r, w.rc_radial, w.basis, f);
                Radial sum = chi * w.count_r_bar[i];
                for (int k = 0; k < w.basis; ++k) sum = sum + f[k] * w.r_bar[(b * w.n + i) * w.basis + k];
                along += (chi * sum).d[0];
            }
            if (r.v < w.rc_angular) {
                const Radial chi = envelope(r, w.rc_angular);
                radial_functions(r, w.rc_angular, w.basis, f);
                along += (chi * chi * w.count_a_bar[i]).d[0];
                Vector e[3];
                for (int a = 0; a < 3; ++a) {
                    e[a] = Vector(d[a] * one);
                    e[a].d[a] = 1;
                }
                harmonics(e[0], e[1], e[2], w.l_max, y);
                for (int l = 1; l <= w.l_max; ++l) {
                    for (int m = 0; m < 2 * l + 1; ++m) {
                        const Real* from = w.s_bar + w.at_s(l, b, i, m);
                        Radial sum(Real(0));
                        for (int k = 0; k < w.basis; ++k) sum = sum + f[k] * from[k];
                        sum = sum * chi;
                        const Vector& q = y[l * l + m];
                        along += sum.d[0] * q.v;
                        for (int a = 0; a < 3; ++a) slope[a] += sum.v * q.d[a];
                    }
                }
                if (w.zbl != nullptr) {
                    const Real* z = w.zbl + 4 * (w.species[i] * w.types + w.species[j]);
                    if (r.v < z[3]) {
                        const Radial half = zbl_energy(r, z) * Real(0.5);
                        along += half.d[0];
                        sums[12] += half.v;
                    }
                }
            }
            const Real radial = (slope[0] * d[0] + slope[1] * d[1] + slope[2] * d[2]) * one * one;
            Real g[3];
            for (int a = 0; a < 3; ++a) g[a] = (slope[a] + d[a] * (along - radial)) * one;
            for (int a = 0; a < 3; ++a) {
                sums[a] += g[a];
                add_shared(w.forces + 3 * j + a, -g[a]);
                for (int c = 0; c < 3; ++c) sums[3 + 3 * a + c] -= d[a] * g[c];
            }
        }
        for (int t = 0; t < kSums; ++t) team.scratch[t * kTeam + team.rank] = sums[t];
        team.barrier();
        for (int t = team.rank; t < kSums; t += team.size) {
            Real sum = 0;
            for (int k = 0; k < team.size; ++k) sum += team.scratch[t * kTeam + k];
            if (t < 3) {
                add_shared(w.forces + 3 * i + t, sum);
            } else if (t < 12) {
                w.virials[9 * i + t - 3] = sum;
            } else {
                w.energies[i] += sum;
            }
        }
    }
};

// The energy and the virial of a frame, and the sum of its force errors.
template <class Real>
struct FrameSums {
    Work<Real> w;
    MDAPY_HD void operator()(std::int64_t f) const {
        double energy = 0, norm = 0, virial[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (std::int64_t i = w.frames[f]; i < w.frames[f + 1]; ++i) {
            energy += w.energies[i];
            for (int a = 0; a < 9; ++a) virial[a] += w.virials[9 * i + a];
            if (w.has_forces[i]) {
                Real square = 0;
                for (int a = 0; a < 3; ++a) {
                    const Real d = w.forces[3 * i + a] - w.labels[3 * i + a];
                    square += d * d;
                }
                norm += root(square);
            }
        }
        w.frame_energies[f] = energy;
        w.forces_norm[f] = norm;
        for (int a = 0; a < 9; ++a) w.frame_virials[9 * f + a] = virial[a];
    }
};

// v = dL/dF of an atom, zero where the error is.
template <class Real>
struct ForceSlopes {
    Work<Real> w;
    MDAPY_HD void operator()(std::int64_t i) const {
        Real d[3] = {0, 0, 0}, square = 0;
        if (w.has_forces[i]) {
            for (int a = 0; a < 3; ++a) {
                d[a] = w.forces[3 * i + a] - w.labels[3 * i + a];
                square += d[a] * d[a];
            }
        }
        const Real factor =
            square > 0 ? w.force_factor * w.weight[w.frame[i]] / root(square) : Real(0);
        for (int a = 0; a < 3; ++a) w.v[3 * i + a] = factor * d[a];
    }
};

// Atoms of one group, at most kPiece, with their neighbors of one slot.
struct Piece {
    std::int32_t first, last, slot;
};
constexpr int kPiece = 32;

// The part in eps of sum R^T dE/da0 and of sum S^T dE/dx over the atoms of a
// piece: (basis, widths[0]), then (basis, widths[1]) numbers of `out`.
template <class Real>
struct CoefficientSums {
    Work<Real> w;
    const Piece* pieces;
    Real* out;
    MDAPY_HD void operator()(std::int64_t p, const Team<Real>& team) const {
        const Piece piece = pieces[p];
        const int radial = w.basis * w.widths[0], all = radial + w.basis * w.widths[1];
        for (int t = team.rank; t < all; t += team.size) {
            Real sum = 0;
            if (t < radial) {
                const int k = t / w.widths[0], c = t % w.widths[0];
                for (std::int64_t i = piece.first; i < piece.last; ++i) {
                    sum += tangent(w.r, (piece.slot * w.n + i) * w.basis + k, w.a0_bar, i * w.widths[0] + c);
                }
            } else {
                const int k = (t - radial) / w.widths[1], c = (t - radial) % w.widths[1];
                for (std::int64_t i = piece.first; i < piece.last; ++i) {
                    for (int l = 1; l <= w.l_max; ++l) {
                        if (c >= w.widths[l]) continue;
                        for (int m = 0; m < 2 * l + 1; ++m) {
                            sum += tangent(w.s, w.at_s(l, piece.slot, i, m) + k, w.x_bar, w.at_x(l, i, m) + c);
                        }
                    }
                }
            }
            out[p * all + t] = sum;
        }
    }
    MDAPY_HD static Real tangent(const Pair<Real>& x, std::int64_t i, const Pair<Real>& y, std::int64_t j) {
        return x.p[i] * y.p[y.half + j] + x.p[x.half + i] * y.p[j];
    }
};

// 1 (or 1 + eps w) at the element of each atom.
template <class Num, class Real>
struct OneHot {
    Work<Real> w;
    MDAPY_HD void operator()(std::int64_t i) const {
        for (int t = 0; t < w.types; ++t) {
            Num x(Real(t == w.species[i] ? 1 : 0));
            if constexpr (!std::is_same_v<Num, Real>) {
                if (t == w.species[i]) x.d[0] = w.seed[w.frame[i]];
            }
            put<Num>(w.one_hot, i * w.types + t, x);
        }
    }
};

// The net. Its second pass finds the values of the first one in place and
// computes the derivatives alone.
template <class Num, class Real>
struct Activate {
    Pair<Real> z, h;
    const Real* bias;                 // of the first group of the bundle, the next step numbers on
    const std::int32_t* group;        // of each atom
    std::int64_t first, first_group;  // of the bundle
    std::int64_t step;
    int width;
    MDAPY_HD void operator()(std::int64_t t) const {
        const std::int64_t at = first * width + t;
        if constexpr (std::is_same_v<Num, Real>) {
            const Real x = z.p[at] + bias[(group[first + t / width] - first_group) * step + t % width];
            z.p[at] = x;
            h.p[at] = silu(x);
        } else {
            h.p[h.half + at] = silu(get<Num>(z, at)).d[0];
        }
    }
};

// The inputs of a layer for all experts at once, [alpha_1 x, .., alpha_K x] of
// each atom: their product with the weights W_1 .. W_K one below the other is
// x sum_k alpha_k W_k without the sum of the weights.
template <class Real>
struct ScaleInputs {
    const Real *x, *alpha;  // of all atoms, of all groups
    const std::int32_t* group;
    Real* out;  // of the atoms from first on
    std::int64_t first;
    int in, experts;
    MDAPY_HD void operator()(std::int64_t t) const {
        const std::int64_t atom = first + t / (std::int64_t(experts) * in);
        const int k = static_cast<int>(t / in % experts), f = static_cast<int>(t % in);
        out[t] = alpha[std::int64_t(group[atom]) * experts + k] * x[atom * in + f];
    }
};

// Its reverse: the slopes by x from those u_k = dE/dy W_k^T of each expert.
template <class Real>
struct MixSlopes {
    const Real *u, *alpha;
    const std::int32_t* group;
    Real* out;
    std::int64_t first;
    int in, experts;
    MDAPY_HD void operator()(std::int64_t t) const {
        const std::int64_t row = t / in;
        const Real* a = alpha + std::int64_t(group[first + row]) * experts;
        const Real* from = u + row * experts * in + t % in;
        Real sum = 0;
        for (int k = 0; k < experts; ++k) sum += a[k] * from[std::int64_t(k) * in];
        out[first * in + t] = sum;
    }
};

// Adds sum x u_k over the atoms of a group to dL/dalpha_k, and with b_bar
// sum b_bar b_k.
template <class Real>
struct ShareSlopes {
    const Real *x, *u, *b_bar, *b;
    const std::int64_t* starts;  // the first atom of each group
    Real* bar;
    std::int64_t first, first_group;
    int in, out, experts;
    static int scratch(int experts) { return experts * kTeam; }

    MDAPY_HD void operator()(std::int64_t t, const Team<Real>& team) const {
        const std::int64_t g = first_group + t, start = starts[g], atoms = starts[g + 1] - start;
        for (int k = 0; k < experts; ++k) {
            Real sum = 0;
            for (std::int64_t e = team.rank; e < atoms * in; e += team.size) {
                const std::int64_t i = start + e / in, f = e % in;
                sum += x[i * in + f] * u[((i - first) * experts + k) * in + f];
            }
            for (std::int64_t e = team.rank; b_bar != nullptr && e < atoms * out; e += team.size) {
                sum += b_bar[start * out + e] * b[std::int64_t(k) * out + e % out];
            }
            team.scratch[k * kTeam + team.rank] = sum;
        }
        team.barrier();
        for (int k = team.rank; k < experts; k += team.size) {
            Real sum = 0;
            for (int e = 0; e < team.size; ++e) sum += team.scratch[k * kTeam + e];
            bar[g * experts + k] += sum;
        }
    }
};

// dE/dh of the last layer, from the seed of the atom
template <class Num, class Real>
struct OutputReverse {
    Work<Real> w;
    Real* h_bar;
    Pair<Real> z_bar;
    std::int64_t first;
    int width;
    MDAPY_HD void operator()(std::int64_t t) const {
        const std::int64_t i = first + t / width;
        const int c = static_cast<int>(t % width);
        const Num seed = get<Num>(w.one_hot, i * w.types + w.species[i]);
        const Num x = seed * w.w_out[std::int64_t(w.species[i]) * width + c];
        if constexpr (std::is_same_v<Num, Real>) {
            h_bar[i * width + c] = x;
        } else {
            z_bar.p[z_bar.half + i * width + c] = x.d[0];
        }
    }
};

// dE/dz from dE/dh, whose derivative is where that of dE/dz comes
template <class Num, class Real>
struct ActivateReverse {
    Pair<Real> z;
    const Real* h_bar;
    Pair<Real> z_bar;
    std::int64_t first;
    int width;
    MDAPY_HD void operator()(std::int64_t t) const {
        const std::int64_t at = first * width + t;
        if constexpr (std::is_same_v<Num, Real>) {
            z_bar.p[at] = h_bar[at] * silu_slope(z.p[at]);
        } else {
            Num x(h_bar[at]);
            x.d[0] = z_bar.p[z_bar.half + at];
            z_bar.p[z_bar.half + at] = (x * silu_slope(get<Num>(z, at))).d[0];
        }
    }
};

// dE/dq by the linear part, the number t of all atoms and features
template <class Num, class Real>
struct LinearReverse {
    Work<Real> w;
    MDAPY_HD void operator()(std::int64_t t) const {
        const std::int64_t i = t / w.features, f = t % w.features;
        const Num seed = get<Num>(w.one_hot, i * w.types + w.species[i]);
        const Real slope = w.linear[std::int64_t(w.species[i]) * w.features + f];
        if constexpr (std::is_same_v<Num, Real>) {
            w.input_bar.p[i * (w.features + w.embedding) + f] += seed * slope;
        } else {
            w.input_bar.p[w.input_bar.half + i * (w.features + w.embedding) + f] += seed.d[0] * slope;
        }
    }
};

template <class Real>
struct Energies {
    Work<Real> w;
    const Real* h;
    int width;
    static int scratch() { return kTeam; }

    MDAPY_HD void operator()(std::int64_t i, const Team<Real>& team) const {
        const std::int64_t type = w.species[i];
        Real sum = 0;
        for (int t = team.rank; t < width + w.features; t += team.size) {
            const int f = t - width;
            sum += f < 0 ? h[i * width + t] * w.w_out[type * width + t]
                         : w.input.p[i * (w.features + w.embedding) + f] * w.linear[type * w.features + f];
        }
        team.scratch[team.rank] = sum;
        team.barrier();
        if (team.rank != 0) return;
        Real e = 0;
        for (int k = 0; k < team.size; ++k) e += team.scratch[k];
        w.energies[i] = w.e_ref[type] + e;
    }
};

// The sum, the least and the largest value of a feature over the atoms, its
// standardization undone.
template <class Real>
struct FeatureRange {
    Work<Real> w;
    double* out;
    MDAPY_HD void operator()(std::int64_t f) const {
        const std::int64_t row = w.features + w.embedding;
        double sum = 0, least = w.input.p[f], most = least;
        for (std::int64_t i = 0; i < w.n; ++i) {
            const double x = w.input.p[i * row + f];
            sum += x;
            least = x < least ? x : least;
            most = x > most ? x : most;
        }
        out[3 * f] = sum / static_cast<double>(w.n);
        out[3 * f + 1] = least;
        out[3 * f + 2] = most;
        for (int k = 0; k < 3; ++k) out[3 * f + k] = out[3 * f + k] / double(w.q_inv_std[f]) + double(w.q_mean[f]);
    }
};

// Frames one after the other of one composition: they share the weights of
// the net, mixed from the experts, and the elements of the slots.
struct Group {
    std::int64_t first = 0, last = 0;  // atoms
    std::vector<std::int32_t> elements;
    std::vector<double> fractions;
};

// Groups one after the other that are computed at once: of as many atoms each,
// with their mixed weights, or small ones, whose atoms go through all experts.
struct Bundle {
    std::size_t first = 0;  // group
    std::int64_t groups = 0, atoms = 0;  // atoms: of each group, or of all where not mixed
    bool mixed = true;
};
// Mixed weights cost a group as much as its atoms, however few; without them an
// atom needs a product with each expert. Both take as long at about so many
// atoms, whatever the size of the net, since both costs grow with it.
constexpr std::int64_t kUnmixedAtoms = 8;
constexpr int kUnmixedExperts = 16;  // at most, for the scratch of ShareSlopes

// The gate alpha = softmax(silu(c e w1 + b1) w2 + b2) of each group, and its reverse:
// what is between the products of the matrices.
template <class Real>
struct GateActivate {
    Real *z, *h;
    const Real* bias;
    int width;
    MDAPY_HD void operator()(std::int64_t t) const {
        z[t] += bias[t % width];
        h[t] = silu(z[t]);
    }
};
template <class Real>
struct GateShares {
    Real* alpha;
    const Real* bias;
    int experts;
    MDAPY_HD void operator()(std::int64_t g) const {
        Real *y = alpha + g * experts, top = y[0] + bias[0], sum = 0;
        for (int x = 0; x < experts; ++x) {
            y[x] += bias[x];
            top = y[x] > top ? y[x] : top;
        }
        for (int x = 0; x < experts; ++x) sum += y[x] = std::exp(y[x] - top);
        for (int x = 0; x < experts; ++x) y[x] /= sum;
    }
};
// dL/dy from dL/dalpha, in its place
template <class Real>
struct GateSharesReverse {
    const Real* alpha;
    Real* bar;
    int experts;
    MDAPY_HD void operator()(std::int64_t g) const {
        const Real* a = alpha + g * experts;
        Real *b = bar + g * experts, mean = 0;
        for (int x = 0; x < experts; ++x) mean += a[x] * b[x];
        for (int x = 0; x < experts; ++x) b[x] = a[x] * (b[x] - mean);
    }
};
template <class Real>
struct GateActivateReverse {
    const Real* z;
    Real* bar;
    MDAPY_HD void operator()(std::int64_t t) const { bar[t] *= silu_slope(z[t]); }
};

// C^b_kc of the radial (s = 0) or angular (1) functions, (types, basis, width).
inline std::vector<double> coefficients(const Architecture& a, const Layout& at, const double* p,
                                        int s) {
    const int width = a.widths[s];
    std::vector<double> c(static_cast<std::size_t>(a.types) * a.basis * width);
    for (int t = 0; t < a.types; ++t) {
        for (int k = 0; k < a.basis; ++k) {
            for (int j = 0; j < width; ++j) {
                double x = (1.0 + p[at.gamma[s] + t * width + j]) * p[at.w[s] + k * width + j];
                if (k == 0) x += p[at.beta[s] + t * width + j];
                for (int m = 0; m < a.modes; ++m) {
                    x += p[at.u[s] + (t * width + j) * a.modes + m] * p[at.v[s] + k * a.modes + m];
                }
                c[(t * a.basis + k) * static_cast<std::size_t>(width) + j] = x;
            }
        }
    }
    return c;
}

inline void coefficients_reverse(const Architecture& a, const Layout& at, const double* p, int s,
                                 const std::vector<double>& bar, double* g) {
    const int width = a.widths[s];
    for (int t = 0; t < a.types; ++t) {
        for (int k = 0; k < a.basis; ++k) {
            for (int j = 0; j < width; ++j) {
                const double y = bar[(t * a.basis + k) * static_cast<std::size_t>(width) + j];
                g[at.gamma[s] + t * width + j] += y * p[at.w[s] + k * width + j];
                g[at.w[s] + k * width + j] += y * (1.0 + p[at.gamma[s] + t * width + j]);
                if (k == 0) g[at.beta[s] + t * width + j] += y;
                for (int m = 0; m < a.modes; ++m) {
                    const std::int64_t u = at.u[s] + (t * width + j) * a.modes + m;
                    const std::int64_t v = at.v[s] + k * a.modes + m;
                    g[u] += y * p[v];
                    g[v] += y * p[u];
                }
            }
        }
    }
}

template <class Real, class Backend>
class Gradient final : public Session {
public:
    explicit Gradient(const Architecture& a) : a_(a), at_(a_) { tables(); }

    void set_model(const Numbers& numbers) override {
        put_numbers(parameters_, numbers.parameters, at_.size);
        on_.upload(e_ref_, numbers.e_ref, a_.types);
        put_numbers(q_mean_, numbers.q_mean, a_.features);
        put_numbers(q_inv_std_, numbers.q_inv_std, a_.features);
        on_.wait();
    }

    std::unique_ptr<Prepared> prepare(const Batch& b) override {
        auto in = std::make_unique<Input>();
        in->w = tables_;
        in->groups = make_groups(b);
        fill(b, *in);
        on_.wait();
        return in;
    }

    void load(std::unique_ptr<Prepared> batch) override {
        auto* in = dynamic_cast<Input*>(batch.get());
        if (in == nullptr) throw std::invalid_argument("a batch of another session");
        batch.release();
        input_.reset(in);
        w_ = in->w;
        batch_.restart();
        take_memory();
        on_.wait();
    }

    double step() override {
        values();
        on_.fill_zero(gradient_, at_.size);
        pass<Jet<Real, 1>>();
        gradients();
        ready_ = true;
        return out_.loss;
    }

    double evaluate() override {
        values();
        return out_.loss;
    }

    double update(double rate, double decay) override {
        if (!ready_) throw std::invalid_argument("an update without a gradient");
        ready_ = false;
        return optimizer().step(parameters_, gradient_, rate, decay);
    }

    std::vector<double> parameters() override { return fetch(parameters_, at_.size); }

    void set_references(const double* e_ref) override {
        on_.upload(e_ref_, e_ref, a_.types);
        on_.wait();
    }

    OptimizerState optimizer_state() override {
        OptimizerState out;
        for (int k = 0; k < 3; ++k) out.states[k] = fetch(optimizer().state(k), at_.size);
        out.steps = optimizer().steps;
        return out;
    }
    void set_optimizer_state(const double* const* states, std::int64_t steps) override {
        for (int k = 0; k < 3; ++k) put_numbers(optimizer().state(k), states[k], at_.size);
        optimizer().steps = steps;
        on_.wait();
    }

    FeatureRanges feature_ranges() override {
        if (input_ == nullptr) throw std::invalid_argument("a step without a batch");
        coefficients_of_model();
        using Sums = PairSums<Real, Real>;
        on_.template teams<Real>(w_.n, Sums::scratch(w_), Sums{w_, Sums::half(w_)});
        on_.template teams<Real>(w_.n, Moments<Real, Real>::scratch(w_), Moments<Real, Real>{w_});
        on_.each(a_.features, FeatureRange<Real>{w_, ranges_});
        const std::vector<double> x = fetch(ranges_, 3 * std::int64_t(a_.features));
        FeatureRanges out;
        for (int f = 0; f < a_.features; ++f) {
            out.mean.push_back(x[3 * f]);
            out.least.push_back(x[3 * f + 1]);
            out.most.push_back(x[3 * f + 2]);
        }
        return out;
    }

    void wait() override { on_.wait(); }
    const std::vector<double>& energies() const override { return out_.energies; }

    Outcome outcome() override {
        out_.forces = fetch(w_.forces, 3 * w_.n);
        out_.gradient.clear();
        if (ready_) out_.gradient = fetch(gradient_, at_.size);
        return out_;
    }

private:
    // Memory in the order it is asked for, the same from batch to batch.
    class Shelf {
    public:
        void restart() { next_ = 0; }
        template <class T>
        T* take(std::int64_t n) {
            if (next_ == blocks_.size()) blocks_.emplace_back();
            blocks_[next_].reserve(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)) * sizeof(T));
            return static_cast<T*>(blocks_[next_++].address());
        }

    private:
        std::vector<typename Backend::Memory> blocks_;
        std::size_t next_ = 0;
    };

    // The batch where the kernels read it, and its labels by the frames.
    struct Input final : Prepared {
        Shelf memory;
        Work<Real> w;
        std::vector<Group> groups;
        std::vector<Bundle> bundles;
        const Piece* pieces = nullptr;
        const Real* piece_types = nullptr;  // (pieces, types), 1 at the element of its slot
        const Real* ones = nullptr;
        const Real* fractions = nullptr;  // (groups, types)
        const std::int32_t* group = nullptr;    // of each atom
        const std::int64_t* starts = nullptr;   // the first atom of each group
        std::int64_t piece_count = 0;
        std::vector<std::int64_t> frames;
        std::vector<double> energy, virial, weight;
        std::vector<std::uint8_t> has_energy, has_virial;
        double lambda_e = 0, lambda_v = 0, force_factor = 0;
    };

    Backend on_;
    const Architecture a_;
    const Layout at_;
    Shelf fixed_, batch_;  // of the model; of the steps on a batch
    std::unique_ptr<Input> input_;
    Work<Real> w_{}, tables_{};  // tables_: what does not depend on the batch
    Outcome out_;
    bool ready_ = false;  // the gradient is that of the last step
    std::unique_ptr<Optimizer<Real, Backend>> optimizer_;
    double* ranges_ = nullptr;

    Real *parameters_ = nullptr, *gradient_ = nullptr, *q_mean_ = nullptr, *q_inv_std_ = nullptr;
    double* e_ref_ = nullptr;
    Real *c_[2] = {nullptr, nullptr}, *c_bar_[2] = {nullptr, nullptr};
    // the mixed weights and biases of a bundle and their slopes; where not mixed,
    // the numbers of its atoms by expert, and its biases
    Real *net_ = nullptr, *net_bar_ = nullptr;
    Real* piece_sums_ = nullptr;
    Real *alphas_ = nullptr, *alpha_bars_ = nullptr;     // (groups, experts)
    Real *gate_e_ = nullptr, *gate_z_ = nullptr, *gate_h_ = nullptr;  // of the gate, by group
    Real *seed_ = nullptr, *q_ = nullptr;
    std::int64_t net_size_ = 0, layer_w_[kMaxLayers] = {}, layer_b_[kMaxLayers] = {};
    int inputs_[kMaxLayers] = {};
    Pair<Real> z_[kMaxLayers], h_[kMaxLayers], z_bar_[kMaxLayers];
    Real* h_bar_[kMaxLayers] = {};
    // the parameters behind the coefficients, the first of the Layout, and their
    // gradient
    std::vector<double> host_, host_bar_;

    // energies, forces, virials and the loss
    void values() {
        if (input_ == nullptr) throw std::invalid_argument("a step without a batch");
        ready_ = false;
        coefficients_of_model();
        on_.fill_zero(w_.forces, 3 * w_.n);
        pass<Real>();
        on_.template teams<Real>(w_.n, PairForces<Real>::scratch(), PairForces<Real>{w_});
        on_.each(w_.frames_count, FrameSums<Real>{w_});
        slopes();
    }

    Optimizer<Real, Backend>& optimizer() {
        if (optimizer_ == nullptr) {
            std::vector<Matrices> matrices;
            std::vector<Range> rest;
            parameter_groups(at_, matrices, rest);
            optimizer_ = std::make_unique<Optimizer<Real, Backend>>(on_, at_.size, matrices, rest);
        }
        return *optimizer_;
    }

    std::vector<Group> make_groups(const Batch& b) const {
        std::vector<Group> groups;
        for (std::int64_t f = 0; f < b.frames_count; ++f) {
            const std::int64_t first = b.frames[f], last = b.frames[f + 1];
            std::vector<std::int64_t> count(a_.types);
            for (std::int64_t i = first; i < last; ++i) ++count[b.species[i]];
            Group g;
            g.first = first;
            g.last = last;
            for (int t = 0; t < a_.types; ++t) {
                g.fractions.push_back(static_cast<double>(count[t]) / static_cast<double>(last - first));
                if (count[t] > 0) g.elements.push_back(t);
            }
            if (!groups.empty() && groups.back().fractions == g.fractions) {
                groups.back().last = last;
            } else {
                groups.push_back(std::move(g));
            }
        }
        return groups;
    }

    void put_numbers(Real* to, const double* from, std::int64_t n) {
        if constexpr (std::is_same_v<Real, double>) {
            on_.upload(to, from, n);
        } else {
            const std::vector<Real> x(from, from + n);
            on_.upload(to, x.data(), n);
        }
    }
    Real* numbers(Shelf& in, const double* from, std::int64_t n) {
        Real* p = in.template take<Real>(n);
        put_numbers(p, from, n);
        return p;
    }
    template <class T>
    const T* put(Shelf& in, const T* x, std::int64_t n) {
        T* p = in.template take<T>(n);
        on_.upload(p, x, n);
        return p;
    }
    template <class T>
    const T* keep(Shelf& in, const std::vector<T>& x) {
        return put(in, x.data(), static_cast<std::int64_t>(x.size()));
    }
    Pair<Real> pair(std::int64_t n) { return {batch_.template take<Real>(2 * n), n}; }

    // what depends on the architecture alone
    void tables() {
        w_.types = a_.types;
        w_.basis = a_.basis;
        w_.l_max = a_.l_max;
        w_.features = a_.features;
        w_.embedding = a_.embedding;
        w_.z_size = a_.z_size;
        w_.inter_size = a_.inter_size;
        w_.rc_radial = static_cast<Real>(a_.rc_radial);
        w_.rc_angular = static_cast<Real>(a_.rc_angular);
        w_.moments = a_.moments;
        readout();
        if (!a_.zbl.empty()) {
            w_.zbl = numbers(fixed_, a_.zbl.data(), static_cast<std::int64_t>(a_.zbl.size()));
        }
        parameters_ = fixed_.template take<Real>(at_.size);
        gradient_ = fixed_.template take<Real>(at_.size);
        w_.e_ref = e_ref_ = fixed_.template take<double>(a_.types);
        w_.q_mean = q_mean_ = fixed_.template take<Real>(a_.features);
        w_.q_inv_std = q_inv_std_ = fixed_.template take<Real>(a_.features);
        for (int s = 0; s < 2; ++s) {
            const std::int64_t size = std::int64_t(a_.types) * a_.basis * a_.widths[s];
            c_[s] = fixed_.template take<Real>(size);
            c_bar_[s] = fixed_.template take<Real>(size);
        }
        ranges_ = fixed_.template take<double>(3 * std::int64_t(a_.features));
        w_.c_radial = c_[0];
        w_.c_angular = c_[1];

        std::vector<int> block(a_.z_size), stride(a_.z_size), place(a_.z_size);
        std::vector<int> degree(a_.z_size), order(a_.z_size), channel(a_.z_size);
        for (int l = 0; l <= a_.l_max; ++l) {
            w_.widths[l] = a_.widths[l];
            w_.ranks[l] = a_.ranks[l];
            w_.mixed[l] = a_.mixed[l];
            w_.probes[l] = a_.probes[l];
            if (l == 0) continue;
            w_.mix[l] = parameters_ + at_.mix[l];
            const bool own = a_.ranks[l] != a_.widths[l];
            if (own) w_.probe[l] = parameters_ + at_.probe[l];
            for (int k = 0; k < (own ? 2 : 1); ++k) {
                const int from = k == 0 ? a_.mixed[l] : a_.probes[l];
                const int channels = k == 0 ? a_.widths[l] : a_.ranks[l], size = (2 * l + 1) * channels;
                for (int u = 0; u < size; ++u) {
                    degree[from + u] = l;
                    order[from + u] = u / channels;
                    channel[from + u] = u % channels;
                    block[from + u] = from;
                    stride[from + u] = size;
                    place[from + u] = u;
                }
            }
        }
        w_.z_l = keep(fixed_, degree);
        w_.z_m = keep(fixed_, order);
        w_.z_c = keep(fixed_, channel);
        w_.z_block = keep(fixed_, block);
        w_.z_stride = keep(fixed_, stride);
        w_.z_place = keep(fixed_, place);
        w_.emb = parameters_ + at_.emb;
        w_.w_out = parameters_ + at_.w_out;
        w_.linear = parameters_ + at_.linear;
        check_scratch();

        int in = a_.features + a_.embedding;
        for (std::size_t i = 0; i < a_.neurons.size(); ++i) {
            const int out = a_.neurons[i];
            inputs_[i] = in;
            layer_w_[i] = net_size_;
            layer_b_[i] = net_size_ + std::int64_t(in) * out;
            net_size_ = layer_b_[i] + out;
            in = out;
        }
        tables_ = w_;
        on_.wait();
    }

    // Whether the teams of every step have room for what their threads share.
    void check_scratch() const {
        using Num = Jet<Real, 1>;
        Work<Real> w = w_;
        w.most_radial = kTeam;  // the most of a batch, as in fill
        w.most_angular = kTeam / 2;
        const std::size_t bytes =
            sizeof(Real) * std::max({PairSums<Num, Real>::scratch(w), Moments<Num, Real>::scratch(w),
                                     MomentsReverse<Num, Real>::scratch(w), PairForces<Real>::scratch(),
                                     ShareSlopes<Real>::scratch(kUnmixedExperts), Energies<Real>::scratch()});
        if (bytes > Backend::kScratch) {
            throw std::invalid_argument("its readout needs " + std::to_string((bytes + 1023) / 1024) +
                                        " KiB of the shared memory of the GPU, which has " +
                                        std::to_string(Backend::kScratch / 1024) +
                                        ": take smaller widths or probe_ranks");
        }
    }

    Products<Real> products(const ProductList& list) {
        return {keep(fixed_, list.terms), numbers(fixed_, list.c.data(), static_cast<std::int64_t>(list.c.size())),
                keep(fixed_, list.crews), keep(fixed_, list.start), keep(fixed_, list.length),
                keep(fixed_, list.part),  keep(fixed_, list.parts)};
    }

    // the lists of the readout and their reverse
    void readout() {
        using Sums = std::vector<std::vector<ProductList::Product>>;
        const int one = a_.z_size, coupled = one + 1;
        w_.z_all = coupled + a_.inter_size;
        const int bars = w_.z_all, coupled_bars = bars + a_.features;
        if (coupled_bars + a_.inter_size > 65535) throw std::invalid_argument("the size of the readout");
        Sums coupling(a_.inter_size), features(a_.features), reverse(a_.z_size);
        const auto turn = [&](int y, double c, int u, int v, int w) {
            reverse[u].push_back({y, v, w, c});
            reverse[v].push_back({y, u, w, c});
            if (w != one) reverse[w].push_back({y, u, v, c});
        };
        for (std::size_t t = 0; t < a_.quad_c.size(); ++t) {
            const int* q = a_.quad.data() + 3 * t;
            features[q[0]].push_back({q[1], q[2], one, a_.quad_c[t]});
            turn(bars + q[0], a_.quad_c[t], q[1], q[2], one);
        }
        for (std::size_t t = 0; t < a_.cubic_c.size(); ++t) {
            const int* q = a_.cubic.data() + 4 * t;
            features[q[0]].push_back({q[1], q[2], q[3], a_.cubic_c[t]});
            turn(bars + q[0], a_.cubic_c[t], q[1], q[2], q[3]);
        }
        for (std::size_t t = 0; t < a_.inter_c.size(); ++t) {
            const int* q = a_.inter.data() + 3 * t;
            coupling[q[0]].push_back({q[1], q[2], one, a_.inter_c[t]});
            turn(coupled_bars + q[0], a_.inter_c[t], q[1], q[2], one);
        }
        std::vector<int> square(a_.inter_size, -1);
        for (std::size_t t = 0; t < a_.square.size(); t += 2) {
            const int f = a_.square[t], k = a_.square[t + 1];
            if (square[k] >= 0) throw std::invalid_argument("a coupled component in two features");
            square[k] = f;
            features[f].push_back({coupled + k, coupled + k, one, 1.0});
        }
        if (std::count(square.begin(), square.end(), -1) > 0) {
            throw std::invalid_argument("a coupled component in no feature");
        }
        w_.square = keep(fixed_, square);
        const ProductList first(coupling), second(features), back(reverse);
        w_.coupling = products(first);
        w_.invariants = products(second);
        w_.reverse = products(back);
        w_.forward_parts = std::max(first.parts.back(), second.parts.back());
        w_.reverse_parts = back.parts.back();
    }

    void fill(const Batch& b, Input& in) {
        const std::int64_t n = b.atoms, frames = b.frames_count;
        Work<Real>& w = in.w;
        w.n = n;
        w.frames_count = frames;
        w.slots = b.slots;
        std::vector<std::int32_t> frame(n), slot(n), elements(frames * w.slots, -1);
        std::size_t g = 0;
        for (std::int64_t f = 0; f < frames; ++f) {
            while (b.frames[f] >= in.groups[g].last) ++g;
            const std::vector<std::int32_t>& present = in.groups[g].elements;
            std::copy(present.begin(), present.end(), elements.begin() + f * w.slots);
            for (std::int64_t i = b.frames[f]; i < b.frames[f + 1]; ++i) {
                frame[i] = static_cast<std::int32_t>(f);
                slot[i] = static_cast<std::int32_t>(
                    std::lower_bound(present.begin(), present.end(), b.species[i]) - present.begin());
            }
        }
        w.species = put(in.memory, b.species, n);
        w.frame = keep(in.memory, frame);
        w.slot = keep(in.memory, slot);
        w.elements = keep(in.memory, elements);
        w.frames = put(in.memory, b.frames, frames + 1);
        w.has_forces = put(in.memory, b.has_forces, n);
        const std::int64_t pairs = b.first[n * w.slots];
        w.pair_first = put(in.memory, b.first, n * w.slots + 1);
        w.angular_last = put(in.memory, b.near, n * w.slots);
        w.neighbors = put(in.memory, b.neighbors, pairs);
        w.vectors = put(in.memory, static_cast<const Real*>(b.vectors), 3 * pairs);
        w.most_radial = static_cast<int>(std::clamp<std::int64_t>(b.most, 1, kTeam));
        w.most_angular = static_cast<int>(std::clamp<std::int64_t>(b.most_near, 1, kTeam / 2));
        w.labels = numbers(in.memory, b.forces, 3 * n);
        w.weight = numbers(in.memory, b.weight, frames);
        in.frames.assign(b.frames, b.frames + frames + 1);
        in.energy.assign(b.energy, b.energy + frames);
        in.virial.assign(b.virial, b.virial + 9 * frames);
        in.weight.assign(b.weight, b.weight + frames);
        in.has_energy.assign(b.has_energy, b.has_energy + frames);
        in.has_virial.assign(b.has_virial, b.has_virial + frames);
        in.lambda_e = b.lambda_e;
        in.lambda_v = b.lambda_v;
        std::int64_t labeled = 0;
        for (std::int64_t i = 0; i < n; ++i) labeled += b.has_forces[i] != 0;
        in.force_factor = b.lambda_f / static_cast<double>(std::max<std::int64_t>(labeled, 1));
        w.force_factor = static_cast<Real>(in.force_factor);
        make_bundles(in);
        make_pieces(in);
        const std::vector<double> ones(static_cast<std::size_t>(n), 1.0);
        in.ones = numbers(in.memory, ones.data(), n);
        std::vector<double> fractions;
        for (const Group& group : in.groups) {
            fractions.insert(fractions.end(), group.fractions.begin(), group.fractions.end());
        }
        in.fractions = numbers(in.memory, fractions.data(), static_cast<std::int64_t>(fractions.size()));
        std::vector<std::int32_t> group(static_cast<std::size_t>(n));
        std::vector<std::int64_t> starts;
        for (const Group& x : in.groups) {
            std::fill(group.begin() + x.first, group.begin() + x.last, static_cast<std::int32_t>(starts.size()));
            starts.push_back(x.first);
        }
        starts.push_back(n);
        in.group = keep(in.memory, group);
        in.starts = keep(in.memory, starts);
    }

    // the memory of the steps on the batch
    void take_memory() {
        const std::int64_t n = w_.n, frames = w_.frames_count;
        w_.energies = batch_.template take<double>(n);
        w_.forces = batch_.template take<Real>(3 * n);
        w_.virials = batch_.template take<Real>(9 * n);
        w_.forces_norm = batch_.template take<double>(frames);
        w_.frame_energies = batch_.template take<double>(frames);
        w_.frame_virials = batch_.template take<double>(9 * frames);
        w_.v = batch_.template take<Real>(3 * n);
        w_.seed = seed_ = batch_.template take<Real>(frames);
        w_.q = q_ = batch_.template take<Real>(9 * frames);
        const std::int64_t sums = n * w_.slots * w_.basis;
        const int harmonics_count = (a_.l_max + 1) * (a_.l_max + 1) - 1;
        w_.r = pair(sums);
        w_.s = pair(sums * harmonics_count);
        w_.r_bar = batch_.template take<Real>(sums);
        w_.s_bar = batch_.template take<Real>(sums * harmonics_count);
        w_.count_r = pair(n);
        w_.count_a = pair(n);
        w_.count_r_bar = batch_.template take<Real>(n);
        w_.count_a_bar = batch_.template take<Real>(n);
        w_.a0 = pair(n * a_.widths[0]);
        w_.a0_bar = pair(n * a_.widths[0]);
        w_.x = pair(n * a_.moments);
        w_.x_bar = pair(n * a_.moments);
        w_.z = pair(n * a_.z_size);
        w_.z_bar = pair(n * a_.z_size);
        w_.coupled = pair(n * a_.inter_size);
        w_.input = pair(n * (a_.features + a_.embedding));
        w_.input_bar = pair(n * (a_.features + a_.embedding));
        w_.one_hot = pair(n * a_.types);
        for (std::size_t i = 0; i < a_.neurons.size(); ++i) {
            z_[i] = pair(n * a_.neurons[i]);
            h_[i] = pair(n * a_.neurons[i]);
            z_bar_[i] = pair(n * a_.neurons[i]);
            h_bar_[i] = batch_.template take<Real>(n * a_.neurons[i]);
        }
        std::int64_t weights = 1, slopes = 1;
        for (const Bundle& bundle : input_->bundles) {
            weights = std::max(weights, bundle.mixed ? bundle.groups * net_size_ : bundle.atoms * by_expert());
            slopes = std::max(slopes, bundle.groups * (bundle.mixed ? net_size_ : widest()));
        }
        net_ = batch_.template take<Real>(weights);
        net_bar_ = batch_.template take<Real>(slopes);
        piece_sums_ = batch_.template take<Real>(input_->piece_count * a_.basis * (a_.widths[0] + a_.widths[1]));
        const std::int64_t groups = group_count();
        alphas_ = batch_.template take<Real>(groups * experts());
        alpha_bars_ = batch_.template take<Real>(groups * experts());
        gate_e_ = batch_.template take<Real>(groups * a_.gate_embedding);
        gate_z_ = batch_.template take<Real>(groups * a_.gate_hidden);
        gate_h_ = batch_.template take<Real>(groups * a_.gate_hidden);
    }

    // the most outputs of a layer, and the most numbers of an atom for all experts
    std::int64_t widest() const { return *std::max_element(a_.neurons.begin(), a_.neurons.end()); }
    std::int64_t by_expert() const {
        return std::int64_t(experts()) * *std::max_element(inputs_, inputs_ + a_.neurons.size());
    }

    // net_ takes at most 256 MB in single precision, or is of one group
    void make_bundles(Input& in) const {
        const std::vector<Group>& groups = in.groups;
        constexpr std::int64_t numbers = std::int64_t(1) << 26;
        const std::int64_t most = std::max<std::int64_t>(1, numbers / net_size_);
        const std::int64_t most_atoms = std::max(kUnmixedAtoms, numbers / by_expert());
        const bool unmixed = a_.experts > 0 && a_.experts <= kUnmixedExperts;
        for (std::size_t k = 0; k < groups.size(); ++k) {
            const std::int64_t atoms = groups[k].last - groups[k].first;
            Bundle* last = in.bundles.empty() ? nullptr : &in.bundles.back();
            if (unmixed && atoms <= kUnmixedAtoms) {
                if (last == nullptr || last->mixed || last->atoms + atoms > most_atoms) {
                    in.bundles.push_back({k, 0, 0, false});
                    last = &in.bundles.back();
                }
                last->atoms += atoms;
            } else if (last == nullptr || !last->mixed || last->atoms != atoms || last->groups == most) {
                in.bundles.push_back({k, 0, atoms, true});
            }
            ++in.bundles.back().groups;
        }
    }

    void make_pieces(Input& in) {
        std::vector<Piece> pieces;
        std::vector<Real> types;
        for (const Group& g : in.groups) {
            for (std::int64_t first = g.first; first < g.last; first += kPiece) {
                for (std::size_t b = 0; b < g.elements.size(); ++b) {
                    pieces.push_back({static_cast<std::int32_t>(first),
                                      static_cast<std::int32_t>(std::min<std::int64_t>(first + kPiece, g.last)),
                                      static_cast<std::int32_t>(b)});
                    types.resize(types.size() + static_cast<std::size_t>(a_.types));
                    types[types.size() - static_cast<std::size_t>(a_.types - g.elements[b])] = 1;
                }
            }
        }
        in.piece_count = static_cast<std::int64_t>(pieces.size());
        in.pieces = keep(in.memory, pieces);
        in.piece_types = keep(in.memory, types);
    }

    // C and the weights of the experts of each group, from the parameters as
    // they are now
    void coefficients_of_model() {
        host_ = fetch(parameters_, at_.mix[1]);
        for (int s = 0; s < 2; ++s) {
            const std::vector<double> c = coefficients(a_, at_, host_.data(), s);
            put_numbers(c_[s], c.data(), static_cast<std::int64_t>(c.size()));
        }
        const std::int64_t groups = group_count();
        on_.fill_zero(alpha_bars_, groups * experts());
        if (a_.experts == 0) {
            const std::vector<double> ones(static_cast<std::size_t>(groups), 1.0);
            put_numbers(alphas_, ones.data(), groups);
            return;
        }
        const int embedding = a_.gate_embedding, hidden = a_.gate_hidden, x = a_.experts;
        on_.multiply(false, false, groups, embedding, a_.types, input_->fractions, a_.types,
                     parameters_ + at_.gate_emb, embedding, gate_e_, embedding, false);
        on_.multiply(false, false, groups, hidden, embedding, gate_e_, embedding, parameters_ + at_.gate_w1,
                     hidden, gate_z_, hidden, false);
        on_.each(groups * hidden, GateActivate<Real>{gate_z_, gate_h_, parameters_ + at_.gate_b1, hidden});
        on_.multiply(false, false, groups, x, hidden, gate_h_, hidden, parameters_ + at_.gate_w2, x, alphas_, x,
                     false);
        on_.each(groups, GateShares<Real>{alphas_, parameters_ + at_.gate_b2, x});
    }

    // adds the gradient by the parameters of the gate, from alpha_bars_
    void gate_gradients() {
        const std::int64_t groups = group_count();
        const int embedding = a_.gate_embedding, hidden = a_.gate_hidden, x = a_.experts;
        const Real* ones = input_->ones;
        on_.each(groups, GateSharesReverse<Real>{alphas_, alpha_bars_, x});
        on_.multiply(true, false, hidden, x, groups, gate_h_, hidden, alpha_bars_, x, gradient_ + at_.gate_w2, x,
                     true);
        on_.multiply(true, false, 1, x, groups, ones, 1, alpha_bars_, x, gradient_ + at_.gate_b2, x, true);
        // gate_h_ and gate_e_ take the slopes by z and by e once they are used
        on_.multiply(false, true, groups, hidden, x, alpha_bars_, x, parameters_ + at_.gate_w2, x, gate_h_, hidden,
                     false);
        on_.each(groups * hidden, GateActivateReverse<Real>{gate_z_, gate_h_});
        on_.multiply(true, false, embedding, hidden, groups, gate_e_, embedding, gate_h_, hidden,
                     gradient_ + at_.gate_w1, hidden, true);
        on_.multiply(true, false, 1, hidden, groups, ones, 1, gate_h_, hidden, gradient_ + at_.gate_b1, hidden, true);
        on_.multiply(false, true, groups, embedding, hidden, gate_h_, hidden, parameters_ + at_.gate_w1, hidden,
                     gate_e_, embedding, false);
        on_.multiply(true, false, a_.types, embedding, groups, input_->fractions, a_.types, gate_e_, embedding,
                     gradient_ + at_.gate_emb, embedding, true);
    }

    std::int64_t group_count() const { return static_cast<std::int64_t>(input_->groups.size()); }
    int experts() const { return std::max(a_.experts, 1); }

    // the weights of the nets of a bundle, sum_x alpha_x W_x
    void mix_experts(const Bundle& bundle) {
        const Real* alpha = alphas_ + bundle.first * experts();
        const int net = static_cast<int>(net_size_);
        for (std::size_t i = 0; i < a_.neurons.size(); ++i) {
            const int out = a_.neurons[i], size = inputs_[i] * out;
            on_.multiply(false, false, bundle.groups, size, experts(), alpha, experts(),
                         parameters_ + at_.hidden_w[i], size, net_ + layer_w_[i], net, false);
            on_.multiply(false, false, bundle.groups, out, experts(), alpha, experts(),
                         parameters_ + at_.hidden_b[i], out, net_ + layer_b_[i], net, false);
        }
    }

    // the values, or the derivatives in the second pass
    template <class Num>
    static Real* part(const Pair<Real>& x) {
        return std::is_same_v<Num, Real> ? x.p : x.p + x.half;
    }

    const Pair<Real>& input_of(int layer) const { return layer == 0 ? w_.input : h_[layer - 1]; }

    // z = x W of a layer, the bias apart, and dE/dx = dE/dz W^T, by the mixed weights
    template <class Num>
    void mixed_layer(const Bundle& bundle, std::int64_t first, int i) {
        const int in = inputs_[i], out = a_.neurons[i];
        on_.multiply_each(bundle.groups, bundle.atoms * in, net_size_, bundle.atoms * out, false, false, bundle.atoms,
                          out, in, part<Num>(input_of(i)) + first * in, in, net_ + layer_w_[i], out,
                          part<Num>(z_[i]) + first * out, out, false);
    }
    template <class Num>
    void mixed_reverse(const Bundle& bundle, std::int64_t first, int i, Real* to) {
        const int in = inputs_[i], out = a_.neurons[i];
        on_.multiply_each(bundle.groups, bundle.atoms * out, net_size_, bundle.atoms * in, false, true, bundle.atoms,
                          in, out, part<Num>(z_bar_[i]) + first * out, out, net_ + layer_w_[i], out,
                          to + first * in, in, false);
    }

    // to net_: numbers x of the atoms of a bundle for all experts
    void scale(const Bundle& bundle, std::int64_t first, const Real* x, int in) {
        on_.each(bundle.atoms * experts() * in,
                 ScaleInputs<Real>{x, alphas_, input_->group, net_, first, in, experts()});
    }
    // to net_: y W_k^T of each expert, y the numbers of all atoms
    void by_experts(const Bundle& bundle, std::int64_t first, int i, const Real* y) {
        const int in = inputs_[i], out = a_.neurons[i], all = experts() * in;
        on_.multiply(false, true, bundle.atoms, all, out, y + first * out, out, parameters_ + at_.hidden_w[i], out,
                     net_, all, false);
    }

    // the same by the weights of the experts as they are; the biases of the
    // groups to net_bar_
    template <class Num>
    void unmixed_layer(const Bundle& bundle, std::int64_t first, int i) {
        const int in = inputs_[i], out = a_.neurons[i], all = experts() * in;
        scale(bundle, first, part<Num>(input_of(i)), in);
        on_.multiply(false, false, bundle.atoms, out, all, net_, all, parameters_ + at_.hidden_w[i], out,
                     part<Num>(z_[i]) + first * out, out, false);
        if constexpr (std::is_same_v<Num, Real>) {
            on_.multiply(false, false, bundle.groups, out, experts(), alphas_ + bundle.first * experts(), experts(),
                         parameters_ + at_.hidden_b[i], out, net_bar_, out, false);
        }
    }
    template <class Num>
    void unmixed_reverse(const Bundle& bundle, std::int64_t first, int i, Real* to) {
        by_experts(bundle, first, i, part<Num>(z_bar_[i]));
        on_.each(bundle.atoms * inputs_[i],
                 MixSlopes<Real>{net_, alphas_, input_->group, to, first, inputs_[i], experts()});
        if constexpr (!std::is_same_v<Num, Real>) unmixed_gradients(bundle, first, i);
    }

    // The gradients by the experts of a layer and by their shares, the part in eps
    // of dL/dW_k = sum alpha_k x^T dE/dz and dL/dalpha_k = sum x (dE/dz W_k^T) over
    // the atoms. net_ holds the derivatives of dE/dz W_k^T.
    void unmixed_gradients(const Bundle& bundle, std::int64_t first, int i) {
        const int in = inputs_[i], out = a_.neurons[i], all = experts() * in;
        const Pair<Real>&x = input_of(i), &y = z_bar_[i];
        const Real* y_tangent = y.p + y.half;
        const auto shares = [&](const Real* of, const Real* b_bar) {
            on_.template teams<Real>(bundle.groups, ShareSlopes<Real>::scratch(experts()),
                                     ShareSlopes<Real>{of, net_, b_bar, parameters_ + at_.hidden_b[i],
                                                       input_->starts, alpha_bars_, first,
                                                       static_cast<std::int64_t>(bundle.first), in, out, experts()});
        };
        shares(x.p, y_tangent);
        by_experts(bundle, first, i, y.p);
        shares(x.p + x.half, nullptr);
        for (int k = 0; k < 2; ++k) {
            scale(bundle, first, x.p + k * x.half, in);
            on_.multiply(true, false, all, out, bundle.atoms, net_, all, y.p + (1 - k) * y.half + first * out, out,
                         gradient_ + at_.hidden_w[i], out, true);
        }
        scale(bundle, first, input_->ones, 1);
        on_.multiply(true, false, experts(), out, bundle.atoms, net_, experts(), y_tangent + first * out, out,
                     gradient_ + at_.hidden_b[i], out, true);
    }

    template <class Num>
    void pass() {
        constexpr bool second = !std::is_same_v<Num, Real>;
        using Sums = PairSums<Num, Real>;
        on_.template teams<Real>(w_.n, Sums::scratch(w_), Sums{w_, Sums::half(w_)});
        on_.template teams<Real>(w_.n, Moments<Num, Real>::scratch(w_), Moments<Num, Real>{w_});
        on_.each(w_.n, OneHot<Num, Real>{w_});
        const int layers = static_cast<int>(a_.neurons.size());
        for (const Bundle& bundle : input_->bundles) {
            const std::int64_t first = input_->groups[bundle.first].first;
            const std::int64_t count = bundle.mixed ? bundle.groups * bundle.atoms : bundle.atoms;
            if (bundle.mixed) mix_experts(bundle);
            for (int i = 0; i < layers; ++i) {
                const int out = a_.neurons[i];
                const Real* bias = net_ + layer_b_[i];
                if (bundle.mixed) {
                    mixed_layer<Num>(bundle, first, i);
                } else {
                    bias = net_bar_;
                    unmixed_layer<Num>(bundle, first, i);
                }
                on_.each(count * out, Activate<Num, Real>{z_[i], h_[i], bias, input_->group, first,
                                                          static_cast<std::int64_t>(bundle.first),
                                                          bundle.mixed ? net_size_ : out, out});
            }
            const int last = layers - 1, width = a_.neurons[last];
            on_.each(count * width, OutputReverse<Num, Real>{w_, h_bar_[last], z_bar_[last], first, width});
            for (int i = last; i >= 0; --i) {
                on_.each(count * a_.neurons[i],
                         ActivateReverse<Num, Real>{z_[i], h_bar_[i], z_bar_[i], first, a_.neurons[i]});
                Real* to = i == 0 ? part<Num>(w_.input_bar)
                                  : (second ? part<Num>(z_bar_[i - 1]) : h_bar_[i - 1]);
                if (bundle.mixed) {
                    mixed_reverse<Num>(bundle, first, i, to);
                } else {
                    unmixed_reverse<Num>(bundle, first, i, to);
                }
            }
            if constexpr (second) {
                if (bundle.mixed) net_gradients(bundle);
            }
        }
        if constexpr (!second) {
            on_.template teams<Real>(w_.n, Energies<Real>::scratch(),
                                     Energies<Real>{w_, h_[layers - 1].p, a_.neurons[layers - 1]});
        }
        on_.each(w_.n * w_.features, LinearReverse<Num, Real>{w_});
        if constexpr (second) element_gradients();
        using Reverse = MomentsReverse<Num, Real>;
        on_.template teams<Real>(w_.n, Reverse::scratch(w_), Reverse{w_, Reverse::half(w_)});
    }

    // out += the part in eps of x^T y over rows of x (depth) and y (columns)
    void tangent_product(std::int64_t rows, int depth, int columns, const Pair<Real>& x,
                         std::int64_t x_at, int x_row, const Pair<Real>& y, std::int64_t y_at,
                         int y_row, Real* out, int out_row) {
        on_.multiply(true, false, depth, columns, rows, x.p + x_at, x_row, y.p + y.half + y_at, y_row,
                     out, out_row, true);
        on_.multiply(true, false, depth, columns, rows, x.p + x.half + x_at, x_row, y.p + y_at, y_row,
                     out, out_row, true);
    }

    // the gradients by the nets of a bundle and its experts
    void net_gradients(const Bundle& bundle) {
        const Real* alpha = alphas_ + bundle.first * experts();
        Real* alpha_bar = alpha_bars_ + bundle.first * experts();
        const std::int64_t first = input_->groups[bundle.first].first, atoms = bundle.atoms, groups = bundle.groups;
        const int layers = static_cast<int>(a_.neurons.size()), net = static_cast<int>(net_size_);
        for (int i = 0; i < layers; ++i) {
            const int in = inputs_[i], out = a_.neurons[i], size = in * out;
            const Pair<Real>&from = i == 0 ? w_.input : h_[i - 1], &to = z_bar_[i];
            Real *w_bar = net_bar_ + layer_w_[i], *b_bar = net_bar_ + layer_b_[i];
            for (int k = 0; k < 2; ++k) {
                on_.multiply_each(groups, atoms * in, atoms * out, net_size_, true, false, in, out, atoms,
                                  from.p + k * from.half + first * in, in, to.p + (1 - k) * to.half + first * out,
                                  out, w_bar, out, k > 0);
            }
            on_.multiply_each(groups, atoms, atoms * out, net_size_, true, false, 1, out, atoms, input_->ones + first, 1,
                              to.p + to.half + first * out, out, b_bar, out, false);
            // dL/dW_x = sum alpha_x dL/dW, dL/dalpha_x = <W_x, dL/dW>
            on_.multiply(true, false, experts(), size, groups, alpha, experts(), w_bar, net,
                         gradient_ + at_.hidden_w[i], size, true);
            on_.multiply(true, false, experts(), out, groups, alpha, experts(), b_bar, net,
                         gradient_ + at_.hidden_b[i], out, true);
            on_.multiply(false, true, groups, experts(), size, w_bar, net, parameters_ + at_.hidden_w[i], size,
                         alpha_bar, experts(), true);
            on_.multiply(false, true, groups, experts(), out, b_bar, net, parameters_ + at_.hidden_b[i], out,
                         alpha_bar, experts(), true);
        }
    }

    // the gradients by what each element has of its own in the net
    void element_gradients() {
        const int last = static_cast<int>(a_.neurons.size()) - 1, width = a_.neurons[last], inputs = inputs_[0];
        tangent_product(w_.n, a_.types, width, w_.one_hot, 0, a_.types, h_[last], 0, width,
                        gradient_ + at_.w_out, width);
        tangent_product(w_.n, a_.types, a_.features, w_.one_hot, 0, a_.types, w_.input, 0, inputs,
                        gradient_ + at_.linear, a_.features);
        // the embedding is no function of the atoms, and the seed is in input_bar
        on_.multiply(true, false, a_.types, a_.embedding, w_.n, w_.one_hot.p, a_.types,
                     w_.input_bar.p + w_.input_bar.half + a_.features, inputs, gradient_ + at_.emb, a_.embedding,
                     true);
    }

    template <class T>
    std::vector<double> fetch(const T* from, std::int64_t n) {
        std::vector<T> x(static_cast<std::size_t>(n));
        on_.download(from, x.data(), n);
        return std::vector<double>(x.begin(), x.end());
    }

    // the loss, and w, Q, v
    void slopes() {
        const Input& in = *input_;
        const std::int64_t frames = w_.frames_count;
        out_.loss = 0;
        out_.energies = fetch(w_.frame_energies, frames);
        out_.virials = fetch(w_.frame_virials, 9 * frames);
        const std::vector<double> norms = fetch(w_.forces_norm, frames);
        double energies = 0, virials = 0;
        for (std::int64_t f = 0; f < frames; ++f) {
            energies += in.has_energy[f] != 0;
            virials += in.has_virial[f] != 0;
        }
        const double e_factor = in.lambda_e / std::max(energies, 1.0);
        const double v_factor = in.lambda_v / std::max(virials, 1.0) / 6.0;
        std::vector<double> seed(frames), q(9 * frames);
        const auto sign = [](double x) { return x > 0 ? 1.0 : (x < 0 ? -1.0 : 0.0); };
        for (std::int64_t f = 0; f < frames; ++f) {
            const double atoms = static_cast<double>(in.frames[f + 1] - in.frames[f]);
            if (in.has_energy[f]) {
                const double d = out_.energies[f] - in.energy[f];
                out_.loss += e_factor * in.weight[f] * std::abs(d) / atoms;
                seed[f] = e_factor * in.weight[f] * sign(d) / atoms;
            }
            if (in.has_virial[f]) {
                for (const int k : {0, 4, 8, 1, 5, 6}) {
                    const double d = out_.virials[9 * f + k] - in.virial[9 * f + k];
                    out_.loss += v_factor * in.weight[f] * std::abs(d) / atoms;
                    q[9 * f + k] = v_factor * in.weight[f] * sign(d) / atoms;
                }
            }
            out_.loss += in.force_factor * in.weight[f] * norms[f];
        }
        put_numbers(seed_, seed.data(), frames);
        put_numbers(q_, q.data(), 9 * frames);
        on_.each(w_.n, ForceSlopes<Real>{w_});
    }

    void gradients() {
        on_.template teams<Real>(input_->piece_count, 0, CoefficientSums<Real>{w_, input_->pieces, piece_sums_});
        const int all = a_.basis * (a_.widths[0] + a_.widths[1]);
        for (int k = 0; k < 2; ++k) {
            const int size = a_.basis * a_.widths[k];
            on_.multiply(true, false, a_.types, size, input_->piece_count, input_->piece_types, a_.types,
                         piece_sums_ + k * a_.basis * a_.widths[0], all, c_bar_[k], size, false);
        }
        for (int l = 1; l <= a_.l_max; ++l) {
            const std::int64_t rows = w_.n * (2 * l + 1);
            const int width = a_.widths[l], rank = a_.ranks[l];
            tangent_product(rows, width, width, w_.x, w_.at_x(l, 0, 0), width, w_.z_bar,
                            w_.at_x(l, 0, 0), width, gradient_ + at_.mix[l], width);
            if (rank != width) {
                tangent_product(rows, width, rank, w_.z, w_.at_x(l, 0, 0), width, w_.z_bar,
                                w_.at_p(l, 0, 0), rank, gradient_ + at_.probe[l], rank);
            }
        }
        if (a_.experts > 0) gate_gradients();
        // the chain to the parameters behind C
        host_bar_.assign(host_.size(), 0.0);
        for (int s = 0; s < 2; ++s) {
            const std::int64_t size = std::int64_t(a_.types) * a_.basis * a_.widths[s];
            coefficients_reverse(a_, at_, host_.data(), s, fetch(c_bar_[s], size), host_bar_.data());
        }
        put_numbers(gradient_, host_bar_.data(), at_.mix[1]);
    }
};

// On the processor, on one thread: the reference of the tests.
std::unique_ptr<Session> mirap_session(const Architecture& a, bool single);

}  // namespace mdapy::calculators::training
