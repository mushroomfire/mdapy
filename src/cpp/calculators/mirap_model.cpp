// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The model file of a MIRAP potential, its elements kept and its experts
// merged, apart from the computation, so that the GPU part builds it too.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "calculators/mirap.h"

namespace mdapy::calculators {

namespace {

// The words of the file, read one ahead: a model of many elements (89, tens of
// MB) is never held as strings.
class Tokens {
public:
    explicit Tokens(const std::string& path) : in_(path) {
        if (!in_) {
            throw std::runtime_error("cannot open the MIRAP model file " + path);
        }
        have_ = static_cast<bool>(in_ >> current_);
    }
    const std::string& peek() const {
        if (!have_) {
            throw InvalidInput("MIRAP model file: it ends early");
        }
        return current_;
    }
    std::string word() {
        std::string w = peek();
        have_ = static_cast<bool>(in_ >> current_);
        return w;
    }
    int integer() {
        const std::string w = word();
        try {
            std::size_t used = 0;
            const int v = std::stoi(w, &used);
            if (used == w.size()) {
                return v;
            }
        } catch (const std::exception&) {
        }
        throw InvalidInput("MIRAP model file: expected a whole number, got '" + w + "'");
    }
    double real() {
        const std::string w = word();
        try {
            std::size_t used = 0;
            const double v = std::stod(w, &used);
            if (used == w.size()) {
                return v;
            }
        } catch (const std::exception&) {
        }
        throw InvalidInput("MIRAP model file: expected a number, got '" + w + "'");
    }
    void reals(std::vector<double>& v, std::size_t n) {
        v.resize(n);
        for (std::size_t k = 0; k < n; ++k) {
            v[k] = real();
        }
    }
    void expect(const char* w) {
        const std::string got = word();
        if (got != w) {
            throw InvalidInput(std::string("MIRAP model file: expected '") + w + "', got '" +
                               got + "'");
        }
    }

private:
    std::ifstream in_;
    std::string current_;
    bool have_ = false;
};

// A count in the file within [low, high].
int bounded(Tokens& tokens, int low, int high, const char* what) {
    const int v = tokens.integer();
    if (v < low || v > high) {
        throw InvalidInput(std::string("MIRAP model file: ") + what + " " + std::to_string(v) +
                           " outside " + std::to_string(low) + ".." + std::to_string(high));
    }
    return v;
}

// The independent entries of a symmetric grid of indices (axis sizes sizes,
// axes of equal degree symmetric) in the order of mirap's readout, and the
// square root of the size of each entry's orbit.
void symmetric_entries(const int* degree, const int* sizes, int axes,
                       std::vector<std::vector<int>>& entries, std::vector<double>& scales) {
    entries.clear();
    scales.clear();
    std::vector<int> e(static_cast<std::size_t>(axes), 0);
    for (;;) {
        bool ok = true;
        double multiplicity = 1.0;
        for (int a = 0; a < axes && ok; ++a) {
            // the axes of degree degree[a], counted once at the first of them
            bool first = true;
            for (int b = 0; b < a; ++b) {
                first = first && degree[b] != degree[a];
            }
            for (int b = a + 1; b < axes; ++b) {
                if (degree[b] == degree[a] && e[b] < e[a]) {
                    ok = false;
                }
            }
            if (!first || !ok) {
                continue;
            }
            std::vector<int> values;
            for (int b = a; b < axes; ++b) {
                if (degree[b] == degree[a]) {
                    values.push_back(e[b]);
                }
            }
            double orbit = 1.0;
            for (std::size_t q = 2; q <= values.size(); ++q) {
                orbit *= static_cast<double>(q);
            }
            for (std::size_t x = 0; x < values.size(); ++x) {
                bool seen = false;
                for (std::size_t y = 0; y < x; ++y) {
                    seen = seen || values[y] == values[x];
                }
                if (seen) {
                    continue;
                }
                int count = 0;
                for (int v : values) {
                    count += v == values[x];
                }
                for (int q = 2; q <= count; ++q) {
                    orbit /= q;
                }
            }
            multiplicity *= orbit;
        }
        if (ok) {
            entries.push_back(e);
            scales.push_back(std::sqrt(multiplicity));
        }
        int a = axes - 1;  // the next tuple, the last axis fastest
        while (a >= 0 && ++e[static_cast<std::size_t>(a)] == sizes[a]) {
            e[static_cast<std::size_t>(a--)] = 0;
        }
        if (a < 0) {
            break;
        }
    }
}

// The mix, probe and feature blocks of a readout whose widths are set: the
// layout of its buffers and its term lists. norm: the two coordination
// features are allowed (the first layer only). spin: the magnetic moments of
// the model, whose features are the last block, or null.
void parse_readout(Tokens& tokens, MirapProgram& p, bool norm, MirapSpin* spin = nullptr) {
    const int l_max = p.l_max;
    p.angular_size = 0;
    for (int l = 1; l <= l_max; ++l) {
        p.angular_offset[l] = p.angular_size;
        p.angular_size += (2 * l + 1) * p.widths[l];
    }
    int z = 0;
    for (int l = 1; l <= l_max; ++l) {
        p.mixed_offset[l] = z;
        z += (2 * l + 1) * p.widths[l];
    }
    p.mix.clear();
    for (int l = 1; l <= l_max; ++l) {
        tokens.expect("mix");
        if (tokens.integer() != l || tokens.integer() != p.widths[l]) {
            throw InvalidInput("MIRAP model file: a mix block out of order");
        }
        p.mix_start[l] = static_cast<int>(p.mix.size());
        std::vector<double> v;
        tokens.reals(v, static_cast<std::size_t>(p.widths[l]) * p.widths[l]);
        p.mix.insert(p.mix.end(), v.begin(), v.end());
    }
    p.probe.clear();
    for (int l = 1; l <= l_max; ++l) {
        tokens.expect("probe");
        if (tokens.integer() != l || tokens.integer() != p.widths[l]) {
            throw InvalidInput("MIRAP model file: a probe block out of order");
        }
        p.ranks[l] = bounded(tokens, 1, p.widths[l], "probe rank");
        p.probe_start[l] = static_cast<int>(p.probe.size());
        if (p.ranks[l] == p.widths[l]) {
            p.probe_identity[l] = true;
            p.probe_offset[l] = p.mixed_offset[l];
        } else {
            p.probe_identity[l] = false;
            p.probe_offset[l] = z;
            z += (2 * l + 1) * p.ranks[l];
            std::vector<double> v;
            tokens.reals(v, static_cast<std::size_t>(p.widths[l]) * p.ranks[l]);
            p.probe.insert(p.probe.end(), v.begin(), v.end());
        }
    }
    p.z_size = z;
    const auto mixed = [&](int l, int m, int c) { return p.mixed_offset[l] + m * p.widths[l] + c; };
    const auto probed = [&](int l, int m, int k) { return p.probe_offset[l] + m * p.ranks[l] + k; };
    const auto degree = [&](const char* what) {
        return bounded(tokens, 1, l_max, what);
    };
    // a Gaunt index of degree l, 0 .. 2l
    const auto order = [&](int l) {
        const int m = tokens.integer();
        if (m < 0 || m > 2 * l) {
            throw InvalidInput("MIRAP model file: a Gaunt index out of range");
        }
        return m;
    };

    tokens.expect("features");
    const int count = bounded(tokens, 1, 1 << 20, "feature blocks");
    p.blocks.clear();
    p.quad_f.clear();
    p.quad_u.clear();
    p.quad_v.clear();
    p.quad_c.clear();
    p.cub_f.clear();
    p.cub_u.clear();
    p.cub_v.clear();
    p.cub_w.clear();
    p.cub_c.clear();
    p.inter_k.clear();
    p.inter_u.clear();
    p.inter_v.clear();
    p.inter_c.clear();
    p.sq_f.clear();
    p.sq_k.clear();
    p.scalars = 0;
    p.f_s0 = p.f_sa = -1;
    p.inter_size = 0;
    int f = 0;
    for (int b = 0; b < count; ++b) {
        const std::string kind = tokens.word();
        MirapBlock block;
        block.first = f;
        if (kind == "scalar") {
            if (f != 0) {
                throw InvalidInput("MIRAP model file: the scalar block must come first");
            }
            p.scalars = bounded(tokens, 0, p.widths[0], "scalar features");
            f += p.scalars;
            block.kind = MirapBlock::Scalar;
            block.size = p.scalars;
        } else if (kind == "gram") {
            const int l = degree("Gram degree");
            const int rows = bounded(tokens, 0, p.widths[l] * p.widths[l], "Gram entries");
            block.kind = MirapBlock::Gram;
            block.l1 = l;
            block.size = p.widths[l];
            block.regular = rows == p.widths[l] * (p.widths[l] + 1) / 2;
            int r1 = 0, r2 = 0;  // the entry expected, the upper triangle row by row
            for (int r = 0; r < rows; ++r, ++f) {
                const int c1 = bounded(tokens, 0, p.widths[l] - 1, "Gram channel");
                const int c2 = bounded(tokens, 0, p.widths[l] - 1, "Gram channel");
                const double s = tokens.real();
                block.regular = block.regular && c1 == r1 && c2 == r2 &&
                                std::fabs(s - (c1 == c2 ? 1.0 : std::sqrt(2.0))) < 1e-6;
                if (++r2 == p.widths[l]) {
                    r2 = ++r1;
                }
                for (int m = 0; m < 2 * l + 1; ++m) {
                    p.quad_f.push_back(f);
                    p.quad_u.push_back(mixed(l, m, c1));
                    p.quad_v.push_back(mixed(l, m, c2));
                    p.quad_c.push_back(s);
                }
            }
        } else if (kind == "triple") {
            const int l1 = degree("triple degree"), l2 = degree("triple degree");
            const int l3 = degree("triple degree");
            const int nnz = bounded(tokens, 0, 1 << 20, "Gaunt nonzeros");
            const int entries = bounded(tokens, 0, 1 << 20, "triple entries");
            std::vector<int> ii(static_cast<std::size_t>(nnz)), jj(ii.size()), kk(ii.size());
            std::vector<double> gg(ii.size());
            for (std::size_t r = 0; r < ii.size(); ++r) {
                ii[r] = order(l1);
                jj[r] = order(l2);
                kk[r] = order(l3);
                gg[r] = tokens.real();
            }
            block.kind = MirapBlock::Triple;
            block.l1 = l1;
            block.l2 = l2;
            block.l3 = l3;
            block.size = entries;
            block.nz_i = ii;
            block.nz_j = jj;
            block.nz_k = kk;
            block.nz_g = gg;
            const int degrees[3] = {l1, l2, l3};
            const int sizes[3] = {p.ranks[l1], p.ranks[l2], p.ranks[l3]};
            std::vector<std::vector<int>> want;
            std::vector<double> scales;
            symmetric_entries(degrees, sizes, 3, want, scales);
            block.regular = static_cast<int>(want.size()) == entries;
            for (int e = 0; e < entries; ++e, ++f) {
                const int a = bounded(tokens, 0, p.ranks[l1] - 1, "probe index");
                const int bb = bounded(tokens, 0, p.ranks[l2] - 1, "probe index");
                const int c = bounded(tokens, 0, p.ranks[l3] - 1, "probe index");
                const double s = tokens.real();
                const auto ue = static_cast<std::size_t>(e);
                block.regular = block.regular && want[ue][0] == a && want[ue][1] == bb &&
                                want[ue][2] == c && std::fabs(scales[ue] - s) < 1e-6;
                for (std::size_t r = 0; r < ii.size(); ++r) {
                    p.cub_f.push_back(f);
                    p.cub_u.push_back(probed(l1, ii[r], a));
                    p.cub_v.push_back(probed(l2, jj[r], bb));
                    p.cub_w.push_back(probed(l3, kk[r], c));
                    p.cub_c.push_back(s * gg[r]);
                }
            }
        } else if (kind == "coupling") {
            const int l1 = degree("coupling degree"), l2 = degree("coupling degree");
            const int lc = bounded(tokens, 0, 2 * kMirapMaxL, "coupled degree");
            const int entries = bounded(tokens, 0, 1 << 20, "coupling entries");
            std::vector<int> aa(static_cast<std::size_t>(entries)), bb(aa.size());
            for (std::size_t e = 0; e < aa.size(); ++e) {
                aa[e] = bounded(tokens, 0, p.ranks[l1] - 1, "probe index");
                bb[e] = bounded(tokens, 0, p.ranks[l2] - 1, "probe index");
            }
            block.kind = MirapBlock::Coupling;
            block.l1 = l1;
            block.l2 = l2;
            block.l3 = lc;
            block.size = entries;
            {
                const int degrees[2] = {l1, l2};
                const int sizes[2] = {p.ranks[l1], p.ranks[l2]};
                std::vector<std::vector<int>> want;
                std::vector<double> scales;
                symmetric_entries(degrees, sizes, 2, want, scales);
                block.regular = want.size() == aa.size();
                for (std::size_t e = 0; e < aa.size() && block.regular; ++e) {
                    block.regular = want[e][0] == aa[e] && want[e][1] == bb[e];
                }
            }
            const auto orders = static_cast<std::size_t>(2 * lc + 1);
            std::vector<std::vector<int>> mi(orders), mj(orders);
            std::vector<std::vector<double>> mg(orders);
            for (std::size_t m = 0; m < orders; ++m) {
                const int rows = bounded(tokens, 0, 1 << 20, "Gaunt nonzeros");
                for (int r = 0; r < rows; ++r) {
                    mi[m].push_back(order(l1));
                    mj[m].push_back(order(l2));
                    mg[m].push_back(tokens.real());
                    block.nz_i.push_back(mi[m].back());
                    block.nz_j.push_back(mj[m].back());
                    block.nz_k.push_back(static_cast<int>(m));
                    block.nz_g.push_back(mg[m].back());
                }
            }
            for (std::size_t e = 0; e < aa.size(); ++e, ++f) {
                for (std::size_t m = 0; m < orders; ++m) {
                    const int k = p.inter_size++;
                    for (std::size_t r = 0; r < mi[m].size(); ++r) {
                        p.inter_k.push_back(k);
                        p.inter_u.push_back(probed(l1, mi[m][r], aa[e]));
                        p.inter_v.push_back(probed(l2, mj[m][r], bb[e]));
                        p.inter_c.push_back(mg[m][r]);
                    }
                    p.sq_f.push_back(f);
                    p.sq_k.push_back(k);
                }
            }
        } else if (kind == "diag") {
            const int l = degree("diagonal degree");
            const int w = bounded(tokens, 0, p.widths[l], "diagonal channels");
            block.kind = MirapBlock::Diag;
            block.l1 = l;
            block.size = w;
            block.regular = w == p.widths[l];
            for (int c = 0; c < w; ++c, ++f) {
                for (int m = 0; m < 2 * l + 1; ++m) {
                    p.quad_f.push_back(f);
                    p.quad_u.push_back(mixed(l, m, c));
                    p.quad_v.push_back(mixed(l, m, c));
                    p.quad_c.push_back(1.0);
                }
            }
        } else if (kind == "diag_triple") {
            const int l1 = degree("triple degree"), l2 = degree("triple degree");
            const int l3 = degree("triple degree");
            const int channels =
                bounded(tokens, 0, std::min(p.widths[l1], std::min(p.widths[l2], p.widths[l3])),
                        "same-channel triple channels");
            const int nnz = bounded(tokens, 0, 1 << 20, "Gaunt nonzeros");
            std::vector<int> ii(static_cast<std::size_t>(nnz)), jj(ii.size()), kk(ii.size());
            std::vector<double> gg(ii.size());
            for (std::size_t r = 0; r < ii.size(); ++r) {
                ii[r] = order(l1);
                jj[r] = order(l2);
                kk[r] = order(l3);
                gg[r] = tokens.real();
            }
            block.kind = MirapBlock::DiagTriple;
            block.l1 = l1;
            block.l2 = l2;
            block.l3 = l3;
            block.size = channels;
            block.nz_i = ii;
            block.nz_j = jj;
            block.nz_k = kk;
            block.nz_g = gg;
            block.regular =
                channels == std::min(p.widths[l1], std::min(p.widths[l2], p.widths[l3]));
            for (int c = 0; c < channels; ++c, ++f) {
                for (std::size_t r = 0; r < ii.size(); ++r) {
                    p.cub_f.push_back(f);
                    p.cub_u.push_back(mixed(l1, ii[r], c));
                    p.cub_v.push_back(mixed(l2, jj[r], c));
                    p.cub_w.push_back(mixed(l3, kk[r], c));
                    p.cub_c.push_back(gg[r]);
                }
            }
        } else if (kind == "norm" && norm) {
            p.f_s0 = f++;
            p.f_sa = f++;
            block.kind = MirapBlock::Norm;
            block.size = 2;
        } else if (kind == "spin" && spin != nullptr && b == count - 1) {
            const int size = tokens.integer();
            if (size != spin->features) {
                throw InvalidInput("MIRAP model file: a block of " + std::to_string(size) +
                                   " spin features, the sizes of the spin section give " +
                                   std::to_string(spin->features));
            }
            spin->first = f;
            f += size;
            block.kind = MirapBlock::Spin;
            block.size = size;
        } else {
            throw InvalidInput("MIRAP model file: unknown feature block '" + kind + "'");
        }
        p.blocks.push_back(block);
    }
    if (spin != nullptr && (p.blocks.empty() || p.blocks.back().kind != MirapBlock::Spin)) {
        throw InvalidInput("MIRAP model file: a model with magnetic moments ends its features "
                           "with a spin block");
    }
    tokens.expect("descriptor");
    p.dim = tokens.integer();
    if (p.dim != f) {
        throw InvalidInput("MIRAP model file: the descriptor size does not match its blocks");
    }
}

// The widths of a readout, W_0 .. W_L.
void parse_widths(Tokens& tokens, MirapProgram& p, int lowest) {
    tokens.expect("widths");
    p.l_max = bounded(tokens, lowest + 1, kMirapMaxL + 1, "degrees") - 1;
    for (int l = 0; l <= p.l_max; ++l) {
        p.widths[l] = bounded(tokens, l == 0 ? 0 : 1, 1 << 16, "channels");
    }
}

// The spin section of a file "mirap 5", for t elements; the widths, the basis
// and the cutoffs of m are set.
void parse_spin(Tokens& tokens, const MirapModel& m, MirapSpin& s) {
    const auto t = static_cast<std::size_t>(m.types);
    constexpr int kMost = 1 << 10;  // the counts of the features stay in an int
    tokens.expect("spin");
    s.l_max = bounded(tokens, 1, m.l_max + 1, "spin degrees") - 1;
    for (int l = 0; l <= s.l_max; ++l) {
        s.widths[l] = bounded(tokens, 1, l < 2 ? kMost : s.widths[1], "spin channels");
    }
    tokens.expect("spin_quadrupole");
    s.quadrupole = bounded(tokens, 0, kMost, "spin quadrupole channels");
    tokens.expect("spin_geometry");
    const int geometry = bounded(tokens, 0, kMost, "spin geometry channels");
    tokens.expect("spin_cutoff");
    s.cutoff = tokens.real();
    if (!(s.cutoff > 0.0) || !std::isfinite(s.cutoff)) {
        throw InvalidInput("MIRAP model file: the spin cutoff must be positive and finite");
    }
    const auto grams = [](int w) { return w * (w + 1) / 2; };
    s.raw = 3 * s.widths[0] + 6 * s.quadrupole;
    s.features = 2 + s.widths[0] + grams(s.widths[0]) + 2 * s.quadrupole;
    for (int l = 1; l <= s.l_max; ++l) {
        s.offset[l] = s.raw;
        s.raw += 3 * (2 * l + 1) * s.widths[l];
        s.geometric[l] = std::min(geometry, m.widths[l]);
        s.features += 2 * grams(s.widths[l]) + s.widths[l] * s.geometric[l];
    }
    tokens.expect("coef_spin_rad");
    tokens.reals(s.coef_radial, t * t * m.basis * (s.widths[0] + s.quadrupole));
    if (s.l_max > 0) {
        tokens.expect("coef_spin_ang");
        tokens.reals(s.coef_angular, t * t * m.basis * s.widths[1]);
    }
    if (tokens.peek() == "spin_range") {
        tokens.word();
        tokens.reals(s.range, t);
        for (double r : s.range) {
            if (!(r >= 0.0) || !std::isfinite(r)) {
                throw InvalidInput("MIRAP model file: spin_range holds one moment >= 0 per element");
            }
        }
    }
}

void parse_message(Tokens& tokens, MirapMessage& message, int t, int types) {
    tokens.expect("message");
    if (tokens.integer() != t) {
        throw InvalidInput("MIRAP model file: message layers out of order");
    }
    tokens.expect("cutoff");
    message.cutoff = tokens.real();
    if (!(message.cutoff > 0.0)) {
        throw InvalidInput("MIRAP model file: a message cutoff must be positive");
    }
    tokens.expect("basis");
    message.basis = bounded(tokens, 1, 1 << 10, "basis size");
    MirapProgram& readout = message.readout;
    parse_widths(tokens, readout, -1);
    message.channels = *std::max_element(readout.widths, readout.widths + readout.l_max + 1);
    if (message.channels < 1) {
        throw InvalidInput("MIRAP model file: a message layer without channels");
    }
    const auto t2 = static_cast<std::size_t>(types) * types;
    tokens.expect("coef");
    tokens.reals(message.coef, t2 * message.basis * message.channels);
    tokens.expect("feature_net");
    message.hidden = bounded(tokens, 0, 1 << 16, "feature net width");
    message.features = bounded(tokens, message.channels, 1 << 16, "features");
    message.inputs = bounded(tokens, 1, 1 << 20, "feature net inputs");
    const int n1 = message.hidden > 0 ? message.hidden : message.features;
    tokens.expect("w1");
    tokens.reals(message.w1, static_cast<std::size_t>(message.inputs) * n1);
    tokens.expect("b1");
    tokens.reals(message.b1, static_cast<std::size_t>(types) * n1);
    message.w2.clear();
    if (message.hidden > 0) {
        tokens.expect("w2");
        tokens.reals(message.w2, static_cast<std::size_t>(message.hidden) * message.features);
    }
    parse_readout(tokens, readout, false);
    if (readout.scalars != readout.widths[0]) {
        throw InvalidInput("MIRAP model file: a message readout needs its W_0 scalars");
    }
    message.raw = readout.widths[0] + readout.angular_size;
    tokens.expect("m_mean");
    tokens.reals(message.mean, static_cast<std::size_t>(readout.dim));
    tokens.expect("m_inv_std");
    tokens.reals(message.inv_std, static_cast<std::size_t>(readout.dim));
}

// The equivariant layers of a file "mirap 6", for t elements, on inputs columns.
void parse_equivariant(Tokens& tokens, MirapEquivariant& x, int inputs, int types) {
    const auto t = static_cast<std::size_t>(types);
    tokens.expect("equivariant");
    x.channels = bounded(tokens, 1, 1 << 12, "equivariant channels");
    x.l_max = bounded(tokens, 1, 1 << 5, "equivariant degree");
    x.orders = bounded(tokens, 0, x.l_max, "equivariant orders");
    const int layers = bounded(tokens, 1, 1 << 8, "equivariant layers");
    x.basis = bounded(tokens, 1, 1 << 10, "equivariant basis size");
    x.hidden = bounded(tokens, 1, 1 << 12, "equivariant radial width");
    x.heads = bounded(tokens, 1, x.channels, "equivariant heads");
    x.ffn = bounded(tokens, 1, 1 << 14, "equivariant hidden width");
    if (x.channels % x.heads != 0) {
        throw InvalidInput("MIRAP model file: the heads must divide the equivariant channels");
    }
    tokens.expect("cutoff");
    x.cutoff = tokens.real();
    if (!(x.cutoff > 0.0) || !std::isfinite(x.cutoff)) {
        throw InvalidInput("MIRAP model file: the equivariant cutoff must be positive and finite");
    }
    const auto c = static_cast<std::size_t>(x.channels), h = static_cast<std::size_t>(x.hidden);
    const auto degrees = static_cast<std::size_t>(x.l_max + 1), heads = static_cast<std::size_t>(x.heads);
    const auto f = static_cast<std::size_t>(x.ffn);
    x.inputs = x.offset = inputs;
    tokens.expect("init");
    tokens.reals(x.init_w, c * static_cast<std::size_t>(inputs));
    tokens.reals(x.init_b, t * c);
    tokens.expect("paths");
    const int paths = bounded(tokens, 0, 1 << 12, "product paths");
    for (int p = 0; p < paths; ++p) {
        int l[3];
        for (int& degree : l) {
            degree = bounded(tokens, 0, x.l_max, "path degree");
            x.paths.push_back(degree);
        }
        const int nonzeros = bounded(tokens, 0, 1 << 16, "Gaunt nonzeros");
        for (int k = 0; k < nonzeros; ++k) {
            x.gaunt_at.push_back(p);
            for (const int degree : l) {
                x.gaunt_at.push_back(bounded(tokens, 0, 2 * degree, "Gaunt index"));
            }
            x.gaunt.push_back(tokens.real());
        }
    }
    x.layers.resize(static_cast<std::size_t>(layers));
    for (int k = 0; k < layers; ++k) {
        MirapEquivariant::Layer& y = x.layers[static_cast<std::size_t>(k)];
        tokens.expect("layer");
        if (tokens.integer() != k + 1) {
            throw InvalidInput("MIRAP model file: equivariant layers out of order");
        }
        tokens.reals(y.radial_w, h * static_cast<std::size_t>(x.basis));
        tokens.reals(y.radial_i, t * h);
        tokens.reals(y.radial_j, t * h);
        tokens.reals(y.gains_w, degrees * 2 * c * h);
        tokens.reals(y.gains_b, degrees * 2 * c);
        tokens.reals(y.att_edge, h * h);
        tokens.reals(y.att_i, h * c);
        tokens.reals(y.att_j, h * c);
        tokens.reals(y.att_b, h);
        tokens.reals(y.att_w, heads * h);
        tokens.reals(y.att_wb, heads);
        y.maps.resize(static_cast<std::size_t>(x.orders + 1));
        for (std::size_t m = 0; m < y.maps.size(); ++m) {
            tokens.reals(y.maps[m], (degrees - m) * c * (degrees - m) * 2 * c);
        }
        y.mix.resize(degrees);
        for (std::vector<double>& mix : y.mix) tokens.reals(mix, c * c);
        tokens.reals(y.mix_b, c);
        tokens.reals(y.pre, degrees * c);
        tokens.reals(y.prod, degrees * c);
        tokens.reals(y.norm, degrees * c);
        tokens.reals(y.path_w, static_cast<std::size_t>(paths) * c);
        tokens.reals(y.ffn1_w, f * c);
        tokens.reals(y.ffn1_b, f);
        tokens.reals(y.ffn2_w, c * f);
        tokens.reals(y.ffn2_b, c);
        tokens.reals(y.gate_w, (degrees - 1) * c * f);
        tokens.reals(y.gate_b, (degrees - 1) * c);
        y.vec.resize(degrees);
        for (std::size_t l = 1; l < degrees; ++l) tokens.reals(y.vec[l], c * c);
    }
    tokens.expect("out");
    tokens.reals(x.out, degrees * c);
}

// The panels of the fitting net, after its weights changed.
void pack_net(MirapModel& m) {
    for (int n = 0; n < m.layers; ++n) {
        m.panels[n] = mirap_panels(m.weights[n], n ? m.neurons[n - 1] : m.net_inputs, m.neurons[n]);
    }
}

// The expert layers merged for the amounts of the elements; the weights alpha.
std::vector<double> merge_in_place(MirapModel& m, const std::vector<double>& amount);

}  // namespace

MirapPanels mirap_panels(const std::vector<double>& weights, int in, int out) {
    const auto pack = [&](int from, int to, int from_step, int to_step) {
        const auto count = static_cast<std::size_t>((to + kMirapPanel - 1) / kMirapPanel);
        std::vector<double> packed(count * from * kMirapPanel, 0.0);
        for (int o = 0; o < to; ++o) {
            double* panel = &packed[static_cast<std::size_t>(o / kMirapPanel) * from * kMirapPanel];
            for (int q = 0; q < from; ++q) {
                panel[q * kMirapPanel + o % kMirapPanel] =
                    weights[static_cast<std::size_t>(q) * from_step +
                            static_cast<std::size_t>(o) * to_step];
            }
        }
        return packed;
    };
    return {in, out, pack(in, out, out, 1), pack(out, in, 1, out)};
}

double MirapModel::cutoff() const {
    double rc = std::max(rc_radial, rc_angular);
    for (const MirapMessage& message : messages) {
        rc = std::max(rc, message.cutoff);
    }
    if (equivariant.channels > 0) rc = std::max(rc, equivariant.cutoff);
    return rc;
}

MirapModel read_mirap(const std::string& path) {
    Tokens tokens(path);
    MirapModel m;
    tokens.expect("mirap");
    const int version = tokens.integer();
    if (version < 4 || version > 6) {
        throw InvalidInput("MIRAP model file: the header 'mirap " + std::to_string(version) +
                           "' is not read; only 'mirap 4', 'mirap 5' and 'mirap 6'");
    }
    tokens.expect("types");
    m.types = bounded(tokens, 1, 1 << 10, "elements");
    const int t = m.types;
    const auto t2 = static_cast<std::size_t>(t) * t;
    for (int k = 0; k < t; ++k) {
        m.names.push_back(tokens.word());
    }
    const std::string cutoffs = tokens.word();
    m.rc_radial_pair.assign(t2, 0.0);
    m.rc_angular_pair.assign(t2, 0.0);
    if (cutoffs == "cutoff") {
        m.per_type_cutoff = false;
        m.rc_radial = tokens.real();
        m.rc_angular = tokens.real();
        std::fill(m.rc_radial_pair.begin(), m.rc_radial_pair.end(), m.rc_radial);
        std::fill(m.rc_angular_pair.begin(), m.rc_angular_pair.end(), m.rc_angular);
    } else if (cutoffs == "cutoff_per_type") {
        m.per_type_cutoff = true;
        if (tokens.integer() != t) {
            throw InvalidInput("MIRAP model file: one pair of cutoffs per element");
        }
        std::vector<double> v;
        tokens.reals(v, 2 * static_cast<std::size_t>(t));
        for (int a = 0; a < t; ++a) {
            for (int b = 0; b < t; ++b) {
                const auto p = static_cast<std::size_t>(a * t + b);
                m.rc_radial_pair[p] = 0.5 * (v[2 * static_cast<std::size_t>(a)] +
                                             v[2 * static_cast<std::size_t>(b)]);
                m.rc_angular_pair[p] = 0.5 * (v[2 * static_cast<std::size_t>(a) + 1] +
                                              v[2 * static_cast<std::size_t>(b) + 1]);
            }
        }
        m.rc_radial = *std::max_element(m.rc_radial_pair.begin(), m.rc_radial_pair.end());
        m.rc_angular = *std::max_element(m.rc_angular_pair.begin(), m.rc_angular_pair.end());
    } else {
        throw InvalidInput("MIRAP model file: expected a cutoff line, got '" + cutoffs + "'");
    }
    for (std::size_t p = 0; p < t2; ++p) {
        if (!(m.rc_radial_pair[p] > 0.0) || !(m.rc_angular_pair[p] > 0.0)) {
            throw InvalidInput("MIRAP model file: cutoffs must be positive");
        }
    }
    tokens.expect("basis");
    m.basis = bounded(tokens, 1, 1 << 10, "basis size");
    parse_widths(tokens, m, 0);
    tokens.expect("coef_rad");
    tokens.reals(m.coef_radial, t2 * m.basis * m.widths[0]);
    tokens.expect("coef_ang");
    tokens.reals(m.coef_angular, t2 * m.basis * m.widths[1]);
    if (version == 5) {
        parse_spin(tokens, m, m.spin);
    }
    parse_readout(tokens, m, true, version == 5 ? &m.spin : nullptr);
    tokens.expect("q_mean");
    tokens.reals(m.q_mean, static_cast<std::size_t>(m.dim));
    tokens.expect("q_inv_std");
    tokens.reals(m.q_inv_std, static_cast<std::size_t>(m.dim));

    // message layers: layer t reads the first inputs columns of the net's
    // input [q, m_1, ..] and adds its own
    m.net_inputs = m.dim;
    if (tokens.peek() == "message_layers") {
        tokens.word();
        m.messages.resize(static_cast<std::size_t>(bounded(tokens, 0, 8, "message layers")));
        for (std::size_t k = 0; k < m.messages.size(); ++k) {
            MirapMessage& message = m.messages[k];
            parse_message(tokens, message, static_cast<int>(k) + 1, t);
            if (message.inputs != m.net_inputs) {
                throw InvalidInput("MIRAP model file: message layer " + std::to_string(k + 1) +
                                   " reads " + std::to_string(message.inputs) +
                                   " inputs, the layers before it give " +
                                   std::to_string(m.net_inputs));
            }
            message.offset = m.net_inputs;
            m.net_inputs += message.readout.dim;
        }
    }

    if (version == 6) {
        parse_equivariant(tokens, m.equivariant, m.net_inputs, t);
        if (!m.messages.empty()) {
            throw InvalidInput("MIRAP model file: message layers and equivariant ones in one model");
        }
        m.net_inputs += m.equivariant.channels;
    }

    if (tokens.peek() == "experts") {
        tokens.word();
        m.experts = bounded(tokens, 2, 1 << 10, "experts");
        const int flagged = bounded(tokens, 1, kMirapMaxLayers, "expert layers");
        for (int k = 0; k < flagged; ++k) {
            m.expert_layer[bounded(tokens, 0, kMirapMaxLayers - 1, "expert layer")] = true;
        }
    }
    tokens.expect("fitting");
    m.layers = bounded(tokens, 1, kMirapMaxLayers, "hidden layers");
    for (int n = 0; n < m.layers; ++n) {
        m.neurons[n] = bounded(tokens, 1, 1 << 16, "neurons");
    }
    for (int n = m.layers; n < kMirapMaxLayers; ++n) {
        if (m.expert_layer[n]) {
            throw InvalidInput("MIRAP model file: an expert layer beyond the net");
        }
    }
    for (int n = 0; n < m.layers; ++n) {
        // layer 0: W_1 (net_inputs, H_1) and the bias of each element
        // (types, H_1); an expert layer: experts such blocks
        const std::size_t sw = static_cast<std::size_t>(n ? m.neurons[n - 1] : m.net_inputs) *
                               m.neurons[n];
        const std::size_t sb = static_cast<std::size_t>(n ? 1 : t) * m.neurons[n];
        if (!m.expert_layer[n]) {
            tokens.reals(m.weights[n], sw);
            tokens.reals(m.biases[n], sb);
            continue;
        }
        std::vector<double> w, b;
        for (int k = 0; k < m.experts; ++k) {
            tokens.reals(w, sw);
            tokens.reals(b, sb);
            m.expert_weights[n].insert(m.expert_weights[n].end(), w.begin(), w.end());
            m.expert_biases[n].insert(m.expert_biases[n].end(), b.begin(), b.end());
        }
    }
    tokens.reals(m.w_out, static_cast<std::size_t>(t) * m.neurons[m.layers - 1]);
    tokens.reals(m.e_ref, static_cast<std::size_t>(t));
    if (tokens.peek() == "linear") {
        tokens.word();
        tokens.reals(m.linear, static_cast<std::size_t>(t) * m.net_inputs);
    }
    if (m.experts) {
        tokens.expect("gate");
        m.gate_embedding = bounded(tokens, 1, 1 << 16, "gate embedding");
        m.gate_hidden = bounded(tokens, 1, 1 << 16, "gate width");
        const auto e = static_cast<std::size_t>(m.gate_embedding);
        const auto h = static_cast<std::size_t>(m.gate_hidden);
        tokens.reals(m.gate_emb, static_cast<std::size_t>(t) * e);
        tokens.reals(m.gate_w1, e * h);
        tokens.reals(m.gate_b1, h);
        tokens.reals(m.gate_w2, h * static_cast<std::size_t>(m.experts));
        tokens.reals(m.gate_b2, static_cast<std::size_t>(m.experts));
        // the experts' mean until a composition is given
        merge_in_place(m, std::vector<double>(static_cast<std::size_t>(t), 1.0));
    }
    if (tokens.peek() == "zbl") {
        tokens.word();
        tokens.reals(m.zbl, t2 * 12);
    }
    if (tokens.peek() == "takeover") {
        tokens.word();
        tokens.reals(m.takeover, t2 * 2);
        for (std::size_t p = 0; p < t2; ++p) {
            if (!(m.takeover[2 * p] >= 0.0 && m.takeover[2 * p] < m.takeover[2 * p + 1])) {
                throw InvalidInput("MIRAP model file: a takeover needs 0 <= r_in < r_out");
            }
        }
    }
    tokens.expect("end");
    pack_net(m);
    for (MirapMessage& message : m.messages) {
        const int first = message.hidden > 0 ? message.hidden : message.features;
        message.panels1 = mirap_panels(message.w1, message.inputs, first);
        if (message.hidden > 0) {
            message.panels2 = mirap_panels(message.w2, message.hidden, message.features);
        }
    }
    return m;
}

namespace {

void select_in_place(MirapModel& m, const std::vector<int>& keep) {
    const int t = m.types;
    const auto n = keep.size();
    if (n == 0) {
        throw InvalidInput("MIRAP: no element selected");
    }
    for (int k : keep) {
        if (k < 0 || k >= t) {
            throw InvalidInput("MIRAP: an element index out of range");
        }
    }
    const auto pairs = [&](const std::vector<double>& source, std::size_t block) {
        std::vector<double> out(n * n * block);
        for (std::size_t a = 0; a < n; ++a) {
            for (std::size_t b = 0; b < n; ++b) {
                const auto from = (static_cast<std::size_t>(keep[a]) * t + keep[b]) * block;
                std::copy_n(source.begin() + static_cast<std::ptrdiff_t>(from), block,
                            out.begin() + static_cast<std::ptrdiff_t>((a * n + b) * block));
            }
        }
        return out;
    };
    const auto elements = [&](const std::vector<double>& source, std::size_t block) {
        std::vector<double> out(n * block);
        for (std::size_t a = 0; a < n; ++a) {
            std::copy_n(source.begin() + static_cast<std::ptrdiff_t>(keep[a] * block), block,
                        out.begin() + static_cast<std::ptrdiff_t>(a * block));
        }
        return out;
    };
    const auto basis = static_cast<std::size_t>(m.basis);
    m.coef_radial = pairs(m.coef_radial, basis * m.widths[0]);
    m.coef_angular = pairs(m.coef_angular, basis * m.widths[1]);
    if (m.spin.features) {
        m.spin.coef_radial = pairs(m.spin.coef_radial, basis * (m.spin.widths[0] + m.spin.quadrupole));
        if (m.spin.l_max > 0) {
            m.spin.coef_angular = pairs(m.spin.coef_angular, basis * m.spin.widths[1]);
        }
        if (!m.spin.range.empty()) {
            m.spin.range = elements(m.spin.range, 1);
        }
    }
    m.rc_radial_pair = pairs(m.rc_radial_pair, 1);
    m.rc_angular_pair = pairs(m.rc_angular_pair, 1);
    if (!m.zbl.empty()) {
        m.zbl = pairs(m.zbl, 12);
    }
    if (!m.takeover.empty()) {
        m.takeover = pairs(m.takeover, 2);
    }
    m.rc_radial = *std::max_element(m.rc_radial_pair.begin(), m.rc_radial_pair.end());
    m.rc_angular = *std::max_element(m.rc_angular_pair.begin(), m.rc_angular_pair.end());
    const auto h0 = static_cast<std::size_t>(m.neurons[0]);
    if (!m.expert_layer[0]) {
        m.biases[0] = elements(m.biases[0], h0);
    }
    m.w_out = elements(m.w_out, static_cast<std::size_t>(m.neurons[m.layers - 1]));
    m.e_ref = elements(m.e_ref, 1);
    if (!m.linear.empty()) {
        m.linear = elements(m.linear, static_cast<std::size_t>(m.net_inputs));
    }
    if (m.experts) {
        m.gate_emb = elements(m.gate_emb, static_cast<std::size_t>(m.gate_embedding));
        if (m.expert_layer[0]) {  // the bias of each element of each expert's layer 0
            const std::size_t block = static_cast<std::size_t>(t) * h0;
            std::vector<double> out;
            for (int k = 0; k < m.experts; ++k) {
                const auto first = m.expert_biases[0].begin() + static_cast<std::ptrdiff_t>(k * block);
                const std::vector<double> slice =
                    elements(std::vector<double>(first, first + static_cast<std::ptrdiff_t>(block)), h0);
                out.insert(out.end(), slice.begin(), slice.end());
            }
            m.expert_biases[0] = out;
        }
    }
    for (MirapMessage& message : m.messages) {
        message.coef = pairs(message.coef, static_cast<std::size_t>(message.basis) * message.channels);
        message.b1 = elements(message.b1, static_cast<std::size_t>(message.hidden > 0 ? message.hidden
                                                                                      : message.features));
    }
    if (m.equivariant.channels > 0) {
        MirapEquivariant& x = m.equivariant;
        x.init_b = elements(x.init_b, static_cast<std::size_t>(x.channels));
        for (MirapEquivariant::Layer& layer : x.layers) {
            layer.radial_i = elements(layer.radial_i, static_cast<std::size_t>(x.hidden));
            layer.radial_j = elements(layer.radial_j, static_cast<std::size_t>(x.hidden));
        }
    }
    std::vector<std::string> names;
    for (int k : keep) {
        names.push_back(m.names[static_cast<std::size_t>(k)]);
    }
    m.names = names;
    m.types = static_cast<int>(n);
    if (m.experts) {
        merge_in_place(m, std::vector<double>(n, 1.0));
    }
}

std::vector<double> merge_in_place(MirapModel& m, const std::vector<double>& amount) {
    const int experts = m.experts;
    if (!experts) {
        return {};
    }
    const auto t = static_cast<std::size_t>(m.types);
    const auto e = static_cast<std::size_t>(m.gate_embedding);
    const auto h = static_cast<std::size_t>(m.gate_hidden);
    const auto k_count = static_cast<std::size_t>(experts);
    if (amount.size() != t) {
        throw InvalidInput("MIRAP: one amount per element of the model");
    }
    double total = 0.0;
    for (double a : amount) {
        if (!(a >= 0.0)) {
            throw InvalidInput("MIRAP: amounts of elements must not be negative");
        }
        total += a;
    }
    if (!(total > 0.0)) {
        throw InvalidInput("MIRAP: no atoms of the model's elements");
    }
    // c e = sum_t c_t e_t, z = silu(c e w1 + b1), alpha = softmax(z w2 + b2)
    std::vector<double> mean(e, 0.0), z(h), alpha(k_count);
    for (std::size_t a = 0; a < t; ++a) {
        for (std::size_t c = 0; c < e; ++c) {
            mean[c] += amount[a] / total * m.gate_emb[a * e + c];
        }
    }
    for (std::size_t c = 0; c < h; ++c) {
        double s = m.gate_b1[c];
        for (std::size_t q = 0; q < e; ++q) {
            s += mean[q] * m.gate_w1[q * h + c];
        }
        z[c] = s / (1.0 + std::exp(-s));
    }
    double largest = -1e300;
    for (std::size_t k = 0; k < k_count; ++k) {
        double s = m.gate_b2[k];
        for (std::size_t c = 0; c < h; ++c) {
            s += z[c] * m.gate_w2[c * k_count + k];
        }
        alpha[k] = s;
        largest = std::max(largest, s);
    }
    double sum = 0.0;
    for (double& a : alpha) {
        a = std::exp(a - largest);
        sum += a;
    }
    for (double& a : alpha) {
        a /= sum;
    }
    for (int n = 0; n < m.layers; ++n) {
        if (!m.expert_layer[n]) {
            continue;
        }
        const std::size_t sw = m.expert_weights[n].size() / k_count;
        const std::size_t sb = m.expert_biases[n].size() / k_count;
        m.weights[n].assign(sw, 0.0);
        m.biases[n].assign(sb, 0.0);
        for (std::size_t k = 0; k < k_count; ++k) {
            for (std::size_t i = 0; i < sw; ++i) {
                m.weights[n][i] += alpha[k] * m.expert_weights[n][k * sw + i];
            }
            for (std::size_t i = 0; i < sb; ++i) {
                m.biases[n][i] += alpha[k] * m.expert_biases[n][k * sb + i];
            }
        }
    }
    return alpha;
}

}  // namespace

MirapModel select_mirap_types(const MirapModel& model, const std::vector<int>& keep) {
    MirapModel m = model;
    select_in_place(m, keep);
    pack_net(m);
    return m;
}

std::pair<MirapModel, std::vector<double>> merge_mirap_experts(const MirapModel& model,
                                                               const std::vector<double>& amount) {
    MirapModel m = model;
    std::vector<double> alpha = merge_in_place(m, amount);
    pack_net(m);
    return {std::move(m), std::move(alpha)};
}

}  // namespace mdapy::calculators
