// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "calculators/mirap_session.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace mdapy::calculators::training {
namespace {

// a_1 b_1 .. a_4 b_4 of the universal screening, which zbl_energy has
constexpr double kUniversal[8] = {0.18175, 3.1998, 0.50986, 0.94229, 0.28022, 0.4029, 0.02817, 0.20162};

// The lists of a readout; false where its features are in another order: the
// scalars first, and with norm the two normalizers last.
bool invariants(const MirapProgram& p, bool norm, Invariants& a) {
    a.widths.assign(p.widths, p.widths + p.l_max + 1);
    a.ranks.assign(p.ranks, p.ranks + p.l_max + 1);
    a.features = p.dim - (norm ? 2 : 0);
    if (p.scalars != p.widths[0] || (norm && (p.f_s0 != a.features || p.f_sa != a.features + 1))) return false;
    a.inter_size = p.inter_size;
    for (std::size_t t = 0; t < p.quad_f.size(); ++t) {
        a.quad.insert(a.quad.end(), {p.quad_f[t], p.quad_u[t], p.quad_v[t]});
    }
    for (std::size_t t = 0; t < p.cub_f.size(); ++t) {
        a.cubic.insert(a.cubic.end(), {p.cub_f[t], p.cub_u[t], p.cub_v[t], p.cub_w[t]});
    }
    for (std::size_t t = 0; t < p.inter_k.size(); ++t) {
        a.inter.insert(a.inter.end(), {p.inter_k[t], p.inter_u[t], p.inter_v[t]});
    }
    for (std::size_t t = 0; t < p.sq_f.size(); ++t) a.square.insert(a.square.end(), {p.sq_f[t], p.sq_k[t]});
    a.quad_c = p.quad_c;
    a.cubic_c = p.cub_c;
    a.inter_c = p.inter_c;
    return true;
}

// Whether the blocks [a][b] of a table over the pairs of elements are the same for
// each a, or with all for each b too.
bool of_the_neighbor(const std::vector<double>& table, int types, bool all = false) {
    const std::size_t pairs = static_cast<std::size_t>(types) * types, block = table.size() / pairs;
    for (std::size_t pair = 0; pair < pairs; ++pair) {
        const auto same = table.begin() + static_cast<std::ptrdiff_t>((all ? 0 : pair % types) * block);
        if (!std::equal(same, same + static_cast<std::ptrdiff_t>(block),
                        table.begin() + static_cast<std::ptrdiff_t>(pair * block))) {
            return false;
        }
    }
    return true;
}

bool architecture_of(const MirapModel& m, Architecture& a) {
    if (m.spin.features > 0 || m.equivariant.channels > 0 || m.messages.size() > 1 || m.per_type_cutoff ||
        m.rc_angular > m.rc_radial) {
        return false;
    }
    if (!of_the_neighbor(m.coef_radial, m.types) || !of_the_neighbor(m.coef_angular, m.types)) return false;
    a.types = m.types;
    a.basis = a.modes = m.basis;
    a.embedding = m.types;
    a.neurons.assign(m.neurons, m.neurons + m.layers);
    a.rc_radial = m.rc_radial;
    a.rc_angular = m.rc_angular;
    if (!invariants(m, true, a.local)) return false;
    a.experts = m.experts;
    if (m.experts > 0) {
        a.gate_embedding = m.gate_embedding;
        a.gate_hidden = m.gate_hidden;
        if (!std::all_of(m.expert_layer, m.expert_layer + m.layers, [](bool x) { return x; })) return false;
    }
    if (!m.messages.empty()) {
        const MirapMessage& message = m.messages[0];
        if (message.cutoff != m.rc_angular || message.hidden < 1 ||
            message.features != message.readout.widths[0] || message.channels != message.readout.widths[0] ||
            !of_the_neighbor(message.coef, m.types, true) || !invariants(message.readout, false, a.messages)) {
            return false;
        }
        a.message_basis = message.basis;
        a.message_hidden = message.hidden;
    }
    for (std::size_t pair = 0; 12 * pair < m.zbl.size(); ++pair) {
        const double* z = &m.zbl[12 * pair];
        for (int k = 0; k < 8; ++k) {
            if (std::fabs(z[4 + k] - kUniversal[k]) > 1e-9) return false;
        }
        a.zbl.insert(a.zbl.end(), z, z + 4);
    }
    a.takeover = m.takeover;
    try {
        a.complete();
    } catch (const std::invalid_argument&) {
        return false;
    }
    return true;
}

}  // namespace

std::optional<SessionModel> session_model(const MirapModel& model, const std::vector<int>& keep) {
    const MirapModel m = select_mirap_types(model, keep);
    SessionModel out;
    Architecture& a = out.architecture;
    if (!architecture_of(m, a)) return std::nullopt;

    const Layout at(a);
    std::vector<double>& p = out.parameters;
    p.assign(static_cast<std::size_t>(at.size), 0.0);
    const auto put = [&](std::int64_t place, const std::vector<double>& x) {
        std::copy(x.begin(), x.end(), p.begin() + static_cast<std::ptrdiff_t>(place));
    };
    for (int s = 0; s < 2; ++s) {
        const std::vector<double>& table = s == 0 ? m.coef_radial : m.coef_angular;  // [a][b][k][c]
        const int width = a.local.widths[s];
        for (int k = 0; k < a.basis; ++k) {
            p[at.v[s] + k * a.modes + k] = 1.0;
            for (int t = 0; t < a.types; ++t) {
                for (int c = 0; c < width; ++c) {
                    p[at.u[s] + (t * width + c) * a.modes + k] =
                        table[(static_cast<std::size_t>(t) * a.basis + k) * width + c];
                }
            }
        }
    }
    const auto put_readout = [&](const MirapProgram& from, const Layout::Readout& to) {
        const auto part = [](const std::vector<double>& x, int first, int size) {
            return std::vector<double>(x.begin() + first, x.begin() + first + size);
        };
        for (int l = 1; l <= from.l_max; ++l) {
            put(to.mix[l], part(from.mix, from.mix_start[l], from.widths[l] * from.widths[l]));
            if (from.probe_identity[l]) continue;
            put(to.probe[l], part(from.probe, from.probe_start[l], from.widths[l] * from.ranks[l]));
        }
    };
    put_readout(m, at.local);
    for (int t = 0; t < a.types; ++t) p[at.emb + t * a.types + t] = 1.0;

    // the weights [in][out] of the first layer, then the bias of each element
    const int sets = std::max(a.experts, 1);
    for (int i = 0; i < m.layers; ++i) {
        const std::vector<double>& w = a.experts > 0 ? m.expert_weights[i] : m.weights[i];
        const std::vector<double>& b = a.experts > 0 ? m.expert_biases[i] : m.biases[i];
        if (i > 0) {
            put(at.hidden_w[i], w);
            put(at.hidden_b[i], b);
            continue;
        }
        const std::size_t w_size = w.size() / sets, b_size = b.size() / sets;
        for (int k = 0; k < sets; ++k) {
            const auto to = p.begin() + static_cast<std::ptrdiff_t>(at.hidden_w[0] + k * (w_size + b_size));
            std::copy_n(w.begin() + static_cast<std::ptrdiff_t>(k * w_size), w_size, to);
            std::copy_n(b.begin() + static_cast<std::ptrdiff_t>(k * b_size), b_size,
                        to + static_cast<std::ptrdiff_t>(w_size));
        }
    }
    put(at.w_out, m.w_out);
    put(at.linear, m.linear);  // empty without one
    if (a.experts > 0) {
        put(at.gate_emb, m.gate_emb);
        put(at.gate_w1, m.gate_w1);
        put(at.gate_b1, m.gate_b1);
        put(at.gate_w2, m.gate_w2);
        put(at.gate_b2, m.gate_b2);
    }
    out.e_ref = m.e_ref;
    out.q_mean = m.q_mean;
    out.q_inv_std = m.q_inv_std;
    if (!m.messages.empty()) {
        const MirapMessage& message = m.messages[0];
        put(at.message_w1, message.w1);
        put(at.message_emb, message.b1);
        put(at.message_w2, message.w2);
        std::copy_n(message.coef.begin(), message.basis * message.channels,
                    p.begin() + static_cast<std::ptrdiff_t>(at.message_radial));
        put_readout(message.readout, at.messages);
        out.q_mean.insert(out.q_mean.end(), message.mean.begin(), message.mean.end());
        out.q_inv_std.insert(out.q_inv_std.end(), message.inv_std.begin(), message.inv_std.end());
    }
    return out;
}

}  // namespace mdapy::calculators::training
