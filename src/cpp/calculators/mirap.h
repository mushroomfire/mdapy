// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// MIRAP potentials (Moment-Invariant Radial-Angular Potential), from the
// model file that mirap exports ("mirap 4", "mirap 5" with the magnetic
// moments of the atoms as an input, or "mirap 6" with equivariant message
// layers, MIRAP-X): Chebyshev radial functions with
// a cosine envelope, real harmonics up to l = 6, invariants of the mixed
// moments, a SiLU fitting net, optional composition experts, ZBL and
// message layers.
//
// The readout is flattened into polynomial term lists over one buffer of
// each atom, Z = [mixed moments of l = 1..L | probes of l = 1..L]:
//
//   quad  : out[f] += c Z[u] Z[v]        (Gram, diagonal Gram)
//   cubic : out[f] += c Z[u] Z[v] Z[w]   (triple products)
//   inter : I[k]   += c Z[u] Z[v]        (coupled equivariants)
//   sqsum : out[f] += I[k]^2             (their norms)
//
// plus the scalar features (the normalized moments of l = 0) and the two
// coordination features.

#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "core/index.h"
#include "core/parallel.h"

namespace mdapy::calculators {

// The largest degree, and the most hidden layers of the fitting net.
constexpr int kMirapMaxL = 6;
constexpr int kMirapMaxLayers = 4;

// The weights [in][out] of a layer of a net as the kernels of the processor read
// them: in panels of kMirapPanel outputs, [panel][in][output of the panel], the
// last one filled up with zeros; backward the same of the transposed weights.
constexpr int kMirapPanel = 4;
struct MirapPanels {
    int in = 0, out = 0;
    std::vector<double> forward, backward;
};
MirapPanels mirap_panels(const std::vector<double>& weights, int in, int out);

// One feature block of a readout, as the model file lists it: its kind, its
// degrees, its first feature and size, and its Gaunt coefficients (for the
// table-driven kernels of the GPU).
struct MirapBlock {
    enum Kind { Scalar, Norm, Gram, Diag, Triple, DiagTriple, Coupling, Spin };
    Kind kind = Scalar;
    int l1 = 0, l2 = 0, l3 = 0;  // degrees (Gram and diagonal: l1)
    int first = 0;               // first feature
    // scalar, Gram, diagonal: channels; same-channel triple: channels;
    // triple, coupling: entries; norm: 2; spin: features
    int size = 0;
    // the entries (and their scales) in the closed-form order of mirap's
    // readout: the upper triangle of a Gram, the independent entries of a
    // symmetric grid of probes
    bool regular = true;
    std::vector<int> nz_i, nz_j, nz_k;  // Gaunt nonzeros (coupling: k the output m)
    std::vector<double> nz_g;
};

// A readout: the widths of the degrees and the feature program over Z.
struct MirapProgram {
    int l_max = 0;
    int widths[kMirapMaxL + 1] = {};  // channels W_l
    int ranks[kMirapMaxL + 1] = {};   // probe ranks K_l (l >= 1)
    bool probe_identity[kMirapMaxL + 1] = {};
    // the raw angular moments, sum over l >= 1 of (2l + 1) W_l, with the
    // offset of degree l ([m][c])
    int angular_size = 0;
    int angular_offset[kMirapMaxL + 1] = {};
    // Z: the mixed moments of degree l at mixed_offset[l] ([m][c]), its
    // probes at probe_offset[l] ([m][k]; the mixed moments for an identity)
    int z_size = 0;
    int mixed_offset[kMirapMaxL + 1] = {};
    int probe_offset[kMirapMaxL + 1] = {};
    // M_l [c][c'] and V_l [c][k], packed by degree
    std::vector<double> mix, probe;
    int mix_start[kMirapMaxL + 1] = {};
    int probe_start[kMirapMaxL + 1] = {};

    int dim = 0;              // features D
    int scalars = 0;          // features 0 .. scalars - 1 are the scalars
    int f_s0 = -1, f_sa = -1;  // the coordination features, or -1
    std::vector<int> quad_f, quad_u, quad_v;
    std::vector<double> quad_c;
    std::vector<int> cub_f, cub_u, cub_v, cub_w;
    std::vector<double> cub_c;
    int inter_size = 0;  // coupled components
    std::vector<int> inter_k, inter_u, inter_v;
    std::vector<double> inter_c;
    std::vector<int> sq_f, sq_k;
    std::vector<MirapBlock> blocks;
};

// A message layer:
//   h_j = silu(x_j w1 + b1_t) w2 (hidden > 0) or x_j w1 + b1_t, x_j the first
//         d_in columns of the net's input of atom j;
//   A_i[c, lm] = s_i^-1 sum_{j: r_ij < rc} Phi_c(r_ij) Y_lm(r_ij) h_j[c],
//         Phi_c = chi sum_k C_kc f_k (A[c, 00] without the harmonic),
//         s_i = sqrt(sum_j chi^2 + 1/4);
//   m_i = (readout(A_i) - mean) inv_std, columns offset.. of the net's input.
// The raw moments of an atom: [A_0 (W_0) | degrees l >= 1 at
// W_0 + angular_offset[l], [m][c]].
struct MirapMessage {
    MirapProgram readout;
    double cutoff = 0.0;
    int basis = 0;     // Chebyshev functions
    int channels = 0;  // radial channels, the largest W_l
    int raw = 0;       // raw moments, W_0 + readout.angular_size
    std::vector<double> coef;  // [a][b][k][c], types^2 basis channels
    int hidden = 0, features = 0, inputs = 0;  // feature net: hidden width (0: linear), k, d_in
    std::vector<double> w1, b1, w2;  // [in][out] inputs n1, per element types n1, [hidden][k]
    MirapPanels panels1, panels2;    // of w1 and w2
    std::vector<double> mean, inv_std;  // (readout.dim)
    int offset = 0;  // first column of m in the net's input
};

// The magnetic moments m (3 components, Bohr magneton) as an input. With
// Phi_c = chi sum_k C_kc f_k at the cutoff min(cutoff, that of the pair's list)
// and the normalizers s0, sA of the geometric moments,
//   B_c[a]     = sum_j Phi_c m_j^a / s0                  (c < widths[0], radial list)
//   Q_c[ab]    = sum_j Phi_(widths[0] + c) m_j^a m_j^b / s0    (c < quadrupole)
//   B^l_c[M a] = sum_j Phi_c Y_lM m_j^a / sA              (c < widths[l], angular list)
//   b^l_c[M]   = sum_a m_i^a B^l_c[M a]
// and the features, with g = 1 on the diagonal and sqrt(2) off it, c' >= c:
//   |m_i|^2, |m_i|^4 | m_i.B_c | g B_c.B_c' | tr Q_c | m_i Q_c m_i |
//   for l = 1 .. l_max: g B^l_c.B^l_c' | g b^l_c.b^l_c' | b^l_c.A^l_c', c' < geometric[l],
// A^l the normalized geometric moments before their mixing.
struct MirapSpin {
    int features = 0;  // 0: a model without magnetic moments
    int first = 0;     // the first of them in the descriptor
    int l_max = 0;
    int widths[kMirapMaxL + 1] = {};
    int geometric[kMirapMaxL + 1] = {};
    int quadrupole = 0;
    double cutoff = 0.0;
    std::vector<double> coef_radial;   // [a][b][k][c], types^2 basis (widths[0] + quadrupole)
    std::vector<double> coef_angular;  // [a][b][k][c], types^2 basis widths[1]; empty: l_max 0
    // the largest moment of each element in the training data, 0 for an
    // element that never had one; empty: not known
    std::vector<double> range;
    // the sums of an atom: B [c][a] | Q [c][xx yy zz yz xz xy] | B^l [M][c][a]
    // at offset[l]
    int raw = 0;
    int offset[kMirapMaxL + 1] = {};
};

// The equivariant message layers of MIRAP-X. The features of an atom are blocks
// h^l (2l + 1, C), l = 0 .. l_max; a block of weights is (out, in) row-major.
// With n = h s / rms(h), rms^2 the mean over the degrees of the mean squares of
// the blocks (+ 1e-6), s the scales (l, C):
//   h^0 = x_i init_w + init_b_t (the others 0), x_i the first inputs columns of
//         the fitting net's input;
//   each layer: e = silu(f radial_w + radial_i_t(i) + radial_j_t(j)), f = chi f_k;
//     gains (l, 2C) = e gains_w + gains_b;
//     a = sigmoid(silu(e att_edge + n^0_i att_i + n^0_j att_j + att_b) att_w + att_wb),
//         one for each head, C / heads channels each;
//     o = gains [n_j | n_i] in the frame of the edge, y_m = o_m maps[m] for the
//         orders +m and -m <= orders, back in the frame of the box;
//     h += mix^l (sum_j a chi y) / sqrt(sum_j chi^2 + 1/4), + mix_b for l = 0;
//     h^l3 += w_p sum_ab G_abk n^l1_a n^l2_b, over the paths p (scales prod);
//     z = silu(n^0 ffn1_w + ffn1_b) (scales norm), h^0 += z ffn2_w + ffn2_b,
//         h^l += (n^l vec^l) sigmoid(z gate_w + gate_b)^l, l >= 1;
//   columns offset .. offset + C of the net's input: n^0 with the scales out.
struct MirapEquivariant {
    int channels = 0;  // 0: a model without these layers
    int l_max = 0, orders = 0;
    int basis = 0, hidden = 0, heads = 0, ffn = 0;
    double cutoff = 0.0;
    int inputs = 0, offset = 0;
    std::vector<double> init_w, init_b;  // init_b (types, C)
    struct Layer {
        std::vector<double> radial_w, radial_i, radial_j;  // the last two (types, hidden)
        std::vector<double> gains_w, gains_b;
        std::vector<double> att_edge, att_i, att_j, att_b, att_w, att_wb;
        std::vector<std::vector<double>> maps;      // of each order
        std::vector<std::vector<double>> mix, vec;  // of each degree, vec from 1 on
        std::vector<double> mix_b, pre, prod, norm, path_w;  // path_w (paths, C)
        std::vector<double> ffn1_w, ffn1_b, ffn2_w, ffn2_b, gate_w, gate_b;
    };
    std::vector<Layer> layers;
    std::vector<double> out;  // (l_max + 1, C)
    // the products: the degrees l1 l2 l3 of each path, and its nonzeros p, a, b, k
    std::vector<int> paths, gaunt_at;
    std::vector<double> gaunt;
};

struct MirapModel : MirapProgram {
    int types = 0;
    MirapSpin spin;
    MirapEquivariant equivariant;  // after the message layers, of which it has none
    std::vector<std::string> names;
    bool per_type_cutoff = false;
    double rc_radial = 0.0, rc_angular = 0.0;  // the largest cutoffs
    // (types, types) cutoffs of each pair, the means of the two species' values
    std::vector<double> rc_radial_pair, rc_angular_pair;
    int basis = 0;  // Chebyshev functions, radial and angular
    std::vector<double> coef_radial;   // [a][b][k][c], types^2 basis W_0
    std::vector<double> coef_angular;  // [a][b][k][c], types^2 basis W_1
    std::vector<double> q_mean, q_inv_std;  // (dim)

    std::vector<MirapMessage> messages;
    int net_inputs = 0;  // dim + the dims of the message layers, + C of the equivariant ones

    // The fitting net: weights [in][out] shared by the elements, the first
    // layer's bias and the output per element.
    int layers = 0;
    int neurons[kMirapMaxLayers] = {};
    std::vector<double> weights[kMirapMaxLayers];  // in out
    MirapPanels panels[kMirapMaxLayers];           // of the weights
    std::vector<double> biases[kMirapMaxLayers];   // layer 0: types out; others: out
    std::vector<double> w_out;                     // (types, last width)
    std::vector<double> e_ref;                     // (types)
    // The linear term of the readout, E_i += v_t . x_i on the net's input;
    // empty without one. (types, net_inputs).
    std::vector<double> linear;

    // Composition experts: K weight sets of the layers flagged, merged for a
    // composition into weights and biases by merge_mirap_experts.
    int experts = 0;
    bool expert_layer[kMirapMaxLayers] = {};
    std::vector<double> expert_weights[kMirapMaxLayers], expert_biases[kMirapMaxLayers];
    int gate_embedding = 0, gate_hidden = 0;
    std::vector<double> gate_emb, gate_w1, gate_b1, gate_w2, gate_b2;

    // ZBL per pair [a][b]: k_e Z_a Z_b, 1 / screening length, inner and outer
    // radius, a_1 b_1 .. a_4 b_4, on the angular pairs; empty without.
    std::vector<double> zbl;
    // ZBL takeover per pair [a][b]: r_in, r_out of the window below which the
    // radial functions of the pair see an effective distance; empty without.
    std::vector<double> takeover;

    // The largest cutoff of all the pairs the model reads.
    double cutoff() const;
};

// Reads a model file; throws mdapy::InvalidInput (or std::runtime_error for a
// file it cannot open) with the reason.
MirapModel read_mirap(const std::string& path);

// The model of the elements keep (model indices, in their new order): the
// pair tables, cutoffs and per-element parameters sliced, so that a model of
// many elements runs as one of the few a system has; its experts merged with
// equal amounts.
MirapModel select_mirap_types(const MirapModel& model, const std::vector<int>& keep);

// The model with its expert layers merged for the amounts of its elements
// (any scale), alpha = softmax(silu(c e w1 + b1) w2 + b2), c the fractions,
// and the weights alpha (empty without experts).
std::pair<MirapModel, std::vector<double>> merge_mirap_experts(const MirapModel& model,
                                                               const std::vector<double>& amount);

// Energies (n), forces (n x 3), virials (n x 9, may be null) of n atoms of
// species (model types) at positions (n x 3) in a box with lattice vectors as
// rows of matrix (3 x 3), with a full neighbor list in CSR form within
// model.cutoff(), as compute_nep takes it. The virial of each derivative of
// the energy of atom i by a neighbor vector goes to that neighbor; through one
// message layer, the part of the neighbors' features is shared as mirap's
// centroid virials. With more message layers the virials of the atoms add up
// to the virial, but are not shared that way. Without atomic, the virials of
// a model with message layers only add up, over all the atoms or over those of
// each brick of a system computed in parts, which takes three passes over the
// atoms less with one layer. reverse: the reverse of each pair, or null.
// moments (n x 3): the magnetic moments, which a model with spin features
// needs; fields (n x 3, may be null) gets minus the derivative of the energy
// by them. With centers, of a model without message layers and moments, the
// first centers atoms alone have energies, as in compute_nep, and the others
// the forces and virials of those.
void compute_mirap(const MirapModel& model, std::int64_t n, const std::int32_t* species,
                   const double* positions, const double* matrix, const std::int64_t* offsets,
                   const index_t* neighbors, const std::int8_t* shifts, double* energies,
                   double* forces, double* virials, const Control& control = {},
                   const std::int64_t* reverse = nullptr, const double* moments = nullptr,
                   double* fields = nullptr, std::int64_t centers = -1, bool atomic = true);

// The descriptors (n x net_inputs) of n atoms, the input of the fitting net:
// the scaled invariants of each atom, then the features of each message
// layer; the arguments as compute_mirap's.
void mirap_descriptors(const MirapModel& model, std::int64_t n, const std::int32_t* species,
                       const double* positions, const double* matrix, const std::int64_t* offsets,
                       const index_t* neighbors, const std::int8_t* shifts, double* descriptors,
                       const Control& control = {}, const double* moments = nullptr);

}  // namespace mdapy::calculators
