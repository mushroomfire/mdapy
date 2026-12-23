// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// MIRAP potentials on the processor, in double precision. Each atom gathers
// the derivatives t_p = dE / dr_p of the energy by the vector of each of its
// pairs p, and the forces come from them and those of the reverse pairs.
//
// The atoms go through in blocks of kMirapLanes, atoms 8 k .. 8 k + 7, with
// the kernels of mirap_blocks.h: the readouts and nets of a block in lanes, the
// pairs of each atom in columns. Without message layers a block is computed
// from its pairs to its derivatives at once, from the work space of its thread.
// Message layers need the features of the neighbors, so there each stage runs
// over all the atoms, and the inputs of the net and what the layers need again
// on the way back are kept for all of them.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "calculators/many_body.h"
#include "calculators/mirap.h"
#include "calculators/mirap_blocks.h"
#include "neighbor/frame.h"

namespace mdapy::calculators {

namespace {

constexpr int V = kMirapLanes;
constexpr double kPi = 3.14159265358979323846;
constexpr double kSqrt2 = 1.41421356237309504880;

// The ZBL takeover: below r_out of the window of the pair its radial
// functions see r_eff = r_out - w q(t), q = t - t^3 + t^4 / 2,
// t = min((r_out - r) / w, 1), w = (r_out - r_in) / 2; dq = dr_eff / dr. window:
// r_in, r_out. r_eff is never below r.
double effective(const double* window, double r, double& dq) {
    dq = 1.0;
    const double high = window[1];
    if (r >= high) {
        return r;
    }
    const double w = 0.5 * (high - window[0]), t = (high - r) / w;
    if (t >= 1.0) {
        dq = 0.0;
        return high - 0.5 * w;
    }
    const double t2 = t * t;
    dq = 1.0 - t2 * (3.0 - 2.0 * t);
    return high - w * (t - t2 * (t - 0.5 * t2));
}

// The upper triangle of the products of w vectors of size components, x [c]
// apart by stride and their components by step: features g x_c . x_c' and,
// backwards, from their derivatives f those of the vectors, added to xb.
double* products_forward(const double* x, int w, int size, int stride, int step, double* out) {
    for (int c = 0; c < w; ++c) {
        for (int d = c; d < w; ++d) {
            double s = 0.0;
            for (int k = 0; k < size; ++k) {
                s += x[c * stride + k * step] * x[d * stride + k * step];
            }
            *out++ = c == d ? s : kSqrt2 * s;
        }
    }
    return out;
}

const double* products_backward(const double* x, int w, int size, int stride, int step,
                                const double* f, double* xb) {
    for (int c = 0; c < w; ++c) {
        for (int d = c; d < w; ++d) {
            const double g = (c == d ? 1.0 : kSqrt2) * *f++;
            for (int k = 0; k < size; ++k) {
                xb[c * stride + k * step] += g * x[d * stride + k * step];
                xb[d * stride + k * step] += g * x[c * stride + k * step];
            }
        }
    }
    return f;
}

// The products m^a m^b: xx yy zz yz xz xy.
void squares(const double* m, double* q) {
    q[0] = m[0] * m[0];
    q[1] = m[1] * m[1];
    q[2] = m[2] * m[2];
    q[3] = m[1] * m[2];
    q[4] = m[0] * m[2];
    q[5] = m[0] * m[1];
}

// The vector Q v of a symmetric matrix Q as squares() orders it.
void symmetric_times(const double* q, const double* v, double* out) {
    out[0] = q[0] * v[0] + q[5] * v[1] + q[4] * v[2];
    out[1] = q[5] * v[0] + q[1] * v[1] + q[3] * v[2];
    out[2] = q[4] * v[0] + q[3] * v[1] + q[2] * v[2];
}

// b^l [M][c] = sum_a m^a B^l [M][c][a] of the normalized sums x of degree l.
void along_moment(const double* x, int size, const double* m, double* b) {
    for (int k = 0; k < size; ++k) {
        b[k] = x[3 * k] * m[0] + x[3 * k + 1] * m[1] + x[3 * k + 2] * m[2];
    }
}

// The spin features of an atom of moment m (see MirapSpin) from its normalized
// sums x and geometric moments a (of the readout p); b: work space.
void spin_forward(const MirapSpin& s, const MirapProgram& p, const double* m, const double* x,
                  const double* a, double* b, double* out) {
    const double m2 = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
    *out++ = m2;
    *out++ = m2 * m2;
    const int w0 = s.widths[0];
    along_moment(x, w0, m, out);
    out = products_forward(x, w0, 3, 3, 1, out + w0);
    const double* q = x + 3 * w0;
    for (int c = 0; c < s.quadrupole; ++c) {
        const double* qc = q + 6 * c;
        double v[3];
        symmetric_times(qc, m, v);
        out[c] = qc[0] + qc[1] + qc[2];
        out[s.quadrupole + c] = m[0] * v[0] + m[1] * v[1] + m[2] * v[2];
    }
    out += 2 * s.quadrupole;
    for (int l = 1; l <= s.l_max; ++l) {
        const int w = s.widths[l], orders = 2 * l + 1, wa = p.widths[l];
        const double* xl = x + s.offset[l];
        const double* al = a + p.angular_offset[l];
        along_moment(xl, orders * w, m, b);
        for (int c = 0; c < w; ++c) {
            for (int d = c; d < w; ++d) {
                double sum = 0.0;
                for (int k = 0; k < orders; ++k) {
                    const double *u = xl + 3 * (k * w + c), *v = xl + 3 * (k * w + d);
                    sum += u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
                }
                *out++ = c == d ? sum : kSqrt2 * sum;
            }
        }
        out = products_forward(b, w, orders, 1, w, out);
        for (int c = 0; c < w; ++c) {
            for (int d = 0; d < s.geometric[l]; ++d) {
                double sum = 0.0;
                for (int k = 0; k < orders; ++k) {
                    sum += b[k * w + c] * al[k * wa + d];
                }
                *out++ = sum;
            }
        }
    }
}

// The spin features backwards: from f = dE / d features, dE / dx into xb (set),
// dE / da added to ab, and the part of dE / dm through the atom's own moment
// into mb (set); b, bb: work space.
void spin_backward(const MirapSpin& s, const MirapProgram& p, const double* m, const double* x,
                   const double* a, const double* f, double* b, double* bb, double* xb, double* ab,
                   double* mb) {
    std::fill(xb, xb + s.raw, 0.0);
    const double m2 = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
    const double own = 2.0 * f[0] + 4.0 * m2 * f[1];
    for (int d = 0; d < 3; ++d) {
        mb[d] = own * m[d];
    }
    f += 2;
    const int w0 = s.widths[0];
    for (int c = 0; c < w0; ++c) {
        for (int d = 0; d < 3; ++d) {
            mb[d] += f[c] * x[3 * c + d];
            xb[3 * c + d] += f[c] * m[d];
        }
    }
    f = products_backward(x, w0, 3, 3, 1, f + w0, xb);
    double mm[6];
    squares(m, mm);
    for (int c = 0; c < s.quadrupole; ++c) {
        const double* qc = x + 3 * w0 + 6 * c;
        double* qb = xb + 3 * w0 + 6 * c;
        const double trace = f[c], along = f[s.quadrupole + c];
        double v[3];
        symmetric_times(qc, m, v);
        for (int d = 0; d < 3; ++d) {
            mb[d] += 2.0 * along * v[d];
            qb[d] += trace + along * mm[d];
            qb[3 + d] += 2.0 * along * mm[3 + d];
        }
    }
    f += 2 * s.quadrupole;
    for (int l = 1; l <= s.l_max; ++l) {
        const int w = s.widths[l], orders = 2 * l + 1, wa = p.widths[l];
        const double* xl = x + s.offset[l];
        double* xlb = xb + s.offset[l];
        const double* al = a + p.angular_offset[l];
        double* alb = ab + p.angular_offset[l];
        along_moment(xl, orders * w, m, b);
        std::fill(bb, bb + orders * w, 0.0);
        for (int c = 0; c < w; ++c) {
            for (int d = c; d < w; ++d) {
                const double g = (c == d ? 1.0 : kSqrt2) * *f++;
                for (int k = 0; k < orders; ++k) {
                    const int u = 3 * (k * w + c), v = 3 * (k * w + d);
                    for (int e = 0; e < 3; ++e) {
                        xlb[u + e] += g * xl[v + e];
                        xlb[v + e] += g * xl[u + e];
                    }
                }
            }
        }
        f = products_backward(b, w, orders, 1, w, f, bb);
        for (int c = 0; c < w; ++c) {
            for (int d = 0; d < s.geometric[l]; ++d) {
                const double g = *f++;
                for (int k = 0; k < orders; ++k) {
                    bb[k * w + c] += g * al[k * wa + d];
                    alb[k * wa + d] += g * b[k * w + c];
                }
            }
        }
        for (int k = 0; k < orders * w; ++k) {
            for (int e = 0; e < 3; ++e) {
                xlb[3 * k + e] += bb[k] * m[e];
                mb[e] += bb[k] * xl[3 * k + e];
            }
        }
    }
}

// The pairs of one atom and their terms, in columns. Those within the angular
// cutoff come first, then those within the radial one alone, each part by the
// element of the neighbor.
struct Pairs {
    int count = 0;    // of the pairs
    int angular = 0;  // the first of them, within the angular cutoff
    int stride = 0;
    std::vector<std::int64_t> index;  // of each in the neighbor list
    std::vector<MirapGroup> groups;   // of all the pairs
    std::vector<MirapGroup> angular_groups;  // the first of them, of the angular ones
    Columns r, unit;       // distance; unit vector, 3 rows
    Columns seen, dseen;   // the distance the radial functions see, and its derivative by r
    Columns cutoff;        // of each pair: the radial one, the angular one, a spare
    MirapRadial radial, near;  // the functions at the first two cutoffs
    Columns amp, damp;         // of the angular channels
    Columns y, dy;             // harmonics and gradients
    // of the magnetic moments: the neighbor's moment m, 3 rows, and its
    // products xx yy zz yz xz xy, 6 rows; amplitudes of both lists
    Columns moment, square;
    MirapRadial spin;
    Columns spin_amp, spin_damp, spin_near, spin_dnear;
    // work space
    Columns work, along, gradient;
    std::vector<double> found;  // vector and length, per pair of the list
    std::vector<int> kind, starts;
};

// The readout of a block, in lanes.
struct Readout {
    std::vector<double> a0, x, z, inter, out, zb, ib, xb;
    void prepare(const MirapProgram& p) {
        a0.resize(lanes(p.widths[0]));
        x.resize(lanes(p.angular_size));
        z.resize(lanes(p.z_size));
        inter.resize(lanes(p.inter_size));
        out.resize(lanes(p.dim));
        zb.resize(z.size());
        ib.resize(inter.size());
        xb.resize(x.size());
    }
};

// The work space of one thread.
struct Work {
    Pairs pairs[V];
    Readout local;
    std::vector<Readout> messages;
    double s0[V], sa[V];         // the normalizers of the moments
    std::vector<double> spin_x;  // the normalized sums of the magnetic moments, [V][raw]
    std::vector<double> input, bar;  // of the net, in lanes
    std::vector<double> act[kMirapMaxLayers], slope[kMirapMaxLayers], g, back;  // in lanes
    std::vector<double> hbar;  // in lanes
    // of one atom: its radial and angular moments or the derivatives by them,
    // those by the sums of the magnetic moments, parts of spin_forward and
    // spin_backward, and dE / d feature of one pair
    std::vector<double> a0, a, ab, sxb, sb, sbb, eb;

    explicit Work(const MirapModel& m) : messages(m.messages.size()) {
        const auto size = [](int count) { return static_cast<std::size_t>(count); };
        local.prepare(m);
        int widest = m.net_inputs, angular = m.angular_size, features = 0;
        for (int n = 0; n < m.layers; ++n) {
            act[n].resize(lanes(m.neurons[n]));
            slope[n].resize(act[n].size());
            widest = std::max(widest, m.neurons[n]);
        }
        for (std::size_t k = 0; k < messages.size(); ++k) {
            const MirapMessage& s = m.messages[k];
            messages[k].prepare(s.readout);
            angular = std::max(angular, s.readout.angular_size);
            features = std::max(features, s.features);
            widest = std::max({widest, s.features, s.hidden});
        }
        input.resize(lanes(m.net_inputs));
        bar.resize(input.size());
        g.resize(lanes(widest));
        back.resize(g.size());
        hbar.resize(lanes(features));
        a0.resize(size(m.widths[0]));
        a.resize(size(angular));
        ab.resize(size(angular));
        eb.resize(size(features));
        const MirapSpin& s = m.spin;
        if (s.features) {
            int largest = 1;
            for (int l = 1; l <= s.l_max; ++l) {
                largest = std::max(largest, (2 * l + 1) * s.widths[l]);
            }
            spin_x.resize(size(V * s.raw));
            sxb.resize(size(s.raw));
            sb.resize(size(largest));
            sbb.resize(size(largest));
        }
    }
};

class Mirap {
public:
    Mirap(const MirapModel& m, std::int64_t n, const std::int32_t* species, const double* positions,
          const double* matrix, const std::int64_t* offsets, const index_t* neighbors,
          const std::int8_t* shifts, const double* moments)
        : m_(m), n_(n), species_(species), positions_(positions), matrix_(matrix),
          offsets_(offsets), neighbors_(neighbors), shifts_(shifts), moments_(moments) {
        if (m.messages.empty()) {
            return;
        }
        const auto blocks = static_cast<std::size_t>((n + V - 1) / V);
        input_.resize(blocks * lanes(m.net_inputs));
        bar_.resize(input_.size());
        for (const MirapMessage& s : m.messages) {
            Layer layer;
            layer.slope.resize(blocks * lanes(s.hidden));
            layer.h.resize(static_cast<std::size_t>(n) * s.features);
            layer.moments.resize(blocks * lanes(s.raw + 1));
            layer.bar.resize(static_cast<std::size_t>(n) * s.raw);
            layers_.push_back(std::move(layer));
        }
    }

    // Calls body(first, work) for the first atom of each block.
    template <class Body>
    void each(const Control& control, Body&& body) {
        // whole blocks, cut by the number of the atom, whatever the threads
        const std::int64_t grain = (default_grain(n_) + V - 1) / V * V;
        parallel_for(
            n_, grain,
            [&](std::int64_t begin, std::int64_t end) {
                std::unique_ptr<Work> work = take();
                for (std::int64_t first = begin; first < end; first += V) {
                    body(first, *work);
                }
                const std::lock_guard<std::mutex> guard(lock_);
                spare_.push_back(std::move(work));
            },
            control);
    }

    // The atoms of the block of the atom first.
    int count(std::int64_t first) const {
        return static_cast<int>(std::min<std::int64_t>(V, n_ - first));
    }

    // The inputs of the net of a block and the derivatives of the energy by
    // them: kept for all the atoms with message layers.
    double* input(std::int64_t first, Work& w) {
        return m_.messages.empty() ? w.input.data() : of_block(input_, first, m_.net_inputs);
    }
    double* bar(std::int64_t first, Work& w) {
        return m_.messages.empty() ? w.bar.data() : of_block(bar_, first, m_.net_inputs);
    }

    // The terms of the pairs of the block, its normalized moments, and the mixed
    // moments and coupled components of its readout.
    void moments(std::int64_t first, Work& w) const {
        const int atoms = count(first);
        for (int b = 0; b < atoms; ++b) {
            atom_moments(first + b, b, w);
        }
        for (int b = atoms; b < V; ++b) {
            clear(w.local, b);
            w.s0[b] = w.sa[b] = 0.5;
        }
        mirap_mix(m_, w.local.x.data(), w.local.z.data(), w.local.inter.data());
    }

    // The scaled descriptors of the block, the first dim of the net's inputs.
    void descriptor(std::int64_t first, Work& w) {
        const MirapModel& m = m_;
        Readout& q = w.local;
        mirap_features(m, q.a0.data(), q.z.data(), q.inter.data(), q.out.data());
        if (m.f_s0 >= 0) {
            std::copy(w.s0, w.s0 + V, q.out.data() + lanes(m.f_s0));
            std::copy(w.sa, w.sa + V, q.out.data() + lanes(m.f_sa));
        }
        if (m.spin.features) {
            std::vector<double>& out = w.back;  // of one atom
            for (int b = 0; b < count(first); ++b) {
                from_lanes(q.x.data() + b, m.angular_size, w.a.data());
                spin_forward(m.spin, m, moments_ + 3 * (first + b), &w.spin_x[spin_at(b)],
                             w.a.data(), w.sb.data(), out.data());
                to_lanes(out.data(), m.spin.features, q.out.data() + lanes(m.spin.first) + b);
            }
        }
        scale(q.out.data(), m.q_mean.data(), m.q_inv_std.data(), m.dim, input(first, w));
    }

    // The derivatives of the energy by the vectors of the pairs of the block
    // through its descriptors, added to t (3 per pair), after moments(): from bar
    // = dE / d input. With magnetic moments and own not null, the derivatives by
    // the moment of the neighbor of each pair added to tm (3 per pair) and those
    // by the moment of each atom into own (3 per atom).
    void descriptor_backward(std::int64_t first, const double* bar, Work& w, double* t,
                             double* tm = nullptr, double* own = nullptr) const {
        const MirapModel& m = m_;
        Readout& q = w.local;
        for (int f = 0; f < m.dim; ++f) {
            const double c = m.q_inv_std[static_cast<std::size_t>(f)];
            for (std::size_t k = lanes(f); k < lanes(f + 1); ++k) {
                q.out[k] = bar[k] * c;
            }
        }
        mirap_features_backward(m, q.z.data(), q.inter.data(), q.out.data(), q.zb.data(),
                                q.ib.data(), q.xb.data());
        for (int b = 0; b < count(first); ++b) {
            atom_backward(first + b, b, w, t, tm, own);
        }
    }

    // ZBL on the angular pairs of the block within the outer radius of the
    // pair, after moments(): half the pair energy added to each atom, the
    // derivatives added to t.
    void repulsion(std::int64_t first, const Work& w, double* energies, double* t) const {
        const MirapModel& m = m_;
        if (m.zbl.empty()) {
            return;
        }
        for (int b = 0; b < count(first); ++b) {
            const Pairs& pairs = w.pairs[b];
            for (const MirapGroup& group : pairs.angular_groups) {
                const double* z = &m.zbl[12 * pair_of(species_[first + b], group.element)];
                const double zz = z[0], inverse_length = z[1], inner = z[2], outer = z[3];
                for (int p = group.begin; p < group.end; ++p) {
                    const double r = pairs.r[0][p];
                    if (r >= outer) {
                        continue;
                    }
                    double phi = 0.0, dphi = 0.0;
                    for (int k = 0; k < 4; ++k) {
                        const double c = z[5 + 2 * k];
                        const double ex = z[4 + 2 * k] * std::exp(-c * r * inverse_length);
                        phi += ex;
                        dphi -= c * ex;
                    }
                    dphi *= inverse_length;
                    const double width = 1.0 / (outer - inner);
                    const double u = std::clamp((r - inner) * width, 0.0, 1.0);
                    const double fc = 0.5 * std::cos(kPi * u) + 0.5;
                    const double dfc = -0.5 * kPi * std::sin(kPi * u) * width;
                    energies[first + b] += 0.5 * zz * phi * fc / r;
                    const double s = 0.5 * zz * (dphi * fc + phi * dfc - phi * fc / r) / r;
                    for (int a = 0; a < 3; ++a) {
                        t[3 * pairs.index[static_cast<std::size_t>(p)] + a] += s * pairs.unit[a][p];
                    }
                }
            }
        }
    }

    // The fitting net of the block: its energies added, and dE / d input.
    void fit(std::int64_t first, Work& w, double* energies) {
        const MirapModel& m = m_;
        const int atoms = count(first), last = m.layers - 1, width = m.neurons[last];
        const double* x = input(first, w);
        const double* source = x;
        for (int n = 0; n < m.layers; ++n) {
            double* z = w.act[n].data();
            for (int o = 0; o < m.neurons[n]; ++o) {
                for (int b = 0; b < V; ++b) {
                    // the first layer has a bias for each element
                    const int ti = n == 0 && b < atoms ? species_[first + b] : 0;
                    *z++ = m.biases[n][static_cast<std::size_t>(ti * m.neurons[n] + o)];
                }
            }
            z = w.act[n].data();
            mirap_forward(m.panels[n], source, z);
            mirap_silu(z, w.slope[n].data(), w.act[n].size());
            source = z;
        }
        double sum[V] = {};
        for (int o = 0; o < width; ++o) {
            for (int b = 0; b < V; ++b) {
                const int ti = b < atoms ? species_[first + b] : 0;
                const double c = m.w_out[static_cast<std::size_t>(ti * width + o)];
                const std::size_t k = lanes(o) + static_cast<std::size_t>(b);
                sum[b] += w.act[last][k] * c;
                w.g[k] = c * w.slope[last][k];
            }
        }
        double* xbar = bar(first, w);
        for (int n = last; n > 0; --n) {
            const std::size_t size = lanes(m.neurons[n - 1]);
            std::fill_n(w.back.begin(), size, 0.0);
            mirap_backward(m.panels[n], w.g.data(), w.back.data());
            for (std::size_t k = 0; k < size; ++k) {
                w.g[k] = w.back[k] * w.slope[n - 1][k];
            }
        }
        std::fill_n(xbar, lanes(m.net_inputs), 0.0);
        mirap_backward(m.panels[0], w.g.data(), xbar);
        for (int b = 0; b < atoms; ++b) {
            const auto ti = static_cast<std::size_t>(species_[first + b]);
            if (!m.linear.empty()) {
                const double* v = &m.linear[ti * m.net_inputs];
                for (int q = 0; q < m.net_inputs; ++q) {
                    sum[b] += v[q] * x[lanes(q) + static_cast<std::size_t>(b)];
                    xbar[lanes(q) + static_cast<std::size_t>(b)] += v[q];
                }
            }
            energies[first + b] += m.e_ref[ti] + sum[b];
        }
    }

    // Message layer k: the features h of the atoms of the block from their
    // inputs.
    void message_features(std::size_t k, std::int64_t first, Work& w) {
        const MirapMessage& s = m_.messages[k];
        const int atoms = count(first), n1 = s.hidden > 0 ? s.hidden : s.features;
        double *z = w.g.data(), *bias = z;
        for (int o = 0; o < n1; ++o) {
            for (int b = 0; b < V; ++b) {
                const int tj = b < atoms ? species_[first + b] : 0;
                *bias++ = s.b1[static_cast<std::size_t>(tj * n1 + o)];
            }
        }
        mirap_forward(s.panels1, input(first, w), z);
        if (s.hidden > 0) {
            mirap_silu(z, of_block(layers_[k].slope, first, s.hidden), lanes(s.hidden));
            std::fill_n(w.back.begin(), lanes(s.features), 0.0);
            mirap_forward(s.panels2, z, w.back.data());
            z = w.back.data();
        }
        for (int b = 0; b < atoms; ++b) {
            from_lanes(z + b, s.features,
                       &layers_[k].h[static_cast<std::size_t>(first + b) * s.features]);
        }
    }

    // Message layer k: the moments of the atoms of the block and their scaled
    // readout into their inputs. Kept: the normalized moments [A_0 | degrees l
    // >= 1] and the inverse of their normalizer.
    void message_forward(std::size_t k, std::int64_t first, Work& w) {
        const MirapMessage& s = m_.messages[k];
        const MirapProgram& p = s.readout;
        const int w0 = p.widths[0], atoms = count(first);
        double* kept = of_block(layers_[k].moments, first, s.raw + 1);
        std::fill_n(kept, lanes(s.raw + 1), 0.0);
        for (int b = 0; b < atoms; ++b) {
            Pairs& pairs = w.pairs[0];
            message_pairs(k, first + b, false, pairs);
            const int n = pairs.count;
            const double* chi = pairs.radial.chi[0];
            const double scale = 1.0 / std::sqrt(sum_of(chi, chi, n) + 0.25);
            const auto at = [&](int row) -> double& {
                return kept[lanes(row) + static_cast<std::size_t>(b)];
            };
            for (int c = 0; c < w0; ++c) {
                at(c) = scale * sum_of(pairs.amp[c], n);
            }
            angular_moments(p, pairs, n, pairs.amp, w.a.data());
            for (int q = 0; q < p.angular_size; ++q) {
                at(w0 + q) = scale * w.a[static_cast<std::size_t>(q)];
            }
            at(s.raw) = scale;
        }
        Readout& q = w.messages[k];
        mirap_mix(p, kept + lanes(w0), q.z.data(), q.inter.data());
        mirap_features(p, kept, q.z.data(), q.inter.data(), q.out.data());
        scale(q.out.data(), s.mean.data(), s.inv_std.data(), p.dim,
              input(first, w) + lanes(s.offset));
    }

    // Message layer k backwards, the atoms of the block: dE / d raw moments
    // from dE / dm of their inputs, and the derivatives of their pairs (the
    // features of the neighbors held) added to t.
    void message_backward(std::size_t k, std::int64_t first, Work& w, double* t) {
        const MirapMessage& s = m_.messages[k];
        const MirapProgram& p = s.readout;
        const int w0 = p.widths[0];
        const double* kept = of_block(layers_[k].moments, first, s.raw + 1);
        Readout& q = w.messages[k];
        mirap_mix(p, kept + lanes(w0), q.z.data(), q.inter.data());
        const double* qbar = bar(first, w) + lanes(s.offset);
        for (int f = 0; f < p.dim; ++f) {
            const double c = s.inv_std[static_cast<std::size_t>(f)];
            for (std::size_t e = lanes(f); e < lanes(f + 1); ++e) {
                q.out[e] = qbar[e] * c;
            }
        }
        mirap_features_backward(p, q.z.data(), q.inter.data(), q.out.data(), q.zb.data(),
                                q.ib.data(), q.xb.data());
        for (int b = 0; b < count(first); ++b) {
            const auto lane = static_cast<std::size_t>(b);
            const double scale = kept[lanes(s.raw) + lane];
            double* raw = &layers_[k].bar[static_cast<std::size_t>(first + b) * s.raw];
            double total = 0.0;
            for (int c = 0; c < s.raw; ++c) {
                const double d = c >= w0          ? q.xb[lanes(c - w0) + lane]
                                 : c < p.scalars ? q.out[lanes(c) + lane]
                                                 : 0.0;
                total += d * kept[lanes(c) + lane];
                raw[c] = d * scale;
            }
            Pairs& pairs = w.pairs[0];
            message_pairs(k, first + b, false, pairs);
            const int n = pairs.count;
            start_backward(pairs, -total * scale * scale, pairs.radial, n);
            double* along = pairs.along[0];
            for (int c = 0; c < w0; ++c) {
                const double* d = pairs.damp[c];
                for (int e = 0; e < n; ++e) along[e] += raw[c] * d[e];
            }
            angular_backward(p, pairs, n, raw + w0);
            add_derivatives(pairs, n, t);
        }
    }

    // Message layer k: dE / dh of the atoms j of the block, the sums of
    // dE_i / dh_j over the atoms i whose moments they enter, into hbar
    // (features, in lanes); with directions, also g^a_j = sum_i (x_i - x_j)^a
    // dE_i / dh_j into directions (3 features, in lanes).
    void message_feature_bar(std::size_t k, std::int64_t first, Work& w, double* hbar,
                             double* directions) const {
        const MirapMessage& s = m_.messages[k];
        const MirapProgram& p = s.readout;
        const int w0 = p.widths[0];
        std::fill_n(hbar, lanes(s.features), 0.0);
        if (directions != nullptr) {
            std::fill_n(directions, lanes(3 * s.features), 0.0);
        }
        std::vector<double>& eb = w.eb;
        for (int b = 0; b < count(first); ++b) {
            Pairs& pairs = w.pairs[0];
            message_pairs(k, first + b, true, pairs);
            for (int e = 0; e < pairs.count; ++e) {
                const std::int64_t i = neighbors_[pairs.index[static_cast<std::size_t>(e)]];
                const double* raw = &layers_[k].bar[static_cast<std::size_t>(i) * s.raw];
                std::fill(eb.begin(), eb.end(), 0.0);
                std::copy(raw, raw + w0, eb.begin());
                for (int l = 1; l <= p.l_max; ++l) {
                    const int wl = p.widths[l];
                    for (int mm = 0; mm < 2 * l + 1; ++mm) {
                        // the harmonics of r_ij = -r_ji
                        const double y = pairs.y[l * l + mm][e], yv = l % 2 == 0 ? y : -y;
                        const double* row = raw + w0 + p.angular_offset[l] + mm * wl;
                        for (int c = 0; c < wl; ++c) {
                            eb[static_cast<std::size_t>(c)] += yv * row[c];
                        }
                    }
                }
                for (int c = 0; c < s.channels; ++c) {
                    const double value = eb[static_cast<std::size_t>(c)] * pairs.amp[c][e];
                    const std::size_t at = lanes(c) + static_cast<std::size_t>(b);
                    hbar[at] += value;
                    for (int a = 0; a < 3 && directions != nullptr; ++a) {
                        directions[lanes(a * s.features) + at] +=
                            pairs.unit[a][e] * pairs.r[0][e] * value;
                    }
                }
            }
        }
    }

    // The feature net of message layer k backwards for the block: from hbar =
    // dE / dh, dE / d input added to the first columns of xbar.
    void feature_net_backward(std::size_t k, std::int64_t first, const double* hbar, Work& w,
                              double* xbar) {
        const MirapMessage& s = m_.messages[k];
        if (s.hidden == 0) {
            mirap_backward(s.panels1, hbar, xbar);
            return;
        }
        const double* slope = of_block(layers_[k].slope, first, s.hidden);
        std::fill_n(w.g.begin(), lanes(s.hidden), 0.0);
        mirap_backward(s.panels2, hbar, w.g.data());
        for (std::size_t e = 0; e < lanes(s.hidden); ++e) {
            w.g[e] *= slope[e];
        }
        mirap_backward(s.panels1, w.g.data(), xbar);
    }

private:
    struct Layer {
        // slope [hidden] and moments [raw + 1] of each block, in lanes; h
        // [features] and bar = dE / d raw moments [raw] of each atom, which its
        // neighbors read
        std::vector<double> slope, moments, h, bar;
    };

    std::size_t pair_of(int a, int b) const { return static_cast<std::size_t>(a * m_.types + b); }
    std::size_t spin_at(int b) const { return static_cast<std::size_t>(b * m_.spin.raw); }

    // The values, count per atom in lanes, of the block of the atom first.
    static double* of_block(std::vector<double>& values, std::int64_t first, int count) {
        return values.data() + static_cast<std::size_t>(first) * static_cast<std::size_t>(count);
    }
    static void from_lanes(const double* lane, int count, double* out) {
        for (int q = 0; q < count; ++q) out[q] = lane[lanes(q)];
    }
    static void to_lanes(const double* values, int count, double* lane) {
        for (int q = 0; q < count; ++q) lane[lanes(q)] = values[q];
    }
    static void scale(const double* out, const double* mean, const double* inv_std, int dim,
                      double* q) {
        for (int f = 0; f < dim; ++f) {
            for (std::size_t k = lanes(f); k < lanes(f + 1); ++k) {
                q[k] = (out[k] - mean[f]) * inv_std[f];
            }
        }
    }
    // Zeros for the moments of a lane without an atom.
    static void clear(Readout& q, int b) {
        for (std::size_t k = static_cast<std::size_t>(b); k < q.a0.size(); k += V) q.a0[k] = 0.0;
        for (std::size_t k = static_cast<std::size_t>(b); k < q.x.size(); k += V) q.x[k] = 0.0;
    }

    // A work space no other thread holds.
    std::unique_ptr<Work> take() {
        {
            const std::lock_guard<std::mutex> guard(lock_);
            if (!spare_.empty()) {
                std::unique_ptr<Work> work = std::move(spare_.back());
                spare_.pop_back();
                return work;
            }
        }
        return std::make_unique<Work>(m_);
    }

    // The pairs of atom i that kind(element of the neighbor, r) puts into the
    // first part (0) or the second (1), and not those beyond (2).
    template <class Kind>
    void load(std::int64_t i, Kind&& kind, Pairs& pairs) const {
        const std::int64_t begin = offsets_[i];
        const auto size = static_cast<int>(offsets_[i + 1] - begin);
        const int t = m_.types;
        pairs.found.resize(4 * static_cast<std::size_t>(size));
        pairs.kind.resize(static_cast<std::size_t>(size));
        pairs.starts.assign(2 * static_cast<std::size_t>(t) + 1, 0);
        for (int e = 0; e < size; ++e) {
            const std::int64_t p = begin + e;
            double* v = &pairs.found[4 * static_cast<std::size_t>(e)];
            v[3] = std::sqrt(neighbor::pair_vector(
                positions_ + 3 * i, positions_ + 3 * static_cast<std::int64_t>(neighbors_[p]),
                shifts_ + 3 * p, matrix_, v));
            const int tj = species_[neighbors_[p]], part = kind(tj, v[3]);
            const int at = part < 2 ? part * t + tj : -1;
            pairs.kind[static_cast<std::size_t>(e)] = at;
            if (at >= 0) ++pairs.starts[static_cast<std::size_t>(at) + 1];
        }
        pairs.groups.clear();
        pairs.angular_groups.clear();
        for (int k = 0; k < 2 * t; ++k) {
            int& end = pairs.starts[static_cast<std::size_t>(k) + 1];
            const int start = pairs.starts[static_cast<std::size_t>(k)];
            end += start;
            if (end > start) {
                pairs.groups.push_back({k % t, start, end});
                if (k < t) pairs.angular_groups.push_back(pairs.groups.back());
            }
        }
        pairs.angular = pairs.starts[static_cast<std::size_t>(t)];
        const int n = pairs.count = pairs.starts.back();
        const int stride = pairs.stride = (n + V - 1) / V * V;
        pairs.index.resize(static_cast<std::size_t>(n));
        pairs.r.resize(1, stride);
        pairs.unit.resize(3, stride);
        for (int e = 0; e < size; ++e) {
            const int at = pairs.kind[static_cast<std::size_t>(e)];
            if (at < 0) continue;
            const int p = pairs.starts[static_cast<std::size_t>(at)]++;
            const double* v = &pairs.found[4 * static_cast<std::size_t>(e)];
            pairs.index[static_cast<std::size_t>(p)] = begin + e;
            pairs.r[0][p] = v[3];
            for (int a = 0; a < 3; ++a) pairs.unit[a][p] = v[a];
        }
        const double* r = pairs.r[0];
        for (int a = 0; a < 3; ++a) {
            double* u = pairs.unit[a];
            for (int p = 0; p < n; ++p) u[p] /= r[p];
        }
        pairs.cutoff.resize(3, stride);
        // the distance the radial functions see
        if (!m_.takeover.empty()) {
            pairs.seen.resize(1, stride);
            pairs.dseen.resize(1, stride);
            for (const MirapGroup& group : pairs.groups) {
                const double* window = &m_.takeover[2 * pair_of(species_[i], group.element)];
                for (int p = group.begin; p < group.end; ++p) {
                    pairs.seen[0][p] = effective(window, r[p], pairs.dseen[0][p]);
                }
            }
        }
    }

    // The radial functions of the first n pairs at the cutoffs in the row.
    void radial(Pairs& pairs, int row, int n, int basis, MirapRadial& out) const {
        const bool taken = !m_.takeover.empty();
        out.compute(taken ? pairs.seen[0] : pairs.r[0], pairs.cutoff[row], n, pairs.stride, basis);
        if (taken) out.chain(pairs.dseen[0], n, basis);
    }

    // The amplitudes of the first n pairs, in the groups given, of atom i from a
    // table [centre][neighbor][k][c].
    void amplitudes(const std::vector<double>& table, std::int64_t i, int channels,
                    const MirapRadial& functions, const std::vector<MirapGroup>& groups, int n,
                    int stride, Columns& amp, Columns& damp) const {
        const std::ptrdiff_t step = static_cast<std::ptrdiff_t>(m_.basis) * channels;
        mirap_amplitudes(functions, table.data() + step * m_.types * species_[i], step, m_.basis,
                         channels, groups, n, stride, amp, damp);
    }

    // X [l, m][c] = sum over the first n pairs of Y_lm amp[c].
    static void angular_moments(const MirapProgram& p, const Pairs& pairs, int n,
                                const Columns& amp, double* x) {
        for (int l = 1; l <= p.l_max; ++l) {
            const int wl = p.widths[l];
            for (int mm = 0; mm < 2 * l + 1; ++mm) {
                double* row = x + p.angular_offset[l] + mm * wl;
                for (int c = 0; c < wl; ++c) {
                    row[c] = sum_of(pairs.y[l * l + mm], amp[c], n);
                }
            }
        }
    }

    // Starts the derivatives of the pairs: along r, that of w sum chi^2 / 2 over
    // the first n pairs, and no gradient by the direction.
    static void start_backward(Pairs& pairs, double w, const MirapRadial& functions, int n) {
        pairs.along.resize(1, pairs.stride);
        pairs.gradient.resize(3, pairs.stride);
        pairs.work.resize(10, pairs.stride);
        double* along = pairs.along[0];
        const double *chi = functions.chi[0], *slope = functions.slope[0];
        for (int e = 0; e < n; ++e) along[e] = w * chi[e] * slope[e];
        for (int a = 0; a < 3; ++a) std::fill_n(pairs.gradient[a], pairs.count, 0.0);
    }

    // out[e] = sum over c of x[c] rows[c][e], c < count, e < n.
    static void weighted(const Columns& rows, const double* x, int count, int n, double* out) {
        std::fill_n(out, n, 0.0);
        int c = 0;
        for (; c + 2 <= count; c += 2) {
            const double *a = rows[c], *b = rows[c + 1];
            const double xa = x[c], xb = x[c + 1];
            for (int e = 0; e < n; ++e) out[e] = out[e] + xa * a[e] + xb * b[e];
        }
        if (c < count) {
            const double* a = rows[c];
            for (int e = 0; e < n; ++e) out[e] += x[c] * a[e];
        }
    }

    // Adds, for each harmonic, its part of the derivative of a pair: along r
    // that of the slopes, and the gradient by the direction of the values.
    static void add_harmonic(Pairs& pairs, int row, int n, const double* value,
                             const double* slope) {
        double* along = pairs.along[0];
        const double* y = pairs.y[row];
        for (int e = 0; e < n; ++e) along[e] += slope[e] * y[e];
        for (int a = 0; a < 3; ++a) {
            double* g = pairs.gradient[a];
            const double* dy = pairs.dy[3 * row + a];
            for (int e = 0; e < n; ++e) g[e] += value[e] * dy[e];
        }
    }

    // The angular moments backwards: from xb = dE / dX.
    static void angular_backward(const MirapProgram& p, Pairs& pairs, int n, const double* xb) {
        double *value = pairs.work[0], *slope = pairs.work[1];
        for (int l = 1; l <= p.l_max; ++l) {
            const int wl = p.widths[l];
            for (int mm = 0; mm < 2 * l + 1; ++mm) {
                const double* row = xb + p.angular_offset[l] + mm * wl;
                weighted(pairs.amp, row, wl, n, value);
                weighted(pairs.damp, row, wl, n, slope);
                add_harmonic(pairs, l * l + mm, n, value, slope);
            }
        }
    }

    // The derivatives by the vectors of the first n pairs, added to t: the
    // gradients by the direction without their part along it over r, and the
    // derivatives along it.
    static void add_derivatives(Pairs& pairs, int n, double* t) {
        const double *ux = pairs.unit[0], *uy = pairs.unit[1], *uz = pairs.unit[2];
        const double *along = pairs.along[0], *r = pairs.r[0];
        double *gx = pairs.gradient[0], *gy = pairs.gradient[1], *gz = pairs.gradient[2];
        for (int e = 0; e < n; ++e) {
            const double inside = gx[e] * ux[e] + gy[e] * uy[e] + gz[e] * uz[e];
            gx[e] = (gx[e] - inside * ux[e]) / r[e] + along[e] * ux[e];
            gy[e] = (gy[e] - inside * uy[e]) / r[e] + along[e] * uy[e];
            gz[e] = (gz[e] - inside * uz[e]) / r[e] + along[e] * uz[e];
        }
        for (int e = 0; e < n; ++e) {
            double* out = t + 3 * pairs.index[static_cast<std::size_t>(e)];
            out[0] += gx[e];
            out[1] += gy[e];
            out[2] += gz[e];
        }
    }

    // The pairs of atom i, their terms, and lane b of the normalized moments.
    void atom_moments(std::int64_t i, int b, Work& w) const {
        const MirapModel& m = m_;
        const int ti = species_[i], w0 = m.widths[0];
        const auto lane = static_cast<std::size_t>(b);
        Pairs& pairs = w.pairs[b];
        const double* rcr = &m.rc_radial_pair[pair_of(ti, 0)];
        const double* rca = &m.rc_angular_pair[pair_of(ti, 0)];
        load(i, [&](int tj, double r) { return r < rca[tj] ? 0 : r < rcr[tj] ? 1 : 2; }, pairs);
        const int n = pairs.count, near = pairs.angular;
        for (const MirapGroup& group : pairs.groups) {
            const int size = group.end - group.begin;
            std::fill_n(pairs.cutoff[0] + group.begin, size, rcr[group.element]);
            std::fill_n(pairs.cutoff[1] + group.begin, size, rca[group.element]);
        }
        radial(pairs, 0, n, m.basis, pairs.radial);
        radial(pairs, 1, near, m.basis, pairs.near);
        amplitudes(m.coef_angular, i, m.widths[1], pairs.near, pairs.angular_groups, near,
                   pairs.stride, pairs.amp, pairs.damp);
        mirap_harmonics(m.l_max, pairs.unit, near, pairs.stride, pairs.y, pairs.dy, pairs.work);

        const double *chi = pairs.radial.chi[0], *chia = pairs.near.chi[0];
        const double s0 = std::sqrt(sum_of(chi, chi, n) + 0.25);
        const double sa = std::sqrt(sum_of(chia, chia, near) + 0.25);
        w.s0[b] = s0;
        w.sa[b] = sa;
        // the radial moments, through the sums of chi f_k over each group
        std::vector<double>& a0 = w.a0;
        std::fill(a0.begin(), a0.end(), 0.0);
        for (const MirapGroup& group : pairs.groups) {
            const double* coef = radial_table(ti, group.element);
            for (int k = 0; k < m.basis; ++k) {
                const double g = sum_of(chi + group.begin, pairs.radial.f[k] + group.begin,
                                        group.end - group.begin);
                for (int c = 0; c < w0; ++c) {
                    a0[static_cast<std::size_t>(c)] += g * coef[k * w0 + c];
                }
            }
        }
        for (int c = 0; c < w0; ++c) {
            w.local.a0[lanes(c) + lane] = a0[static_cast<std::size_t>(c)] / s0;
        }
        angular_moments(m, pairs, near, pairs.amp, w.a.data());
        for (int q = 0; q < m.angular_size; ++q) {
            w.local.x[lanes(q) + lane] = w.a[static_cast<std::size_t>(q)] / sa;
        }
        if (m.spin.features) {
            spin_moments(i, b, w);
        }
    }

    const double* radial_table(int ti, int tj) const {
        return &m_.coef_radial[pair_of(ti, tj) * m_.basis * m_.widths[0]];
    }

    // The derivatives of the pairs of atom i, lane b, from those of the
    // block's readout.
    void atom_backward(std::int64_t i, int b, Work& w, double* t, double* tm, double* own) const {
        const MirapModel& m = m_;
        const int ti = species_[i], w0 = m.widths[0];
        const auto lane = static_cast<std::size_t>(b);
        const Readout& q = w.local;
        Pairs& pairs = w.pairs[b];
        const double s0 = w.s0[b], sa = w.sa[b];
        from_lanes(q.xb.data() + b, m.angular_size, w.ab.data());
        // the sums dE / dx . x of what each normalizer divides
        double t0 = 0.0, ta = 0.0;
        if (m.spin.features) {
            spin_moments_backward(i, b, w, t0, ta, own == nullptr ? nullptr : own + 3 * i);
        }
        for (int c = 0; c < w0; ++c) {
            const double d = c < m.scalars ? q.out[lanes(c) + lane] : 0.0;
            t0 += d * q.a0[lanes(c) + lane];
            w.a0[static_cast<std::size_t>(c)] = d / s0;
        }
        for (int e = 0; e < m.angular_size; ++e) {
            double& d = w.ab[static_cast<std::size_t>(e)];
            ta += d * q.x[lanes(e) + lane];
            d /= sa;
        }
        const double s0b = m.f_s0 >= 0 ? q.out[lanes(m.f_s0) + lane] : 0.0;
        const double sab = m.f_sa >= 0 ? q.out[lanes(m.f_sa) + lane] : 0.0;

        // dE / d (sum chi^2) = (dE / ds - t / s) / (2 s)
        start_backward(pairs, (s0b - t0 / s0) / s0, pairs.radial, pairs.count);
        double* along = pairs.along[0];
        const double *chi = pairs.radial.chi[0], *slope = pairs.radial.slope[0];
        for (const MirapGroup& group : pairs.groups) {
            const double* coef = radial_table(ti, group.element);
            for (int k = 0; k < m.basis; ++k) {
                double g = 0.0;
                for (int c = 0; c < w0; ++c) {
                    g += w.a0[static_cast<std::size_t>(c)] * coef[k * w0 + c];
                }
                const double *f = pairs.radial.f[k], *df = pairs.radial.df[k];
                for (int e = group.begin; e < group.end; ++e) {
                    along[e] += g * (slope[e] * f[e] + chi[e] * df[e]);
                }
            }
        }
        const double w2 = (sab - ta / sa) / sa;
        const double *chia = pairs.near.chi[0], *slopea = pairs.near.slope[0];
        for (int e = 0; e < pairs.angular; ++e) along[e] += w2 * chia[e] * slopea[e];
        angular_backward(m, pairs, pairs.angular, w.ab.data());
        if (m.spin.features) {
            spin_pairs_backward(pairs, w.sxb.data(), own == nullptr ? nullptr : tm);
        }
        add_derivatives(pairs, pairs.count, t);
    }

    // The terms of the magnetic moments of the pairs of atom i, and its
    // normalized sums of them (see MirapSpin) for lane b.
    void spin_moments(std::int64_t i, int b, Work& w) const {
        const MirapSpin& s = m_.spin;
        Pairs& pairs = w.pairs[b];
        const int n = pairs.count, near = pairs.angular, w0 = s.widths[0];
        pairs.moment.resize(3, pairs.stride);
        pairs.square.resize(6, pairs.stride);
        for (int e = 0; e < n; ++e) {
            const std::int64_t j = neighbors_[pairs.index[static_cast<std::size_t>(e)]];
            const double* mj = moments_ + 3 * j;
            double mm[6];
            squares(mj, mm);
            for (int a = 0; a < 3; ++a) pairs.moment[a][e] = mj[a];
            for (int k = 0; k < 6; ++k) pairs.square[k][e] = mm[k];
        }
        // at the smaller of the cutoff of the moments and that of the list
        const auto functions = [&](int list, int count) {
            const double* from = pairs.cutoff[list];
            double* to = pairs.cutoff[2];
            for (int e = 0; e < count; ++e) to[e] = std::min(from[e], s.cutoff);
            radial(pairs, 2, count, m_.basis, pairs.spin);
        };
        functions(0, n);
        amplitudes(s.coef_radial, i, w0 + s.quadrupole, pairs.spin, pairs.groups, n, pairs.stride,
                   pairs.spin_amp, pairs.spin_damp);
        double* sums = &w.spin_x[spin_at(b)];
        double* x = sums;
        for (int c = 0; c < w0; ++c) {
            for (int a = 0; a < 3; ++a) {
                *x++ = sum_of(pairs.spin_amp[c], pairs.moment[a], n) / w.s0[b];
            }
        }
        for (int c = 0; c < s.quadrupole; ++c) {
            for (int k = 0; k < 6; ++k) {
                *x++ = sum_of(pairs.spin_amp[w0 + c], pairs.square[k], n) / w.s0[b];
            }
        }
        if (s.l_max == 0) {
            return;
        }
        functions(1, near);
        amplitudes(s.coef_angular, i, s.widths[1], pairs.spin, pairs.angular_groups, near,
                   pairs.stride, pairs.spin_near, pairs.spin_dnear);
        for (int l = 1; l <= s.l_max; ++l) {
            const int wl = s.widths[l];
            for (int mm = 0; mm < 2 * l + 1; ++mm) {
                const double* y = pairs.y[l * l + mm];
                double* row = sums + s.offset[l] + 3 * mm * wl;
                for (int a = 0; a < 3; ++a) {
                    const double* moment = pairs.moment[a];
                    double* ym = pairs.work[0];
                    for (int e = 0; e < near; ++e) ym[e] = y[e] * moment[e];
                    for (int c = 0; c < wl; ++c) {
                        row[3 * c + a] = sum_of(ym, pairs.spin_near[c], near) / w.sa[b];
                    }
                }
            }
        }
    }

    // From the derivatives of the features of atom i, lane b, those of the sums
    // of the magnetic moments into w.sxb, their normalizers divided out, and of
    // the geometric moments added to w.ab; the sums dE / dx . x of each
    // normalizer added to t0 and ta; the derivatives by the atom's own moment
    // into own (3, or null).
    void spin_moments_backward(std::int64_t i, int b, Work& w, double& t0, double& ta,
                               double* own) const {
        const MirapSpin& s = m_.spin;
        const double* x = &w.spin_x[spin_at(b)];
        const int radial_size = 3 * s.widths[0] + 6 * s.quadrupole;
        double* features = w.g.data();
        double mb[3];
        from_lanes(w.local.out.data() + lanes(s.first) + b, s.features, features);
        from_lanes(w.local.x.data() + b, m_.angular_size, w.a.data());
        spin_backward(s, m_, moments_ + 3 * i, x, w.a.data(), features, w.sb.data(), w.sbb.data(),
                      w.sxb.data(), w.ab.data(), mb);
        for (int k = 0; k < s.raw; ++k) {
            double& d = w.sxb[static_cast<std::size_t>(k)];
            (k < radial_size ? t0 : ta) += d * x[k];
            d /= k < radial_size ? w.s0[b] : w.sa[b];
        }
        if (own != nullptr) std::copy(mb, mb + 3, own);
    }

    // The derivatives of the pairs through the sums of the magnetic moments,
    // from xb = dE / d sums: those by the vectors to the terms of the pairs, and
    // those by the moment of the neighbor added to tm (3 per pair, or null).
    void spin_pairs_backward(Pairs& pairs, const double* xb, double* tm) const {
        const MirapSpin& s = m_.spin;
        const int n = pairs.count, near = pairs.angular, w0 = s.widths[0];
        Columns& work = pairs.work;  // rows 0 to 2: dE / d moment of the neighbor
        for (int a = 0; a < 3; ++a) std::fill_n(work[a], n, 0.0);
        double* along = pairs.along[0];
        for (int c = 0; c < w0; ++c) {
            const double *amp = pairs.spin_amp[c], *damp = pairs.spin_damp[c];
            for (int a = 0; a < 3; ++a) {
                const double* moment = pairs.moment[a];
                const double d = xb[3 * c + a];
                double* to = work[a];
                for (int e = 0; e < n; ++e) {
                    along[e] += d * damp[e] * moment[e];
                    to[e] += d * amp[e];
                }
            }
        }
        // the two moments of each product of squares()
        constexpr int kFirst[6] = {0, 1, 2, 1, 0, 0}, kSecond[6] = {0, 1, 2, 2, 2, 1};
        for (int c = 0; c < s.quadrupole; ++c) {
            const double *amp = pairs.spin_amp[w0 + c], *damp = pairs.spin_damp[w0 + c];
            for (int k = 0; k < 6; ++k) {
                const double d = xb[3 * w0 + 6 * c + k];
                const double* square = pairs.square[k];
                const double *first = pairs.moment[kFirst[k]], *second = pairs.moment[kSecond[k]];
                double *to_first = work[kFirst[k]], *to_second = work[kSecond[k]];
                for (int e = 0; e < n; ++e) along[e] += d * damp[e] * square[e];
                for (int e = 0; e < n; ++e) to_first[e] += d * amp[e] * second[e];
                for (int e = 0; e < n; ++e) to_second[e] += d * amp[e] * first[e];
            }
        }
        // of each harmonic: dE / d (Y m^a) and its derivative by r, and both
        // along the moment
        double *v = work[3], *dv = work[4], *value = work[5], *slope = work[6];
        for (int l = 1; l <= s.l_max; ++l) {
            const int wl = s.widths[l];
            for (int mm = 0; mm < 2 * l + 1; ++mm) {
                const double* row = xb + s.offset[l] + 3 * mm * wl;
                const double* y = pairs.y[l * l + mm];
                std::fill_n(value, near, 0.0);
                std::fill_n(slope, near, 0.0);
                for (int a = 0; a < 3; ++a) {
                    const double* moment = pairs.moment[a];
                    double* to = work[a];
                    std::fill_n(v, near, 0.0);
                    std::fill_n(dv, near, 0.0);
                    for (int c = 0; c < wl; ++c) {
                        const double *amp = pairs.spin_near[c], *damp = pairs.spin_dnear[c];
                        const double d = row[3 * c + a];
                        for (int e = 0; e < near; ++e) v[e] += d * amp[e];
                        for (int e = 0; e < near; ++e) dv[e] += d * damp[e];
                    }
                    for (int e = 0; e < near; ++e) value[e] += v[e] * moment[e];
                    for (int e = 0; e < near; ++e) slope[e] += dv[e] * moment[e];
                    for (int e = 0; e < near; ++e) to[e] += y[e] * v[e];
                }
                add_harmonic(pairs, l * l + mm, near, value, slope);
            }
        }
        for (int e = 0; e < n && tm != nullptr; ++e) {
            double* out = tm + 3 * pairs.index[static_cast<std::size_t>(e)];
            for (int a = 0; a < 3; ++a) out[a] += work[a][e];
        }
    }

    // The pairs of atom i of message layer k and their terms: the amplitudes
    // Phi_c times the feature h_c of the neighbor; or, for transposed, those of
    // the pairs of the neighbors to i, without a feature.
    void message_pairs(std::size_t k, std::int64_t i, bool transposed, Pairs& pairs) const {
        const MirapMessage& s = m_.messages[k];
        load(i, [&](int, double r) { return r < s.cutoff ? 0 : 2; }, pairs);
        const int n = pairs.count;
        std::fill_n(pairs.cutoff[0], n, s.cutoff);
        radial(pairs, 0, n, s.basis, pairs.radial);
        const std::ptrdiff_t block = static_cast<std::ptrdiff_t>(s.basis) * s.channels;
        const std::ptrdiff_t start = species_[i] * block * (transposed ? 1 : m_.types);
        mirap_amplitudes(pairs.radial, s.coef.data() + start, transposed ? block * m_.types : block,
                         s.basis, s.channels, pairs.groups, n, pairs.stride, pairs.amp,
                         pairs.damp);
        mirap_harmonics(s.readout.l_max, pairs.unit, n, pairs.stride, pairs.y, pairs.dy,
                        pairs.work);
        for (int e = 0; e < n && !transposed; ++e) {
            const std::int64_t j = neighbors_[pairs.index[static_cast<std::size_t>(e)]];
            const double* h = &layers_[k].h[static_cast<std::size_t>(j) * s.features];
            for (int c = 0; c < s.channels; ++c) {
                pairs.amp[c][e] *= h[c];
                pairs.damp[c][e] *= h[c];
            }
        }
    }

    const MirapModel& m_;
    std::int64_t n_;
    const std::int32_t* species_;
    const double* positions_;
    const double* matrix_;
    const std::int64_t* offsets_;
    const index_t* neighbors_;
    const std::int8_t* shifts_;
    const double* moments_;  // the magnetic moments (n x 3), or null
    // with message layers: the inputs of the net of each block and dE / d
    // input, in lanes
    std::vector<double> input_, bar_;
    std::vector<Layer> layers_;
    std::mutex lock_;
    std::vector<std::unique_ptr<Work>> spare_;
};

// The forces (n x 3) from the derivatives t of the pairs; with virials
// (n x 9), the virial of each derivative to the neighbor, added (add) or set.
void gather(std::int64_t n, const std::int64_t* offsets, const index_t* neighbors,
            const std::int8_t* shifts, const double* positions, const double* matrix,
            const double* t, const std::int64_t* reverse, double* forces, double* virials,
            const Control& control) {
    parallel_for(
        n, 0,
        [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                double force[3] = {0.0, 0.0, 0.0};
                double w[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
                for (std::int64_t p = offsets[i]; p < offsets[i + 1]; ++p) {
                    double v[3];
                    neighbor::pair_vector(positions + 3 * i,
                                          positions + 3 * static_cast<std::int64_t>(neighbors[p]),
                                          shifts + 3 * p, matrix, v);
                    const double* t_ij = t + 3 * p;
                    const double* t_ji = t + 3 * reverse[p];
                    for (int a = 0; a < 3; ++a) {
                        force[a] += t_ij[a] - t_ji[a];
                        for (int b = 0; b < 3; ++b) {
                            w[3 * a + b] += v[a] * t_ji[b];
                        }
                    }
                }
                for (int a = 0; a < 3; ++a) {
                    forces[3 * i + a] = force[a];
                }
                if (virials != nullptr) {
                    for (int k = 0; k < 9; ++k) {
                        virials[9 * i + k] = w[k];
                    }
                }
            }
        },
        control);
}

void check(const MirapModel& model, std::int64_t n, const std::int32_t* species,
           const double* moments) {
    if (model.spin.features && moments == nullptr) {
        throw InvalidInput("MIRAP: a magnetic model needs the moments of the atoms");
    }
    for (std::int64_t i = 0; i < n; ++i) {
        if (species[i] < 0 || species[i] >= model.types) {
            throw InvalidInput("MIRAP: a species outside the model's elements");
        }
    }
}

}  // namespace

void compute_mirap(const MirapModel& model, std::int64_t n, const std::int32_t* species,
                   const double* positions, const double* matrix, const std::int64_t* offsets,
                   const index_t* neighbors, const std::int8_t* shifts, double* energies,
                   double* forces, double* virials, const Control& control,
                   const std::int64_t* given, const double* moments, double* fields) {
    check(model, n, species, moments);
    const std::size_t layers = model.messages.size();
    Mirap mirap(model, n, species, positions, matrix, offsets, neighbors, shifts, moments);
    std::fill(energies, energies + n, 0.0);
    std::vector<double> t(3 * static_cast<std::size_t>(offsets[n]), 0.0);
    // dE_i / dm_j of each pair, and dE_i / dm_i
    const bool magnetic = model.spin.features && fields != nullptr;
    std::vector<double> tm(magnetic ? t.size() : 0, 0.0);
    std::vector<double> own(magnetic ? 3 * static_cast<std::size_t>(n) : 0, 0.0);
    double* to_neighbor = magnetic ? tm.data() : nullptr;
    double* to_own = magnetic ? own.data() : nullptr;
    // the stages: all of a block at once and the forces; or, with message
    // layers, the descriptors; per layer its features and moments; the net; per
    // layer its backward and that of its features; the descriptors backwards; the
    // forces; with virials and one layer the three passes of its centroid
    // virials, each with its forces
    const bool centroid = virials != nullptr && layers == 1;
    const std::int64_t stages =
        layers == 0 ? 2 : 4 + 4 * static_cast<std::int64_t>(layers) + (centroid ? 6 : 0);
    std::int64_t stage_now = 0;
    const auto next = [&]() { return stage(control, stage_now++, stages); };
    const auto backward = [&](std::int64_t first, Work& w) {
        mirap.repulsion(first, w, energies, t.data());
        mirap.descriptor_backward(first, mirap.bar(first, w), w, t.data(), to_neighbor, to_own);
    };
    std::vector<double> directions;  // [3][features] of each block, in lanes
    const auto directions_of = [&](std::int64_t first) {
        return centroid ? &directions[static_cast<std::size_t>(first) * 3 *
                                      static_cast<std::size_t>(model.messages[0].features)]
                        : nullptr;
    };
    if (layers == 0) {
        mirap.each(next(), [&](std::int64_t first, Work& w) {
            mirap.moments(first, w);
            mirap.descriptor(first, w);
            mirap.fit(first, w, energies);
            backward(first, w);
        });
    } else {
        mirap.each(next(), [&](std::int64_t first, Work& w) {
            mirap.moments(first, w);
            mirap.descriptor(first, w);
        });
        for (std::size_t k = 0; k < layers; ++k) {
            mirap.each(next(), [&](std::int64_t first, Work& w) {
                mirap.message_features(k, first, w);
            });
            mirap.each(next(), [&](std::int64_t first, Work& w) {
                mirap.message_forward(k, first, w);
            });
        }
        mirap.each(next(), [&](std::int64_t first, Work& w) { mirap.fit(first, w, energies); });
        if (centroid) {
            const std::int64_t blocks = (n + V - 1) / V;
            directions.resize(static_cast<std::size_t>(blocks) *
                              lanes(3 * model.messages[0].features));
        }
        // per layer, last first: its pairs, then dE / dh into the inputs
        for (std::size_t k = layers; k-- > 0;) {
            mirap.each(next(), [&](std::int64_t first, Work& w) {
                mirap.message_backward(k, first, w, t.data());
            });
            mirap.each(next(), [&](std::int64_t first, Work& w) {
                mirap.message_feature_bar(k, first, w, w.hbar.data(), directions_of(first));
                mirap.feature_net_backward(k, first, w.hbar.data(), w, mirap.bar(first, w));
            });
        }
        mirap.each(next(), [&](std::int64_t first, Work& w) {
            mirap.moments(first, w);
            backward(first, w);
        });
    }
    std::vector<std::int64_t> found;
    if (given == nullptr) {
        found = reverse_pairs(n, offsets, neighbors, shifts, {control.cancel, {}});
        given = found.data();
    }
    if (fields != nullptr) {
        parallel_for(n, 0, [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                for (int a = 0; a < 3; ++a) {
                    double s = magnetic ? own[3 * static_cast<std::size_t>(i) + a] : 0.0;
                    for (std::int64_t p = offsets[i]; magnetic && p < offsets[i + 1]; ++p) {
                        s += tm[3 * static_cast<std::size_t>(given[p]) + a];
                    }
                    fields[3 * i + a] = -s;
                }
            }
        }, {control.cancel, {}});
    }
    gather(n, offsets, neighbors, shifts, positions, matrix, t.data(), given, forces, virials,
           next());
    if (!centroid) {
        return;
    }
    // The centroid virials through the features of a message layer: E_i
    // depends on h_j, h_j on the pairs (j, k); with g^a_j = sum_i
    // (x_i - x_j)^a dE_i / dh_j and Phi^a = sum_j g^a_j . h_j, the virial of
    // each atom k gains -F^a_k, F^a = -dPhi^a / dx, in row a.
    std::vector<double> fa(3 * static_cast<std::size_t>(n));
    for (int a = 0; a < 3; ++a) {
        std::fill(t.begin(), t.end(), 0.0);
        mirap.each(next(), [&](std::int64_t first, Work& w) {
            const double* g = directions_of(first) + lanes(a * model.messages[0].features);
            std::fill(w.bar.begin(), w.bar.end(), 0.0);
            mirap.feature_net_backward(0, first, g, w, w.bar.data());
            mirap.moments(first, w);
            mirap.descriptor_backward(first, w.bar.data(), w, t.data());
        });
        gather(n, offsets, neighbors, shifts, positions, matrix, t.data(), given, fa.data(),
               nullptr, next());
        for (std::int64_t k = 0; k < n; ++k) {
            for (int b = 0; b < 3; ++b) {
                virials[9 * k + 3 * a + b] -= fa[3 * static_cast<std::size_t>(k) + b];
            }
        }
    }
}

void mirap_descriptors(const MirapModel& model, std::int64_t n, const std::int32_t* species,
                       const double* positions, const double* matrix, const std::int64_t* offsets,
                       const index_t* neighbors, const std::int8_t* shifts, double* descriptors,
                       const Control& control, const double* moments) {
    check(model, n, species, moments);
    const std::size_t layers = model.messages.size();
    Mirap mirap(model, n, species, positions, matrix, offsets, neighbors, shifts, moments);
    const auto copy = [&](std::int64_t first, Work& w) {
        const double* x = mirap.input(first, w);
        for (int b = 0; b < mirap.count(first); ++b) {
            for (int q = 0; q < model.net_inputs; ++q) {
                const std::size_t k = lanes(q) + static_cast<std::size_t>(b);
                descriptors[(first + b) * model.net_inputs + q] = x[k];
            }
        }
    };
    // the stages: the descriptors, per message layer its features and moments
    const std::int64_t stages = 1 + 2 * static_cast<std::int64_t>(layers);
    std::int64_t stage_now = 0;
    const auto next = [&]() { return stage(control, stage_now++, stages); };
    mirap.each(next(), [&](std::int64_t first, Work& w) {
        mirap.moments(first, w);
        mirap.descriptor(first, w);
        if (layers == 0) copy(first, w);
    });
    for (std::size_t k = 0; k < layers; ++k) {
        mirap.each(next(), [&](std::int64_t first, Work& w) {
            mirap.message_features(k, first, w);
        });
        mirap.each(next(), [&](std::int64_t first, Work& w) {
            mirap.message_forward(k, first, w);
            if (k + 1 == layers) copy(first, w);
        });
    }
}

}  // namespace mdapy::calculators
