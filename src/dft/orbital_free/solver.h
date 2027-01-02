// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The orbital-free DFT of orbital_free.h, written once for the processor and
// the GPU: a backend B gives
//   B::Array<T>                      memory: resize, zero, assign, download, data
//   run(count, step)                 step(i, nullptr) for each i < count
//   sum<W>(count, step)              the same with W sums, always the same numbers
//   extremes(x, count)               the least and the largest x^2
//   B::Fft(grid)                     forward(real, spectrum), inverse(spectrum, real)
// Memory of a point: six arrays in double precision (phi, the direction, the
// residual, the external potential and two for the work), half a one for the
// Lindhard function, eight in single precision for the history of L-BFGS and
// three for the phi kept; with gradient terms five in double precision more,
// with the functional of Wang, Govind and Carter four, and one with vacuum.

#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "dft/orbital_free/orbital_free.h"
#include "dft/orbital_free/steps.h"

namespace mdapy::dft::orbital_free {

template <class B>
class Solver final : public OrbitalFree {
public:
    Solver(const Options& options, const std::vector<Species>& species)
        : options_(options), species_(species), fft_(options.grid) {
        for (int k = 0; k < 3; ++k) grid_.n[k] = options.grid[static_cast<std::size_t>(k)];
        grid_.half = grid_.n[2] / 2 + 1;
        const std::size_t plane = static_cast<std::size_t>(grid_.n[0]) * grid_.n[1];
        grid_.points = plane * grid_.n[2];
        grid_.spectrum = plane * grid_.half;
        local_.kinetic = options.kinetic;
        local_.functional = options.functional;
        local_.kt = options.kt;
        local_.lambda = options.weight;
        if (options.kt > 0.0) {
            if (options.kinetic == Kinetic::WangTeter || options.kinetic == Kinetic::WangGovindCarter ||
                options.kinetic == Kinetic::ExtendedWangTeter)
                throw std::invalid_argument("the nonlocal kernels are of the ground state");
            if (options.table.size() < 16) throw std::invalid_argument("electrons at a temperature take their table");
            table_.assign(options.table.data(), options.table.size());
            local_.table = {table_.data(), static_cast<int>(options.table.size() / 8), options.table_first,
                            options.table_step};
        } else if (xc::thermal_functional(options.functional)) {
            throw std::invalid_argument("a functional of electrons at a temperature takes one");
        }
        extended_ = options.kinetic == Kinetic::ExtendedWangTeter;
        nonlocal_ = extended_ || options.kinetic == Kinetic::WangTeter;
        carter_ = options.kinetic == Kinetic::WangGovindCarter;
        if (carter_) {
            constexpr std::size_t series = kCarterSeries;
            if (options.table.size() < series + 6 || (options.table.size() - series) % 3 != 0)
                throw std::invalid_argument("the kernel of Wang, Govind and Carter takes its table");
            table_.assign(options.table.data(), options.table.size());
            carter_table_ = {table_.data(), static_cast<int>((options.table.size() - series) / 3),
                             options.table_first, options.table_step};
            kernel_.resize(2 * grid_.spectrum);
        }
        weight_ = options.kinetic == Kinetic::Gradient ? options.weight : 1.0;  // of the von Weizsaecker term
        std::vector<double> tables;
        for (const Species& s : species_) {
            if (s.table.size() < 5) throw std::invalid_argument("a table of each local potential");
            offsets_.push_back(tables.size());
            tables.insert(tables.end(), s.table.begin(), s.table.end());
        }
        tables_.assign(tables.data(), tables.size());
        set_splines();
        // spectra use the memory of real arrays where one is free: all as large
        const std::size_t size = 2 * grid_.spectrum;
        phi_.resize(grid_.points);
        external_.resize(grid_.points);
        direction_.resize(size);
        residual_.resize(size);
        potential_.resize(size);
        spectrum_.resize(size);
        lindhard_.resize(grid_.spectrum);
        if (local_.gradient() || carter_)
            for (auto& g : gradient_) g.resize(size);
        if (local_.gradient()) second_.resize(size);
    }

    void place(const std::array<double, 9>& cell, const std::vector<double>& fractional, const std::vector<int>& kinds,
               double hot_response) override {
        const std::size_t atoms = kinds.size();
        if (atoms == 0 || fractional.size() != 3 * atoms) throw std::invalid_argument("positions (atoms, 3)");
        fractional_host_ = fractional;
        for (double& x : fractional_host_) {
            x -= std::floor(x);
            if (x >= 1.0) x = 0.0;
        }
        kinds_host_ = kinds;
        charges_host_.resize(atoms);
        electrons_ = 0.0;
        for (std::size_t i = 0; i < atoms; ++i) {
            const int k = kinds[i];
            if (k < 0 || static_cast<std::size_t>(k) >= species_.size())
                throw std::invalid_argument("an unknown species");
            charges_host_[i] = species_[static_cast<std::size_t>(k)].charge;
            electrons_ += charges_host_[i];
        }
        set_cell(cell);
        if (!extended_)  // that of the density: once there is one
            refer(options_.reference > 0.0 ? options_.reference : electrons_ / grid_.volume, hot_response);
        fractional_.assign(fractional_host_.data(), 3 * atoms);
        kinds_.assign(kinds_host_.data(), atoms);
        charges_.assign(charges_host_.data(), atoms);
        backend_.run(grid_.points, Zero{external_.data()});
        for (int k = 0; k < static_cast<int>(species_.size()); ++k) {
            spread(k, spectrum_.data());
            backend_.run(grid_.spectrum, ExternalWaves{grid_, splines_, table(k), spectrum_.data()});
            fft_.inverse(spectrum_.data(), potential_.data());
            backend_.run(grid_.points, Add{potential_.data(), external_.data()});
        }
        ions_ = false;
    }

    Outcome minimize(int order, double tolerance, int most_iterations, const Step& step) override {
        transforms_ = fft_.count();
        start(order);
        if (extended_) refer(extended_reference().density, 0.0);  // the preconditioner's, kept on the way
        // with vacuum the preconditioner follows the density
        screened_ = backend_.extremes(phi_.data(), grid_.points)[0] < kVacuum * response_.density;
        if (screened_) second_.resize(2 * grid_.spectrum);
        sum_ions();
        for (int k = 0; k < 2 * kHistory; ++k) history_[k].resize(grid_.points);
        Outcome out;
        std::vector<int> used;  // the places of the pairs of the history, the oldest first
        std::array<double, kHistory> over{};  // 1 / <s, y> of each
        out.vacuum = screened_;
        double energy = evaluate(out.parts, out.level);
        for (;; ++out.iterations) {
            out.residual = estimate() / electrons_;
            if (step) step(out.iterations, energy + ion_energy_, out.residual, out.level);
            if (options_.most > 0.0 && out.iterations > 0 &&  // the atoms at the start may be dense
                (!std::isfinite(energy) ||
                 backend_.extremes(phi_.data(), grid_.points)[1] > options_.most * response_.density))
                out.ran_away = true;
            if (out.ran_away || !std::isfinite(energy)) break;
            if (out.residual < tolerance) {
                out.converged = true;
                break;
            }
            if (out.iterations == most_iterations) break;
            double slope, length;
            direction(used, over, slope, length);
            if (!(slope < 0.0)) {  // the history gave no way down: without it
                used.clear();
                direction(used, over, slope, length);
            }
            const double root = std::sqrt(electrons_), full = length / root;  // the angle of a whole step
            double angle = std::min(full, 0.6), last = 0.0, scale = root / length;
            slope *= 2.0 / full;  // of the energy by the angle
            int place = 0;
            while (std::find(used.begin(), used.end(), place) != used.end()) ++place;
            if (place == kHistory) place = used.front();
            float *s = history_[2 * place].data(), *y = history_[2 * place + 1].data();
            backend_.run(grid_.points, Negative{residual_.data(), y});
            double next = 0.0;
            bool found = false;
            for (int trial = 0; trial < 12; ++trial) {
                const double turn = angle - last;
                backend_.template sum<1>(grid_.points, Rotate{phi_.data(), direction_.data(), scale, std::cos(turn),
                                                              std::sin(turn)});
                scale = 1.0;
                last = angle;
                next = evaluate(out.parts, out.level);
                const double product = backend_.template sum<1>(grid_.points,
                                                              Product{residual_.data(), direction_.data()})[0];
                const double at = 2.0 * volume_element() * product;
                if (next <= energy + 1e-4 * angle * slope || std::fabs(next - energy) < 1e-12 * std::fabs(energy)) {
                    found = true;
                    break;
                }
                if (!std::isfinite(next))
                    angle *= 0.1;
                else if (at > slope)
                    angle *= std::min(std::max(slope / (slope - at), 0.1), 3.0);
                else
                    angle *= next < energy ? 2.0 : 0.25;
            }
            energy = next;
            if (!found) {  // no lower energy along it: rounding, or a functional without a minimum
                if (used.empty()) break;
                used.clear();
                continue;
            }
            // the old residual along the new phi: sin(angle) <r, u>, u and phi of the length of the electrons
            const double along = std::sin(angle) * 0.5 * slope / electrons_;
            const auto p = backend_.template sum<3>(
                grid_.points, Remember{phi_.data(), direction_.data(), residual_.data(), s, y, std::sin(angle), along});
            used.erase(std::remove(used.begin(), used.end(), place), used.end());
            if (p[0] > 1e-10 * std::sqrt(p[1] * p[2])) {
                used.push_back(place);
                over[static_cast<std::size_t>(place)] = 1.0 / (p[0] * volume_element());
            }
        }
        const std::array<double, 2> extremes = backend_.extremes(phi_.data(), grid_.points);
        out.least = extremes[0];
        out.most = extremes[1];
        out.reference = extended_ ? extended_reference().density : response_.density;
        out.ions = ion_energy_;
        out.transforms = fft_.count() - transforms_;
        return out;
    }

    std::vector<double> forces() override {
        sum_ions();
        const std::size_t atoms = kinds_host_.size();
        // the spectra of the electrons and of the ions in the memory of the minimizer
        backend_.run(grid_.points, Square{phi_.data(), potential_.data()});
        fft_.forward(potential_.data(), residual_.data());
        spread(-1, direction_.data());
        for (int k = 0; k < static_cast<int>(species_.size()); ++k) {
            backend_.run(grid_.spectrum, IonField{grid_, splines_, table(k), split_, residual_.data(),
                                                  direction_.data(), spectrum_.data()});
            fft_.inverse(spectrum_.data(), potential_.data());
            backend_.run(atoms, Gather{grid_, fractional_.data(), kinds_.data(), k, potential_.data(), forces_.data()});
        }
        std::vector<double> out(3 * atoms);
        forces_.download(out.data(), 3 * atoms);
        ions_ = false;  // the forces of the pairs were added to
        return out;
    }

    std::array<double, 6> strain() override {
        sum_ions();
        std::array<double, 6> out = ion_strain_;
        auto add = [&](const std::array<double, 6>& part, double factor = 1.0) {
            for (std::size_t k = 0; k < 6; ++k) out[k] += factor * part[k];
        };
        double* const spectrum = spectrum_.data();
        fft_.forward(phi_.data(), spectrum);
        if (weight_ != 0.0) add(backend_.template sum<6>(grid_.spectrum, GradientStrain{grid_, spectrum, weight_}));
        LocalStrain local{local_, phi_.data(), {nullptr, nullptr, nullptr}};
        if (local_.gradient())
            for (int k = 0; k < 3; ++k) {
                backend_.run(grid_.spectrum, GradientWave{grid_, spectrum, second_.data(), k});
                fft_.inverse(second_.data(), gradient_[k].data());
                local.grad[k] = gradient_[k].data();
            }
        add(backend_.template sum<6>(grid_.points, local), volume_element());
        backend_.run(grid_.points, Square{phi_.data(), potential_.data()});
        fft_.forward(potential_.data(), residual_.data());
        add(backend_.template sum<6>(grid_.spectrum, HartreeStrain{grid_, residual_.data()}));
        for (int k = 0; k < static_cast<int>(species_.size()); ++k) {
            spread(k, spectrum);
            add(backend_.template sum<6>(grid_.spectrum,
                                         ExternalStrain{grid_, splines_, table(k), residual_.data(), spectrum}));
        }
        if (nonlocal_) {
            const double fermi = extended_ ? std::cbrt(kThreePi2 * extended_reference().density) : fermi_;
            backend_.run(grid_.points, FiveSixths{phi_.data(), potential_.data()});
            fft_.forward(potential_.data(), spectrum);
            add(backend_.template sum<6>(grid_.spectrum,
                                         KernelStrain{grid_, spectrum, 2.0 * fermi, !(options_.reference > 0.0)}));
        }
        if (carter_) {
            double* const a[3] = {gradient_[0].data(), gradient_[1].data(), gradient_[2].data()};
            double* const b[3] = {spectrum, residual_.data(), direction_.data()};
            for (int k = 0; k < 3; ++k) {
                carter_field(kAlpha, k, a[k]);
                carter_field(kBeta, k, b[k]);
            }
            add(backend_.template sum<6>(
                grid_.spectrum, CarterStrain{grid_, carter_table_, {a[0], a[1], a[2]}, {b[0], b[1], b[2]},
                                             2.0 * fermi_, !(options_.reference > 0.0)}));
        }
        return out;
    }

    void keep() override {
        for (auto& k : kept_) k.resize(grid_.points);
        backend_.run(grid_.points, Keep{phi_.data(), kept_[0].data(), kept_[1].data(), kept_[2].data()});
    }

    void density(double* out) override {
        backend_.run(grid_.points, Square{phi_.data(), potential_.data()});
        potential_.download(out, grid_.points);
    }

    void set(const double* phi) override { phi_.assign(phi, grid_.points); }

    Outcome evaluate(double* h_phi) override {
        sum_ions();
        Outcome out;
        evaluate(out.parts, out.level);
        out.ions = ion_energy_;
        backend_.run(grid_.points, Subtract{phi_.data(), residual_.data(), -out.level});
        residual_.download(h_phi, grid_.points);
        return out;
    }

private:
    static constexpr int kHistory = 4;
    static constexpr double kVacuum = 1e-3;  // the least density over n0 below which a cell has vacuum

    double volume_element() const { return grid_.volume / static_cast<double>(grid_.points); }

    LocalTable table(int k) const {
        const Species& s = species_[static_cast<std::size_t>(k)];
        return {tables_.data() + offsets_[static_cast<std::size_t>(k)], static_cast<int>(s.table.size()), 0.01,
                s.charge, s.zero};
    }

    void set_cell(const std::array<double, 9>& a) {
        cell_ = a;
        const double c[9] = {a[4] * a[8] - a[5] * a[7], a[5] * a[6] - a[3] * a[8], a[3] * a[7] - a[4] * a[6],
                             a[2] * a[7] - a[1] * a[8], a[0] * a[8] - a[2] * a[6], a[1] * a[6] - a[0] * a[7],
                             a[1] * a[5] - a[2] * a[4], a[2] * a[3] - a[0] * a[5], a[0] * a[4] - a[1] * a[3]};
        const double determinant = a[0] * c[0] + a[1] * c[1] + a[2] * c[2];
        if (!(std::fabs(determinant) > 0.0)) throw std::invalid_argument("a cell of volume zero");
        grid_.volume = std::fabs(determinant);
        for (int k = 0; k < 9; ++k) grid_.b[k] = 2.0 * kPi * c[k] / determinant;
        // Ewald's split: the Gaussian of the reciprocal part 1e-14 at the edge of the
        // box where it is nearest, the pairs to the radius where erfc is 1e-14. On a
        // fine grid no wider: the pairs are few already, and the B-splines are the
        // better the farther from the edge the Gaussian ends
        double edge = 1e300;
        for (int k = 0; k < 3; ++k) {
            const double* v = a.data() + 3 * k;
            edge = std::min(edge, kPi * grid_.n[k] / std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
        }
        split_ = std::min(edge * edge / (4.0 * 32.2), 0.35);
        radius_ = 5.45 / std::sqrt(split_);
    }

    // the uniform gas of a density for the kernels and the preconditioner
    void refer(double reference, double hot_response) {
        const double fermi = std::cbrt(kThreePi2 * reference);
        if (cell_ != waves_of_ || fermi != fermi_) {
            fermi_ = fermi;
            waves_of_ = cell_;
            backend_.run(grid_.spectrum, LindhardWaves{grid_, 2.0 * fermi_, lindhard_.data()});
            if (carter_)
                backend_.run(grid_.spectrum, CarterWaves{grid_, carter_table_, 2.0 * fermi_, kernel_.data()});
        }
        response_ = {grid_, lindhard_.data(), reference, fermi_, hot_response};
    }

    // of phi for the kernel of extended Wang and Teter
    struct ExtendedReference {
        double density;  // n*
        double powers;   // int n^kappa
    };
    ExtendedReference extended_reference() {
        const auto [above, below] = backend_.template sum<2>(grid_.points, ExtendedMoments{.phi = phi_.data()});
        return {.density = above / below, .powers = below * volume_element()};
    }

    // 1 over the transform of the B-spline at the points of the grid, of each axis
    void set_splines() {
        double weight[kOrder], slope[kOrder];
        const int first = spline(0.0, weight, slope);
        std::vector<double> inverse;
        for (int k = 0; k < 3; ++k) {
            splines_.offset[k] = static_cast<int>(inverse.size());
            for (int m = 0; m < grid_.n[k]; ++m) {
                double sum = 0.0;
                for (int j = 0; j < kOrder; ++j) sum += weight[j] * std::cos(2.0 * kPi * m * (first + j) / grid_.n[k]);
                inverse.push_back(1.0 / sum);
            }
        }
        inverse_.assign(inverse.data(), inverse.size());
        splines_.inverse = inverse_.data();
    }

    // the transform of the ions of a species, one each, or of all with their charges
    void spread(int species, double* spectrum) {
        auto* const whole = reinterpret_cast<std::int64_t*>(potential_.data());
        backend_.run(grid_.points, Zero{potential_.data()});
        backend_.run(kinds_host_.size(), Spread{grid_, fractional_.data(), kinds_.data(),
                                                species < 0 ? charges_.data() : nullptr, species, whole});
        backend_.run(grid_.points, Whole{whole});
        fft_.forward(potential_.data(), spectrum);
    }

    // the energy of the ions among themselves, its strain, and the forces of the pairs
    void sum_ions() {
        if (ions_) return;
        const std::size_t atoms = kinds_host_.size();
        spread(-1, spectrum_.data());
        const auto waves =
            backend_.template sum<7>(grid_.spectrum, EwaldWaves{grid_, splines_, split_, spectrum_.data()});
        Pairs pairs{};
        std::size_t boxes = 1;
        for (int k = 0; k < 3; ++k) {
            // the height of the cell along the vector k
            const double* b = grid_.b + 3 * k;
            const double height = 2.0 * kPi / std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
            pairs.cells[k] = std::max(1, std::min(static_cast<int>(height / radius_), 512));
            pairs.reach[k] = static_cast<int>(std::ceil(radius_ / (height / pairs.cells[k]) - 1e-12));
            boxes *= static_cast<std::size_t>(pairs.cells[k]);
        }
        std::vector<int> starts(boxes + 1, 0), of(atoms), order(atoms);
        for (std::size_t i = 0; i < atoms; ++i) {
            std::size_t box = 0;
            for (int k = 0; k < 3; ++k)
                box = box * static_cast<std::size_t>(pairs.cells[k]) +
                      static_cast<std::size_t>(std::min(
                          static_cast<int>(fractional_host_[3 * i + static_cast<std::size_t>(k)] * pairs.cells[k]),
                          pairs.cells[k] - 1));
            of[i] = static_cast<int>(box);
            ++starts[box + 1];
        }
        std::partial_sum(starts.begin(), starts.end(), starts.begin());
        std::vector<int> next(starts.begin(), starts.end() - 1);
        std::vector<double> sorted(3 * atoms), charges(atoms);
        for (std::size_t i = 0; i < atoms; ++i) {
            const auto at = static_cast<std::size_t>(next[static_cast<std::size_t>(of[i])]++);
            order[at] = static_cast<int>(i);
            charges[at] = charges_host_[i];
            for (std::size_t k = 0; k < 3; ++k) sorted[3 * at + k] = fractional_host_[3 * i + k];
        }
        starts_.assign(starts.data(), starts.size());
        order_.assign(order.data(), atoms);
        sorted_.assign(sorted.data(), 3 * atoms);
        sorted_charges_.assign(charges.data(), atoms);
        forces_.reserve(3 * atoms);
        backend_.run(3 * atoms, Zero{forces_.data()});
        std::copy(cell_.begin(), cell_.end(), pairs.cell);
        pairs.starts = starts_.data();
        pairs.fractional = sorted_.data();
        pairs.charges = sorted_charges_.data();
        pairs.order = order_.data();
        pairs.split = split_;
        pairs.radius = radius_;
        pairs.forces = forces_.data();
        const auto near = backend_.template sum<7>(atoms, pairs);
        double squares = 0.0;
        for (const double z : charges_host_) squares += z * z;
        const double uniform = kPi * electrons_ * electrons_ / (2.0 * grid_.volume * split_);
        ion_energy_ = waves[0] + near[0] - std::sqrt(split_ / kPi) * squares - uniform;
        for (std::size_t k = 0; k < 6; ++k) ion_strain_[k] = waves[k + 1] + near[k + 1] + (k < 3 ? uniform : 0.0);
        ions_ = true;
    }

    void start(int order) {
        double norm;
        if (order > 0) {
            if (kept_[0].size() != grid_.points) throw std::logic_error("no phi was kept");
            norm = backend_.template sum<1>(grid_.points, Extrapolate{kept_[0].data(), kept_[1].data(),
                                                                      kept_[2].data(), phi_.data(), order})[0];
        } else {
            spread(-1, spectrum_.data());
            backend_.run(grid_.spectrum, StartWaves{grid_, splines_, spectrum_.data()});
            fft_.inverse(spectrum_.data(), phi_.data());
            norm = backend_.template sum<1>(grid_.points, Root{phi_.data(), 1e-12})[0];
        }
        backend_.run(grid_.points, Scale{phi_.data(), std::sqrt(electrons_ / (norm * volume_element()))});
    }

    // the energy of phi without the ions, its parts, mu, and (H - mu) phi in the residual
    double evaluate(Parts& parts, double& level) {
        const std::size_t n = grid_.points, waves = grid_.spectrum;
        double *phi = phi_.data(), *v = potential_.data(), *h = residual_.data(), *c = spectrum_.data();
        backend_.run(n, Square{phi, v});
        fft_.forward(v, c);
        parts.hartree = backend_.template sum<1>(waves, HartreeStep{grid_, c})[0];
        fft_.inverse(c, v);
        LocalStep local{local_, phi, external_.data(), v, {nullptr, nullptr, nullptr}};
        double* kinetic = c;
        if (local_.gradient()) {
            kinetic = second_.data();
            fft_.forward(phi, kinetic);
            for (int k = 0; k < 3; ++k) {
                backend_.run(waves, GradientWave{grid_, kinetic, c, k});
                fft_.inverse(c, gradient_[k].data());
                local.grad[k] = gradient_[k].data();
            }
        }
        const auto sums = backend_.template sum<4>(n, local);
        parts.external = sums[0] * volume_element();
        parts.local = sums[1] * volume_element();
        parts.exchange_correlation = sums[2] * volume_element();
        parts.heat = sums[3] * volume_element();
        if (!local_.gradient()) fft_.forward(phi, kinetic);
        parts.gradient = backend_.template sum<1>(waves, KineticStep{grid_, kinetic, weight_})[0];
        if (local_.gradient())
            for (int k = 0; k < 3; ++k) {
                fft_.forward(gradient_[k].data(), c);
                backend_.run(waves, FluxStep{grid_, c, kinetic, k});
            }
        fft_.inverse(kinetic, h);
        level = backend_.template sum<1>(n, PotentialStep{phi, v, h, nonlocal_})[0];
        parts.nonlocal = 0.0;
        if (extended_) {
            const auto [reference, powers] = extended_reference();
            fft_.forward(v, c);
            const auto [energy, slope] = backend_.template sum<2>(
                waves, ExtendedKernelStep{.grid = grid_, .diameter = 2.0 * std::cbrt(kThreePi2 * reference), .c = c});
            parts.nonlocal = energy;
            fft_.inverse(c, v);
            const double by = slope / (reference * powers);
            level = backend_.template sum<1>(
                n, ExtendedStep{.phi = phi, .v = v, .h = h, .by = by, .reference = reference})[0];
        } else if (nonlocal_) {
            fft_.forward(v, c);
            parts.nonlocal = backend_.template sum<1>(waves, KernelStep{grid_, lindhard_.data(), c})[0];
            fft_.inverse(c, v);
            level = backend_.template sum<1>(n, NonlocalStep{phi, v, h})[0];
        }
        if (carter_) {
            double* const g[3] = {gradient_[0].data(), gradient_[1].data(), gradient_[2].data()};
            for (const double exponent : {kAlpha, kBeta}) {
                for (int k = 0; k < 3; ++k) carter_field(exponent, k, g[k]);
                backend_.run(waves, CarterStep{grid_, lindhard_.data(), kernel_.data(), {g[0], g[1], g[2]}});
                parts.nonlocal = 0.0;  // the same from both sides
                for (int k = 0; k < 3; ++k) {
                    fft_.inverse(g[k], v);
                    const auto both = backend_.template sum<2>(
                        n, CarterPotential{phi, v, h, response_.density, kAlpha + kBeta - exponent, k});
                    level = both[0];
                    parts.nonlocal += both[1] * volume_element();
                }
            }
        }
        level *= volume_element() / electrons_;
        backend_.run(n, Subtract{phi, h, level});
        return parts.total();
    }

    // the transform of n^exponent (1, theta, theta^2 / 2)
    void carter_field(double exponent, int order, double* spectrum) {
        backend_.run(grid_.points,
                     CarterField{phi_.data(), potential_.data(), response_.density, exponent, order});
        fft_.forward(potential_.data(), spectrum);
    }

    // x to its product with the inverse of the response of the uniform gas, or with
    // vacuum of one that follows the density
    void precondition(double* x) {
        double* const g = spectrum_.data();
        fft_.forward(x, g);
        if (!screened_) {
            backend_.run(grid_.spectrum, Precondition{response_, g});
            fft_.inverse(g, x);
            return;
        }
        const std::size_t n = grid_.points, waves = grid_.spectrum;
        const Screen screen{response_};
        double *r = potential_.data(), *u = second_.data(), *c = x;
        const double a = 1.0 / static_cast<double>(n), *phi = phi_.data();
        auto through = [&](double* spectrum, double* out) {  // the transform of phi times a spectrum
            fft_.inverse(spectrum, r);
            backend_.run(n, Times{phi, r, a});
            fft_.forward(r, out);
        };
        backend_.run(waves, ScreenWaves{screen, g, c});
        through(c, u);
        backend_.run(waves, ScreenInner{screen, u, c});
        through(c, c);
        backend_.run(2 * waves, Subtract{c, g, 1.0});
        backend_.run(waves, ScreenWaves{screen, g, c});
        through(c, c);
        backend_.run(waves, ScreenOuter{screen, u, c});
        through(c, c);
        backend_.run(2 * waves, Subtract{c, g, -1.0});
        backend_.run(waves, ScreenWaves{screen, g, g});
        fft_.inverse(g, x);
        backend_.run(n, Scale{x, a});
    }

    double estimate() {
        fft_.forward(residual_.data(), spectrum_.data());
        return backend_.template sum<1>(grid_.spectrum, Estimate{response_, spectrum_.data()})[0];
    }

    // the direction of L-BFGS in direction_, along the sphere; its product with
    // the residual and its length
    void direction(const std::vector<int>& used, const std::array<double, kHistory>& over, double& slope,
                   double& length) {
        const std::size_t n = grid_.points;
        double* const d = direction_.data();
        const double element = volume_element();
        const int count = static_cast<int>(used.size());
        auto s = [&](int k) { return history_[2 * used[static_cast<std::size_t>(k)]].data(); };
        auto y = [&](int k) { return history_[2 * used[static_cast<std::size_t>(k)] + 1].data(); };
        auto rho = [&](int k) { return over[static_cast<std::size_t>(used[static_cast<std::size_t>(k)])]; };
        std::array<double, kHistory> a{};
        backend_.run(n, Copy{residual_.data(), d});
        if (count > 0) {
            double product = backend_.template sum<1>(n, AddHistory{d, nullptr, s(count - 1), 0.0})[0];
            for (int k = count - 1; k >= 0; --k) {
                a[static_cast<std::size_t>(k)] = rho(k) * element * product;
                product = backend_.template sum<1>(
                    n, AddHistory{d, y(k), k > 0 ? s(k - 1) : nullptr, -a[static_cast<std::size_t>(k)]})[0];
            }
        }
        precondition(d);
        if (count > 0) {
            double product = backend_.template sum<1>(n, AddHistory{d, nullptr, y(0), 0.0})[0];
            for (int k = 0; k < count; ++k) {
                const double b = a[static_cast<std::size_t>(k)] - rho(k) * element * product;
                product = backend_.template sum<1>(n, AddHistory{d, s(k), k + 1 < count ? y(k + 1) : nullptr, b})[0];
            }
        }
        const double along = backend_.template sum<1>(n, Product{phi_.data(), d})[0] * element / electrons_;
        const auto sums = backend_.template sum<2>(n, Direction{phi_.data(), residual_.data(), d, along});
        slope = sums[0] * element;
        length = std::sqrt(sums[1] * element);
    }

    Options options_;
    std::vector<Species> species_;
    B backend_;
    typename B::Fft fft_;
    Grid grid_;
    Local local_;
    Response response_{};
    CarterTable carter_table_;
    bool nonlocal_ = false, extended_ = false, carter_ = false, screened_ = false, ions_ = false;
    double weight_ = 1.0, electrons_ = 0.0, fermi_ = 0.0, split_ = 0.0, radius_ = 0.0;
    std::array<double, 9> cell_{}, waves_of_{};
    std::vector<double> fractional_host_, charges_host_;
    std::vector<int> kinds_host_;
    std::vector<std::size_t> offsets_;
    double ion_energy_ = 0.0;
    std::array<double, 6> ion_strain_{};
    int transforms_ = 0;
    Splines splines_{};
    typename B::template Array<double> phi_, external_, direction_, residual_, potential_, spectrum_, lindhard_;
    typename B::template Array<double> second_, gradient_[3], kernel_, table_, tables_, inverse_;
    typename B::template Array<double> fractional_, charges_, sorted_, sorted_charges_, forces_;
    typename B::template Array<int> kinds_, starts_, order_;
    typename B::template Array<float> history_[2 * kHistory], kept_[3];
};

}  // namespace mdapy::dft::orbital_free
