// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// mdapy._cuda: the atoms, neighbor lists and potentials of MDAPY on an NVIDIA
// GPU. Built only with the CUDA toolkit (CMake option MDAPY_CUDA). With HIP
// for AMD GPUs (CMake option MDAPY_HIP) the same module is named _hip.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bindings/control.h"
#include "bindings/detector.h"
#include "bindings/diffraction_contrast.h"
#include "bindings/field_evaporation.h"
#include "bindings/multislice.h"
#include "bindings/positron.h"
#include "bindings/scattering.h"
#include "bindings/spins.h"
#include "cuda/cuda.h"
#include "cuda/detector.h"
#include "cuda/diffraction_contrast.h"
#include "cuda/field_evaporation.h"
#include "cuda/measured_scattering.h"
#include "cuda/multislice.h"
#include "cuda/positron.h"
#include "cuda/phonons.h"
#include "cuda/spin_monte_carlo.h"
#include "monte_carlo/nothing.h"

namespace nb = nanobind;

namespace {

using mdapy::cuda::Atoms;
using mdapy::cuda::Box;
using mdapy::cuda::ElectronGrid;
using mdapy::cuda::Move;
using mdapy::cuda::Neighbors;
using mdapy::cuda::Supercell;
using mdapy::cuda::Potential;
using mdapy::cuda::Precision;
using mdapy::cuda::ScatteringPotential;

using Positions = nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Species = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Matrix = nb::ndarray<const double, nb::shape<3, 3>, nb::c_contig, nb::device::cpu>;
using Vector = nb::ndarray<const double, nb::shape<3>, nb::c_contig, nb::device::cpu>;
using Table = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Flat = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Array = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using Masses = Flat;
using Ids = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Movable = nb::ndarray<const bool, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Mask = nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Indices = nb::ndarray<const mdapy::index_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Shifts = nb::ndarray<const std::int8_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;

template <class T>
nb::object new_array(std::initializer_list<std::size_t> dims, T*& data) {
    std::size_t size = 1;
    for (const std::size_t d : dims) size *= d;
    data = new T[size];
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    return nb::ndarray<nb::numpy, T>(data, dims.size(), dims.begin(), owner).cast();
}

Box make_box(Matrix h, Vector lo, std::array<bool, 3> pbc) {
    Box box{};
    for (int k = 0; k < 9; ++k) box.h[k] = h.data()[k];
    for (int k = 0; k < 3; ++k) {
        box.lo[k] = lo.data()[k];
        box.pbc[k] = pbc[static_cast<std::size_t>(k)];
    }
    return box;
}

// The grid of the electrons of a two-temperature model.
ElectronGrid electron_grid(Vector lo, Vector step, std::array<int, 3> cells) {
    ElectronGrid g{};
    for (int d = 0; d < 3; ++d) {
        const auto k = static_cast<std::size_t>(d);
        if (cells[k] < 1 || !(step.data()[d] > 0.0)) {
            throw std::invalid_argument("a grid of positive cells and steps");
        }
        g.lo[d] = lo.data()[d];
        g.step[d] = step.data()[d];
        g.cells[d] = cells[k];
    }
    return g;
}

// Memory of the device that MPI reads or writes, not owned.
struct DeviceBytes {
    std::uintptr_t data;
    std::size_t bytes;
};

Precision precision_of(const std::string& name) {
    if (name == "mixed") return Precision::Mixed;
    if (name == "double") return Precision::Double;
    throw std::invalid_argument("precision must be mixed or double, not " + name);
}

// The mask of n atoms for the Monte Carlo of swaps, null for none.
const std::uint8_t* mask_of(const std::optional<Mask>& mask, std::size_t n) {
    if (!mask) return nullptr;
    if (mask->shape(0) != n) throw std::invalid_argument("the mask does not fit the atoms");
    return reinterpret_cast<const std::uint8_t*>(mask->data());
}

// The tables of an EAM potential, as mdapy._core takes them.
mdapy::calculators::EamPotential eam_of(Table embedding, Table density, Table pair, double drho,
                                        double dr, double cutoff, double rho_max) {
    if (pair.shape(1) != density.shape(1)) {
        throw std::invalid_argument("inconsistent EAM tables");
    }
    return mdapy::calculators::make_eam_potential(
        embedding.data(), static_cast<int>(embedding.shape(0)),
        static_cast<int>(embedding.shape(1)), density.data(), static_cast<int>(density.shape(0)),
        pair.data(), static_cast<int>(pair.shape(0)), static_cast<int>(density.shape(1)), drho,
        dr, cutoff, rho_max);
}

// The model of a MIRAP file, kept by the calculator so that the file is not read
// for each composition, and that of the elements last asked for (a type of its
// own: mdapy._core has bound MirapModel).
class MirapFile {
public:
    explicit MirapFile(const std::string& path) : full_(mdapy::calculators::read_mirap(path)) {}

    // The model for the elements keep, all of them when empty, its experts
    // merged for the amounts of these.
    mdapy::calculators::MirapModel of(const std::vector<int>& keep,
                                      const std::vector<double>& amount) {
        if (!keep.empty() && keep != keep_) {
            keep_.clear();
            selected_ = mdapy::calculators::select_mirap_types(full_, keep);
            keep_ = keep;
        }
        const mdapy::calculators::MirapModel& model = keep.empty() ? full_ : selected_;
        if (amount.empty()) return model;
        return mdapy::calculators::merge_mirap_experts(model, amount).first;
    }

    const mdapy::calculators::MirapModel& full() const { return full_; }

private:
    mdapy::calculators::MirapModel full_, selected_;
    std::vector<int> keep_;  // the elements of selected_; none: not yet
};

// A model of MirapFile::of for the chains of swaps of a composition.
struct SwapMirap {
    mdapy::calculators::MirapModel model;
};

// The model of a NEP, as mdapy._core.make_nep takes it.
mdapy::calculators::NepModel nep_of(const std::vector<int>& sizes, Flat rc_radial, Flat rc_angular,
                                    Flat w0, Flat b0, Flat w1, double b1, Flat c_radial,
                                    Flat c_angular, Flat q_scaler, Flat zbl) {
    if (sizes.size() != 9) {
        throw std::invalid_argument("a NEP needs 9 sizes");
    }
    const auto flat = [](Flat values) {
        return std::vector<double>(values.data(), values.data() + values.shape(0));
    };
    mdapy::calculators::NepModel model;
    model.types = sizes[0];
    model.n_radial = sizes[1];
    model.n_angular = sizes[2];
    model.k_radial = sizes[3];
    model.k_angular = sizes[4];
    model.l_max = sizes[5];
    model.four_body = sizes[6] != 0;
    model.five_body = sizes[7] != 0;
    model.neurons = sizes[8];
    model.rc_radial = flat(rc_radial);
    model.rc_angular = flat(rc_angular);
    model.w0 = flat(w0);
    model.b0 = flat(b0);
    model.w1 = flat(w1);
    model.b1 = b1;
    model.c_radial = flat(c_radial);
    model.c_angular = flat(c_angular);
    model.q_scaler = flat(q_scaler);
    model.zbl = flat(zbl);
    model.prepare();
    return model;
}

using Integers = nb::ndarray<const std::int64_t, nb::c_contig, nb::device::cpu>;
using Quadruplets = nb::ndarray<const std::int32_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;

// Throws unless an array has a size, and unless its numbers are from 0 to
// limit - 1 where there is a limit.
void check_size(std::size_t size, std::size_t expected, const char* name) {
    if (size != expected) {
        throw std::invalid_argument(std::string("phonon scattering: the size of ") + name);
    }
}
void check_indices(const Integers& values, std::int64_t limit, const char* name) {
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (values.data()[i] < 0 || values.data()[i] >= limit) {
            throw std::invalid_argument(std::string("phonon scattering: the range of ") + name);
        }
    }
}
void check_offsets(const Integers& values, std::size_t last, const char* name) {
    bool rising = values.size() > 0 && values.data()[0] == 0;
    for (std::size_t i = 1; i < values.size(); ++i) rising &= values.data()[i] >= values.data()[i - 1];
    if (!rising || static_cast<std::size_t>(values.data()[values.size() - 1]) != last) {
        throw std::invalid_argument(std::string("phonon scattering: the range of ") + name);
    }
}

// PhononScattering of the arrays that the kernels of the processor take
// (bindings/analysis.cpp), complex numbers as pairs; star (steps, corners,
// times, same) or sigma; quartic (bonds, terms, changes, sigma) for four
// phonons; layout (slots, turns, roots) for the collision matrix.
std::unique_ptr<mdapy::cuda::PhononScattering> make_phonon_scattering(
    Array frequencies, Array vectors, Array occupations, Integers irreducible, double live,
    double degenerate, Integers counts, const nb::dict& bonds, const nb::dict& terms,
    const std::optional<nb::dict>& star, double sigma, const std::optional<Array>& variances,
    const std::optional<nb::tuple>& layout, double scale, std::int64_t most,
    const std::string& precision, const std::optional<nb::dict>& quartic) {
    const auto ints = [](const nb::handle& h) { return nb::cast<Integers>(h); };
    const auto doubles = [](const nb::handle& h) { return nb::cast<Array>(h); };
    if (frequencies.ndim() != 2 || occupations.ndim() != 3 || counts.size() != 3) {
        throw std::invalid_argument("phonon scattering: the shape of the arrays");
    }
    const std::size_t points = frequencies.shape(0), b = frequencies.shape(1), n = b / 3;
    const std::int64_t* c = counts.data();
    if (n < 1 || b % 3 != 0 || c[0] < 1 || c[1] < 1 || c[2] < 1 ||
        static_cast<std::size_t>(c[0] * c[1] * c[2]) != points) {
        throw std::invalid_argument("phonon scattering: the mesh or the modes");
    }
    check_size(vectors.size(), 2 * points * b * b, "vectors");
    check_size(occupations.size(), occupations.shape(0) * points * b, "occupations");
    check_indices(irreducible, static_cast<std::int64_t>(points), "irreducible");
    const Integers pairs = ints(bonds["pair_offsets"]), steps = ints(bonds["steps"]);
    const Integers offsets = ints(terms["offsets"]), atoms = ints(terms["atoms"]);
    const Integers cells = ints(terms["cells"]);
    const Array values = doubles(terms["values"]);
    check_size(pairs.size(), n * n + 1, "pair_offsets");
    check_offsets(pairs, steps.size() / 3, "pair_offsets");
    check_size(offsets.size(), steps.size() / 3 + 1, "offsets");
    check_offsets(offsets, atoms.size(), "offsets");
    check_indices(atoms, static_cast<std::int64_t>(n), "atoms");
    check_size(cells.size(), 3 * atoms.size(), "cells");
    check_size(values.size(), 27 * atoms.size(), "values");
    mdapy::cuda::PhononMesh mesh{};
    mesh.points = static_cast<std::int64_t>(points);
    mesh.modes = static_cast<std::int64_t>(b);
    mesh.frequencies = frequencies.data();
    mesh.vectors = reinterpret_cast<const std::complex<double>*>(vectors.data());
    mesh.live = live;
    mesh.degenerate = degenerate;
    mesh.bonds = {static_cast<std::int64_t>(n), {c[0], c[1], c[2]}, pairs.data(), steps.data()};
    mesh.terms = {offsets.data(), atoms.data(), cells.data(), values.data()};
    mdapy::analysis::TetrahedronStar tetrahedra{};
    std::optional<Integers> star_steps, corners;
    std::optional<Array> star_times;
    if (star) {
        star_steps = ints((*star)["steps"]);
        corners = ints((*star)["corners"]);
        star_times = doubles((*star)["times"]);
        check_size(corners->size(), 4 * star_times->size(), "corners");
        check_indices(*corners, static_cast<std::int64_t>(star_steps->size() / 3), "corners");
        tetrahedra = {{c[0], c[1], c[2]},
                      star_steps->data(),
                      static_cast<std::int64_t>(star_steps->size() / 3),
                      corners->data(),
                      star_times->data(),
                      static_cast<std::int64_t>(star_times->size())};
        mesh.star = &tetrahedra;
        mesh.same = nb::cast<double>((*star)["same"]);
    } else if (!(sigma > 0.0)) {
        throw std::invalid_argument("phonon scattering: sigma or tetrahedra");
    }
    mesh.sigma = sigma;
    mesh.temperatures = static_cast<std::int64_t>(occupations.shape(0));
    mesh.occupations = occupations.data();
    mesh.slots = static_cast<std::int64_t>(irreducible.size());
    mesh.irreducible = irreducible.data();
    if (variances) {
        check_size(variances->size(), n, "variances");
        mesh.variances = variances->data();
    }
    mdapy::cuda::CollisionLayout matrix{};
    std::optional<Integers> slots;
    std::optional<Array> turns, roots;
    if (layout) {
        slots = ints((*layout)[0]);
        turns = doubles((*layout)[1]);
        roots = doubles((*layout)[2]);
        check_size(slots->size(), points, "slots");
        check_indices(*slots, mesh.slots, "slots");
        check_size(turns->size(), 9 * points, "turns");
        check_size(roots->size(), irreducible.size(), "roots");
        matrix = {slots->data(), turns->data(), roots->data()};
    }
    mdapy::cuda::PhononQuartic fourth{};
    if (quartic) {
        // the dictionaries keep the arrays
        const auto bond = nb::cast<nb::dict>((*quartic)["bonds"]);
        const auto term = nb::cast<nb::dict>((*quartic)["terms"]);
        const Integers offsets4 = ints(bond["pair_offsets"]), steps4 = ints(bond["steps"]);
        const Integers triples = ints(term["bond_offsets"]), seconds = ints(term["seconds"]);
        const Integers moves = ints(term["steps"]), sets = ints(term["set_offsets"]);
        const Integers atoms4 = ints(term["atoms"]), cells4 = ints(term["cells"]);
        const Array values4 = doubles(term["values"]);
        check_size(offsets4.size(), n * n + 1, "pair_offsets");
        check_offsets(offsets4, steps4.size() / 3, "pair_offsets");
        check_size(triples.size(), steps4.size() / 3 + 1, "bond_offsets");
        check_offsets(triples, seconds.size(), "bond_offsets");
        check_indices(seconds, static_cast<std::int64_t>(n), "seconds");
        check_size(moves.size(), 3 * seconds.size(), "steps");
        check_size(sets.size(), seconds.size() + 1, "set_offsets");
        check_offsets(sets, atoms4.size(), "set_offsets");
        check_indices(atoms4, static_cast<std::int64_t>(n), "atoms");
        check_size(cells4.size(), 3 * atoms4.size(), "cells");
        check_size(values4.size(), 81 * atoms4.size(), "values");
        fourth.bonds = {static_cast<std::int64_t>(n), {c[0], c[1], c[2]}, offsets4.data(),
                        steps4.data()};
        fourth.terms = {triples.data(), seconds.data(), moves.data(),  sets.data(),
                        atoms4.data(),  cells4.data(),  values4.data()};
        if (!(*quartic)["changes"].is_none()) {
            const Array changes = doubles((*quartic)["changes"]);
            check_size(changes.size(), 4 * points * b, "changes");
            fourth.changes = changes.data();
        }
        fourth.sigma = nb::cast<double>((*quartic)["sigma"]);
        if (!(fourth.sigma > 0.0)) {
            throw std::invalid_argument("phonon scattering: the widths of four phonons");
        }
        mesh.quartic = &fourth;
    }
    const bool single = precision_of(precision) == Precision::Mixed;
    nb::gil_scoped_release release;
    return std::make_unique<mdapy::cuda::PhononScattering>(mesh, layout ? &matrix : nullptr,
                                                           scale, most, single);
}

// As those of mdapy._core.analysis.
// The pictures of a flat detector: a plan is the dict of HeldPlan. Progress is
// reported, and a cancelled token seen, between the kernels.
using DetectorInts = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using DetectorNumbers = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using DetectorPlaces = nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using DetectorSums = nb::ndarray<double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <class Real>
void bind_detector(nb::module_& m, const char* name) {
    namespace b = mdapy::bindings;
    using Picture = mdapy::cuda::DetectorPicture<Real>;
    nb::class_<Picture>(m, name)
        .def(nb::new_([](nb::dict settings, std::array<double, 3> scale, std::array<std::int64_t, 3> low,
                         std::array<std::int64_t, 3> inner, std::array<std::int64_t, 3> count,
                         DetectorPlaces fractional, DetectorNumbers strength, DetectorInts first,
                         std::array<int, 3> grid, std::array<int, 3> half, std::vector<DetectorNumbers> factors,
                         int width, double beta) {
                 const b::HeldPlan held(settings);
                 held.check_atoms(first.data(), first.shape(0), fractional.shape(0), strength.shape(0));
                 if (strength.shape(0) == 0 || factors.size() != 3) {
                     throw std::invalid_argument("detector: the atoms and the factors of three axes");
                 }
                 mdapy::cuda::DetectorAtoms atoms{};
                 atoms.fractional = fractional.data();
                 atoms.strength = strength.data();
                 atoms.first = first.data();
                 atoms.width = width;
                 atoms.beta = beta;
                 for (std::size_t a = 0; a < 3; ++a) {
                     atoms.grid[a] = grid[a];
                     atoms.half[a] = half[a];
                     if (half[a] < 0 || factors[a].shape(0) != 2 * static_cast<std::size_t>(half[a]) + 1 ||
                         2 * static_cast<std::int64_t>(half[a]) + 1 < inner[a] + width + 2) {
                         throw std::invalid_argument("detector: the modes of a tile");
                     }
                     atoms.factors[a] = factors[a].data();
                 }
                 const auto tiles = b::detector_tiles(scale.data(), low.data(), inner.data(), count.data());
                 nb::gil_scoped_release release;
                 return std::make_unique<Picture>(held.plan, tiles, atoms);
             }),
             nb::arg("plan"), nb::arg("scale"), nb::arg("low"), nb::arg("inner"), nb::arg("count"),
             nb::arg("fractional"), nb::arg("strength"), nb::arg("first"), nb::arg("grid"), nb::arg("half"),
             nb::arg("factors"), nb::arg("width"), nb::arg("beta"))
        .def(
            "mark",
            [](const Picture& p, nb::ndarray<std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> marks,
               nb::handle progress) {
                b::run_released([&](const mdapy::Control& control) { p.mark(marks.data(), control); }, progress,
                                nullptr);
            },
            nb::arg("marks"), nb::arg("progress").none() = nb::none())
        .def(
            "add",
            [](Picture& p, std::array<std::int64_t, 3> tile, std::array<std::int64_t, 3> middle, nb::handle progress) {
                b::run_released([&](const mdapy::Control& control) { p.add(tile.data(), middle.data(), control); },
                                progress, nullptr);
            },
            nb::arg("tile"), nb::arg("middle"), nb::arg("progress").none() = nb::none())
        .def(
            "intensity", [](const Picture& p, DetectorSums out) { p.intensity(out.data()); }, nb::arg("out"),
            nb::call_guard<nb::gil_scoped_release>());
}

template <class Real>
void bind_few_beams(nb::module_& m, const char* name) {
    namespace b = mdapy::bindings;
    using Kernel = mdapy::cuda::FewBeams<Real>;
    using Held = b::HeldBeams<Kernel>;
    nb::class_<Held>(m, name)
        .def(nb::new_([](nb::dict settings) {
                 return b::held_beams<Kernel>(settings, [](const mdapy::analysis::BeamSample& s) {
                     return std::make_unique<Kernel>(s);
                 });
             }),
             nb::arg("settings"))
        .def("start", [](Held& h) { h.kernel->start(); })
        .def(
            "advance",
            [](Held& h, int first, int count, nb::handle) {
                nb::gil_scoped_release release;
                h.kernel->advance(first, count);
            },
            nb::arg("first"), nb::arg("count"), nb::arg("cancel").none() = nb::none())
        .def("spectra", [](const Held& h) { return b::beam_spectra<Real>(*h.kernel); });
}

// As those of mdapy._core.analysis; cancel is for the caller, between the calls.
template <class Real>
void bind_multislice(nb::module_& m, const char* name) {
    namespace b = mdapy::bindings;
    using Kernel = mdapy::cuda::Multislice<Real>;
    nb::class_<Kernel>(m, name)
        .def(nb::new_([](int nx, int ny, b::Two size, double wavelength, b::Two tilt, double step,
                         b::Indices1 limits, b::Table phases,
                         double radius, int width, double beta, const b::PartTables& slow, const b::PartTables& rest, const b::Bonds& bonds,
                         b::Reals x, b::Reals y, b::Reals weights, b::Offsets1 offsets, int wave_nx, int wave_ny, b::Indices1 wave_limits) {
                 return std::make_unique<Kernel>(b::slice_sample(
                     nx, ny, size, wavelength, tilt, step, limits, phases, radius,
                     width, beta, slow, rest, bonds, x, y, weights, offsets, wave_nx, wave_ny,
                     wave_limits));
             }),
             nb::kw_only(), nb::arg("nx"), nb::arg("ny"), nb::arg("size"),
             nb::arg("wavelength"), nb::arg("tilt"), nb::arg("step"), nb::arg("limits"),
             nb::arg("phases"), nb::arg("radius"), nb::arg("width"),
             nb::arg("beta"), nb::arg("slow"), nb::arg("rest"), nb::arg("bonds"),
             nb::arg("x"), nb::arg("y"), nb::arg("weights"), nb::arg("offsets"), nb::arg("wave_nx"),
             nb::arg("wave_ny"), nb::arg("wave_limits"))
        .def(
            "load",
            [](Kernel& k, int first, int count, nb::handle) {
                nb::gil_scoped_release release;
                k.load(first, count);
            },
            nb::arg("first"), nb::arg("count"), nb::arg("cancel").none() = nb::none())
        .def(
            "start",
            [](Kernel& k, b::Spectra<Real> spectra) {
                if (spectra.shape(1) != k.rows() || spectra.shape(2) != k.columns()) {
                    throw std::invalid_argument("multislice: the shape of the spectra");
                }
                nb::gil_scoped_release release;
                k.start(static_cast<std::int64_t>(spectra.shape(0)), spectra.data());
            },
            nb::arg("spectra"))
        .def(
            "propagate",
            [](Kernel& k, int first, int count, nb::handle) {
                nb::gil_scoped_release release;
                k.propagate(first, count);
            },
            nb::arg("first"), nb::arg("count"), nb::arg("cancel").none() = nb::none())
        .def(
            "probes",
            [](Kernel& k, b::OneSpectrum<Real> spectrum, b::Pairs places, b::Corners corners) {
                b::check_probes(k, k.points_x(), k.points_y(), spectrum.shape(0), spectrum.shape(1),
                                places, corners);
                nb::gil_scoped_release release;
                k.probes(static_cast<std::int64_t>(places.shape(0)), spectrum.data(), places.data(),
                         corners.data());
            },
            nb::arg("spectrum"), nb::arg("places"), nb::arg("corners"))
        .def(
            "detect",
            [](const Kernel& k, b::Weights weights) {
                if (weights.shape(1) != k.rows() || weights.shape(2) != k.columns()) {
                    throw std::invalid_argument("multislice: the shape of the detectors");
                }
                double* values;
                nb::object out = new_array<double>(
                    {static_cast<std::size_t>(k.count()), weights.shape(0)}, values);
                nb::gil_scoped_release release;
                k.detect(static_cast<std::int64_t>(weights.shape(0)), weights.data(), values);
                return out;
            },
            nb::arg("weights"))
        .def("hold", &Kernel::hold, nb::arg("beams"), nb::arg("stops"))
        .def(
            "keep",
            [](Kernel& k, std::int64_t stop, std::int64_t first, nb::handle) {
                nb::gil_scoped_release release;
                k.keep(stop, first);
            },
            nb::arg("stop"), nb::arg("first"), nb::arg("cancel").none() = nb::none())
        .def(
            "combine",
            [](const Kernel& k, std::int64_t stop, b::Indices1 columns, b::Indices1 rows,
               b::Amplitudes amplitudes, b::Turns along_x, b::Turns along_y,
               b::Weights weights, b::Places places, nb::handle) {
                const mdapy::analysis::BeamSum sum =
                    b::beam_sum(k, columns, rows, amplitudes, along_x, along_y, weights, places);
                double* signals;
                float* patterns;
                const std::size_t ny = along_y.shape(0), nx = along_x.shape(0);
                nb::object out = new_array<double>({ny, nx, weights.shape(0)}, signals);
                nb::object seen = new_array<float>({static_cast<std::size_t>(sum.kept), ny, nx}, patterns);
                {
                    nb::gil_scoped_release release;
                    k.combine(stop, sum, signals, patterns);
                }
                return nb::make_tuple(out, seen);
            },
            nb::arg("stop"), nb::arg("columns"), nb::arg("rows"), nb::arg("amplitudes"), nb::arg("along_x"),
            nb::arg("along_y"), nb::arg("weights"), nb::arg("places"), nb::arg("cancel").none() = nb::none())
        .def("spectra", [](const Kernel& k) {
            std::complex<Real>* values;
            nb::object out = new_array<std::complex<Real>>(
                {static_cast<std::size_t>(k.count()), k.rows(), k.columns()}, values);
            nb::gil_scoped_release release;
            k.spectra(values);
            return out;
        });
}

}  // namespace

#ifndef MDAPY_GPU_MODULE
#define MDAPY_GPU_MODULE _cuda
#endif

NB_MODULE(MDAPY_GPU_MODULE, m) {
    nb::exception<mdapy::cuda::NotFinite>(m, "NotFinite");
    m.def("device_name", &mdapy::cuda::device_name);
    m.def("device_count", &mdapy::cuda::device_count);
    m.def("use_device", &mdapy::cuda::use_device, nb::arg("device"));
    m.def("device_properties", [] {
        const mdapy::cuda::DeviceProperties p = mdapy::cuda::device_properties();
        nb::dict out;
        out["name"] = p.name;
        out["uuid"] = p.uuid;
        out["memory"] = p.memory;
        out["compute_capability"] = nb::make_tuple(p.major, p.minor);
        out["multiprocessors"] = p.multiprocessors;
        return out;
    });
    m.def("device_memory", [] {
        const mdapy::cuda::DeviceMemory memory = mdapy::cuda::device_memory();
        nb::dict out;
        out["free"] = memory.free;
        out["total"] = memory.total;
        out["held"] = memory.held;
        out["refused"] = memory.refused;
        return out;
    });
    m.def("share_memory", &mdapy::cuda::share_memory, nb::arg("free"), nb::arg("held"),
          nb::arg("processes"));
    m.def("_refuse_beyond", &mdapy::cuda::refuse_beyond, nb::arg("bytes"));

    nb::class_<Atoms>(m, "Atoms")
        .def(nb::init<std::int64_t>(), nb::arg("n"))
        .def_prop_ro("size", &Atoms::size)
        .def("set_owned", &Atoms::set_owned, nb::arg("owned"))
        .def_prop_ro("owned", &Atoms::owned)
        .def(
            "set_ids",
            [](Atoms& a, Ids ids) {
                if (static_cast<std::int64_t>(ids.shape(0)) != a.size()) {
                    throw std::invalid_argument("one id per atom");
                }
                a.set_ids(ids.data());
            },
            nb::arg("ids"))
        .def("clear_ids", [](Atoms& a) { a.set_ids(nullptr); })
        .def("ids",
             [](const Atoms& a) {
                 std::int64_t* data;
                 nb::object out = new_array({static_cast<std::size_t>(a.size())}, data);
                 a.get_ids(data);
                 return out;
             })
        .def("settle", &Atoms::settle)
        .def("truncate", &Atoms::truncate, nb::arg("count"))
        .def_static("row_bytes", &Atoms::row_bytes)
        .def(
            "wrap",
            [](Atoms& a, Matrix h, Vector lo, std::array<bool, 3> pbc) {
                a.wrap(h.data(), lo.data(), pbc.data());
            },
            nb::arg("h"), nb::arg("lo"), nb::arg("pbc"))
        .def(
            "set_species",
            [](Atoms& a, Species species) {
                if (static_cast<std::int64_t>(species.shape(0)) != a.size()) {
                    throw std::invalid_argument("one species per atom");
                }
                a.set_species(species.data());
            },
            nb::arg("species"))
        .def(
            "set_positions",
            [](Atoms& a, Positions positions) {
                if (static_cast<std::int64_t>(positions.shape(0)) != a.size()) {
                    throw std::invalid_argument("one position per atom");
                }
                a.set_positions(positions.data());
            },
            nb::arg("positions"))
        .def("positions",
             [](const Atoms& a) {
                 double* data;
                 nb::object out = new_array({static_cast<std::size_t>(a.size()), 3}, data);
                 a.get_positions(data);
                 return out;
             })
        .def("forces",
             [](const Atoms& a) {
                 double* data;
                 nb::object out = new_array({static_cast<std::size_t>(a.size()), 3}, data);
                 a.get_forces(data);
                 return out;
             })
        .def("energies",
             [](const Atoms& a) {
                 double* data;
                 nb::object out = new_array({static_cast<std::size_t>(a.size())}, data);
                 a.get_energies(data);
                 return out;
             })
        .def("virials",
             [](const Atoms& a) {
                 double* data;
                 nb::object out =
                     new_array({static_cast<std::size_t>(a.size()), 3, 3}, data);
                 a.get_virials(data);
                 return out;
             })
        .def(
            "set_masses",
            [](Atoms& a, Masses masses) {
                if (static_cast<std::int64_t>(masses.shape(0)) != a.size()) {
                    throw std::invalid_argument("one mass per atom");
                }
                a.set_masses(masses.data());
            },
            nb::arg("masses"))
        .def(
            "change_masses",
            [](Atoms& a, Masses masses, bool free) {
                if (static_cast<std::int64_t>(masses.shape(0)) != a.size()) {
                    throw std::invalid_argument("one mass per atom");
                }
                a.change_masses(masses.data(), free);
            },
            nb::arg("masses"), nb::arg("free"))
        .def(
            "set_velocities",
            [](Atoms& a, Positions velocities) {
                if (static_cast<std::int64_t>(velocities.shape(0)) != a.size()) {
                    throw std::invalid_argument("one velocity per atom");
                }
                a.set_velocities(velocities.data());
            },
            nb::arg("velocities"))
        .def(
            "set_forces",
            [](Atoms& a, Positions forces) {
                if (static_cast<std::int64_t>(forces.shape(0)) != a.size()) {
                    throw std::invalid_argument("one force per atom");
                }
                a.set_forces(forces.data());
            },
            nb::arg("forces"))
        .def("velocities",
             [](const Atoms& a) {
                 double* data;
                 nb::object out = new_array({static_cast<std::size_t>(a.size()), 3}, data);
                 a.get_velocities(data);
                 return out;
             })
        .def(
            "set_spins",
            [](Atoms& a, Positions directions, Flat sizes, Flat rates) {
                const auto n = static_cast<std::size_t>(a.size());
                if (directions.shape(0) != n || sizes.shape(0) != n || rates.shape(0) != n) {
                    throw std::invalid_argument("one magnetic moment per atom");
                }
                a.set_spins(directions.data(), sizes.data(), rates.data());
            },
            nb::arg("directions"), nb::arg("sizes"), nb::arg("rates"))
        .def(
            "set_spin_terms",
            [](Atoms& a, Flat anisotropy, Positions axes,
               std::optional<mdapy::bindings::SpinLongs> offsets,
               std::optional<mdapy::bindings::SpinIndices> neighbors,
               std::optional<Flat> couplings, std::optional<mdapy::bindings::SpinInts> kinds,
               std::optional<mdapy::bindings::SpinTensors> table) {
                const auto n = static_cast<std::size_t>(a.size());
                if (anisotropy.shape(0) != n || axes.shape(0) != n ||
                    offsets.has_value() != neighbors.has_value() ||
                    offsets.has_value() != couplings.has_value() ||
                    kinds.has_value() != table.has_value()) {
                    throw std::invalid_argument("the terms of the moments do not fit the atoms");
                }
                if (!offsets) {
                    a.set_spin_terms(anisotropy.data(), axes.data(), nullptr, 0);
                    return;
                }
                mdapy::bindings::check_bonds(a.size(), *offsets, *neighbors, true);
                const auto rows = static_cast<std::int64_t>(table ? table->shape(0) : 0);
                if (couplings->shape(0) != neighbors->shape(0) ||
                    (kinds && (kinds->shape(0) != neighbors->shape(0) ||
                               !std::all_of(kinds->data(), kinds->data() + kinds->shape(0),
                                            [rows](std::int32_t k) {
                                                return k >= 0 && k < rows;
                                            })))) {
                    throw std::invalid_argument("the terms of the moments do not fit the atoms");
                }
                const mdapy::calculators::SpinBonds bonds{
                    .offsets = offsets->data(),
                    .neighbors = neighbors->data(),
                    .couplings = couplings->data(),
                    .kinds = kinds ? kinds->data() : nullptr,
                    .table = table ? table->data() : nullptr};
                a.set_spin_terms(anisotropy.data(), axes.data(), &bonds, rows);
            },
            nb::arg("anisotropy"), nb::arg("axes"), nb::arg("offsets").none(),
            nb::arg("neighbors").none(), nb::arg("couplings").none(), nb::arg("kinds").none(),
            nb::arg("table").none())
        .def("spins",
             [](const Atoms& a) {
                 double* data;
                 nb::object out = new_array({static_cast<std::size_t>(a.size()), 3}, data);
                 a.get_spins(data);
                 return out;
             })
        .def("spin_sizes",
             [](const Atoms& a) {
                 double* data;
                 nb::object out = new_array({static_cast<std::size_t>(a.size())}, data);
                 a.get_spin_sizes(data);
                 return out;
             })
        .def("spin_fields",
             [](const Atoms& a) {
                 double* data;
                 nb::object out = new_array({static_cast<std::size_t>(a.size()), 3}, data);
                 a.get_spin_fields(data);
                 return out;
             })
        .def(
            "chosen",
            [](Atoms& a, int which, Vector normal, double offset, double reach) {
                const std::vector<double> rows = a.chosen(which, normal.data(), offset, reach);
                double* data;
                nb::object out = new_array({rows.size() / 7, 7}, data);
                std::copy(rows.begin(), rows.end(), data);
                return out;
            },
            nb::arg("which"), nb::arg("normal"), nb::arg("offset"), nb::arg("reach") = 0.0)
        .def(
            "erase",
            [](Atoms& a, Species gone) {
                a.erase(gone.data(), static_cast<std::int64_t>(gone.shape(0)));
            },
            nb::arg("gone"))
        .def(
            "insert",
            [](Atoms& a, Positions positions, Positions velocities, Masses masses,
               Species species, std::int64_t first, std::int32_t groups) {
                const std::size_t count = positions.shape(0);
                if (velocities.shape(0) != count || masses.shape(0) != count ||
                    species.shape(0) != count) {
                    throw std::invalid_argument("a velocity, a mass and a species per atom");
                }
                a.insert(static_cast<std::int64_t>(count), positions.data(), velocities.data(),
                         masses.data(), species.data(), first, groups);
            },
            nb::arg("positions"), nb::arg("velocities"), nb::arg("masses"), nb::arg("species"),
            nb::arg("first"), nb::arg("groups"))
        .def("kick", &Atoms::kick, nb::arg("c"))
        .def("drift", &Atoms::drift, nb::arg("dt"))
        .def("kick_drift", &Atoms::kick_drift, nb::arg("c"), nb::arg("dt"))
        .def("scale", &Atoms::scale, nb::arg("fx"), nb::arg("fy"), nb::arg("fz"))
        .def("shear", &Atoms::shear, nb::arg("half"), nb::arg("yz"), nb::arg("xz"),
             nb::arg("xy"))
        .def(
            "remap",
            [](Atoms& a, Vector old_lo, Matrix old_inverse, Vector lo, Matrix h) {
                a.remap(old_lo.data(), old_inverse.data(), lo.data(), h.data());
            },
            nb::arg("old_lo"), nb::arg("old_inverse"), nb::arg("lo"), nb::arg("h"))
        .def("langevin", &Atoms::langevin, nb::arg("c1"), nb::arg("c2"), nb::arg("kt"),
             nb::arg("seed"), nb::arg("counter"), nb::arg("keep") = false)
        .def(
            "draw_noise",
            [](Atoms& a, double c2, double kt, std::uint64_t seed, std::uint64_t counter) {
                double* data;
                nb::object out = new_array({4}, data);
                a.draw_noise(c2, kt, seed, counter, data);
                return out;
            },
            nb::arg("c2"), nb::arg("kt"), nb::arg("seed"), nb::arg("counter"))
        .def(
            "keep_noise", [](Atoms& a, double c1, Vector center) { a.keep_noise(c1, center.data()); },
            nb::arg("c1"), nb::arg("center"))
        .def("stash_forces", &Atoms::stash_forces)
        .def("mix_forces", &Atoms::mix_forces, nb::arg("weight"), nb::arg("other"))
        .def(
            "set_springs",
            [](Atoms& a, Positions sites, Flat constants) {
                if (static_cast<std::int64_t>(sites.shape(0)) != a.size() ||
                    static_cast<std::int64_t>(constants.shape(0)) != a.size()) {
                    throw std::invalid_argument("one site and one constant per atom");
                }
                a.set_springs(sites.data(), constants.data());
            },
            nb::arg("sites"), nb::arg("constants"))
        .def("clear_springs", [](Atoms& a) { a.set_springs(nullptr, nullptr); })
        .def("springs", [](Atoms& a, Matrix h) { return a.springs(h.data()); }, nb::arg("h"))
        .def("drive", [](Atoms& a, Vector field) { a.drive(field.data()); }, nb::arg("field"))
        .def(
            "push",
            [](Atoms& a, Vector field) {
                double* data;
                nb::object out = new_array({3}, data);
                a.push(field.data(), data);
                return out;
            },
            nb::arg("field"))
        .def("pushed", [](Atoms& a, Vector mean) { a.pushed(mean.data()); }, nb::arg("mean"))
        .def("carried", &Atoms::carried, nb::arg("kick"), nb::arg("mvv2e"))
        .def(
            "convected",
            [](Atoms& a, Vector field, double mean) { a.convected(field.data(), mean); },
            nb::arg("field"), nb::arg("mean"))
        .def(
            "convect",
            [](Atoms& a, Vector field, double kick, double mvv2e) {
                a.convect(field.data(), kick, mvv2e);
            },
            nb::arg("field"), nb::arg("kick"), nb::arg("mvv2e"))
        .def(
            "energy_flux",
            [](const Atoms& a, double mvv2e) {
                double* data;
                nb::object out = new_array({3}, data);
                a.energy_flux(mvv2e, data);
                return out;
            },
            nb::arg("mvv2e"))
        .def("speed_squares", &Atoms::speed_squares)
        .def("step_limit", &Atoms::step_limit, nb::arg("distance"), nb::arg("ftm2v"))
        .def(
            "indent",
            [](Atoms& a, int kind, int axis, double sign, double k, double radius, Vector at,
               Matrix h, std::array<bool, 3> pbc) {
                double* data;
                nb::object out = new_array({4}, data);
                a.indent(kind, axis, sign, k, radius, at.data(), h.data(), pbc.data(), data);
                return out;
            },
            nb::arg("kind"), nb::arg("axis"), nb::arg("sign"), nb::arg("k"), nb::arg("radius"),
            nb::arg("at"), nb::arg("h"), nb::arg("pbc"))
        .def("msst_kick", &Atoms::msst_kick, nb::arg("half"), nb::arg("base"), nb::arg("axial"),
             nb::arg("axis"), nb::arg("trial"), nb::arg("ftm2v"))
        .def(
            "reflect",
            [](Atoms& a, Vector normal, double offset, double speed) {
                a.reflect(normal.data(), offset, speed);
            },
            nb::arg("normal"), nb::arg("offset"), nb::arg("speed"))
        .def("heat_flux",
             [](const Atoms& a) {
                 double* data;
                 nb::object out = new_array({3}, data);
                 a.heat_flux(data);
                 return out;
             })
        .def(
            "set_movable",
            [](Atoms& a, Movable movable, Matrix rotation) {
                if (static_cast<std::int64_t>(movable.shape(0)) != a.size()) {
                    throw std::invalid_argument("three directions per atom");
                }
                a.set_movable(movable.data(), rotation.data());
            },
            nb::arg("movable"), nb::arg("rotation"))
        .def("restrict_forces", &Atoms::restrict_forces)
        .def("restrict_velocities", &Atoms::restrict_velocities)
        .def("clear_movable", &Atoms::clear_movable)
        .def(
            "set_prescribed",
            [](Atoms& a, Positions velocities) {
                if (static_cast<std::int64_t>(velocities.shape(0)) != a.size()) {
                    throw std::invalid_argument("one velocity per atom");
                }
                a.set_prescribed(velocities.data());
            },
            nb::arg("velocities"))
        .def("clear_prescribed", [](Atoms& a) { a.set_prescribed(nullptr); })
        .def(
            "set_added",
            [](Atoms& a, Positions forces) {
                if (static_cast<std::int64_t>(forces.shape(0)) != a.size()) {
                    throw std::invalid_argument("one force per atom");
                }
                a.set_added(forces.data());
            },
            nb::arg("forces"))
        .def("clear_added", [](Atoms& a) { a.set_added(nullptr); })
        .def("add_forces", &Atoms::add_forces)
        .def(
            "set_groups",
            [](Atoms& a, Species bits) {
                if (static_cast<std::int64_t>(bits.shape(0)) != a.size()) {
                    throw std::invalid_argument("one group word per atom");
                }
                a.set_groups(bits.data());
            },
            nb::arg("bits"))
        .def("clear_groups", [](Atoms& a) { a.set_groups(nullptr); })
        .def(
            "group_forces",
            [](const Atoms& a, int count) {
                double* data;
                nb::object out = new_array({static_cast<std::size_t>(count), 3}, data);
                a.group_forces(count, data);
                return out;
            },
            nb::arg("count"))
        .def("kinetic_free", &Atoms::kinetic_free)
        .def("bath", &Atoms::bath, nb::arg("bit"), nb::arg("c1"), nb::arg("c2"), nb::arg("kt"),
             nb::arg("seed"), nb::arg("counter"))
        .def(
            "force_bias",
            [](Atoms& a, int bit, Matrix rotation, double most, double lightest, double kt,
               std::uint64_t seed, std::uint64_t draw) {
                a.force_bias(bit, rotation.data(), most, lightest, kt, seed, draw);
            },
            nb::arg("bit"), nb::arg("rotation"), nb::arg("most"), nb::arg("lightest"),
            nb::arg("kt"), nb::arg("seed"), nb::arg("draw"))
        .def(
            "force_bias_squares",
            [](const Atoms& a, int bit, Matrix rotation, double most, double lightest) {
                return a.force_bias_squares(bit, rotation.data(), most, lightest);
            },
            nb::arg("bit"), nb::arg("rotation"), nb::arg("most"), nb::arg("lightest"))
        .def(
            "electron_bath",
            [](Atoms& a, int bit, Flat c1, Flat c2, Flat kt, Vector lo, Vector step,
               std::array<int, 3> cells, std::uint64_t seed, std::uint64_t counter) {
                const ElectronGrid grid = electron_grid(lo, step, cells);
                const std::size_t count = static_cast<std::size_t>(cells[0]) * cells[1] * cells[2];
                if (kt.shape(0) != count || c1.shape(0) != count || c2.shape(0) != count) {
                    throw std::invalid_argument("a c1, a c2 and a kt for each cell");
                }
                double* data;
                nb::object out = new_array({kt.shape(0)}, data);
                a.electron_bath(bit, c1.data(), c2.data(), kt.data(), grid, seed, counter, data);
                return out;
            },
            nb::arg("bit"), nb::arg("c1"), nb::arg("c2"), nb::arg("kt"), nb::arg("lo"),
            nb::arg("step"), nb::arg("cells"), nb::arg("seed"), nb::arg("counter"))
        .def(
            "cell_counts",
            [](const Atoms& a, int bit, Vector lo, Vector step, std::array<int, 3> cells) {
                const ElectronGrid grid = electron_grid(lo, step, cells);
                double* data;
                nb::object out =
                    new_array({static_cast<std::size_t>(cells[0]) * cells[1] * cells[2]}, data);
                a.cell_counts(bit, grid, data);
                return out;
            },
            nb::arg("bit"), nb::arg("lo"), nb::arg("step"), nb::arg("cells"))
        .def("kinetic",
             [](const Atoms& a) {
                 double* data;
                 nb::object out = new_array({3, 3}, data);
                 a.kinetic(data);
                 return out;
             })
        .def("images",
             [](const Atoms& a) {
                 std::int32_t* data;
                 nb::object out = new_array({static_cast<std::size_t>(a.size()), 3}, data);
                 a.get_images(data);
                 return out;
             })
        .def("total_energy", &Atoms::total_energy)
        .def("total_virial", [](const Atoms& a) {
            double* data;
            nb::object out = new_array({3, 3}, data);
            a.total_virial(data);
            return out;
        });

    nb::class_<Neighbors>(m, "Neighbors")
        .def(nb::init<double, double>(), nb::arg("cutoff"), nb::arg("skin"))
        .def(
            "update",
            [](Neighbors& l, Atoms& a, Matrix h, Vector lo, std::array<bool, 3> pbc) {
                const Box box = make_box(h, lo, pbc);
                nb::gil_scoped_release release;
                return l.update(a, box);
            },
            nb::arg("atoms"), nb::arg("h"), nb::arg("lo"), nb::arg("pbc"))
        .def(
            "stale",
            [](Neighbors& l, Atoms& a, Matrix h, Vector lo, std::array<bool, 3> pbc,
               double ghosts) {
                const Box box = make_box(h, lo, pbc);
                nb::gil_scoped_release release;
                return l.stale(a, box, ghosts);
            },
            nb::arg("atoms"), nb::arg("h"), nb::arg("lo"), nb::arg("pbc"),
            nb::arg("ghosts") = 0.0)
        .def(
            "build",
            [](Neighbors& l, Atoms& a, Matrix h, Vector lo, std::array<bool, 3> pbc) {
                const Box box = make_box(h, lo, pbc);
                nb::gil_scoped_release release;
                l.build(a, box);
            },
            nb::arg("atoms"), nb::arg("h"), nb::arg("lo"), nb::arg("pbc"))
        .def_prop_ro("cutoff", &Neighbors::cutoff)
        .def_prop_ro("skin", &Neighbors::skin)
        .def_prop_ro("builds", &Neighbors::builds)
        .def("get", [](const Neighbors& l, const Atoms& a) {
            const std::int64_t n = a.size();
            std::int32_t* counts;
            std::int32_t* indices;
            std::int32_t* images;
            const std::size_t shape[2] = {static_cast<std::size_t>(n),
                                          static_cast<std::size_t>(l.most())};
            nb::object c = new_array({shape[0]}, counts);
            nb::object i = new_array({shape[0], shape[1]}, indices);
            nb::object g = new_array({shape[0], shape[1]}, images);
            l.get(a, counts, indices, images);
            return nb::make_tuple(c, i, g);
        });

    nb::class_<Supercell>(m, "Supercell")
        .def(
            "__init__",
            [](Supercell* self, std::int64_t n, std::array<int, 3> copies, double cutoff,
               double skin) { new (self) Supercell(n, copies.data(), cutoff, skin); },
            nb::arg("n"), nb::arg("copies"), nb::arg("cutoff"), nb::arg("skin"))
        .def_prop_ro("size", &Supercell::size)
        .def_prop_ro("atoms", &Supercell::atoms, nb::rv_policy::reference_internal)
        .def_prop_ro("neighbors", &Supercell::neighbors, nb::rv_policy::reference_internal)
        .def(
            "update",
            [](Supercell& s, Atoms& a, Matrix h, Vector lo, std::array<bool, 3> pbc) {
                const Box box = make_box(h, lo, pbc);
                nb::gil_scoped_release release;
                return s.update(a, box);
            },
            nb::arg("atoms"), nb::arg("h"), nb::arg("lo"), nb::arg("pbc"))
        .def("set_species", &Supercell::set_species, nb::arg("atoms"))
        .def("set_moments", &Supercell::set_moments, nb::arg("atoms"))
        .def("fold", &Supercell::fold, nb::arg("atoms"))
        .def("fold_fields", &Supercell::fold_fields, nb::arg("atoms"));

    using mdapy::cuda::Exchange;
    // Memory of the device for MPI, as __cuda_array_interface__ gives it.
    nb::class_<DeviceBytes>(m, "DeviceBytes")
        .def_ro("nbytes", &DeviceBytes::bytes)
        .def_prop_ro("__cuda_array_interface__", [](const DeviceBytes& d) {
            nb::dict out;
            out["shape"] = nb::make_tuple(d.bytes);
            out["typestr"] = "|u1";
            out["data"] = nb::make_tuple(d.data, false);
            out["strides"] = nb::none();
            out["version"] = 3;
            out["stream"] = nb::none();
            return out;
        });
    // what MPI is given of a view: pinned memory of the host as an array of
    // bytes, or memory of the device; alive while the exchange is
    const auto view = [](Exchange& e, const Exchange::View& v) -> nb::object {
        if (v.device) {
            return nb::cast(DeviceBytes{reinterpret_cast<std::uintptr_t>(v.data), v.bytes});
        }
        const std::size_t shape[1] = {v.bytes};
        return nb::ndarray<nb::numpy, unsigned char>(v.data, 1, shape, nb::find(e)).cast();
    };
    nb::class_<Exchange>(m, "Exchange")
        .def(nb::init<>())
        .def("set_device", &Exchange::set_device, nb::arg("device"))
        .def_prop_ro("device", &Exchange::device)
        .def("clear", &Exchange::clear)
        .def_prop_ro("messages", &Exchange::messages)
        .def_static("ghost_bytes", &Exchange::ghost_bytes)
        .def("sent", &Exchange::sent, nb::arg("k"))
        .def("received", &Exchange::received, nb::arg("k"))
        .def(
            "leaving",
            [](Exchange& e, const Atoms& a, int d, Matrix h, Vector lo, Flat cuts, int at,
               bool periodic) {
                if (cuts.shape(0) < 2) {
                    throw std::invalid_argument("the faces of at least one brick");
                }
                const int counts = static_cast<int>(cuts.shape(0)) - 1;
                const auto out =
                    e.leaving(a, d, h.data(), lo.data(), cuts.data(), counts, at, periodic);
                return nb::make_tuple(out[0], out[1], out[2]);
            },
            nb::arg("atoms"), nb::arg("d"), nb::arg("h"), nb::arg("lo"), nb::arg("cuts"),
            nb::arg("at"), nb::arg("periodic"))
        .def(
            "pack_leaving",
            [view](Exchange& e, const Atoms& a, int side) {
                return view(e, e.pack_leaving(a, side));
            },
            nb::arg("atoms"), nb::arg("side"))
        .def(
            "receive_arriving",
            [view](Exchange& e, int side, std::int64_t count) {
                return view(e, e.receive_arriving(side, count));
            },
            nb::arg("side"), nb::arg("count"))
        .def("migrate", &Exchange::migrate, nb::arg("atoms"))
        .def(
            "border",
            [](Exchange& e, const Atoms& a, int d, Matrix h, Vector lo, double low, double high,
               std::int64_t begin, std::int64_t end, bool none, Vector shift) {
                return e.border(a, d, h.data(), lo.data(), low, high, begin, end, none,
                                shift.data());
            },
            nb::arg("atoms"), nb::arg("d"), nb::arg("h"), nb::arg("lo"), nb::arg("low"),
            nb::arg("high"), nb::arg("begin"), nb::arg("end"), nb::arg("none"),
            nb::arg("shift"))
        .def(
            "border_out", [view](Exchange& e, int k) { return view(e, e.border_out(k)); },
            nb::arg("k"))
        .def(
            "border_in",
            [view](Exchange& e, int k, std::int64_t count) {
                return view(e, e.border_in(k, count));
            },
            nb::arg("k"), nb::arg("count"))
        .def("append_border", &Exchange::append_border, nb::arg("atoms"), nb::arg("k"))
        .def("place", &Exchange::place, nb::arg("atoms"))
        .def(
            "pack_positions",
            [view](Exchange& e, const Atoms& a, int k, Vector shift) {
                return view(e, e.pack_positions(a, k, shift.data()));
            },
            nb::arg("atoms"), nb::arg("k"), nb::arg("shift"))
        .def(
            "receive_positions",
            [view](Exchange& e, int k) { return view(e, e.receive_positions(k)); },
            nb::arg("k"))
        .def("unpack_positions", &Exchange::unpack_positions, nb::arg("atoms"), nb::arg("k"))
        .def(
            "pack_forces",
            [view](Exchange& e, const Atoms& a, int k) { return view(e, e.pack_forces(a, k)); },
            nb::arg("atoms"), nb::arg("k"))
        .def(
            "receive_forces", [view](Exchange& e, int k) { return view(e, e.receive_forces(k)); },
            nb::arg("k"))
        .def("add_forces", &Exchange::add_forces, nb::arg("atoms"), nb::arg("k"))
        .def(
            "pack_virials",
            [view](Exchange& e, const Atoms& a, int k) { return view(e, e.pack_virials(a, k)); },
            nb::arg("atoms"), nb::arg("k"))
        .def(
            "receive_virials",
            [view](Exchange& e, int k) { return view(e, e.receive_virials(k)); }, nb::arg("k"))
        .def("add_virials", &Exchange::add_virials, nb::arg("atoms"), nb::arg("k"))
        .def(
            "pack_move",
            [view](Exchange& e, const Move& move, int k) { return view(e, e.pack_move(move, k)); },
            nb::arg("move"), nb::arg("k"))
        .def(
            "receive_move",
            [view](Exchange& e, const Move& move, int k) {
                return view(e, e.receive_move(move, k));
            },
            nb::arg("move"), nb::arg("k"))
        .def("unpack_move", &Exchange::unpack_move, nb::arg("move"), nb::arg("k"));

    nb::class_<mdapy::cuda::Stopping>(m, "Stopping")
        .def(
            "__init__",
            [](mdapy::cuda::Stopping* self, Flat energies, Table values) {
                if (values.shape(1) != energies.shape(0)) {
                    throw std::invalid_argument("a stopping value for each energy");
                }
                new (self) mdapy::cuda::Stopping(
                    energies.data(), static_cast<int>(energies.shape(0)), values.data(),
                    static_cast<int>(values.shape(0)));
            },
            nb::arg("energies"), nb::arg("values"))
        .def(
            "apply",
            [](const mdapy::cuda::Stopping& s, Atoms& a, Neighbors& l, Matrix h, Vector lo,
               std::array<bool, 3> pbc, double least, int needed, double cutoff, int bit,
               double mvv2e, nb::object electrons, const Supercell* supercell) {
                const Box box = make_box(h, lo, pbc);
                double* data;
                nb::object out = new_array({2}, data);
                if (electrons.is_none()) {
                    s.apply(a, l, box, least, needed, cutoff, bit, mvv2e, data, nullptr,
                            nullptr, supercell);
                    return out;
                }
                // (lo, step, cells) of the grid of the electrons: the losses of each cell too
                auto spec = nb::cast<nb::tuple>(electrons);
                const auto cells = nb::cast<std::array<int, 3>>(spec[2]);
                const ElectronGrid grid = electron_grid(nb::cast<Vector>(spec[0]),
                                                        nb::cast<Vector>(spec[1]), cells);
                double* per;
                nb::object losses = new_array(
                    {static_cast<std::size_t>(cells[0]) * cells[1] * cells[2]}, per);
                s.apply(a, l, box, least, needed, cutoff, bit, mvv2e, data, &grid, per,
                        supercell);
                return nb::object(nb::make_tuple(out, losses));
            },
            nb::arg("atoms"), nb::arg("neighbors"), nb::arg("h"), nb::arg("lo"), nb::arg("pbc"),
            nb::arg("least"), nb::arg("needed"), nb::arg("cutoff"), nb::arg("bit"),
            nb::arg("mvv2e"), nb::arg("electrons").none() = nb::none(),
            nb::arg("supercell").none() = nb::none());

    // its arrays are the potential's: used at once, not kept
    nb::class_<Move>(m, "Move")
        .def_ro("reverse", &Move::reverse)
        .def_ro("single", &Move::single)
        .def_prop_ro("width", &Move::width);

    nb::class_<Potential>(m, "Potential")
        .def_prop_ro("cutoff", &Potential::cutoff)
        .def_prop_ro("species", &Potential::species)
        .def_prop_ro("thin", &Potential::thin)
        .def_prop_ro("reverse", &Potential::reverse)
        .def_prop_ro("gathered", &Potential::gathered)
        .def_prop_ro("stages", &Potential::stages)
        .def("moves", &Potential::moves, nb::arg("stage"), nb::arg("atomic"))
        .def(
            "compute_stage",
            [](Potential& p, int stage, Atoms& a, Neighbors& l, Matrix h, Vector lo,
               std::array<bool, 3> pbc, bool energy, bool virial, bool heat) {
                const Box box = make_box(h, lo, pbc);
                nb::gil_scoped_release release;
                p.compute_stage(stage, a, l, box, energy, virial, heat);
            },
            nb::arg("stage"), nb::arg("atoms"), nb::arg("neighbors"), nb::arg("h"),
            nb::arg("lo"), nb::arg("pbc"), nb::arg("energy"), nb::arg("virial"),
            nb::arg("heat"))
        .def(
            "compute",
            [](Potential& p, Atoms& a, Neighbors& l, Matrix h, Vector lo,
               std::array<bool, 3> pbc, bool energy, bool virial, bool atomic) {
                const Box box = make_box(h, lo, pbc);
                nb::gil_scoped_release release;
                p.compute(a, l, box, energy, virial, atomic);
            },
            nb::arg("atoms"), nb::arg("neighbors"), nb::arg("h"), nb::arg("lo"), nb::arg("pbc"),
            nb::arg("energy"), nb::arg("virial"), nb::arg("atomic"))
        .def(
            "compute_heat",
            [](Potential& p, Atoms& a, Neighbors& l, Matrix h, Vector lo,
               std::array<bool, 3> pbc) {
                const Box box = make_box(h, lo, pbc);
                nb::gil_scoped_release release;
                p.compute_heat(a, l, box);
            },
            nb::arg("atoms"), nb::arg("neighbors"), nb::arg("h"), nb::arg("lo"), nb::arg("pbc"))
        .def_prop_ro("magnetic", &Potential::magnetic)
        .def(
            "fields",
            [](Potential& p, Atoms& a, Neighbors& l, Matrix h, Vector lo,
               std::array<bool, 3> pbc) {
                const Box box = make_box(h, lo, pbc);
                nb::gil_scoped_release release;
                p.fields(a, l, box);
            },
            nb::arg("atoms"), nb::arg("neighbors"), nb::arg("h"), nb::arg("lo"), nb::arg("pbc"))
        .def("release_kept", &Potential::release_kept)
        .def("_chunks", &Potential::chunks)
        .def("check", [](Potential& p) {
            nb::gil_scoped_release release;
            p.check();
        });

    using mdapy::cuda::SpinModel;
    nb::class_<SpinModel, Potential>(m, "SpinModel")
        .def(
            "set_order",
            [](SpinModel& p, const Atoms& a, const Neighbors& l, Ids order, Ids starts,
               Ids colors) {
                if (static_cast<std::int64_t>(order.shape(0)) != a.size() ||
                    starts.shape(0) < 2 || colors.shape(0) < 2) {
                    throw std::invalid_argument("the order of a sweep needs every atom and a cell");
                }
                p.set_order(a, l, order.data(), starts.data(),
                            static_cast<std::int64_t>(starts.shape(0)) - 1, colors.data(),
                            static_cast<int>(colors.shape(0)) - 1);
            },
            nb::arg("atoms"), nb::arg("neighbors"), nb::arg("order"), nb::arg("starts"),
            nb::arg("colors"))
        .def(
            "sweep",
            [](SpinModel& p, Atoms& a, Neighbors& l, Matrix h, Vector lo,
               std::array<bool, 3> pbc, double step, bool backward, bool cayley, int iterations,
               double damping, double kt, std::uint64_t seed, std::uint64_t draw) {
                const Box box = make_box(h, lo, pbc);
                nb::gil_scoped_release release;
                p.sweep(a, l, box, step, backward, cayley, iterations, damping, kt, seed, draw);
            },
            nb::arg("atoms"), nb::arg("neighbors"), nb::arg("h"), nb::arg("lo"), nb::arg("pbc"),
            nb::arg("step"), nb::arg("backward"), nb::arg("cayley"), nb::arg("iterations"),
            nb::arg("damping"), nb::arg("kt"), nb::arg("seed"), nb::arg("draw"));
    m.def(
        "bathe_moments",
        [](Atoms& a, double move, double width, std::uint64_t seed, std::uint64_t kick,
           bool held) {
            nb::gil_scoped_release release;
            mdapy::cuda::bathe_moments(a, move, width, seed, kick, held);
        },
        nb::arg("atoms"), nb::arg("move"), nb::arg("width"), nb::arg("seed"), nb::arg("kick"),
        nb::arg("held"));
    m.def(
        "turn_moments",
        [](Atoms& a, bool start, double half, double rate, double damping, double width2,
           std::uint64_t seed, std::uint64_t draw) {
            std::array<double, 7> out{};
            nb::gil_scoped_release release;
            mdapy::cuda::turn_moments(a, start, half, rate, damping, width2, seed, draw,
                                      out.data());
            return out;
        },
        nb::arg("atoms"), nb::arg("start"), nb::arg("half"), nb::arg("rate"),
        nb::arg("damping"), nb::arg("width2"), nb::arg("seed"), nb::arg("draw"));
    m.def(
        "mix_moments",
        [](Atoms& a, double w0, double w1, double w2) {
            const double weights[3] = {w0, w1, w2};
            nb::gil_scoped_release release;
            mdapy::cuda::mix_moments(a, weights);
        },
        nb::arg("atoms"), nb::arg("w0"), nb::arg("w1"), nb::arg("w2"));
    m.def(
        "end_turn",
        [](Atoms& a) {
            nb::gil_scoped_release release;
            mdapy::cuda::end_turn(a);
        },
        nb::arg("atoms"));
    m.def(
        "make_spin",
        [](double a, double b, double d, Flat distances, Flat couplings, double cutoff,
           double offset, double anisotropy, Vector axis, Vector field, Vector landau,
           bool by_distance, bool of_atoms) {
            if (distances.shape(0) != couplings.shape(0)) {
                throw std::invalid_argument("one J per shell");
            }
            mdapy::cuda::SpinParameters p;
            p.a = a;
            p.b = b;
            p.d = d;
            p.distances.assign(distances.data(), distances.data() + distances.shape(0));
            p.couplings.assign(couplings.data(), couplings.data() + couplings.shape(0));
            p.cutoff = cutoff;
            p.offset = offset;
            p.anisotropy = anisotropy;
            p.by_distance = by_distance;
            p.of_atoms = of_atoms;
            for (int k = 0; k < 3; ++k) {
                p.axis[k] = axis.data()[k];
                p.field[k] = field.data()[k];
                p.landau[k] = landau.data()[k];
            }
            return mdapy::cuda::make_spin(p);
        },
        nb::arg("a"), nb::arg("b"), nb::arg("d"), nb::arg("distances"), nb::arg("couplings"),
        nb::arg("cutoff"), nb::arg("offset"), nb::arg("anisotropy"), nb::arg("axis"),
        nb::arg("field"), nb::arg("landau"), nb::arg("by_distance"), nb::arg("of_atoms"));
    m.def(
        "make_eam",
        [](Table embedding, Table density, Table pair, double drho, double dr, double cutoff,
           double rho_max, const std::string& precision) {
            const auto potential = eam_of(embedding, density, pair, drho, dr, cutoff, rho_max);
            return mdapy::cuda::make_eam(potential, precision_of(precision));
        },
        nb::arg("embedding"), nb::arg("density"), nb::arg("pair"), nb::arg("drho"),
        nb::arg("dr"), nb::arg("cutoff"), nb::arg("rho_max"), nb::arg("precision"));
    using mdapy::cuda::SwapChain;
    // a path in the place of a MirapFile is read for the call
    nb::class_<MirapFile>(m, "MirapFile")
        .def(nb::init<const std::string&>(), nb::arg("path"));
    nb::implicitly_convertible<std::string, MirapFile>();
    nb::class_<SwapMirap>(m, "SwapMirap")
        .def(
            "__init__",
            [](SwapMirap* self, MirapFile& file, const std::vector<int>& keep,
               const std::vector<double>& amount) {
                new (self) SwapMirap{file.of(keep, amount)};
            },
            nb::arg("file"), nb::arg("keep"), nb::arg("amount"));
    nb::class_<SwapChain>(m, "SwapChain")
        .def(
            "__init__",
            [](SwapChain* self, Table embedding, Table density, Table pair, double drho,
               double dr, double cutoff, double rho_max,
               const std::vector<std::pair<int, int>>& pairs, std::uint64_t seed,
               double max_distance, bool nothing) {
                auto model = eam_of(embedding, density, pair, drho, dr, cutoff, rho_max);
                if (nothing) model = mdapy::monte_carlo::with_nothing(std::move(model));
                new (self) SwapChain(model, pairs, seed, max_distance, nothing);
            },
            nb::arg("embedding"), nb::arg("density"), nb::arg("pair"), nb::arg("drho"),
            nb::arg("dr"), nb::arg("cutoff"), nb::arg("rho_max"), nb::arg("pairs"),
            nb::arg("seed"), nb::arg("max_distance"), nb::arg("nothing") = false)
        .def(
            "__init__",
            [](SwapChain* self, const std::vector<int>& sizes, Flat rc_radial, Flat rc_angular,
               Flat w0, Flat b0, Flat w1, double b1, Flat c_radial, Flat c_angular, Flat q_scaler,
               Flat zbl, const std::vector<std::pair<int, int>>& pairs, std::uint64_t seed,
               double max_distance, bool nothing) {
                auto model = nep_of(sizes, rc_radial, rc_angular, w0, b0, w1, b1, c_radial,
                                    c_angular, q_scaler, zbl);
                if (nothing) model = mdapy::monte_carlo::with_nothing(std::move(model));
                new (self) SwapChain(model, pairs, seed, max_distance, nothing);
            },
            nb::arg("sizes"), nb::arg("rc_radial"), nb::arg("rc_angular"), nb::arg("w0"),
            nb::arg("b0"), nb::arg("w1"), nb::arg("b1"), nb::arg("c_radial"),
            nb::arg("c_angular"), nb::arg("q_scaler"), nb::arg("zbl"), nb::arg("pairs"),
            nb::arg("seed"), nb::arg("max_distance"), nb::arg("nothing") = false)
        .def(
            "__init__",
            [](SwapChain* self, const SwapMirap& model,
               const std::vector<std::pair<int, int>>& pairs, std::uint64_t seed,
               double max_distance, const std::string& precision, std::int64_t at_once, int team,
               bool nothing) {
                new (self) SwapChain(nothing ? mdapy::monte_carlo::with_nothing(model.model)
                                             : model.model,
                                     pairs, seed, max_distance, precision_of(precision), at_once, team,
                                     nothing);
            },
            nb::arg("model"), nb::arg("pairs"), nb::arg("seed"), nb::arg("max_distance"),
            nb::arg("precision") = "double", nb::arg("at_once") = 32768, nb::arg("team") = 32,
            nb::arg("nothing") = false)
        .def_prop_ro("near", &SwapChain::near)
        .def(
            "place",
            [](SwapChain& c, Species species, Positions positions, Matrix matrix, Ids offsets,
               Indices neighbors, Shifts shifts, std::optional<Mask> mask) {
                const std::size_t n = species.shape(0);
                if (n == 0 || positions.shape(0) != n || offsets.shape(0) != n + 1 ||
                    neighbors.shape(0) != shifts.shape(0) ||
                    offsets.data()[n] != static_cast<std::int64_t>(neighbors.shape(0))) {
                    throw std::invalid_argument("the neighbor list does not fit the atoms");
                }
                const std::uint8_t* may = mask_of(mask, n);
                nb::gil_scoped_release release;
                c.place(static_cast<std::int64_t>(n), species.data(), positions.data(),
                        matrix.data(), offsets.data(), neighbors.data(), shifts.data(), may);
            },
            nb::arg("species"), nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"),
            nb::arg("neighbors"), nb::arg("shifts"), nb::arg("mask").none())
        .def(
            "place_atoms",
            [](SwapChain& c, const Atoms& atoms, Neighbors& neighbors, Matrix h, Vector lo,
               std::array<bool, 3> pbc, Species species, std::optional<Mask> mask) {
                const std::size_t n = species.shape(0);
                if (static_cast<std::int64_t>(n) != atoms.size()) {
                    throw std::invalid_argument("one species per atom");
                }
                const Box box = make_box(h, lo, pbc);
                const std::uint8_t* may = mask_of(mask, n);
                nb::gil_scoped_release release;
                c.place(atoms, neighbors, box, species.data(), may);
            },
            nb::keep_alive<1, 2>(), nb::keep_alive<1, 3>(),
            nb::arg("atoms"), nb::arg("neighbors"), nb::arg("h"), nb::arg("lo"), nb::arg("pbc"),
            nb::arg("species"), nb::arg("mask").none())
        .def(
            "run",
            [](SwapChain& c, std::int64_t batches, std::int64_t first, double kt) {
                mdapy::monte_carlo::SwapCounts counts;
                {
                    nb::gil_scoped_release release;
                    counts = c.run(batches, first, kt);
                }
                return nb::make_tuple(counts.drawn, counts.attempted, counts.accepted,
                                      counts.energy, counts.kept);
            },
            nb::arg("batches"), nb::arg("first"), nb::arg("kt"))
        .def(
            "trade",
            [](SwapChain& c, Atoms& a) {
                c.trade(a);
                a.species_changed();
            },
            nb::arg("atoms"))
        .def(
            "changes",
            [](SwapChain& c, Ids atoms, Species to) {
                if (atoms.shape(0) != to.shape(0)) {
                    throw std::invalid_argument("a species for each atom");
                }
                double* data;
                nb::object out = new_array({atoms.shape(0)}, data);
                nb::gil_scoped_release release;
                c.changes(static_cast<std::int64_t>(atoms.shape(0)), atoms.data(), to.data(), data);
                return out;
            },
            nb::arg("atoms"), nb::arg("to"))
        .def("energy",
             [](SwapChain& c) {
                 nb::gil_scoped_release release;
                 return c.energy();
             })
        .def_prop_rw("size", &SwapChain::size, &SwapChain::set_size)
        .def_prop_ro("species",
                     [](const SwapChain& c) {
                         std::int32_t* data;
                         nb::object out = new_array({static_cast<std::size_t>(c.atoms())}, data);
                         c.species(data);
                         return out;
                     })
        .def_prop_ro("origin", [](const SwapChain& c) {
            std::int64_t* data;
            nb::object out = new_array({static_cast<std::size_t>(c.atoms())}, data);
            c.origin(data);
            return out;
        });
    using mdapy::cuda::ChangeChain;
    nb::class_<ChangeChain>(m, "ChangeChain")
        .def(nb::init<SwapChain&, std::vector<int>>(), nb::keep_alive<1, 2>(), nb::arg("chain"),
             nb::arg("set"))
        .def(
            "start",
            [](ChangeChain& c, Species species, std::optional<Mask> mask) {
                const std::size_t n = species.shape(0);
                if (static_cast<std::int64_t>(n) != c.atoms()) {
                    throw std::invalid_argument("one species per atom");
                }
                c.start(species.data(), mask_of(mask, n));
            },
            nb::arg("species"), nb::arg("mask").none())
        .def(
            "run",
            [](ChangeChain& c, std::int64_t batches, std::int64_t first, double kt,
               std::vector<double> gains, std::vector<double> stiffness,
               std::vector<double> targets) {
                mdapy::monte_carlo::ChangeCounts counts;
                {
                    nb::gil_scoped_release release;
                    counts = c.run(batches, first, kt,
                                   mdapy::monte_carlo::Weights{std::move(gains),
                                                               std::move(stiffness),
                                                               std::move(targets)});
                }
                return nb::make_tuple(counts.drawn, counts.attempted, counts.accepted,
                                      counts.energy);
            },
            nb::arg("batches"), nb::arg("first"), nb::arg("kt"), nb::arg("gains"),
            nb::arg("stiffness"), nb::arg("targets"))
        .def_prop_rw("size", &ChangeChain::size, &ChangeChain::set_size)
        .def_prop_ro("numbers",
                     [](const ChangeChain& c) {
                         std::int64_t* data;
                         nb::object out = new_array({c.numbers().size()}, data);
                         std::copy(c.numbers().begin(), c.numbers().end(), data);
                         return out;
                     })
        .def_prop_ro("members", [](const ChangeChain& c) {
            std::int32_t* data;
            nb::object out = new_array({static_cast<std::size_t>(c.atoms())}, data);
            c.members(data);
            return out;
        });
    using mdapy::cuda::ExchangeChain;
    nb::class_<ExchangeChain>(m, "ExchangeChain")
        .def(nb::init<SwapChain&, std::uint64_t>(), nb::keep_alive<1, 2>(), nb::arg("chain"),
             nb::arg("seed"))
        .def(
            "place",
            [](ExchangeChain& c, Species species, Positions positions, Matrix matrix, Ids offsets,
               Indices neighbors, Shifts shifts, std::array<double, 3> origin,
               std::array<bool, 3> pbc, int gas, std::optional<Mask> points) {
                const std::size_t n = species.shape(0);
                if (n == 0 || positions.shape(0) != n || offsets.shape(0) != n + 1 ||
                    neighbors.shape(0) != shifts.shape(0) ||
                    offsets.data()[n] != static_cast<std::int64_t>(neighbors.shape(0))) {
                    throw std::invalid_argument("the neighbor list does not fit the atoms");
                }
                const std::uint8_t* may = mask_of(points, n);
                nb::gil_scoped_release release;
                c.place(static_cast<std::int64_t>(n), species.data(), positions.data(),
                        matrix.data(), origin.data(), pbc.data(), offsets.data(),
                        neighbors.data(), shifts.data(), gas, may);
            },
            nb::arg("species"), nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"),
            nb::arg("neighbors"), nb::arg("shifts"), nb::arg("origin"), nb::arg("pbc"),
            nb::arg("gas"), nb::arg("points").none())
        .def(
            "round",
            [](ExchangeChain& c, std::uint64_t number, double kt, double log_ratio,
               double min_distance) {
                mdapy::monte_carlo::ExchangeCounts counts;
                {
                    nb::gil_scoped_release release;
                    counts = c.round(number, kt, log_ratio, min_distance);
                }
                return nb::make_tuple(counts.trials, counts.inserted, counts.present,
                                      counts.removed, counts.energy, counts.energies,
                                      counts.steps);
            },
            nb::arg("number"), nb::arg("kt"), nb::arg("log_ratio"), nb::arg("min_distance"))
        .def("energy",
             [](ExchangeChain& c) {
                 nb::gil_scoped_release release;
                 return c.energy();
             })
        .def_prop_ro("species", [](const ExchangeChain& c) {
            std::int32_t* data;
            nb::object out = new_array({c.species().size()}, data);
            std::copy(c.species().begin(), c.species().end(), data);
            return out;
        });
    m.def(
        "make_adp",
        [](Table embedding, Table density, Table pair, Table dipole, Table quadrupole,
           double drho, double dr, double cutoff, const std::string& precision) {
            const auto elements = static_cast<std::size_t>(embedding.shape(0));
            const std::size_t pairs = elements * (elements + 1) / 2;
            if (density.shape(0) != elements || pair.shape(0) != pairs ||
                dipole.shape(0) != pairs || quadrupole.shape(0) != pairs ||
                pair.shape(1) != density.shape(1) || dipole.shape(1) != density.shape(1) ||
                quadrupole.shape(1) != density.shape(1)) {
                throw std::invalid_argument("inconsistent ADP tables");
            }
            const auto potential = mdapy::calculators::make_adp_potential(
                embedding.data(), static_cast<int>(elements), static_cast<int>(embedding.shape(1)),
                density.data(), pair.data(), dipole.data(), quadrupole.data(),
                static_cast<int>(density.shape(1)), drho, dr, cutoff);
            return mdapy::cuda::make_adp(potential, precision_of(precision));
        },
        nb::arg("embedding"), nb::arg("density"), nb::arg("pair"), nb::arg("dipole"),
        nb::arg("quadrupole"), nb::arg("drho"), nb::arg("dr"), nb::arg("cutoff"),
        nb::arg("precision"));
    m.def(
        "make_stillinger_weber",
        [](int elements, Flat rows, const std::string& precision) {
            const auto e = static_cast<std::size_t>(elements);
            if (elements < 1 || rows.shape(0) != 11 * e * e * e) {
                throw std::invalid_argument("inconsistent Stillinger-Weber tables");
            }
            const auto potential =
                mdapy::calculators::make_stillinger_weber(elements, rows.data());
            return mdapy::cuda::make_stillinger_weber(potential, precision_of(precision));
        },
        nb::arg("elements"), nb::arg("rows"), nb::arg("precision"));
    m.def(
        "make_tersoff",
        [](int elements, Flat rows, const std::string& precision) {
            const auto e = static_cast<std::size_t>(elements);
            if (elements < 1 || rows.shape(0) != 14 * e * e * e) {
                throw std::invalid_argument("inconsistent Tersoff tables");
            }
            const auto potential = mdapy::calculators::make_tersoff(elements, rows.data());
            return mdapy::cuda::make_tersoff(potential, precision_of(precision));
        },
        nb::arg("elements"), nb::arg("rows"), nb::arg("precision"));
    m.def(
        "make_meam",
        [](Table element, Table ebound, Array cmin, Array cmax, Array tables,
           const std::vector<int>& options, const std::vector<double>& numbers,
           const std::string& precision) {
            const auto e = static_cast<std::size_t>(element.shape(1));
            if (element.shape(0) != 17 || ebound.shape(0) != e || ebound.shape(1) != e ||
                cmin.size() != e * e * e || cmax.size() != e * e * e || tables.ndim() != 3 ||
                tables.shape(0) != e * (e + 1) / 2 || tables.shape(1) != 7 ||
                tables.shape(2) < 3 || options.size() != 4 || numbers.size() != 5) {
                throw std::invalid_argument("inconsistent MEAM tables");
            }
            const auto potential = mdapy::calculators::make_meam_potential(
                static_cast<int>(e), element.data(), ebound.data(), cmin.data(), cmax.data(),
                tables.data(), static_cast<int>(tables.shape(2)), options.data(), numbers.data());
            return mdapy::cuda::make_meam(potential, precision_of(precision));
        },
        nb::arg("element"), nb::arg("ebound"), nb::arg("cmin"), nb::arg("cmax"),
        nb::arg("tables"), nb::arg("options"), nb::arg("numbers"), nb::arg("precision"));
    m.def(
        "make_nep",
        [](const std::vector<int>& sizes, Flat rc_radial, Flat rc_angular, Flat w0, Flat b0,
           Flat w1, double b1, Flat c_radial, Flat c_angular, Flat q_scaler, Flat zbl,
           const std::string& precision) {
            const auto model = nep_of(sizes, rc_radial, rc_angular, w0, b0, w1, b1, c_radial,
                                      c_angular, q_scaler, zbl);
            return mdapy::cuda::make_nep(model, precision_of(precision));
        },
        nb::arg("sizes"), nb::arg("rc_radial"), nb::arg("rc_angular"), nb::arg("w0"),
        nb::arg("b0"), nb::arg("w1"), nb::arg("b1"), nb::arg("c_radial"), nb::arg("c_angular"),
        nb::arg("q_scaler"), nb::arg("zbl"), nb::arg("precision"));
    m.def(
        "make_mirap",
        [](MirapFile& file, const std::vector<int>& keep, const std::vector<double>& amount,
           const std::string& precision, int team) {
            return mdapy::cuda::make_mirap(file.of(keep, amount), precision_of(precision), team);
        },
        nb::arg("file"), nb::arg("keep"), nb::arg("amount"), nb::arg("precision"),
        nb::arg("team") = 32);
    m.def(
        "_mirap_generated_readouts",
        [](const MirapFile& file) {
            return mdapy::cuda::mirap_generated_readouts(file.full());
        },
        nb::arg("file"));
    m.def(
        "make_overlay",
        [](std::vector<Potential*> parts) { return mdapy::cuda::make_overlay(std::move(parts)); },
        nb::arg("parts"), nb::keep_alive<0, 1>());
    m.def(
        "make_pair",
        [](const std::string& style, int species, Flat cutsq, Flat offset, Flat coefficients,
           const std::string& precision) {
            mdapy::calculators::PairStyle kind;
            if (style == "lj/cut") {
                kind = mdapy::calculators::PairStyle::LennardJones;
            } else if (style == "morse") {
                kind = mdapy::calculators::PairStyle::Morse;
            } else if (style == "ufm") {
                kind = mdapy::calculators::PairStyle::UhlenbeckFord;
            } else if (style == "zbl") {
                kind = mdapy::calculators::PairStyle::ZBL;
            } else {
                throw std::invalid_argument("unknown pair style");
            }
            const auto t = static_cast<std::size_t>(species);
            const auto width = static_cast<std::size_t>(mdapy::calculators::pair_width(kind));
            if (species < 1 || cutsq.shape(0) != t * t || offset.shape(0) != t * t ||
                coefficients.shape(0) != width * t * t) {
                throw std::invalid_argument("inconsistent pair tables");
            }
            const auto potential = mdapy::calculators::make_pair_potential(
                kind, species, cutsq.data(), offset.data(), coefficients.data());
            return mdapy::cuda::make_pair(potential, precision_of(precision));
        },
        nb::arg("style"), nb::arg("species"), nb::arg("cutsq"), nb::arg("offset"),
        nb::arg("coefficients"), nb::arg("precision"));
    using References = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    m.def(
        "make_d3",
        [](const std::string& damping, References references, Flat reference_cn, Flat rcov,
           Flat r4r2, Flat vdw, Flat c6, double s6, double s8, double s9, double a1, double a2,
           double rs6, double rs8, double alpha, double hartree, double cutoff,
           double cn_cutoff, double three_body_cutoff, const std::string& precision) {
            mdapy::calculators::D3Damping kind;
            if (damping == "bj") {
                kind = mdapy::calculators::D3Damping::Rational;
            } else if (damping == "zero") {
                kind = mdapy::calculators::D3Damping::Zero;
            } else {
                throw std::invalid_argument("unknown D3 damping");
            }
            const std::size_t t = references.shape(0);
            if (t == 0 || reference_cn.shape(0) != t * mdapy::calculators::kD3References ||
                rcov.shape(0) != t || r4r2.shape(0) != t || vdw.shape(0) != t * t) {
                throw std::invalid_argument("inconsistent D3 tables");
            }
            const auto potential = mdapy::calculators::make_d3_potential(
                kind, static_cast<int>(t), references.data(), reference_cn.data(),
                rcov.data(), r4r2.data(), vdw.data(), c6.data(),
                static_cast<std::int64_t>(c6.shape(0)), s6, s8, s9, a1, a2, rs6, rs8, alpha,
                hartree, cutoff, cn_cutoff, three_body_cutoff);
            return mdapy::cuda::make_d3(potential, precision_of(precision));
        },
        nb::arg("damping"), nb::arg("references"), nb::arg("reference_cn"), nb::arg("rcov"),
        nb::arg("r4r2"), nb::arg("vdw"), nb::arg("c6"), nb::arg("s6"), nb::arg("s8"),
        nb::arg("s9"), nb::arg("a1"), nb::arg("a2"), nb::arg("rs6"), nb::arg("rs8"),
        nb::arg("alpha"), nb::arg("hartree"), nb::arg("cutoff"), nb::arg("cn_cutoff"),
        nb::arg("three_body_cutoff"), nb::arg("precision"));

    // curves: the arguments of bindings::scattering_curve, a tuple of each
    mdapy::bindings::translate_scattering_errors();
    nb::class_<ScatteringPotential, Potential>(m, "ScatteringPotential")
        .def("sums", [](const ScatteringPotential& p) {
            double* data;
            nb::object out = new_array({p.sums().size()}, data);
            std::copy(p.sums().begin(), p.sums().end(), data);
            return out;
        });
    m.def(
        "make_scattering",
        [](const std::vector<std::string>& elements, Table kernel, Table weights,
           const std::vector<nb::tuple>& curves, double cutoff, double each,
           const std::string& precision) -> std::unique_ptr<ScatteringPotential> {
            if (kernel.shape(0) != weights.shape(0) || weights.shape(1) != elements.size()) {
                throw std::invalid_argument("inconsistent tables of the measured scattering");
            }
            mdapy::cuda::ScatteringModel model{
                .elements = elements,
                .cutoff = cutoff,
                .each = each,
                .rows = static_cast<std::int64_t>(kernel.shape(0)),
                .knots = static_cast<std::int64_t>(kernel.shape(1)),
                .kernel = {kernel.data(), kernel.data() + kernel.size()},
                .weights = {weights.data(), weights.data() + weights.size()},
                .curves = {},
            };
            for (const nb::tuple& curve : curves) {
                std::optional<Table> transform;
                if (!curve[3].is_none()) transform = nb::cast<Table>(curve[3]);
                model.curves.push_back(mdapy::bindings::scattering_curve(
                    nb::cast<std::string>(curve[0]), nb::cast<Flat>(curve[1]),
                    nb::cast<Ids>(curve[2]), transform, nb::cast<Flat>(curve[4]),
                    nb::cast<Flat>(curve[5]), nb::cast<bool>(curve[6]),
                    nb::cast<bool>(curve[7])));
            }
            return mdapy::cuda::make_scattering(model, precision_of(precision));
        },
        nb::arg("elements"), nb::arg("kernel"), nb::arg("weights"), nb::arg("curves"),
        nb::arg("cutoff"), nb::arg("each"), nb::arg("precision"));

    bind_few_beams<float>(m, "FewBeamsSingle");
    bind_few_beams<double>(m, "FewBeamsDouble");
    bind_detector<float>(m, "DetectorPictureSingle");
    bind_detector<double>(m, "DetectorPictureDouble");
    m.def(
        "detector_direct",
        [](nb::dict settings, DetectorPlaces positions, DetectorNumbers strength, DetectorInts first,
           DetectorSums intensity, bool single, nb::handle progress) {
            const mdapy::bindings::HeldPlan held(settings);
            held.check(intensity.shape(0));
            held.check_atoms(first.data(), first.shape(0), positions.shape(0), strength.shape(0));
            if (strength.shape(0) == 0) throw std::invalid_argument("detector: no atoms");
            mdapy::bindings::run_released(
                [&](const mdapy::Control& control) {
                    const auto sums = single ? mdapy::cuda::detector_direct<float> : mdapy::cuda::detector_direct<double>;
                    sums(held.plan, positions.data(), strength.data(), first.data(), intensity.data(), control);
                },
                progress, nullptr);
        },
        nb::arg("plan"), nb::arg("positions"), nb::arg("strength"), nb::arg("first"), nb::arg("intensity"),
        nb::arg("single"), nb::arg("progress").none() = nb::none());
    bind_multislice<float>(m, "MultisliceSingle");
    bind_multislice<double>(m, "MultisliceDouble");
    // cancel is for the caller, in progress
    mdapy::bindings::bind_positron(
        m, "positron_state",
        [](const mdapy::analysis::PositronSample& s, bool single, double* density, double* shares,
           const nb::object& progress, const mdapy::CancelToken*) {
            mdapy::analysis::PositronResult r;
            mdapy::bindings::run_released(
                [&](const mdapy::Control& control) {
                    r = single ? mdapy::cuda::positron_state<float>(s, density, shares, control)
                               : mdapy::cuda::positron_state<double>(s, density, shares, control);
                },
                progress, nullptr);
            return r;
        });
    mdapy::bindings::bind_field_evaporation(
        m, "field_evaporation",
        [](const mdapy::analysis::EvaporationSample& s, std::int64_t ions,
           const nb::object& progress, const mdapy::CancelToken*) {
            mdapy::analysis::EvaporationResult r;
            mdapy::bindings::run_released(
                [&](const mdapy::Control& control) {
                    const auto space = mdapy::cuda::device_charges();
                    r = mdapy::analysis::evaporate(s, ions, *space, control);
                },
                progress, nullptr);
            return r;
        });
    m.def(
        "lens_image",
        [](int nx, int ny, mdapy::bindings::Spectrum spectrum, double lx, double ly,
           double wavelength, double aperture, mdapy::bindings::Quadruples aberrations,
           mdapy::bindings::Quadruples illumination, nb::handle) {
            const mdapy::analysis::LensSample lens = mdapy::bindings::lens_sample(
                nx, ny, spectrum, lx, ly, wavelength, aperture, aberrations, illumination);
            double* values;
            nb::object image = new_array<double>(
                {static_cast<std::size_t>(ny), static_cast<std::size_t>(nx)}, values);
            {
                nb::gil_scoped_release release;
                mdapy::cuda::lens_image(nx, ny, static_cast<int>(spectrum.shape(1) / 2),
                                        static_cast<int>(spectrum.shape(0) / 2), spectrum.data(),
                                        lens, values);
            }
            return image;
        },
        nb::kw_only(), nb::arg("nx"), nb::arg("ny"), nb::arg("spectrum"), nb::arg("lx"),
        nb::arg("ly"), nb::arg("wavelength"), nb::arg("aperture"), nb::arg("aberrations"),
        nb::arg("illumination"), nb::arg("cancel").none() = nb::none());

    mdapy::bindings::bind_spin_chain<mdapy::cuda::SpinChain>(m);

    using mdapy::cuda::PhononScattering;
    nb::class_<PhononScattering>(m, "PhononScattering")
        .def(nb::new_(&make_phonon_scattering), nb::kw_only(), nb::arg("frequencies"),
             nb::arg("vectors"), nb::arg("occupations"), nb::arg("irreducible"), nb::arg("live"),
             nb::arg("degenerate"), nb::arg("counts"), nb::arg("bonds"), nb::arg("terms"),
             nb::arg("star").none(), nb::arg("sigma"), nb::arg("variances").none(),
             nb::arg("layout").none(), nb::arg("scale"), nb::arg("most"), nb::arg("precision"),
             nb::arg("quartic").none())
        .def_prop_ro("at_once", &PhononScattering::at_once)
        .def_prop_ro("keeps_matrix", &PhononScattering::keeps_matrix)
        .def(
            "scatter",
            [](PhononScattering& p, std::int64_t slot, Integers second, Integers third,
               Flat times) {
                check_size(second.size(), times.size(), "second");
                check_size(third.size(), times.size(), "third");
                nb::gil_scoped_release release;
                p.scatter(slot, static_cast<std::int64_t>(times.size()), second.data(),
                          third.data(), times.data());
            },
            nb::arg("slot"), nb::arg("second"), nb::arg("third"), nb::arg("times"))
        .def(
            "scatter_four",
            [](PhononScattering& p, std::int64_t slot, Quadruplets quadruplets, Species times) {
                check_size(quadruplets.size(), 3 * times.size(), "quadruplets");
                const std::int64_t points = p.points();
                for (std::size_t i = 0; i < quadruplets.size(); ++i) {
                    if (quadruplets.data()[i] < 0 || quadruplets.data()[i] >= points) {
                        throw std::invalid_argument("quadruplets: no point of the mesh");
                    }
                }
                nb::gil_scoped_release release;
                p.scatter_four(slot, static_cast<std::int64_t>(times.size()), quadruplets.data(),
                               times.data());
            },
            nb::arg("slot"), nb::arg("quadruplets"), nb::arg("times"))
        .def(
            "scatter_masses",
            [](PhononScattering& p, std::int64_t slot, Integers points, Flat times,
               double beside) {
                check_size(points.size(), times.size(), "points");
                nb::gil_scoped_release release;
                p.scatter_masses(slot, static_cast<std::int64_t>(times.size()), points.data(),
                                 times.data(), beside);
            },
            nb::arg("slot"), nb::arg("points"), nb::arg("times"), nb::arg("beside"))
        .def("rates",
             [](const PhononScattering& p) {
                 const std::array<std::int64_t, 3> n = p.shape();
                 const auto t = static_cast<std::size_t>(n[0]), q = static_cast<std::size_t>(n[1]),
                            b = static_cast<std::size_t>(n[2]);
                 double *phonons, *four, *masses;
                 nb::object first = new_array<double>({t, q, b}, phonons);
                 nb::object second = new_array<double>({t, q, b}, four);
                 nb::object third = new_array<double>({q, b}, masses);
                 {
                     nb::gil_scoped_release release;
                     p.rates(phonons, four, masses);
                 }
                 return nb::make_tuple(first, second, third);
             })
        .def("rows",
             [](PhononScattering& p) {
                 const std::array<std::int64_t, 3> n = p.shape();
                 double* out;
                 nb::object rows = new_array<double>(
                     {static_cast<std::size_t>(n[0]), static_cast<std::size_t>(3 * n[2]),
                      static_cast<std::size_t>(3 * n[1] * n[2])},
                     out);
                 p.rows(out);
                 return rows;
             })
        .def("symmetrize", &PhononScattering::symmetrize,
             nb::call_guard<nb::gil_scoped_release>())
        .def(
            "multiply",
            [](PhononScattering& p, std::int64_t temperature, Flat x) {
                const std::array<std::int64_t, 3> n = p.shape();
                check_size(x.size(), static_cast<std::size_t>(3 * n[1] * n[2]), "x");
                double* y;
                nb::object out = new_array<double>({x.size()}, y);
                p.multiply(temperature, x.data(), y);
                return out;
            },
            nb::arg("temperature"), nb::arg("x"));
}
