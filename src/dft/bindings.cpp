// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// _dft: the plane-wave DFT of MDAPY on the GPU, in the GPU part beside _cuda or
// _hip (mdapy_cuda12._dft, mdapy_rocm6._dft; CMake option MDAPY_DFT, built with
// CUDA or with HIP of ROCm). Its pieces, numpy arrays in and out, in hartree
// atomic units.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#ifndef MDAPY_COMMIT
#define MDAPY_COMMIT "unknown"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "dft/core/portable.h"

#include "dft/blas/blas.h"
#include "dft/core/check.h"
#include "dft/core/device.h"
#include "dft/core/nccl.h"
#include "dft/fft/fft.h"
#include "dft/hamiltonian/hamiltonian.h"
#include "dft/lapack/lapack.h"
#include "dft/lattice/lattice.h"
#include "dft/orbital_free/bindings.h"
#include "dft/orbital_free/orbital_free.h"
#include "dft/propagation/chebyshev.h"
#include "dft/propagation/propagation.h"
#include "dft/response/gamma_rpa.h"
#include "dft/response/rpa.h"
#include "dft/response/velocity.h"
#include "dft/scf/augmentation.h"
#include "dft/scf/occupations.h"
#include "dft/scf/operator_changes.h"
#include "dft/scf/potentials.h"
#include "dft/scf/ewald.h"
#include "dft/scf/scf.h"
#include "dft/scf/structure.h"
#include "dft/solver/davidson.h"
#include "dft/solver/davidson_single.h"
#include "dft/xc/thermal.h"
#include "dft/xc/xc.h"

namespace nb = nanobind;
using mdapy::dft::Complex;
using mdapy::dft::DeviceArray;
using mdapy::dft::Int3;
using mdapy::dft::Lattice;
using mdapy::dft::Vec3;

namespace {

using Matrix = nb::ndarray<const double, nb::shape<3, 3>, nb::c_contig, nb::device::cpu>;
using Index = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Coefficients =
    nb::ndarray<const std::complex<double>, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ComplexBoxes =
    nb::ndarray<const std::complex<double>, nb::ndim<4>, nb::c_contig, nb::device::cpu>;
using RealBoxes = nb::ndarray<const double, nb::ndim<4>, nb::c_contig, nb::device::cpu>;
using Rows = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Grid3 = nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
using Kinds = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Spins = nb::ndarray<const double, nb::ndim<4>, nb::c_contig, nb::device::cpu>;

mdapy::dft::Functional functional_of(const std::string& name) {
    if (name == "lda_pw") return mdapy::dft::Functional::LdaPw;
    if (name == "lda_pw_mod") return mdapy::dft::Functional::LdaPwMod;
    if (name == "pbe") return mdapy::dft::Functional::Pbe;
    if (name == "pbe_pw") return mdapy::dft::Functional::PbePw;
    if (name == "pbesol") return mdapy::dft::Functional::PbeSol;
    if (name == "pbesol_pw") return mdapy::dft::Functional::PbeSolPw;
    if (name == "r2scan") return mdapy::dft::Functional::R2scan;
    if (name == "hse") return mdapy::dft::Functional::Hse;
    if (name == "lda_gdsmfb") return mdapy::dft::Functional::LdaGdsmfb;
    if (name == "kdt16") return mdapy::dft::Functional::Kdt16;
    throw std::invalid_argument("no functional named " + name);
}

template <class T>
nb::ndarray<nb::numpy, T> new_array(std::initializer_list<std::size_t> dims, T*& data) {
    std::size_t size = 1;
    for (const std::size_t d : dims) size *= d;
    data = new T[size];
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    return nb::ndarray<nb::numpy, T>(data, dims.size(), dims.begin(), owner);
}

Lattice lattice_of(Matrix a) { return Lattice::from_rows(a.data()); }

Int3 grid_of(std::array<int, 3> grid) { return {grid[0], grid[1], grid[2]}; }

std::size_t points_of(const Int3& g) { return static_cast<std::size_t>(g[0]) * g[1] * g[2]; }

const Complex* as_device(const std::complex<double>* p) { return reinterpret_cast<const Complex*>(p); }

// orbitals, when given: (tables (orbitals, points), angular) of each species
std::vector<mdapy::dft::SpeciesProjectors> species_of(nb::list tables, nb::list angular, nb::list dij, double dq,
                                                     nb::object orbitals = nb::none(),
                                                     nb::object spin_orbit = nb::none()) {
    if (nb::len(angular) != nb::len(tables) || nb::len(dij) != nb::len(tables))
        throw std::invalid_argument("tables, angular and dij of every species");
    nb::list chi;
    if (!orbitals.is_none()) {
        chi = nb::cast<nb::list>(orbitals);
        if (nb::len(chi) != nb::len(tables)) throw std::invalid_argument("the orbitals of every species");
    }
    std::vector<mdapy::dft::SpeciesProjectors> kinds;
    for (std::size_t s = 0; s < nb::len(tables); ++s) {
        auto t = nb::cast<Rows>(tables[s]);
        auto d = nb::cast<Rows>(dij[s]);
        mdapy::dft::SpeciesProjectors sp;
        sp.dq = dq;
        sp.points = static_cast<int>(t.shape(1));
        sp.tables.assign(t.data(), t.data() + t.size());
        sp.angular = nb::cast<std::vector<int>>(angular[s]);
        sp.dij.assign(d.data(), d.data() + d.size());
        if (!orbitals.is_none()) {
            nb::tuple o = nb::cast<nb::tuple>(chi[s]);
            auto ot = nb::cast<Rows>(o[0]);
            if (ot.shape(0) > 0 && ot.shape(1) != t.shape(1))
                throw std::invalid_argument("the orbitals take the points of the projectors");
            sp.orbital_tables.assign(ot.data(), ot.data() + ot.size());
            sp.orbital_angular = nb::cast<std::vector<int>>(o[1]);
        }
        if (!spin_orbit.is_none()) {
            // of each species None, D on spinors (2 w, 2 w) complex, or the
            // pair (D, F) of a fully relativistic one, F as
            // SpeciesProjectors::spin_angle
            nb::list so = nb::cast<nb::list>(spin_orbit);
            if (nb::len(so) != nb::len(tables)) throw std::invalid_argument("spin_orbit of every species");
            auto by_columns = [](nb::handle h, std::vector<double>& out) {
                auto m = nb::cast<nb::ndarray<const std::complex<double>, nb::ndim<2>, nb::c_contig, nb::device::cpu>>(h);
                const std::size_t w2 = m.shape(0);
                if (m.shape(1) != w2) throw std::invalid_argument("D and F on spinors are square");
                out.resize(2 * w2 * w2);
                for (std::size_t r = 0; r < w2; ++r)
                    for (std::size_t c = 0; c < w2; ++c) {
                        out[2 * (c * w2 + r)] = m(r, c).real();
                        out[2 * (c * w2 + r) + 1] = m(r, c).imag();
                    }
            };
            if (nb::isinstance<nb::tuple>(so[s])) {
                nb::tuple pair = nb::cast<nb::tuple>(so[s]);
                if (nb::len(pair) != 2) throw std::invalid_argument("spin_orbit of a species is D or (D, F)");
                by_columns(pair[0], sp.spin_orbit);
                by_columns(pair[1], sp.spin_angle);
                if (sp.spin_angle.size() != sp.spin_orbit.size())
                    throw std::invalid_argument("F takes the shape of D on spinors");
            } else if (!so[s].is_none()) {
                by_columns(so[s], sp.spin_orbit);
            }
        }
        kinds.push_back(std::move(sp));
    }
    return kinds;
}

using Coefficients1 = nb::ndarray<const std::complex<double>, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

std::vector<double> doubles_of(nb::handle h) {
    auto a = nb::cast<nb::ndarray<const double, nb::c_contig, nb::device::cpu>>(h);
    return std::vector<double>(a.data(), a.data() + a.size());
}

using Doubles1 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Integers3 = nb::ndarray<const std::int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

std::vector<Int3> triples_of(Integers3 a) {
    if (a.shape(1) != 3) throw std::invalid_argument("three integers a row");
    std::vector<Int3> rows(a.shape(0));
    for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = {a(i, 0), a(i, 1), a(i, 2)};
    return rows;
}

// of a pair of points of a mesh: (spin, first, second, from, count)
mdapy::dft::Rpa::States states_of(std::array<int, 5> s, std::array<int, 3> shift) {
    return {.spin = s[0], .first = s[1], .second = s[2], .shift = grid_of(shift), .from = s[3], .count = s[4]};
}

mdapy::dft::SpeciesAugmentation augmentation_of(nb::handle item) {
    mdapy::dft::SpeciesAugmentation sp;
    if (item.is_none()) return sp;
    nb::dict d = nb::cast<nb::dict>(item);
    sp.functions = nb::cast<int>(d["functions"]);
    sp.pair_start = nb::cast<std::vector<int>>(d["pair_start"]);
    sp.term_lm = nb::cast<std::vector<int>>(d["term_lm"]);
    sp.term_l = nb::cast<std::vector<int>>(d["term_l"]);
    sp.term_table = nb::cast<std::vector<int>>(d["term_table"]);
    sp.term_coef = nb::cast<std::vector<double>>(d["term_coef"]);
    sp.lmax = nb::cast<int>(d["lmax"]);
    sp.points = nb::cast<int>(d["points"]);
    auto t = nb::cast<Rows>(d["tables"]);
    sp.tables.assign(t.data(), t.data() + t.size());
    sp.dipoles = doubles_of(d["dipoles"]);
    return sp;
}

// the one-center data of a PAW species (paw.onecenter), or none
mdapy::dft::SpeciesOneCenter paw_of(nb::handle item) {
    mdapy::dft::SpeciesOneCenter sp;
    if (item.is_none()) return sp;
    nb::dict d = nb::cast<nb::dict>(item);
    sp.mesh = nb::cast<int>(d["mesh"]);
    sp.kkbeta = nb::cast<int>(d["kkbeta"]);
    sp.lmax_rho = nb::cast<int>(d["lmax_rho"]);
    sp.l2 = nb::cast<int>(d["l2"]);
    sp.lh = nb::cast<int>(d["lh"]);
    sp.functions = nb::cast<int>(d["functions"]);
    sp.dx = nb::cast<double>(d["dx"]);
    sp.r = doubles_of(d["r"]);
    sp.whole = doubles_of(d["whole"]);
    sp.inner = doubles_of(d["inner"]);
    sp.ww = doubles_of(d["ww"]);
    sp.sin_theta = doubles_of(d["sin"]);
    sp.cos_theta = doubles_of(d["cos"]);
    sp.ylm = doubles_of(d["ylm"]);
    sp.dylmt = doubles_of(d["dylmt"]);
    sp.dylmp = doubles_of(d["dylmp"]);
    sp.ae = doubles_of(d["ae"]);
    sp.ps = doubles_of(d["ps"]);
    sp.coef = doubles_of(d["coef"]);
    sp.pair = nb::cast<std::vector<int>>(d["pair"]);
    sp.ae_core = doubles_of(d["ae_core"]);
    sp.ps_core = doubles_of(d["ps_core"]);
    if (d.contains("fock")) sp.fock = doubles_of(d["fock"]);  // of a hybrid functional
    if (d.contains("ae_tau")) {  // of a meta-GGA
        sp.ae_tau = doubles_of(d["ae_tau"]);
        sp.ps_tau = doubles_of(d["ps_tau"]);
        sp.ae_core_tau = doubles_of(d["ae_core_tau"]);
        sp.ps_core_tau = doubles_of(d["ps_core_tau"]);
    }
    if (d.contains("small")) {  // of a fully relativistic dataset
        sp.small = doubles_of(d["small"]);
        sp.phi = doubles_of(d["phi"]);
    }
    sp.nx = static_cast<int>(sp.ww.size());
    sp.radial = sp.mesh > 0 ? static_cast<int>(sp.ae.size() / static_cast<std::size_t>(sp.mesh)) : 0;
    return sp;
}

std::vector<std::vector<double>> spins_of(Rows values) {
    std::vector<std::vector<double>> out;
    const std::size_t n = values.shape(1);
    for (std::size_t s = 0; s < values.shape(0); ++s) out.emplace_back(values.data() + s * n, values.data() + (s + 1) * n);
    return out;
}

std::vector<mdapy::dft::Atom> atoms_of(Rows positions, Kinds species) {
    if (positions.shape(1) != 3 || species.shape(0) != positions.shape(0))
        throw std::invalid_argument("positions (N, 3) and species (N,)");
    std::vector<mdapy::dft::Atom> atoms;
    for (std::size_t i = 0; i < species.shape(0); ++i)
        atoms.push_back({Vec3{positions.data()[3 * i], positions.data()[3 * i + 1], positions.data()[3 * i + 2]},
                         species.data()[i]});
    return atoms;
}

template <class T>
nb::object array_of(const std::vector<T>& values, std::initializer_list<std::size_t> dims);

// NumPy views of count doubles on the host, read-only or writable, valid
// while the call lasts: by reference, as an array without an owner would
// otherwise be copied
nb::object view_of(const double* values, std::size_t count) {
    const std::size_t shape[1] = {count};
    return nb::cast(nb::ndarray<nb::numpy, const double, nb::ndim<1>>(values, 1, shape, nb::handle()),
                    nb::rv_policy::reference);
}
nb::object writable_of(double* values, std::size_t count) {
    const std::size_t shape[1] = {count};
    return nb::cast(nb::ndarray<nb::numpy, double, nb::ndim<1>>(values, 1, shape, nb::handle()),
                    nb::rv_policy::reference);
}

template <class T>
nb::object array_of(const std::vector<T>& values, std::initializer_list<std::size_t> dims) {
    T* out = nullptr;
    auto result = new_array<T>(dims, out);
    std::copy(values.begin(), values.end(), out);
    return nb::object(result.cast());
}

mdapy::dft::Op op_of(const std::string& name) {
    if (name == "N") return mdapy::dft::Op::N;
    if (name == "T") return mdapy::dft::Op::T;
    if (name == "C") return mdapy::dft::Op::C;
    throw std::invalid_argument("a matrix is taken as it is (N), transposed (T) or conjugate transposed (C)");
}

// The linear algebra of the DFT on matrices of the host stored by columns, for
// the tests: H the scalars of the host (float64, float32, complex128,
// complex64), D those of the GPU with the same layout.
template <class H>
using Columns = nb::ndarray<const H, nb::ndim<2>, nb::f_contig, nb::device::cpu>;

template <class H>
nb::ndarray<nb::numpy, H> columns_of(std::size_t rows, std::size_t columns, H*& data) {
    data = new H[std::max<std::size_t>(rows * columns, 1)];
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<H*>(p); });
    const std::size_t shape[2] = {rows, columns};
    const std::int64_t strides[2] = {1, static_cast<std::int64_t>(rows)};
    return nb::ndarray<nb::numpy, H>(data, 2, shape, owner, strides);
}

template <class H, class D>
void bind_blas(nb::module_& m) {
    // op(a) op(b) of matrices stored by columns; small_tiles, when not negative,
    // the blocks the portable products of double precision take (Blas::set_small_tiles)
    m.def(
        "product",
        [](Columns<H> a, Columns<H> b, const std::string& ta, const std::string& tb, const std::string& kernels,
           int small_tiles) {
            const mdapy::dft::Op oa = op_of(ta), ob = op_of(tb);
            const int rows = static_cast<int>(oa == mdapy::dft::Op::N ? a.shape(0) : a.shape(1));
            const int k = static_cast<int>(oa == mdapy::dft::Op::N ? a.shape(1) : a.shape(0));
            const int kb = static_cast<int>(ob == mdapy::dft::Op::N ? b.shape(0) : b.shape(1));
            const int columns = static_cast<int>(ob == mdapy::dft::Op::N ? b.shape(1) : b.shape(0));
            if (k != kb) throw std::invalid_argument("the columns of op(a) are the rows of op(b)");
            DeviceArray<D> da, db, dc(static_cast<std::size_t>(rows) * columns);
            da.upload(reinterpret_cast<const D*>(a.data()), a.size());
            db.upload(reinterpret_cast<const D*>(b.data()), b.size());
            mdapy::dft::Blas blas(mdapy::dft::kernels_of(kernels));
            if (small_tiles >= 0) blas.set_small_tiles(small_tiles);
            D one{}, zero{};
            *reinterpret_cast<decltype(std::real(H{}))*>(&one) = 1;
            blas.gemm(oa, ob, rows, columns, k, one, da.data(), static_cast<int>(std::max<std::size_t>(a.shape(0), 1)),
                      db.data(), static_cast<int>(std::max<std::size_t>(b.shape(0), 1)), zero, dc.data(),
                      std::max(rows, 1));
            H* out = nullptr;
            auto c = columns_of<H>(static_cast<std::size_t>(rows), static_cast<std::size_t>(columns), out);
            dc.download(reinterpret_cast<D*>(out), dc.size());
            return c;
        },
        nb::arg("a").noconvert(), nb::arg("b").noconvert(), nb::arg("ta") = "N", nb::arg("tb") = "N",
        nb::arg("kernels") = "mdapy", nb::arg("small_tiles") = -1);
    // b r^-1 of b (m, n) and the upper triangle of r (n, n)
    m.def(
        "solve_upper",
        [](Columns<H> b, Columns<H> r, const std::string& kernels) {
            const int rows = static_cast<int>(b.shape(0)), n = static_cast<int>(b.shape(1));
            if (r.shape(0) != b.shape(1) || r.shape(1) != b.shape(1))
                throw std::invalid_argument("r is square, of the columns of b");
            DeviceArray<D> db, dr;
            db.upload(reinterpret_cast<const D*>(b.data()), b.size());
            dr.upload(reinterpret_cast<const D*>(r.data()), r.size());
            mdapy::dft::Blas blas(mdapy::dft::kernels_of(kernels));
            blas.trsm(rows, n, dr.data(), std::max(n, 1), db.data(), std::max(rows, 1));
            H* out = nullptr;
            auto x = columns_of<H>(b.shape(0), b.shape(1), out);
            db.download(reinterpret_cast<D*>(out), db.size());
            return x;
        },
        nb::arg("b").noconvert(), nb::arg("r").noconvert(), nb::arg("kernels") = "mdapy");
    // the eigenvalues (ascending) and the eigenvectors (the columns) of a
    // Hermitian matrix, of which the upper triangle is read; host_limit, when
    // not negative, is the largest matrix MDAPY's kernels take on the host;
    // full_double, when not negative, whether they take the GPU as one of
    // full double precision; panels_from, when not negative, the smallest
    // matrix they tridiagonalize in panels, none of them with one launch a step;
    // together_steps, when not negative, whether the steps of the small
    // matrices go in one launch; held_blocks, when positive, the blocks of that
    // launch with the trailing matrix in their shared memory, 0 never so;
    // count, when not negative, the eigenvectors asked for, the lowest: the
    // other columns hold nothing of use
    m.def(
        "eigh",
        [](Columns<H> a, const std::string& kernels, int host_limit, int full_double, int panels_from,
           int together_steps, int held_blocks, int count) {
            const int n = static_cast<int>(a.shape(0));
            if (a.shape(1) != a.shape(0)) throw std::invalid_argument("a square matrix");
            DeviceArray<D> da;
            da.upload(reinterpret_cast<const D*>(a.data()), a.size());
            mdapy::dft::Lapack lapack(mdapy::dft::kernels_of(kernels));
            if (host_limit >= 0) lapack.set_host_limit(host_limit);
            if (full_double >= 0) lapack.set_full_double(full_double > 0 ? 1 : 0);
            if (panels_from >= 0) {
                lapack.set_fused_limit(0);
                lapack.set_panels_from(panels_from);
            }
            if (together_steps >= 0) lapack.set_together_steps(together_steps);
            if (held_blocks >= 0) lapack.set_held_blocks(held_blocks);
            std::vector<double> values;
            lapack.eigh(da.data(), n, values, count);
            H* out = nullptr;
            auto vectors = columns_of<H>(a.shape(0), a.shape(0), out);
            da.download(reinterpret_cast<D*>(out), da.size());
            double* w = nullptr;
            auto eigenvalues = new_array<double>({values.size()}, w);
            std::copy(values.begin(), values.end(), w);
            return nb::make_tuple(eigenvalues, vectors);
        },
        nb::arg("a").noconvert(), nb::arg("kernels") = "mdapy", nb::arg("host_limit") = -1,
        nb::arg("full_double") = -1, nb::arg("panels_from") = -1, nb::arg("together_steps") = -1,
        nb::arg("held_blocks") = -1, nb::arg("count") = -1);
    // eigh of the count lowest eigenvectors as a rank of a group makes its
    // part, the columns [first, first + columns), where agree is what the
    // ranks answer: (eigenvalues, vectors, whether only the part was made,
    // the number the ranks compare or None when they were not asked);
    // back_limit and leaf as Lapack's, when not negative and positive
    m.def(
        "eigh_part",
        [](Columns<H> a, int count, int first, int columns, bool agree, int host_limit, int full_double,
           int back_limit, int leaf) {
            const int n = static_cast<int>(a.shape(0));
            if (a.shape(1) != a.shape(0)) throw std::invalid_argument("a square matrix");
            DeviceArray<D> da;
            da.upload(reinterpret_cast<const D*>(a.data()), a.size());
            mdapy::dft::Lapack lapack(mdapy::dft::Kernels::Mdapy);
            if (host_limit >= 0) lapack.set_host_limit(host_limit);
            if (full_double >= 0) lapack.set_full_double(full_double > 0 ? 1 : 0);
            if (back_limit >= 0) lapack.set_back_limit(back_limit);
            if (leaf > 0) lapack.set_leaf(leaf);
            std::optional<std::uint64_t> asked;
            mdapy::dft::Lapack::Part part{first, columns, [&](std::uint64_t hash) {
                                              asked = hash;
                                              return agree;
                                          }};
            std::vector<double> values;
            const bool parted = lapack.eigh(da.data(), n, values, count, part);
            H* out = nullptr;
            auto vectors = columns_of<H>(a.shape(0), a.shape(0), out);
            da.download(reinterpret_cast<D*>(out), da.size());
            double* w = nullptr;
            auto eigenvalues = new_array<double>({values.size()}, w);
            std::copy(values.begin(), values.end(), w);
            return nb::make_tuple(eigenvalues, vectors, parted,
                                  asked ? nb::cast(static_cast<unsigned long long>(*asked)) : nb::none());
        },
        nb::arg("a").noconvert(), nb::arg("count"), nb::arg("first"), nb::arg("columns"), nb::arg("agree") = true,
        nb::arg("host_limit") = -1, nb::arg("full_double") = -1, nb::arg("back_limit") = -1, nb::arg("leaf") = 0);
    // (info, r): the upper triangle of r is the Cholesky factor of a = r^H r, of
    // which the upper triangle is read; info is not zero when a is not positive
    // definite
    m.def(
        "cholesky",
        [](Columns<H> a, const std::string& kernels, int host_limit) {
            const int n = static_cast<int>(a.shape(0));
            if (a.shape(1) != a.shape(0)) throw std::invalid_argument("a square matrix");
            DeviceArray<D> da;
            da.upload(reinterpret_cast<const D*>(a.data()), a.size());
            mdapy::dft::Lapack lapack(mdapy::dft::kernels_of(kernels));
            if (host_limit >= 0) lapack.set_host_limit(host_limit);
            const int info = lapack.potrf(da.data(), n);
            H* out = nullptr;
            auto r = columns_of<H>(a.shape(0), a.shape(0), out);
            da.download(reinterpret_cast<D*>(out), da.size());
            return nb::make_tuple(info, r);
        },
        nb::arg("a").noconvert(), nb::arg("kernels") = "mdapy", nb::arg("host_limit") = -1);
}

// the operations of symmetry.payload of the Python part, of a cell of atoms
mdapy::dft::SymmetryInput symmetry_of(const nb::dict& d, std::size_t atoms) {
    mdapy::dft::SymmetryInput out;
    // inverse_transposes (K, 9), translations (K, 3),
    // atoms (K, N), harmonics (K, sum (2l+1)^2), lmax
    auto w = nb::cast<nb::ndarray<const int, nb::ndim<2>, nb::c_contig, nb::device::cpu>>(d["inverse_transposes"]);
    auto t = nb::cast<Rows>(d["translations"]);
    auto at = nb::cast<nb::ndarray<const int, nb::ndim<2>, nb::c_contig, nb::device::cpu>>(d["atoms"]);
    auto hm = nb::cast<Rows>(d["harmonics"]);
    const std::size_t ops = w.shape(0);
    if (w.shape(1) != 9 || t.shape(0) != ops || at.shape(0) != ops || hm.shape(0) != ops ||
        at.shape(1) != atoms)
        throw std::invalid_argument("the operations of the symmetry and their parts");
    out.lmax = nb::cast<int>(d["lmax"]);
    for (std::size_t k = 0; k < ops; ++k) {
        std::array<int, 9> matrix{};
        for (int j = 0; j < 9; ++j)
            matrix[static_cast<std::size_t>(j)] = w.data()[9 * k + static_cast<std::size_t>(j)];
        out.inverse_transposes.push_back(matrix);
        out.translations.push_back(Vec3{t.data()[3 * k], t.data()[3 * k + 1], t.data()[3 * k + 2]});
        out.atoms.emplace_back(at.data() + k * at.shape(1), at.data() + (k + 1) * at.shape(1));
        out.harmonics.emplace_back(hm.data() + k * hm.shape(1), hm.data() + (k + 1) * hm.shape(1));
    }
    if (d.contains("axial")) {  // tau det(C) C^T (K, 9), of the magnetization
        auto ax = nb::cast<Rows>(d["axial"]);
        if (ax.shape(0) != ops || ax.shape(1) != 9) throw std::invalid_argument("the magnetization of each operation");
        for (std::size_t k = 0; k < ops; ++k) {
            std::array<double, 9> inverse{};
            for (int j = 0; j < 9; ++j)
                inverse[static_cast<std::size_t>(j)] = ax.data()[9 * k + static_cast<std::size_t>(j)];
            out.axial.push_back(inverse);
        }
    }
    return out;
}

// the orbitals of an excited state, each (spin, name, occupation, band)
std::vector<mdapy::dft::FollowedOrbital> followed_of(const nb::list& rows) {
    std::vector<mdapy::dft::FollowedOrbital> out;
    for (const auto& row : rows) {
        const auto [spin, name, occupation, band] = nb::cast<std::tuple<int, int, double, int>>(row);
        if (spin != 0 && spin != 1) throw std::invalid_argument("an orbital of spin 0 or 1");
        out.push_back({spin, name, occupation, band});
    }
    return out;
}

// a group of processes into the input of a run, its group_rank to group_nccl
template <class Input>
void take_group(Input& in, nb::handle group) {
    // (rank, size, sum, exchange, gather, barrier, device) of a band
    // group, run with the GIL, each in place on views of host
    // buffers: sum(x) the sum over the group of a 1-D float64 array
    // into it, the same on every rank; exchange(send, sends, recv,
    // recvs) an all-to-all of the counts sends to each rank and recvs
    // from each into recv; gather(send, recv, counts) every rank's
    // send in rank order into recv; barrier() returns once every
    // rank has called it; device whether the processes share a node;
    // nccl the identifier of an NCCL communicator (bytes) or None
    auto g = nb::cast<nb::tuple>(group);
    if (g.size() != 8) throw std::invalid_argument("the band group is eight things");
    in.group_rank = nb::cast<int>(g[0]);
    in.group_size = nb::cast<int>(g[1]);
    in.group_device = nb::cast<bool>(g[6]);
    if (!g[7].is_none()) {
        const auto id = nb::cast<nb::bytes>(g[7]);
        in.group_nccl.assign(id.c_str(), id.c_str() + id.size());
    }
    nb::object sum = g[2], exchange = g[3], gather = g[4], barrier = g[5];
    in.group_barrier = [barrier]() {
        nb::gil_scoped_acquire gil;
        try {
            barrier();
        } catch (nb::python_error& error) {
            throw std::runtime_error(std::string("the barrier of the band group: ") + error.what());
        }
    };
    in.group_sum = [sum](double* x, std::size_t count) {
        nb::gil_scoped_acquire gil;
        try {
            sum(writable_of(x, count));
        } catch (nb::python_error& error) {
            throw std::runtime_error(std::string("the sum over the band group: ") + error.what());
        }
    };
    in.group_exchange = [exchange](const double* send, const std::vector<std::size_t>& sends, double* recv,
                                   const std::vector<std::size_t>& recvs) {
        nb::gil_scoped_acquire gil;
        try {
            std::size_t out = 0, in_count = 0;
            for (const auto c : recvs) out += c;
            for (const auto c : sends) in_count += c;
            exchange(view_of(send, in_count), nb::cast(sends), writable_of(recv, out), nb::cast(recvs));
        } catch (nb::python_error& error) {
            throw std::runtime_error(std::string("the exchange of the band group: ") + error.what());
        }
    };
    in.group_gather = [gather](const double* send, std::size_t count, double* recv,
                               const std::vector<std::size_t>& counts) {
        nb::gil_scoped_acquire gil;
        try {
            std::size_t out = 0;
            for (const auto c : counts) out += c;
            gather(view_of(send, count), writable_of(recv, out), nb::cast(counts));
        } catch (nb::python_error& error) {
            throw std::runtime_error(std::string("the gather of the band group: ") + error.what());
        }
    };
}

// what Rpa and the one of Gamma alone in real arithmetic have alike
template <class R>
void bind_response(nb::class_<R>& c) {
    c
        .def("__init__",
             [](R* self, Matrix a, std::array<int, 3> grid, double cutoff, nb::list tables,
                nb::list angular, nb::list dij, double dq, Rows positions, Kinds species, Spins potential,
                const std::string& kernels) {
                 if (static_cast<int>(potential.shape(1)) != grid[0] || static_cast<int>(potential.shape(2)) != grid[1] ||
                     static_cast<int>(potential.shape(3)) != grid[2])
                     throw std::invalid_argument("a potential (spins, n1, n2, n3) on the grid");
                 new (self) R(lattice_of(a), grid_of(grid), cutoff, species_of(tables, angular, dij, dq),
                              atoms_of(positions, species), std::span(potential.data(), potential.size()),
                              mdapy::dft::kernels_of(kernels));
             },
             nb::arg("a"), nb::arg("grid"), nb::arg("cutoff"), nb::arg("tables"), nb::arg("angular"), nb::arg("dij"),
             nb::arg("dq"), nb::arg("positions"), nb::arg("species"), nb::arg("potential"),
             nb::arg("kernels") = "mdapy")
        // the eigenvalues of a k-point, those of the lowest keep bands kept with them
        .def(
            "solve",
            [](R& r, std::size_t slot, int spin, std::array<double, 3> k, int keep) {
                std::vector<double> e;
                {
                    nb::gil_scoped_release released;
                    e = r.solve(slot, spin, Vec3{k[0], k[1], k[2]}, keep);
                }
                return array_of(e, {e.size()});
            },
            nb::arg("slot"), nb::arg("spin"), nb::arg("k"), nb::arg("keep") = -1)
        .def("occupy", [](R& r, std::size_t slot, Doubles1 f) {
            r.occupy(slot, std::span(f.data(), f.size()));
        })
        .def("set_mesh", &R::set_mesh)
        .def("add_point", [](R& r, std::array<double, 3> k, std::size_t from, Kinds source,
                             Coefficients1 phase, bool conjugate) {
            r.add_point(Vec3{k[0], k[1], k[2]}, from, std::span(source.data(), source.size()),
                        std::span(as_device(phase.data()), phase.size()), conjugate);
        })
        .def_prop_ro("exchange_grid", [](const R& r) {
            const Int3 g = r.exchange_grid();
            return nb::make_tuple(g[0], g[1], g[2]);
        })
        .def(
            "begin",
            [](R& r, Integers3 components, Doubles1 roots, Doubles1 frequencies, bool zero,
               std::vector<std::complex<double>> others) {
                const auto z = std::span(as_device(others.data()), others.size());
                r.begin(triples_of(components), {roots.data(), roots.data() + roots.size()},
                        {frequencies.data(), frequencies.data() + frequencies.size()}, zero, {z.begin(), z.end()});
            },
            nb::arg("components"), nb::arg("roots"), nb::arg("frequencies"), nb::arg("zero"),
            nb::arg("others") = std::vector<std::complex<double>>{})
        .def("add", [](R& r, int spin, Kinds first, Kinds second, Integers3 shifts, double scale) {
            const auto moved = triples_of(shifts);
            nb::gil_scoped_release released;
            r.add(spin, std::span(first.data(), first.size()), std::span(second.data(), second.size()), moved, scale);
        })
        // the tensors of q = 0, (cutoffs, frequencies, 3, 3) by columns
        .def("screen", [](R& r, Kinds counts, Rows windows, Rows combinations, Rows directions) {
            std::vector<Complex> x;
            {
                nb::gil_scoped_release released;
                x = r.screen(std::span(counts.data(), counts.size()), std::span(windows.data(), windows.size()),
                             std::span(combinations.data(), combinations.size()),
                             std::span(directions.data(), directions.size()));
            }
            std::complex<double>* out = nullptr;
            auto result = new_array<std::complex<double>>(
                {counts.size(), x.size() / (9 * counts.size()), std::size_t{3}, std::size_t{3}}, out);
            std::copy_n(reinterpret_cast<const std::complex<double>*>(x.data()), x.size(), out);
            return result;
        })
        // states: (spin, first, second, from, count); flat, in the order of Elements
        .def("elements", [](R& r, std::array<int, 5> states, std::array<int, 3> shift,
                            Integers3 components, Coefficients1 phases, bool conjugate, int low, int high) {
            mdapy::dft::Rpa::Elements e;
            {
                nb::gil_scoped_release released;
                e = r.elements(states_of(states, shift), triples_of(components),
                               std::span(as_device(phases.data()), phases.size()), conjugate, low, high);
            }
            return nb::make_tuple(array_of(e.imaginary, {e.imaginary.size()}), array_of(e.others, {e.others.size()}));
        })
        .def("exchange_of", [](R& r, std::array<int, 5> states, std::array<int, 3> shift, Doubles1 v) {
            const auto x = r.exchange_of(states_of(states, shift), std::span(v.data(), v.size()));
            return array_of(x, {x.size()});
        })
        .def("expectations", [](R& r, std::array<int, 5> states, Doubles1 v) {
            const auto x = r.expectations(states_of(states, {0, 0, 0}), std::span(v.data(), v.size()));
            return array_of(x, {x.size()});
        });
}

}  // namespace

NB_MODULE(_dft, m) {
    // the runtime of the device this module was built with: "CUDA" or "HIP"
    m.attr("api") = MDAPY_GPU_API;
    // the commit of the sources (cmake/commit.cmake)
    m.attr("commit") = MDAPY_COMMIT;
    nb::exception<mdapy::dft::NoHybridStart>(m, "NoHybridStart");
    // the gradient correction of noncollinear spins without spin-orbit
    // coupling or an axis (xc::noncollinear_exchange): multi-collinear below
    // zeta = |m| / N of "below", collinear along m above "above", on "pairs"
    // pairs of directions; with an axis the smooth signed size of "terms"
    {
        nb::dict gga;
        gga["below"] = mdapy::dft::xc::kMulticollinearBelow;
        gga["above"] = mdapy::dft::xc::kCollinearAbove;
        gga["pairs"] = static_cast<int>(
            mdapy::dft::multicollinear_directions(mdapy::dft::kMulticollinearOrder).size() / 4);
        gga["terms"] = mdapy::dft::xc::kSmoothTerms;
        m.attr("noncollinear_constants") = gga;
    }
    m.def("device_name", [] { return std::string(mdapy::dft::device_name()); });
    m.def("device_count", &mdapy::dft::device_count);
    // the libraries of the vendor, cuBLAS, cuFFT and cuSOLVER with CUDA,
    // hipBLAS, hipFFT and hipSOLVER with HIP, loaded here if they were not
    // (RuntimeError saying what to install if they cannot be): the files of
    // all of them, and of those they need that were loaded the same way
    m.def("vendor_libraries", [] { return mdapy::dft::vendor::load_all(); });
    // NCCL (RCCL with HIP), loaded here if it was not: whether it could be,
    // and a new identifier of a communicator for the processes of a band group
    m.def("nccl_available", &mdapy::dft::nccl::available);
    // the PCI bus of the current device, which tells GPUs apart across
    // processes whatever devices each sees
    m.def("device_bus_id", [] {
        int device = 0;
        mdapy::dft::check_cuda(cudaGetDevice(&device), "cudaGetDevice");
        char id[64] = {};
        mdapy::dft::check_cuda(cudaDeviceGetPCIBusId(id, sizeof id, device), "cudaDeviceGetPCIBusId");
        return std::string(id);
    });
    m.def("nccl_unique_id", [] {
        const auto id = mdapy::dft::nccl::unique_id();
        return nb::bytes(id.internal, sizeof id.internal);
    });
    bind_blas<double, double>(m);
    bind_blas<float, float>(m);
    bind_blas<std::complex<double>, Complex>(m);
    bind_blas<std::complex<float>, cuComplex>(m);
    // count doubles of the GPU, each of the bytes 0x3F, scaled by alpha
    // (Blas::scal): their values at the indices `at` (count may pass 2^31)
    m.def(
        "scale_at",
        [](std::size_t count, double alpha, const std::string& kernels, const std::vector<std::size_t>& at) {
            for (const std::size_t i : at)
                if (i >= count) throw std::out_of_range("an index beyond the array");
            DeviceArray<double> x(count);
            mdapy::dft::check_cuda(cudaMemset(x.data(), 0x3F, count * sizeof(double)), "cudaMemset");
            mdapy::dft::Blas blas(mdapy::dft::kernels_of(kernels));
            blas.scal(count, alpha, x.data());
            std::vector<double> out(at.size());
            for (std::size_t i = 0; i < at.size(); ++i)
                mdapy::dft::check_cuda(
                    cudaMemcpy(&out[i], x.data() + at[i], sizeof(double), cudaMemcpyDeviceToHost),
                    "cudaMemcpy from the GPU");
            return out;
        },
        nb::arg("count"), nb::arg("alpha"), nb::arg("kernels"), nb::arg("at"));
    // (major, minor) of the compute capability of the current device
    m.def("device_capability", [] {
        int device = 0, major = 0, minor = 0;
        mdapy::dft::check_cuda(cudaGetDevice(&device), "cudaGetDevice");
        mdapy::dft::check_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device),
                               "cudaDeviceGetAttribute");
        mdapy::dft::check_cuda(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device),
                               "cudaDeviceGetAttribute");
        return nb::make_tuple(major, minor);
    });
    // the smallest block (bytes) that the mailboxes of a band group of more
    // than two processes sum in two passes; negative for the default (tests)
    m.def("set_group_scatter", [](long long bytes) { mdapy::dft::set_group_scatter(bytes); });
    // the bands of a block of the exact exchange at Gamma; 0 for the default (tests)
    m.def("set_exchange_block", [](int bands) { mdapy::dft::set_exchange_block(bands); });
    m.def("set_eigh_parts", [](int smallest) { mdapy::dft::set_eigh_parts(smallest); });
    m.def("eigh_parts_made", []() { return mdapy::dft::eigh_parts_made(); });
    m.def("set_device", [](int index) {
        if (index < 0 || index >= mdapy::dft::device_count())
            throw std::invalid_argument("no GPU " + std::to_string(index) + " of the " +
                                        std::to_string(mdapy::dft::device_count()) + " this process sees");
        mdapy::dft::check_cuda(cudaSetDevice(index), "cudaSetDevice");
    });
    // the memory of the stream-ordered pool of the current device (bytes): in
    // use and reserved, now and at their peaks since reset_memory_peaks, and
    // the free and total memory of the device
    m.def("memory", [] {
        const mdapy::dft::PoolMemory p = mdapy::dft::pool_memory();
        nb::dict out;
        out["in_use"] = p.in_use;
        out["in_use_peak"] = p.in_use_peak;
        out["reserved"] = p.reserved;
        out["reserved_peak"] = p.reserved_peak;
        out["free"] = p.free;
        out["total"] = p.total;
        return out;
    });
    m.def("reset_memory_peaks", &mdapy::dft::reset_pool_peaks);

    m.def("reciprocal", [](Matrix a) {
        const Lattice lattice = lattice_of(a);
        double* b = nullptr;
        auto out = new_array<double>({3, 3}, b);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) b[3 * i + j] = lattice.b[i][j];
        return nb::make_tuple(out, lattice.volume);
    });
    m.def("good_size", &mdapy::dft::good_size, nb::arg("n"), nb::arg("factor") = 1);
    // the Ewald sum of point charges (atoms,) at Cartesian positions (atoms, 3)
    // in the cell of rows a, bohr: (energy, forces (atoms, 3), dE/d epsilon
    // (3, 3)), hartree
    m.def("ewald", [](Matrix a, Rows positions, nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> z) {
        if (positions.shape(1) != 3 || positions.shape(0) != z.shape(0))
            throw std::invalid_argument("positions (atoms, 3) and a charge for each");
        const auto r = mdapy::dft::ewald(a.data(), std::vector<double>(positions.data(), positions.data() + positions.size()),
                                         std::vector<double>(z.data(), z.data() + z.size()));
        const std::size_t n = z.shape(0);
        return nb::make_tuple(r.energy, array_of(r.forces, {n, 3}),
                              array_of(std::vector<double>(r.strain.begin(), r.strain.end()), {3, 3}));
    });
    // sum_i w_i f_{kind_i}(G) exp(-2 pi i m.tau_i) on the Miller indices m (n, 3)
    // of fractional positions tau (atoms, 3), factors (species, n): (n,) complex
    m.def("structure_sum", [](nb::ndarray<const std::int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> miller,
                              Rows positions, Kinds kinds, nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> w,
                              Rows factors) {
        const std::size_t n = miller.shape(0), atoms = kinds.shape(0);
        if (miller.shape(1) != 3 || factors.shape(1) != n || positions.shape(0) != atoms || positions.shape(1) != 3 ||
            w.shape(0) != atoms)
            throw std::invalid_argument("miller (n, 3), factors (species, n), positions (atoms, 3), kinds and weights");
        for (std::size_t i = 0; i < atoms; ++i)
            if (kinds.data()[i] < 0 || static_cast<std::size_t>(kinds.data()[i]) >= factors.shape(0))
                throw std::invalid_argument("a kind without its factors");
        DeviceArray<int> places;
        places.upload(miller.data(), miller.size());
        DeviceArray<double> f;
        f.upload(factors.data(), factors.size());
        DeviceArray<Complex> out(n);
        mdapy::dft::structure_sum(places.data(), n, std::vector<double>(positions.data(), positions.data() + positions.size()),
                                  std::vector<int>(kinds.data(), kinds.data() + atoms),
                                  std::vector<double>(w.data(), w.data() + atoms), f.data(), out.data());
        std::complex<double>* host = nullptr;
        auto result = new_array<std::complex<double>>({n}, host);
        out.download(reinterpret_cast<Complex*>(host), n);
        return result;
    });
    m.def(
        "fft_grid",
        [](Matrix a, double cutoff, std::array<int, 3> factors) {
            return mdapy::dft::fft_grid(lattice_of(a), cutoff, Int3{factors[0], factors[1], factors[2]});
        },
        nb::arg("a"), nb::arg("cutoff"), nb::arg("factors") = std::array<int, 3>{1, 1, 1});
    m.def(
        "sphere",
        [](Matrix a, std::array<double, 3> k, double cutoff, std::array<int, 3> grid, bool real) {
            const auto sphere =
                mdapy::dft::make_sphere(lattice_of(a), Vec3{k[0], k[1], k[2]}, cutoff, grid_of(grid), real);
            const std::size_t n = sphere.size();
            std::int32_t* miller = nullptr;
            double* kinetic = nullptr;
            std::int64_t *box = nullptr, *partner = nullptr;
            auto m_out = new_array<std::int32_t>({n, 3}, miller);
            auto k_out = new_array<double>({n}, kinetic);
            auto b_out = new_array<std::int64_t>({n}, box);
            auto p_out = new_array<std::int64_t>({n}, partner);
            for (std::size_t g = 0; g < n; ++g) {
                for (int i = 0; i < 3; ++i) miller[3 * g + i] = sphere.miller[g][i];
                kinetic[g] = sphere.kinetic[g];
                box[g] = sphere.box[g];
                partner[g] = sphere.partner[g];
            }
            return nb::make_tuple(m_out, k_out, b_out, p_out);
        },
        nb::arg("a"), nb::arg("k"), nb::arg("cutoff"), nb::arg("grid"), nb::arg("half") = false);
    // the Miller indices (n, 3) of the fields of a wave vector, in the order of the response
    m.def(
        "wave_sphere",
        [](Matrix a, std::array<double, 3> q, double cutoff, std::array<int, 3> grid) {
            const auto sphere = mdapy::dft::wave_sphere(lattice_of(a), Vec3{q[0], q[1], q[2]}, cutoff, grid_of(grid));
            std::int32_t* miller = nullptr;
            auto out = new_array<std::int32_t>({sphere.size(), 3}, miller);
            for (std::size_t g = 0; g < sphere.size(); ++g)
                for (std::size_t i = 0; i < 3; ++i) miller[3 * g + i] = sphere.miller[g][i];
            return out;
        },
        nb::arg("a"), nb::arg("q"), nb::arg("cutoff"), nb::arg("grid"));
    m.def(
        "monkhorst_pack",
        [](std::array<int, 3> n, std::array<double, 3> offset, bool time_reversal) {
            const auto points = mdapy::dft::monkhorst_pack(grid_of(n), Vec3{offset[0], offset[1], offset[2]},
                                                           time_reversal);
            const std::size_t count = points.k.size();
            double *k = nullptr, *w = nullptr;
            auto k_out = new_array<double>({count, 3}, k);
            auto w_out = new_array<double>({count}, w);
            for (std::size_t i = 0; i < count; ++i) {
                for (int j = 0; j < 3; ++j) k[3 * i + j] = points.k[i][j];
                w[i] = points.weight[i];
            }
            return nb::make_tuple(k_out, w_out);
        },
        nb::arg("n"), nb::arg("offset"), nb::arg("time_reversal") = true);
    m.def("grid_of_spacing", [](Matrix a, double spacing) {
        return mdapy::dft::grid_of_spacing(lattice_of(a), spacing);
    });

    // the bands of coefficients (count, n) of a sphere to their values on the
    // grid (count, n1, n2, n3), on the GPU; with window >= 0, the transform of
    // the planes of the first index within window of 0 (see Fft)
    m.def("to_real_space", [](Coefficients c, Index box, std::array<int, 3> grid, const std::string& kernels,
                              int window) {
        const Int3 g = grid_of(grid);
        const std::size_t points = points_of(g);
        const int count = static_cast<int>(c.shape(0));
        const std::size_t n = c.shape(1);
        if (box.shape(0) != n) throw std::invalid_argument("one place in the box per plane wave");
        mdapy::dft::Fft fft(g, mdapy::dft::kernels_of(kernels));
        DeviceArray<Complex> coefficients, boxes(count * points);
        coefficients.upload(as_device(c.data()), c.size());
        DeviceArray<std::int64_t> places;
        places.upload(box.data(), n);
        const int w = fft.window_of(window);
        mdapy::dft::scatter_window(coefficients.data(), n, places.data(), nullptr, count, boxes.data(), g, w);
        fft.to_real(boxes.data(), count, w);
        std::complex<double>* out = nullptr;
        auto values = new_array<std::complex<double>>(
            {static_cast<std::size_t>(count), static_cast<std::size_t>(g[0]),
             static_cast<std::size_t>(g[1]), static_cast<std::size_t>(g[2])},
            out);
        boxes.download(reinterpret_cast<Complex*>(out), boxes.size());
        return values;
    }, nb::arg("c"), nb::arg("box"), nb::arg("grid"), nb::arg("kernels") = "mdapy", nb::arg("window") = -1);
    // the values (count, n1, n2, n3) on the grid to the coefficients of a sphere,
    // divided by the points of the grid: the inverse of to_real_space; with
    // window >= 0, of a sphere within window of 0 along the first index; with
    // field (n1, n2, n3), of the values times it
    m.def("to_coefficients", [](ComplexBoxes v, Index box, const std::string& kernels, int window,
                                std::optional<Grid3> field) {
        const Int3 g{static_cast<int>(v.shape(1)), static_cast<int>(v.shape(2)),
                     static_cast<int>(v.shape(3))};
        const std::size_t points = points_of(g);
        const int count = static_cast<int>(v.shape(0));
        const std::size_t n = box.shape(0);
        mdapy::dft::Fft fft(g, mdapy::dft::kernels_of(kernels));
        DeviceArray<Complex> boxes, coefficients(count * n);
        boxes.upload(as_device(v.data()), v.size());
        DeviceArray<std::int64_t> places;
        places.upload(box.data(), n);
        DeviceArray<double> f;
        if (field) {
            if (field->size() != points) throw std::invalid_argument("a field of the grid of the values");
            f.upload(field->data(), points);
        }
        fft.to_reciprocal(boxes.data(), count, fft.window_of(window), field ? f.data() : nullptr);
        mdapy::dft::gather(boxes.data(), points, places.data(), n, count,
                           1.0 / static_cast<double>(points), coefficients.data());
        std::complex<double>* out = nullptr;
        auto c = new_array<std::complex<double>>({static_cast<std::size_t>(count), n}, out);
        coefficients.download(reinterpret_cast<Complex*>(out), coefficients.size());
        return c;
    }, nb::arg("v"), nb::arg("box"), nb::arg("kernels") = "mdapy", nb::arg("window") = -1,
       nb::arg("field").none() = nb::none());
    // real wavefunctions of Gamma: the coefficients of a half sphere to real
    // values on the grid, and back; window as to_real_space and to_coefficients
    m.def("to_real_space_gamma",
          [](Coefficients c, Index box, Index partner, std::array<int, 3> grid, const std::string& kernels,
             int window) {
              const Int3 g = grid_of(grid);
              mdapy::dft::Fft fft(g, mdapy::dft::kernels_of(kernels));
              const std::size_t spectrum = fft.spectrum(), points = fft.points();
              const int count = static_cast<int>(c.shape(0));
              const std::size_t n = c.shape(1);
              DeviceArray<Complex> coefficients, spec(count * spectrum);
              coefficients.upload(as_device(c.data()), c.size());
              DeviceArray<std::int64_t> places, partners;
              places.upload(box.data(), n);
              partners.upload(partner.data(), n);
              const int w = fft.window_of(window);
              mdapy::dft::scatter_window(coefficients.data(), n, places.data(), partners.data(), count, spec.data(),
                                         Int3{g[0], g[1], g[2] / 2 + 1}, w);
              DeviceArray<double> values(count * points);
              fft.to_real(spec.data(), values.data(), count, w);
              double* out = nullptr;
              auto result = new_array<double>(
                  {static_cast<std::size_t>(count), static_cast<std::size_t>(g[0]),
                   static_cast<std::size_t>(g[1]), static_cast<std::size_t>(g[2])},
                  out);
              values.download(out, values.size());
              return result;
          },
          nb::arg("c"), nb::arg("box"), nb::arg("partner"), nb::arg("grid"), nb::arg("kernels") = "mdapy",
          nb::arg("window") = -1);
    m.def("to_coefficients_gamma", [](RealBoxes v, Index box, const std::string& kernels, int window) {
        const Int3 g{static_cast<int>(v.shape(1)), static_cast<int>(v.shape(2)),
                     static_cast<int>(v.shape(3))};
        mdapy::dft::Fft fft(g, mdapy::dft::kernels_of(kernels));
        const std::size_t spectrum = fft.spectrum(), points = fft.points();
        const int count = static_cast<int>(v.shape(0));
        const std::size_t n = box.shape(0);
        DeviceArray<double> values;
        values.upload(v.data(), v.size());
        DeviceArray<Complex> spec(count * spectrum), coefficients(count * n);
        fft.to_reciprocal(values.data(), spec.data(), count, fft.window_of(window));
        DeviceArray<std::int64_t> places;
        places.upload(box.data(), n);
        mdapy::dft::gather(spec.data(), spectrum, places.data(), n, count,
                           1.0 / static_cast<double>(points), coefficients.data());
        std::complex<double>* out = nullptr;
        auto c = new_array<std::complex<double>>({static_cast<std::size_t>(count), n}, out);
        coefficients.download(reinterpret_cast<Complex*>(out), coefficients.size());
        return c;
    }, nb::arg("v"), nb::arg("box"), nb::arg("kernels") = "mdapy", nb::arg("window") = -1);
    // functions on a coarse grid carried to a fine one through their Fourier
    // components, (count, n1, n2, n3) complex values in and out
    m.def("to_fine_grid", [](ComplexBoxes v, std::array<int, 3> fine, const std::string& kernels) {
        const Int3 coarse{static_cast<int>(v.shape(1)), static_cast<int>(v.shape(2)),
                          static_cast<int>(v.shape(3))};
        const Int3 f = grid_of(fine);
        const int count = static_cast<int>(v.shape(0));
        mdapy::dft::Fft small(coarse, mdapy::dft::kernels_of(kernels)), large(f, mdapy::dft::kernels_of(kernels));
        mdapy::dft::Transfer transfer(coarse, f);
        DeviceArray<Complex> a, b(count * large.points());
        a.upload(as_device(v.data()), v.size());
        small.to_reciprocal(a.data(), count);
        transfer.to_fine(a.data(), b.data(), count);
        large.to_real(b.data(), count);
        // the round trip of the coarse transform multiplied by its points
        std::complex<double>* out = nullptr;
        auto result = new_array<std::complex<double>>(
            {static_cast<std::size_t>(count), static_cast<std::size_t>(f[0]),
             static_cast<std::size_t>(f[1]), static_cast<std::size_t>(f[2])},
            out);
        b.download(reinterpret_cast<Complex*>(out), b.size());
        const double scale = 1.0 / static_cast<double>(small.points());
        for (std::size_t i = 0; i < b.size(); ++i) out[i] *= scale;
        return result;
    }, nb::arg("v"), nb::arg("fine"), nb::arg("kernels") = "mdapy");

    // the exchange-correlation functional at points: rho (n, 2) the spin
    // densities, sigma (n, 3) the products of their gradients; the energy per
    // volume, its derivatives by the densities (n, 2) and by sigma (n, 3);
    // polarized and tau of a meta-GGA alone
    m.def(
        "xc",
        [](const std::string& name, Rows rho, Rows sigma, double threshold, bool polarized, nb::object tau) {
            const mdapy::dft::Functional functional = functional_of(name);
            const std::size_t n = rho.shape(0);
            if (rho.shape(1) != 2 || sigma.shape(0) != n || sigma.shape(1) != 3)
                throw std::invalid_argument("rho is (n, 2) and sigma (n, 3)");
            DeviceArray<double> r, s, f(n), v(2 * n), vs(3 * n), t, vt(2 * n);
            r.upload(rho.data(), 2 * n);
            s.upload(sigma.data(), 3 * n);
            const bool meta = mdapy::dft::xc::meta(functional);
            if (meta) {  // tau (n, 2) of each spin, halves without spin
                if (tau.is_none()) throw std::invalid_argument("a meta-GGA takes tau");
                const Rows kinetic = nb::cast<Rows>(tau);
                if (kinetic.shape(0) != n || kinetic.shape(1) != 2) throw std::invalid_argument("tau is (n, 2)");
                t.upload(kinetic.data(), 2 * n);
                mdapy::dft::evaluate_meta(functional, n, r.data(), s.data(), t.data(), f.data(), v.data(), vs.data(),
                                          vt.data(), polarized);
            } else {
                mdapy::dft::evaluate_xc(functional, n, r.data(), s.data(), threshold, f.data(), v.data(), vs.data());
            }
            double *fo = nullptr, *vo = nullptr, *so = nullptr;
            auto f_out = new_array<double>({n}, fo);
            auto v_out = new_array<double>({n, 2}, vo);
            auto s_out = new_array<double>({n, 3}, so);
            f.download(fo, n);
            v.download(vo, 2 * n);
            vs.download(so, 3 * n);
            if (!meta) return nb::make_tuple(f_out, v_out, s_out);
            double* to = nullptr;
            auto t_out = new_array<double>({n, 2}, to);
            vt.download(to, 2 * n);
            return nb::make_tuple(f_out, v_out, s_out, t_out);
        },
        nb::arg("name"), nb::arg("rho"), nb::arg("sigma"), nb::arg("threshold") = 1e-10,
        nb::arg("polarized") = true, nb::arg("tau").none() = nb::none());

    // its second derivatives, the changes of (v_up, v_dn, vs_uu, vs_ud, vs_dd)
    // by each input: (inputs, n, 5), evaluate_xc_second's
    m.def(
        "xc_second",
        [](const std::string& name, Rows rho, Rows sigma, double threshold, bool polarized) {
            const mdapy::dft::Functional functional = functional_of(name);
            const std::size_t n = rho.shape(0);
            if (rho.shape(1) != 2 || sigma.shape(0) != n || sigma.shape(1) != 3)
                throw std::invalid_argument("rho is (n, 2) and sigma (n, 3)");
            const std::size_t gga = mdapy::dft::xc::gradient(functional) ? 1 : 0;
            const std::size_t inputs = polarized ? 2 + 3 * gga : 1 + gga;
            DeviceArray<double> r, s, by(5 * inputs * n);
            r.upload(rho.data(), 2 * n);
            s.upload(sigma.data(), 3 * n);
            mdapy::dft::evaluate_xc_second(functional, n, r.data(), s.data(), threshold, polarized, by.data());
            std::vector<double> flat(5 * inputs * n);
            by.download(flat.data(), flat.size());
            double* out = nullptr;
            auto result = new_array<double>({inputs, n, 5}, out);
            for (std::size_t d = 0; d < inputs; ++d)
                for (std::size_t i = 0; i < n; ++i)
                    for (std::size_t c = 0; c < 5; ++c)
                        out[(d * n + i) * 5 + c] = flat[5 * d * n + (c < 2 ? 2 * i + c : 2 * n + 3 * i + c - 2)];
            return result;
        },
        nb::arg("name"), nb::arg("rho"), nb::arg("sigma"), nb::arg("threshold") = 1e-10, nb::arg("polarized") = true);

    // a functional of the electron temperature at points: rho (n, 2) the spin
    // densities, kt in hartree and, of KDT16, sigma (n, 3) the products of
    // their gradients; the free energy per volume (n), its derivatives by the
    // densities (n, 2), kt times that by kt (n) and those by sigma (n, 3)
    m.def(
        "xc_thermal",
        [](const std::string& name, Rows rho, double kt, double threshold, nb::object sigma) {
            const std::size_t n = rho.shape(0);
            if (rho.shape(1) != 2) throw std::invalid_argument("rho is (n, 2)");
            const mdapy::dft::Functional functional = functional_of(name);
            DeviceArray<double> r, s(3 * n), f(n), v(2 * n), tf(n), vs(3 * n);
            r.upload(rho.data(), 2 * n);
            s.zero();
            vs.zero();
            if (!sigma.is_none()) {
                const Rows products = nb::cast<Rows>(sigma);
                if (products.shape(0) != n || products.shape(1) != 3) throw std::invalid_argument("sigma is (n, 3)");
                s.upload(products.data(), 3 * n);
            }
            mdapy::dft::evaluate_thermal(functional, n, r.data(), s.data(), kt, threshold, f.data(), v.data(),
                                         vs.data(), tf.data());
            double *fo = nullptr, *vo = nullptr, *to = nullptr, *so = nullptr;
            auto f_out = new_array<double>({n}, fo);
            auto v_out = new_array<double>({n, 2}, vo);
            auto t_out = new_array<double>({n}, to);
            auto s_out = new_array<double>({n, 3}, so);
            f.download(fo, n);
            v.download(vo, 2 * n);
            tf.download(to, n);
            vs.download(so, 3 * n);
            if (sigma.is_none()) return nb::make_tuple(f_out, v_out, t_out);
            return nb::make_tuple(f_out, v_out, t_out, s_out);
        },
        nb::arg("name"), nb::arg("rho"), nb::arg("kt"), nb::arg("threshold") = 1e-10,
        nb::arg("sigma").none() = nb::none());

    // the Hamiltonian of one k-point, for the tests: tables (list of (P, nq)
    // arrays), angular (list of lists), dij (list of (P, P)), the atoms by their
    // fractional positions (N, 3) and species (N,)
    nb::class_<mdapy::dft::Hamiltonian>(m, "Hamiltonian")
        .def("__init__",
             [](mdapy::dft::Hamiltonian* self, Matrix a, std::array<int, 3> grid, double cutoff,
                nb::list tables, nb::list angular, nb::list dij, double dq, Rows positions,
                Kinds species, bool gamma, const std::string& kernels, bool spinor, nb::object spin_orbit) {
                 new (self) mdapy::dft::Hamiltonian(lattice_of(a), grid_of(grid), cutoff,
                                                    species_of(tables, angular, dij, dq, nb::none(), spin_orbit),
                                                    atoms_of(positions, species), nullptr,
                                                    mdapy::dft::kernels_of(kernels));
                 self->set_gamma(gamma);
                 self->set_spinor(spinor);
             },
             nb::arg("a"), nb::arg("grid"), nb::arg("cutoff"), nb::arg("tables"), nb::arg("angular"), nb::arg("dij"),
             nb::arg("dq"), nb::arg("positions"), nb::arg("species"), nb::arg("gamma") = false,
             nb::arg("kernels") = "mdapy", nb::arg("spinor") = false, nb::arg("spin_orbit").none() = nb::none())
        .def_prop_ro("spinor", &mdapy::dft::Hamiltonian::spinor)
        .def_prop_ro("rows", &mdapy::dft::Hamiltonian::rows)
        // from the next set_k on
        .def("set_vector_potential", [](mdapy::dft::Hamiltonian& h, std::array<double, 3> v) {
            h.set_vector_potential(Vec3{v[0], v[1], v[2]});
        })
        // the four functions V, Bx, By, Bz of spinors, (4, n1, n2, n3)
        .def("set_spinor_potential", [](mdapy::dft::Hamiltonian& h, nb::ndarray<const double, nb::ndim<4>, nb::c_contig,
                                                                                nb::device::cpu> v) {
            if (v.shape(0) != 4) throw std::invalid_argument("V, Bx, By, Bz");
            DeviceArray<double> d;
            d.upload(v.data(), v.size());
            h.set_potential(d.data());
        })
        // sum_b w_b of the density of the bands (count, rows) on the grid: (n1,
        // n2, n3), of spinors (4, n1, n2, n3), n then mx, my, mz
        .def("density", [](mdapy::dft::Hamiltonian& h, Coefficients psi,
                           nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> w,
                           std::array<int, 3> grid) {
            const std::size_t points = static_cast<std::size_t>(grid[0]) * grid[1] * grid[2];
            const std::size_t parts = h.spinor() ? 4 : 1;
            if (psi.shape(1) != h.rows() || w.shape(0) != psi.shape(0))
                throw std::invalid_argument("psi is (bands, rows) and w (bands,)");
            DeviceArray<Complex> a;
            a.upload(as_device(psi.data()), psi.size());
            DeviceArray<double> rho(parts * points);
            rho.zero();
            h.add_density(a.data(), static_cast<int>(psi.shape(0)), w.data(), rho.data());
            std::vector<double> out(rho.size());
            rho.download(out.data(), out.size());
            return array_of(out, {parts, points});
        })
        .def_prop_ro("gamma", &mdapy::dft::Hamiltonian::gamma)
        .def("set_k", [](mdapy::dft::Hamiltonian& h, std::array<double, 3> k) {
            h.set_k(Vec3{k[0], k[1], k[2]});
        })
        // a spin spiral of wave vector q (fractions of the reciprocal vectors)
        // from the next set_k on; its mask of the rows (2 n), 1 within the
        // cutoff of their component
        .def("set_spiral", [](mdapy::dft::Hamiltonian& h, std::array<double, 3> q, bool centred) {
            h.set_spiral(Vec3{q[0], q[1], q[2]}, centred);
        }, nb::arg("q"), nb::arg("centred") = false)
        .def_prop_ro("spiral_mask", [](const mdapy::dft::Hamiltonian& h) {
            const std::size_t rows = h.spiral() ? h.rows() : 0;
            double* out = nullptr;
            auto result = new_array<double>({rows}, out);
            if (rows > 0) h.spiral_mask().download(out, rows);
            return nb::object(result.cast());
        })
        .def("set_potential", [](mdapy::dft::Hamiltonian& h, Grid3 v) {
            DeviceArray<double> d;
            d.upload(v.data(), v.size());
            h.set_potential(d.data());
        })
        .def("apply", [](mdapy::dft::Hamiltonian& h, Coefficients psi) {
            const int count = static_cast<int>(psi.shape(0));
            const std::size_t n = psi.shape(1);
            if (n != h.rows()) throw std::invalid_argument("psi is (bands, rows)");
            DeviceArray<Complex> a, b(static_cast<std::size_t>(count) * n);
            a.upload(as_device(psi.data()), psi.size());
            h.apply(a.data(), b.data(), count);
            std::complex<double>* out = nullptr;
            auto result = new_array<std::complex<double>>({static_cast<std::size_t>(count), n}, out);
            b.download(reinterpret_cast<Complex*>(out), b.size());
            return result;
        })
        // dH_k/dk_d of the bands (count, rows), d a Cartesian direction; with
        // an overlap dH_k/dk_d - e dS_k/dk_d, e (count) of the bands
        .def("apply_velocity", [](mdapy::dft::Hamiltonian& h, Coefficients psi, int d, nb::object energies) {
            const int count = static_cast<int>(psi.shape(0));
            const std::size_t n = psi.shape(1);
            if (n != h.rows()) throw std::invalid_argument("psi is (bands, rows)");
            DeviceArray<Complex> a, b(static_cast<std::size_t>(count) * n);
            a.upload(as_device(psi.data()), psi.size());
            const auto e = energies.is_none() ? std::vector<double>() : doubles_of(energies);
            if (!energies.is_none() && e.size() != psi.shape(0)) throw std::invalid_argument("one energy for each band");
            h.apply_velocity(a.data(), b.data(), count, d, e.empty() ? nullptr : e.data());
            std::complex<double>* out = nullptr;
            auto result = new_array<std::complex<double>>({static_cast<std::size_t>(count), n}, out);
            b.download(reinterpret_cast<Complex*>(out), b.size());
            return result;
        }, nb::arg("psi"), nb::arg("d"), nb::arg("energies") = nb::none())
        // (3, count, count) <psi_n|v_d|psi_m> of bands of energies e at the
        // k-point set (dft/response/velocity.h)
        .def("velocity_matrices", [](mdapy::dft::Hamiltonian& h, Coefficients psi, nb::object energies) {
            const std::size_t count = psi.shape(0);
            if (psi.shape(1) != h.rows()) throw std::invalid_argument("psi is (bands, rows)");
            const auto e = doubles_of(energies);
            if (e.size() != count) throw std::invalid_argument("one energy for each band");
            DeviceArray<Complex> a;
            a.upload(as_device(psi.data()), psi.size());
            mdapy::dft::Blas blas(h.kernels());
            const auto v = mdapy::dft::velocity_matrices(h, blas, a.data(), e.data(), static_cast<int>(count));
            std::complex<double>* out = nullptr;
            auto result = new_array<std::complex<double>>({3, count, count}, out);
            for (std::size_t i = 0; i < v.size(); ++i) out[i] = {v[i].x, v[i].y};
            return result;
        })
        .def("set_dipoles", [](mdapy::dft::Hamiltonian& h, nb::ndarray<const double, nb::c_contig, nb::device::cpu> d) {
            h.set_dipoles(std::vector<double>(d.data(), d.data() + d.size()));
        })
        .def_prop_ro("miller", [](const mdapy::dft::Hamiltonian& h) {
            const auto& sphere = h.sphere();
            std::int32_t* out = nullptr;
            auto result = new_array<std::int32_t>({sphere.size(), 3}, out);
            for (std::size_t g = 0; g < sphere.size(); ++g)
                for (int i = 0; i < 3; ++i) out[3 * g + i] = sphere.miller[g][static_cast<std::size_t>(i)];
            return nb::object(result.cast());
        })
        .def_prop_ro("beta", [](const mdapy::dft::Hamiltonian& h) {
            std::complex<double>* out = nullptr;
            auto result = new_array<std::complex<double>>(
                {static_cast<std::size_t>(h.projectors()), h.plane_waves()}, out);
            h.beta().download(reinterpret_cast<Complex*>(out),
                              static_cast<std::size_t>(h.projectors()) * h.plane_waves());
            return nb::object(result.cast());
        })
        .def("set_strengths", [](mdapy::dft::Hamiltonian& h, nb::ndarray<const double, nb::c_contig, nb::device::cpu> d) {
            h.set_strengths(std::vector<double>(d.data(), d.data() + d.size()));
        })
        .def("set_overlaps", [](mdapy::dft::Hamiltonian& h, nb::ndarray<const double, nb::c_contig, nb::device::cpu> q) {
            h.set_overlaps(std::vector<double>(q.data(), q.data() + q.size()));
        })
        .def("apply_overlap", [](mdapy::dft::Hamiltonian& h, Coefficients psi) {
            const int count = static_cast<int>(psi.shape(0));
            const std::size_t n = psi.shape(1);
            if (n != h.rows()) throw std::invalid_argument("psi is (bands, rows)");
            DeviceArray<Complex> a, b(static_cast<std::size_t>(count) * n);
            a.upload(as_device(psi.data()), psi.size());
            h.apply_overlap(a.data(), b.data(), count);
            std::complex<double>* out = nullptr;
            auto result = new_array<std::complex<double>>({static_cast<std::size_t>(count), n}, out);
            b.download(reinterpret_cast<Complex*>(out), b.size());
            return nb::object(result.cast());
        })
        .def("becsum", [](mdapy::dft::Hamiltonian& h, Coefficients psi,
                          nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> w, std::size_t size) {
            DeviceArray<Complex> a;
            a.upload(as_device(psi.data()), psi.size());
            std::vector<double> out(size, 0.0);
            h.add_becsum(a.data(), static_cast<int>(psi.shape(0)), w.data(), out);
            return array_of(out, {size});
        })
        .def_prop_ro("projectors", &mdapy::dft::Hamiltonian::projectors)
        .def_prop_ro("diagonal", [](const mdapy::dft::Hamiltonian& h) {
            DeviceArray<double> d(h.rows());
            h.diagonal(d.data());
            double* out = nullptr;
            auto result = new_array<double>({h.rows()}, out);
            d.download(out, d.size());
            return nb::object(result.cast());
        });

    // the Hartree and exchange-correlation potentials of densities rho (spins,
    // n1, n2, n3), with a core charge (n1, n2, n3) or None: V_H + V_xc of each
    // spin and the energies (E_H, E_xc, sum of int V rho)
    m.def(
        "potentials",
        [](Matrix a, double cutoff, const std::string& name, Spins rho, nb::object core,
           double threshold, const std::string& kernels) {
            const Int3 g{static_cast<int>(rho.shape(1)), static_cast<int>(rho.shape(2)),
                         static_cast<int>(rho.shape(3))};
            const int spins = static_cast<int>(rho.shape(0));
            mdapy::dft::Potentials pot(lattice_of(a), g, cutoff, functional_of(name), spins, threshold, nullptr,
                                       mdapy::dft::kernels_of(kernels));
            if (!core.is_none()) pot.set_core(nb::cast<Grid3>(core).data());
            DeviceArray<double> r, hxc(rho.size());
            r.upload(rho.data(), rho.size());
            const auto e = pot.compute(r.data(), hxc.data());
            double* out = nullptr;
            auto result = new_array<double>({static_cast<std::size_t>(spins), static_cast<std::size_t>(g[0]),
                                             static_cast<std::size_t>(g[1]), static_cast<std::size_t>(g[2])},
                                            out);
            hxc.download(out, hxc.size());
            return nb::make_tuple(result, nb::make_tuple(e.hartree, e.xc, e.hxc_density));
        },
        nb::arg("a"), nb::arg("cutoff"), nb::arg("functional"), nb::arg("rho"),
        nb::arg("core") = nb::none(), nb::arg("threshold") = 1e-10, nb::arg("kernels") = "mdapy");

    // the same of a noncollinear density rho (4, n1, n2, n3), (n, mx, my,
    // mz), Potentials::compute_noncollinear with the axis (3 values or None)
    // and terms: (V, Bx, By, Bz), the energies and the part of GGA in dE_xc /
    // d epsilon (xx yy zz yz xz xy)
    m.def(
        "potentials_noncollinear",
        [](Matrix a, double cutoff, const std::string& name, Spins rho, nb::object core, nb::object axis, int terms,
           double threshold) {
            if (rho.shape(0) != 4) throw std::invalid_argument("rho is (4, n1, n2, n3)");
            const Int3 g{static_cast<int>(rho.shape(1)), static_cast<int>(rho.shape(2)),
                         static_cast<int>(rho.shape(3))};
            mdapy::dft::Potentials pot(lattice_of(a), g, cutoff, functional_of(name), 2, threshold, nullptr,
                                       mdapy::dft::Kernels::Mdapy);
            if (!core.is_none()) pot.set_core(nb::cast<Grid3>(core).data());
            std::array<double, 3> u{};
            if (!axis.is_none()) u = nb::cast<std::array<double, 3>>(axis);
            DeviceArray<double> r, hxc(rho.size());
            r.upload(rho.data(), rho.size());
            const auto e = pot.compute_noncollinear(r.data(), hxc.data(), axis.is_none() ? nullptr : u.data(), terms);
            double* out = nullptr;
            auto result = new_array<double>(
                {4, static_cast<std::size_t>(g[0]), static_cast<std::size_t>(g[1]), static_cast<std::size_t>(g[2])},
                out);
            hxc.download(out, hxc.size());
            const auto strain = pot.gga_strain();
            return nb::make_tuple(result, nb::make_tuple(e.hartree, e.xc, e.hxc_density),
                                  std::vector<double>(strain.begin(), strain.end()));
        },
        nb::arg("a"), nb::arg("cutoff"), nb::arg("functional"), nb::arg("rho"), nb::arg("core") = nb::none(),
        nb::arg("axis") = nb::none(), nb::arg("terms") = -1, nb::arg("threshold") = 1e-10);

    // the pairs of directions of the multi-collinear average of an order,
    // (pairs, 4) rows (ex, ey, ez, w)
    m.def("multicollinear_directions", [](int order) {
        const std::vector<double> d = mdapy::dft::multicollinear_directions(order);
        return array_of(d, {d.size() / 4, 4});
    });

    // the multi-collinear GGA at points (evaluate_noncollinear_gga): rho (4,
    // n) of (n, mx, my, mz), the core (n) or None, the gradients of N (3, n)
    // and of m (9, n, d_j m_k at 3 k + j), the directions of that order: the
    // energy per volume (n), dE/dn (n), dE/dm (3, n), dE/d grad N (3, n) and
    // dE/d grad m (9, n)
    m.def(
        "noncollinear_gga",
        [](const std::string& name, Rows rho, nb::object core, Rows grad_n, Rows grad_m, int order,
           double threshold) {
            const std::size_t n = rho.shape(1);
            if (rho.shape(0) != 4 || grad_n.shape(0) != 3 || grad_n.shape(1) != n || grad_m.shape(0) != 9 ||
                grad_m.shape(1) != n)
                throw std::invalid_argument("rho is (4, n), grad_n (3, n) and grad_m (9, n)");
            const std::vector<double> directions = mdapy::dft::multicollinear_directions(order);
            DeviceArray<double> r, c, gn, gm, d, out(17 * n);
            r.upload(rho.data(), 4 * n);
            gn.upload(grad_n.data(), 3 * n);
            gm.upload(grad_m.data(), 9 * n);
            d.upload(directions.data(), directions.size());
            if (!core.is_none()) {
                const auto values = nb::cast<nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(core);
                if (values.shape(0) != n) throw std::invalid_argument("the core is (n)");
                c.upload(values.data(), n);
            }
            double* o = out.data();
            mdapy::dft::evaluate_noncollinear_gga(functional_of(name), n, r.data(), core.is_none() ? nullptr : c.data(),
                                                  gn.data(), gm.data(), d.data(),
                                                  static_cast<int>(directions.size() / 4), threshold, o, o + n,
                                                  o + 2 * n, o + 5 * n, o + 8 * n);
            std::vector<double> host(17 * n);
            out.download(host.data(), host.size());
            auto part = [&](std::size_t offset, std::size_t rows) {
                const std::vector<double> values(host.begin() + static_cast<std::ptrdiff_t>(offset * n),
                                                 host.begin() + static_cast<std::ptrdiff_t>((offset + rows) * n));
                return rows == 1 ? array_of(values, {n}) : array_of(values, {rows, n});
            };
            return nb::make_tuple(part(0, 1), part(1, 1), part(2, 3), part(5, 3), part(8, 9));
        },
        nb::arg("functional"), nb::arg("rho"), nb::arg("core").none(), nb::arg("grad_n"), nb::arg("grad_m"),
        nb::arg("order") = mdapy::dft::kMulticollinearOrder, nb::arg("threshold") = 1e-10);

    // the change of V_H + V_xc of each spin by a change drho (spins, n1, n2,
    // n3) of the densities rho, Potentials::respond
    m.def(
        "potential_response",
        [](Matrix a, double cutoff, const std::string& name, Spins rho, Spins drho, nb::object core,
           double threshold) {
            const Int3 g{static_cast<int>(rho.shape(1)), static_cast<int>(rho.shape(2)),
                         static_cast<int>(rho.shape(3))};
            const int spins = static_cast<int>(rho.shape(0));
            if (drho.size() != rho.size()) throw std::invalid_argument("drho is shaped as rho");
            mdapy::dft::Potentials pot(lattice_of(a), g, cutoff, functional_of(name), spins, threshold, nullptr,
                                       mdapy::dft::Kernels::Mdapy);
            if (!core.is_none()) pot.set_core(nb::cast<Grid3>(core).data());
            DeviceArray<double> r, d, out(rho.size());
            r.upload(rho.data(), rho.size());
            d.upload(drho.data(), drho.size());
            pot.respond(r.data(), d.data(), out.data());
            double* host = nullptr;
            auto result = new_array<double>({static_cast<std::size_t>(spins), static_cast<std::size_t>(g[0]),
                                             static_cast<std::size_t>(g[1]), static_cast<std::size_t>(g[2])},
                                            host);
            out.download(host, out.size());
            return result;
        },
        nb::arg("a"), nb::arg("cutoff"), nb::arg("functional"), nb::arg("rho"), nb::arg("drho"),
        nb::arg("core") = nb::none(), nb::arg("threshold") = 1e-10);

    // the change of V_H + V_xc by a change of wave vector q (fractions of the
    // reciprocal vectors), exp(iq.r) times the periodic drho (n1, n2, n3)
    // complex, of the density rho (n1, n2, n3) without spin, with the change
    // dcore of the core charge or None: the whole change and that of exchange
    // and correlation alone, Potentials::respond_q
    m.def(
        "potential_response_q",
        [](Matrix a, double cutoff, const std::string& name, Grid3 rho, std::array<double, 3> q,
           nb::ndarray<const std::complex<double>, nb::ndim<3>, nb::c_contig, nb::device::cpu> drho, nb::object core,
           nb::object dcore, double threshold) {
            const Int3 g{static_cast<int>(rho.shape(0)), static_cast<int>(rho.shape(1)),
                         static_cast<int>(rho.shape(2))};
            if (drho.size() != rho.size()) throw std::invalid_argument("drho is shaped as rho");
            const mdapy::dft::Lattice lattice = lattice_of(a);
            mdapy::dft::Potentials pot(lattice, g, cutoff, functional_of(name), 1, threshold, nullptr,
                                       mdapy::dft::Kernels::Mdapy);
            if (!core.is_none()) pot.set_core(nb::cast<Grid3>(core).data());
            DeviceArray<double> r;
            DeviceArray<Complex> d, c, out(rho.size()), xc(rho.size());
            r.upload(rho.data(), rho.size());
            d.upload(as_device(drho.data()), drho.size());
            if (!dcore.is_none()) {
                const auto given =
                    nb::cast<nb::ndarray<const std::complex<double>, nb::ndim<3>, nb::c_contig, nb::device::cpu>>(dcore);
                if (given.size() != rho.size()) throw std::invalid_argument("dcore is shaped as rho");
                c.upload(as_device(given.data()), given.size());
            }
            pot.respond_q(r.data(), lattice.cartesian(q, Int3{0, 0, 0}), d.data(), dcore.is_none() ? nullptr : c.data(),
                          out.data(), xc.data());
            const std::initializer_list<std::size_t> dims = {static_cast<std::size_t>(g[0]),
                                                             static_cast<std::size_t>(g[1]),
                                                             static_cast<std::size_t>(g[2])};
            std::complex<double>* host = nullptr;
            auto whole = new_array<std::complex<double>>(dims, host);
            out.download(reinterpret_cast<Complex*>(host), out.size());
            auto part = new_array<std::complex<double>>(dims, host);
            xc.download(reinterpret_cast<Complex*>(host), xc.size());
            return nb::make_tuple(whole, part);
        },
        nb::arg("a"), nb::arg("cutoff"), nb::arg("functional"), nb::arg("rho"), nb::arg("q"), nb::arg("drho"),
        nb::arg("core") = nb::none(), nb::arg("dcore") = nb::none(), nb::arg("threshold") = 1e-10);

    // the same of the densities rho (2, n1, n2, n3) of two spins: drho (2, n1,
    // n2, n3) complex the change of each, half of dcore with each; the whole
    // change of the potential of each spin and that of exchange and
    // correlation alone, each (2, n1, n2, n3)
    m.def(
        "potential_response_q_spins",
        [](Matrix a, double cutoff, const std::string& name, Spins rho, std::array<double, 3> q,
           nb::ndarray<const std::complex<double>, nb::ndim<4>, nb::c_contig, nb::device::cpu> drho, nb::object core,
           nb::object dcore, double threshold) {
            const Int3 g{static_cast<int>(rho.shape(1)), static_cast<int>(rho.shape(2)),
                         static_cast<int>(rho.shape(3))};
            if (rho.shape(0) != 2 || drho.size() != rho.size())
                throw std::invalid_argument("rho of two spins, and drho shaped as rho");
            const std::size_t points = rho.size() / 2;
            const mdapy::dft::Lattice lattice = lattice_of(a);
            mdapy::dft::Potentials pot(lattice, g, cutoff, functional_of(name), 2, threshold, nullptr,
                                       mdapy::dft::Kernels::Mdapy);
            if (!core.is_none()) pot.set_core(nb::cast<Grid3>(core).data());
            DeviceArray<double> r;
            DeviceArray<Complex> d, c, out(rho.size()), xc(rho.size());
            r.upload(rho.data(), rho.size());
            d.upload(as_device(drho.data()), drho.size());
            if (!dcore.is_none()) {
                const auto given =
                    nb::cast<nb::ndarray<const std::complex<double>, nb::ndim<3>, nb::c_contig, nb::device::cpu>>(dcore);
                if (given.size() != points) throw std::invalid_argument("dcore is shaped as the grid");
                c.upload(as_device(given.data()), given.size());
            }
            pot.respond_q(r.data(), lattice.cartesian(q, Int3{0, 0, 0}), d.data(), dcore.is_none() ? nullptr : c.data(),
                          out.data(), xc.data());
            const std::initializer_list<std::size_t> dims = {2, static_cast<std::size_t>(g[0]),
                                                             static_cast<std::size_t>(g[1]),
                                                             static_cast<std::size_t>(g[2])};
            std::complex<double>* host = nullptr;
            auto whole = new_array<std::complex<double>>(dims, host);
            out.download(reinterpret_cast<Complex*>(host), out.size());
            auto part = new_array<std::complex<double>>(dims, host);
            xc.download(reinterpret_cast<Complex*>(host), xc.size());
            return nb::make_tuple(whole, part);
        },
        nb::arg("a"), nb::arg("cutoff"), nb::arg("functional"), nb::arg("rho"), nb::arg("q"), nb::arg("drho"),
        nb::arg("core") = nb::none(), nb::arg("dcore") = nb::none(), nb::arg("threshold") = 1e-10);

    // the kernel of exchange and correlation between the components (n, 3) of
    // a wave vector q, mdapy::dft::exchange_correlation_kernel, of the
    // densities rho (spins, n1, n2, n3): (spins n, spins n) by columns, element
    // (j, i) is the change of i by j
    m.def(
        "exchange_correlation_kernel",
        [](Matrix a, double cutoff, const std::string& name, Spins rho, nb::object core, std::array<double, 3> q,
           Integers3 components, double threshold, const std::string& kernels) {
            const Int3 g{static_cast<int>(rho.shape(1)), static_cast<int>(rho.shape(2)),
                         static_cast<int>(rho.shape(3))};
            const int spins = static_cast<int>(rho.shape(0));
            const mdapy::dft::Lattice lattice = lattice_of(a);
            mdapy::dft::Potentials pot(lattice, g, cutoff, functional_of(name), spins, threshold, nullptr,
                                       mdapy::dft::kernels_of(kernels));
            if (!core.is_none()) pot.set_core(nb::cast<Grid3>(core).data());
            DeviceArray<double> r;
            r.upload(rho.data(), rho.size());
            const auto waves = triples_of(components);
            const auto k = mdapy::dft::exchange_correlation_kernel(
                pot, r.data(), spins, lattice.cartesian(q, Int3{0, 0, 0}), waves);
            const std::size_t n = static_cast<std::size_t>(spins) * waves.size();
            std::complex<double>* out = nullptr;
            auto result = new_array<std::complex<double>>({n, n}, out);
            std::copy_n(reinterpret_cast<const std::complex<double>*>(k.data()), k.size(), out);
            return result;
        },
        nb::arg("a"), nb::arg("cutoff"), nb::arg("functional"), nb::arg("rho"), nb::arg("core").none(), nb::arg("q"),
        nb::arg("components"), nb::arg("threshold") = 1e-10, nb::arg("kernels") = "mdapy");

    // the lowest eigenpairs of a Hamiltonian by block Davidson from the guess
    // psi (bands, rows: 2 n of spinors): eigenvalues, eigenvectors (bands, rows),
    // iterations, converged bands and the largest residual norm; with single,
    // by the solver of single precision; buffer, the highest bands it may
    // leave open (Davidson::solve)
    m.def(
        "davidson",
        [](mdapy::dft::Hamiltonian& h, Coefficients psi, double tolerance, int tight, double loose_tolerance,
           int max_iterations, int largest_basis, bool single, int buffer) {
            const int count = static_cast<int>(psi.shape(0));
            const std::size_t n = psi.shape(1);
            if (n != h.rows()) throw std::invalid_argument("psi is (bands, rows)");
            DeviceArray<Complex> a;
            a.upload(as_device(psi.data()), psi.size());
            std::vector<double> e;
            mdapy::dft::DavidsonResult r;
            const int basis = largest_basis > 0 ? largest_basis : 4 * count;
            if (single) {
                std::vector<double> tolerances(static_cast<std::size_t>(std::max(count, 0)));
                for (int b = 0; b < count; ++b)
                    tolerances[static_cast<std::size_t>(b)] = b < tight || tight < 0 ? tolerance : loose_tolerance;
                mdapy::dft::DavidsonSingle solver(h.kernels());
                r = solver.solve(h, a.data(), count, e, tolerances, max_iterations, basis);
            } else if (buffer > 0) {
                std::vector<double> tolerances(static_cast<std::size_t>(std::max(count, 0)));
                for (int b = 0; b < count; ++b)
                    tolerances[static_cast<std::size_t>(b)] = b < tight || tight < 0 ? tolerance : loose_tolerance;
                mdapy::dft::Davidson solver(h.kernels());
                r = solver.solve(h, a.data(), count, e, tolerances, max_iterations, basis, buffer);
            } else {
                mdapy::dft::Davidson solver(h.kernels());
                r = solver.solve(h, a.data(), count, e, tolerance, tight < 0 ? count : tight, loose_tolerance,
                                 max_iterations, basis);
            }
            double* values = nullptr;
            auto eigenvalues = new_array<double>({static_cast<std::size_t>(count)}, values);
            std::copy(e.begin(), e.end(), values);
            std::complex<double>* out = nullptr;
            auto vectors = new_array<std::complex<double>>({static_cast<std::size_t>(count), n}, out);
            a.download(reinterpret_cast<Complex*>(out), psi.size());
            return nb::make_tuple(eigenvalues, vectors, r.iterations, r.converged, r.residual);
        },
        nb::arg("h"), nb::arg("psi"), nb::arg("tolerance") = 1e-8, nb::arg("tight") = -1,
        nb::arg("loose_tolerance") = 1e-4, nb::arg("max_iterations") = 100, nb::arg("largest_basis") = 0,
        nb::arg("single") = false, nb::arg("buffer") = 0);

    // the occupations of eigenvalues (k-points, bands): f, the Fermi level,
    // -TS and the lowest empty level
    m.def(
        "occupy",
        [](Rows eigenvalues, nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> weights,
           double electrons, double f_max, const std::string& smearing, double sigma) {
            const std::size_t nk = eigenvalues.shape(0), nb_ = eigenvalues.shape(1);
            if (weights.shape(0) != nk) throw std::invalid_argument("a weight for every k-point");
            const auto occ = mdapy::dft::occupy(
                std::vector<double>(eigenvalues.data(), eigenvalues.data() + eigenvalues.size()),
                std::vector<double>(weights.data(), weights.data() + nk), static_cast<int>(nb_), electrons, f_max,
                mdapy::dft::smearing_of(smearing), sigma);
            return nb::make_tuple(array_of(occ.f, {nk, nb_}), occ.fermi, occ.entropy, occ.lowest_empty);
        },
        nb::arg("eigenvalues"), nb::arg("weights"), nb::arg("electrons"), nb::arg("f_max") = 2.0,
        nb::arg("smearing") = "gaussian", nb::arg("sigma") = 0.0);
    // those of collinear spins of a fixed total moment, eigenvalues (2 k-points,
    // bands), up then down: f, the Fermi level, -TS, the lowest empty level
    // and the levels of spin up and down
    m.def(
        "occupy_fixed_moment",
        [](Rows eigenvalues, nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> weights,
           double electrons, double moment, const std::string& smearing, double sigma) {
            const std::size_t rows = eigenvalues.shape(0), nb_ = eigenvalues.shape(1);
            if (weights.shape(0) != rows) throw std::invalid_argument("a weight for every k-point");
            const auto occ = mdapy::dft::occupy_fixed_moment(
                std::vector<double>(eigenvalues.data(), eigenvalues.data() + eigenvalues.size()),
                std::vector<double>(weights.data(), weights.data() + rows), static_cast<int>(nb_), electrons, moment,
                mdapy::dft::smearing_of(smearing), sigma);
            return nb::make_tuple(array_of(occ.f, {rows, nb_}), occ.fermi, occ.entropy, occ.lowest_empty,
                                  array_of(std::vector<double>(occ.levels.begin(), occ.levels.end()), {2}));
        },
        nb::arg("eigenvalues"), nb::arg("weights"), nb::arg("electrons"), nb::arg("moment"),
        nb::arg("smearing") = "gaussian", nb::arg("sigma") = 0.0);
    // those of an excited state, eigenvalues (2, bands) and its orbitals (spin,
    // name, occupation, band); and the band of each orbital of the largest
    // weights (orbitals, bands), with its weight
    m.def(
        "occupy_followed",
        [](Rows eigenvalues, double electrons, double moment, nb::list orbitals) {
            const auto occ = mdapy::dft::occupy_followed(
                std::vector<double>(eigenvalues.data(), eigenvalues.data() + eigenvalues.size()),
                static_cast<int>(eigenvalues.shape(1)), electrons, moment, followed_of(orbitals));
            return nb::make_tuple(array_of(occ.f, {eigenvalues.shape(0), eigenvalues.shape(1)}), occ.fermi,
                                  occ.lowest_empty,
                                  array_of(std::vector<double>(occ.levels.begin(), occ.levels.end()), {2}));
        },
        nb::arg("eigenvalues"), nb::arg("electrons"), nb::arg("moment"), nb::arg("orbitals"));
    m.def(
        "assign_followed",
        [](nb::list orbitals, Rows weights) {
            std::vector<double> overlaps;
            const auto bands = mdapy::dft::assign_followed(
                followed_of(orbitals), std::vector<double>(weights.data(), weights.data() + weights.size()),
                static_cast<int>(weights.shape(1)), overlaps);
            return nb::make_tuple(bands, overlaps);
        },
        nb::arg("orbitals"), nb::arg("weights"));
    // of one spin, energies (bands), products (bands, orbitals), its orbitals and
    // its electrons: the energies and products of the bands turned, for each level
    // (first, turn), the bands by rows, and 1 of the orbitals in one
    m.def(
        "turn_partners",
        [](std::vector<double> energies, std::vector<std::complex<double>> products,
           nb::list orbitals, int electrons) {
            std::vector<char> in_level;
            nb::list levels;
            for (const auto& l : mdapy::dft::turn_partners(energies, products, followed_of(orbitals), electrons, in_level))
                levels.append(nb::make_tuple(l.first, l.turn));
            return nb::make_tuple(energies, products, levels, std::vector<int>(in_level.begin(), in_level.end()));
        },
        nb::arg("energies"), nb::arg("products"), nb::arg("orbitals"), nb::arg("electrons"));
    m.def("smeared_delta", [](const std::string& smearing, double u) {
        return mdapy::dft::smeared_delta(mdapy::dft::smearing_of(smearing), u);
    });
    m.def("smeared", [](const std::string& smearing, double u) {
        const auto s = mdapy::dft::smearing_of(smearing);
        return nb::make_tuple(mdapy::dft::smeared_occupation(s, u), mdapy::dft::smeared_entropy(s, u));
    });
    // of changes (K, N) of a density, one an exact exchange, what may remain
    // after each (its square, the residual that of the change itself); whole
    // (K,): the exchange before it was whole
    m.def("operator_changes", [](Rows changes, const std::vector<bool>& whole) {
        const std::size_t count = changes.shape(0), size = changes.shape(1);
        if (whole.size() != count) throw std::invalid_argument("whole or not, of each change");
        mdapy::dft::OperatorChanges rule;
        std::vector<double> out(count);
        for (std::size_t k = 0; k < count; ++k) {
            const double* now = changes.data() + k * size;
            mdapy::dft::OperatorChanges::Pair pair{0.0, 0.0, 0.0};
            for (std::size_t i = 0; i < size; ++i) pair.now += now[i] * now[i];
            if (k > 0)
                for (std::size_t i = 0; i < size; ++i) {
                    const double before = now[i - size], apart = now[i] - before;
                    pair.before += before * before;
                    pair.apart += apart * apart;
                }
            out[k] = rule.remaining(pair.now, k > 0 && whole[k] ? &pair : nullptr);
        }
        return out;
    }, nb::arg("changes"), nb::arg("whole"));

    // the self-consistent field: the cell, the grid and the cutoffs (hartree),
    // the projectors of the species, the atoms, the k-points (K, 3) and
    // weights, the form factors (species, n) of V_loc and rho_core (or None) on
    // the sphere of the density, the first density on the grid, the Ewald
    // energy, and the options; a dict of the results
    m.def(
        "scf",
        [](Matrix a, std::array<int, 3> grid, double cutoff, double density_cutoff, nb::list tables,
           nb::list angular, nb::list dij, double dq, Rows positions, Kinds species, Rows kpoints,
           nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> weights, Rows local,
           nb::object core, nb::object local_slopes, nb::object core_slopes, nb::object atom_factors,
           nb::object atom_slopes,
           nb::ndarray<const double, nb::c_contig, nb::device::cpu> density, double ewald,
           int spins, int bands, double electrons, const std::string& functional, const std::string& smearing,
           double sigma, double beta, double kerker, double minimum, double magnetic_beta, int history,
           double metric_weight, double energy_tolerance, double density_tolerance, int max_iterations,
           int davidson_iterations, int davidson_basis, unsigned long long seed, nb::object basis,
           nb::object state, double magnetic_kerker, nb::object augmentation, nb::object smooth_grid,
           nb::object onecenter, nb::object becsum, nb::object paw, nb::object orbitals, nb::object symmetry,
           bool gamma, nb::object pools, nb::object hubbard, int kpoint_threads, double first_tolerance,
           double conditioning, bool output_energies, bool adaptive_damping, int first_held, bool ldos, bool mixed_precision,
           const std::string& kernels, nb::object on_step, double hold, int hold_steps, int dipole_axis,
           double dipole_start, double dipole_width, double dipole_ions, nb::object constraint,
           nb::object spin_axis, nb::object band_axis, nb::object atom_axes, nb::object group, nb::object start_tau,
           bool kinetic, nb::object exchange_occupations, bool exchange_each_step, bool exchange_single, bool dielectric,
           double dielectric_tolerance, nb::object spin_orbit, bool magnetization, nb::object exchange_mesh,
           nb::object phonon, bool bands_on_host, nb::object spiral, bool spiral_centred, bool spiral_flat,
           nb::object spin_couplings,
           nb::object total_magnetization, nb::object followed, bool follow, nb::object core_tau,
           nb::object core_tau_slopes, nb::object held_exchange, bool velocities, nb::object window) {
            mdapy::dft::ScfInput in;
            // of a hybrid on irreducible k-points: the whole mesh
            const auto read_mesh = [](nb::object given, mdapy::dft::ScfInput::ExchangeMesh& whole) {
                if (given.is_none()) return;
                nb::dict d = nb::cast<nb::dict>(given);
                auto q = nb::cast<Rows>(d["kpoints"]);
                auto owner = nb::cast<nb::ndarray<const int, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(d["owner"]);
                auto sign = nb::cast<nb::ndarray<const int, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(d["sign"]);
                auto rotation = nb::cast<nb::ndarray<const int, nb::ndim<2>, nb::c_contig, nb::device::cpu>>(d["rotation"]);
                auto translation = nb::cast<Rows>(d["translation"]);
                auto shift = nb::cast<nb::ndarray<const int, nb::ndim<2>, nb::c_contig, nb::device::cpu>>(d["shift"]);
                const std::size_t count = q.shape(0);
                if (q.shape(1) != 3 || owner.shape(0) != count || sign.shape(0) != count || rotation.shape(0) != count ||
                    rotation.shape(1) != 9 || translation.shape(0) != count || translation.shape(1) != 3 ||
                    shift.shape(0) != count || shift.shape(1) != 3)
                    throw std::invalid_argument("the whole mesh of the exchange: kpoints, owner, sign, rotation, "
                                                "translation and shift of each wave vector");
                for (std::size_t i = 0; i < count; ++i) {
                    whole.kpoints.push_back(Vec3{q.data()[3 * i], q.data()[3 * i + 1], q.data()[3 * i + 2]});
                    whole.owner.push_back(owner.data()[i]);
                    whole.sign.push_back(sign.data()[i]);
                    std::array<int, 9> r{};
                    for (std::size_t j = 0; j < 9; ++j) r[j] = rotation.data()[9 * i + j];
                    whole.rotation.push_back(r);
                    whole.translation.push_back(
                        Vec3{translation.data()[3 * i], translation.data()[3 * i + 1], translation.data()[3 * i + 2]});
                    whole.shift.push_back(Int3{shift.data()[3 * i], shift.data()[3 * i + 1], shift.data()[3 * i + 2]});
                }
            };
            read_mesh(exchange_mesh, in.exchange_mesh);
            if (!held_exchange.is_none()) {
                // of a hybrid, the bands whose exchange stays as it is: kpoints
                // (K, 3), weights (K,), mesh as exchange_mesh, and for (s, k) at
                // s nk + k the occupations (bands,) and the Miller indices (n, 3)
                // with the coefficients (bands, n), of spinors (bands, 2 n)
                nb::dict d = nb::cast<nb::dict>(held_exchange);
                auto& to = in.held_exchange;
                auto k = nb::cast<Rows>(d["kpoints"]);
                auto w = nb::cast<nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(d["weights"]);
                if (k.shape(1) != 3 || w.shape(0) != k.shape(0)) throw std::invalid_argument("k-points and a weight of each");
                for (std::size_t i = 0; i < k.shape(0); ++i)
                    to.kpoints.push_back(Vec3{k.data()[3 * i], k.data()[3 * i + 1], k.data()[3 * i + 2]});
                to.weights.assign(w.data(), w.data() + w.size());
                read_mesh(d["mesh"], to.mesh);
                for (nb::handle f : nb::cast<nb::list>(d["occupations"])) {
                    const auto filled = nb::cast<nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(f);
                    to.occupations.emplace_back(filled.data(), filled.data() + filled.size());
                }
                for (nb::handle pair : nb::cast<nb::list>(d["bands"])) {
                    nb::tuple t = nb::cast<nb::tuple>(pair);
                    const auto waves = nb::cast<nb::ndarray<const int, nb::ndim<2>, nb::c_contig, nb::device::cpu>>(t[0]);
                    const auto c =
                        nb::cast<nb::ndarray<const std::complex<double>, nb::ndim<2>, nb::c_contig, nb::device::cpu>>(t[1]);
                    if (waves.shape(1) != 3) throw std::invalid_argument("the Miller indices of the plane waves (n, 3)");
                    std::vector<Int3> miller(waves.shape(0));
                    for (std::size_t g = 0; g < miller.size(); ++g)
                        miller[g] = Int3{waves.data()[3 * g], waves.data()[3 * g + 1], waves.data()[3 * g + 2]};
                    to.millers.push_back(std::move(miller));
                    const auto* first = reinterpret_cast<const Complex*>(c.data());
                    to.bands.emplace_back(first, first + c.size());
                }
            }
            if (!exchange_occupations.is_none()) {  // of a hybrid, (sets, k-points, bands)
                const auto f = nb::cast<nb::ndarray<const double, nb::c_contig, nb::device::cpu>>(exchange_occupations);
                in.exchange_occupations.assign(f.data(), f.data() + f.size());
            }
            if (!start_tau.is_none()) {  // of a meta-GGA, (spins, n1, n2, n3) or (n1, n2, n3)
                const auto tau = nb::cast<nb::ndarray<const double, nb::c_contig, nb::device::cpu>>(start_tau);
                in.start_tau.assign(tau.data(), tau.data() + tau.size());
            }
            if (!spin_axis.is_none()) {
                // noncollinear: the axis of the smooth signed size of m in GGA
                // with spin-orbit coupling
                in.spin_axis = nb::cast<std::array<double, 3>>(spin_axis);
            }
            if (!band_axis.is_none()) in.band_axis = nb::cast<std::array<double, 3>>(band_axis);
            if (!atom_axes.is_none()) in.atom_axes = nb::cast<std::vector<std::array<double, 3>>>(atom_axes);
            if (!group.is_none()) take_group(in, group);
            if (!constraint.is_none()) {
                // (offsets, points, weights, targets, multipliers, strength)
                auto c = nb::cast<nb::tuple>(constraint);
                if (c.size() != 6) throw std::invalid_argument("the constraint is six things");
                in.sphere_offsets = nb::cast<std::vector<std::int64_t>>(c[0]);
                in.sphere_points = nb::cast<std::vector<std::int64_t>>(c[1]);
                in.sphere_weights = nb::cast<std::vector<double>>(c[2]);
                in.constraint_targets = nb::cast<std::vector<double>>(c[3]);
                in.constraint_multipliers = nb::cast<std::vector<double>>(c[4]);
                in.constraint_strength = nb::cast<double>(c[5]);
            }
            in.dipole_axis = dipole_axis;
            in.dipole_start = dipole_start;
            in.dipole_width = dipole_width;
            in.dipole_ions = dipole_ions;
            in.gamma = gamma;
            in.kernels = mdapy::dft::kernels_of(kernels);
            if (!pools.is_none()) {
                // (rank, ranks, allreduce): allreduce(x) returns the sum over
                // the pools of the 1-D float64 array x, run with the GIL; its
                // errors come back as errors of the run
                nb::tuple t = nb::cast<nb::tuple>(pools);
                in.rank = nb::cast<int>(t[0]);
                in.ranks = nb::cast<int>(t[1]);
                nb::object f = t[2];
                in.allreduce = [f](double* x, std::size_t count) {
                    nb::gil_scoped_acquire gil;
                    try {
                        std::vector<double> part(x, x + count);
                        nb::object total = f(array_of(part, {count}));
                        auto values = nb::cast<nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(total);
                        if (values.shape(0) != count) throw std::invalid_argument("the sum over the pools has another size");
                        std::copy(values.data(), values.data() + count, x);
                    } catch (nb::python_error& error) {
                        throw std::runtime_error(std::string("the sum over the pools: ") + error.what());
                    }
                };
            }
            in.lattice = lattice_of(a);
            if (!basis.is_none()) {
                in.has_basis = true;
                in.basis = lattice_of(nb::cast<Matrix>(basis));
            }
            in.grid = grid_of(grid);
            in.cutoff = cutoff;
            in.density_cutoff = density_cutoff;
            in.species = species_of(tables, angular, dij, dq, orbitals, spin_orbit);
            in.atoms = atoms_of(positions, species);
            if (kpoints.shape(1) != 3 || weights.shape(0) != kpoints.shape(0))
                throw std::invalid_argument("k-points (K, 3) and weights (K,)");
            for (std::size_t k = 0; k < kpoints.shape(0); ++k) {
                in.kpoints.push_back(
                    Vec3{kpoints.data()[3 * k], kpoints.data()[3 * k + 1], kpoints.data()[3 * k + 2]});
                in.weights.push_back(weights.data()[k]);
            }
            const std::size_t points = points_of(in.grid);
            if (density.size() != static_cast<std::size_t>(spins) * points)
                throw std::invalid_argument("the density of each spin on the grid");
            in.local_factors.assign(local.data(), local.data() + local.size());
            in.density.assign(density.data(), density.data() + density.size());
            if (!core.is_none()) {
                auto c = nb::cast<Rows>(core);
                in.core_factors.assign(c.data(), c.data() + c.size());
            }
            if (!local_slopes.is_none()) {
                auto c = nb::cast<Rows>(local_slopes);
                in.local_slopes.assign(c.data(), c.data() + c.size());
            }
            if (!core_slopes.is_none()) {
                auto c = nb::cast<Rows>(core_slopes);
                in.core_slopes.assign(c.data(), c.data() + c.size());
            }
            if (!core_tau.is_none()) {
                auto c = nb::cast<Rows>(core_tau);
                in.core_tau_factors.assign(c.data(), c.data() + c.size());
            }
            if (!core_tau_slopes.is_none()) {
                auto c = nb::cast<Rows>(core_tau_slopes);
                in.core_tau_slopes.assign(c.data(), c.data() + c.size());
            }
            if (!atom_factors.is_none()) {
                auto c = nb::cast<Rows>(atom_factors);
                in.atom_factors.assign(c.data(), c.data() + c.size());
            }
            if (!atom_slopes.is_none()) {
                auto c = nb::cast<Rows>(atom_slopes);
                in.atom_slopes.assign(c.data(), c.data() + c.size());
            }
            in.ewald = ewald;
            if (!smooth_grid.is_none()) in.smooth_grid = grid_of(nb::cast<std::array<int, 3>>(smooth_grid));
            if (!augmentation.is_none())
                for (nb::handle item : nb::cast<nb::list>(augmentation)) in.augmentation.push_back(augmentation_of(item));
            if (!paw.is_none())
                for (nb::handle item : nb::cast<nb::list>(paw)) in.paw.push_back(paw_of(item));
            if (!symmetry.is_none()) {
                in.symmetry = symmetry_of(nb::cast<nb::dict>(symmetry), in.atoms.size());
            }
            if (!hubbard.is_none()) {
                // DFT+U: (function, U in hartree) of each species, -1 for none
                for (nb::handle item : nb::cast<nb::list>(hubbard)) {
                    nb::tuple pair = nb::cast<nb::tuple>(item);
                    in.hubbard_function.push_back(nb::cast<int>(pair[0]));
                    in.hubbard_u.push_back(nb::cast<double>(pair[1]));
                }
            }
            if (!onecenter.is_none() || !paw.is_none() || !hubbard.is_none()) {
                if (becsum.is_none()) throw std::invalid_argument("PAW and DFT+U need the first occupations becsum");
                in.becsum = spins_of(nb::cast<Rows>(becsum));
            }
            if (!on_step.is_none()) {
                // a callable of (step, energy, accuracy, magnetization,
                // absolute_magnetization, fermi, davidson, single, accepted,
                // held) after each step, in hartree, run with the GIL; its
                // errors come back as errors of the run
                nb::object f = on_step;
                in.on_step = [f](const mdapy::dft::ScfStep& s, int iteration) {
                    nb::gil_scoped_acquire gil;
                    try {
                        f(iteration, s.energy, s.accuracy, s.magnetization, s.absolute_magnetization, s.fermi, s.davidson,
                          s.single, s.accepted, s.held);
                    } catch (nb::python_error& error) {
                        throw std::runtime_error(std::string("the log of a step: ") + error.what());
                    }
                };
            }
            if (!onecenter.is_none()) {
                // a callable of becsum (spins, pairs) giving (E^1, D (spins, pairs)),
                // run with the GIL; its errors come back as errors of the run
                nb::object f = onecenter;
                in.onecenter = [f](const std::vector<std::vector<double>>& b, std::vector<std::vector<double>>& d) {
                    nb::gil_scoped_acquire gil;
                    try {
                        const std::size_t ns_ = b.size(), np_ = b.empty() ? 0 : b[0].size();
                        std::vector<double> flat;
                        flat.reserve(ns_ * np_);
                        for (const auto& x : b) flat.insert(flat.end(), x.begin(), x.end());
                        nb::tuple out = nb::cast<nb::tuple>(f(array_of(flat, {ns_, np_})));
                        const double e = nb::cast<double>(out[0]);
                        auto values = nb::cast<Rows>(out[1]);
                        if (values.shape(0) != ns_ || values.shape(1) != np_)
                            throw std::invalid_argument("the one-center strengths are (spins, pairs)");
                        d.assign(ns_, {});
                        for (std::size_t s = 0; s < ns_; ++s)
                            d[s].assign(values.data() + s * np_, values.data() + (s + 1) * np_);
                        return e;
                    } catch (nb::python_error& error) {
                        throw std::runtime_error(std::string("the one-center terms: ") + error.what());
                    }
                };
            }
            mdapy::dft::ScfOptions opt;
            opt.spins = spins;
            opt.bands = bands;
            opt.electrons = electrons;
            opt.functional = functional_of(functional);
            opt.smearing = mdapy::dft::smearing_of(smearing);
            opt.sigma = sigma;
            if (!total_magnetization.is_none()) {  // a level of each spin
                opt.fixed_magnetization = true;
                opt.total_magnetization = nb::cast<double>(total_magnetization);
            }
            if (!followed.is_none()) opt.followed = followed_of(nb::cast<nb::list>(followed));
            opt.follow = follow;
            opt.mixing.beta = beta;
            opt.mixing.kerker = kerker;
            opt.mixing.minimum = minimum;
            opt.mixing.magnetic_beta = magnetic_beta;
            opt.mixing.magnetic_kerker = magnetic_kerker;
            opt.mixing.history = history;
            opt.mixing.metric_weight = metric_weight;
            opt.mixing.conditioning = conditioning;
            opt.output_energies = output_energies;
            opt.kinetic = kinetic;
            opt.bands_on_host = bands_on_host;
            opt.exchange_each_step = exchange_each_step;
            opt.exchange_single = exchange_single;
            opt.dielectric = dielectric;
            opt.magnetization = magnetization;
            if (!spiral.is_none()) opt.spiral = nb::cast<std::array<double, 3>>(spiral);
            opt.spiral_centred = spiral_centred;
            opt.spiral_flat = spiral_flat;
            if (!spin_couplings.is_none())
                for (nb::handle item : nb::cast<nb::list>(spin_couplings)) {  // (3, w, w) of each species
                    const auto x = nb::cast<nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu>>(item);
                    opt.spin_couplings.emplace_back(x.data(), x.data() + x.size());
                }
            opt.dielectric_tolerance = dielectric_tolerance;
            opt.velocities = velocities;
            if (!window.is_none()) {  // (low, high, width), hartree
                const auto edges = nb::cast<std::array<double, 3>>(window);
                opt.window = true;
                opt.window_low = edges[0];
                opt.window_high = edges[1];
                opt.window_width = edges[2];
            }
            if (!phonon.is_none()) {
                // (q (3,), the form factors of V_loc at |q+G| (species, n), those
                // of the core charge or None, the tolerance, the batch, the share
                // of the residual the bands are solved to, the mixing and its history)
                // then the atoms displaced (all when empty) and None or the
                // operations (PhononSymmetry): where the kept components are in
                // the box (n,) int64, their Miller indices (n, 3) int32, the
                // maps (operations, n) int64, the turns (operations, 13), the
                // sources (operations, atoms) int32 and the phases
                // (operations, 2 atoms); last the k-points solved in one
                // launch (PhononOptions::together), whether to keep the changes
                // of the potential, None or those of every displacement (3 N
                // spins, 2 points): the elements of the coupling instead,
                // whether the k-points stand for their opposites too, and None
                // or the spheres of the moments: offsets and points int64, and
                // the weights (points, 2) as real and imaginary parts
                const nb::tuple given = nb::cast<nb::tuple>(phonon);
                if (given.size() != 15) throw std::invalid_argument("phonon takes fifteen values");
                opt.phonon = true;
                opt.phonon_q = nb::cast<std::array<double, 3>>(given[0]);
                const auto local_q = nb::cast<Rows>(given[1]);
                opt.phonon_local.assign(local_q.data(), local_q.data() + local_q.size());
                if (!given[2].is_none()) {
                    const auto core_q = nb::cast<Rows>(given[2]);
                    opt.phonon_core.assign(core_q.data(), core_q.data() + core_q.size());
                }
                opt.phonon_tolerance = nb::cast<double>(given[3]);
                opt.phonon_batch = nb::cast<int>(given[4]);
                opt.phonon_solver = nb::cast<double>(given[5]);
                opt.phonon_mixing = nb::cast<double>(given[6]);
                opt.phonon_history = nb::cast<int>(given[7]);
                opt.phonon_atoms = nb::cast<std::vector<int>>(given[8]);
                opt.phonon_together = nb::cast<int>(given[10]);
                opt.phonon_keep = nb::cast<bool>(given[11]);
                opt.phonon_time_reversal = nb::cast<bool>(given[13]);
                if (!given[14].is_none()) {
                    using Long = nb::ndarray<const std::int64_t, nb::c_contig, nb::device::cpu>;
                    const nb::tuple parts = nb::cast<nb::tuple>(given[14]);
                    if (parts.size() != 3) throw std::invalid_argument("the spheres of phonon take three arrays");
                    const auto offsets = nb::cast<Long>(parts[0]);
                    const auto places = nb::cast<Long>(parts[1]);
                    const auto shares = nb::cast<Rows>(parts[2]);
                    opt.phonon_sphere_offsets.assign(offsets.data(), offsets.data() + offsets.size());
                    opt.phonon_sphere_points.assign(places.data(), places.data() + places.size());
                    for (std::size_t i = 0; i + 1 < shares.size(); i += 2)
                        opt.phonon_sphere_weights.emplace_back(shares.data()[i], shares.data()[i + 1]);
                }
                if (!given[12].is_none()) {
                    const auto screened = nb::cast<Rows>(given[12]);
                    opt.phonon_screened.assign(screened.data(), screened.data() + screened.size());
                }
                if (!given[9].is_none()) {
                    using Long = nb::ndarray<const std::int64_t, nb::c_contig, nb::device::cpu>;
                    using Ints = nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu>;
                    const nb::tuple parts = nb::cast<nb::tuple>(given[9]);
                    if (parts.size() != 7) throw std::invalid_argument("the operations of phonon take seven arrays");
                    const auto targets = nb::cast<Long>(parts[0]);
                    const auto indices = nb::cast<Ints>(parts[1]);
                    const auto maps = nb::cast<Long>(parts[2]);
                    const auto turns = nb::cast<Rows>(parts[3]);
                    const auto sources = nb::cast<Ints>(parts[4]);
                    const auto phases = nb::cast<Rows>(parts[5]);
                    const auto harmonics = nb::cast<Rows>(parts[6]);
                    mdapy::dft::PhononSymmetry& sym = opt.phonon_symmetry;
                    sym.operations = static_cast<int>(turns.shape(0));
                    sym.targets.assign(targets.data(), targets.data() + targets.size());
                    sym.miller.assign(indices.data(), indices.data() + indices.size());
                    sym.maps.assign(maps.data(), maps.data() + maps.size());
                    sym.turns.assign(turns.data(), turns.data() + turns.size());
                    sym.sources.assign(sources.data(), sources.data() + sources.size());
                    sym.phases.assign(phases.data(), phases.data() + phases.size());
                    sym.harmonics.assign(harmonics.data(), harmonics.data() + harmonics.size());
                }
            }
            opt.adaptive_damping = adaptive_damping;
            opt.first_held = first_held;
            if (hold < 0.0 || hold_steps < 0) throw std::invalid_argument("hold and hold_steps must be 0 or more");
            opt.hold = hold;
            opt.hold_steps = hold_steps;
            opt.mixing.ldos = ldos;
            opt.mixed_precision = mixed_precision;
            opt.energy_tolerance = energy_tolerance;
            opt.density_tolerance = density_tolerance;
            opt.max_iterations = max_iterations;
            opt.davidson_iterations = davidson_iterations;
            opt.davidson_basis = davidson_basis;
            if (kpoint_threads < 0) throw std::invalid_argument("kpoint_threads must be 0 or more");
            opt.kpoint_threads = kpoint_threads;
            if (first_tolerance < 0.0) throw std::invalid_argument("first_tolerance must be 0 or more");
            if (first_held < 0) throw std::invalid_argument("first_held must be 0 or more");
            opt.first_tolerance = first_tolerance;
            opt.seed = seed;
            mdapy::dft::ScfState* kept = state.is_none() ? nullptr : nb::cast<mdapy::dft::ScfState*>(state);
            mdapy::dft::ScfResult r;
            {
                nb::gil_scoped_release release;
                r = mdapy::dft::run_scf(in, opt, kept);
            }
            // of noncollinear spins (4) one set of bands, the density four functions
            const std::size_t nk = in.kpoints.size(), nbands = static_cast<std::size_t>(bands),
                              ns_ = static_cast<std::size_t>(spins), sets = spins == 4 ? 1 : ns_;
            std::vector<double> energies, accuracy, fermi, tolerance, moments, absolute, output, dampings;
            std::vector<int> accepted, single, exchange_singles, held;
            std::vector<int> davidson, unconverged;
            std::vector<std::size_t> in_use, in_use_peak, reserved, reserved_peak, device_used;
            for (const auto& step : r.steps) {
                in_use.push_back(step.memory.in_use);
                in_use_peak.push_back(step.memory.in_use_peak);
                reserved.push_back(step.memory.reserved);
                reserved_peak.push_back(step.memory.reserved_peak);
                device_used.push_back(step.memory.total - step.memory.free);
                energies.push_back(step.energy);
                output.push_back(step.output_energy);
                accepted.push_back(step.accepted ? 1 : 0);
                single.push_back(step.single ? 1 : 0);
                exchange_singles.push_back(step.exchange_single ? 1 : 0);
                held.push_back(step.held ? 1 : 0);
                dampings.push_back(step.damping);
                accuracy.push_back(step.accuracy);
                fermi.push_back(step.fermi);
                tolerance.push_back(step.tolerance);
                moments.push_back(step.magnetization);
                absolute.push_back(step.absolute_magnetization);
                davidson.push_back(step.davidson);
                unconverged.push_back(step.unconverged);
            }
            const std::size_t ns = r.steps.size();
            nb::dict out;
            out["converged"] = r.converged;
            out["restarted"] = r.restarted;
            out["gamma"] = in.gamma;
            nb::dict times;
            times["setup"] = r.times.setup;
            times["potentials"] = r.times.potentials;
            times["bands"] = r.times.bands;
            times["density"] = r.times.density;
            times["mixing"] = r.times.mixing;
            times["forces"] = r.times.forces;
            times["stress"] = r.times.stress;
            out["timings"] = times;
            out["iterations"] = r.iterations;
            out["top_occupation"] = r.top_occupation;
            out["window_repairs"] = r.window_repairs;
            out["electrons_above"] = r.electrons_above;
            out["energy_difference"] = r.energy_difference;
            out["energies_agree"] = r.energies_agree;
            if (in.held_exchange.any()) out["held_rounds"] = r.held_rounds;
            out["energy"] = r.energy;
            out["band"] = r.band;
            out["one_electron"] = r.one_electron;
            out["hartree"] = r.hartree;
            out["xc"] = r.xc;
            out["ewald"] = r.ewald;
            out["entropy"] = r.entropy;
            out["xc_entropy"] = r.xc_entropy;
            if (!r.constraint_moments.empty()) {
                out["constraint_energy"] = r.constraint_energy;
                out["constraint_moments"] = array_of(r.constraint_moments, {r.constraint_moments.size()});
                out["constraint_fields"] = array_of(r.constraint_fields, {r.constraint_fields.size()});
            }
            if (dipole_axis >= 0) {
                out["dipole_energy"] = r.dipole_energy;
                out["dipole"] = r.dipole;
                out["dipole_field"] = r.dipole_field;
            }
            out["fermi"] = r.fermi;
            out["lowest_empty"] = r.lowest_empty;
            if (opt.fixed_magnetization)  // of spin up and down
                out["spin_fermi_levels"] =
                    array_of(std::vector<double>(r.fermi_levels.begin(), r.fermi_levels.end()), {2});
            if (!r.followed_bands.empty()) {  // of an excited state, the band of each of its orbitals
                out["followed_bands"] = nb::cast(r.followed_bands);
                out["followed_overlaps"] = nb::cast(r.followed_overlaps);
            }
            out["magnetization"] = r.magnetization;
            out["absolute_magnetization"] = r.absolute_magnetization;
            out["eigenvalues"] = array_of(r.eigenvalues, {sets, nk, nbands});
            out["occupations"] = array_of(r.occupations, {sets, nk, nbands});
            if (spins == 4)
                out["moment"] = array_of(std::vector<double>(r.moment.begin(), r.moment.end()), {3});
            out["density"] = array_of(r.density, {ns_, static_cast<std::size_t>(grid[0]),
                                                  static_cast<std::size_t>(grid[1]), static_cast<std::size_t>(grid[2])});
            if (mdapy::dft::xc::hybrid(opt.functional) && !in.held_exchange.any()) {
                out["exchange_energy"] = r.exchange_energy;
                out["exchange_ace"] = r.exchange_ace;
                out["exchange_builds"] = r.exchange_builds;
                out["exchange_shares"] = array_of(r.exchange_shares, {r.exchange_shares.size()});
            }
            if (!r.potential.empty())  // with window, that of the bands, shaped as the density
                out["potential"] = array_of(r.potential, {ns_, static_cast<std::size_t>(grid[0]),
                                                          static_cast<std::size_t>(grid[1]),
                                                          static_cast<std::size_t>(grid[2])});
            if (!r.kinetic_density.empty())
                out["kinetic_density"] = array_of(r.kinetic_density,
                                                  {r.kinetic_density.size() / (static_cast<std::size_t>(grid[0]) *
                                                                               grid[1] * grid[2]),
                                                   static_cast<std::size_t>(grid[0]), static_cast<std::size_t>(grid[1]),
                                                   static_cast<std::size_t>(grid[2])});
            if (!r.dielectric.empty()) {  // (3, 3), and the electrons' dF/dE (atoms, field, force)
                out["dielectric"] = array_of(r.dielectric, {3, 3});
                out["force_derivatives"] = array_of(r.force_derivatives, {r.force_derivatives.size() / 9, 3, 3});
                out["dielectric_iterations"] = r.dielectric_iterations;
                out["dielectric_residual"] = r.dielectric_residual;
                out["dielectric_converged"] = r.dielectric_converged;
            }
            if (!r.dynamical.empty()) {  // (3 N, 3 N, 2): the real and the imaginary parts
                const std::size_t modes = 3 * in.atoms.size();
                out["dynamical"] = array_of(r.dynamical, {modes, modes, std::size_t{2}});
                out["phonon_iterations"] = r.phonon_iterations;
                out["phonon_solver_iterations"] = r.phonon_solver_iterations;
                out["phonon_residual"] = r.phonon_residual;
                out["phonon_crossing"] = r.phonon_crossing;
                out["phonon_residuals"] = array_of(r.phonon_residuals, {r.phonon_residuals.size()});
                out["phonon_converged"] = r.phonon_converged;
                out["phonon_one_center_asymmetry"] = r.phonon_one_center_asymmetry;
            }
            if (!r.phonon_potential.empty()) {  // (3 N spins, points, 2)
                const std::size_t fields = 3 * in.atoms.size() * static_cast<std::size_t>(spins);
                out["phonon_potential"] =
                    array_of(r.phonon_potential, {fields, r.phonon_potential.size() / (2 * fields), std::size_t{2}});
            }
            if (!r.phonon_moments.empty()) {  // (3 N, spheres, 2)
                const std::size_t modes = 3 * in.atoms.size();
                out["phonon_moments"] = array_of(r.phonon_moments, {modes, r.phonon_moments.size() / (2 * modes), std::size_t{2}});
            }
            if (!r.phonon_elements.empty())  // flat: (spins, k-points, 3 N, bands, bands, 2)
                out["phonon_elements"] = array_of(r.phonon_elements, {r.phonon_elements.size()});
            out["energies"] = array_of(energies, {ns});
            out["accuracy"] = array_of(accuracy, {ns});
            out["fermi_levels"] = array_of(fermi, {ns});
            out["tolerances"] = array_of(tolerance, {ns});
            out["davidson"] = array_of(davidson, {ns});
            out["unconverged"] = array_of(unconverged, {ns});
            out["magnetizations"] = array_of(moments, {ns});
            out["absolute_magnetizations"] = array_of(absolute, {ns});
            if (spins != 1) out["held"] = array_of(held, {ns});
            // of the pool and the device at the end of each step, bytes
            nb::dict memory;
            memory["in_use"] = array_of(in_use, {ns});
            memory["in_use_peak"] = array_of(in_use_peak, {ns});
            memory["reserved"] = array_of(reserved, {ns});
            memory["reserved_peak"] = array_of(reserved_peak, {ns});
            memory["device_used"] = array_of(device_used, {ns});
            out["memory"] = memory;
            if (output_energies || adaptive_damping) out["output_energies"] = array_of(output, {ns});
            if (mixed_precision) out["single"] = array_of(single, {ns});
            if (exchange_single) out["exchange_single"] = array_of(exchange_singles, {ns});
            if (adaptive_damping) {
                out["accepted"] = array_of(accepted, {ns});
                out["dampings"] = array_of(dampings, {ns});
            }
            out["forces"] = array_of(r.forces, {in.atoms.size(), 3});
            if (!r.becsum.empty()) {
                std::vector<double> flat;
                for (const auto& x : r.becsum) flat.insert(flat.end(), x.begin(), x.end());
                out["onecenter"] = r.onecenter;
                out["hubbard_energy"] = r.hubbard;
                out["becsum"] = array_of(flat, {r.becsum.size(), r.becsum[0].size()});
            }
            if (!r.hubbard_imaginary.empty())
                out["hubbard_imaginary"] = array_of(r.hubbard_imaginary, {r.hubbard_imaginary.size()});
            if (!opt.spin_couplings.empty())
                out["band_couplings"] = array_of(r.band_couplings, {nk, nbands, in.atoms.size(), 3});
            if (opt.velocities)  // flat: (spins, k-points, 3, held, held, 2)
                out["velocities"] = array_of(r.velocities, {r.velocities.size()});
            if (r.has_strain) {
                const auto& e = r.strain;  // xx yy zz yz xz xy
                out["strain_derivative"] =
                    array_of(std::vector<double>{e[0], e[5], e[4], e[5], e[1], e[3], e[4], e[3], e[2]}, {3, 3});
            }
            return out;
        },
        nb::arg("a"), nb::arg("grid"), nb::arg("cutoff"), nb::arg("density_cutoff"), nb::arg("tables"),
        nb::arg("angular"), nb::arg("dij"), nb::arg("dq"), nb::arg("positions"), nb::arg("species"),
        nb::arg("kpoints"), nb::arg("weights"), nb::arg("local"), nb::arg("core").none(),
        nb::arg("local_slopes").none(), nb::arg("core_slopes").none(), nb::arg("atom_factors").none(),
        nb::arg("atom_slopes").none(),
        nb::arg("density"),
        nb::arg("ewald"), nb::arg("spins"), nb::arg("bands"), nb::arg("electrons"), nb::arg("functional"),
        nb::arg("smearing"), nb::arg("sigma"), nb::arg("beta"), nb::arg("kerker"), nb::arg("minimum"),
        nb::arg("magnetic_beta"), nb::arg("history"),
        nb::arg("metric_weight"), nb::arg("energy_tolerance"), nb::arg("density_tolerance"),
        nb::arg("max_iterations"), nb::arg("davidson_iterations"), nb::arg("davidson_basis"), nb::arg("seed"),
        nb::arg("basis").none() = nb::none(), nb::arg("state").none() = nb::none(),
        nb::arg("magnetic_kerker") = 0.0, nb::arg("augmentation").none() = nb::none(),
        nb::arg("smooth_grid").none() = nb::none(), nb::arg("onecenter").none() = nb::none(),
        nb::arg("becsum").none() = nb::none(), nb::arg("paw").none() = nb::none(),
        nb::arg("orbitals").none() = nb::none(), nb::arg("symmetry").none() = nb::none(),
        nb::arg("gamma") = false, nb::arg("pools").none() = nb::none(), nb::arg("hubbard").none() = nb::none(),
        nb::arg("kpoint_threads") = 0, nb::arg("first_tolerance") = 0.0,
        nb::arg("conditioning") = 1e6, nb::arg("output_energies") = false,
        nb::arg("adaptive_damping") = false, nb::arg("first_held") = 0, nb::arg("ldos") = false,
        nb::arg("mixed_precision") = false, nb::arg("kernels") = "mdapy", nb::arg("on_step").none() = nb::none(),
        nb::arg("hold") = 0.0, nb::arg("hold_steps") = 0, nb::arg("dipole_axis") = -1,
        nb::arg("dipole_start") = 0.0, nb::arg("dipole_width") = 0.0, nb::arg("dipole_ions") = 0.0,
        nb::arg("constraint").none() = nb::none(), nb::arg("spin_axis").none() = nb::none(),
        nb::arg("band_axis").none() = nb::none(), nb::arg("atom_axes").none() = nb::none(),
        nb::arg("group").none() = nb::none(), nb::arg("start_tau").none() = nb::none(),
        nb::arg("kinetic") = false, nb::arg("exchange_occupations").none() = nb::none(),
        nb::arg("exchange_each_step") = false, nb::arg("exchange_single") = false,
        nb::arg("dielectric") = false,
        nb::arg("dielectric_tolerance") = 1e-10, nb::arg("spin_orbit").none() = nb::none(),
        nb::arg("magnetization") = true, nb::arg("exchange_mesh").none() = nb::none(),
        nb::arg("phonon").none() = nb::none(), nb::arg("bands_on_host") = false,
        nb::arg("spiral").none() = nb::none(), nb::arg("spiral_centred") = false,
        nb::arg("spiral_flat") = false, nb::arg("spin_couplings").none() = nb::none(),
        nb::arg("total_magnetization").none() = nb::none(), nb::arg("followed").none() = nb::none(),
        nb::arg("follow") = true, nb::arg("core_tau").none() = nb::none(),
        nb::arg("core_tau_slopes").none() = nb::none(), nb::arg("held_exchange").none() = nb::none(),
        nb::arg("velocities") = false, nb::arg("window").none() = nb::none());

    // the one-center terms of PAW, for the tests: the data of each species
    // (paw.onecenter or None), the species and projector functions of each
    // atom; compute(becsum (spins, pairs)) gives the energies and D (spins,
    // pairs)
    nb::class_<mdapy::dft::OneCenter>(m, "OneCenter")
        .def("__init__",
             [](mdapy::dft::OneCenter* self, nb::list species, std::vector<int> kinds, std::vector<int> widths,
                int spins, const std::string& functional, double threshold, const std::string& kernels, bool weak) {
                 std::vector<mdapy::dft::SpeciesOneCenter> all;
                 for (nb::handle item : species) all.push_back(paw_of(item));
                 new (self) mdapy::dft::OneCenter(std::move(all), std::move(kinds), std::move(widths), spins,
                                                  functional_of(functional), threshold,
                                                  mdapy::dft::kernels_of(kernels), weak);
             },
             nb::arg("species"), nb::arg("kinds"), nb::arg("widths"), nb::arg("spins"), nb::arg("functional"),
             nb::arg("threshold") = 1e-10, nb::arg("kernels") = "mdapy", nb::arg("weak") = false)
        .def("compute", [](mdapy::dft::OneCenter& x, Rows becsum) {
            std::vector<std::vector<double>> d;
            mdapy::dft::OneCenterEnergies parts;
            double total = 0.0;
            {
                const auto b = spins_of(becsum);
                nb::gil_scoped_release release;
                total = x.compute(b, d, &parts);
            }
            nb::dict energies;
            energies["hartree_ae"] = parts.hartree_ae;
            energies["xc_ae"] = parts.xc_ae;
            energies["hartree_ps"] = parts.hartree_ps;
            energies["xc_ps"] = parts.xc_ps;
            energies["total"] = total;
            std::vector<double> flat;
            for (const auto& v : d) flat.insert(flat.end(), v.begin(), v.end());
            return nb::make_tuple(energies, array_of(flat, {d.size(), d.empty() ? 0 : d[0].size()}));
        })
        .def(
            "set_axis",
            [](mdapy::dft::OneCenter& x, std::array<double, 3> axis, int terms) { x.set_axis(axis.data(), terms); },
            nb::arg("axis"), nb::arg("terms") = -1);

    // the augmentation charges of ultrasoft species on the sphere of the
    // density, for the tests: the cell, the cutoff and grid of the density, the
    // atoms, and a dict of each species (augmentation.terms) or None
    nb::class_<mdapy::dft::Augmentation>(m, "Augmentation")
        .def("__init__",
             [](mdapy::dft::Augmentation* self, Matrix a, double cutoff, std::array<int, 3> grid, Rows positions,
                Kinds species, nb::list kinds, const std::string& kernels) {
                 std::vector<mdapy::dft::SpeciesAugmentation> all;
                 for (std::size_t s = 0; s < nb::len(kinds); ++s) all.push_back(augmentation_of(kinds[s]));
                 const auto sphere = mdapy::dft::make_sphere(lattice_of(a), Vec3{0.0, 0.0, 0.0}, cutoff, grid_of(grid), false);
                 new (self) mdapy::dft::Augmentation(lattice_of(a), sphere, atoms_of(positions, species), std::move(all),
                                                     mdapy::dft::kernels_of(kernels));
             },
             nb::arg("a"), nb::arg("cutoff"), nb::arg("grid"), nb::arg("positions"), nb::arg("species"),
             nb::arg("kinds"), nb::arg("kernels") = "mdapy")
        .def("overlaps", [](const mdapy::dft::Augmentation& x, int s) {
            const auto q = x.overlaps(s);
            return array_of(q, {q.size()});
        })
        .def("components", [](mdapy::dft::Augmentation& x, int s) {
            const auto q = x.components(s);
            const std::size_t pairs = static_cast<std::size_t>(x.pairs(s));
            std::vector<std::complex<double>> out(q.size());
            for (std::size_t i = 0; i < q.size(); ++i) out[i] = {q[i].x, q[i].y};
            return array_of(out, {pairs == 0 ? 0 : q.size() / pairs, pairs});
        })
        .def("add_density",
             [](mdapy::dft::Augmentation& x, nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> becsum,
                std::size_t n) {
                 DeviceArray<Complex> rho(n);
                 rho.zero();
                 x.add_density(std::vector<double>(becsum.data(), becsum.data() + becsum.size()), rho.data());
                 std::vector<Complex> host(n);
                 rho.download(host.data(), n);
                 std::vector<std::complex<double>> out(n);
                 for (std::size_t i = 0; i < n; ++i) out[i] = {host[i].x, host[i].y};
                 return array_of(out, {n});
             })
        .def("strengths", [](mdapy::dft::Augmentation& x, Coefficients1 v) {
            DeviceArray<Complex> d;
            d.upload(as_device(v.data()), v.size());
            const auto out = x.strengths(d.data());
            return array_of(out, {out.size()});
        });

    // what a run of the self-consistent field leaves for the next one
    nb::class_<mdapy::dft::ScfState>(m, "State")
        .def(nb::init<>())
        .def_prop_ro("valid", [](const mdapy::dft::ScfState& s) { return s.valid; })
        // whether it is that of a hybrid run, which another may start from
        .def_prop_ro("hybrid", [](const mdapy::dft::ScfState& s) { return s.valid && s.hybrid; })
        // the orbitals of an excited state, (spin, name, occupation, band)
        .def_prop_ro("followed",
                     [](const mdapy::dft::ScfState& s) {
                         nb::list out;
                         for (const auto& o : s.followed) out.append(nb::make_tuple(o.spin, o.name, o.occupation, o.band));
                         return out;
                     })
        .def_prop_rw(
            "steps", [](const mdapy::dft::ScfState& s) { return s.steps; },
            [](mdapy::dft::ScfState& s, int steps) {
                if (steps != 1 && steps != 3) throw std::invalid_argument("steps must be 1 or 3");
                s.steps = steps;
            })
        .def("clear", [](mdapy::dft::ScfState& s) {
            const int steps = s.steps;
            s = mdapy::dft::ScfState();
            s.steps = steps;
        })
        // The bands of a spin and k-point that the last run kept, copied to the
        // processor: the Miller indices of their plane waves (n, 3) and their
        // coefficients (bands, n), of spinors (bands, 2, n), up then down (one
        // set, spin 0); the real bands of Gamma on both halves of the sphere.
        .def(
            "bands",
            [](const mdapy::dft::ScfState& s, int spin, std::size_t k) {
                const bool spinors = s.spins == 4;
                if (spin < 0 || spin >= (spinors ? 1 : s.spins) || k >= s.kpoints.size())
                    throw std::invalid_argument("no bands of this spin and k-point");
                const std::size_t row = static_cast<std::size_t>(spin) * s.kpoints.size() + k;
                const auto& miller = s.millers[k];
                const std::size_t n = miller.size(), nb = static_cast<std::size_t>(s.bands),
                                  parts = spinors ? 2 : 1;
                if (s.psi.size(row) != parts * n * nb)
                    throw std::invalid_argument("the bands of this k-point are another pool's");
                int* rows = nullptr;
                std::complex<double>* c = nullptr;
                if (s.gamma) {  // c(-G) = conj(c(G)) after those kept, but of G = 0
                    std::vector<std::complex<double>> kept(nb * n);
                    s.psi.download(row, reinterpret_cast<Complex*>(kept.data()));
                    std::vector<std::size_t> others;
                    for (std::size_t g = 0; g < n; ++g)
                        if (miller[g] != Int3{0, 0, 0}) others.push_back(g);
                    const std::size_t whole = n + others.size();
                    auto indices = new_array<int>({whole, 3}, rows);
                    auto coefficients = new_array<std::complex<double>>({nb, whole}, c);
                    for (std::size_t g = 0; g < whole; ++g) {
                        const std::size_t from = g < n ? g : others[g - n];
                        for (std::size_t d = 0; d < 3; ++d) rows[3 * g + d] = g < n ? miller[from][d] : -miller[from][d];
                        for (std::size_t b = 0; b < nb; ++b)
                            c[b * whole + g] = g < n ? kept[b * n + from] : std::conj(kept[b * n + from]);
                    }
                    return nb::make_tuple(indices, coefficients);
                }
                auto indices = new_array<int>({n, 3}, rows);
                for (std::size_t g = 0; g < n; ++g)
                    for (std::size_t d = 0; d < 3; ++d) rows[3 * g + d] = miller[g][d];
                if (spinors) {
                    auto coefficients = new_array<std::complex<double>>({nb, parts, n}, c);
                    s.psi.download(row, reinterpret_cast<Complex*>(c));
                    return nb::make_tuple(indices, coefficients);
                }
                auto coefficients = new_array<std::complex<double>>({nb, n}, c);
                s.psi.download(row, reinterpret_cast<Complex*>(c));
                return nb::make_tuple(indices, coefficients);
            },
            nb::arg("spin"), nb::arg("k"));

    // the factors of the Chebyshev expansion of exp(-i z x), (2 - delta_k0) J_k(|z|)
    m.def("chebyshev_factors", [](double z, double tolerance) {
        const auto f = mdapy::dft::chebyshev_factors(z, tolerance);
        return array_of(f, {f.size()});
    });

    // The bands of a ground state in real time, the atoms moving at constant
    // velocities (dft/propagation/propagation.h): the cell, the grid, the
    // cutoffs, the species and the form factors as scf takes them, charges (N,)
    // the valence of the atoms, velocities (N, 3) in fractions of the cell
    // vectors per atomic unit of time, occupations a list of (count,) for each
    // spin and k-point, (s, k) at s nk + k; and the bands: those of state, a State
    // of a run of the same cell, k-points and spins, the first count of each,
    // which it then no longer holds, or bands, a list of (count, plane waves)
    // complex. symmetry, the payload of the operations that keep the vector
    // potential, with k-points irreducible under them. advance(dt, corrections)
    // takes a step; measure() gives the energies, the forces and, where asked,
    // the momentum dE/dA.
    nb::class_<mdapy::dft::Propagation>(m, "Propagation")
        .def("__init__",
             [](mdapy::dft::Propagation* self, Matrix a, std::array<int, 3> grid, double cutoff, double density_cutoff,
                nb::list tables, nb::list angular, nb::list dij, double dq, Rows positions, Kinds species,
                nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> charges, Rows velocities,
                Rows kpoints, nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> weights, Rows local,
                nb::object core, const std::string& functional, int spins, nb::list occupations, nb::object state,
                nb::object bands, double tolerance, bool carried, const std::string& kernels, nb::object symmetry,
                int dense_waves, std::size_t dense_bytes, nb::object group, bool frozen) {
                 mdapy::dft::PropagationInput in;
                 in.frozen = frozen;
                 in.dense_waves = dense_waves;
                 in.dense_bytes = dense_bytes;
                 if (!group.is_none()) take_group(in, group);
                 in.carried = carried;
                 in.lattice = lattice_of(a);
                 in.grid = grid_of(grid);
                 in.cutoff = cutoff;
                 in.density_cutoff = density_cutoff;
                 in.species = species_of(tables, angular, dij, dq);
                 in.atoms = atoms_of(positions, species);
                 in.charges.assign(charges.data(), charges.data() + charges.size());
                 if (velocities.shape(1) != 3 || kpoints.shape(1) != 3 || weights.shape(0) != kpoints.shape(0))
                     throw std::invalid_argument("velocities (N, 3), k-points (K, 3) and weights (K,)");
                 for (std::size_t i = 0; i < velocities.shape(0); ++i)
                     in.velocities.push_back(Vec3{velocities(i, 0), velocities(i, 1), velocities(i, 2)});
                 for (std::size_t k = 0; k < kpoints.shape(0); ++k) {
                     in.kpoints.push_back(Vec3{kpoints(k, 0), kpoints(k, 1), kpoints(k, 2)});
                     in.weights.push_back(weights.data()[k]);
                 }
                 in.local_factors.assign(local.data(), local.data() + local.size());
                 if (!core.is_none()) {
                     auto c = nb::cast<Rows>(core);
                     in.core_factors.assign(c.data(), c.data() + c.size());
                 }
                 in.functional = functional_of(functional);
                 in.spins = spins;
                 in.tolerance = tolerance;
                 if (!symmetry.is_none()) in.symmetry = symmetry_of(nb::cast<nb::dict>(symmetry), in.atoms.size());
                 in.kernels = mdapy::dft::kernels_of(kernels);
                 std::vector<std::vector<double>> filled;
                 for (nb::handle item : occupations) filled.push_back(doubles_of(item));
                 std::vector<DeviceArray<Complex>> psi;
                 if (state.is_none() == bands.is_none()) throw std::invalid_argument("the bands of a state, or bands");
                 if (!bands.is_none()) {
                     for (nb::handle item : nb::cast<nb::list>(bands)) {
                         auto c = nb::cast<Coefficients>(item);
                         psi.emplace_back();
                         psi.back().upload(as_device(c.data()), c.size());
                     }
                 } else {
                     auto& kept = *nb::cast<mdapy::dft::ScfState*>(state);
                     if (!kept.valid || kept.gamma || kept.spins != spins || kept.kpoints != in.kpoints ||
                         kept.ranks != 1 || kept.psi.rows() != filled.size())
                         throw std::invalid_argument("the state holds no complex bands of these spins and k-points");
                     for (std::size_t r = 0; r < filled.size(); ++r) {
                         const std::size_t n = kept.millers[r % in.kpoints.size()].size(), size = n * filled[r].size();
                         if (size > kept.psi.size(r)) throw std::invalid_argument("more occupations than bands");
                         DeviceArray<Complex> slot, own(size);
                         const Complex* from = kept.psi.open(r, slot);
                         if (size > 0)
                             mdapy::dft::check_cuda(cudaMemcpy(own.data(), from, size * sizeof(Complex), cudaMemcpyDeviceToDevice),
                                                    "cudaMemcpy of the bands");
                         psi.push_back(std::move(own));
                         kept.psi.set(r, DeviceArray<Complex>());
                     }
                     const int steps = kept.steps;
                     kept = mdapy::dft::ScfState();
                     kept.steps = steps;
                 }
                 new (self) mdapy::dft::Propagation(std::move(in), std::move(psi), std::move(filled));
             },
             nb::arg("a"), nb::arg("grid"), nb::arg("cutoff"), nb::arg("density_cutoff"), nb::arg("tables"),
             nb::arg("angular"), nb::arg("dij"), nb::arg("dq"), nb::arg("positions"), nb::arg("species"),
             nb::arg("charges"), nb::arg("velocities"), nb::arg("kpoints"), nb::arg("weights"), nb::arg("local"),
             nb::arg("core").none(), nb::arg("functional"), nb::arg("spins"), nb::arg("occupations"),
             nb::arg("state").none() = nb::none(), nb::arg("bands").none() = nb::none(), nb::arg("tolerance") = 1e-10,
             nb::arg("carried") = true, nb::arg("kernels") = "mdapy", nb::arg("symmetry").none() = nb::none(),
             nb::arg("dense_waves") = mdapy::dft::PropagationInput().dense_waves,
             nb::arg("dense_bytes") = mdapy::dft::PropagationInput().dense_bytes, nb::arg("group").none() = nb::none(),
             nb::arg("frozen") = false)
        // a step in the vector potential middle at its midpoint and end at its
        // end (three numbers each), by default that of now
        .def("advance", [](mdapy::dft::Propagation& p, double dt, int corrections,
                           std::optional<std::array<double, 3>> middle, std::optional<std::array<double, 3>> end) {
            const Vec3 a = p.vector_potential();
            const Vec3 a_middle = middle ? Vec3{(*middle)[0], (*middle)[1], (*middle)[2]} : a;
            const Vec3 a_end = end ? Vec3{(*end)[0], (*end)[1], (*end)[2]} : a;
            nb::gil_scoped_release release;
            p.advance(dt, corrections, a_middle, a_end);
        }, nb::arg("dt"), nb::arg("corrections") = 0, nb::arg("middle").none() = nb::none(),
             nb::arg("end").none() = nb::none())
        .def_prop_rw(
            "vector_potential",
            [](const mdapy::dft::Propagation& p) {
                const Vec3& a = p.vector_potential();
                return std::array<double, 3>{a[0], a[1], a[2]};
            },
            [](mdapy::dft::Propagation& p, std::array<double, 3> a) { p.set_vector_potential(Vec3{a[0], a[1], a[2]}); })
        // (atoms, 3) fractions of the cell vectors per atomic unit of time
        .def("set_velocities", [](mdapy::dft::Propagation& p, Rows velocities) {
            if (velocities.shape(1) != 3) throw std::invalid_argument("velocities (N, 3)");
            std::vector<Vec3> v;
            for (std::size_t i = 0; i < velocities.shape(0); ++i)
                v.push_back(Vec3{velocities(i, 0), velocities(i, 1), velocities(i, 2)});
            p.set_velocities(v);
        })
        // the electrons that left the bands of start, a list as bands, those of
        // the rows of other processes not read
        .def("excited", [](mdapy::dft::Propagation& p, nb::list start) {
            if (nb::len(start) != p.rows()) throw std::invalid_argument("the bands of every spin and k-point");
            double out = 0.0;
            for (std::size_t r = 0; r < p.rows(); ++r) {
                if (p.bands(r).size() == 0) continue;
                auto c = nb::cast<Coefficients>(start[r]);
                if (c.size() != p.bands(r).size()) throw std::invalid_argument("bands of other plane waves or counts");
                DeviceArray<Complex> held;
                held.upload(as_device(c.data()), c.size());
                out += p.excited(r, held.data());
            }
            return p.over_processes(out);
        })
        // hartree and hartree / bohr
        .def("measure", [](mdapy::dft::Propagation& p, bool forces, bool momentum, bool motion) {
            mdapy::dft::PropagationEnergies e;
            {
                nb::gil_scoped_release release;
                e = p.measure(forces, momentum, motion);
            }
            nb::dict out;
            out["energy"] = e.energy;
            out["one_electron"] = e.one_electron;
            out["hartree"] = e.hartree;
            out["xc"] = e.xc;
            out["ewald"] = e.ewald;
            out["electrons"] = e.electrons;
            out["norm_error"] = e.norm_error;
            if (forces) out["forces"] = array_of(e.forces, {e.forces.size() / 3, 3});
            if (motion) out["motion"] = array_of(e.motion, {e.motion.size() / 3, 3});
            if (momentum) out["momentum"] = array_of(std::vector<double>{e.momentum[0], e.momentum[1], e.momentum[2]}, {3});
            return out;
        }, nb::arg("forces") = true, nb::arg("momentum") = false, nb::arg("motion") = false)
        .def_prop_ro("time", &mdapy::dft::Propagation::time)
        .def_prop_ro("applications", &mdapy::dft::Propagation::applications)
        .def_prop_ro("density", [](mdapy::dft::Propagation& p) {  // (spins, points)
            const auto& n = p.density();
            const std::size_t points = p.points();
            return array_of(n, {n.size() / points, points});
        })
        .def_prop_ro("rows", &mdapy::dft::Propagation::rows)
        // the bands of a spin and k-point, (count, plane waves)
        .def("bands", [](const mdapy::dft::Propagation& p, std::size_t row) {
            const std::size_t n = p.plane_waves(row), count = p.bands(row).size() / std::max<std::size_t>(n, 1);
            std::complex<double>* out = nullptr;
            auto result = new_array<std::complex<double>>({count, n}, out);
            p.bands(row).download(reinterpret_cast<Complex*>(out), p.bands(row).size());
            return result;
        })
        // (V_Hxc (known, values), the step behind them), for restore
        .def_prop_ro("history", [](const mdapy::dft::Propagation& p) {
            const auto h = p.history();
            const std::size_t known = static_cast<std::size_t>(p.known());
            return nb::make_tuple(array_of(h, {known, h.size() / known}), p.history_step());
        })
        .def("restore", [](mdapy::dft::Propagation& p, double time, double step, Rows history) {
            p.restore(time, step, static_cast<int>(history.shape(0)),
                      std::vector<double>(history.data(), history.data() + history.size()));
        });

    // The response of the random-phase approximation and the exact exchange
    // (dft/response/rpa.h): a, grid, cutoff, the species and the atoms as
    // Hamiltonian takes them, potential (spins, n1, n2, n3) in hartree; points
    // of the mesh by their indices, int32, and shifts (pairs, 3) int32.
    nb::class_<mdapy::dft::Rpa> response(m, "Rpa");
    bind_response(response);
    response
        // the bands kept of a slot, (bands, plane waves)
        .def("bands", [](const mdapy::dft::Rpa& r, std::size_t slot, std::size_t waves) {
            const auto c = r.bands(slot);
            std::complex<double>* out = nullptr;
            auto result = new_array<std::complex<double>>({c.size() / std::max<std::size_t>(waves, 1), waves}, out);
            std::copy_n(reinterpret_cast<const std::complex<double>*>(c.data()), c.size(), out);
            return result;
        })
        .def("exchange", [](mdapy::dft::Rpa& r, int spin, Kinds first, Kinds second, Integers3 shifts) {
            const Int3 g = r.exchange_grid();
            const auto moved = triples_of(shifts);
            std::vector<double> s;
            {
                nb::gil_scoped_release released;
                s = r.exchange(spin, std::span(first.data(), first.size()), std::span(second.data(), second.size()),
                               moved);
            }
            return array_of(s, {static_cast<std::size_t>(g[0]), static_cast<std::size_t>(g[1]),
                                static_cast<std::size_t>(g[2])});
        })
        // X of each frequency, (frequencies, size, size), stored by columns: element (f, j, i) is X_ij
        .def("matrices", [](const mdapy::dft::Rpa& r) {
            const auto x = r.matrices();
            const std::size_t n = r.size();
            std::complex<double>* out = nullptr;
            auto result = new_array<std::complex<double>>({x.size() / (n * n), n, n}, out);
            std::copy_n(reinterpret_cast<const std::complex<double>*>(x.data()), x.size(), out);
            return result;
        })
        .def("set_matrices", [](mdapy::dft::Rpa& r, nb::ndarray<const std::complex<double>, nb::ndim<3>, nb::c_contig,
                                                               nb::device::cpu> x) {
            r.set_matrices(std::span(as_device(x.data()), x.size()));
        })
        .def_prop_ro("transitions", [](const mdapy::dft::Rpa& r) {
            return array_of(std::vector<double>(r.transitions().begin(), r.transitions().end()), {3, 3});
        })
        // (ln det, trace), each (cutoffs, frequencies), and of q = 0 the
        // matrices of the first rows, screened and bare, (cutoffs, frequencies, 3, 3)
        .def("determinants", [](mdapy::dft::Rpa& r, Kinds counts, Rows windows, Kinds chosen) {
            mdapy::dft::RpaDeterminants d;
            {
                nb::gil_scoped_release released;
                d = r.determinants(std::span(counts.data(), counts.size()), std::span(windows.data(), windows.size()),
                                   std::span(chosen.data(), chosen.size()));
            }
            const std::size_t c = counts.size(), f = chosen.size(), h = d.head.empty() ? 0 : 3;
            return nb::make_tuple(array_of(d.logarithm, {c, f}), array_of(d.trace, {c, f}),
                                  array_of(d.head, {c, f, h, h}), array_of(d.bare, {c, f, h, h}));
        })
        // pairs: (pairs, rows), the rows of an augmentation by columns
        .def(
            "begin_spectrum",
            [](mdapy::dft::Rpa& r, Integers3 components, Doubles1 nodes, nb::object pairs) {
                std::span<const Complex> rows;
                if (!pairs.is_none()) {
                    const auto given = nb::cast<Coefficients>(pairs);
                    rows = {as_device(given.data()), given.size()};
                }
                r.begin_spectrum(triples_of(components), {nodes.data(), nodes.data() + nodes.size()}, rows);
            },
            nb::arg("components"), nb::arg("nodes"), nb::arg("pairs").none() = nb::none())
        .def("set_augmentation", [](mdapy::dft::Rpa& r, Doubles1 overlaps, Rows strengths, Kinds left, Kinds right) {
            r.set_augmentation({overlaps.data(), overlaps.data() + overlaps.size()}, spins_of(strengths),
                               std::span(left.data(), left.size()), std::span(right.data(), right.size()));
        })
        .def("set_slopes", [](mdapy::dft::Rpa& r, std::size_t slot, Doubles1 slopes) {
            r.set_slopes(slot, std::span(slopes.data(), slopes.size()));
        })
        // functions (components, operators) and pairs (pairs of projectors, operators); transverse()
        // is then X (operators, operators) by columns
        .def("begin_transverse", [](mdapy::dft::Rpa& r, Integers3 components, Coefficients functions, Coefficients pairs) {
            if (functions.shape(0) != components.shape(0) || (pairs.size() > 0 && pairs.shape(1) != functions.shape(1)))
                throw std::invalid_argument("a row of the operators for each component and each pair");
            r.begin_transverse(triples_of(components), std::span(as_device(functions.data()), functions.size()),
                               std::span(as_device(pairs.data()), pairs.size()));
        })
        .def("add_transverse", [](mdapy::dft::Rpa& r, Kinds first, Kinds second, Integers3 shifts, Doubles1 scales) {
            const auto moved = triples_of(shifts);
            nb::gil_scoped_release released;
            r.add_transverse(std::span(first.data(), first.size()), std::span(second.data(), second.size()), moved,
                             std::span(scales.data(), scales.size()));
        })
        .def("transverse", [](const mdapy::dft::Rpa& r) {
            const auto x = r.matrices();
            const auto n = static_cast<std::size_t>(std::llround(std::sqrt(static_cast<double>(x.size()))));
            std::complex<double>* out = nullptr;
            auto result = new_array<std::complex<double>>({n, n}, out);
            std::copy_n(reinterpret_cast<const std::complex<double>*>(x.data()), x.size(), out);
            return result;
        })
        .def("add_spectrum", [](mdapy::dft::Rpa& r, int spin, Kinds first, Kinds second, Integers3 shifts,
                                Doubles1 scales) {
            const auto moved = triples_of(shifts);
            nb::gil_scoped_release released;
            r.add_spectrum(spin, std::span(first.data(), first.size()), std::span(second.data(), second.size()), moved,
                           std::span(scales.data(), scales.size()));
        })
        // the sums of the nodes by the rows of coefficients (rows, nodes), (rows, size, size) by columns
        .def("combine", [](mdapy::dft::Rpa& r, nb::ndarray<const std::complex<double>, nb::ndim<2>, nb::c_contig,
                                                          nb::device::cpu> coefficients) {
            std::vector<Complex> x;
            {
                nb::gil_scoped_release released;
                x = r.combine(std::span(as_device(coefficients.data()), coefficients.size()));
            }
            std::complex<double>* out = nullptr;
            auto result = new_array<std::complex<double>>({coefficients.shape(0), r.size(), r.size()}, out);
            std::copy_n(reinterpret_cast<const std::complex<double>*>(x.data()), x.size(), out);
            return result;
        })
        .def("curvature", [](mdapy::dft::Rpa& r, std::size_t slot, int spin, std::array<double, 3> k) {
            const auto sum = r.curvature(slot, spin, Vec3{k[0], k[1], k[2]});
            return array_of(std::vector<double>(sum.begin(), sum.end()), {3, 3});
        });

    // the same of Gamma alone, in real arithmetic (dft/response/gamma_rpa.h)
    nb::class_<mdapy::dft::GammaRpa> real(m, "GammaRpa");
    bind_response(real);
    real
        // real, (frequencies + 2 others, size, size)
        .def("matrices", [](const mdapy::dft::GammaRpa& r) {
            const auto x = r.matrices();
            const std::size_t n = r.size();
            return array_of(x, {x.size() / (n * n), n, n});
        })
        .def("set_matrices", [](mdapy::dft::GammaRpa& r, nb::ndarray<const double, nb::ndim<3>, nb::c_contig,
                                                                    nb::device::cpu> x) {
            r.set_matrices(std::span(x.data(), x.size()));
        });

    // the coefficients of the second-order extrapolation from the positions
    // (n, 3) in fractions of the cell (3, 3) at the last three steps and the next
    m.def("extrapolation_coefficients", [](Rows before_last, Rows last, Rows now, Rows next, Rows cell) {
        auto atoms = [](Rows r) {
            std::vector<mdapy::dft::Vec3> v(r.shape(0));
            if (r.shape(1) != 3) throw std::invalid_argument("positions of shape (n, 3)");
            for (std::size_t i = 0; i < v.size(); ++i) v[i] = {r(i, 0), r(i, 1), r(i, 2)};
            return v;
        };
        if (cell.shape(0) != 3 || cell.shape(1) != 3) throw std::invalid_argument("a cell of shape (3, 3)");
        const auto lattice = mdapy::dft::Lattice::from_rows(cell.data());
        const auto ab = mdapy::dft::extrapolation_coefficients(atoms(before_last), atoms(last), atoms(now),
                                                               atoms(next), lattice);
        return nb::make_tuple(ab[0], ab[1]);
    });

    // the orbital-free DFT (dft/orbital_free/orbital_free.h)
    mdapy::bindings::bind_orbital_free<&mdapy::dft::orbital_free::make_orbital_free>(m, &functional_of);
}
