# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""A fixed total moment of collinear spins on the GPU: the electrons of spin
up and down each with their own Fermi level. The occupations are those of
each spin alone; a free moment keeps its one level and its occupations; at
the moment a free field reaches, the fixed one is that field, with equal
levels; the derivative of the free energy by the moment is half the
difference of the levels (iron, every smearing, norm-conserving and PAW,
DFT+U and r2SCAN), and that by the electrons their mean; the forces and the
stress are the derivatives of the energy at that moment; fixed occupations
fill whole bands of each spin, and a spin may hold no electrons; the symmetry
of the crystal, a state kept and HSE06 change nothing. Against Quantum
ESPRESSO's tot_magnetization run live: iron at three moments
(norm-conserving and PAW), the oxygen molecule as a triplet and without a
moment, and a nitrogen atom in 64 sites of diamond. The calculator: what it
records, the bands at its density, and what it refuses."""

import io
import json
import os
import shutil
import warnings

import numpy as np
import pytest

import mdapy
from mdapy.calculators import DFT
from mdapy.calculators._dft import calculator, paw, scf
from mdapy.calculators._dft.calculator import BOHR, HARTREE
from mdapy.calculators._dft.upf import read_upf
from mdapy.errors import InvalidParameter

from dft import espresso, gpu, paw_reference

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

SMEARINGS = ["gaussian", "fermi-dirac", "methfessel-paxton", "marzari-vanderbilt"]
TIGHT = dict(density_tolerance=1e-13, energy_tolerance=1e-12)
PAW = "pslibrary/Fe.pbe-spn-kjpaw_psl.1.0.0.UPF"


def bcc(a=2.87):
    h = a / 2 / BOHR
    return np.array([[-h, h, h], [h, -h, h], [h, h, -h]])


def iron(name="Fe_std.upf", cutoff=20.0, **options):
    """bcc iron on 4 x 4 x 4 k-points, a first moment of 2.5."""
    pp = read_upf(espresso.pseudo(name))
    settings = dict(kgrid=(4, 4, 4), smearing="gaussian", sigma=0.01, functional="pbe_pw",
                    magmoms=[2.5], symmetry=False, stress=False, **TIGHT)  # fmt: skip
    if pp.ultrasoft:
        settings["density_cutoff"] = 8 * cutoff
    settings.update(options)
    return scf.run(bcc(), [[0, 0, 0]], [0], [pp], cutoff, **settings)


def held(r, spin):
    """The electrons of a spin in the bands of a result."""
    return float(np.sum(np.asarray(r["weights"])[:, None] * r["occupations"][spin]))


@pytest.mark.parametrize("smearing", SMEARINGS)
def test_each_spin_fills_its_bands_to_its_own_level(smearing):
    """The occupations of each spin are those of its eigenvalues alone with
    its electrons, the term of the smearing the sum of both, and the
    magnetization of the density the moment given: of every step, so that a
    field need not converge for it."""
    moment = 1.7
    r = iron(total_magnetization=moment, smearing=smearing, max_iterations=4)
    electrons, weights = r["electrons"], np.ascontiguousarray(r["weights"])
    entropy = 0.0
    for spin, sign in enumerate((1.0, -1.0)):
        count = 0.5 * (electrons + sign * moment)
        f, level, part, _ = _dft.occupy(
            np.ascontiguousarray(r["eigenvalues"][spin]), weights, count, 1.0, smearing, 0.01
        )  # fmt: skip
        assert np.array_equal(r["occupations"][spin], f)
        assert r["spin_fermi_levels"][spin] == level
        assert held(r, spin) == pytest.approx(count, abs=1e-12)
        entropy += part
    assert r["entropy"] == pytest.approx(entropy, abs=1e-14)
    assert r["fermi"] == pytest.approx(np.mean(r["spin_fermi_levels"]), abs=1e-15)
    assert r["lowest_empty"] == r["fermi"]
    np.testing.assert_allclose(r["magnetizations"], moment, atol=1e-10)
    assert r["magnetization"] == pytest.approx(moment, abs=1e-10)


def test_a_free_moment_keeps_its_one_level():
    """Without total_magnetization the occupations are those of one level
    over both spins, bit for bit, the result holds no levels of the spins,
    and a second run gives the same numbers."""
    free = iron(stress=True)
    assert free["converged"] and "spin_fermi_levels" not in free
    rows = np.ascontiguousarray(free["eigenvalues"].reshape(-1, free["bands"]))
    weights = np.tile(free["weights"], 2)
    f, level, entropy, empty = _dft.occupy(
        rows, weights, free["electrons"], 1.0, "gaussian", 0.01
    )
    assert np.array_equal(free["occupations"].reshape(rows.shape), f)
    assert (free["fermi"], free["entropy"], free["lowest_empty"]) == (level, entropy, empty)  # fmt: skip
    again = iron(stress=True)
    for key in ("energy", "energies", "eigenvalues", "occupations", "density",
                "forces", "strain_derivative", "fermi_levels", "magnetizations"):  # fmt: skip
        assert np.array_equal(free[key], again[key]), key


def test_the_moment_of_the_free_field_gives_that_field():
    """Held at the moment the free field reaches: its energy, its density and
    its stress, and both levels at its Fermi level."""
    free = iron(stress=True)
    fixed = iron(stress=True, total_magnetization=float(free["magnetization"]))
    assert fixed["converged"]
    assert 2.0 < free["magnetization"] < 2.3
    assert fixed["energy"] == pytest.approx(free["energy"], abs=1e-10)
    np.testing.assert_allclose(fixed["spin_fermi_levels"], free["fermi"], atol=1e-7)
    assert fixed["fermi"] == pytest.approx(free["fermi"], abs=1e-7)
    np.testing.assert_allclose(fixed["density"], free["density"], atol=1e-6)
    np.testing.assert_allclose(
        fixed["strain_derivative"], free["strain_derivative"], atol=5e-7
    )
    occupied = free["occupations"] > 1e-6
    np.testing.assert_allclose(
        fixed["eigenvalues"][..., : free["bands"]][occupied],
        free["eigenvalues"][occupied],
        atol=1e-7,
    )


def derivative(energy, at, step=0.01):
    """dE/dx of energy(x) at x: central differences of step and step / 2,
    extrapolated to the fourth order."""

    def central(d):
        return (energy(at + d) - energy(at - d)) / (2 * d)

    return (4 * central(0.5 * step) - central(step)) / 3


def options_of(case):
    if case in ("paw", "paw of the local density"):
        return dict(name=PAW, cutoff=15.0, functional="pbe_pw" if case == "paw" else "lda_pw")  # fmt: skip
    if case == "ultrasoft":
        return dict(name="pslibrary/Fe.pbe-spn-rrkjus_psl.1.0.0.UPF", cutoff=15.0)
    if case == "hubbard":
        return dict(hubbard={0: ("3D", 0.1)})
    if case == "r2scan":
        return dict(functional="r2scan", kgrid=(3, 3, 3))
    return dict(smearing=case)


@pytest.mark.parametrize("moment", [1.5, 2.0, 2.5])
@pytest.mark.parametrize("case", ["gaussian", "fermi-dirac"])
def test_the_levels_part_by_twice_the_derivative_of_the_energy(case, moment):
    """dF/dM = (mu_up - mu_down) / 2 at a fixed number of electrons: below the
    moment of the free field the energy falls with the moment and the level
    of spin up lies below that of spin down, above it the other way."""
    options = options_of(case)
    r = iron(total_magnetization=moment, **options)
    assert r["converged"]
    up, down = r["spin_fermi_levels"]
    slope = derivative(
        lambda m: iron(total_magnetization=m, **options)["energy"], moment
    )
    assert 0.5 * (up - down) == pytest.approx(slope, abs=1e-8)
    assert abs(slope) > 1e-4 and (slope < 0) == (moment < 2.12)


@pytest.mark.parametrize(
    "case",
    ["ultrasoft", "paw", "paw of the local density", "hubbard", "r2scan",
     "methfessel-paxton", "marzari-vanderbilt"],
)  # fmt: skip
def test_the_derivative_with_other_fields(case):
    """The same of an ultrasoft pseudopotential, a PAW dataset, DFT+U, r2SCAN
    and the other smearings. With PAW and a gradient correction the two part
    by 8e-8 hartree per Bohr magneton, 1e-5 of the derivative: the one-center
    potentials on the radial grids are not the derivative of the one-center
    energy to the last digits, which the local density shows, exact there."""
    options = options_of(case)
    r = iron(total_magnetization=1.8, **options)
    assert r["converged"]
    up, down = r["spin_fermi_levels"]
    # with U the curve bends more: a shorter step
    step = 0.005 if case == "hubbard" else 0.01
    slope = derivative(
        lambda m: iron(total_magnetization=m, **options)["energy"], 1.8, step
    )
    assert 0.5 * (up - down) == pytest.approx(
        slope, abs=2e-7 if case == "paw" else 1e-8
    )
    assert abs(slope) > 1e-4


@pytest.mark.parametrize("smearing", SMEARINGS)
def test_the_free_energy_of_the_bands_by_the_electrons_and_the_moment(smearing):
    """Of levels given, the band free energy sum f e - TS of both spins: its
    derivative by the electrons at a fixed moment is the mean of the two
    levels, the scalar Fermi level, and that by the moment half their
    difference."""
    weights = np.tile(np.full(4, 0.25), 2)
    values = np.sort(np.random.default_rng(0).uniform(-1.0, 1.0, (8, 12)), axis=1)

    def occupied(electrons, moment):
        return _dft.occupy_fixed_moment(values, weights, electrons, moment, smearing, 0.05)  # fmt: skip

    def free_energy(electrons, moment):
        f, _, entropy, _, _ = occupied(electrons, moment)
        return float(np.sum(weights[:, None] * f * values) + entropy)

    _, level, _, _, (up, down) = occupied(9.0, 2.0)
    assert level == 0.5 * (up + down)
    by_electrons = derivative(lambda n: free_energy(n, 2.0), 9.0, 1e-3)
    by_moment = derivative(lambda m: free_energy(9.0, m), 2.0, 1e-3)
    assert level == pytest.approx(by_electrons, abs=1e-9)
    assert 0.5 * (up - down) == pytest.approx(by_moment, abs=1e-9)


def test_forces_and_stress_are_the_derivatives_at_the_moment():
    """Two atoms of iron in a sheared cell held at 4.4 Bohr magnetons: the
    force on an atom and the strain derivative against differences of the
    energy at that moment."""
    pp = read_upf(espresso.pseudo("Fe_std.upf"))
    a = 2.87 / BOHR
    cell = np.diag([a, a, a]) @ np.array([[1.01, 0.02, 0.0], [0.02, 0.98, 0.01], [0.0, 0.01, 1.0]])  # fmt: skip
    positions = np.array([[0.02, 0.01, -0.01], [0.5, 0.5, 0.5]])
    options = dict(kgrid=(2, 2, 2), smearing="gaussian", sigma=0.01, functional="pbe_pw",
                   magmoms=[2.5, 2.5], total_magnetization=4.4, symmetry=False,
                   density_tolerance=1e-15, energy_tolerance=1e-13)  # fmt: skip
    r = scf.run(cell, positions, [0, 0], [pp], 16.0, **options)
    assert r["converged"] and r["magnetization"] == pytest.approx(4.4, abs=1e-10)
    raw = r["forces"] + r["net_force"]
    assert np.abs(raw).max() > 1e-3

    def moved(d):
        def energy(step):
            x = positions.copy()
            x[0] += step * np.linalg.inv(cell)[d]
            return scf.run(cell, x, [0, 0], [pp], 16.0, **options, stress=False)["energy"]  # fmt: skip

        return energy

    for d in (0, 2):
        assert raw[0, d] == pytest.approx(-derivative(moved(d), 0.0, 2e-3), abs=2e-8)

    def strained(i, j):
        def energy(step):
            e = np.zeros((3, 3))
            e[i, j] += 0.5 * step
            e[j, i] += 0.5 * step
            return scf.run(cell @ (np.eye(3) + e), positions, [0, 0], [pp], 16.0,
                           grid=r["grid"], smooth_grid=r["smooth_grid"], basis_cell=cell,
                           stress=False, **options)["energy"]  # fmt: skip

        return energy

    for i, j in ((0, 0), (1, 2)):
        assert r["strain_derivative"][i, j] == pytest.approx(
            derivative(strained(i, j), 0.0, 4e-4), abs=1e-7
        )


def oxygen(**options):
    """The oxygen molecule in a box at Gamma."""
    pp = read_upf(espresso.pseudo("O_std.upf"))
    cell = np.diag([10.0, 9.0, 9.5])
    positions = np.array([[0.4, 0.5, 0.5], [0.4 + 2.28 / 10.0, 0.51, 0.5]])
    settings = dict(functional="pbe_pw", symmetry=False, density_tolerance=1e-13,
                    energy_tolerance=1e-11)  # fmt: skip
    settings.update(options)
    return scf.run(cell, positions, [0, 0], [pp], 25.0, **settings)


def test_fixed_occupations_fill_whole_bands_of_each_spin():
    """The triplet of oxygen without a smearing: seven bands of spin up and
    five of spin down; its level the highest of the bands that hold electrons,
    and the energy that of a narrow smearing."""
    r = oxygen(smearing="fixed", total_magnetization=2.0, magmoms=[1.0, 1.0])
    assert r["converged"] and r["magnetization"] == pytest.approx(2.0, abs=1e-10)
    f = r["occupations"][:, 0]
    assert np.array_equal(f[0], np.arange(r["bands"]) < 7)
    assert np.array_equal(f[1], np.arange(r["bands"]) < 5)
    e = r["eigenvalues"][:, 0]
    np.testing.assert_array_equal(r["spin_fermi_levels"], [e[0, 6], e[1, 4]])
    assert r["fermi"] == max(e[0, 6], e[1, 4])
    assert r["lowest_empty"] == min(e[0, 7], e[1, 5])
    assert r["entropy"] == 0.0
    smeared = oxygen(smearing="gaussian", sigma=0.002, total_magnetization=2.0, magmoms=[1.0, 1.0])  # fmt: skip
    assert smeared["energy"] == pytest.approx(r["energy"], abs=1e-9)
    np.testing.assert_allclose(smeared["forces"], r["forces"], atol=1e-7)
    # each level of the smearing in the gap of its spin
    for spin, last in ((0, 6), (1, 4)):
        assert e[spin, last] < smeared["spin_fermi_levels"][spin] < e[spin, last + 1]
    # without first moments the moment starts spread over the atoms
    spread = oxygen(smearing="fixed", total_magnetization=2.0)
    assert spread["energy"] == pytest.approx(r["energy"], abs=1e-9)


def test_no_moment_is_two_spins_alike():
    """A moment of zero held without magmoms is two spins of as many
    electrons, the same field as from first moments of zero, both spins alike
    and their levels equal; first moments of opposite signs break the symmetry
    of the spins at the same moment, lower in energy for two atoms far apart."""
    options = dict(smearing="gaussian", sigma=0.01, total_magnetization=0.0,
                   density_tolerance=1e-11)  # fmt: skip
    r = oxygen(**options)
    assert r["converged"] and r["spins"] == 2
    assert r["magnetization"] == pytest.approx(0.0, abs=1e-10)
    assert r["absolute_magnetization"] < 1e-4
    up, down = r["spin_fermi_levels"]
    assert up == pytest.approx(down, abs=1e-7)
    np.testing.assert_allclose(r["eigenvalues"][0, :, :7], r["eigenvalues"][1, :, :7], atol=1e-6)  # fmt: skip
    zeros = oxygen(magmoms=[0.0, 0.0], **options)
    assert np.array_equal(zeros["energy"], r["energy"])
    # two hydrogen atoms far apart: an electron of each spin on its own atom
    pp = read_upf(espresso.pseudo("H_std.upf"))
    box, sites = np.diag([12.0, 8.0, 8.5]), [[0.25, 0.5, 0.5], [0.75, 0.5, 0.5]]
    common = dict(smearing="gaussian", sigma=0.005, functional="pbe_pw", symmetry=False,
                  total_magnetization=0.0, density_tolerance=1e-12, energy_tolerance=1e-11)  # fmt: skip
    alike = scf.run(box, sites, [0, 0], [pp], 15.0, **common)
    broken = scf.run(box, sites, [0, 0], [pp], 15.0, magmoms=[1.0, -1.0], **common)
    assert broken["converged"] and broken["spins"] == 2 and alike["spins"] == 2
    assert alike["absolute_magnetization"] < 1e-4
    assert abs(broken["magnetization"]) < 1e-10
    assert broken["absolute_magnetization"] > 1.5
    assert broken["energy"] < alike["energy"] - 1e-3
    # whole bands of both spins alike: in a crystal the energy of fixed
    # occupations without spin, and its highest filled band the level of both
    pp = read_upf(espresso.pseudo("Si_std.upf"))
    h = 5.431 / 2 / BOHR
    cell, sites = [[0, h, h], [h, 0, h], [h, h, 0]], [[0, 0, 0], [0.26, 0.25, 0.24]]
    whole = [scf.run(cell, sites, [0, 0], [pp], 8.0, kgrid=(2, 2, 2), **more)
             for more in ({}, {"total_magnetization": 0.0})]  # fmt: skip
    assert whole[1]["spins"] == 2
    assert whole[1]["energy"] == pytest.approx(whole[0]["energy"], abs=1e-9)
    np.testing.assert_allclose(
        whole[1]["spin_fermi_levels"], whole[0]["fermi"], atol=1e-6
    )


def test_a_spin_without_electrons():
    """A hydrogen atom of one electron of spin up: the bands of spin down
    empty and without a level, the Fermi level that of spin up."""
    pp = read_upf(espresso.pseudo("H_std.upf"))
    common = dict(smearing="gaussian", sigma=0.01, functional="pbe_pw", symmetry=False,
                  density_tolerance=1e-12, energy_tolerance=1e-11, preconditioner="ldos")  # fmt: skip
    r = scf.run(np.diag([8.0, 8.5, 9.0]), [[0.5, 0.5, 0.5]], [0], [pp], 15.0,
                total_magnetization=1.0, **common)  # fmt: skip
    assert r["converged"]
    assert held(r, 0) == pytest.approx(1.0, abs=1e-12)
    assert not r["occupations"][1].any()
    up, down = r["spin_fermi_levels"]
    assert np.isnan(down) and r["fermi"] == up
    assert r["magnetization"] == pytest.approx(1.0, abs=1e-10)
    assert r["absolute_magnetization"] == pytest.approx(1.0, abs=1e-6)
    opposite = scf.run(np.diag([8.0, 8.5, 9.0]), [[0.5, 0.5, 0.5]], [0], [pp], 15.0,
                       total_magnetization=-1.0, **common)  # fmt: skip
    assert opposite["energy"] == pytest.approx(r["energy"], abs=1e-9)
    assert np.isnan(opposite["spin_fermi_levels"][0])
    assert opposite["spin_fermi_levels"][1] == pytest.approx(up, abs=1e-7)


def test_the_symmetry_of_the_crystal_changes_nothing():
    plain = iron(total_magnetization=1.8, stress=True)
    symmetric = iron(total_magnetization=1.8, stress=True, symmetry=True)
    assert symmetric["operations"] == 48 and len(symmetric["kpoints"]) < len(plain["kpoints"])  # fmt: skip
    assert symmetric["energy"] == pytest.approx(plain["energy"], abs=1e-9)
    np.testing.assert_allclose(
        symmetric["spin_fermi_levels"], plain["spin_fermi_levels"], atol=1e-7
    )
    np.testing.assert_allclose(
        symmetric["strain_derivative"], plain["strain_derivative"], atol=5e-7
    )
    assert symmetric["magnetization"] == pytest.approx(1.8, abs=1e-10)


def test_a_state_kept_goes_on_at_another_moment():
    """The bands and the density of a field at one moment start that at
    another, which ends where a field from the free atoms does."""
    state = _dft.State()
    first = iron(total_magnetization=1.8, state=state)
    assert first["converged"] and not first["restarted"]
    second = iron(total_magnetization=2.0, state=state)
    cold = iron(total_magnetization=2.0)
    assert second["restarted"] and second["converged"]
    assert second["energy"] == pytest.approx(cold["energy"], abs=1e-10)
    np.testing.assert_allclose(
        second["spin_fermi_levels"], cold["spin_fermi_levels"], atol=1e-7
    )
    assert second["magnetization"] == pytest.approx(2.0, abs=1e-10)


def test_the_bands_hold_the_spin_with_more_electrons():
    """By default as many bands as twice the electrons of spin up take
    without spin, and of a free moment those of the spin with more at first
    (2.5 Bohr magnetons), and four; too few bands given are refused."""
    free, fixed = iron(max_iterations=1), iron(max_iterations=1, total_magnetization=6.0)  # fmt: skip
    assert free["bands"] == 14 and fixed["bands"] == 15
    fixed = iron(max_iterations=1, total_magnetization=-6.0)
    assert fixed["bands"] == 15 and held(fixed, 1) == pytest.approx(11.0, abs=1e-12)
    with pytest.raises(ValueError, match="the bands cannot hold the electrons"):
        iron(max_iterations=1, total_magnetization=6.0, bands=10)
    assert _dft.occupy_fixed_moment is not None
    with pytest.raises(ValueError, match=r"\(2, k-points, bands\)"):
        _dft.occupy_fixed_moment(np.zeros((3, 4)), np.ones(3), 2.0, 0.0, "gaussian", 0.1)  # fmt: skip
    with pytest.raises(ValueError, match="a weight for every k-point"):
        _dft.occupy_fixed_moment(np.zeros((2, 4)), np.ones(3), 2.0, 0.0, "gaussian", 0.1)  # fmt: skip
    with pytest.raises(ValueError, match="at most the electrons"):
        _dft.occupy_fixed_moment(np.zeros((2, 4)), np.ones(2), 2.0, 3.0, "gaussian", 0.1)  # fmt: skip


def test_the_hybrid_takes_the_moment():
    """HSE06 of triplet oxygen, whose free field has two Bohr magnetons with a
    gap of both spins: held at two, the same energy and forces, each level in
    the gap of its spin; and whole bands of each spin without a smearing."""
    options = dict(functional="hse", gamma=True, stress=False, magmoms=[1.0, 1.0],
                   energy_tolerance=1e-10)  # fmt: skip
    free = oxygen(smearing="gaussian", sigma=0.005, **options)
    fixed = oxygen(smearing="gaussian", sigma=0.005, total_magnetization=2.0, **options)
    whole = oxygen(smearing="fixed", total_magnetization=2.0, **options)
    assert free["converged"] and fixed["converged"] and whole["converged"]
    assert free["magnetization"] == pytest.approx(2.0, abs=1e-8)
    for r in (fixed, whole):
        assert r["hybrid_steps"] >= 1
        assert r["energy"] == pytest.approx(free["energy"], abs=1e-8)
        np.testing.assert_allclose(r["forces"], free["forces"], atol=2e-6)
        np.testing.assert_allclose(
            r["exchange_energy"], free["exchange_energy"], atol=1e-7
        )
    e = fixed["eigenvalues"][:, 0]
    for spin, last in ((0, 6), (1, 4)):
        assert e[spin, last] < fixed["spin_fermi_levels"][spin] < e[spin, last + 1]


# against Quantum ESPRESSO's tot_magnetization


def against_pw(cell, positions, symbols, files, cutoff, kgrid, smearing, sigma, moment,
               magmoms=None, dual=4.0, threads=8, tolerance=1e-14, energy=2e-7, levels=2e-6,
               **options):  # fmt: skip
    """pw.x with tot_magnetization and the field of MDAPY on its grids: both
    results, their energies within ``energy`` (hartree per atom) and their
    occupied levels within ``levels`` (hartree)."""
    names = list(files)
    pseudos = [read_upf(files[s]) for s in names]
    kinds = [names.index(s) for s in symbols]
    kpoints, weights = _dft.monkhorst_pack(list(kgrid), [0.0, 0.0, 0.0], True)
    extra = f"tot_magnetization = {moment:.12f}, ecutrho = {2 * dual * cutoff:.10f}"
    if magmoms is None:
        extra = "nspin = 2, " + extra
    qe = espresso.run(
        cell, positions, symbols, files, cutoff, kpoints, weights, smearing, sigma,
        conv_thr=1e-12, magmoms=magmoms, beta=0.3, maxstep=400, threads=threads,
        extra=", " + extra if magmoms is not None else extra,
    )  # fmt: skip
    ours = scf.run(
        cell, positions, kinds, pseudos, cutoff, kgrid=kgrid, smearing=smearing,
        sigma=sigma, functional="pbe_pw", grid=qe["grid"], smooth_grid=qe["smooth_grid"],
        density_cutoff=dual * cutoff, magmoms=magmoms, total_magnetization=moment,
        density_tolerance=tolerance, energy_tolerance=1e-12, symmetry=False, **options,
    )  # fmt: skip
    assert ours["converged"] and ours["spins"] == 2
    # pw.x's PBE with spin takes a rounded gamma, in the spheres of PAW too
    gamma = espresso.rounded_gamma(ours, cell, positions, kinds, pseudos, dual * cutoff)
    for pp in pseudos:
        if pp.paw is not None:
            gamma += paw_reference.rounded_gamma(
                paw.onecenter(pp, True), ours["becsum"]
            )
    n = len(symbols)
    assert ours["energy"] + gamma == pytest.approx(qe["energy"], abs=energy * n)
    assert ours["magnetization"] == pytest.approx(qe["magnetization"], abs=1e-8)
    assert ours["absolute_magnetization"] == pytest.approx(
        qe["absolute_magnetization"], abs=1e-4
    )
    width = qe["eigenvalues"].shape[-1]
    filled = ours["occupations"][..., :width] > 1e-6
    np.testing.assert_allclose(
        ours["eigenvalues"][..., :width][filled], qe["eigenvalues"][filled], atol=levels
    )
    return ours, qe


def levels_agree(ours, qe, atol):
    """The level of each spin against that of pw.x; across a gap, where any
    level between the bands holds the electrons, it lies between the last
    filled and the first empty band of its spin."""
    for s in range(2):
        f, e, level = ours["occupations"][s], ours["eigenvalues"][s], ours["spin_fermi_levels"][s]  # fmt: skip
        if np.all((f < 1e-9) | (f > 1 - 1e-9)):
            assert e[f > 0.5].max() < level < e[f < 0.5].min()
        else:
            assert level == pytest.approx(qe["fermi_levels"][s], abs=atol)


def stress_of(r, cell):
    return -r["strain_derivative"] / abs(np.linalg.det(cell))


@pytest.mark.parametrize("moment", [1.5, 2.0, 2.5])
@pytest.mark.parametrize("kind", ["norm-conserving", "paw"])
def test_iron_against_pw(kind, moment):
    """bcc iron, sheared so that the stress has every component, at three
    moments: the energy, both Fermi levels, the occupied bands and the
    stress."""
    shear = np.array([[1.01, 0.02, 0.0], [0.02, 0.98, 0.01], [0.0, 0.01, 1.0]])
    name, cutoff, dual = ("Fe_std.upf", 20.0, 4.0) if kind == "norm-conserving" else (PAW, 15.0, 8.0)  # fmt: skip
    cell = bcc() @ shear
    ours, qe = against_pw(
        cell, [[0.0, 0.0, 0.0]], ["Fe"], {"Fe": espresso.pseudo(name)}, cutoff,
        (3, 3, 3), "gaussian", 0.01, moment, magmoms=[2.5], dual=dual,
    )  # fmt: skip
    np.testing.assert_allclose(ours["spin_fermi_levels"], qe["fermi_levels"], atol=1e-6)
    # norm-conserving within 1e-7 of 0.045 hartree/bohr^3. Of PAW the diagonal
    # agrees to 3e-9 (the rounded gamma of pw.x, 3e-9, apart) and the shears
    # part by up to 7e-7 of 0.06 (8e-8 with the moment free): differences of
    # MDAPY's own energy lie within 1.5e-7 of its stress there (3e-9 with the
    # local density, whose one-center potentials are exact derivatives)
    np.testing.assert_allclose(
        stress_of(ours, cell),
        qe["stress"],
        atol=2e-7 if kind == "norm-conserving" else 2e-6,
    )


def test_triplet_oxygen_against_pw():
    """The oxygen molecule held at two Bohr magnetons with a smearing and
    with whole bands of each spin: the energy, the levels, the forces and the
    stress. The cutoff of the density is eight times that of the bands: at
    four the core charge rings below zero in the vacuum, by 0.016 electrons,
    where pw.x with two spins leaves the gradient corrections out and MDAPY
    does not (2e-4 hartree; 2e-8 from eight on, what pw.x leaves out below a
    density of 1e-6)."""
    file = espresso.pseudo("O_std.upf")
    cell = np.diag([10.0, 9.0, 9.5])
    positions = np.array([[0.4, 0.5, 0.5], [0.4 + 2.28 / 10.0, 0.51, 0.5]])
    args = (cell, positions, ["O", "O"], {"O": file}, 25.0, (1, 1, 1))
    loose = dict(magmoms=[1.0, 1.0], dual=8.0, tolerance=1e-11, levels=2e-5)
    ours, qe = against_pw(*args, "gaussian", 0.005, 2.0, **loose)
    levels_agree(ours, qe, 2e-5)
    assert np.all(np.abs(ours["occupations"] - 0.5) > 0.5 - 1e-9)  # a gap in both spins
    np.testing.assert_allclose(ours["forces"], qe["forces"], atol=5e-6)
    np.testing.assert_allclose(stress_of(ours, cell), qe["stress"], atol=2e-7)
    whole, qe = against_pw(*args, "fixed", 0.0, 2.0, **loose)
    # the highest filled level of each spin, as pw.x gives them
    np.testing.assert_allclose(
        whole["spin_fermi_levels"], qe["fermi_levels"], atol=2e-5
    )
    assert whole["fermi"] == whole["spin_fermi_levels"].max()
    np.testing.assert_allclose(whole["forces"], qe["forces"], atol=5e-6)
    np.testing.assert_allclose(stress_of(whole, cell), qe["stress"], atol=2e-7)
    assert whole["energy"] == pytest.approx(ours["energy"], abs=1e-9)


def test_oxygen_without_a_moment_against_pw():
    """Held at zero without first moments, with a smearing over the two
    half-filled levels, two spins as pw.x runs them: the energy, the levels,
    the forces and the stress, at the cutoff of the density of the test
    before."""
    file = espresso.pseudo("O_std.upf")
    cell = np.diag([10.0, 9.0, 9.5])
    positions = np.array([[0.4, 0.5, 0.5], [0.4 + 2.28 / 10.0, 0.51, 0.5]])
    ours, qe = against_pw(
        cell, positions, ["O", "O"], {"O": file}, 25.0, (1, 1, 1), "gaussian", 0.01, 0.0,
        tolerance=1e-11, dual=8.0, energy=1e-7, levels=5e-7,
    )  # fmt: skip
    assert ours["absolute_magnetization"] < 1e-4
    np.testing.assert_allclose(ours["spin_fermi_levels"], qe["fermi_levels"], atol=1e-7)
    np.testing.assert_allclose(ours["forces"], qe["forces"], atol=5e-7)
    np.testing.assert_allclose(stress_of(ours, cell), qe["stress"], atol=2e-8)


def nitrogen_in_diamond(tmp_path, repeats=2):
    """A nitrogen atom in place of one carbon of repeats^3 cubic cells of
    diamond, moved along [111] away from one neighbour, as the neutral
    centre relaxes: the cell (bohr), the fractional positions, the symbols and
    the files of both species in one folder."""
    sites = np.array([[0, 0, 0], [0, 2, 2], [2, 0, 2], [2, 2, 0],
                      [1, 1, 1], [1, 3, 3], [3, 1, 3], [3, 3, 1]]) / 4  # fmt: skip
    shifts = np.array(list(np.ndindex(repeats, repeats, repeats)))
    positions = (sites[None] + shifts[:, None]).reshape(-1, 3) / repeats
    positions[0] -= 0.02 / repeats
    symbols = ["N"] + ["C"] * (len(positions) - 1)
    files = {}
    for symbol, name in (("N", "sssp/N.oncvpsp.upf"), ("C", "C_std.upf")):
        files[symbol] = tmp_path / f"{symbol}.upf"
        shutil.copy(espresso.pseudo(name), files[symbol])
    return np.eye(3) * repeats * 3.567 / BOHR, positions, symbols, files


def test_nitrogen_in_diamond_against_pw(tmp_path):
    """The neutral substitutional nitrogen in the cubic cell of diamond of
    eight atoms, one electron more of spin up, with a smearing: the energy,
    the levels, the forces and the stress. (The cell of 64 atoms at Gamma
    agrees alike; it takes pw.x too long for a test.)"""
    cell, positions, symbols, files = nitrogen_in_diamond(tmp_path, 1)
    assert len(symbols) == 8
    ours, qe = against_pw(
        cell, positions, symbols, files, 20.0, (2, 2, 2), "gaussian", 0.005, 1.0
    )
    assert ours["electrons"] == 33.0
    levels_agree(ours, qe, 2e-6)
    np.testing.assert_allclose(ours["forces"], qe["forces"], atol=2e-6)
    np.testing.assert_allclose(stress_of(ours, cell), qe["stress"], atol=2e-7)
    assert np.abs(qe["forces"]).max() > 1e-3


# the calculator


def iron_system(count=1):
    cell = bcc() * BOHR if count == 1 else np.eye(3) * 2.87
    fractions = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]][:count]
    return mdapy.System(
        np.array(fractions) @ cell, mdapy.Box(cell), elements=["Fe"] * count
    )


@pytest.fixture(scope="module")
def folder():
    espresso.pseudo("Fe_std.upf")
    return os.environ["MDAPY_PSEUDO_DIR"]


def dft(folder, **options):
    settings = dict(encut=16 * HARTREE, kpoints=(3, 3, 3), sigma=0.01 * HARTREE,
                    functional="pbe_pw", tolerance=1e-10, pseudopotentials=folder)  # fmt: skip
    settings.update(options)
    return DFT(**settings)


def test_the_calculator_holds_the_moment(folder, tmp_path):
    """Its last computation, its labels, its log and its file hold the moment
    and both levels, in eV; the field is that of the self-consistent run."""
    log = io.StringIO()
    calc = dft(folder, total_magnetization=1.8, log=log)
    system = iron_system()
    result = calc.compute(system, ("energy", "forces", "virial"))
    last = calc.last
    assert last["total_magnetization"] == 1.8
    assert last["magnetization"] == pytest.approx(1.8, abs=1e-10)
    levels = last["fermi_levels"]
    assert levels.shape == (2,) and levels.dtype == np.float64
    assert last["fermi"] == pytest.approx(levels.mean(), abs=1e-12)
    assert not last["moments_lost"]
    np.testing.assert_array_equal(result.info["fermi_levels"], levels)
    assert result.info["dft"]["arguments"]["total_magnetization"] == 1.8
    pp = read_upf(espresso.pseudo("Fe_std.upf"))
    r = scf.run(bcc(), [[0, 0, 0]], [0], [pp], 16.0, kgrid=(3, 3, 3), smearing="gaussian",
                sigma=0.01, functional="pbe_pw", magmoms=[1.8], total_magnetization=1.8,
                beta=0.4, magnetic_beta=1.0, kerker=1.5 * BOHR,
                density_tolerance=1e-10 / HARTREE, energy_tolerance=1e-10 / HARTREE)  # fmt: skip
    assert result.energy == pytest.approx(r["energy"] * HARTREE, abs=1e-7)
    np.testing.assert_allclose(levels, r["spin_fermi_levels"] * HARTREE, atol=1e-5)
    text = log.getvalue()
    assert '"total_magnetization": 1.8' in text
    assert (
        f"total magnetization 1.8 Bohr magnetons, Fermi levels {levels[0]:.6f} eV of "
        f"spin up and {levels[1]:.6f} eV of spin down" in text
    )
    calc.save(tmp_path / "ground.npz")
    saved = np.load(tmp_path / "ground.npz")
    np.testing.assert_array_equal(saved["fermi_levels"], levels)
    assert json.loads(str(saved["parameters"]))["arguments"]["total_magnetization"] == 1.8  # fmt: skip
    # from that file, the same field in fewer steps
    again = dft(folder, total_magnetization=1.8, start=tmp_path / "ground.npz")
    assert again.compute(system).energy == pytest.approx(result.energy, abs=1e-7)
    assert again.last["iterations"] < last["iterations"]
    # a free calculator holds no levels of the spins
    free = dft(folder, magmoms=[2.5])
    info = free.compute(system).info
    assert "fermi_levels" not in free.last and "fermi_levels" not in info
    assert "total_magnetization" not in free.last
    assert info["dft"]["arguments"]["total_magnetization"] is None


def test_the_calculator_goes_on_at_another_moment(folder):
    """restart keeps the state while total_magnetization changes, as a scan
    of the energy over the moment does; first moments given stay the start,
    and those of opposite signs are not counted lost at a moment of zero."""
    calc = dft(folder, total_magnetization=1.8, restart=True)
    system = iron_system()
    calc.compute(system)
    calc.total_magnetization = 2.0
    second = calc.compute(system).energy
    assert calc.last["restarted"] and calc.last["total_magnetization"] == 2.0
    cold = dft(folder, total_magnetization=2.0, magmoms={"Fe": 2.5})
    assert cold.compute(system).energy == pytest.approx(second, abs=1e-7)
    assert cold.last["held_steps"] >= 1


def test_the_bands_at_the_density_of_a_fixed_moment(folder):
    """The pass at the density of the field, at its own k-points: its
    eigenvalues, of both spins."""
    calc = dft(folder, total_magnetization=1.8)
    ground = calc._fixed_density(iron_system())
    assert ground["total_magnetization"] == 1.8
    e = calc._bands(ground, ground["kpoints"], 8)
    assert e.shape == (2, len(ground["kpoints"]), 8)
    r = scf.run(bcc(), [[0, 0, 0]], [0], ground["pseudos"], 16.0, kgrid=(3, 3, 3),
                smearing="gaussian", sigma=0.01, functional="pbe_pw", magmoms=[1.8],
                total_magnetization=1.8, density_tolerance=1e-12, energy_tolerance=1e-11)  # fmt: skip
    # the bands that hold electrons, which the field solves tightly
    filled = r["occupations"][..., :8] > 1e-6
    np.testing.assert_allclose(
        e[filled], r["eigenvalues"][..., :8][filled] * HARTREE, atol=2e-5
    )
    np.testing.assert_allclose(e, r["eigenvalues"][..., :8] * HARTREE, atol=1e-3)


def test_an_electron_temperature_at_a_fixed_moment(folder, monkeypatch):
    """Fermi-Dirac occupations of each spin at its own level, the bands those
    of the spin with more electrons, more solved until the highest is empty."""
    monkeypatch.setattr(calculator, "_hot_bands", lambda *a: 0)
    calc = dft(folder, electron_temperature=6000.0, total_magnetization=2.0, sigma=0.1)
    calc.compute(iron_system())
    assert calc.last["top_occupation"] < 1e-5
    assert calc.last["magnetization"] == pytest.approx(2.0, abs=1e-10)
    assert np.isfinite(calc.last["fermi_levels"]).all()
    free = dft(folder, electron_temperature=6000.0, magmoms=[2.0], sigma=0.1)
    free.compute(iron_system())
    assert calc.last["bands"] >= free.last["bands"]
    # fewer electrons left in the highest band: more bands, counted from
    # the higher of the two levels
    left = 0.5 * calc.last["top_occupation"]
    assert left > 0.0
    monkeypatch.setattr(calculator, "_TOP_OCCUPATION", left)
    more = dft(folder, electron_temperature=6000.0, total_magnetization=2.0, sigma=0.1)
    more.compute(iron_system())
    assert more.last["bands"] > calc.last["bands"]
    assert more.last["top_occupation"] < left
    assert more.last["magnetization"] == pytest.approx(2.0, abs=1e-10)


def test_zero_without_first_moments_in_the_calculator(folder):
    """A moment of zero and no first moments: two spins alike, in a crystal
    with the energy of the computation without spin, and no warning of
    moments that are gone."""
    system = iron_system()
    calc = dft(folder, total_magnetization=0.0)
    plain = dft(folder)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        energy = calc.compute(system).energy
    assert not [w for w in caught if "moment" in str(w.message)]
    assert energy == pytest.approx(plain.compute(system).energy, abs=1e-7)
    last = calc.last
    assert last["total_magnetization"] == 0.0
    assert last["magnetization"] == pytest.approx(0.0, abs=1e-10)
    assert last["absolute_magnetization"] < 1e-4
    assert last["fermi_levels"] == pytest.approx(np.full(2, last["fermi"]), abs=1e-5)
    assert "fermi_levels" not in plain.last


def test_the_bands_in_the_message_of_a_full_gpu(folder, monkeypatch):
    """A run that does not fit the GPU counts the bands of the spin with more
    electrons."""

    def full(*args, **options):
        raise MemoryError("std::bad_alloc")

    monkeypatch.setattr(scf, "run", full)
    for options, bands in (
        ({"magmoms": [2.5]}, 14),
        ({"total_magnetization": 2.0}, 13),
    ):
        with pytest.raises(MemoryError, match="the GPU ran out of memory") as caught:
            dft(folder, **options).compute(iron_system())
        assert f"x 2 spins x {bands} bands" in str(caught.value)


def test_what_the_calculator_refuses(folder):
    system = iron_system()
    with pytest.raises(InvalidParameter, match="more than the 16 electrons hold"):
        dft(folder, total_magnetization=17.0).compute(system)
    with pytest.raises(InvalidParameter, match="takes none of noncollinear spin"):
        dft(folder, total_magnetization=2.0, magmoms=[[0.0, 0.0, 2.0]]).compute(system)
    # whole bands of each spin: 16 electrons hold an even moment
    message = "16 electrons with total_magnetization 1 are 8.5 of spin up and 7.5 of spin down"
    with pytest.raises(InvalidParameter, match=message):
        dft(folder, total_magnetization=1.0, smearing="fixed").compute(system)
    with pytest.raises(InvalidParameter, match="fixed occupations fill whole bands"):
        dft(folder, total_magnetization=2.5, smearing="fixed").compute(system)
    calc = dft(folder, total_magnetization=2.0)
    # spirals asked for later, as the exchange interactions do
    with pytest.raises(
        InvalidParameter, match="spin_spiral takes none of total_magnetization yet"
    ):
        calc._check_spirals()
    late = dft(folder, total_magnetization=2.0, magmoms=[2.0])
    late.spin_spiral = (0.0, 0.0, 0.25)
    with pytest.raises(InvalidParameter, match="takes none of spin_spiral"):
        late.compute(system)
    ground = calc._fixed_density(system)
    one = "with one Fermi level, and total_magnetization holds one of each spin"
    with pytest.raises(InvalidParameter, match="the error of the mesh .*" + one):
        calc._mesh_error(ground, 2)
    with pytest.raises(InvalidParameter, match="dielectric does not take total_"):
        calc._dielectric(ground, np.array([2, 2, 2]))
    with pytest.raises(
        InvalidParameter, match="phonons does not take total_magnetization"
    ):
        calc._dynamical(ground, np.array([2, 2, 2]), np.zeros(3))
    with pytest.raises(InvalidParameter, match="the force theorem .*" + one):
        calc._force_theorem(ground, np.eye(3), np.array([2, 2, 2]))
    with pytest.raises(
        InvalidParameter, match="the properties of hot electrons .*" + one
    ):
        calc._heated(5000.0)
    # the field itself refuses what the calculator does not pass on
    pp = ground["pseudos"]
    for options, word in ((dict(spin_orbit=True), "spin_orbit"),
                          (dict(magmoms=[[0, 0, 2.0]], spin_spiral=[0.1, 0, 0]), "spin_spiral"),
                          (dict(magmoms=[2.0], constraint={"targets": np.array([2.0]), "strength": 1.0}), "constraint"),
                          (dict(dielectric=True), "dielectric"),
                          (dict(phonon={"q": np.zeros(3)}), "phonon")):  # fmt: skip
        with pytest.raises(
            ValueError, match="total_magnetization takes none of .*" + word
        ):
            scf.run(
                bcc(), [[0, 0, 0]], [0], pp, 16.0, total_magnetization=2.0, **options
            )
