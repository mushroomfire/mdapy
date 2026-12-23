# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Excited states by occupations of their own (delta-SCF) on the GPU: the
occupations of given orbitals and the bands that carry them on. The ground
state named as an excitation is the ground state; an electron moved to the
other spin is the field at that total moment, and a hydrogen atom with its
spin turned over costs nothing; both spins mirror each other; dE/df is the
eigenvalue at fractional occupations, and the forces and the stress are the
derivatives of the energy of the excited state (norm-conserving, ultrasoft and
PAW, the local density, PBE, r2SCAN, DFT+U and HSE06). In two hydrogen
molecules side by side the emptied level sinks below that of the other
molecule: followed, the hole stays on its molecule, where the band of the
same place hops to the other. Against Quantum ESPRESSO's occupations from the
input, run live. The calculator: its results, its log, its file, a relaxation
kept in one state, and what it refuses."""

import io
import json
import os

import numpy as np
import pytest

import mdapy
from mdapy.calculators import DFT
from mdapy.calculators._dft import paw, scf
from mdapy.calculators._dft.calculator import BOHR, HARTREE
from mdapy.calculators._dft.upf import read_upf
from mdapy.errors import InvalidParameter

from dft import espresso, gpu, paw_reference

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

# mostly vacuum, where the default preconditioner of the mixing leaves the last
# digits of a field open for long
TIGHT = dict(density_tolerance=1e-12, energy_tolerance=1e-12, preconditioner="ldos")
DOWN = {("down", 0): -1, ("down", 1): 1}
SI_US = "pslibrary/Si.pbe-n-rrkjus_psl.1.0.0.UPF"
SI_PAW = "pslibrary/Si.pbe-n-kjpaw_psl.1.0.0.UPF"


def molecule(box, sites, files, kinds, cutoff, **options):
    """The field of atoms at sites (bohr) of a box at Gamma."""
    settings = dict(functional="pbe_pw", smearing="fixed", total_magnetization=0.0,
                    stress=False, **TIGHT)  # fmt: skip
    settings.update(options)
    cell = np.diag(box) if np.ndim(box) == 1 else np.asarray(box)
    pseudos = [read_upf(espresso.pseudo(f)) for f in files]
    return scf.run(
        cell, np.asarray(sites) @ np.linalg.inv(cell), kinds, pseudos, cutoff, **settings
    )  # fmt: skip


def atom(**options):
    """A hydrogen atom, its electron of spin up."""
    options = {"total_magnetization": 1.0, **options}
    return molecule((8.0, 8.5, 9.0), [[4.0, 4.2, 4.5]], ["H_std.upf"], [0], 15.0, **options)  # fmt: skip


H2_BOX = np.array([8.0, 8.5, 8.0])
H2_SITES = np.array([[4.0, 4.0, 3.2], [4.0, 4.1, 4.7]])


def dihydrogen(sites=H2_SITES, box=H2_BOX, cutoff=15.0, **options):
    """One hydrogen molecule, an electron of each spin."""
    return molecule(box, sites, ["H_std.upf"], [0, 0], cutoff, **options)


def pair(**options):
    """Two hydrogen molecules side by side, the first of a longer bond, whose
    level is the highest."""
    sites = [[3.5, 4.0, 3.2], [3.5, 4.0, 4.8], [10.5, 4.0, 3.3], [10.5, 4.0, 4.7]]
    return molecule((14.0, 8.0, 8.0), sites, ["H_std.upf"], [0] * 4, 15.0, **options)


CO_BOX = np.array([8.0, 8.5, 9.5])
CO_SITES = np.array([[4.0, 4.2, 3.6], [4.1, 4.3, 5.8]])


def carbon_monoxide(sites=CO_SITES, box=CO_BOX, kind="nc", **options):
    """The carbon monoxide molecule. Its density to eight times the cutoff of
    the bands with norm-conserving pseudopotentials too: at four times, the
    partial core charge, cut off there, swings below zero in the vacuum, and a
    gradient correction has a cusp where a density changes sign."""
    files = {"nc": ["C_std.upf", "O_std.upf"],
             "paw": ["sssp/C.pbe-n-kjpaw_psl.1.0.0.UPF", "sssp/O.pbe-n-kjpaw_psl.0.1.UPF"]}[kind]  # fmt: skip
    options = {"density_cutoff": 160.0, **options}
    return molecule(box, sites, files, [0, 1], 20.0, **options)


def formaldehyde(shift=0.0, **options):
    """The formaldehyde molecule, whose highest level and lowest empty one are
    single, its oxygen moved along the bond by shift (bohr)."""
    sites = np.array([[5.5, 5.0, 4.0], [5.5, 5.0, 6.28 + shift], [5.5, 6.78, 2.89], [5.5, 3.22, 2.89]])  # fmt: skip
    files = ["C_std.upf", "O_std.upf", "H_std.upf"]
    options = {"density_cutoff": 160.0, **options}
    return molecule((11.0, 10.0, 9.5), sites, files, [0, 1, 2, 2], 20.0, **options)


SI_BOX = np.array([10.0, 10.5, 12.0])
SI_SITES = np.array([[5.0, 5.2, 3.9], [5.2, 5.4, 8.1]])


def silicon_dimer(sites=SI_SITES, box=SI_BOX, file=SI_US, **options):
    """The silicon dimer, five valence bands of spin up and three of spin down."""
    options = {"density_cutoff": 60.0, "total_magnetization": 2.0, **options}
    return molecule(box, sites, [file], [0, 0], 10.0, **options)


def derivative(energy, step):
    """dE/dx of energy(x) at 0: central differences of step and step / 2,
    extrapolated to the fourth order."""

    def central(d):
        return (energy(d) - energy(-d)) / (2 * d)

    return (4 * central(0.5 * step) - central(step)) / 3


def held(r, spin):
    return r["occupations"][spin, 0]


# the occupations and the bands


def test_the_occupations_of_given_orbitals():
    """The orbitals hold what they are given in the band they are in, the
    other electrons of each spin the lowest of the other bands."""
    e = np.array([[-3.0, -2.0, -1.0, 0.5, 1.0], [-2.5, -1.5, -0.5, 0.2, 0.9]])
    # five electrons, three of spin up; the highest of spin down in band 0,
    # its electron in band 3
    f, fermi, empty, levels = _dft.occupy_followed(
        e, 5.0, 1.0, [(1, 1, 0.0, 0), (1, 2, 1.0, 3)]
    )
    assert np.array_equal(f, [[1, 1, 1, 0, 0], [0, 1, 0, 1, 0]])
    assert (fermi, empty) == (0.2, -2.5)
    assert np.array_equal(levels, [-1.0, 0.2])
    # halves in two bands, the hole where it was
    f, *_ = _dft.occupy_followed(
        e, 5.0, 1.0, [(1, 1, 0.0, 1), (1, 2, 0.5, 2), (1, 3, 0.5, 3)]
    )
    assert np.array_equal(f, [[1, 1, 1, 0, 0], [1, 0, 0.5, 0.5, 0]])
    # the electron of spin down to spin up: none of spin down is left
    f, fermi, _, levels = _dft.occupy_followed(
        e, 2.0, 0.0, [(1, 0, 0.0, 0), (0, 1, 1.0, 1)]
    )
    assert np.array_equal(f, [[1, 1, 0, 0, 0], [0, 0, 0, 0, 0]])
    assert fermi == -2.0 and np.isnan(levels[1])
    for arguments, message in (
        ((e[:, :0], 0.0, 0.0, []), "are \\(2, bands\\)"),
        ((e, 5.0, 0.0, []), "fills whole bands of each spin"),
        ((e, 5.0, 1.0, [(1, 1, 0.0, 2), (1, 2, 1.0, 2)]), "a band of its own"),
        ((e, 5.0, 1.0, [(1, 1, 0.0, 5)]), "a band of its own"),
        ((e, 5.0, 1.0, [(1, 1, 1.5, 1)]), "from 0 to 1"),
        ((e, 10.0, 0.0, [(1, 4, 0.0, 4), (1, 3, 1.0, 3), (0, 5, 0.0, 0)]), "cannot hold the electrons"),
        ((e, 5.0, 1.0, [(2, 1, 0.0, 1)]), "of spin 0 or 1"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=message):
            _dft.occupy_followed(*arguments)


def test_the_bands_of_largest_overlap():
    """Each orbital its band of the largest weight, the largest first; those of
    one occupation are one space, whatever turn the bands take in it."""
    orbitals = [(1, 1, 0.0, 1), (1, 2, 1.0, 2)]
    # the hole has sunk to band 0
    bands, overlaps = _dft.assign_followed(
        orbitals, np.array([[0.9, 0.05, 0.0, 0.0], [0.0, 0.1, 0.2, 0.7]])
    )
    assert bands == [0, 3] and overlaps == [0.9, 0.7]
    # both want band 1: the one with more of it, then the other its next
    bands, overlaps = _dft.assign_followed(
        orbitals, np.array([[0.1, 0.6, 0.3, 0.0], [0.0, 0.8, 0.2, 0.0]])
    )
    assert bands == [2, 1] and overlaps == [0.3, 0.8]
    # two halves, turned into each other: the same two bands, whole weights
    c, s = np.cos(0.7) ** 2, np.sin(0.7) ** 2
    halves = [(0, 3, 0.5, 3), (0, 2, 0.5, 2)]
    bands, overlaps = _dft.assign_followed(
        halves, np.array([[0.0, 0.0, s, c], [0.0, 0.0, c, s]])
    )
    assert bands == [3, 2]
    np.testing.assert_allclose(overlaps, 1.0, atol=1e-15)
    # the same band of both spins
    bands, _ = _dft.assign_followed([(0, 0, 0.0, 0), (1, 0, 0.0, 0)], np.eye(2)[[0, 0]])
    assert bands == [0, 0]
    with pytest.raises(ValueError, match="fewer bands than orbitals"):
        _dft.assign_followed(orbitals, np.ones((2, 1)))
    with pytest.raises(ValueError, match="are \\(orbitals, bands\\)"):
        _dft.assign_followed(orbitals, np.ones((3, 4)))


# proofs


def test_the_partners_of_a_level_are_turned():
    """The bands of a level against the projector written out: apart from each
    other whatever their energies, eigenvectors of H once nothing turns."""
    random = np.random.default_rng(5)
    energies = np.array([-0.4, -0.1, -0.099, -0.0965, 0.2])

    def turn(products, orbitals):
        """orbitals: (name, occupation), two electrons of the spin."""
        products = np.asarray(products, complex)
        e, p, levels, inside = _dft.turn_partners(
            energies.tolist(), products.T.ravel().tolist(),
            [(0, n, f, n) for n, f in orbitals], 2,
        )  # fmt: skip
        whole = np.eye(len(energies), dtype=complex)
        for first, u in levels:
            u = np.reshape(u, (int(len(u) ** 0.5),) * 2).T
            whole[first : first + len(u), first : first + len(u)] = u
        np.testing.assert_allclose(whole.conj().T @ whole, np.eye(len(e)), atol=1e-13)
        np.testing.assert_allclose(products @ whole, np.reshape(p, products.T.shape).T, atol=1e-13)  # fmt: skip
        h = whole.conj().T @ np.diag(energies) @ whole
        np.testing.assert_allclose(np.diag(h).real, e, atol=1e-13)
        assert np.all(np.diff(e) >= 0)
        return np.array(e), whole, inside

    # an orbital between the bands of the level goes on nearly as it was; step
    # by step it becomes a band of H, in a field that does not follow the
    # lowest of the level for an electron and the highest for a hole
    for orbital, end in (((2, 1.0), 1), ((1, 0.0), 3)):
        v = random.normal(size=3) + 1j * random.normal(size=3)
        before = np.zeros((1, 5), complex)
        before[0, 1:4] = v / np.linalg.norm(v)
        for _ in range(400):
            e, u, inside = turn(before.conj(), [orbital])
            weights = (np.abs(before.conj() @ u) ** 2)[0]
            assert inside == [1] and weights.max() > 0.9
            assert e[0] == -0.4 and e[4] == 0.2
            band = int(np.argmax(weights))
            before = u[:, band][None]
        assert band == end and np.abs(e - energies).max() < 1e-9
    # two orbitals of other occupations, each a band: nothing turns, but the
    # bands of one level hold both apart
    e, u, inside = turn(np.eye(5)[[2, 1]], [(2, 0.7), (3, 0.3)])
    assert inside == [1, 1]
    np.testing.assert_allclose(np.abs(u), np.eye(5), atol=1e-13)
    # one subspace that is the level, a band without partners and an orbital
    # that is lost are left alone
    assert turn(np.eye(5)[[1, 2, 3]], [(2, 0.5), (3, 0.5), (4, 0.5)])[2] == [0, 0, 0]
    assert turn(np.eye(5)[[0]], [(0, 0.0)])[2] == [0]
    assert turn(np.zeros((1, 5)), [(0, 0.0)])[2] == [0]
    with pytest.raises(ValueError, match="products"):
        _dft.turn_partners([0.0, 1.0], [1.0 + 0j], [(0, 2, 1.0, 2)], 2)


def test_the_ground_state_named_as_an_excitation():
    """No change of the highest orbital: the field of the ground state, from
    its own bands."""
    ground = carbon_monoxide(stress=True)
    r = carbon_monoxide(excitation={("down", 0): 0.0, ("up", -3): 0.0}, stress=True)
    assert ground["converged"] and r["converged"]
    assert r["energy"] == pytest.approx(ground["energy"], abs=1e-10)
    assert r["ground_energy"] == pytest.approx(ground["energy"], abs=1e-10)
    np.testing.assert_allclose(r["forces"], ground["forces"], atol=1e-6)
    np.testing.assert_allclose(r["strain_derivative"], ground["strain_derivative"], atol=2e-6)  # fmt: skip
    assert np.array_equal(r["occupations"][..., :6], ground["occupations"][..., :6])
    assert [o["band"] for o in r["excitation"]] == [4, 1]
    assert min(o["overlap"] for o in r["excitation"]) > 1 - 1e-6


def test_the_spin_of_an_atom_turned_over():
    """The electron of a hydrogen atom moved to spin down: the mirror image of
    the ground state, no energy between them, though every field and orbital
    changes on the way."""
    r = atom(excitation={("up", 0): -1, ("down", 1): 1})
    assert r["converged"]
    assert r["energy"] == pytest.approx(r["ground_energy"], abs=1e-9)
    assert r["magnetization"] == pytest.approx(-1.0, abs=1e-10)
    assert not held(r, 0).any() and held(r, 1)[0] == 1.0
    assert np.isnan(r["spin_fermi_levels"][0])


@pytest.mark.parametrize("functional", ["lda_pw", "pbe_pw"])
def test_an_electron_moved_to_the_other_spin_is_that_moment(functional):
    """The electron of spin down of a hydrogen molecule in the lowest empty
    level of spin up: the lowest two bands of spin up, the same determinant
    as with total_magnetization=2; the other spin holds no electron. Both
    without symmetry, as an excitation is: the centre of the molecule lies off
    the grid, whose gradient terms a symmetrized density of the fixed moment
    would see otherwise (1e-10 hartree)."""
    options = dict(functional=functional, symmetry=False)
    flipped = dihydrogen(excitation={("down", 0): -1, ("up", 1): 1}, **options)
    fixed = dihydrogen(total_magnetization=2.0, **options)
    assert flipped["converged"] and fixed["converged"]
    assert flipped["magnetization"] == pytest.approx(2.0, abs=1e-10)
    assert flipped["energy"] > flipped["ground_energy"] + 0.2
    assert flipped["energy"] == pytest.approx(fixed["energy"], abs=1e-9)
    np.testing.assert_allclose(flipped["forces"], fixed["forces"], atol=5e-6)
    np.testing.assert_allclose(flipped["density"], fixed["density"], atol=1e-6)


def test_both_spins_alike():
    down = pair(excitation=DOWN)
    up = pair(excitation={("up", 0): -1, ("up", 1): 1})
    assert up["energy"] == pytest.approx(down["energy"], abs=1e-10)
    np.testing.assert_allclose(up["density"][::-1], down["density"], atol=1e-6)


@pytest.mark.parametrize("bands", [None, 9])
def test_the_hole_stays_on_its_molecule(bands):
    """The level the electron leaves sinks below that of the other molecule.
    Followed, the state is a hole on the first molecule, from any first guess
    of the bands; the band of the same place instead ends in another state,
    lower by more than half an electron volt, its hole shared by both."""
    first = pair(excitation=DOWN, bands=bands)
    assert first["converged"]
    hole, electron = first["excitation"]
    assert hole["band"] == 0 and hole["overlap"] > 0.8
    assert electron["overlap"] > 0.7
    assert hole["energy"] < first["eigenvalues"][1, 0, 1] - 0.05
    moved = pair(excitation=DOWN, bands=bands, follow=False)
    assert moved["energy"] < first["energy"] - 0.02
    other = pair(excitation=DOWN, bands=bands, seed=7, beta=0.3)
    assert other["energy"] == pytest.approx(first["energy"], abs=1e-9)
    assert [o["band"] for o in other["excitation"]] == [o["band"] for o in first["excitation"]]  # fmt: skip


CASES = {
    "norm-conserving": lambda **o: carbon_monoxide(**o),
    "local density": lambda **o: carbon_monoxide(functional="lda_pw", **o),
    "paw": lambda **o: carbon_monoxide(kind="paw", **o),
    "ultrasoft": lambda **o: silicon_dimer(**o),
    "paw silicon": lambda **o: silicon_dimer(file=SI_PAW, **o),
    # without a core charge, which cut off in the vacuum r2SCAN does not take:
    # the forces of the ground state of CO miss its differences by 1e-4 too
    "r2scan": lambda **o: dihydrogen(functional="r2scan", cutoff=30.0, **o),
    "hubbard": lambda **o: carbon_monoxide(hubbard={1: ("2P", 0.1)}, **o),
}


# hartree, and hartree per bohr: the one-center potentials of PAW with a gradient
# correction are no exact derivatives (the ground state here misses its own
# differences by as much, 1.5e-6 hartree of the strain)
CLOSE = {"paw": 2e-6, "paw silicon": 2e-6, "ultrasoft": 7e-7, "r2scan": 1e-6}


def halves(case):
    """An excitation of a case that keeps the turn of its degenerate levels."""
    if case == "r2scan":  # a whole one leaves a spin one orbital with a node, whose
        # field, as that of the triplet, misses its differences by 2e-5
        return {("down", 0): -0.5, ("down", 1): 0.5}
    if "silicon" in case or case == "ultrasoft":
        return {("down", 0): -1.0, ("down", 1): 1.0}
    return {("down", 0): -1.0, ("down", 1): 0.5, ("down", 2): 0.5}


@pytest.mark.parametrize("case", list(CASES))
def test_the_derivative_by_the_occupation_is_the_eigenvalue(case):
    """Janak: with a fraction x of the electron moved, dE/dx = e(electron) -
    e(hole), at a half."""
    changes = halves(case)

    def at(x):
        r = CASES[case](excitation={o: x * c for o, c in changes.items()})
        assert r["converged"]
        return r

    r = at(0.5)
    slope = sum(o["change"] / 0.5 * o["energy"] for o in r["excitation"])
    assert slope == pytest.approx(
        derivative(lambda d: at(0.5 + d)["energy"], 0.04), abs=CLOSE.get(case, 1e-7)
    )


@pytest.mark.parametrize("case", list(CASES))
def test_forces_and_stress_of_the_excited_state(case):
    """The forces and the strain derivative against differences of the energy
    of the excited state, from the state of the run at rest."""
    silicon = case in ("ultrasoft", "paw silicon")
    sites, box = (SI_SITES, SI_BOX) if silicon else (CO_SITES, CO_BOX)
    if case == "r2scan":
        sites, box = H2_SITES, H2_BOX
    run = CASES[case]
    state = _dft.State()
    options = dict(excitation=halves(case), state=state)
    r = run(stress=True, **options)
    assert r["converged"] and "ground_energy" in r
    raw = r["forces"] + r["net_force"]
    assert np.abs(raw).max() > 1e-3

    def moved(axis):
        def energy(step):
            x = sites.copy()
            x[1, axis] += step
            out = run(sites=x, **options)
            assert out["converged"] and "ground_energy" not in out
            return out["energy"]

        return energy

    close = CLOSE.get(case, 3e-7)
    for axis in (1, 2):
        assert raw[1, axis] == pytest.approx(-derivative(moved(axis), 0.02), abs=close)

    def strained(i, j):
        def energy(step):
            e = np.eye(3)
            e[i, j] += 0.5 * step
            e[j, i] += 0.5 * step
            out = run(sites=sites @ e, box=np.diag(box) @ e, basis_cell=np.diag(box),
                      grid=r["grid"], smooth_grid=r["smooth_grid"], excitation=halves(case))  # fmt: skip
            assert out["converged"]
            return out["energy"]

        return energy

    for i, j in ((2, 2),) if case != "norm-conserving" else ((2, 2), (0, 2)):
        assert r["strain_derivative"][i, j] == pytest.approx(
            derivative(strained(i, j), 2e-3), abs=3 * close
        )


def test_an_electron_in_one_partner_of_a_level():
    """0.15 of an electron in one pi* orbital of CO, whose partner lies 0.003
    hartree away in a box of equal sides: the direction it had is held and turned until it
    turns no longer, the state and its forces those of the bands followed by
    their place, which here keep their order."""
    changes = {("down", 0): -0.15, ("down", 1): 0.15}
    options = dict(functional="lda_pw", excitation=changes, density_tolerance=1e-10,
                   box=np.array([8.5, 8.5, 9.5]))  # fmt: skip
    state = _dft.State()
    r = carbon_monoxide(state=state, **options)
    plain = carbon_monoxide(follow=False, **options)
    assert r["converged"] and plain["converged"]
    assert r["energy"] == pytest.approx(plain["energy"], abs=1e-8)
    assert abs(r["eigenvalues"][1, 0, 6] - r["eigenvalues"][1, 0, 5]) < 0.005
    assert r["excitation"][1]["band"] in (5, 6)
    raw = r["forces"] + r["net_force"]

    def energy(step):
        x = CO_SITES.copy()
        x[1, 0] += step
        out = carbon_monoxide(x, state=state, **options)
        assert out["converged"]
        return out["energy"]

    assert raw[1, 0] == pytest.approx(-derivative(energy, 0.02), abs=1e-6)


def test_the_state_of_a_hybrid():
    """HSE06: the exact exchange of the occupations of the excited state. The
    electron moved to the other spin is the hybrid at that moment; the
    derivative by the occupation is the eigenvalue, and the forces are those
    of the energy."""
    options = dict(functional="hse", energy_tolerance=1e-10)
    whole = formaldehyde(excitation={("down", 0): -1, ("up", 1): 1}, **options)
    fixed = formaldehyde(total_magnetization=2.0, **options)
    assert whole["converged"] and fixed["converged"] and whole["hybrid_steps"] >= 1
    assert whole["energy"] == pytest.approx(fixed["energy"], abs=1e-8)
    np.testing.assert_allclose(whole["forces"], fixed["forces"], atol=2e-6)

    def at(x):
        r = formaldehyde(excitation={o: x * c for o, c in DOWN.items()}, **options)
        assert r["converged"]
        return r

    r = at(0.5)
    hole, electron = r["excitation"]
    slope = derivative(lambda d: at(0.5 + d)["energy"], 0.04)
    assert electron["energy"] - hole["energy"] == pytest.approx(slope, abs=1e-6)


def test_the_forces_of_a_hybrid():
    """Every displaced field goes on from the last, in fewer steps than the
    first may take. The force, of first order in the density and in the
    exchange, to the root of the density_tolerance and somewhat more."""
    state = _dft.State()
    options = dict(functional="hse", energy_tolerance=1e-10, density_tolerance=1e-12,
                   excitation=halves("nc"), state=state)  # fmt: skip
    r = carbon_monoxide(**options)
    raw = r["forces"] + r["net_force"]

    def energy(step):
        out = carbon_monoxide(CO_SITES + [[0, 0, 0], [0, 0, step]], **options)
        assert out["converged"] and "ground_energy" not in out
        assert out["iterations"] < 100
        return out["energy"]

    assert raw[1, 2] == pytest.approx(-derivative(energy, 0.02), abs=5e-6)


def test_a_hybrid_whose_field_swings():
    """The lowest excitation of formaldehyde, n to pi*: with HSE06 the hole and
    the electron come within 0.01 hartree, and each whole exchange made from the
    last bands turned the field over, for ever. The state is the one named: a
    hole in the plane of the molecule, x = 5.5 bohr, and an electron out of it;
    its force along the bond is that of the energy, and complex bands give the same."""
    options = dict(functional="hse", excitation=DOWN, density_tolerance=1e-10,
                   energy_tolerance=1e-9)  # fmt: skip
    state = _dft.State()
    r = formaldehyde(state=state, **options)
    assert r["converged"] and r["exchange_shares"].min() < 0.5
    assert all(o["overlap"] > 0.99 for o in r["excitation"])
    np.testing.assert_allclose(held(r, 1)[4:8], [1.0, 0.0, 1.0, 0.0])
    hole, electron = r["excitation"]
    assert abs(electron["energy"] - hole["energy"]) < 0.02
    ground = formaldehyde(functional="hse")
    assert ground["energy"] == pytest.approx(r["ground_energy"], abs=1e-8)
    change = (r["density"][1] - ground["density"][1]).reshape(r["grid"])
    x = 11.0 * np.arange(r["grid"][0]) / r["grid"][0] - 5.5
    lost, gained = (
        np.clip(sign * change, 0, None).sum(axis=(1, 2)) for sign in (-1, 1)
    )
    plane = np.argmin(np.abs(x))
    assert np.argmax(lost) == plane and gained[plane] < 0.05 * gained.max()
    whole = formaldehyde(gamma=False, **options)
    assert whole["converged"]
    assert whole["energy"] == pytest.approx(r["energy"], abs=1e-8)

    def energy(step):
        out = formaldehyde(shift=step, state=state, **options)
        assert out["converged"]
        return out["energy"]

    raw = r["forces"] + r["net_force"]
    assert raw[1, 2] == pytest.approx(-derivative(energy, 0.02), abs=2e-5)


@pytest.mark.parametrize(
    "options",
    [{"precision": "mixed"}, {"bands_on_host": True}, {"preconditioner": "kerker"},
     {"gamma": False}, {"kernels": "vendor"}, {"history": 0, "minimum": 0.1}],
)  # fmt: skip
def test_the_same_state_by_other_ways(options):
    first = pair(excitation=DOWN)
    other = pair(excitation=DOWN, **{"density_tolerance": 1e-11, **options})
    assert other["converged"]
    assert other["energy"] == pytest.approx(first["energy"], abs=1e-8)
    np.testing.assert_allclose(other["forces"], first["forces"], atol=1e-5)
    assert other["excitation"][0]["band"] == 0


def test_from_the_last_run():
    """The same excited state at other positions goes on from its bands alone,
    in fewer steps; another one, or the ground state after it, starts anew;
    after the ground state the excited one starts from its bands."""
    moved = CO_SITES + np.array([[0.0, 0.0, 0.0], [0.02, -0.01, 0.05]])
    changes = halves("nc")
    cold = carbon_monoxide(moved, excitation=changes)
    state = _dft.State()
    first = carbon_monoxide(excitation=changes, state=state)
    assert [o[:3] for o in state.followed] == [(1, 4, 0.0), (1, 5, 0.5), (1, 6, 0.5)]
    warm = carbon_monoxide(moved, excitation=changes, state=state)
    assert "ground_energy" not in warm and warm["restarted"]
    assert warm["energy"] == pytest.approx(cold["energy"], abs=1e-9)
    assert warm["iterations"] < first["iterations"]
    # its density extrapolated from the runs kept
    state.steps = 3
    again = carbon_monoxide(excitation=changes, state=state)
    assert again["energy"] == pytest.approx(first["energy"], abs=1e-9)
    # with as many bands as the excited state has
    ground = carbon_monoxide(moved, state=state, bands=first["bands"])
    assert not ground["restarted"] and state.followed == []
    assert ground["energy"] == pytest.approx(cold["ground_energy"], abs=1e-9)
    after = carbon_monoxide(moved, excitation=changes, state=state)
    assert after["restarted"]
    assert after["energy"] == pytest.approx(cold["energy"], abs=1e-9)
    # an atom farther than 0.25 Angstrom from where it was: both states anew
    far = carbon_monoxide(moved + [[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]], excitation=changes, state=state)  # fmt: skip
    assert far["converged"] and "ground_energy" in far and not far["restarted"]
    warm = carbon_monoxide(moved + [[0.0, 0.0, 0.0], [0.0, 0.0, 0.3]], excitation=changes, state=state)  # fmt: skip
    assert warm["restarted"] and "ground_energy" not in warm
    # too few steps from it, and then too few from the atoms: no result, and
    # nothing of it is left to start from
    short = carbon_monoxide(moved, excitation=changes, state=state, max_iterations=3)
    assert not short["converged"] and not short["restarted"] and not state.valid
    anew = carbon_monoxide(moved, excitation=changes, state=state)
    assert "ground_energy" in anew and not anew["restarted"]
    assert anew["energy"] == pytest.approx(cold["energy"], abs=1e-9)
    # the electron elsewhere
    part = carbon_monoxide(moved, excitation={("down", 0): -0.5, ("up", 1): 0.25, ("up", 2): 0.25}, state=state)  # fmt: skip
    assert "ground_energy" in part and part["converged"]
    # other cell: the ground state first
    r = carbon_monoxide(box=CO_BOX + 0.4, excitation=changes, state=state)
    assert "ground_energy" in r and r["converged"]


def test_what_the_kernel_refuses():
    options = dict(followed=[(1, 4, 0.0, 4), (1, 5, 1.0, 5)])
    with pytest.raises(ValueError, match="follows the bands of a run before it"):
        carbon_monoxide(state=_dft.State(), **options)
    with pytest.raises(ValueError, match="fixed occupations and a fixed total moment"):
        carbon_monoxide(smearing="gaussian", sigma=0.01, **options)


# against Quantum ESPRESSO's occupations from the input


@pytest.mark.parametrize("kind", ["nc", "paw", "ultrasoft"])
def test_against_pw(kind):
    """pw.x with the occupations the bands have at the end, by their place:
    the energy, the occupied and the emptied levels, the forces and the
    stress. The levels keep their order in both, as pw.x follows none."""
    if kind == "ultrasoft":
        box, sites, symbols, cutoff, dual, moment = SI_BOX, SI_SITES, ["Si", "Si"], 10.0, 6.0, 2.0  # fmt: skip
        names, kinds, changes = {"Si": SI_US}, [0, 0], halves("ultrasoft")
    else:
        box, sites, symbols, cutoff, moment = CO_BOX, CO_SITES, ["C", "O"], 20.0, 0.0
        kinds, changes, dual = [0, 1], halves("nc"), 8.0
        names = (
            {"C": "C_std.upf", "O": "O_std.upf"}
            if kind == "nc"
            else {"C": "sssp/C.pbe-n-kjpaw_psl.1.0.0.UPF", "O": "sssp/O.pbe-n-kjpaw_psl.0.1.UPF"}
        )  # fmt: skip
    cell, fractions = np.diag(box), sites / box
    files = {s: espresso.pseudo(n) for s, n in names.items()}
    pseudos = [read_upf(f) for f in files.values()]
    # on the coarse grid of a norm-conserving run the field stops at 1e-11
    common = dict(density_cutoff=dual * cutoff, total_magnetization=moment,
                  density_tolerance=1e-10, energy_tolerance=1e-10)  # fmt: skip
    first = molecule(box, sites, list(names.values()), kinds, cutoff, excitation=changes, **common)  # fmt: skip
    width = first["bands"] - 2
    qe = espresso.run(
        cell, fractions, symbols, files, cutoff, [[0.0, 0.0, 0.0]], [1.0],
        conv_thr=1e-13, beta=0.3, maxstep=400, threads=8,
        filled=first["occupations"][:, 0, :width],
        extra=f"nspin = 2, ecutrho = {2 * dual * cutoff:.10f}",
    )  # fmt: skip
    ours = molecule(box, sites, list(names.values()), kinds, cutoff, excitation=changes, stress=True,
                    grid=qe["grid"], smooth_grid=qe["smooth_grid"], **common)  # fmt: skip
    assert ours["converged"]
    np.testing.assert_allclose(
        qe["occupations"][:, 0], ours["occupations"][:, 0, :width], atol=1e-9
    )
    # pw.x's PBE with spin takes a rounded gamma, in the spheres of PAW too
    gamma = espresso.rounded_gamma(ours, cell, fractions, kinds, pseudos, dual * cutoff)
    for pp in pseudos:
        if pp.paw is not None:
            gamma += paw_reference.rounded_gamma(
                paw.onecenter(pp, True), ours["becsum"]
            )
    assert ours["energy"] + gamma == pytest.approx(qe["energy"], abs=2e-6)
    named = [(int(o["spin"] == "down"), o["band"]) for o in ours["excitation"]]
    for spin, band in named:
        assert ours["eigenvalues"][spin, 0, band] == pytest.approx(
            qe["eigenvalues"][spin, 0, band], abs=2e-5
        )
    np.testing.assert_allclose(ours["forces"], qe["forces"], atol=1e-5)
    stress = -ours["strain_derivative"] / np.prod(box)
    np.testing.assert_allclose(stress, qe["stress"], atol=5e-7)


# the calculator


@pytest.fixture(scope="module")
def folder():
    for name in ("C_std.upf", "O_std.upf", "H_std.upf"):
        espresso.pseudo(name)
    return os.environ["MDAPY_PSEUDO_DIR"]


def dft(folder, **options):
    settings = dict(encut=20 * HARTREE, ecutrho=160 * HARTREE, kpoints=(1, 1, 1), smearing="fixed", total_magnetization=0.0, functional="pbe_pw",
                    excitation=halves("nc"), tolerance=1e-10, pseudopotentials=folder)  # fmt: skip
    settings.update(options)
    return DFT(**settings)


def co_system(sites=CO_SITES):
    return mdapy.System(
        np.asarray(sites) * BOHR, mdapy.Box(np.diag(CO_BOX) * BOHR), elements=["C", "O"]
    )  # fmt: skip


def test_the_calculator_of_an_excited_state(folder, tmp_path):
    log = io.StringIO()
    calc = dft(folder, log=log)
    system = co_system()
    result = calc.compute(system, ("energy", "forces", "virial"))
    r = carbon_monoxide(excitation=halves("nc"))
    last = calc.last
    assert result.energy == pytest.approx(r["energy"] * HARTREE, abs=1e-6)
    np.testing.assert_allclose(result.forces, r["forces"] * HARTREE / BOHR, atol=1e-4)
    assert last["ground_energy"] == pytest.approx(r["ground_energy"] * HARTREE, abs=1e-6)  # fmt: skip
    assert last["excitation_energy"] == result.energy - last["ground_energy"]
    assert 5.0 < last["excitation_energy"] < 9.0
    for got, own in zip(last["excitation"], r["excitation"], strict=True):
        assert got["energy"] == pytest.approx(own["energy"] * HARTREE, abs=1e-4)
        assert {k: got[k] for k in ("spin", "orbital", "change", "occupation", "band")} == {
            k: own[k] for k in ("spin", "orbital", "change", "occupation", "band")}  # fmt: skip
        assert 0.5 < got["overlap"] <= 1 + 1e-9
    rows = [["down", 0, -1.0], ["down", 1, 0.5], ["down", 2, 0.5]]
    taken = result.info["dft"]["arguments"]
    assert taken["excitation"] == rows and taken["symmetry"] is False
    text = log.getvalue()
    assert f"excited state, {last['excitation_energy']:.6f} eV above the ground state" in text  # fmt: skip
    assert "0 of spin down in band" in text
    # its file holds the rows, which name the same state again
    calc.save(tmp_path / "excited.npz")
    saved = json.loads(str(np.load(tmp_path / "excited.npz")["parameters"]))
    assert saved["arguments"]["excitation"] == rows
    again = dft(folder, excitation=saved["arguments"]["excitation"])
    assert again.compute(system).energy == result.energy
    # the ground state holds none of it
    ground = dft(folder, excitation=None)
    assert ground.compute(system).energy == pytest.approx(last["ground_energy"], abs=1e-6)  # fmt: skip
    assert not {"excitation", "ground_energy", "excitation_energy"} & set(ground.last)


def test_a_relaxation_in_the_excited_state(folder):
    """From one state along the atoms: the ground state is computed once, the
    bond of the excited molecule is the longer one, and there the forces
    vanish."""
    calc = dft(folder, restart=True, tolerance=1e-9)
    system = co_system()
    first = calc.compute(system).energy
    assert "ground_energy" in calc.last
    relaxed = mdapy.simulation.minimize(system, calc, max_force=0.02)
    assert "ground_energy" not in calc.last and calc.last["restarted"]
    assert relaxed.converged
    ground = mdapy.simulation.minimize(
        system, dft(folder, excitation=None, restart=True), max_force=0.02
    )

    def bond(done):
        x = done.system["positions"]
        return float(np.linalg.norm(x[1] - x[0]))

    energy = calc.compute(relaxed.system, ("energy", "forces"))
    assert energy.energy < first and np.abs(energy.forces).max() < 0.03
    assert bond(relaxed) > bond(ground) + 0.05
    # going back to the ground state with the same calculator
    calc.excitation = None
    after = calc.compute(relaxed.system).energy
    assert not calc.last["restarted"] and after < energy.energy - 4.0


def test_an_orbital_that_is_lost_warns(folder, monkeypatch):
    from mdapy.calculators._dft import excited

    field = excited.field

    def lost(run, arguments):
        r = field(run, arguments)
        r["excitation"][1]["overlap"] = 0.31
        return r

    monkeypatch.setattr(excited, "field", lost)
    with pytest.warns(UserWarning, match=r"orbital 1 of spin down is 0.31 of band"):
        dft(folder).compute(co_system())


def test_the_electronic_structure_of_an_excited_state(folder):
    from mdapy.properties.electronic import electronic_structure

    # kept in a state as an excited state always is, the bands still give the
    # kinetic energy density
    ground = electronic_structure(co_system(), dft(folder, excitation=None, restart=True))  # fmt: skip
    structure = electronic_structure(co_system(), dft(folder))
    kinetic = [s.kinetic_energy_density().values for s in (ground, structure)]
    assert kinetic[0].shape == kinetic[1].shape and np.all(np.isfinite(kinetic[1]))
    assert np.abs(kinetic[1] - kinetic[0]).max() > 1e-3
    with pytest.raises(InvalidParameter, match="cohp takes no excited state"):
        structure.cohp(2.0, 1)
    for response in (
        structure.phonons,
        structure.dielectric,
        structure.electron_phonon,
    ):
        with pytest.raises(InvalidParameter, match="does not take excitation"):
            response(1)


def test_what_the_calculator_refuses(folder):
    system = co_system()
    with pytest.raises(InvalidParameter, match="no orbital -7 of spin down"):
        dft(folder, excitation={("down", -7): 0}).compute(system)
    with pytest.raises(InvalidParameter, match="holds 0 electrons in the ground"):
        dft(folder, excitation={("down", 1): -1, ("down", 0): 1}).compute(system)
    with pytest.raises(InvalidParameter, match="takes one k-point"):
        dft(folder, kpoints=None, kspacing=0.3).compute(system)
    calc = dft(folder)
    calc.excitation = {("down", 0): -1}
    with pytest.raises(InvalidParameter, match="add up to -1"):
        calc.compute(system)
