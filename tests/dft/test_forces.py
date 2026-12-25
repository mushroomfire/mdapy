# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The forces on the ions: central differences of the energy (the free energy
with a smearing) of displaced atoms, without and with spin, and Quantum
ESPRESSO run live; their mean is taken out."""

import numpy as np
import pytest

from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
TIGHT = dict(density_tolerance=1e-15, energy_tolerance=1e-13, functional="pbe_pw")


def silicon():
    h = 5.431 / 2 / BOHR
    cell = np.array([[0, h, h], [h, 0, h], [h, h, 0]])
    return cell, np.array([[0.01, -0.02, 0.0], [0.27, 0.25, 0.23]])


def central(cell, positions, atom, run, step=2e-3):
    """-dE/dx of an atom along x, y and z by central differences, bohr."""
    out = []
    for d in range(3):
        energies = []
        for sign in (1, -1):
            moved = positions.copy()
            moved[atom] += sign * step * np.linalg.inv(cell)[d]
            energies.append(run(moved)["energy"])
        out.append(-(energies[0] - energies[1]) / (2 * step))
    return np.array(out)


def test_silicon():
    cell, positions = silicon()
    pp = read_upf(espresso.pseudo("Si_std.upf"))

    def run(x):
        return scf.run(
            cell, x, [0, 0], [pp], 12.0, kgrid=(2, 2, 2), **TIGHT, symmetry=False
        )

    r = run(positions)
    raw = r["forces"] + r["net_force"]
    np.testing.assert_allclose(raw[0], central(cell, positions, 0, run), atol=1e-7)
    np.testing.assert_allclose(r["forces"].sum(axis=0), 0.0, atol=1e-14)
    assert np.abs(r["net_force"]).max() < 1e-6
    kpoints, weights = _dft.monkhorst_pack([2, 2, 2], [0.0, 0.0, 0.0], True)
    qe = espresso.run(cell, positions, ["Si", "Si"], {"Si": espresso.pseudo("Si_std.upf")},
                      12.0, kpoints, weights, conv_thr=1e-14)  # fmt: skip
    np.testing.assert_allclose(r["forces"], qe["forces"], atol=1e-7)


def test_aluminium_with_a_smearing():
    a = 4.05 / BOHR
    cell = np.diag([a, a, a])
    positions = np.array(
        [[0.0, 0.0, 0.0], [0.5, 0.47, 0.02], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]]
    )
    pp = read_upf(espresso.pseudo("Al_std.upf"))

    def run(x):
        return scf.run(cell, x, [0] * 4, [pp], 10.0, kgrid=(2, 2, 2),
                       smearing="marzari-vanderbilt", sigma=0.01, **TIGHT, symmetry=False)  # fmt: skip

    r = run(positions)
    raw = r["forces"] + r["net_force"]
    np.testing.assert_allclose(raw[1], central(cell, positions, 1, run), atol=2e-7)


def test_iron_with_spin():
    a = 2.87 / BOHR
    cell = np.diag([a, a, a])
    positions = np.array([[0.0, 0.0, 0.0], [0.52, 0.49, 0.5]])
    pp = read_upf(espresso.pseudo("Fe_std.upf"))

    def run(x):
        return scf.run(cell, x, [0, 0], [pp], 20.0, kgrid=(2, 2, 2), smearing="gaussian",
                       sigma=0.01, magmoms=[2.5, 2.5], **TIGHT, symmetry=False)  # fmt: skip

    r = run(positions)
    assert r["magnetization"] > 3.0
    raw = r["forces"] + r["net_force"]
    np.testing.assert_allclose(raw[1], central(cell, positions, 1, run), atol=1e-6)


def test_the_correction_of_a_loose_field():
    """QE's correction for the change of the input density with the atoms
    brings the forces of a loosely converged field nearer to those of a tight
    one."""
    a = 5.431 / BOHR
    base = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    positions = np.vstack([base, base + 0.25]) + np.random.default_rng(1).normal(
        0, 0.01, (8, 3)
    )
    pp = read_upf(espresso.pseudo("Si_std.upf"))

    def run(tolerance, correct=True):
        return scf.run(np.diag([a] * 3), positions, [0] * 8, [pp], 15.0, kgrid=(2, 2, 2),
                       density_tolerance=tolerance, energy_tolerance=tolerance,
                       correct_forces=correct, symmetry=False)["forces"]  # fmt: skip

    tight = run(1e-15)
    corrected = np.abs(run(1e-5 / 27.2) - tight).max()
    plain = np.abs(run(1e-5 / 27.2, False) - tight).max()
    assert corrected < 0.2 * plain


@pytest.mark.parametrize("functional", ["lda_pw", "pbe_pw"])
@pytest.mark.parametrize("case", ["one", "opposite", "noncollinear"])
def test_lone_atoms_with_a_spin_without_electrons(case, functional):
    """Hydrogen in a box: no force acts on an atom. The potential of its empty
    spin is not converged, as nothing depends on it, and has no part in them:
    one atom, its moment along z or across it, and two far apart with opposite
    spins, whose empty spins differ."""
    pp = read_upf(espresso.pseudo("H_std.upf"))
    cell, places, moments = np.diag([12.0, 12.4, 9.0]), [[3.4, 3.6, 4.4]], [1.0]
    if case == "opposite":
        cell = np.diag([24.0, 12.4, 12.0])
        places, moments = [[6.0, 6.2, 6.0], [18.0, 6.2, 6.0]], [1.0, -1.0]
    elif case == "noncollinear":
        moments = [[0.6, 0.0, 0.8]]
    r = scf.run(cell, np.array(places) @ np.linalg.inv(cell), [0] * len(places), [pp], 20.0,
                kgrid=(1, 1, 1), smearing="gaussian", sigma=0.002, functional=functional, magmoms=moments,
                bands=4, density_tolerance=1e-8, energy_tolerance=1e-7, symmetry=False, stress=False)  # fmt: skip
    assert r["converged"]
    raw = r["forces"] + r["net_force"]
    assert np.abs(raw).max() < 2e-6


@pytest.mark.parametrize("case", ["opposite", "slab"])
def test_an_empty_spin_beside_other_atoms(case):
    """PBE's forces against the energy where the polarization differs between
    atoms, which one of the whole cell would miss: two hydrogen atoms far apart
    with opposite spins, and one with a spin above a slab of aluminium without.
    A field no tighter than a user's. The slab on this mesh has no moment from a
    sigma of 0.006 hartree on; at 0.004 it has one of 0.33 Bohr magnetons, along
    that of the hydrogen or against it, 5e-5 hartree below the slab without, and
    fields of one difference may end in different ones of the three states."""
    settings = dict(functional="pbe_pw", smearing="gaussian", symmetry=False, stress=False)  # fmt: skip
    hydrogen = read_upf(espresso.pseudo("H_std.upf"))
    if case == "opposite":
        cell = np.diag([12.0, 6.5, 6.5]) / BOHR
        places = np.array([[2.9, 3.1, 3.3], [8.9, 3.3, 3.2]]) / BOHR
        kinds, pps, cutoff, atom = [0, 0], [hydrogen], 20.0, 1
        settings |= dict(kgrid=(1, 1, 1), sigma=0.002, magmoms=[1.0, -1.0], bands=4)
    else:
        a, side = 4.04, 4.04 / 2**0.5
        cell = np.diag([side, side, 20.0]) / BOHR
        places = np.array([[0, 0, 2.0], [side / 2, side / 2, 2 + a / 2], [0, 0, 2 + a],
                           [side / 2 + 0.1, side / 2, 12.5]]) / BOHR  # fmt: skip
        kinds, pps = [0, 0, 0, 1], [read_upf(espresso.pseudo("Al_std.upf")), hydrogen]
        cutoff, atom = 15.0, 3
        settings |= dict(kgrid=(4, 4, 1), sigma=0.008, magmoms=[0.0, 0.0, 0.0, 1.0])
    x = places @ np.linalg.inv(cell)

    def run(y, tolerance):
        r = scf.run(cell, y, kinds, pps, cutoff, density_tolerance=tolerance,
                    energy_tolerance=tolerance, **settings)  # fmt: skip
        assert r["converged"]
        # every field in the one state
        assert abs(r["magnetization"] - sum(settings["magmoms"])) < 0.01
        return r

    slope = central(cell, x, atom, lambda y: run(y, 1e-8), step=2e-2)
    r = run(x, 1e-6)
    raw = r["forces"] + r["net_force"]
    np.testing.assert_allclose(raw[atom], slope, atol=1e-4)


@pytest.mark.parametrize("name", ["H3", "O2", "Fe"])
def test_the_correction_of_a_loose_field_with_spin(name):
    """The same with two spins, each atom's density polarized as the field: three
    hydrogen atoms whose spins are parallel, so that one spin holds no electron
    and its potential does not converge, triplet oxygen, whose spins hold 7 and
    5 electrons, and iron; the tight forces against the energy."""
    settings = dict(smearing="gaussian", sigma=0.002, functional="lda_pw", symmetry=False, stress=False)  # fmt: skip
    if name == "H3":
        cell = np.diag([12.0, 12.4, 9.0])
        places = np.array([[3.4, 3.6, 4.4], [8.1, 4.2, 4.7], [5.3, 8.3, 4.1]])
        settings |= dict(kgrid=(1, 1, 1), magmoms=[1.0] * 3, bands=6)
    elif name == "O2":
        cell = np.diag([10.4, 10.8, 12.3])
        places = np.array([[5.1, 5.3, 4.9], [5.2, 5.4, 7.25]])
        settings |= dict(
            kgrid=(1, 1, 1), magmoms=[1.0] * 2, bands=10, density_cutoff=160.0
        )
    else:
        cell = np.eye(3) * 2.87 / BOHR
        places = np.array([[0.0, 0.0, 0.0], [0.52, 0.49, 0.5]]) @ cell
        settings |= dict(kgrid=(2, 2, 2), sigma=0.01, magmoms=[2.5] * 2)
    pp = read_upf(espresso.pseudo(f"{name.rstrip('23')}_std.upf"))

    def run(x, tolerance, correct=True):
        return scf.run(cell, x, [0] * len(places), [pp], 20.0, density_tolerance=tolerance,
                       energy_tolerance=tolerance, correct_forces=correct, **settings)  # fmt: skip

    def raw(tolerance, correct=True):
        r = run(x, tolerance, correct)
        return r["forces"] + r["net_force"]

    x = places @ np.linalg.inv(cell)
    tight = raw(1e-12)
    slope = central(cell, x, 1, lambda y: run(y, 1e-12), step=2e-3)
    np.testing.assert_allclose(tight[1], slope, atol=5e-7 if name == "H3" else 5e-6)
    corrected = np.abs(raw(1e-4) - tight).max()
    plain = np.abs(raw(1e-4, False) - tight).max()
    assert corrected < 0.2 * plain
