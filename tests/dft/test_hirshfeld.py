# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Hirshfeld's charges and moments. Without a GPU, on atoms of Gaussian
densities: the density of the promolecule itself leaves every atom neutral;
the sums over the sphere equal the integrals of each atom's share on the
grid in real space; the charges add up to the valence less the electrons, the
moments to the magnetization; moving all atoms and the density together, or
renumbering the atoms, changes nothing; a point in a vacuum goes to no atom.
With a GPU, through DFT: equivalent atoms alike and the sum rules of
silicon, the signs of a molecule of water in a box, the one atom of iron that holds its cell's
moment, ultrasoft nickel with its augmentation charges, a translation of
the crystal, and the columns of a label."""

import math

import numpy as np
import pytest

import mdapy
from mdapy.calculators._dft import hirshfeld

from dft import espresso, gpu

CELL = np.array([[9.0, 0.0, 0.0], [1.0, 8.0, 0.0], [0.5, 0.7, 10.0]])  # bohr
GRID = (36, 32, 40)
FRACTIONS = np.array([[0.1, 0.2, 0.3], [0.55, 0.45, 0.35], [0.8, 0.9, 0.6]])
KINDS = np.array([0, 1, 0])
VALENCE = np.array([4.0, 6.0])
WIDTHS = np.array([0.9, 0.7])  # bohr


def sphere():
    """The G of the grid inside the largest sphere it holds, as Miller
    indices."""
    axes = [np.fft.fftfreq(n, 1.0 / n).astype(int) for n in GRID]
    m = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    reciprocal = 2 * math.pi * np.linalg.inv(CELL).T
    radius = 0.9 * min(n // 2 * np.linalg.norm(b) for n, b in zip(GRID, reciprocal))
    return m[np.linalg.norm(m @ reciprocal, axis=1) < radius]


def form_factors(miller):
    """Gaussians of the valence of each species, per unit volume."""
    g2 = np.square(miller @ (2 * math.pi * np.linalg.inv(CELL).T)).sum(1)
    volume = abs(np.linalg.det(CELL))
    return np.array(
        [z / volume * np.exp(-0.5 * (s * s) * g2) for z, s in zip(VALENCE, WIDTHS)]
    )


def atom_grids(miller, atom_f, fractions):
    """Each atom's density on the grid, the brute-force route."""
    return [
        hirshfeld._on_grid(
            atom_f[k] * np.exp(-2j * math.pi * (miller @ f)), miller, GRID
        )
        for f, k in zip(fractions, KINDS)
    ]


def test_the_promolecule_leaves_the_atoms_neutral():
    miller = sphere()
    atom_f = form_factors(miller)
    density = sum(atom_grids(miller, atom_f, FRACTIONS))
    volume = abs(np.linalg.det(CELL))
    assert density.mean() * volume == pytest.approx(VALENCE[KINDS].sum(), rel=1e-6)
    charges, moments = hirshfeld.partition(
        density, miller, atom_f, FRACTIONS, KINDS, VALENCE, volume
    )
    assert moments is None
    np.testing.assert_allclose(charges, 0.0, atol=1e-6)
    # the first atom, alone in its cell, peaks where it sits
    one = atom_grids(miller, atom_f, FRACTIONS)[0]
    peak = np.unravel_index(np.argmax(one), GRID)
    np.testing.assert_allclose(
        np.array(peak) / GRID, FRACTIONS[0], atol=1.0 / min(GRID)
    )


def test_the_sums_are_the_integrals_on_the_grid():
    miller = sphere()
    atom_f = form_factors(miller)
    atoms = atom_grids(miller, atom_f, FRACTIONS)
    pro = sum(atoms)
    volume = abs(np.linalg.det(CELL))
    # a density moved from the second atom to the others, and a magnetization
    rng = np.random.default_rng(0)
    up = 0.5 * pro + 0.3 * atoms[0] - 0.2 * atoms[1] + 0.01 * rng.random(GRID) * pro
    down = 0.5 * pro + 0.1 * atoms[2] - 0.05 * atoms[1]
    charges, moments = hirshfeld.partition(
        np.stack([up, down]), miller, atom_f, FRACTIONS, KINDS, VALENCE, volume
    )
    total, m = up + down, up - down
    inside = pro > hirshfeld.FLOOR
    brute_q = [VALENCE[k] - volume * np.mean(np.where(inside, a * total / np.where(inside, pro, 1), 0))
               for a, k in zip(atoms, KINDS)]  # fmt: skip
    brute_m = [volume * np.mean(np.where(inside, a * m / np.where(inside, pro, 1), 0)) for a in atoms]  # fmt: skip
    np.testing.assert_allclose(charges, brute_q, rtol=0, atol=1e-10)
    np.testing.assert_allclose(moments, brute_m, rtol=0, atol=1e-10)
    # every point shared out: the valence less the electrons, the magnetization
    assert charges.sum() == pytest.approx(
        VALENCE[KINDS].sum() - total.mean() * volume, abs=1e-8
    )
    assert moments.sum() == pytest.approx(m.mean() * volume, abs=1e-8)
    assert charges[0] < 0 < charges[1]


def test_the_vector_moments_of_spinors():
    """Of the density of spinors (n, mx, my, mz) the charges of n and a
    vector moment of each atom, each component its share as a collinear
    magnetization; none of spinors without magnetization."""
    miller = sphere()
    atom_f = form_factors(miller)
    atoms = atom_grids(miller, atom_f, FRACTIONS)
    pro = sum(atoms)
    volume = abs(np.linalg.det(CELL))
    n = pro + 0.3 * atoms[0] - 0.2 * atoms[1]
    m = [0.4 * atoms[0] - 0.1 * atoms[2], 0.2 * atoms[1], -0.3 * atoms[2] + 0.05 * pro]
    charges, moments = hirshfeld.partition(
        np.stack([n, *m]), miller, atom_f, FRACTIONS, KINDS, VALENCE, volume
    )
    assert moments.shape == (3, 3)
    inside = pro > hirshfeld.FLOOR
    for c in range(3):
        brute = [volume * np.mean(np.where(inside, a * m[c] / np.where(inside, pro, 1), 0)) for a in atoms]  # fmt: skip
        np.testing.assert_allclose(moments[:, c], brute, rtol=0, atol=1e-10)
    scalar, _ = hirshfeld.partition(
        n, miller, atom_f, FRACTIONS, KINDS, VALENCE, volume
    )
    np.testing.assert_allclose(charges, scalar, rtol=0, atol=1e-12)
    zero = np.stack([n, 0 * n, 0 * n, 0 * n])
    _, none = hirshfeld.partition(
        zero, miller, atom_f, FRACTIONS, KINDS, VALENCE, volume
    )
    assert none is None


def test_moving_and_renumbering_change_nothing():
    miller = sphere()
    atom_f = form_factors(miller)
    atoms = atom_grids(miller, atom_f, FRACTIONS)
    density = sum(atoms) + 0.2 * atoms[0] - 0.1 * atoms[2]
    volume = abs(np.linalg.det(CELL))
    charges, _ = hirshfeld.partition(
        density, miller, atom_f, FRACTIONS, KINDS, VALENCE, volume
    )
    # by three, two and five points of the grid, across the boundary
    step = np.array([3, -2, 5])
    moved = np.roll(density, tuple(step), axis=(0, 1, 2))
    shifted, _ = hirshfeld.partition(
        moved, miller, atom_f, (FRACTIONS + step / GRID) % 1.0, KINDS, VALENCE, volume
    )
    np.testing.assert_allclose(shifted, charges, atol=1e-10)
    order = [2, 0, 1]
    renumbered, _ = hirshfeld.partition(
        density, miller, atom_f, FRACTIONS[order], KINDS[order], VALENCE, volume
    )
    np.testing.assert_allclose(renumbered, charges[order], atol=1e-10)


def test_a_vacuum_goes_to_no_atom(monkeypatch):
    miller = sphere()
    atom_f = form_factors(miller)
    pro = sum(atom_grids(miller, atom_f, FRACTIONS))
    volume = abs(np.linalg.det(CELL))
    # with the floor raised, density where the promolecule is below it, as
    # in a vacuum, goes to no atom and changes no charge
    monkeypatch.setattr(hirshfeld, "FLOOR", 1e-3)
    stray = np.where(pro > 1e-3, 0.0, 1e-4)
    assert stray.any() and (pro > 1e-3).any()
    base, _ = hirshfeld.partition(
        pro, miller, atom_f, FRACTIONS, KINDS, VALENCE, volume
    )
    charges, _ = hirshfeld.partition(
        pro + stray, miller, atom_f, FRACTIONS, KINDS, VALENCE, volume
    )
    np.testing.assert_allclose(charges, base, atol=1e-12)


# through DFT, on a GPU


def crystal(name, a):
    from mdapy.build import build_crystal
    from mdapy.properties.phonons import primitive_cell

    elements = {"diamond": "Si", "bcc": "Fe", "fcc": "Ni"}
    return primitive_cell(build_crystal(name, a, elements=elements[name]))


def run(system, **options):
    from mdapy.calculators import DFT

    folder = espresso.pseudo("Si_std.upf").parent
    defaults = dict(encut=12 * 27.211386245988, kpoints=(3, 3, 3), smearing="gaussian",
                    sigma=0.1, tolerance=1e-8, pseudopotentials=folder, hirshfeld=True)  # fmt: skip
    defaults.update(options)
    dft = DFT(**defaults)
    return dft, dft.compute(system, ("energy", "forces"))


def test_silicon_through_dft(tmp_path):
    gpu.device()
    system = crystal("diamond", 5.431)
    dft, result = run(system, smearing="fixed")
    charges = dft.last["hirshfeld_charges"]
    assert charges.shape == (2,) and "hirshfeld_moments" not in dft.last
    np.testing.assert_allclose(charges.sum(), 0.0, atol=1e-6)
    np.testing.assert_allclose(charges, charges[0], atol=1e-6)
    assert abs(charges[0]) < 0.05
    labelled = result.attach(system)
    np.testing.assert_array_equal(labelled["hirshfeld_charge"], charges)
    assert dft.last["parameters"]["arguments"]["hirshfeld"] is True
    # the crystal moved: the same charges
    moved = system.with_columns(positions=system["positions"] + [0.31, -0.17, 0.53])
    np.testing.assert_allclose(run(moved, smearing="fixed")[0].last["hirshfeld_charges"],
                               charges, atol=1e-4)  # fmt: skip
    path = tmp_path / "label.xyz"
    mdapy.io.write(path, labelled)
    np.testing.assert_allclose(
        mdapy.io.read(path)["hirshfeld_charge"], charges, atol=1e-8
    )


def test_water_gives_oxygen_the_electrons_of_its_hydrogens():
    gpu.device()
    espresso.pseudo("O_std.upf")
    espresso.pseudo("H_std.upf")
    # a molecule in a box, the vacuum shared out to none
    angle, length = math.radians(104.5), 0.97
    positions = np.array([[0.0, 0.0, 0.0], [length, 0.0, 0.0],
                          [length * math.cos(angle), length * math.sin(angle), 0.0]])  # fmt: skip
    water = mdapy.System(positions + 3.0, mdapy.Box(7.0), elements=["O", "H", "H"])
    dft, _ = run(water, encut=30 * 27.211386245988, kpoints=(1, 1, 1))
    charges = dft.last["hirshfeld_charges"]
    assert charges.sum() == pytest.approx(0.0, abs=1e-5)
    # the hydrogens alike to the egg-box effect of the grid
    assert charges[0] < -0.2 and charges[1] == pytest.approx(charges[2], abs=1e-4)


def test_one_atom_of_iron_holds_the_moment_of_its_cell():
    gpu.device()
    file = espresso.pseudo("Fe_std.upf")
    system = crystal("bcc", 2.87)
    dft, result = run(system, encut=25 * 27.211386245988, magmoms={"Fe": 2.5},
                      pseudopotentials={"Fe": file})  # fmt: skip
    assert dft.last["hirshfeld_charges"] == pytest.approx([0.0], abs=1e-6)
    assert dft.last["hirshfeld_moments"] == pytest.approx(
        [dft.last["magnetization"]], abs=1e-6
    )
    assert set(result.columns()) == {
        "forces",
        "hirshfeld_charge",
        "hirshfeld_moment",
        "magmoms",
        "sphere_moment",
    }


def test_ultrasoft_nickel_counts_the_augmentation():
    # one atom holds every electron of its cell: neutral only if the density
    # holds the augmentation charges
    gpu.device()
    file = espresso.pseudo("gbrv/ni_pbe_v1.4.uspp.F.UPF")
    dft, _ = run(crystal("fcc", 3.52), encut=15 * 27.211386245988,
                 pseudopotentials={"Ni": file}, magmoms={"Ni": 0.6})  # fmt: skip
    assert dft.last["hirshfeld_charges"] == pytest.approx([0.0], abs=1e-6)
    m = dft.last["hirshfeld_moments"]
    assert m == pytest.approx([dft.last["magnetization"]], abs=1e-6) and m[0] > 0.3
