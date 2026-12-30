# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The phonons of a supercell unfolded onto the wave vectors of a primitive cell:
a perfect supercell gives the bands of the primitive cell; the weights add up over
the modes and over the wave vectors that fold onto one; they do not depend on where
the crystal lies, on the choice of the supercell or of the primitive cell; those of
phonopy; vacancies, sheets, the spectral function, its plot and the errors."""

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM
from mdapy.errors import InvalidParameter
from mdapy.properties.phonons import UnfoldedPhonons, phonons, primitive_cell
from mdapy.simulation import minimize
from mdapy.transform import replicate
from mdapy.visualization import plot

from . import phonopy_reference
from calculators.test_testing import Harmonic

GRID = np.linspace(-1.0, 11.0, 241)
ELEMENTS = ("Cu", "Ni")


@pytest.fixture(scope="module")
def potential():
    return EAM.zhou(list(ELEMENTS))


@pytest.fixture(scope="module")
def alloy(potential):
    """A random alloy of 32 atoms with relaxed atoms, its cubic cell and the
    primitive cell of its lattice."""
    cubic = build_crystal("fcc", 3.57, elements="Cu")
    mixed = random_alloy(replicate(cubic, (2, 2, 2)), {"Cu": 1, "Ni": 1}, seed=1)
    relaxed = minimize(mixed, potential, max_force=1e-7, max_steps=5000).system
    assert (
        np.linalg.norm(relaxed["positions"] - mixed["positions"], axis=1).max() > 0.02
    )
    return relaxed, cubic, primitive_cell(cubic)


def folding(system, primitive):
    """The wave vectors of the primitive cell that fold onto Γ of the system."""
    matrix = np.round(system.box.matrix @ np.linalg.inv(primitive.box.matrix))
    grid = np.stack(np.meshgrid(*[np.arange(-6, 7)] * 3, indexing="ij"), -1)
    q = grid.reshape(-1, 3) @ np.linalg.inv(matrix).T
    return np.unique(np.round(q - np.floor(q + 1e-9), 9), axis=0)


def at(result, primitive, wave_vectors):
    """Unfolded at given wave vectors."""
    path = [[("", q), ("", q)] for q in wave_vectors]
    return result.unfold(primitive, path, points=2)


@pytest.mark.parametrize("structure", ["fcc", "hcp"])
def test_a_perfect_supercell_gives_the_bands_of_the_primitive_cell(
    potential, structure
):
    name = "fcc" if structure == "fcc" else "hexagonal"
    a = 3.6 if structure == "fcc" else 2.55
    cell = build_crystal(structure, a, elements="Cu")
    primitive = primitive_cell(cell)
    # both hold the same interactions: the same supercell of force constants
    size = (2, 2, 2) if structure == "fcc" else (2, 2, 1)
    big = replicate(cell, size)
    matrix = np.round(big.box.matrix @ np.linalg.inv(primitive.box.matrix)).astype(int)
    small = phonons(primitive, potential, supercell=2 * matrix)
    unfolded = phonons(big, potential, supercell=2).unfold(primitive, name, points=6)
    bands = small.band_structure(name, points=6)
    np.testing.assert_allclose(unfolded.q, bands.q)
    np.testing.assert_allclose(unfolded.distances, bands.distances)
    assert unfolded.labels == bands.labels
    for f, w, expected in zip(
        unfolded.frequencies, unfolded.weights, bands.frequencies
    ):
        # each frequency of the primitive cell weighs its number of modes
        for x in expected:
            near = np.abs(f - x) < 2e-3
            assert w[near].sum() == pytest.approx(
                np.sum(np.abs(expected - x) < 2e-3), abs=1e-5
            )
        # and nothing else has a weight
        far = (np.abs(f[:, None] - expected) > 2e-3).all(axis=1)
        assert far.any() and w[far].max() < 1e-9


def test_the_weights_add_up(potential, alloy):
    system, _, primitive = alloy
    result = phonons(system, potential, supercell=1)
    unfolded = result.unfold(primitive, "fcc", points=4)
    assert isinstance(unfolded, UnfoldedPhonons)
    assert unfolded.weights.shape == (len(unfolded.q), 96)
    assert unfolded.projected.shape == (len(unfolded.q), 96, 2)
    assert unfolded.elements == tuple(dict.fromkeys(system["element"]))
    assert ((unfolded.weights > -1e-12) & (unfolded.weights < 1 + 1e-12)).all()
    # over the modes to the three of the primitive cell
    np.testing.assert_allclose(unfolded.weights.sum(axis=1), 3.0, atol=1e-10)
    np.testing.assert_allclose(unfolded.projected.sum(axis=2), unfolded.weights)
    # of each mode over the wave vectors that fold onto its own to one
    q = folding(system, primitive)
    assert len(q) == 32
    everywhere = at(result, primitive, q + [0.013, 0.021, -0.034])
    np.testing.assert_allclose(everywhere.weights[::2].sum(axis=0), 1.0, atol=1e-10)
    # the elements share the modes by how many atoms they have
    parts = everywhere.projected[::2].sum(axis=(0, 1))
    np.testing.assert_allclose(parts, 3 * np.array([16, 16]), atol=1e-8)


def test_nothing_depends_on_the_origin_or_the_choice_of_the_cells(potential, alloy):
    system, _, primitive = alloy
    first = phonons(system, potential, supercell=1).unfold(primitive, "fcc", points=4)
    expected = first.spectral(GRID)
    moved = system.with_columns(positions=system["positions"] + [0.31, -7.2, 1.9])
    # the same crystal in a box of other vectors of the same lattice, and with its
    # atoms any number of periods away
    turned = np.array([[1, 0, 0], [1, 1, 0], [0, -1, 1]])
    other = system.with_box(mdapy.Box(turned @ system.box.matrix))
    far = np.random.default_rng(0).integers(-3, 4, (len(system), 3))
    away = system.with_columns(positions=system["positions"] + far @ system.box.matrix)
    for same in (moved, other, away):
        unfolded = phonons(same, potential, supercell=1).unfold(
            primitive, "fcc", points=4
        )
        np.testing.assert_allclose(unfolded.spectral(GRID), expected, atol=1e-6)
    # another primitive cell: the named path has the same Cartesian wave vectors
    small = primitive.with_box(mdapy.Box(turned @ primitive.box.matrix))
    unfolded = phonons(system, potential, supercell=1).unfold(small, "fcc", points=4)
    np.testing.assert_allclose(unfolded.spectral(GRID), expected, atol=1e-6)


def test_against_phonopy(potential, alloy):
    pytest.importorskip("phonopy")
    from phonopy.unfolding.core import Unfolding

    system, cubic, primitive = alloy
    ideal = replicate(cubic, (2, 2, 2))
    matrix = np.round(ideal.box.matrix @ np.linalg.inv(primitive.box.matrix))

    def theirs(result, q):
        found = Unfolding(
            phonopy_reference.of(result),
            matrix.astype(int).T,
            ideal.box.to_fractional(ideal["positions"]),
            list(range(len(ideal))),
            q,
        )
        found.run()
        x = (GRID[:, None] - found.frequencies[:, None]) / 0.1
        g = np.exp(-0.5 * x * x) / (0.1 * np.sqrt(2 * np.pi))
        return (g * found.unfolding_weights[:, None]).sum(axis=2)

    # disorder of the masses alone, on the sites of the crystal
    masses = np.where(np.array(system["element"]) == "Ni", 20.0, 63.5)
    result = phonons(ideal.with_columns(mass=masses), potential, supercell=1)
    unfolded = result.unfold(primitive, "fcc", points=4)
    np.testing.assert_allclose(unfolded.weights.sum(axis=1), 3.0, atol=1e-10)
    np.testing.assert_allclose(
        unfolded.spectral(GRID), theirs(result, unfolded.q), atol=1e-4
    )
    # atoms off their sites, where the supercell is at Γ: elsewhere phonopy leaves
    # out the phase of the wave vector over the displacements
    result = phonons(system, potential, supercell=1)
    unfolded = at(result, primitive, folding(system, primitive))
    np.testing.assert_allclose(
        unfolded.spectral(GRID), theirs(result, unfolded.q), atol=1e-4
    )


def test_vacancies_and_sheets(potential, alloy):
    _, cubic, primitive = alloy
    crystal = replicate(cubic, (2, 2, 2))
    vacancy = crystal.filter(np.arange(32) != 5)
    vacancy = minimize(vacancy, potential, max_force=1e-6).system
    unfolded = phonons(vacancy, potential, supercell=1).unfold(
        primitive, "fcc", points=3
    )
    np.testing.assert_allclose(unfolded.weights.sum(axis=1), 3 * 31 / 32, atol=1e-10)

    graphene = build_crystal("graphene", 2.46, c=10.0, elements="C")
    sheet = graphene.with_box(mdapy.Box(graphene.box.matrix, pbc=(1, 1, 0)))
    small = primitive_cell(sheet)
    springs = Harmonic(k=5.0, r0=1.42)
    size = replicate(sheet, (3, 3, 1)).box.matrix @ np.linalg.inv(small.box.matrix)
    bands = phonons(small, springs, supercell=np.round(size).astype(int))
    result = phonons(replicate(sheet, (3, 3, 1)), springs, supercell=1)
    unfolded = result.unfold(small, "auto", points=4)
    expected = bands.band_structure("auto", points=4)
    np.testing.assert_allclose(unfolded.q, expected.q)
    x = (GRID[:, None] - expected.frequencies[:, None]) / 0.1
    summed = (np.exp(-0.5 * x * x) / (0.1 * np.sqrt(2 * np.pi))).sum(axis=2)
    np.testing.assert_allclose(unfolded.spectral(GRID), summed, atol=1e-3)
    with pytest.raises(InvalidParameter, match="must be a sheet"):
        result.unfold(primitive_cell(graphene), "auto")


def test_a_polar_crystal(potential):
    # rocksalt with the splitting: its cubic cell onto its primitive cell
    cubic = build_crystal("rocksalt", 5.0, elements=["Ar", "Ne"])
    primitive = primitive_cell(cubic)
    springs = Harmonic(k=2.0, r0=2.5)

    def polar(cell):
        charge = np.where(np.array(cell["element"]) == "Ar", 1.0, -1.0)
        matrix = 2 * np.eye(3, dtype=int)
        if len(cell) == 2:
            matrix = 2 * np.round(cubic.box.matrix @ np.linalg.inv(cell.box.matrix))
        result = phonons(cell, springs, supercell=matrix.astype(int))
        return result.with_dielectric(
            2.0 * np.eye(3), charge[:, None, None] * np.eye(3)
        )

    path = [[("Γ", (0, 0, 0)), ("X", (0.5, 0.5, 0.5))]]
    path[0][1] = ("X", tuple(np.array([0, 0, 1 / 5.0]) @ primitive.box.matrix.T))
    bands = polar(primitive).band_structure(path, points=5)
    unfolded = polar(cubic).unfold(primitive, path, points=5)
    # at Γ along the path, the longitudinal mode is above the transverse ones
    top = bands.frequencies[0]
    assert top[-1] > top[-2] + 0.5
    x = (GRID[:, None] - bands.frequencies[:, None]) / 0.1
    summed = (np.exp(-0.5 * x * x) / (0.1 * np.sqrt(2 * np.pi))).sum(axis=2)
    # the sums over G of the two cells are cut at spheres of different sizes
    np.testing.assert_allclose(unfolded.spectral(GRID), summed, atol=0.05)


def test_the_spectral_function_its_plot_and_errors(potential, alloy):
    system, cubic, primitive = alloy
    result = phonons(system, potential, supercell=1)
    unfolded = result.unfold(primitive, "fcc", points=3)
    fine = np.linspace(-2.0, 14.0, 4001)
    a = unfolded.spectral(fine, 0.05)
    assert a.shape == (len(unfolded.q), len(fine))
    np.testing.assert_allclose(a.sum(axis=1) * (fine[1] - fine[0]), 3.0, rtol=1e-6)
    parts = [unfolded.spectral(fine, 0.05, element=e) for e in unfolded.elements]
    np.testing.assert_allclose(sum(parts), a, atol=1e-12)
    with pytest.raises(InvalidParameter, match="sigma must be positive"):
        unfolded.spectral(fine, 0.0)
    with pytest.raises(InvalidParameter, match="element must be one of"):
        unfolded.spectral(fine, element="Fe")
    ax = plot.unfolded_phonons(unfolded)
    assert ax.collections[0].get_array().shape == (501, len(unfolded.q))
    assert [t.get_text() for t in ax.get_xticklabels()][0] == "Γ"
    ax = plot.unfolded_phonons(unfolded, frequencies=GRID, element="Ni", vmax=2.0)
    assert ax.collections[0].get_clim() == (0.0, 2.0)

    # atoms without elements
    plain = mdapy.System(cubic["positions"], cubic.box).with_columns(
        mass=np.full(4, 40.0)
    )
    bare = phonons(plain, Harmonic(), supercell=1).unfold(primitive, "fcc", points=2)
    assert bare.elements == () and bare.projected.shape == (len(bare.q), 12, 0)
    np.testing.assert_allclose(bare.weights.sum(axis=1), 3.0)

    with pytest.raises(InvalidParameter, match="not a supercell"):
        result.unfold(build_crystal("fcc", 3.4, elements="Cu"), "fcc")
    with pytest.raises(InvalidParameter, match="no atoms"):
        result.unfold(primitive.filter(np.zeros(1, dtype=bool)), "fcc")
    with pytest.raises(InvalidParameter, match="points"):
        result.unfold(primitive, "fcc", points=1)
    with pytest.raises(InvalidParameter, match="path must be"):
        result.unfold(primitive, "cubic")
    crowded = mdapy.System(
        np.vstack([cubic["positions"], [[1.785, 1.785, 1.785]]]),
        cubic.box,
        elements=["Cu"] * 5,
    )
    with pytest.raises(InvalidParameter, match="same site"):
        phonons(crowded, potential, supercell=1).unfold(primitive, "fcc")
