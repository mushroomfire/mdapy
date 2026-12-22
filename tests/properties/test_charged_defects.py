# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The finite-size correction of charged defects. Its lattice of point charges:
the published Madelung constants of the simple, body- and face-centred cubic
lattices, the energy of the hexagonal close-packed Wigner crystal, NaCl and CsCl;
a sum over the charges of NaCl in an anisotropic medium, without Ewald's
splitting; no dependence on the splitting; the scaling with the cell; a turned
cell and tensor. The whole correction: a Gaussian charge in a dielectric medium,
whose energy in the periodic cell and alone are both known, in any cell and
tensor; a constant added to the potentials, a moved origin, atoms in another
order; vacancies, interstitials, dumbbells and substitutions found. Formation
energies and transition levels against sums and envelopes by hand."""

import dataclasses
import itertools
import math

import numpy as np
import pytest

from mdapy import Box, System
from mdapy.build import add_interstitials, add_vacancies, build_crystal
from mdapy.errors import InvalidParameter, MissingProperty
from mdapy.properties._charged_defects import _COULOMB, _point_charges
from mdapy.properties.defects import (
    band_filling,
    charge_transition_levels,
    defect_formation_energy,
    finite_size_correction,
)

ZERO = np.zeros((1, 3))
TENSOR = np.array([[5.0, 0.6, -0.4], [0.6, 7.5, 0.3], [-0.4, 0.3, 3.2]])


def _rotation(seed=3):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    return q * np.linalg.det(q)


# the lattice of point charges ------------------------------------------------


@pytest.mark.parametrize(
    "cell, constant",
    [
        (np.eye(3), 2.8372974794806),
        # -2 E r_s / (volume per charge)^(1/3) of the Wigner crystals: E r_s =
        # -0.8959293 (bcc) and -0.8958735 (fcc) hartree bohr
        (0.5 * (np.ones((3, 3)) - 2 * np.eye(3)), 3.639233),
        (0.5 * (np.ones((3, 3)) - np.eye(3)), 4.584862),
    ],
    ids=["simple cubic", "bcc", "fcc"],
)
def test_madelung_constants_of_cubic_lattices(cell, constant):
    _, own = _point_charges(cell, np.eye(3), ZERO)
    assert own == pytest.approx(-constant, abs=1e-6)
    # in a cube of side L and a medium: -alpha / (eps L)
    _, own = _point_charges(8.0 * cell, 5.7 * np.eye(3), ZERO)
    assert own == pytest.approx(-constant / (5.7 * 8.0), abs=1e-7)


def test_the_wigner_crystal_on_the_hcp_lattice():
    """Two charges in the cell: the potential of one lattice at the other."""
    c = math.sqrt(8 / 3)
    cell = np.array([[1, 0, 0], [-0.5, math.sqrt(3) / 2, 0], [0, 0, c]])
    second = np.array([[1 / 3, 2 / 3, 1 / 2]]) @ cell
    potential, own = _point_charges(cell, np.eye(3), second)
    sphere = (3 * np.linalg.det(cell) / 2 / (4 * math.pi)) ** (1 / 3)
    # Carr's 1.79168 rydberg bohr
    assert 0.5 * (own + potential[0]) * sphere == pytest.approx(-1.79168 / 2, abs=5e-6)


def test_ionic_crystals():
    """NaCl and CsCl, whose background cancels."""
    fcc = 0.5 * (np.ones((3, 3)) - np.eye(3))
    potential, own = _point_charges(fcc, np.eye(3), np.array([[0.5, 0, 0]]))
    assert 0.5 * (own - potential[0]) == pytest.approx(-1.7475645946331822, abs=1e-12)
    potential, own = _point_charges(np.eye(3), np.eye(3), np.full((1, 3), 0.5))
    assert math.sqrt(3) / 2 * (own - potential[0]) == pytest.approx(
        -1.76267477307099, abs=1e-12
    )


def test_an_anisotropic_medium_against_a_sum_over_the_charges():
    """NaCl in a medium with a tensor: the alternating charges summed with a
    factor exp(-eta s^2) that goes to 1, extrapolated to eta = 0."""
    inverse = np.linalg.inv(TENSOR)
    n = np.arange(-60, 61)
    grid = np.stack(np.meshgrid(n, n, n, indexing="ij"), axis=-1).reshape(-1, 3)
    grid = grid[np.abs(grid).sum(axis=1) > 0]
    sign = 1.0 - 2.0 * (grid.sum(axis=1) % 2)
    s2 = np.einsum("ra,ab,rb->r", grid, inverse, grid)
    bare = sign / np.sqrt(s2) / math.sqrt(np.linalg.det(TENSOR))
    etas = [0.32, 0.16, 0.08]
    sums = [(bare * np.exp(-eta * s2)).sum() for eta in etas]
    table = [sums]
    for k in (1, 2):
        last = table[-1]
        table.append([(2**k * b - a) / (2**k - 1) for a, b in zip(last, last[1:])])
    fcc = np.ones((3, 3)) - np.eye(3)
    potential, own = _point_charges(fcc, TENSOR, np.array([[1.0, 0, 0]]))
    assert own - potential[0] == pytest.approx(table[-1][0], abs=1e-6)
    # the medium matters
    assert abs(own - potential[0] - table[0][0]) > 1e-3


def test_the_splitting_the_scale_and_a_rotation_change_nothing():
    cell = np.array([[7.0, 0, 0], [1.5, 6.0, 0], [-2.0, 1.0, 11.0]])
    points = np.random.default_rng(1).uniform(-9, 9, (6, 3))
    potential, own = _point_charges(cell, TENSOR, points)
    for split in (0.6, 1.7):
        other, alone = _point_charges(cell, TENSOR, points, split=split)
        np.testing.assert_allclose(other, potential, atol=1e-14)
        assert alone == pytest.approx(own, abs=1e-14)
    other, alone = _point_charges(2.5 * cell, TENSOR, 2.5 * points)
    np.testing.assert_allclose(2.5 * other, potential, atol=1e-14)
    assert 2.5 * alone == pytest.approx(own, abs=1e-14)
    turn = _rotation()
    other, alone = _point_charges(
        cell @ turn.T, turn @ TENSOR @ turn.T, points @ turn.T
    )
    np.testing.assert_allclose(other, potential, atol=1e-13)
    assert alone == pytest.approx(own, abs=1e-14)
    # a uniaxial medium is an isotropic one of a cell stretched along the axis
    uniaxial = np.diag([4.0, 4.0, 9.0])
    stretched = cell * np.array([1.0, 1.0, 2.0 / 3.0])
    _, alone = _point_charges(cell, uniaxial, ZERO)
    _, isotropic = _point_charges(stretched, 4.0 * np.eye(3), ZERO)
    assert alone == pytest.approx(isotropic * 2.0 / 3.0, abs=1e-14)
    # the potential averages to zero over the cell
    n = (np.arange(24) + 0.5) / 24
    grid = np.stack(np.meshgrid(n, n, n, indexing="ij"), axis=-1).reshape(-1, 3)
    mean = _point_charges(cell, TENSOR, grid @ cell)[0].mean()
    assert abs(mean) < 3e-3 * abs(own)


# the correction of a charge whose energy is known ------------------------------


def _charge_in_a_medium(perfect, defect, center, charge, epsilon, width, metric):
    """The energies in eV of a Gaussian charge in a medium, in the periodic cell
    with its background and alone, and the potential energy of an electron at the
    atoms of the defect; its Fourier components fall as exp(-width^2 G.metric.G / 2)."""
    cell = perfect.box.matrix
    volume = perfect.box.volume
    reciprocal = 2 * math.pi * np.linalg.inv(cell).T
    reach = 9.0 / width / math.sqrt(np.linalg.eigvalsh(metric)[0])
    spans = [int(reach * np.linalg.norm(v) / (2 * math.pi)) + 1 for v in cell]
    n = np.array(list(itertools.product(*(range(-s, s + 1) for s in spans))))
    g = n[np.abs(n).sum(axis=1) > 0] @ reciprocal
    screened = np.einsum("ga,ab,gb->g", g, epsilon, g)
    shape = np.exp(-0.5 * width**2 * np.einsum("ga,ab,gb->g", g, metric, g))
    periodic = 2 * math.pi / volume * charge**2 * (shape**2 / screened).sum()
    # alone: the same with an integral over the wave vectors, by directions
    z, wz = np.polynomial.legendre.leggauss(60)
    phi = 2 * math.pi * np.arange(120) / 120
    s = np.sqrt(1 - z**2)
    u = np.stack(
        [np.outer(s, np.cos(phi)), np.outer(s, np.sin(phi)), np.outer(z, 1 + 0 * phi)],
        axis=-1,
    )
    along = np.einsum("...a,ab,...b->...", u, epsilon, u)
    size = np.einsum("...a,ab,...b->...", u, metric, u)
    average = 0.5 * wz @ (1 / along / np.sqrt(size)).mean(axis=1)
    alone = charge**2 / (2 * math.sqrt(math.pi) * width) * average
    x = defect["positions"] - center
    potential = 4 * math.pi * charge / volume * np.cos(x @ g.T) @ (shape / screened)
    return periodic * _COULOMB, alone * _COULOMB, -potential * _COULOMB


def _sheared(repeat):
    """A crystal in a cell without right angles."""
    crystal = build_crystal("diamond", 3.6, elements="C", repeat=repeat)
    shear = np.array([[1, 0, 0], [0.15, 1, 0], [-0.1, 0.2, 1.1]])
    return System(
        positions=crystal["positions"] @ shear,
        box=Box(crystal.box.matrix @ shear),
        elements=["C"] * len(crystal),
    )


@pytest.mark.parametrize("charge", [-2.0, 1.0])
@pytest.mark.parametrize("kind", ["cube", "sheared"])
def test_a_gaussian_charge_gets_the_energy_it_has_alone(kind, charge):
    """In the metric of the medium the charge is a sphere, and the correction is
    exact in any cell; the raw energies are off by 0.3 eV and 1.3 eV."""
    if kind == "cube":
        perfect = build_crystal("diamond", 3.6, elements="C", repeat=(3, 3, 3))
        epsilon = 5.7 * np.eye(3)
    else:
        perfect, epsilon = _sheared((3, 3, 3)), TENSOR
    atom = 100
    defect = add_vacancies(perfect, atoms=[atom])
    center = perfect["positions"][atom]
    size = np.linalg.det(epsilon) ** (1 / 3)
    periodic, alone, potential = _charge_in_a_medium(
        perfect, defect, center, charge, epsilon, 0.7, epsilon / size
    )
    crystal = np.random.default_rng(0).normal(size=len(perfect))
    kept = np.delete(np.arange(len(perfect)), atom)
    result = finite_size_correction(
        perfect, defect, charge, epsilon, crystal, crystal[kept] + potential
    )
    print(f"\n{kind}, {charge:+g}: raw {periodic:.6f}, corrected "
          f"{periodic + result.energy:.6f}, alone {alone:.6f} eV; {result.point_charge:.6f} "
          f"+ {result.alignment:.6f}, scatter {result.scatter:.1e}")  # fmt: skip
    assert periodic + result.energy == pytest.approx(alone, abs=1e-6)
    assert abs(periodic - alone) > 0.2 * charge**2
    assert abs(result.alignment) > 5e-3
    assert result.scatter < 1e-6
    # but for the tail of the Gaussian at the nearest atoms taken
    assert result.localization == pytest.approx(1.0, abs=2e-3)
    assert result.energy == result.point_charge + result.alignment
    np.testing.assert_allclose(result.position, center, atol=1e-12)
    np.testing.assert_array_equal(result.sites, kept)
    np.testing.assert_allclose(result.difference, potential, atol=1e-13)
    assert result.far.sum() > 20 and not result.far.all()
    assert result.distance[result.far].min() > result.radius
    assert not result.model.flags.writeable


def test_the_far_atoms_are_those_of_far_sites():
    # diamond of 64 sites has three on the sphere, where it touches the faces of
    # the Wigner-Seitz cell: moved along the face, out of the sphere, or toward the
    # defect, they do not count
    perfect = build_crystal("diamond", 3.567, elements="C", repeat=(2, 2, 2))
    defect = add_vacancies(perfect, atoms=[0])
    away = perfect.box.minimum_image(defect["positions"])
    distance = np.linalg.norm(away, axis=1)
    on = np.abs(distance - 3.567) < 1e-9
    assert on.sum() == 3
    marks = np.arange(63) * 1e-3
    inward = -0.02 * away / distance[:, None]
    for step in (inward, np.roll(inward, 1, axis=1)):
        moved = away + np.where(on[:, None], step, 0.0)
        lattice = _point_charges(perfect.box.matrix, 5.0 * np.eye(3), moved)[0]
        result = finite_size_correction(
            perfect,
            defect.with_columns(positions=moved),
            1,
            5.0,
            np.zeros(64),
            marks - _COULOMB * lattice,
        )
        np.testing.assert_array_equal(result.far, distance > 3.6)
        assert result.shift == pytest.approx(marks[distance > 3.6].mean(), abs=1e-12)


# invariance and the defect found ----------------------------------------------


@pytest.mark.parametrize("repeat", [2, 3])
def test_a_charge_spread_over_the_cell_is_told(repeat):
    """The corrected energy of a Gaussian charge is good to 1 % of the correction
    for a width of 0.4 of the radius, whatever the cell; at 0.7 the correction
    warns, and it is off by several per cent."""
    perfect = build_crystal("diamond", 3.6, elements="C", repeat=(repeat,) * 3)
    defect = add_vacancies(perfect, atoms=[7])
    epsilon = 5.7 * np.eye(3)
    radius = 1.8 * repeat

    def corrected(width):
        periodic, alone, potential = _charge_in_a_medium(
            perfect, defect, perfect["positions"][7], 1.0, epsilon, width * radius, np.eye(3)
        )  # fmt: skip
        result = finite_size_correction(
            perfect, defect, 1.0, epsilon, np.zeros(len(perfect)), potential
        )
        return result, abs(periodic + result.energy - alone) / result.point_charge

    result, error = corrected(0.4)
    assert error < 0.01 and result.localization > 0.6
    with pytest.warns(UserWarning, match="the charge is spread over the cell"):
        result, error = corrected(0.7)
    assert error > 0.04 and result.localization < 0.25
    assert result.scatter > 0.01


@pytest.fixture(scope="module")
def charged():
    """A vacancy of charge -1 in the sheared crystal, relaxed a little, with the
    potentials of its cell and an energy that goes with them."""
    perfect = _sheared((3, 3, 3))
    atom = 50
    center = perfect["positions"][atom]
    defect = add_vacancies(perfect, atoms=[atom])
    moved = np.random.default_rng(2).normal(scale=0.03, size=(len(defect), 3))
    defect = defect.with_columns(positions=defect["positions"] + moved)
    periodic, alone, potential = _charge_in_a_medium(
        perfect, defect, center, -1.0, TENSOR, 0.7, TENSOR / 5.0
    )
    crystal = np.random.default_rng(0).normal(size=len(perfect))
    return perfect, defect, crystal, np.delete(crystal, atom) + potential, center


def test_the_zero_of_the_potentials_does_not_matter(charged):
    """A constant c on the potential of a cell moves its levels by c and its
    energy by -q c: the formation energy keeps its value."""
    perfect, defect, crystal, potential, _ = charged

    def formation(of_crystal, of_defect):
        q, vbm = -1.0, 9.0
        correction = finite_size_correction(
            perfect, defect, q, TENSOR, crystal + of_crystal, potential + of_defect
        )
        return defect_formation_energy(
            perfect, defect, -2000.0, -1985.0 - q * of_defect, {"C": -9.0},
            vbm=vbm + of_crystal, correction=correction,
        )  # fmt: skip

    reference = formation(0.0, 0.0)
    for shifts in ((0.7, 0.0), (0.0, -1.3), (2.0, 2.0)):
        moved = formation(*shifts)
        assert moved.energy == pytest.approx(reference.energy, abs=1e-10)
        assert moved.point_charge == reference.point_charge
    assert formation(0.7, 0.0).alignment != pytest.approx(reference.alignment, abs=0.1)


def test_the_origin_the_cell_and_the_order_of_the_atoms_do_not_matter(charged):
    perfect, defect, crystal, potential, center = charged
    reference = finite_size_correction(perfect, defect, -1, TENSOR, crystal, potential)
    np.testing.assert_allclose(
        perfect.box.minimum_image(reference.position - center), 0.0, atol=1e-9
    )
    rng = np.random.default_rng(5)
    a, b = rng.permutation(len(perfect)), rng.permutation(len(defect))
    move = np.array([1.3, -7.0, 22.0])
    cell = perfect.box.matrix

    def moved(system, order):
        # other images of the atoms, and another origin
        images = rng.integers(-1, 2, (len(system), 3)) @ cell
        return System(
            positions=(system["positions"] + images + move)[order],
            box=Box(cell, origin=[3.0, 1.0, -2.0]),
            elements=["C"] * len(system),
        )

    result = finite_size_correction(
        moved(perfect, a), moved(defect, b), -1, TENSOR, crystal[a], potential[b]
    )
    assert result.energy == pytest.approx(reference.energy, abs=1e-10)
    assert result.scatter == pytest.approx(reference.scatter, abs=1e-10)
    assert result.far.sum() == reference.far.sum()
    # everything turned
    turn = _rotation()

    def turned(system):
        return System(
            positions=system["positions"] @ turn.T,
            box=Box(cell @ turn.T),
            elements=["C"] * len(system),
        )

    result = finite_size_correction(
        turned(perfect), turned(defect), -1, turn @ TENSOR @ turn.T, crystal, potential
    )
    assert result.energy == pytest.approx(reference.energy, abs=1e-10)
    np.testing.assert_allclose(result.model, reference.model, atol=1e-10)


@pytest.fixture(scope="module")
def silicon():
    return build_crystal("diamond", 5.43, elements="Si", repeat=(3, 3, 3))


def _found(perfect, defect, **options):
    """Of a neutral defect, whose potentials do not matter."""
    zeros = np.zeros(len(perfect)), np.zeros(len(defect))
    result = finite_size_correction(perfect, defect, 0, 12.0, *zeros, **options)
    assert result.energy == 0.0 and np.isnan(result.localization)
    return result


def test_the_position_of_each_kind_of_defect(silicon):
    sites = silicon["positions"]
    middle = np.argmin(np.linalg.norm(sites - 8.145, axis=1))
    site = sites[middle]
    near = np.argsort(np.linalg.norm(sites - site, axis=1))[1]

    def substituted(system, atom):
        elements = system.table["element"].cast(str).to_list()
        elements[atom] = "P"
        return System(positions=system["positions"], box=system.box, elements=elements)

    # an interstitial in a tetrahedral hole, a dumbbell, a vacancy, a
    # substitution, and a vacancy beside a substitution
    hole = site - 5.43 / 4 * np.sign(sites[near] - site)
    step = 0.7 * np.array([1.0, 1.0, 0.0])
    vacancy = add_vacancies(silicon, atoms=[middle])
    pair = add_vacancies(substituted(silicon, near), atoms=[middle])
    cases = [
        (add_interstitials(silicon, "Si", positions=[hole]), hole, 216),
        (add_interstitials(vacancy, "Si", positions=[site + step, site - step]), site, 216),
        (vacancy, site, 215),
        (substituted(silicon, near), sites[near], 215),
        (pair, 0.5 * (site + sites[near]), 214),
    ]  # fmt: skip
    for defect, expected, atoms in cases:
        result = _found(silicon, defect)
        away = silicon.box.minimum_image(result.position - expected)
        np.testing.assert_allclose(away, 0.0, atol=1e-9)
        assert len(result.atoms) == atoms
        np.testing.assert_allclose(
            silicon.box.minimum_image(
                defect["positions"][result.atoms] - sites[result.sites]
            )[result.far],
            0.0,
            atol=1e-9,
        )
    # the sphere that touches the Wigner-Seitz cell of the cube
    assert result.radius == pytest.approx(1.5 * 5.43)


def test_a_position_that_cannot_be_found(silicon):
    with pytest.raises(InvalidParameter, match="give the position"):
        _found(silicon, silicon)
    assert _found(silicon, silicon, position=[1.0, 2.0, 3.0]).position[2] == 3.0
    # the crystal moved by half a bond, and two defects far apart
    middle = np.argmin(np.linalg.norm(silicon["positions"] - 8.145, axis=1))
    moved = silicon.with_columns(positions=silicon["positions"] + [2.7, 1.3, 0.0])
    with pytest.raises(InvalidParameter, match="do not match"):
        _found(silicon, add_vacancies(moved, atoms=[0]))
    with pytest.raises(InvalidParameter, match="do not match"):
        _found(silicon, add_vacancies(silicon, atoms=[0, middle]))


def test_what_is_refused(silicon):
    defect = add_vacancies(silicon, atoms=[0])
    u, v = np.zeros(216), np.zeros(215)
    for charge, epsilon, a, b, options, message in (
        (np.nan, 12.0, u, v, {}, "charge must be finite"),
        (1, [1.0, 2.0], u, v, {}, "a number or a"),
        (1, np.eye(3) * np.nan, u, v, {}, "a number or a"),
        (1, np.eye(3) * 5 + np.eye(3, k=1), u, v, {}, "not symmetric"),
        (1, 0.5, u, v, {}, "eigenvalues of 1"),
        (
            1,
            12.0,
            v,
            v,
            {},
            "perfect_potential is one finite value for each of the 216",
        ),
        (1, 12.0, u, v * np.nan, {}, "defect_potential is one finite"),
        (1, 12.0, u, v, {"position": [0, 1]}, "position is"),
    ):
        with pytest.raises(InvalidParameter, match=message):
            finite_size_correction(silicon, defect, charge, epsilon, a, b, **options)
    other = System(positions=defect["positions"], box=Box(silicon.box.matrix * 1.01),
                   elements=["Si"] * 215)  # fmt: skip
    with pytest.raises(InvalidParameter, match="in the box of the perfect"):
        finite_size_correction(silicon, other, 1, 12.0, u, v)
    open_box = System(positions=silicon["positions"], elements=["Si"] * 216,
                      box=Box(silicon.box.matrix, pbc=(True, True, False)))  # fmt: skip
    with pytest.raises(InvalidParameter, match="periodic in every direction"):
        finite_size_correction(open_box, defect, 1, 12.0, u, v)
    matrix = silicon.box.matrix + np.diag([0.0, 0.0, 8.0])
    slab, gap = (
        System(positions=s["positions"], box=Box(matrix), elements=["Si"] * len(s))
        for s in (silicon, defect)
    )
    with pytest.raises(InvalidParameter, match="across the box vector c"):
        finite_size_correction(slab, gap, 1, 12.0, u, v)
    bare = System(positions=silicon["positions"], box=silicon.box)
    with pytest.raises(MissingProperty, match="element"):
        finite_size_correction(bare, defect, 1, 12.0, u, v)
    small = build_crystal("sc", 3.0, elements="Po")
    both = add_interstitials(small, "Po", positions=[[0.3, 0.0, 0.0]])
    with pytest.raises(InvalidParameter, match="take a larger cell"):
        finite_size_correction(
            small, both, 1, 12.0, [0.0], [0.0, 0.0], position=[0.1, 0.0, 0.0]
        )


# formation energies and levels ------------------------------------------------


def _held(perfect, defect, charge, shift):
    """The correction of a point charge at the first atom of the crystal, whose
    potentials lie higher by shift."""
    away = perfect.box.minimum_image(defect["positions"] - perfect["positions"][0])
    potential = np.zeros(len(defect))
    here = np.linalg.norm(away, axis=1) > 1e-9
    potential[here] = _point_charges(perfect.box.matrix, 12.0 * np.eye(3), away[here])[
        0
    ]
    potential = shift - charge * _COULOMB * potential
    return finite_size_correction(
        perfect, defect, charge, 12.0, np.zeros(len(perfect)), potential
    )


def _state(charge, energy, silicon, vbm=0.0):
    """A vacancy of silicon whose formation energy at the valence band maximum is
    the energy."""
    defect = add_vacancies(silicon, atoms=[0])
    correction = _held(silicon, defect, charge, 0.1)
    raw = energy - correction.energy - charge * vbm
    return defect_formation_energy(
        silicon, defect, -2160.0, raw - 2150.0, {"Si": -10.0}, vbm=vbm,
        correction=correction,
    )  # fmt: skip


def test_a_formation_energy_is_the_sum_of_its_parts(silicon):
    site = silicon["positions"][0]
    defect = add_interstitials(add_vacancies(silicon, atoms=[0]), "P", positions=[site])
    correction = _held(silicon, defect, 1, 0.05)
    assert correction.alignment == pytest.approx(0.05)
    result = defect_formation_energy(
        silicon, defect, -100.0, -98.5, {"Si": -5.0, "P": -7.0}, vbm=6.0,
        correction=correction,
    )  # fmt: skip
    assert result.added == {"P": 1, "Si": -1}
    # one P in from -7 eV, one Si out to -5 eV, one electron out to the VBM
    assert result.chemical == 7.0 - 5.0
    assert result.reference == 6.0
    assert (result.perfect, result.defect, result.charge) == (-100.0, -98.5, 1.0)
    by_hand = 1.5 + 2.0 + 6.0 + correction.point_charge + correction.alignment
    assert result.energy == pytest.approx(by_hand, abs=1e-12)
    np.testing.assert_allclose(result.at([0.0, 0.8]), [by_hand, by_hand + 0.8])
    neutral = defect_formation_energy(
        silicon, defect, -100.0, -98.0, {"Si": -5.0, "P": -7.0}
    )
    assert neutral.energy == 4.0 and neutral.charge == 0.0
    assert neutral.at(0.3) == 4.0
    with pytest.raises(InvalidParameter, match="no chemical potential of P"):
        defect_formation_energy(silicon, defect, -100.0, -98.0, {"Si": -5.0})
    with pytest.raises(InvalidParameter, match="needs the valence band maximum"):
        defect_formation_energy(
            silicon, defect, 0.0, 0.0, {"Si": 0.0, "P": 0.0}, correction=correction
        )
    with pytest.raises(InvalidParameter, match="must be finite"):
        defect_formation_energy(silicon, defect, 0.0, np.nan, {"Si": 0.0, "P": 0.0})


def test_transition_levels(silicon):
    """(2+/+) at 0.2, (+/0) at 0.5, (0/-) at 0.9 eV; a higher spin state of the
    neutral defect does not enter; the envelope is the least of the lines."""
    energies = {2: 3.0, 1: 3.2, 0: 3.7, -1: 4.6}
    states = [_state(q, e, silicon, vbm=1.7) for q, e in energies.items()]
    states.insert(0, _state(0, 3.9, silicon))
    result = charge_transition_levels(states, 1.1)
    np.testing.assert_array_equal(result.charges, [2, 1, 0, -1])
    np.testing.assert_allclose(result.energies, [3.0, 3.2, 3.7, 4.6])
    np.testing.assert_array_equal(result.states, [1, 2, 3, 4])
    np.testing.assert_array_equal(result.stable, [2, 1, 0, -1])
    np.testing.assert_allclose(result.transitions, [0.2, 0.5, 0.9])
    assert result.level(1, 0) == pytest.approx(0.5) == result.level(0, 1)
    assert result.level(2, 0) == pytest.approx(0.35)
    fermi = np.linspace(0.0, 1.1, 45)
    lines = np.array([s.at(fermi) for s in states])
    np.testing.assert_allclose(result.energy(fermi), lines.min(axis=0), atol=1e-12)
    assert result.energy(0.7) == pytest.approx(3.7)
    # the level is where the two are as stable
    assert states[2].at(0.5) == pytest.approx(states[3].at(0.5))
    # in a narrower gap the last level is out of it
    np.testing.assert_allclose(
        charge_transition_levels(states, 0.7).transitions, [0.2, 0.5]
    )
    with pytest.raises(InvalidParameter, match=r"no state of the charge 3"):
        result.level(3, 0)


def test_a_negative_u_center_skips_its_middle_charge(silicon):
    states = [_state(q, e, silicon) for q, e in {1: 2.0, 0: 2.8, -1: 3.0}.items()]
    result = charge_transition_levels(states, 1.0)
    np.testing.assert_array_equal(result.stable, [1, -1])
    np.testing.assert_allclose(result.transitions, [0.5])
    # three lines that meet at one point: the middle one is never lowest alone
    exact = [
        dataclasses.replace(states[0], charge=q, energy=e)
        for q, e in ((1.0, 2.0), (0.0, 2.5), (-1.0, 3.0))
    ]
    result = charge_transition_levels(exact, 1.0)
    assert (result.stable.tolist(), result.transitions.tolist()) == ([1, -1], [0.5])
    alone = charge_transition_levels(states[:1], 1.0)
    assert len(alone.transitions) == 0 and alone.stable.tolist() == [1.0]
    assert np.isnan(alone.levels).all()


def test_states_that_do_not_go_together(silicon):
    state = _state(1, 2.0, silicon)
    other = defect_formation_energy(silicon, silicon, 0.0, 0.0, {})
    for states, gap, message in (
        ([], 1.0, "one state or more"),
        ([state, other], 1.0, "differ in their atoms"),
        ([state], 0.0, "gap must be positive"),
    ):
        with pytest.raises(InvalidParameter, match=message):
            charge_transition_levels(states, gap)


def test_carriers_in_the_bands():
    """Two k-points and three bands: valence, a level in the gap, conduction."""
    e = np.array([[[0.0, 1.0, 2.0], [-0.5, 1.1, 2.6]]])
    f = np.array([[[1.0, 0.5, 0.0], [1.0, 0.5, 0.0]]])
    w = [0.25, 0.75]
    result = band_filling(e, f, w, 0.1, 1.9)
    assert (result.electrons, result.holes) == (0.0, 0.0)
    f[0, 0, 2], f[0, 1, 0] = 0.4, 0.9
    with pytest.warns(UserWarning, match=r"0.200 electrons .* and 0.150 holes"):
        result = band_filling(e, f, w, 0.1, 1.9)
    assert result.electrons == pytest.approx(2 * 0.25 * 0.4)
    assert result.holes == pytest.approx(2 * 0.75 * 0.1)
    # a state 0.05 eV within the gap is one of the band
    with pytest.warns(UserWarning):
        assert band_filling(e, f, w, -0.05, 2.05) == result
    # with two spins a band holds one electron
    with pytest.warns(UserWarning):
        both = band_filling(np.repeat(e, 2, 0), np.repeat(f, 2, 0), w, 0.1, 1.9)
    assert both.electrons == pytest.approx(result.electrons)
    # the bands of the cell lie higher: the edges follow
    with pytest.warns(UserWarning):
        assert band_filling(e + 5.0, f, w, 0.1, 1.9, shift=5.0) == result
    with pytest.raises(InvalidParameter, match="are .spins, k-points, bands"):
        band_filling(e, f[:, :1], w, 0.1, 1.9)
    with pytest.raises(InvalidParameter, match="cbm must be above"):
        band_filling(e, f, w, 2.0, 1.9)
