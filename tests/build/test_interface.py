# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Matched interfaces and twisted layers: the search against brute force, known angles
and misfits, and the cells that are built."""

import itertools
from math import acos, degrees, gcd, sqrt

import numpy as np
import pytest

import mdapy as mp
from mdapy.build import (
    LatticeMatch,
    build_crystal,
    build_interface,
    commensurate_twists,
    match_lattices,
)
from mdapy.errors import InvalidParameter
from mdapy.identify import CommonNeighborAnalysis
from mdapy.neighbor import NeighborList
from mdapy.transform import replicate

ALUMINUM = build_crystal("fcc", 4.05, elements="Al")
COPPER = build_crystal("fcc", 3.615, elements="Cu")
TITANIUM = build_crystal("hcp", 2.95, c=4.68, elements="Ti")
GRAPHENE = build_crystal("graphene", 2.46, c=3.35, elements="C")
NITRIDE = build_crystal("graphene", 2.50, c=3.35, elements=["B", "N"])
CLOSE = ((1, 1, 1), (1, 1, 1))


def one_atom(a, b, angle):
    """A lattice of one atom, with the two vectors of its (001) plane."""
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    matrix = [[a, 0, 0], [b * c, b * s, 0], [0, 0, 3.0]]
    return mp.System(np.zeros((1, 3)), mp.Box(matrix), elements="Cu")


def disulfide():
    """A sheet of MoS2 in vacuum."""
    box = mp.Box([[3.16, 0, 0], [-1.58, 1.58 * sqrt(3), 0], [0, 0, 20.0]])
    x = np.array([[1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.578], [2 / 3, 1 / 3, 0.422]])
    return mp.System(x @ box.matrix, box, elements=["Mo", "S", "S"])


def numbers(matches):
    """What does not depend on the setting of the cells."""
    return sorted(
        (m.cells, m.atoms, round(m.area, 4), round(m.max_strain, 5), round(m.angle, 3))
        for m in matches
    )


def distances(system, cutoff):
    """(N, n) the sorted distances of each atom to its neighbors, all as many."""
    found = NeighborList.build(system, cutoff)
    order = np.lexsort([found.distances, found.i])
    return np.asarray(found.distances)[order].reshape(len(system), -1)


# ----- the search ---------------------------------------------------------------


def turns(fold):
    """The rotations of a plane lattice and its mirrors, on row vectors."""
    out = []
    for k in range(fold):
        t = 2 * np.pi * k / fold
        c, s = np.cos(t), np.sin(t)
        out.append(np.array([[c, s], [-s, c]]))
    return out + [r @ np.diag([1, -1]) for r in out]


@pytest.mark.parametrize(
    ("one", "two", "groups", "strain", "cells", "reach"),
    [
        # hexagonal on square
        ((3.0, 3.0, 120), (2.9, 2.9, 90), (turns(6), turns(4)), 0.08, 10, 12),
        # two hexagonal
        ((3.0, 3.0, 120), (2.6, 2.6, 120), (turns(6), turns(6)), 0.08, 9, 13),
        # rectangular on oblique, which has no mirror
        ((3.0, 3.9, 90), (3.1, 3.7, 97), (turns(2), turns(2)[:2]), 0.08, 7, 10),
    ],
)
def test_the_search_finds_all(one, two, groups, strain, cells, reach):
    # every pair of integer matrices, those of the first in all cells of up to so many
    # sites and those of the second with entries up to reach
    lower, upper = (one_atom(*v).box.matrix[:2, :2] for v in (one, two))
    square = np.array(list(itertools.product(range(-reach, reach + 1), repeat=4)))
    square = square.reshape(-1, 2, 2)
    sizes = np.round(np.linalg.det(square)).astype(int)
    short = square[(np.abs(square).max(axis=(1, 2)) <= 3) & (sizes == 1)]
    ratio = np.linalg.det(lower) / np.linalg.det(upper)
    best = {}
    for count in range(1, cells + 1):
        area = count * ratio
        near = (sizes > area / (1 + strain) ** 2) & (sizes < area / (1 - strain) ** 2)
        films = square[near]
        for k in (k for k in range(1, count + 1) if count % k == 0):
            for j in range(k):
                # a cell with both vectors short
                m = np.array([[count // k, j], [0, k]])
                for _ in range(4):
                    m = min(
                        (u @ m for u in short),
                        key=lambda v: np.linalg.norm(v @ lower, axis=1).sum(),
                    )
                e = np.linalg.solve(films @ upper, m @ lower)
                principal = np.linalg.svd(e, compute_uv=False)
                largest = np.abs(principal - 1).max(axis=1)
                for x, size in zip(e[largest <= strain], largest[largest <= strain]):
                    # the deformation as the first of those the symmetry makes alike
                    alike = [
                        q.T @ x @ p
                        for p, q in itertools.product(*groups)
                        if np.linalg.det(p @ q) > 0
                    ]
                    angles = [
                        degrees(np.arctan2(v[0, 1] - v[1, 0], np.trace(v)))
                        for v in alike
                    ]
                    key = min(tuple((np.round(v, 5) + 0.0).ravel()) for v in alike)
                    angle = round(min(abs(t) for t in angles), 3)
                    best.setdefault(key, (count, angle, size))
    assert len(best) > 3
    matches = match_lattices(
        one_atom(*one),
        one_atom(*two),
        max_strain=strain,
        max_area=(cells + 0.5) * np.linalg.det(lower),
    )
    found = sorted((m.cells[0], round(abs(m.angle), 3), m.max_strain) for m in matches)
    assert np.array(found) == pytest.approx(np.array(sorted(best.values())), abs=2e-3)
    areas = [m.area for m in matches]
    assert areas == sorted(areas)


def test_a_match_near_a_tie_of_the_reduced_cell():
    # a square lattice on one sheared by 1%: the shortest vectors of the larger cells are
    # not the images of each other, and each cell of the square must still be found
    square, sheared = one_atom(3, 3, 90), one_atom(3, 3, 90 + degrees(0.01))
    matches = match_lattices(square, sheared, max_strain=0.0051, max_area=10)
    assert [m.cells for m in matches] == [(1, 1)]
    assert matches[0].max_strain == pytest.approx(0.005, rel=0.01)


def test_identical_lattices():
    matches = match_lattices(COPPER, COPPER, surfaces=CLOSE, max_strain=0, max_area=40)
    # the crystal itself, its twin, and the two sigma 7 boundaries
    assert [m.cells for m in matches] == [(1, 1), (1, 1), (7, 7), (7, 7)]
    assert [m.angle for m in matches] == pytest.approx(
        [0, 60, 21.786789, 38.213211], abs=1e-5
    )
    assert matches[0].area == pytest.approx(sqrt(3) / 4 * 3.615**2)
    assert matches[0].spacings == pytest.approx((3.615 / sqrt(3),) * 2)
    assert all(m.max_strain < 1e-9 for m in matches)


def test_known_misfit():
    nickel = build_crystal("fcc", 3.52, elements="Ni")
    match = match_lattices(COPPER, nickel, surfaces=CLOSE)[0]
    misfit = 3.615 / 3.52 - 1
    assert match.strain == pytest.approx((misfit, misfit, 0), abs=1e-12)
    assert match.max_strain == pytest.approx(misfit)
    # and on the other side
    match = match_lattices(nickel, COPPER, surfaces=CLOSE)[0]
    assert match.max_strain == pytest.approx(1 - 3.52 / 3.615)
    # a film turned by 45° on a cubic surface: a sqrt(2) on a
    film = build_crystal("fcc", 3.615 * sqrt(2) * 0.99, elements="Al")
    match = match_lattices(
        COPPER, film, directions=((1, 0, 0), (1, 0, 0)), max_area=14
    )[-1]
    assert match.cells == (2, 1)
    assert abs(match.angle) == pytest.approx(45)
    assert match.max_strain == pytest.approx(1 / 0.99 - 1)


def test_the_setting_of_the_cells_does_not_matter():
    first = match_lattices(ALUMINUM, TITANIUM, surfaces=((1, 1, 1), (0, 0, 0, 1)))
    assert len(first) > 5
    # the primitive cell of fcc, whose (001) plane is (111), and a turned one of it
    half = 4.05 / 2
    primitive = half * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    primitive = mp.System(np.zeros((1, 3)), mp.Box(primitive), elements="Al")
    large = replicate(TITANIUM, (2, 1, 2))
    again = match_lattices(primitive, large, surfaces=((1, 1, 1), (0, 0, 1)))
    assert numbers(again) == numbers(first)
    # an oriented cell with z along [111]
    oriented = build_crystal(
        "fcc", 4.05, elements="Al", orientation=[(1, -1, 0), (1, 1, -2), (1, 1, 1)]
    )
    assert numbers(match_lattices(oriented, TITANIUM)) == numbers(first)


def test_angles_and_directions():
    surfaces = ((0, 0, 1), (0, 0, 0, 1))
    given = {"surfaces": surfaces, "max_strain": 0.05, "max_area": 150}
    directions = ((1, 1, 0), (1, 1, -2, 0))
    every = match_lattices(ALUMINUM, TITANIUM, directions=directions, **given)
    some = match_lattices(
        ALUMINUM, TITANIUM, directions=directions, angles=(-0.5, 0.5), **given
    )
    assert 0 < len(some) < len(every)
    for match in some:
        assert abs(match.angle) < 0.5
        assert match.directions == ((1, 1, 0), (1, 1, 0))  # [11-20] in three indices
    assert numbers(some) == numbers(m for m in every if abs(m.angle) <= 0.5)
    # counted from <100>, 45° away, the same matches are at 45° less whole turns
    turned = match_lattices(
        ALUMINUM,
        TITANIUM,
        directions=((1, 0, 0), (1, 1, -2, 0)),
        angles=(44.5, 45.5),
        **given,
    )
    assert [m.cells for m in turned] == [m.cells for m in some]


def test_atoms_of_other_kinds_are_told_apart():
    # as one element the sheet has six turns, as two three
    assert len(match_lattices(GRAPHENE, GRAPHENE, max_strain=0, max_area=6)) == 1
    both = match_lattices(NITRIDE, NITRIDE, max_strain=0, max_area=6)
    assert [m.angle for m in both] == pytest.approx([0, 60])


# ----- twists -------------------------------------------------------------------


def test_twists_of_graphene():
    twists = commensurate_twists(GRAPHENE, max_atoms=1000)
    assert twists[0].angle == pytest.approx(21.786789, abs=1e-6)
    assert twists[0].atoms == (14, 14)
    # the angles and atoms of Lopes dos Santos et al. by m and r, at 30° or below
    wanted = set()
    for m, r in itertools.product(range(1, 40), repeat=2):
        cells = 3 * m * m + 3 * m * r + r * r
        angle = degrees(acos((cells - r * r / 2) / cells))
        cells = cells if r % 3 else cells // 3
        if gcd(m, r) == 1 and 4 * cells <= 1000:
            wanted.add((4 * cells, round(min(angle, 60 - angle), 6)))
    found = [(sum(t.atoms), round(t.angle, 6)) for t in twists]
    assert found == sorted(wanted)
    assert all(t.max_strain < 1e-9 for t in twists)


def test_twists_are_matches_without_strain():
    for sheet in (GRAPHENE, NITRIDE, one_atom(3, 3, 90)):
        twists = commensurate_twists(sheet, max_atoms=40 * len(sheet))
        area = abs(np.linalg.det(sheet.box.matrix[:2, :2]))
        matches = match_lattices(sheet, sheet, max_strain=0, max_area=20.5 * area)
        assert numbers(twists) == numbers(m for m in matches if m.cells[0] > 1)
        assert twists


def test_the_twist_closest_to_an_angle():
    twists = commensurate_twists(GRAPHENE, angle=1.05, max_atoms=12000)
    assert twists[0].angle == pytest.approx(1.05, abs=0.001)  # (m, r) = (31, 1)
    assert sum(twists[0].atoms) == 11908
    off = [abs(t.angle - 1.05) for t in twists]
    assert off == pytest.approx(sorted(off), abs=1e-5)
    # the same bilayers on the other side of 30°, and of another turn of the lattice
    first = commensurate_twists(GRAPHENE, angle=38, max_atoms=28)
    assert [t.angle for t in first] == pytest.approx([38.213211])
    square = commensurate_twists(one_atom(3, 3, 90), angle=37, max_atoms=10)
    assert [t.angle for t in square] == pytest.approx([36.869898])
    assert commensurate_twists(GRAPHENE, max_atoms=27) == ()


# ----- the cells ----------------------------------------------------------------


@pytest.mark.parametrize("surface", [(1, 1, 1), (0, 0, 1), (1, 1, 0), (2, 1, 0)])
def test_a_crystal_on_itself_is_the_crystal(surface):
    match = match_lattices(COPPER, COPPER, surfaces=(surface,) * 2, max_strain=0)[0]
    assert match.angle == 0
    for layers in ((4, 5), (2, 3, 2)):
        crystal = build_interface(match, layers)
        assert len(crystal) == sum(layers) * match.atoms[0]
        assert crystal.box.volume / len(crystal) == pytest.approx(3.615**3 / 4)
        crystal = replicate(crystal, (4, 3, 2))
        apart = distances(crystal, 3.8)
        assert apart.shape[1] == 18
        assert apart[:, :12] == pytest.approx(3.615 / sqrt(2))
        assert apart[:, 12:] == pytest.approx(3.615)


def test_a_crystal_of_several_atoms_on_itself():
    # wurtzite, which has a polar axis, without a change of its density or its bonds
    crystal = build_crystal("wurtzite", 3.25, c=5.2, elements=["Zn", "O"])
    match = match_lattices(crystal, crystal, max_strain=0)[0]
    stack = build_interface(match, (2, 1), terminations=(1, 1))
    assert stack.box.volume == pytest.approx(3 * crystal.box.volume)
    stack = replicate(stack, (4, 4, 1))
    bonds = distances(stack, 2.2)
    wanted = distances(replicate(crystal, (4, 4, 3)), 2.2)
    assert np.sort(bonds, axis=0) == pytest.approx(np.sort(wanted, axis=0))


def test_a_twin():
    twin = match_lattices(COPPER, COPPER, surfaces=CLOSE, max_strain=0)[1]
    stack = replicate(build_interface(twin, (6, 6)), (4, 4, 1))
    found = CommonNeighborAnalysis().compute(stack)
    # one plane of hcp atoms at each of the two boundaries
    counts = np.bincount(np.asarray(found.structure), minlength=3)
    assert counts[1] == 10 * 16 and counts[2] == 2 * 16


def test_an_interface_of_titanium_on_aluminum():
    match = match_lattices(
        ALUMINUM, TITANIUM, surfaces=((1, 1, 1), (0, 0, 0, 1)), max_strain=0.02
    )[0]
    assert match.cells == (13, 12)
    spacings = (4.05 / sqrt(3), 4.68)
    assert match.spacings == pytest.approx(spacings)
    system = build_interface(match, (6, 4))
    grain = np.asarray(system["grain"])
    assert (np.bincount(grain) == [6 * 13, 4 * 24]).all()
    assert set(system["element"][grain == 0]) == {"Al"}
    assert set(system["element"][grain == 1]) == {"Ti"}
    # the substrate has its density, the height that of both crystals
    matrix = system.box.matrix
    area = abs(np.linalg.det(matrix[:2, :2]))
    assert area == pytest.approx(match.area)
    assert area == pytest.approx(13 * sqrt(3) / 4 * 4.05**2)
    assert matrix[2, 2] == pytest.approx(6 * spacings[0] + 4 * spacings[1])
    assert matrix[0, 1] == matrix[0, 2] == matrix[1, 2] == 0
    # both are their crystals in the cell: aluminum without strain, titanium with the
    # strain of the match along x and y
    z = system["positions"][:, 2]
    bulk = (z > spacings[0] * 1.5) & (z < spacings[0] * 4.5)
    found = NeighborList.build(system, 3.0)
    near = np.asarray(found.distances)[bulk[found.i]]
    assert near == pytest.approx(4.05 / sqrt(2)) and len(near) == 12 * bulk.sum()
    kinds = CommonNeighborAnalysis().compute(replicate(system, (2, 2, 1))).structure
    kinds = np.asarray(kinds).reshape(4, -1)[0]
    assert (kinds[bulk] == 1).all()
    inner = (grain == 1) & (z > 6 * spacings[0] + 4.0) & (z < matrix[2, 2] - 4.0)
    assert inner.sum() > 40 and (kinds[inner] == 2).all()
    pairs = inner[found.i] & (np.abs(z[found.i] - z[found.j]) < 0.1)
    assert np.asarray(found.distances)[pairs] == pytest.approx(
        2.95 * (1 + match.strain[0])
    )


def test_the_cell_in_the_axes_of_the_crystals():
    # the strain and the vectors against the cell that is built
    matches = match_lattices(
        ALUMINUM,
        TITANIUM,
        surfaces=((0, 0, 1), (0, 0, 0, 1)),
        directions=((1, 0, 0), (1, 1, -2, 0)),
        max_strain=0.05,
        max_area=110,
    )
    assert any(abs(m.strain[2]) > 1e-3 for m in matches)
    for match in matches:
        cell = build_interface(match, (1, 1)).box.matrix[:2, :2]
        on, film = (
            v @ c.box.matrix for v, c in zip(match.vectors, (ALUMINUM, TITANIUM))
        )
        assert cell @ cell.T == pytest.approx(on @ on.T)
        # the film without strain, turned so that the strain is symmetric
        xx, yy, xy = match.strain
        free = cell @ np.linalg.inv([[1 + xx, xy], [xy, 1 + yy]])
        assert free @ free.T == pytest.approx(film @ film.T)
        assert np.abs(np.linalg.eigvalsh([[xx, xy], [xy, yy]])).max() == (
            pytest.approx(match.max_strain)
        )
        # the angle between [100] of aluminum and [11-20] of titanium: both are at some
        # angle from the first vector of the cell
        along = np.degrees(np.arctan2(on[0, 1], on[0, 0]))
        x = np.array([0.5, sqrt(3) / 2])  # [11-20] in the box of titanium
        side = np.array([-x[1], x[0]])
        free_angle = np.degrees(np.arctan2(free[0, 1], free[0, 0]))
        in_film = np.degrees(np.arctan2(film[0, :2] @ side, film[0, :2] @ x))
        turned = along + free_angle - in_film - match.angle
        assert abs(turned - 360 * round(turned / 360)) < 1e-6


@pytest.mark.parametrize("share", [0.0, 0.5, 1.0])
def test_the_share_of_the_strain(share):
    nickel = build_crystal("fcc", 3.52, elements="Ni")
    match = match_lattices(COPPER, nickel, surfaces=CLOSE)[0]
    system = build_interface(match, (3, 3), film_share=share)
    a = system.box.matrix[0, 0] * sqrt(2)
    assert a == pytest.approx(3.52 ** (1 - share) * 3.615**share)
    # the spacing of the planes stays that of each crystal
    z = system["positions"][:, 2]
    for k, spacing in enumerate((3.615 / sqrt(3), 3.52 / sqrt(3))):
        assert np.diff(z[system["grain"] == k]) == pytest.approx(spacing)


def test_gap_vacuum_and_translation():
    match = match_lattices(COPPER, GRAPHENE, surfaces=((1, 1, 1), (0, 0, 1)),
                           max_strain=0.05)[0]  # fmt: skip
    assert match.cells == (1, 1)
    sheet = build_interface(match, (4, 1), gap=3.1, vacuum=12)
    z = sheet["positions"][:, 2]
    assert np.diff(z) == pytest.approx([3.615 / sqrt(3)] * 3 + [3.1, 0], abs=1e-9)
    assert sheet.box.matrix[2] == pytest.approx([0, 0, np.ptp(z) + 12])
    assert z.min() == pytest.approx(6)
    moved = build_interface(match, (4, 1), gap=3.1, vacuum=12, translation=(0.3, 0.2))
    change = sheet.box.to_fractional(moved["positions"] - sheet["positions"])
    change = (change - np.round(change)) @ sheet.box.matrix
    assert change[:4] == pytest.approx(0, abs=1e-9)
    assert change[4:] == pytest.approx(np.array([[0.3, 0.2, 0]] * 2))
    # by default the mean of the gaps
    z = build_interface(match, (4, 1))["positions"][:, 2]
    assert z[4] - z[3] == pytest.approx((3.615 / sqrt(3) + 3.35) / 2)


def test_terminations():
    # the planes of a perovskite are SrO and TiO2 in turn
    titanate = build_crystal("perovskite", 3.905, elements=["Sr", "Ti", "O"])
    aluminate = build_crystal("perovskite", 3.79, elements=["La", "Al", "O"])
    match = match_lattices(titanate, aluminate, max_strain=0.04)[0]
    assert match.atoms == (5, 5)
    met = {}
    for cuts in itertools.product((0, 1), repeat=2):
        system = build_interface(match, (2, 2), vacuum=10, terminations=cuts)
        z, grain = system["positions"][:, 2], np.asarray(system["grain"])
        element = np.array(list(system["element"]))
        top = (grain == 0) & (z > z[grain == 0].max() - 0.1)
        low = (grain == 1) & (z < z[grain == 1].min() + 0.1)
        met[cuts] = "".join(sorted(element[top])), "".join(sorted(element[low]))
        assert np.diff(np.unique(z.round(6))) == pytest.approx(
            [3.905 / 2] * 3 + [(3.905 + 3.79) / 4] + [3.79 / 2] * 3
        )
    assert met == {
        (0, 0): ("OOTi", "LaO"),
        (0, 1): ("OOTi", "AlOO"),
        (1, 0): ("OSr", "LaO"),
        (1, 1): ("OSr", "AlOO"),
    }


def test_twisted_layers():
    twist = commensurate_twists(GRAPHENE)[0]
    bilayer = build_interface(twist, (1, 1), vacuum=15)
    assert len(bilayer) == 28
    z, grain = bilayer["positions"][:, 2], np.asarray(bilayer["grain"])
    assert np.ptp(z) == pytest.approx(3.35)
    bond = 2.46 / sqrt(3)
    found = NeighborList.build(replicate(bilayer, (2, 2, 1)), 1.5)
    assert np.bincount(found.i).tolist() == [3] * 112
    assert np.asarray(found.distances) == pytest.approx(bond)
    # the bonds of the two layers are 21.79° apart, of 120°
    large = replicate(bilayer, (2, 2, 1))
    apart = large["positions"][found.j] - large["positions"][found.i]
    apart = large.box.to_fractional(apart)
    apart = (apart - np.round(apart)) @ large.box.matrix
    angle = np.mod(np.degrees(np.arctan2(apart[:, 1], apart[:, 0])), 60)
    layer = np.asarray(large["grain"])[found.i]
    turned = np.median(angle[layer == 1]) - np.median(angle[layer == 0])
    assert min(turned % 60, -turned % 60) == pytest.approx(21.786789, abs=1e-5)
    # three layers turned to and fro: the third over the first
    three = build_interface(twist, (1, 1, 1), vacuum=15)
    x, grain = three["positions"], np.asarray(three["grain"])
    assert (np.bincount(grain) == 14).all()
    assert x[grain == 2] - x[grain == 0] == pytest.approx(
        np.tile([0, 0, 6.7], (14, 1)), abs=1e-9
    )


def test_twisted_disulfide():
    twists = commensurate_twists(disulfide(), max_atoms=42)
    assert [t.angle for t in twists] == pytest.approx([21.786789, 38.213211])
    for twist in twists:
        system = build_interface(twist, (1, 1), gap=3.0, vacuum=15)
        assert len(system) == 42
        z, grain = system["positions"][:, 2], np.asarray(system["grain"])
        assert np.ptp(z) == pytest.approx(2 * 0.156 * 20 + 3.0)
        # six sulfur atoms around every molybdenum atom, all of its own layer
        found = NeighborList.build(system, 2.6)
        metal = np.array(list(system["element"])) == "Mo"
        assert (np.bincount(found.i)[metal] == 6).all()
        assert (grain[found.i] == grain[found.j]).all()


def test_columns():
    salt = build_crystal("rocksalt", 4.2, elements=["Mg", "O"])
    salt = salt.with_columns(charge=np.repeat([2.0, -2.0], 4), id=np.arange(1, 9))
    match = match_lattices(salt, build_crystal("fcc", 4.05, elements="Ag"),
                           max_strain=0.05)[0]  # fmt: skip
    system = build_interface(match, (2, 3))
    charge = np.asarray(system["charge"])
    assert charge.sum() == 0 and (charge[system["grain"] == 1] == 0).all()
    assert (np.abs(charge[system["grain"] == 0]) == 2).all()
    assert "id" not in system.table.columns


# ----- errors -------------------------------------------------------------------


def test_errors_of_the_search():
    slab = COPPER.with_box(mp.Box(COPPER.box.matrix, pbc=(True, True, False)))
    for bad in (
        {"max_strain": -0.1},
        {"max_strain": 0.5},
        {"max_area": 0},
        {"surfaces": (1, 1, 1)},
        {"surfaces": ((1, 1), (0, 0, 1))},
        {"surfaces": ((0, 0, 0), (0, 0, 1))},
        {"surfaces": (("a", 1, 1), (0, 0, 1))},
        {"surfaces": ((0, 0, 0, 1), (0, 0, 1))},  # not hexagonal
        {"directions": ((0, 0, 1), None)},  # not in the surface
        {"directions": 1},
        {"angles": (1, 0)},
        {"angles": 3},
        {"angles": "no"},
        {"substrate": slab},
        {"film": "Cu"},
    ):
        given = {"substrate": COPPER, "film": ALUMINUM} | bad
        with pytest.raises(InvalidParameter):
            match_lattices(given.pop("substrate"), given.pop("film"), **given)
    with pytest.raises(InvalidParameter, match="third index"):
        match_lattices(TITANIUM, COPPER, surfaces=((1, 0, 0, 0), (0, 0, 1)))
    assert match_lattices(COPPER, ALUMINUM, max_area=1) == ()
    assert match_lattices(COPPER, ALUMINUM, max_strain=0.0) == ()
    with pytest.raises(InvalidParameter, match="hexagonal and square"):
        commensurate_twists(one_atom(3, 4, 90))


def test_errors_of_the_build():
    match = match_lattices(COPPER, COPPER)[0]
    assert isinstance(match, LatticeMatch)
    assert repr(match) == (
        "LatticeMatch(area=6.53, cells=(1, 1), atoms=(1, 1), "
        "strain=(0.0000, 0.0000, 0.0000), angle=0.00)"
    )
    for layers, bad in (
        ((4,), {}),
        ((4, 0), {}),
        ((4, 1.5), {}),
        ((1, 1), {"gap": -1}),
        ((1, 1), {"vacuum": -1}),
        ((1, 1), {"film_share": 1.1}),
        ((1, 1), {"translation": 1}),
        ((1, 1), {"terminations": (0, 1)}),
        ((1, 1), {"terminations": 0}),
    ):
        with pytest.raises(InvalidParameter):
            build_interface(match, layers, **bad)
    with pytest.raises(InvalidParameter, match="match_lattices"):
        build_interface(None, (1, 1))
    sheets = commensurate_twists(disulfide(), max_atoms=42)
    with pytest.raises(InvalidParameter, match="give the gap"):
        build_interface(sheets[0], (1, 1))
