# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Coincidence site lattices and bicrystals against brute force, against pymatgen and
the literature, and by their symmetry."""

import itertools

import numpy as np
import pytest

import mdapy
from mdapy.build import (
    GrainBoundary,
    TwinBoundary,
    add_vacuum,
    build_bicrystal,
    build_crystal,
    coincidence_boundaries,
)
from mdapy.build._grain_boundary import _Bicrystal
from mdapy.calculators import EAM
from mdapy.errors import InvalidParameter
from mdapy.identify import CommonNeighborAnalysis
from mdapy.neighbor import NeighborList

X, D, T = (0, 0, 1), (1, 1, 0), (1, 1, 1)

# a boundary of each kind
BOUNDARIES = [
    (X, 5, (3, 1, 0)),
    (D, 3, (1, -1, 1)),
    (D, 9, (2, -2, 1)),
    (X, 5, (1, 0, 0)),
    (X, 5, X),
    (T, 7, T),
    (X, 5, (3, 1, 2)),
]
CRYSTALS = {
    "sc": ("Po",),
    "fcc": ("Cu",),
    "bcc": ("Fe",),
    "diamond": ("Si",),
    "rocksalt": ("Na", "Cl"),
    "zincblende": ("Zn", "S"),
    "l1_2": ("Ni", "Al"),
}


def crystal(structure, a=4.0):
    return build_crystal(structure, a, elements=CRYSTALS[structure])


def on_lattice(points, structure):
    """Whether points, in lattice constants, are sites of the Bravais lattice."""
    whole = np.abs(2 * points - np.round(2 * points)).max(axis=-1) < 1e-9
    twice = np.round(2 * points).astype(int)
    if structure == "sc":
        return whole & (twice % 2 == 0).all(axis=-1)
    if structure == "bcc":
        return whole & (np.ptp(twice % 2, axis=-1) == 0)
    return whole & (twice.sum(axis=-1) % 2 == 0)


# ----- sigma, angles and planes -------------------------------------------------


@pytest.mark.parametrize("structure", ["sc", "fcc", "bcc"])
@pytest.mark.parametrize(
    "axis, sigma", [(X, 5), (D, 3), (D, 11), (T, 7), ((2, 1, 0), 7)]
)
def test_one_site_in_sigma_belongs_to_both_grains(structure, axis, sigma):
    boundary = GrainBoundary(axis, sigma, axis)
    r = boundary.rotation
    np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-14)
    assert np.linalg.det(r) == pytest.approx(1.0)
    np.testing.assert_allclose(r @ axis, axis, atol=1e-14)
    assert np.degrees(np.arccos((np.trace(r) - 1) / 2)) == pytest.approx(boundary.angle)
    # the sites in a cube of side sigma, which repeats the coincidence lattice
    half = np.arange(2 * sigma) / 2
    sites = np.stack(np.meshgrid(half, half, half, indexing="ij"), -1).reshape(-1, 3)
    sites = sites[on_lattice(sites, structure)]
    both = on_lattice(sites @ r, structure)
    assert both.sum() * sigma == len(sites)


@pytest.mark.parametrize("axis, period", [(X, 90.0), (D, 180.0), (T, 120.0)])
def test_the_angles_of_sigma_as_pymatgen(axis, period):
    interface = pytest.importorskip("pymatgen.core.interface")
    theirs = interface.GrainBoundaryGenerator.enum_sigma_cubic(50, list(axis))
    ours = {}
    for b in coincidence_boundaries(axis, max_sigma=50):
        if b.kind == "twist":
            ours.setdefault(b.sigma, set()).add(round(b.angle, 4))
    # theirs folded by the symmetry of the axis
    folded = {
        s: {round(min(x % period, -x % period), 4) for x in angles if x % period > 1e-6}
        for s, angles in theirs.items()
    }
    assert ours == folded and len(ours) > 5


def test_the_symmetric_planes_of_the_literature():
    known = {
        X: {
            5: {(3, 1, 0): 36.87, (2, 1, 0): 53.13},
            13: {(5, 1, 0): 22.62, (3, 2, 0): 67.38},
            17: {(4, 1, 0): 28.07, (5, 3, 0): 61.93},
        },
        D: {
            3: {(1, -1, 2): 70.53, (1, -1, 1): 109.47},
            9: {(1, -1, 4): 38.94, (2, -2, 1): 141.06},
            11: {(1, -1, 3): 50.48, (3, -3, 2): 129.52},
        },
    }
    for axis, sigmas in known.items():
        listed = coincidence_boundaries(axis, max_sigma=17)
        assert [b.sigma for b in listed] == sorted(b.sigma for b in listed)
        for sigma, planes in sigmas.items():
            found = {
                b.plane: round(b.angle, 2)
                for b in listed
                if b.sigma == sigma and b.kind == "symmetric tilt"
            }
            assert found == planes
    # (111) planes hold no axis [123]: twist boundaries only
    assert {b.kind for b in coincidence_boundaries((1, 2, 3), max_sigma=9)} == {"twist"}


def test_kinds_and_choice_of_the_rotation():
    assert GrainBoundary(X, 5, (6, 2, 0)).plane == (3, 1, 0)
    assert GrainBoundary(X, 5, (3, 1, 0)).other_plane == (3, -1, 0)
    assert GrainBoundary(X, 5, (3, 1, 0)).kind == "symmetric tilt"
    asymmetric = GrainBoundary(X, 5, (1, 0, 0))
    assert asymmetric.kind == "asymmetric tilt"
    assert sorted(map(abs, asymmetric.other_plane)) == [0, 3, 4]
    assert GrainBoundary(X, 5, X).kind == "twist"
    assert GrainBoundary(X, 5, (3, 1, 2)).kind == "mixed"
    # two rotations about [110] have sigma 33
    assert GrainBoundary(D, 33, D).angle == pytest.approx(20.05, abs=0.01)
    assert GrainBoundary(D, 33, D, 58.99).angle == pytest.approx(58.99, abs=0.01)
    b = GrainBoundary(D, 9, (2, -2, 1))
    assert b == GrainBoundary(D, 9, (2, -2, 1), b.angle) and hash(b)
    normal = b.rotation @ b.other_plane
    np.testing.assert_allclose(normal, b.plane, atol=1e-12)


@pytest.mark.parametrize(
    "arguments, message",
    [
        (((0, 0, 0), 5, X), "axis must be three integers"),
        ((X, 5, (1, 0)), "plane must be three integers"),
        ((X, 5, (1, 0.5, 0)), "plane must be three integers"),
        ((X, 5, "abc"), "plane must be three integers"),
        ((X, 4, X), "sigma must be odd"),
        ((X, 1, X), "sigma must be odd"),
        ((X, 5.0, X), "sigma must be odd"),
        ((X, 7, X), "no rotation about"),
        ((X, 5, X, 40.0), r"the angles of sigma 5 .* are 36.87, 53.13"),
    ],
)
def test_boundaries_that_are_not(arguments, message):
    with pytest.raises(InvalidParameter, match=message):
        GrainBoundary(*arguments)


# ----- bicrystals ---------------------------------------------------------------


@pytest.mark.parametrize("structure", list(CRYSTALS))
@pytest.mark.parametrize("case", BOUNDARIES)
def test_each_grain_is_the_crystal(structure, case):
    """Turned back, the atoms of each grain are sites of the crystal, as many as its
    density asks, in a box periodic for both."""
    boundary, a = GrainBoundary(*case), 4.0
    unit = crystal(structure, a)
    shift = np.array([0.3, 0.7])
    system = build_bicrystal(unit, boundary, thickness=12.0, translation=shift)
    box, x, grain = system.box, system["positions"], system["grain"]
    assert len(system) / box.volume == pytest.approx(len(unit) / a**3, rel=1e-12)
    assert box.matrix[0, 1] == box.matrix[0, 2] == box.matrix[1, 2] == 0.0
    names = np.array(system.table["element"].to_list())

    normal = np.array(boundary.plane) / np.linalg.norm(boundary.plane)
    geometry = _Bicrystal(unit, boundary)
    np.testing.assert_allclose(geometry.grains[0].turn @ normal, [0, 0, 1], atol=1e-12)
    basis = unit.box.to_fractional(unit["positions"])
    kinds = np.array(unit.table["element"].to_list())
    for g, back in enumerate((np.eye(3), boundary.rotation.T)):
        turn = back @ geometry.grains[0].turn.T
        mine = grain == g
        # unwrapped: the box vectors are periods of each grain in the plane
        sites = x[mine] @ turn.T / a
        for v in box.matrix[:2]:
            period = v @ turn.T / a
            moved = basis + period
            off = moved[:, None] - basis
            on = np.abs(off - np.round(off)).max(axis=2) < 1e-9
            assert (on & (kinds[:, None] == kinds)).any(axis=1).all()
        # the origin of the grain from one of its atoms
        first = names[mine][0]
        good = False
        for j in np.flatnonzero(kinds == first):
            off = (sites - sites[0] + basis[j])[:, None] - basis
            on = np.abs(off - np.round(off)).max(axis=2) < 1e-8
            good |= (on & (names[mine][:, None] == kinds)).any(axis=1).all()
        assert good
        assert np.ptp(x[mine, 2]) > 7.0


@pytest.mark.parametrize("case", BOUNDARIES)
def test_the_cell_is_the_shortest_period_of_both(case):
    boundary = GrainBoundary(*case)
    r = boundary.rotation
    geometry = _Bicrystal(crystal("fcc", 1.0), boundary)
    half = np.arange(-16, 17) / 2
    v = np.stack(np.meshgrid(half, half, half, indexing="ij"), -1).reshape(-1, 3)
    v = v[on_lattice(v, "fcc") & (np.abs(v @ boundary.plane) < 1e-9)]
    both = v[on_lattice(v @ r, "fcc") & (np.linalg.norm(v, axis=1) > 0)]
    both = both[np.argsort(np.linalg.norm(both, axis=1))]
    across = np.linalg.norm(np.cross(both[0], both), axis=1)
    area = across[across > 1e-9].min()
    assert geometry.area == pytest.approx(area)
    lengths = np.sort(np.linalg.norm(geometry.cell, axis=1))
    assert lengths[0] == pytest.approx(np.linalg.norm(both[0]))
    if boundary.kind.endswith("tilt"):
        along = geometry.grains[0].turn @ np.array(boundary.axis, dtype=float)
        np.testing.assert_allclose(along[1:], 0.0, atol=1e-12)
    # the translations that change nothing: area of the planes of both over that of the
    # cell
    planes = [g.plane for g in geometry.grains]
    areas = [np.linalg.norm(np.cross(*p)) for p in planes]
    period = np.linalg.norm(np.cross(*geometry.period))
    assert period == pytest.approx(areas[0] * areas[1] / geometry.area)


def same_atoms(x, y, matrix, tolerance=1e-7):
    off = (x[:, None] - y) @ np.linalg.inv(matrix)
    off -= np.round(off)
    return (np.abs(off @ matrix).max(axis=2) < tolerance).any(axis=1).all()


@pytest.mark.parametrize("structure", ["fcc", "bcc", "diamond", "rocksalt"])
@pytest.mark.parametrize("case", BOUNDARIES[:6])
def test_the_two_boundaries_are_alike(structure, case):
    """The inversion in the middle of the second grain, for any translation."""
    unit, boundary = crystal(structure), GrainBoundary(*case)
    geometry = _Bicrystal(unit, boundary)
    for cuts in itertools.product(*(range(len(g.cuts)) for g in geometry.grains)):
        for shift in ((0.0, 0.0), (0.31, -0.73)):
            table, box, center = geometry._Bicrystal__stacked(12.0, shift, cuts)
            assert same_atoms(2 * center - table[0], table[0], box.matrix)


@pytest.mark.parametrize("structure", ["fcc", "diamond"])
@pytest.mark.parametrize("case", BOUNDARIES)
def test_the_symmetry_of_the_translations(structure, case):
    """On a grid of translations, the energies are those of the distinct ones, and as
    many; a period of the boundary changes nothing."""
    boundary = GrainBoundary(*case)
    if structure == "diamond" and boundary.kind == "mixed":
        pytest.skip("a large cell")
    copper = EAM.zhou(["Cu"])
    unit = build_crystal(structure, 3.615 if structure == "fcc" else 5.4, elements="Cu")
    geometry = _Bicrystal(unit, boundary)
    lattice = geometry.period[:, :2]
    count = (4, 4)
    for cuts in itertools.product(*(range(len(g.cuts)) for g in geometry.grains)):
        distinct = geometry.distinct(count, cuts)
        i, j = np.meshgrid(*map(np.arange, count), indexing="ij")
        grid = distinct[0] + np.stack([i.ravel() / 4, j.ravel() / 4], 1) @ lattice

        def energy(shift, cuts=cuts):
            system = geometry.build(13.0, shift, 0, cuts)
            return copper.compute(system, ("energy",)).energy

        every = np.array([energy(t) for t in grid])
        few = np.array([energy(t) for t in distinct])
        operations = geometry._Bicrystal__symmetry(cuts)
        assert len(few) < len(every) or len(operations) == 1
        assert np.abs(every[:, None] - few).min(axis=1).max() < 1e-7
        assert energy(grid[1] + lattice[0] - 2 * lattice[1]) == pytest.approx(
            every[1], abs=1e-7
        )


def test_the_coherent_twin():
    """Sigma 3 (111) of fcc: one hcp plane at each boundary, at the right translation."""
    unit = build_crystal("fcc", 3.615, elements="Cu")
    geometry = _Bicrystal(unit, GrainBoundary(D, 3, (1, -1, 1)))
    found = []
    for shift in geometry.distinct((3, 3), (0, 0)):
        system = geometry.build(25.0, shift)
        structure = CommonNeighborAnalysis().compute(system).structure
        layer = len(system) / round(system.box.matrix[2, 2] * np.sqrt(3) / 3.615)
        found.append((np.sum(structure == 2) / layer, np.sum(structure == 0)))
    assert (2.0, 0) in found


def test_atoms_removed_at_the_boundary():
    unit = build_crystal("fcc", 3.615, elements="Cu")
    boundary = GrainBoundary(X, 5, (3, 1, 0))
    geometry = _Bicrystal(unit, boundary, (2, 1))
    assert geometry.layer == 2
    whole = build_bicrystal(unit, boundary, repeat=(2, 1), thickness=20.0)
    nearest = []
    for removed in range(6):
        system = build_bicrystal(
            unit, boundary, repeat=(2, 1), thickness=20.0, removed=removed
        )
        assert len(system) == len(whole) - 2 * removed
        # a pair at each boundary, two at the same distance
        distances = NeighborList.build(system, num_neighbors=1).distances
        nearest.append(distances.min())
        table = geometry._Bicrystal__stacked(20.0, (0, 0), (0, 0))
        assert same_atoms(
            2 * table[2] - system["positions"], system["positions"], system.box.matrix
        )
    assert np.diff(nearest).min() > -1e-9 and nearest[-1] > 1.5 * nearest[0]
    with pytest.raises(InvalidParameter, match="leaves no atoms"):
        build_bicrystal(unit, boundary, thickness=20.0, removed=1000)
    # away from the boundaries nothing moved
    z = whole["positions"][:, 2]
    top = whole.box.matrix[2, 2]
    height = whole["positions"][whole["grain"] == 0, 2].max()
    far = (np.abs(z - height) > 6) & (z > 6) & (top - z > 6)
    assert same_atoms(whole["positions"][far], system["positions"], whole.box.matrix)


def test_what_the_crystal_carries():
    unit = crystal("rocksalt")
    charges = {"Na": 1.0, "Cl": -1.0}
    unit = unit.with_columns(
        charge=[charges[name] for name in unit.table["element"].to_list()],
        velocities=np.ones((8, 3)),
    )
    system = build_bicrystal(unit, GrainBoundary(X, 5, (3, 1, 0)), thickness=12.0)
    assert "velocities" not in system.table.columns
    assert set(system["grain"]) == {0, 1}
    for name, charge in zip(system.table["element"].to_list(), system["charge"]):
        assert charges[name] == charge
    assert system["charge"].sum() == 0.0
    # a supercell is the same crystal, and columns that differ make it another
    fcc = build_crystal("fcc", 3.6, elements="Cu", repeat=2)
    boundary = GrainBoundary(X, 5, (3, 1, 0))
    assert _Bicrystal(fcc, boundary).area == pytest.approx(
        _Bicrystal(build_crystal("fcc", 3.6, elements="Cu"), boundary).area
    )
    marked = fcc.with_columns(label=np.arange(len(fcc)) == 0)
    assert _Bicrystal(marked, boundary).area > 7 * _Bicrystal(fcc, boundary).area
    # without elements
    bare = mdapy.System(np.zeros((1, 3)), mdapy.Box(2.5))
    assert len(build_bicrystal(bare, boundary, thickness=10.0)) > 0


def test_thickness_repeat_and_vacuum():
    unit = build_crystal("bcc", 2.87, elements="Fe")
    boundary = GrainBoundary(D, 3, (1, -1, 2))
    one = build_bicrystal(unit, boundary, thickness=20.0)
    more = build_bicrystal(unit, boundary, thickness=20.0, repeat=(3, 2))
    assert len(more) == 6 * len(one)
    np.testing.assert_allclose(more.box.matrix[0], 3 * one.box.matrix[0], atol=1e-12)
    np.testing.assert_allclose(more.box.matrix[1], 2 * one.box.matrix[1], atol=1e-12)
    # the thickness of the two grains, to half a plane each
    spacing = 2.87 / np.sqrt(6)
    assert abs(one.box.matrix[2, 2] - 40.0) <= 2 * spacing
    assert len(build_bicrystal(unit, boundary, thickness=0.1)) > 0
    # with vacuum: one boundary, between two surfaces
    open_ = add_vacuum(one, 20.0)
    z = np.sort(open_["positions"][:, 2])
    assert np.diff(z).max() < spacing + 1e-6
    assert open_.box.matrix[2, 2] - np.ptp(z) > 15.0


@pytest.mark.parametrize(
    "change, message",
    [
        ({"boundary": "sigma 5"}, "must be a GrainBoundary or a TwinBoundary"),
        ({"boundary": TwinBoundary((1, 0, -1, 2))}, "the hexagonal cell"),
        ({"crystal": mdapy.System(np.zeros((0, 3)), mdapy.Box(3.0))}, "with atoms"),
        ({"crystal": build_crystal("hcp", 3.2, elements="Mg")}, "the cubic cell"),
        ({"repeat": (0, 1)}, "two positive integers"),
        ({"repeat": 2}, "two positive integers"),
        ({"translation": (1.0, 2.0, 3.0)}, "two numbers"),
        ({"thickness": 0.0}, "thickness must be positive"),
        ({"removed": -1}, "removed must not be negative"),
        ({"removed": 1, "crystal": crystal("rocksalt")}, "one kind of atoms"),
        ({"removed": 1, "thickness": 5.0}, "too thin to remove atoms"),
    ],
)
def test_bicrystals_that_are_not(change, message):
    arguments = {
        "crystal": build_crystal("fcc", 3.615, elements="Cu"),
        "boundary": GrainBoundary(X, 5, (3, 1, 0)),
    }
    with pytest.raises(InvalidParameter, match=message):
        build_bicrystal(**{**arguments, **change})


# ----- hexagonal crystals -------------------------------------------------------

# the twins of magnesium, titanium and zirconium, and a tilt boundary about [0001]
TWINS = [(1, 0, -1, 2), (1, 1, -2, 1), (1, 0, -1, 1), (1, 1, -2, 2), (2, 1, -3, 0)]


def magnesium(ratio=1.624):
    return build_crystal("hcp", 3.2, c=3.2 * ratio, elements="Mg")


@pytest.mark.parametrize("plane", TWINS)
@pytest.mark.parametrize("ratio", [1.587, 1.6243, 1.86])
def test_the_grains_of_a_twin(plane, ratio):
    """At any c/a, the first grain turned back is the crystal, and the second is its
    mirror image in the boundary; the box is periodic for both."""
    unit = magnesium(ratio)
    boundary = TwinBoundary(plane)
    system = build_bicrystal(
        unit, boundary, thickness=15.0, translation=(0.4, 1.1), repeat=(2, 1)
    )
    x, grain, box = system["positions"], system["grain"], system.box
    density = len(unit) / unit.box.volume
    assert len(system) / box.volume == pytest.approx(density, rel=1e-12)
    h, k, _, l = plane  # noqa: E741
    normal = np.linalg.inv(unit.box.matrix) @ (h, k, l)
    turn = _Bicrystal(unit, boundary).grains[0].turn
    np.testing.assert_allclose(
        turn @ normal / np.linalg.norm(normal), [0, 0, 1], atol=1e-12
    )
    basis = unit.box.to_fractional(unit["positions"])

    def whole(off):
        return np.abs(off - np.round(off)).max(axis=-1) < 1e-8

    for g, sign in ((0, 1), (1, -1)):
        back = np.diag([1, 1, sign]) @ turn  # seen in the mirror, the second grain
        sites = unit.box.to_fractional(x[grain == g] @ back)
        assert whole(unit.box.to_fractional(box.matrix[:2] @ back)).all()
        assert any(
            whole((sites - sites[0] + b)[:, None] - basis).any(axis=1).all()
            for b in basis
        )
        assert np.ptp(x[grain == g, 2]) > 10.0


@pytest.mark.parametrize(
    "plane, ratio, angle",
    [
        ((1, 0, -1, 2), 1.624, 86.3),  # Mg
        ((1, 0, -1, 1), 1.624, 56.2),
        ((1, 0, -1, 2), 1.587, 85.0),  # Ti
        ((1, 1, -2, 1), 1.587, 35.0),
        ((1, 1, -2, 2), 1.587, 64.4),
        ((1, 0, -1, 1), 1.587, 57.2),
    ],
)
def test_the_angles_of_the_twins_of_the_literature(plane, ratio, angle):
    """The angle between the c axes of the grains, about the box vector along x."""
    one, two = (g.turn[:, 2] for g in _Bicrystal(magnesium(ratio), TwinBoundary(plane)).grains)  # fmt: skip
    assert one[0] == pytest.approx(0.0, abs=1e-12)
    between = np.degrees(np.arccos(abs(one @ two)))
    assert min(between, 180 - between) == pytest.approx(
        min(angle, 180 - angle), abs=0.35
    )


@pytest.mark.parametrize("plane", TWINS)
def test_the_symmetry_of_twins(plane):
    """The inversion that makes the two boundaries alike, and the energies on a grid of
    translations, those of the distinct ones."""
    potential = EAM.zhou(["Mg"])
    geometry = _Bicrystal(magnesium(), TwinBoundary(plane))
    assert geometry.central and geometry.pure and len(geometry.operations) == 24
    lattice, count = geometry.period[:, :2], (4, 4)
    for cuts in itertools.product(*(range(len(g.cuts)) for g in geometry.grains)):
        table, box, center = geometry._Bicrystal__stacked(12.0, (0.31, -0.73), cuts)
        assert same_atoms(2 * center - table[0], table[0], box.matrix)
        distinct = geometry.distinct(count, cuts)
        assert len(distinct) < 16
        i, j = np.meshgrid(*map(np.arange, count), indexing="ij")
        grid = distinct[0] + np.stack([i.ravel() / 4, j.ravel() / 4], 1) @ lattice

        def energy(shift, cuts=cuts):
            system = geometry.build(16.0, shift, 0, cuts)
            return potential.compute(system, ("energy",)).energy

        few = np.array([energy(t) for t in distinct])
        for t in grid:
            assert np.abs(energy(t) - few).min() < 1e-7
        assert energy(grid[1] + lattice[0] - 2 * lattice[1]) == pytest.approx(
            energy(grid[1]), abs=1e-7
        )


def test_the_cell_of_a_twin_is_the_net_of_its_plane():
    unit = magnesium()
    for plane in TWINS:
        geometry = _Bicrystal(unit, TwinBoundary(plane))
        h, k, _, l = plane  # noqa: E741
        steps = np.array(list(itertools.product(range(-4, 5), repeat=3)))
        inside = steps[(steps @ (h, k, l) == 0) & steps.any(axis=1)] @ unit.box.matrix
        lengths = np.linalg.norm(inside, axis=1)
        inside = inside[np.argsort(lengths)]
        across = np.linalg.norm(np.cross(inside[0], inside), axis=1)
        assert geometry.area == pytest.approx(across[across > 1e-6].min())
        ours = np.linalg.norm(geometry.cell, axis=1)
        assert ours.min() == pytest.approx(lengths.min())
        # the translations that change nothing are the same net
        same = geometry.period[:, :2] @ np.linalg.inv(geometry.cell[:, :2])
        np.testing.assert_allclose(same, np.round(same), atol=1e-9)
        assert abs(np.linalg.det(same)) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "plane, message",
    [
        ((1, 0, 2), "four integers"),
        ("twin", "four integers"),
        ((0, 0, 0, 0), "four integers"),
        ((1, 0, 1, 2), "i must be"),
        ((0, 0, 0, 1), "its own mirror image"),
        ((0, 1, -1, 0), "its own mirror image"),
        ((2, -1, -1, 0), "its own mirror image"),
    ],
)
def test_twins_that_are_not(plane, message):
    with pytest.raises(InvalidParameter, match=message):
        TwinBoundary(plane)
    assert TwinBoundary((2, 0, -2, 4)) == TwinBoundary((1, 0, -1, 2))


def test_a_twin_of_a_crystal_without_an_inversion_center():
    crystal = build_crystal("wurtzite", 3.25, c=5.2, elements=["Zn", "O"])
    with pytest.raises(InvalidParameter, match="inversion center"):
        build_bicrystal(crystal, TwinBoundary((1, 0, -1, 2)))
