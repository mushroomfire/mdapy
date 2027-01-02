"""Nanotubes: counts and sizes from the chiral indices, three neighbors per
atom at nearly the flat bond length, and ASE's tubes."""

from math import gcd

import numpy as np
import pytest

from mdapy import NeighborList
from mdapy.build import build_nanotube
from mdapy.errors import InvalidParameter

BOND = 1.42
INDICES = [(5, 5), (9, 0), (6, 3), (3, 6), (8, 1), (12, 7)]


def distances(positions, period):
    """All pair distances, the nearest images along z, sorted."""
    d = positions[:, None] - positions[None]
    d[..., 2] -= np.round(d[..., 2] / period) * period
    return np.sort(np.linalg.norm(d, axis=2), axis=None)


@pytest.mark.parametrize("n, m", INDICES)
def test_size(n, m):
    tube = build_nanotube(n, m, repeat=2, vacuum=12.0)
    norm = n * n + n * m + m * m
    divisor = gcd(2 * n + m, 2 * m + n)
    assert len(tube) == 2 * 4 * norm // divisor
    circumference = np.sqrt(3 * norm) * BOND
    radius = circumference / (2 * np.pi)
    np.testing.assert_allclose(np.linalg.norm(tube["positions"][:, :2], axis=1), radius)
    np.testing.assert_allclose(
        tube.box.lengths,
        [2 * radius + 12, 2 * radius + 12, 2 * np.sqrt(3) * circumference / divisor],
    )
    np.testing.assert_allclose(tube.box.origin[:2], -radius - 6)
    assert list(tube.box.pbc) == [False, False, True]
    z = tube["positions.z"]
    assert (np.diff(z) > -1e-9).all() and z.min() >= 0
    assert z.max() < tube.box.lengths[2]


@pytest.mark.parametrize("n, m", INDICES)
def test_bonds(n, m):
    # a honeycomb: three neighbors, every bond between the two sublattices
    tube = build_nanotube(n, m, elements=("B", "N"), repeat=2)
    nl = NeighborList.build(tube, 1.2 * BOND)
    assert (np.bincount(nl.i, minlength=len(tube)) == 3).all()
    element = tube["element"]
    assert (element[nl.i] != element[nl.j]).all()
    assert (element == "B").sum() == len(tube) // 2
    assert (nl.distances <= BOND + 1e-9).all()  # chords of the flat bonds
    radius = np.sqrt(3 * (n * n + n * m + m * m)) * BOND / (2 * np.pi)
    assert (BOND - nl.distances).max() < BOND**3 / radius**2 / 20


def test_bonds_approach_the_flat_length_as_one_over_radius_squared():
    short = []
    for n in (5, 10, 20, 40):
        tube = build_nanotube(n, n, repeat=3)
        short.append(BOND - NeighborList.build(tube, 1.7).distances.min())
    np.testing.assert_allclose(np.divide(short[:-1], short[1:]), 4, rtol=0.02)


def test_mirror():
    a, b = build_nanotube(6, 3), build_nanotube(3, 6)
    period = a.box.lengths[2]
    np.testing.assert_allclose(
        distances(a["positions"], period), distances(b["positions"], period), atol=1e-9
    )

    # not the same tube turned or moved: the chirality differs
    def handed(tube):
        nl = NeighborList.build(tube, 1.7)
        p = tube["positions"]
        vectors = p[nl.j] - p[nl.i] + nl.shifts @ tube.box.matrix
        theta = np.arctan2(p[nl.i, 1], p[nl.i, 0])
        tangent = -np.sin(theta) * vectors[:, 0] + np.cos(theta) * vectors[:, 1]
        return np.sum((tangent * vectors[:, 2]) ** 3)

    assert handed(a) * handed(b) < 0


@pytest.mark.parametrize("n, m", [(5, 5), (9, 0), (6, 3), (7, 2)])
def test_ase(n, m):
    ase_build = pytest.importorskip("ase.build")
    theirs = ase_build.nanotube(n, m, length=2, bond=BOND)
    ours = build_nanotube(n, m, repeat=2)
    assert len(ours) == len(theirs)
    period = theirs.cell[2, 2]
    np.testing.assert_allclose(ours.box.lengths[2], period)
    np.testing.assert_allclose(
        distances(ours["positions"], period),
        distances(theirs.positions, period),
        atol=1e-8,
    )


@pytest.mark.parametrize(
    "args, kwargs, message",
    [
        ((0, 0), {}, "both be 0"),
        ((-1, 3), {}, "n must be"),
        ((3, 1.5), {}, "m must be"),
        ((3, 3), {"bond": 0}, "bond"),
        ((3, 3), {"vacuum": -1}, "vacuum"),
        ((3, 3), {"repeat": 0}, "repeat"),
        ((3, 3), {"elements": ("C", "B", "N")}, "one or two"),
        ((3, 3), {"elements": "Qq"}, "unknown element"),
    ],
)
def test_errors(args, kwargs, message):
    with pytest.raises(InvalidParameter, match=message):
        build_nanotube(*args, **kwargs)
