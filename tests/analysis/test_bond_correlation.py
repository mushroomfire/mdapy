# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest
from numpy.polynomial.legendre import Legendre

import mdapy as mp
from mdapy.analysis import BondOrientationalCorrelation, SteinhardtParameters
from mdapy.errors import InvalidParameter
from mdapy.neighbor import NeighborList

from lattices import crystal, icosahedron

BOX = [[9.0, 0, 0], [2.0, 8.0, 0], [-1.0, 1.0, 10.0]]


def by_addition_theorem(system, bonds, weights, degrees, cutoff, bins):
    """The correlation from the angles between the bonds of two atoms: the
    harmonics of two directions, summed over m, are the Legendre polynomial of
    the cosine between them. bonds: the unit vectors of each atom."""
    n = len(system)
    products = np.zeros((len(degrees), n, n))
    for d, degree in enumerate(degrees):
        polynomial = Legendre.basis(degree)
        for i in range(n):
            for j in range(n):
                values = polynomial(bonds[i] @ bonds[j].T)
                products[d, i, j] = weights[i] @ values @ weights[j]
    square = np.trace(products, axis1=1, axis2=2) / n
    pairs = NeighborList.build(system, cutoff)
    i = np.repeat(np.arange(n), np.diff(pairs.offsets))
    place = np.minimum((pairs.distances / cutoff * bins).astype(int), bins - 1)
    counts = np.bincount(place, minlength=bins)
    with np.errstate(invalid="ignore"):
        rows = [
            np.bincount(place, weights=products[d][i, pairs.j], minlength=bins)
            / counts
            / square[d]
            for d in range(len(degrees))
        ]
    return np.array(rows), counts // 2


@pytest.mark.parametrize("pbc", [True, (True, False, True)])
@pytest.mark.parametrize("kind", ["voronoi", "weighted", "cutoff", "nearest"])
def test_against_the_addition_theorem(pbc, kind):
    rng = np.random.default_rng(3)
    box = mp.Box(BOX, pbc=pbc)
    system = mp.System(box.to_cartesian(rng.random((40, 3))), box, elements="Ar")
    options, neighbors = {
        "voronoi": (dict(voronoi=True), dict(voronoi=True)),
        "weighted": (dict(voronoi=True, weighted=True), dict(voronoi=True)),
        "cutoff": (dict(cutoff=3.5), dict(cutoff=3.5)),
        "nearest": (dict(num_neighbors=9), dict(num_neighbors=9)),
    }[kind]
    nl = NeighborList.build(system, **neighbors)
    owner = np.repeat(np.arange(40), np.diff(nl.offsets))
    x = system["positions"]
    vectors = x[nl.j] - x[owner] + nl.shifts @ box.matrix
    vectors /= np.linalg.norm(vectors, axis=1)[:, None]
    weight = nl.areas if kind == "weighted" else np.ones(len(owner))
    parts = [slice(a, b) for a, b in zip(nl.offsets[:-1], nl.offsets[1:])]
    expected, pairs = by_addition_theorem(
        system,
        [vectors[s] for s in parts],
        [weight[s] / weight[s].sum() for s in parts],
        (4, 6, 3),
        11.0,  # beyond the box: several images of one atom
        20,
    )
    parameters = SteinhardtParameters((4, 6, 3), **options)
    finder = BondOrientationalCorrelation(parameters, cutoff=11.0, bins=20)
    for given in (None, nl):
        result = finder.compute(system, neighbors=given)
        np.testing.assert_allclose(result.correlation, expected, atol=1e-11)
        np.testing.assert_array_equal(result.pairs, pairs)
    np.testing.assert_array_equal(result[6], result.correlation[1])
    np.testing.assert_allclose(result.r, 0.275 + 0.55 * np.arange(20))
    assert result.edges[-1] == 11.0 and result.degrees == (4, 6, 3)


@pytest.mark.parametrize("kind, neighbors", [("fcc", 12), ("bcc", 14)])
def test_one_lattice_is_correlated_everywhere(kind, neighbors):
    system = crystal(kind, 3.6)
    parameters = SteinhardtParameters((4, 6, 5), num_neighbors=neighbors)
    result = BondOrientationalCorrelation(parameters, cutoff=9.0, bins=45).compute(
        system
    )
    shells = result.pairs > 0
    assert 5 < shells.sum() < 45
    np.testing.assert_allclose(result.correlation[:2, shells], 1.0, atol=1e-12)
    # empty bins, and odd degrees about a center of inversion
    assert np.isnan(result.correlation[:, ~shells]).all()
    assert np.isnan(result[5]).all()


def test_clusters_turned_at_random_are_not_correlated():
    # far apart, one icosahedron each, turned alike and then each its own way
    shell = icosahedron(2.5)["positions"] - 10.0
    rng = np.random.default_rng(0)
    centers = np.stack(np.meshgrid(*[np.arange(6) * 12.0] * 3), -1).reshape(-1, 3)
    turns = np.linalg.qr(rng.normal(size=(len(centers), 3, 3)))[0]
    values = {}
    for name, cluster in (("alike", [shell] * len(centers)), ("random", shell @ turns)):
        x = np.vstack([c + s for c, s in zip(centers, cluster)])
        system = mp.System(x, mp.Box(72.0), elements="Cu")
        # the harmonics of the atoms at the centers alone: the others are
        # left out by a list without their bonds
        nl = NeighborList.build(system, num_neighbors=12)
        middle = np.arange(len(x)) % 13 == 0
        keep = np.repeat(middle, 12)
        listed = NeighborList(
            system,
            2.6,
            np.r_[0, np.cumsum(np.where(middle, 12, 0))],
            nl.j[keep],
            nl.shifts[keep],
            nl.distances[keep],
        )
        only = BondOrientationalCorrelation(
            SteinhardtParameters((6,), cutoff=2.6), cutoff=12.01, bins=1201
        )
        result = only.compute(system, neighbors=listed)
        # the bin of the first shell of centers, 12 Å apart, holds other pairs
        # of atoms alike placed too; only centers have harmonics
        last = result.pairs.nonzero()[0][-1]
        values[name] = result[6][last] * result.pairs[last] / (3 * len(centers)) / 13
    np.testing.assert_allclose(values["alike"], 1.0, atol=1e-9)
    assert abs(values["random"]) < 4 / np.sqrt(13 * 3 * len(centers))


def test_a_rotation_changes_nothing():
    cluster = crystal("fcc", 3.6, jitter=0.2)
    box = mp.Box(60.0, pbc=False)
    turn = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    results = [
        BondOrientationalCorrelation(
            SteinhardtParameters((4, 6), cutoff=3.1), cutoff=8.0, bins=16
        ).compute(mp.System(x, box, elements="Cu"))
        for x in (cluster["positions"], cluster["positions"] @ turn)
    ]
    np.testing.assert_allclose(
        results[0].correlation, results[1].correlation, atol=1e-10
    )


def test_default_and_no_atoms():
    system = crystal("fcc", 3.6, jitter=0.1)
    default = BondOrientationalCorrelation().compute(system)
    named = BondOrientationalCorrelation(
        SteinhardtParameters((6,), voronoi=True, weighted=True), cutoff=15.0, bins=75
    ).compute(system)
    np.testing.assert_array_equal(default.correlation, named.correlation)
    empty = mp.System(np.zeros((0, 3)), mp.Box(20.0), elements=[])
    nothing = BondOrientationalCorrelation(
        SteinhardtParameters((6,), cutoff=3.0)
    ).compute(empty)
    assert np.isnan(nothing.correlation).all() and not nothing.pairs.any()


def test_wrong_input():
    with pytest.raises(InvalidParameter, match="SteinhardtParameters"):
        BondOrientationalCorrelation(6)
    for options in (dict(average=True), dict(solid=True)):
        with pytest.raises(InvalidParameter, match="without average and solid"):
            BondOrientationalCorrelation(SteinhardtParameters((6,), **options))
    for cutoff in (0.0, np.inf):
        with pytest.raises(InvalidParameter, match="cutoff"):
            BondOrientationalCorrelation(cutoff=cutoff)
    for bins in (0, 2.5):
        with pytest.raises(InvalidParameter, match="bins"):
            BondOrientationalCorrelation(bins=bins)
    result = BondOrientationalCorrelation(cutoff=5.0).compute(crystal("fcc", 3.6))
    with pytest.raises(KeyError, match="degree 4"):
        result[4]
    assert "bins=75" in repr(BondOrientationalCorrelation())
