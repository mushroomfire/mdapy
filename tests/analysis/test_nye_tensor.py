# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The Nye tensor: zero in strained crystals, the Burgers vectors of
Volterra dislocations by circles, a NumPy version, and the elastic strain."""

import numpy as np
import pytest

import mdapy
from mdapy.analysis import DislocationAnalysis, ElasticStrain, NyeTensor
from mdapy.build import DISLOCATIONS, build_crystal, dislocation_cylinder
from mdapy.errors import Cancelled, InvalidParameter
from mdapy.transform import replicate
from tests.dislocation_models import hexagonal

# a, elastic constants, and the cutoff over a: with it the neighbors are
# those of the elastic strain
CUBIC = {
    "bcc": (2.87, (243.3, 145.0, 116.1), 1.2),
    "fcc": (3.615, (168.4, 121.4, 75.4), 0.85),
    "diamond": (5.431, (165.7, 63.9, 79.6), 0.77),
}


def axes_of(orientation):
    axes = np.array(orientation, dtype=float)
    return axes / np.linalg.norm(axes, axis=1)[:, None]


def cylinder(name, radius=32.0, **options):
    spec = DISLOCATIONS[name]
    a, elastic, cutoff = CUBIC[spec.structure]
    system = dislocation_cylinder(name, a, elastic, radius, **options)
    perfect = build_crystal(spec.structure, a, orientation=spec.orientation)
    burgers = a * axes_of(spec.orientation) @ np.array(spec.burgers)
    return system, NyeTensor(perfect, cutoff * a), burgers


def middle(system):
    return system.box.origin + system.box.matrix.sum(axis=0) / 2


CRYSTALS = [
    ("fcc", "fcc", 3.615, None, 0.85, 12),
    ("bcc", "bcc", 2.865, None, 1.2, 14),
    ("cubic_diamond", "diamond", 5.431, None, 0.77, 16),
    ("hcp", "hcp", 3.21, 5.21, 1.2, 12),
    ("hexagonal_diamond", "lonsdaleite", 2.51, 4.12, 1.09, 17),
]


@pytest.mark.parametrize("crystal, structure, a, c, cutoff, neighbors", CRYSTALS)
def test_a_strained_crystal_has_none(crystal, structure, a, c, cutoff, neighbors):
    """A homogeneous deformation, which turns the crystal a little: the
    correspondence is its inverse, the tensor zero, the strain that of
    ElasticStrain."""
    cell = build_crystal(structure, a, c=c, repeat=(5, 5, 5))
    gradient = np.eye(3) + 0.02 * np.random.default_rng(1).standard_normal((3, 3))
    box = mdapy.Box(cell.box.matrix @ gradient.T)
    result = NyeTensor(build_crystal(structure, a, c=c), cutoff * a).compute(
        cell.with_box(box, scale_positions=True)
    )
    assert (result.matched == neighbors).all()
    np.testing.assert_allclose(
        result.correspondence,
        np.broadcast_to(np.linalg.inv(gradient), (len(cell), 3, 3)),
        atol=1e-12,
    )
    assert np.abs(result.tensor).max() < 1e-12
    strain = ElasticStrain(crystal, a, c).compute(
        cell.with_box(box, scale_positions=True)
    )
    h = result.correspondence
    np.testing.assert_allclose(
        (np.eye(3) - np.einsum("nki,nkj->nij", h, h)) / 2,
        strain.strain_tensor,
        atol=1e-12,
    )


@pytest.mark.parametrize("name", DISLOCATIONS)
def test_circles_give_the_burgers_vector(name):
    system, nye, burgers = cylinder(name)
    result = nye.compute(system)
    size = np.linalg.norm(burgers)
    center = middle(system)
    for radius in (12.0, 20.0):
        found = result.burgers(center, radius)
        np.testing.assert_allclose(found, burgers, atol=0.015 * size)
    # no dislocation in a circle beside it, nor anything of the tensor
    if not DISLOCATIONS[name].partial:
        beside = result.burgers(center + [16.0, 0.0, 0.0], 8.0)
        np.testing.assert_allclose(beside, 0.0, atol=0.01 * size)
    r = np.linalg.norm((system["positions"] - center)[:, :2], axis=1)
    size = np.abs(result.tensor).max(axis=(1, 2))
    assert size[(r > 15) & (r < 24)].max() < 2e-3 < 0.05 < np.nanmax(size[r < 6])


@pytest.mark.parametrize("structure, a, c", [("hcp", 3.21, 5.21), ("lonsdaleite", 3.84, 6.27)])  # fmt: skip
@pytest.mark.parametrize("kind", ["screw", "edge"])
def test_hexagonal_crystals(structure, a, c, kind):
    """Two and four kinds of sites with neighbors of their own."""
    system = hexagonal(structure, a, "Mg", kind, c=c, layers=8)
    orientation = [(0, 1, -1, 0), (0, 0, 0, 1), (2, -1, -1, 0)]
    burgers = np.array([0, 0, a])
    if kind == "edge":
        orientation = [(2, -1, -1, 0), (0, 0, 0, 1), (0, 1, -1, 0)]
        burgers = np.array([a, 0, 0])
    perfect = build_crystal(structure, a, c=c, elements="Mg", orientation=orientation)
    nye = NyeTensor(perfect, (1.2 if structure == "hcp" else 1.09) * a)
    center = system.box.matrix.diagonal() / 2 + [0.3, 0.2, 0]
    found = nye.compute(system).burgers(center, 14.0)
    np.testing.assert_allclose(found, burgers, atol=0.005 * a)


def test_the_partials_of_a_split_dislocation():
    """A circle about one partial gives its Burgers vector, though it crosses
    the stacking fault; that of both the whole, as the dislocation analysis."""
    a, elastic, _ = CUBIC["fcc"]
    system, nye, burgers = cylinder("fcc edge", 40.0, dissociation=30.0, length=2)
    result = nye.compute(system)
    center = middle(system)
    lines = DislocationAnalysis("fcc").compute(replicate(system, (1, 1, 3))).lines
    lines = [line for line in lines if line.infinite]
    assert len(lines) == 2
    total = np.zeros(3)
    for line in lines:
        x = line.points[:, 0].mean()
        along = np.sign((line.points[-1] - line.points[0])[2])
        found = result.burgers([x, line.points[:, 1].mean(), 0.0], 10.0)
        np.testing.assert_allclose(found, along * line.spatial_burgers, atol=0.03)
        total += found
    np.testing.assert_allclose(total, burgers, atol=0.03)
    np.testing.assert_allclose(result.burgers(center, 30.0), burgers, atol=0.02)


def test_as_numpy():
    """The definition, atom by atom, about the core of an edge dislocation."""
    system, nye, _ = cylinder("fcc edge", 14.0)
    result = nye.compute(system)
    a = CUBIC["fcc"][0]
    perfect = build_crystal("fcc", a, orientation=DISLOCATIONS["fcc edge"].orientation)
    ideal = mdapy.NeighborList.build(perfect, 0.85 * a).vectors[:12]
    pairs = mdapy.NeighborList.build(system, 0.85 * a)
    n = len(system)
    h = np.full((n, 3, 3), np.nan)
    unit = ideal / np.linalg.norm(ideal, axis=1)[:, None]
    for i in range(n):
        near = pairs.vectors[pairs.offsets[i] : pairs.offsets[i + 1]]
        cosine = near / np.linalg.norm(near, axis=1)[:, None] @ unit.T
        best = {}
        for q in np.flatnonzero(cosine.max(axis=1) > np.cos(np.radians(27))):
            k = cosine[q].argmax()
            off = np.linalg.norm(near[q] - ideal[k])
            if k not in best or off < best[k][0]:
                best[k] = (off, q)
        assert result.matched[i] == len(best)
        q = near[[value[1] for value in best.values()]]
        if np.linalg.matrix_rank(q, tol=1e-3) == 3:
            h[i] = np.linalg.lstsq(q, ideal[list(best)], rcond=None)[0].T
    good = np.isfinite(h[:, 0, 0])
    assert good.sum() > 0.9 * n
    np.testing.assert_allclose(result.correspondence[good], h[good], atol=1e-12)
    core = np.flatnonzero(
        np.linalg.norm((system["positions"] - middle(system))[:, :2], axis=1) < 7
    )
    for i in core:
        span = slice(pairs.offsets[i], pairs.offsets[i + 1])
        d = np.linalg.lstsq(
            pairs.vectors[span], (h[pairs.j[span]] - h[i]).reshape(-1, 9), rcond=None
        )[0].reshape(3, 3, 3)  # [k, i, j] = dH_ij / dx_k
        curl = np.stack(
            [d[1, :, 2] - d[2, :, 1], d[2, :, 0] - d[0, :, 2], d[0, :, 1] - d[1, :, 0]],
            axis=1,
        )
        np.testing.assert_allclose(result.tensor[i], curl, atol=1e-12)


def test_turned_and_moved():
    """The crystal and its reference turned together: the tensor turns, on
    another axis as the line, and the threads do not matter."""
    system, nye, burgers = cylinder("bcc mixed", 25.0)
    result = nye.compute(system)
    # x, y, z to y, z, x
    turn = np.array([[0, 0, 1.0], [1, 0, 0], [0, 1, 0]])
    move = np.array([3.0, -7.0, 11.0])

    def turned(s):
        order = [2, 0, 1]
        box = mdapy.Box(
            (s.box.matrix @ turn.T)[order],
            origin=turn @ s.box.origin + move,
            pbc=s.box.pbc[order],
        )
        return s.with_box(box).with_columns(positions=s["positions"] @ turn.T + move)

    spec = DISLOCATIONS["bcc mixed"]
    a, _, cutoff = CUBIC["bcc"]
    perfect = turned(build_crystal("bcc", a, orientation=spec.orientation))
    other = NyeTensor(perfect, cutoff * a).compute(turned(system))
    good = np.isfinite(result.tensor).all(axis=(1, 2))
    np.testing.assert_allclose(
        other.tensor[good],
        np.einsum("ia,jb,nab->nij", turn, turn, result.tensor[good]),
        atol=1e-11,
    )
    np.testing.assert_allclose(
        other.burgers(turn @ middle(system) + move, 15.0, line="x"),
        turn @ burgers,
        atol=0.02,
    )
    with mdapy.num_threads(1):
        np.testing.assert_array_equal(nye.compute(system).tensor, result.tensor)


def test_open_along_the_line():
    """A slab open along the line, and a larger crystal as the perfect one,
    whose surfaces are not sites of their own."""
    a, _, cutoff = CUBIC["bcc"]
    system, nye, burgers = cylinder("bcc screw", 25.0, length=8)
    perfect = dislocation_cylinder("bcc screw", a, CUBIC["bcc"][1], 15.0, displaced=False)  # fmt: skip
    nye = NyeTensor(perfect, cutoff * a)
    assert "sites=1" in repr(nye)
    box = mdapy.Box(system.box.matrix, origin=system.box.origin, pbc=False)
    result = nye.compute(system.with_box(box))
    np.testing.assert_allclose(
        result.burgers(middle(system), 14.0), burgers, atol=0.02 * a
    )
    assert set(result.columns()) == {"nye_tensor", "nye_matched"}
    assert system.with_columns(result)["nye_tensor"].shape[0] == len(system)


def test_two_shells_along_one_direction():
    """Neighbors of one direction are matched by their length."""
    a = 3.0
    simple = mdapy.System(np.zeros((1, 3)), mdapy.Box(np.eye(3) * a))
    result = NyeTensor(simple, 2.1 * a).compute(replicate(simple, 6))
    assert (result.matched == len(mdapy.NeighborList.build(simple, 2.1 * a))).all()
    np.testing.assert_allclose(result.correspondence[0], np.eye(3), atol=1e-14)


def test_atoms_without_neighbors():
    a = CUBIC["fcc"][0]
    cell = build_crystal("fcc", a)
    alone = mdapy.System(
        [[5.0, 5, 5], [5, 5, 5 + a / 2]], mdapy.Box(np.eye(3) * 30, pbc=False)
    )
    result = NyeTensor(cell, 0.85 * a).compute(alone)
    assert np.isnan(result.tensor).all() and (result.matched == 0).all()


def test_errors():
    a = CUBIC["fcc"][0]
    cell = build_crystal("fcc", a)
    with pytest.raises(InvalidParameter, match="cutoff"):
        NyeTensor(cell, 0.0)
    with pytest.raises(InvalidParameter, match="no neighbors"):
        NyeTensor(cell, 1.0)
    rng = np.random.default_rng(0)
    gas = mdapy.System(rng.uniform(0, 20, (200, 3)), mdapy.Box(np.eye(3) * 20))
    with pytest.raises(InvalidParameter, match="not a perfect crystal"):
        NyeTensor(gas, 5.0)
    system, nye, _ = cylinder("fcc edge", 20.0)
    result = nye.compute(system)
    center = middle(system)
    with pytest.raises(InvalidParameter, match="radius"):
        result.burgers(center, 0.0)
    with pytest.raises(InvalidParameter, match="three components"):
        result.burgers(center[:2], 5.0)
    with pytest.raises(InvalidParameter, match="axis"):
        result.burgers(center, 5.0, line="w")
    with pytest.raises(InvalidParameter, match="leaves the crystal"):
        result.burgers(center, 60.0)
    # an atom on the way without neighbors
    p = system["positions"]
    one = np.argmin(np.linalg.norm((p - center)[:, :2] - [10.0, 0.0], axis=1))
    d = np.linalg.norm(system.box.minimum_image(p - p[one]), axis=1)
    holed = nye.compute(system.filter((d == 0) | (d > 0.85 * a)))
    with pytest.raises(InvalidParameter, match="unlike the perfect"):
        holed.burgers(center, np.linalg.norm((p[one] - center)[:2]))
    slanted = mdapy.Box([[30, 0, 0], [0, 30, 0], [0, 10, 30.0]])
    tilted = mdapy.System(rng.uniform(0, 30, (50, 3)), slanted)
    with pytest.raises(InvalidParameter, match="vector c is not along the z axis"):
        nye.compute(tilted).burgers([15, 15, 15.0], 5.0)
    token = mdapy.CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        nye.compute(system, cancel=token)
