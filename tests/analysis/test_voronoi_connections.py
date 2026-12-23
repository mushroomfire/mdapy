# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

from collections import Counter

import numpy as np
import pytest

import mdapy as mp
from mdapy.analysis import ClusterAnalysis, VoronoiAnalysis, VoronoiConnections
from mdapy.errors import InvalidParameter
from mdapy.transform import replicate

from lattices import crystal, icosahedron

KINDS = ("vertex", "edge", "face", "four", "interpenetrating")


def joined_icosahedra(kind):
    """Two icosahedra that share a vertex, an edge, a face or interpenetrate,
    the two centers first."""
    if kind == "interpenetrating":
        # rings of five around a common axis, the centers between the rings
        h, angle = 2.6, 2 * np.pi * np.arange(5) / 5
        ring = np.stack([np.cos(angle), np.sin(angle)], axis=1) * 2.35
        turned = np.stack([np.cos(angle + np.pi / 5), np.sin(angle + np.pi / 5)], 1)
        rings = [
            np.column_stack([xy, np.full(5, z)])
            for xy, z in ((ring, 0.0), (turned * 2.35, h), (turned * 2.35, -h))
        ]
        axis = [[0, 0, h / 2], [0, 0, -h / 2], [0, 0, 1.5 * h], [0, 0, -1.5 * h]]
        return np.vstack([axis, *rings])
    shell = icosahedron(2.6)["positions"][1:] - 10.0
    apart = np.linalg.norm(shell[:, None] - shell, axis=2)
    side = apart[apart > 0.1].min() + 0.01
    if kind == "vertex":
        common = shell[:1]
    elif kind == "edge":
        common = shell[[0, np.flatnonzero((apart[0] < side) & (apart[0] > 0.1))[0]]]
    else:
        near = np.flatnonzero((apart[0] < side) & (apart[0] > 0.1))
        third = next(k for k in near[1:] if apart[near[0], k] < side)
        common = shell[[0, near[0], third]]
    middle = common.mean(axis=0)
    normal = middle / np.linalg.norm(middle)

    def mirror(x):
        return x - 2 * ((x - middle) @ normal)[:, None] * normal

    other = mirror(shell)
    new = np.linalg.norm(other[:, None] - shell, axis=2).min(axis=1) > 1e-6
    return np.vstack([np.zeros((1, 3)), mirror(np.zeros((1, 3))), shell, other[new]])


def laves(n):
    """The Laves phase C15, Zr on diamond sites and Cu on the tetrahedra
    between them, n cubic cells along each axis."""
    fcc = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    tetrahedron = np.array([[5, 5, 5], [5, 7, 7], [7, 5, 7], [7, 7, 5]]) / 8
    x = np.vstack([fcc, fcc + 0.25, *(fcc + t for t in tetrahedron)]) % 1
    cell = mp.System(x * 7.45, mp.Box(7.45), elements=["Zr"] * 8 + ["Cu"] * 16)
    return replicate(cell, (n, n, n))


def brute_force(system, centers, **thresholds):
    """Every connection from the sets of shell atoms, an atom and its image,
    of the centers in the box and of all the images around it."""
    cells = VoronoiAnalysis(faces=True, **thresholds).compute(system)
    shells = {}
    for a in np.flatnonzero(centers):
        s = slice(cells.offsets[a], cells.offsets[a + 1])
        shells[a] = {
            (int(j), *map(int, m))
            for j, m in zip(cells.j[s], cells.shifts[s])
            if j >= 0
        }
    reach = 2 * int(np.abs(cells.shifts).max())
    images = np.stack(np.meshgrid(*[np.arange(-reach, reach + 1)] * 3), -1)
    found = {}
    for a in shells:
        for b in shells:
            for image in images.reshape(-1, 3):
                m = tuple(map(int, image))
                if b < a or (a == b and m <= (0, 0, 0)):
                    continue
                other = {(j, *(np.array(s) + m)) for j, *s in shells[b]}
                shared = len(shells[a] & {tuple(map(int, x)) for x in other})
                back = (int(a), *(-image).tolist())
                near = (int(b), *m) in shells[a] or back in shells[b]
                if near or shared:
                    kind = 4 if near else min(shared, 4) - 1
                    found[(int(a), int(b), *m)] = (shared, kind)
    return found


def as_dict(result):
    keys = np.column_stack([result.pairs, result.shifts]).tolist()
    values = zip(result.shared.tolist(), result.kind.tolist())
    found = dict(zip(map(tuple, keys), values))
    assert len(found) == len(result.pairs)  # each connection once
    return found


@pytest.mark.parametrize(
    "kind, shared", [("vertex", 1), ("edge", 2), ("face", 3), ("interpenetrating", 5)]
)
@pytest.mark.parametrize("corner", [0.3, 14.9])
def test_two_icosahedra(kind, shared, corner):
    x = joined_icosahedra(kind) + corner  # at 0.3 Å across the boundary
    box = mp.Box(30.0)
    system = mp.System(box.wrap(x)[0], box, elements="Cu")
    result = VoronoiConnections().compute(system)
    np.testing.assert_array_equal(np.flatnonzero(result.centers), [0, 1])
    assert result.counts == {k: int(k == kind) for k in KINDS}
    assert result.shared.tolist() == [shared]
    apart = np.diff(system["positions"][:2], axis=0) + result.shifts * 30.0
    np.testing.assert_allclose(apart, np.diff(x[:2], axis=0), atol=1e-12)
    assert result.sizes.tolist() == [2] and not result.spanning.any()
    assert result.members.all()
    np.testing.assert_array_equal(result.cluster, [0, 0] + [-1] * (len(x) - 2))

    # the same two apart when their kind does not join them
    others = tuple(k for k in KINDS if k != kind)
    alone = VoronoiConnections(network=others).compute(system)
    assert alone.sizes.tolist() == [1, 1] and alone.counts == result.counts


@pytest.mark.parametrize("n", [1, 3])
def test_laves_phase(n):
    # an icosahedron has 6 interpenetrating neighbors, 18 others by a vertex, 6
    # by an edge and 12 by a face; each connection is counted once
    system = laves(n)
    result = VoronoiConnections(relative_face_threshold=0.01).compute(system)
    copper = np.asarray(system["element"].astype(str)) == "Cu"
    np.testing.assert_array_equal(result.centers, copper)
    half = int(copper.sum()) // 2
    assert result.counts == dict(
        zip(KINDS, (18 * half, 6 * half, 12 * half, 0, 6 * half))
    )
    assert set(result.shared[result.kind == 4]) == {5}
    assert result.sizes.tolist() == [2 * half] and result.spanning.tolist() == [True]
    assert result.members.all()


@pytest.mark.parametrize(
    "kind, counts",
    [
        # the numbers of neighbors in the shells of the lattice, by the atoms shared
        ("fcc", (12, 24, 0, 6, 12)),  # 4th, 3rd, none, 2nd and 1st neighbors
        ("sc", (6, 12, 0, 0, 6)),  # 1st neighbors touch and share none
    ],
)
def test_lattices_with_every_atom_a_center(kind, counts):
    if kind == "sc":
        system = replicate(
            mp.System([[0.0, 0, 0]], mp.Box(3.0), elements="Po"), (6,) * 3
        )
    else:
        system = crystal(kind, 3.6, repeat=(4, 4, 4))
    centers = np.ones(len(system), dtype=bool)
    result = VoronoiConnections(relative_face_threshold=0.01).compute(
        system, centers=centers
    )
    assert result.counts == {k: c * len(system) // 2 for k, c in zip(KINDS, counts)}


@pytest.mark.parametrize("pbc", [True, (True, False, True)])
@pytest.mark.parametrize("threshold", [0.0, 0.02])
def test_against_brute_force(pbc, threshold, monkeypatch):
    rng = np.random.default_rng(4)
    box = mp.Box([[7.0, 0, 0], [1.0, 6.5, 0], [-0.8, 0.6, 7.5]], pbc=pbc)
    system = mp.System(box.to_cartesian(rng.random((24, 3))), box, elements="Ar")
    centers = rng.random(24) < 0.4
    finder = VoronoiConnections(relative_face_threshold=threshold)
    result = finder.compute(system, centers=centers)
    expected = brute_force(system, centers, relative_face_threshold=threshold)
    assert as_dict(result) == expected
    assert len({kind for _, kind in expected.values()}) >= 3
    assert sum(result.counts.values()) == len(expected)

    # a few pairs at a time give the same
    monkeypatch.setattr("mdapy.analysis._voronoi_connections._BLOCK", 40)
    assert as_dict(finder.compute(system, centers=centers)) == expected


def test_network_is_that_of_the_connections():
    rng = np.random.default_rng(1)
    system = mp.System(rng.random((600, 3)) * 20, mp.Box(20.0), elements="Ar")
    centers = rng.random(600) < 0.05
    result = VoronoiConnections(network=["face", "interpenetrating"]).compute(
        system, centers=centers
    )
    # labels spread along the connections until they settle
    label = np.arange(600)
    joined = result.pairs[np.isin(result.kind, [2, 4])]
    for _ in range(600):
        for a, b in joined:
            label[a] = label[b] = min(label[a], label[b])
    sizes = sorted(Counter(label[centers].tolist()).values(), reverse=True)
    assert result.sizes.tolist() == sizes and len(sizes) > 1 and sizes[0] > 2
    for a in np.flatnonzero(centers):
        np.testing.assert_array_equal(
            result.cluster[centers] == result.cluster[a], label[centers] == label[a]
        )


def test_network_of_neighbors_is_that_of_cluster_analysis():
    # copper of a dilute Laves phase: interpenetrating centers are the pairs
    # of copper atoms closer than 3 Å
    system = laves(3)
    copper = np.flatnonzero(np.asarray(system["element"].astype(str)) == "Cu")
    centers = np.zeros(len(system), dtype=bool)
    centers[np.random.default_rng(0).choice(copper, 150, replace=False)] = True
    result = VoronoiConnections(
        network="interpenetrating", relative_face_threshold=0.01
    ).compute(system, centers=centers)
    expected = ClusterAnalysis(3.0).compute(system.filter(centers))
    np.testing.assert_array_equal(result.cluster[centers], expected.cluster)
    np.testing.assert_array_equal(result.sizes, expected.sizes)
    np.testing.assert_array_equal(result.spanning, expected.spanning)
    assert (result.cluster[~centers] == -1).all()


def test_index_and_no_centers():
    system = laves(2)
    zr = VoronoiConnections((0, 0, 12, 4), relative_face_threshold=0.01)
    result = zr.compute(system)
    assert result.centers.sum() == len(system) // 3  # the Zr atoms
    # trailing zeros do not matter
    same = VoronoiConnections((0, 0, 12, 4, 0, 0), relative_face_threshold=0.01)
    np.testing.assert_array_equal(same.compute(system).centers, result.centers)
    # the first numbers alone are not enough
    assert (
        not VoronoiConnections((0, 0, 12), face_threshold=1e9)
        .compute(system)
        .centers.any()
    )

    none = VoronoiConnections((3, 3, 3)).compute(system)
    assert none.counts == dict.fromkeys(KINDS, 0)
    assert none.pairs.shape == (0, 2) and none.shifts.shape == (0, 3)
    assert len(none.sizes) == 0 and not none.members.any()
    assert (none.cluster == -1).all()


def test_result_as_columns_and_names():
    system = laves(1)
    result = VoronoiConnections(relative_face_threshold=0.01).compute(system)
    np.testing.assert_array_equal(
        system.with_columns(result)["cluster"], result.cluster
    )
    names = np.array(result.kinds)[result.kind]
    assert (names == "face").sum() == result.counts["face"]
    assert repr(VoronoiConnections(network="face")).startswith(
        "VoronoiConnections((0, 0, 12, 0), network=('face',)"
    )


def test_wrong_input():
    for index in ((), (0, 0), (0, -1, 12)):
        with pytest.raises(InvalidParameter, match="index"):
            VoronoiConnections(index)
    for network in ((), "corner", ("face", 3)):
        with pytest.raises(InvalidParameter, match="network"):
            VoronoiConnections(network=network)
    with pytest.raises(InvalidParameter, match="edge_threshold"):
        VoronoiConnections(edge_threshold=-1.0)
    for centers in (np.ones(3, dtype=bool), np.zeros(24)):
        with pytest.raises(InvalidParameter, match="boolean mask"):
            VoronoiConnections().compute(laves(1), centers=centers)
