# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Grains followed through a trajectory: built polycrystals with known
orientations, sizes and boundary areas, and hand-made labels for the matching."""

import itertools
import warnings

import numpy as np
import polars as pl
import pytest

import mdapy as mp
from mdapy.analysis import GrainTracking, VoronoiAnalysis
from mdapy.analysis._grain_tracking import (
    _CUBIC,
    _HEXAGONAL,
    _disorientations,
    _nearest_equivalent,
    _quaternion_product,
)
from mdapy.build import (
    build_crystal,
    build_polycrystal,
    random_rotations,
    rotations_about,
)
from mdapy.errors import Cancelled, InvalidParameter
from mdapy.identify import GrainSegmentation
from mdapy.identify._grains import GrainResult
from mdapy.neighbor import find_overlapping

A = 3.615
COPPER = build_crystal("fcc", A, elements="Cu")


def quaternion(axis, degrees):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    half = np.radians(degrees) / 2
    return np.array([*(np.sin(half) * axis), np.cos(half)])


def matrix(q):
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def shaken(positions, box, sigma=0.05, seed=0):
    noise = np.random.default_rng(seed).normal(0, sigma, positions.shape)
    return mp.System(positions + noise, box, elements="Cu")


def lattice(box, rotation, shift=0.0):
    """The fcc sites, turned about the middle of the box, that lie in it."""
    half = int(np.ceil(np.linalg.norm(box) / A))
    cells = np.stack(np.meshgrid(*[np.arange(-half, half)] * 3), -1).reshape(-1, 1, 3)
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    points = ((cells + basis).reshape(-1, 3) * A + shift) @ rotation.T + box / 2
    return points[np.all((points >= 0) & (points < box), axis=1)]


def joined(outer, inner, inside, box, seed=0):
    """A grain where inside says, in a crystal around it."""
    points = np.concatenate([outer[~inside(outer)], inner[inside(inner)]])
    points = points[~find_overlapping(mp.System(points, mp.Box(box)), 0.7 * A / 2**0.5)]
    return shaken(points, mp.Box(box), seed=seed)


def cylinder(box, radius, degrees):
    """A grain turned about z inside a cylinder along z."""
    center = box[:2] / 2
    return joined(
        lattice(box, np.eye(3)),
        lattice(box, rotations_about("z", [degrees])[0], 0.3),
        lambda p: np.linalg.norm(p[:, :2] - center, axis=1) < radius,
        box,
    )


# --- the disorientation -------------------------------------------------------


@pytest.mark.parametrize("structure, group", [(1, _CUBIC), (2, _HEXAGONAL)])
def test_disorientation_against_all_rotations(structure, group):
    rng = np.random.default_rng(3)
    q = rng.normal(size=(2, 20, 4))
    q /= np.linalg.norm(q, axis=2, keepdims=True)
    angle, axis = _disorientations(q[0], q[1], structure)
    turns = np.array([matrix(g) for g in group])
    assert len(turns) == (24 if structure == 1 else 12)
    assert np.allclose(np.linalg.det(turns), 1)
    for first, second, turned, about in zip(q[0], q[1], angle, axis):
        a, b = matrix(first), matrix(second)
        best = min(
            np.degrees(np.arccos(np.clip((np.trace(g.T @ x.T @ y @ h) - 1) / 2, -1, 1)))
            for x, y in ((a, b), (b, a))
            for g, h in itertools.product(turns, turns)
        )
        assert turned == pytest.approx(best, abs=1e-6)
        assert np.linalg.norm(about) == pytest.approx(1)
        if structure == 1:
            assert about[0] >= about[1] >= about[2] >= 0
        else:
            azimuth = np.degrees(np.arctan2(about[1], about[0]))
            assert -1e-9 <= azimuth <= 30 + 1e-9 and about[2] >= 0
    # swapping the grains changes nothing
    swapped = _disorientations(q[1], q[0], structure)
    assert np.allclose(swapped[0], angle) and np.allclose(swapped[1], axis, atol=1e-6)


@pytest.mark.parametrize(
    "direction, degrees",
    [((1, 0, 0), 36.8699), ((1, 1, 1), 60.0), ((1, 1, 0), 38.9424)],
)
def test_coincidence_misorientations(direction, degrees):
    one = np.array([[0.0, 0.0, 0.0, 1.0]])
    angle, axis = _disorientations(one, quaternion(direction, degrees)[None], 1)
    assert angle[0] == pytest.approx(degrees, abs=1e-3)
    expected = np.sort(direction)[::-1] / np.linalg.norm(direction)
    assert np.allclose(axis[0], expected, atol=1e-4)


def test_structures_without_rotations():
    q = np.array([[0.0, 0.0, 0.0, 1.0]])
    angle, axis = _disorientations(q, q, 4)
    assert np.isnan(angle).all() and np.isnan(axis).all()
    assert _nearest_equivalent(q[0], q[0], 4)[1] == 0.0
    assert _disorientations(q, q, 1)[1].tolist() == [[1.0, 0.0, 0.0]]


# --- matching, with labels made by hand ---------------------------------------

CRYSTAL = build_crystal("fcc", A, elements="Cu", repeat=(12, 5, 5))
X = CRYSTAL["positions"][:, 0] / A


class Slabs(GrainSegmentation):
    """Takes the place of a segmentation: the grains of each frame are slabs of
    the crystal, as {name: (from, to)} in unit cells along x."""

    def __init__(self, frames, turns=None):
        super().__init__(1.0)
        self.frames = iter(frames)
        self.turns = turns or {}
        self.t = 0

    def compute(self, system, **kwargs):
        slabs = next(self.frames)
        x = system["positions"][:, 0] / A
        label = np.full(len(system), -1)
        for k, (low, high) in enumerate(slabs.values()):
            label[np.mod(x - low + 0.1, 12) < high - low] = k
        turns = []
        for name in slabs:
            turn = self.turns.get(name, lambda t: quaternion((0, 0, 1), 0.0))
            turns.append(turn(self.t))
        self.t += 1
        count = len(slabs)
        sizes = np.bincount(label[label >= 0], minlength=count)
        center = np.array(
            [system["positions"][label == k].mean(axis=0) for k in range(count)]
        ).reshape(-1, 3)
        return GrainResult(
            grain=label,
            sizes=sizes,
            structure=np.ones(count, np.int8),
            names=("other", "fcc"),
            orientation=np.array(turns).reshape(-1, 4),
            center=center,
            radius=np.zeros(count),
            radius_of_gyration=np.zeros(count),
            colors=np.zeros((count, 3)),
            threshold=1.0,
            merge_distance=np.empty(0),
            merge_size=np.empty(0),
        )


def follow(frames, turns=None, **options):
    systems = [CRYSTAL] * len(frames)
    return GrainTracking(Slabs(frames, turns), **options).compute(systems)


def tilted(degrees):
    return lambda t: quaternion((1, 0, 0), degrees)


TURNS = {"b": tilted(30.0), "c": tilted(50.0), "d": tilted(70.0)}
TWO = {"a": (0, 6), "b": (6, 12)}


def numbers(result):
    return [
        result.grains.filter(pl.col("frame") == t)["grain"].to_list()
        for t in range(len(result.frames))
    ]


def events(result):
    return result.events.select("frame", "kind", "grain", "other").rows()


def test_flicker_is_not_reported():
    piece = {"a": (0, 6), "b": (6, 9), "c": (9, 12)}
    frames = [TWO, TWO, piece, TWO, TWO, TWO, TWO]
    quiet = follow(frames, TURNS)
    assert numbers(quiet) == [[0, 1]] * 7 and events(quiet) == []
    # the atoms of the flicker are back in their grain, sizes as before
    assert quiet.grains.filter(pl.col("frame") == 2)["atoms"].to_list() == [600, 600]
    raw = follow(frames, TURNS, min_frames=1)
    assert numbers(raw)[2] == [0, 1, 2]
    assert events(raw) == [(2, "appeared", 2, 1), (3, "vanished", 2, 1)]


def test_grain_that_lasts_is_reported():
    piece = {"a": (0, 6), "b": (6, 9), "c": (9, 12)}
    result = follow([TWO, piece, piece, piece, TWO, TWO], TURNS)
    assert numbers(result)[1] == [0, 1, 2]
    assert events(result) == [(1, "appeared", 2, 1), (4, "vanished", 2, 1)]


def test_grain_gone_for_a_frame_takes_its_number_again():
    three = {"a": (0, 4), "b": (4, 8), "c": (8, 12)}
    without = {"a": (0, 4), "b": (4, 12)}
    result = follow([three, three, without, three, three], TURNS)
    assert numbers(result) == [[0, 1, 2]] * 2 + [[0, 1]] + [[0, 1, 2]] * 2
    assert events(result) == []


def test_split_and_merge():
    one = {"a": (0, 12)}
    halves = {"a": (0, 7), "e": (7, 12)}
    turns = {"e": lambda t: quaternion((1, 0, 0), 2.0)}
    result = follow([one] * 2 + [halves] * 4 + [one] * 4, turns)
    assert events(result) == [(2, "split", 1, 0), (6, "merged", 1, 0)]
    assert numbers(result)[-1] == [0]


def test_twin_appears_and_grain_vanishes_into_its_neighbor():
    twinned = {"a": (0, 4), "c": (4, 8), "b": (8, 12)}
    result = follow([TWO] * 2 + [twinned] * 4 + [{"b": (0, 12)}] * 4, TURNS)
    # 50 degrees from both neighbors, which gave as many atoms: not a split
    frame, kind, grain, other = events(result)[0]
    assert (frame, kind, grain) == (2, "appeared", 2) and other in (0, 1)
    kinds = [kind for _, kind, _, _ in events(result)]
    assert kinds == ["appeared", "vanished", "vanished"]


def test_equal_halves_give_the_number_to_the_first_atoms():
    result = follow(
        [{"a": (0, 12)}] + [{"e": (6, 12), "a": (0, 6)}] * 3,
        {"a": tilted(0.0), "e": tilted(0.0)},
    )
    frame = result.grains.filter((pl.col("frame") == 1) & (pl.col("grain") == 0))
    assert frame["x"][0] < 6 * A


def test_a_turn_beyond_max_rotation_is_another_grain():
    turns = {"b": lambda t: quaternion((1, 0, 0), 30.0 + 8.0 * t)}
    assert events(follow([TWO] * 4, turns)) == []
    result = follow([TWO] * 4, turns, max_rotation=5.0, min_frames=1)
    assert {kind for _, kind, _, _ in events(result)} == {"appeared", "vanished"}


def test_rotation_is_continuous_through_equivalent_orientations():
    rng = np.random.default_rng(1)
    turns = {
        "a": lambda t: _quaternion_product(
            quaternion((1, 2, 3), 8.0 * t), _CUBIC[rng.integers(24)]
        )
    }
    result = follow([TWO] * 8, turns)
    first = result.grains.filter(pl.col("grain") == 0)
    assert np.allclose(first["rotation"], 8.0 * np.arange(8), atol=1e-6)
    axis = first.select("axis_x", "axis_y", "axis_z").to_numpy()[1:]
    assert np.allclose(axis, np.array([1, 2, 3]) / 14**0.5)


def test_flat_boundaries_of_slabs_have_the_area_of_the_box():
    result = follow([{"a": (0, 4), "b": (4, 8), "c": (8, 12)}], TURNS)
    side = 5 * A
    # each pair of the three slabs touches once in the periodic box
    assert result.boundaries.select("grain_1", "grain_2").rows() == [
        (0, 1),
        (0, 2),
        (1, 2),
    ]
    assert np.allclose(result.boundaries["area"], side**2, rtol=0.005)
    assert result.grains["neighbors"].to_list() == [2, 2, 2]
    angle = result.boundaries["angle"].to_numpy()
    assert np.allclose(angle, [30.0, 40.0, 20.0])


def test_a_structure_without_rotations_has_no_angles(monkeypatch):
    monkeypatch.setattr("mdapy.analysis._grain_tracking._SYMMETRY", {})
    result = follow([TWO] * 2, TURNS)
    assert result.grains["rotation"].null_count() == 4
    assert result.boundaries["angle"].null_count() == len(result.boundaries)


# --- built polycrystals -------------------------------------------------------


def known_angle(first, second):
    """The disorientation of two rotation matrices of cubic grains."""
    turns = [matrix(g) for g in _CUBIC]
    return min(
        np.degrees(np.arccos(np.clip((np.trace(first.T @ second @ g) - 1) / 2, -1, 1)))
        for g in turns
    )


def test_flat_boundaries_between_random_grains():
    side = 14 * A
    turns = random_rotations(2, seed=2)
    seeds = [[side / 4, side / 2, side / 2], [3 * side / 4, side / 2, side / 2]]
    crystal = build_polycrystal(COPPER, mp.Box(side), seeds, orientations=turns)
    frame = shaken(crystal["positions"], crystal.box)
    result = GrainTracking().compute([frame])
    row = result.boundaries.row(0, named=True)
    assert row["area"] == pytest.approx(2 * side**2, rel=0.03)
    assert row["angle"] == pytest.approx(known_angle(*turns), abs=0.3)
    # a single frame is the segmentation of that frame
    found = GrainSegmentation().compute(frame)
    assert result.grains["atoms"].to_list() == found.sizes.tolist()
    assert np.allclose(
        result.grains.select("qx", "qy", "qz", "qw").to_numpy(), found.orientation
    )
    assert result.threshold == found.threshold
    assert result.grains["time"].null_count() == 2 and result.events.is_empty()


def test_sphere_and_thin_lamella():
    box = np.full(3, 50.0)
    turns = random_rotations(2, seed=11)
    outer, inner = lattice(box, turns[0]), lattice(box, turns[1], 0.3)
    radius = 17.0
    sphere = joined(
        outer, inner, lambda p: np.linalg.norm(p - box / 2, axis=1) < radius, box
    )
    area = GrainTracking().compute([sphere]).boundaries["area"]
    assert area[0] == pytest.approx(4 * np.pi * radius**2, rel=0.06)
    # two boundaries of one pair 6 Å apart do not spoil each other's normals
    lamella = joined(outer, inner, lambda p: np.abs(p[:, 0] - 25.0) < 3.0, box)
    result = GrainTracking().compute([lamella])
    assert result.boundaries["area"][0] == pytest.approx(2 * 50.0**2, rel=0.06)


def test_columnar_grains_meeting_in_lines():
    box = mp.Box(np.diag([16 * A, 16 * A, 4 * A]))
    seeds = np.array([[0.2, 0.2, 0.5], [0.7, 0.3, 0.5], [0.4, 0.75, 0.5]]) @ box.matrix
    crystal = build_polycrystal(
        COPPER, box, seeds, orientations=rotations_about("z", [0.0, 30.0, 60.0])
    )
    result = GrainTracking().compute([shaken(crystal["positions"], box)])
    cells = VoronoiAnalysis(faces=True).compute(mp.System(seeds, box))
    # the walls between the columns: the faces of the seeds across x and y
    i = np.repeat(np.arange(3), np.diff(cells.offsets))
    walls = cells.areas[(i != cells.j) & (cells.j >= 0)].sum() / 2
    assert result.boundaries["area"].sum() == pytest.approx(walls, rel=0.05)
    assert result.grains["neighbors"].to_list() == [2, 2, 2]


@pytest.fixture(scope="module")
def shrinking():
    """A turning grain in a cylinder of shrinking radius, then none, the same
    atoms in every frame: those inside move to the nearest free sites of the
    turned crystal."""
    box = np.array([16 * A, 16 * A, 4 * A])
    crystal = lattice(box, np.eye(3))
    across = np.linalg.norm(crystal[:, :2] - box[:2] / 2, axis=1)
    frames = []
    for t, radius in enumerate((22.0, 19.0, 16.0, 13.0, 0.0, 0.0, 0.0)):
        positions = crystal.copy()
        turned = lattice(box, rotations_about("z", [20.0 + 3.0 * t])[0], 0.3)
        turned = turned[np.linalg.norm(turned[:, :2] - box[:2] / 2, axis=1) < radius]
        atoms = np.flatnonzero(across < radius)
        away = np.linalg.norm(positions[atoms][:, None] - turned[None], axis=2)
        pairs = np.column_stack(np.unravel_index(np.argsort(away, None), away.shape))
        taken_atom, taken_site = set(), set()
        for atom, site in pairs.tolist():
            if atom not in taken_atom and site not in taken_site:
                positions[atoms[atom]] = turned[site]
                taken_atom.add(atom)
                taken_site.add(site)
        frame = shaken(positions, mp.Box(box), seed=t)
        frames.append(
            mp.System(
                frame["positions"], frame.box, elements="Cu", info={"time": 2.0 * t}
            )
        )
    return box, frames


def test_shrinking_cylinder(shrinking):
    box, frames = shrinking
    result = GrainTracking(atom_grains=True).compute(frames)
    assert numbers(result) == [[0, 1]] * 4 + [[0]] * 3
    grain = result.grains.filter(pl.col("grain") == 1)
    assert np.allclose(grain["rotation"], [0, 3, 6, 9], atol=0.1)
    assert np.allclose(grain["axis_z"][1:], 1, atol=1e-3)
    assert (np.diff(grain["atoms"].to_numpy()) < 0).all()
    assert grain["time"].to_list() == [0.0, 2.0, 4.0, 6.0]
    density = len(frames[0]) / np.prod(box)
    radius = np.sqrt(grain["atoms"].to_numpy() / density / box[2] / np.pi)
    assert np.allclose(
        result.boundaries["area"], 2 * np.pi * radius * box[2], rtol=0.06
    )
    assert np.allclose(result.boundaries["angle"], [20, 23, 26, 29], atol=0.3)
    assert events(result) == [(4, "vanished", 1, 0)]
    assert result.atom_grains.shape == (7, len(frames[0]))
    counts = np.bincount(result.atom_grains[0])
    assert (
        counts.tolist() == result.grains.filter(pl.col("frame") == 0)["atoms"].to_list()
    )


def test_the_order_of_the_atoms_does_not_matter(shrinking):
    _, frames = shrinking
    rng = np.random.default_rng(5)
    ids = np.arange(len(frames[0])) + 1
    plain, mixed = [], []
    for frame in frames[:3]:
        order = rng.permutation(len(frame))
        for out, take in ((plain, np.arange(len(frame))), (mixed, order)):
            system = mp.System(frame["positions"][take], frame.box)
            out.append(system.with_columns(id=ids[take]))
    first = GrainTracking(atom_grains=True).compute(plain)
    second = GrainTracking(atom_grains=True).compute(mixed)
    assert first.grains.equals(second.grains)
    assert first.boundaries.equals(second.boundaries)
    # atom_grains is in the order of the first frame as it was given
    back = np.argsort(mixed[0]["id"])
    assert np.array_equal(first.atom_grains, second.atom_grains[:, back])


def test_images_translations_and_turned_samples(shrinking):
    box, frames = shrinking
    frames = frames[:2]
    base = GrainTracking().compute(frames)
    rng = np.random.default_rng(7)
    images = [
        mp.System(f["positions"] + rng.integers(-2, 3, (len(f), 3)) * box, f.box)
        for f in frames
    ]
    moved = [mp.System(f["positions"] + [3.1, -2.2, 1.3], f.box) for f in frames]
    # a quarter turn about z of sample and box
    turn = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    turned = [
        mp.System((f["positions"] - box / 2) @ turn.T + box / 2, f.box) for f in frames
    ]
    for other in (images, moved, turned):
        result = GrainTracking().compute(other)
        assert result.grains["atoms"].to_list() == pytest.approx(
            base.grains["atoms"].to_list(), abs=25
        )
        assert np.allclose(
            result.boundaries["area"], base.boundaries["area"], rtol=0.02
        )
        assert np.allclose(
            result.boundaries["angle"], base.boundaries["angle"], atol=0.1
        )
        assert np.allclose(result.grains["rotation"], base.grains["rotation"], atol=0.1)


def test_largest_successor_in_numpy(shrinking):
    _, frames = shrinking
    result = GrainTracking(atom_grains=True).compute(frames)
    for before, after in itertools.pairwise(result.atom_grains):
        for grain in np.unique(before):
            heirs = np.bincount(after[before == grain])
            if grain in after:
                assert heirs.argmax() == grain


@pytest.mark.parametrize("periodic", [False, True])
def test_free_surfaces(periodic):
    side, height = 12 * A, 25.0
    turns = random_rotations(2, seed=1)
    seeds = [[side / 4, side / 2, side / 2], [3 * side / 4, side / 2, side / 2]]
    crystal = build_polycrystal(COPPER, mp.Box(side), seeds, orientations=turns)
    z = crystal["positions"][:, 2]
    film = crystal["positions"][(z > 10) & (z < 10 + height)]
    # a periodic box with a vacuum, or a box open along z
    box = mp.Box(
        np.diag([side, side, height + 12]),
        origin=[0, 0, 4],
        pbc=[True, True, periodic],
    )
    result = GrainTracking().compute([shaken(film, box)])
    assert result.boundaries["area"][0] == pytest.approx(2 * side * height, rel=0.06)


def test_hexagonal_grains():
    # a cylinder along c turned by 25 degrees inside a single crystal
    magnesium = build_crystal("hcp", 3.21, c=5.21, elements="Mg")
    edge = np.array([20 * 3.21, 12 * 3.21 * 3**0.5, 3 * 5.21])
    box = mp.Box(np.diag(edge))
    center = edge / 2
    turned = build_polycrystal(
        magnesium, box, [center], orientations=rotations_about("z", [25.0])
    )
    plain = build_polycrystal(
        magnesium, box, [center], orientations=rotations_about("z", [0.0])
    )

    def inside(system):
        positions = system["positions"]
        return np.linalg.norm(positions[:, :2] - center[:2], axis=1) < 16.0

    both = [plain["positions"][~inside(plain)], turned["positions"][inside(turned)]]
    crystal = mp.System(np.concatenate(both), box, elements="Mg")
    crystal = crystal.filter(~find_overlapping(crystal, 0.7 * 3.2))
    result = GrainTracking().compute([crystal])
    row = result.boundaries.row(0, named=True)
    assert result.grains["structure"].to_list() == ["hcp", "hcp"]
    assert row["angle"] == pytest.approx(25.0, abs=0.2)
    assert row["axis_3"] == pytest.approx(1.0, abs=1e-3)


# --- options, warnings and errors ---------------------------------------------


def test_frames_too_far_apart_warn():
    shifted = [
        {"a": (0, 6), "b": (6, 12)},
        {"a": (2.5, 8.5), "b": (8.5, 14.5)},
        {"a": (5, 11), "b": (11, 17)},
    ]
    with pytest.warns(UserWarning, match="too far apart"):
        follow(shifted, TURNS)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        follow([TWO] * 2, TURNS)


def test_no_grains_and_generators():
    gas = mp.System(np.random.default_rng(0).uniform(0, 30, (500, 3)), mp.Box(30.0))
    calls = []
    result = GrainTracking().compute(
        (f for f in [gas, gas]),
        progress=lambda done, total: calls.append((done, total)),
    )
    assert calls == [(1, 0), (2, 0)]
    assert result.grains.is_empty() and result.boundaries.is_empty()
    assert result.frames["grains"].to_list() == [0, 0]
    assert result.frames["crystalline"][0] < 0.05
    assert result.atom_grains is None


def test_result_does_not_depend_on_threads(shrinking):
    _, frames = shrinking
    before = mp.get_num_threads()
    results = []
    for threads in (1, 4):
        with mp.num_threads(threads):
            results.append(GrainTracking().compute(frames[:2]))
    assert mp.get_num_threads() == before
    assert results[0].boundaries.equals(results[1].boundaries)


def test_errors(shrinking):
    _, frames = shrinking
    for options in (
        {"max_rotation": 0.0},
        {"max_rotation": 30.0},
        {"min_frames": 0},
        {"min_frames": 1.5},
        {"min_frames": True},
        {"boundary_smoothing": 0.0},
    ):
        with pytest.raises(InvalidParameter):
            GrainTracking(**options)
    with pytest.raises(InvalidParameter, match="GrainSegmentation"):
        GrainTracking("graph")
    with pytest.raises(InvalidParameter, match="adopt_orphans"):
        GrainTracking(GrainSegmentation(adopt_orphans=False))
    tracking = GrainTracking()
    assert "min_frames=3" in repr(tracking)
    with pytest.raises(InvalidParameter, match="no frames"):
        tracking.compute([])
    empty = mp.System(np.empty((0, 3)), mp.Box(10.0))
    with pytest.raises(InvalidParameter, match="frame 0"):
        tracking.compute([empty])
    fewer = mp.System(frames[0]["positions"][:-1], frames[0].box)
    with pytest.raises(InvalidParameter, match="frame 1"):
        tracking.compute([frames[0], fewer])
    thin = mp.System([[0.0, 0, 0], [1.8, 1.8, 0]], mp.Box(3.615))
    with pytest.raises(InvalidParameter, match="frame 0"):
        tracking.compute([thin])
    token = mp.CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        tracking.compute(frames, cancel=token)
