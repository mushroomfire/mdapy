# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The grains of a polycrystal followed through a trajectory."""

import warnings
from collections.abc import Iterable, Sized
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from mdapy._core import analysis as _native
from mdapy._core import neighbor as _search
from mdapy.analysis._dynamics import _Matching
from mdapy.analysis._voronoi import VoronoiAnalysis
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import _native_token
from mdapy.errors import Cancelled, InvalidParameter, MdapyError
from mdapy.identify._grains import GrainSegmentation
from mdapy.identify._ptm import PolyhedralTemplateMatching

# a link of two grains of successive frames: the atoms they share, as a
# fraction of the atoms of the smaller one
_SHARE = 0.5
# a warning when the median of that fraction over the continuations is below
_LOW_OVERLAP = 0.7
# vacuum, in units of the median nearest neighbor distance: points farther
# from every atom than _EMPTY stand for it where a point farther than _DEEP
# is within _REACH, which is not so anywhere inside a solid
_EMPTY = 0.8
_DEEP = 1.5
_REACH = 1.2
_FARTHEST = 2.5


def _quaternion_product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The products of quaternions (x, y, z, w), broadcast."""
    av, aw = a[..., :3], a[..., 3:]
    bv, bw = b[..., :3], b[..., 3:]
    vector = aw * bv + bw * av + np.cross(av, bv)
    scalar = aw * bw - np.sum(av * bv, axis=-1, keepdims=True)
    return np.concatenate([vector, scalar], axis=-1)


def _conjugate(q: np.ndarray) -> np.ndarray:
    return q * np.array([-1.0, -1.0, -1.0, 1.0])


def _cubic_rotations() -> np.ndarray:
    """The 24 rotations of the cube."""
    rotations = [np.eye(4)[k] for k in range(4)]
    half = np.sqrt(0.5)
    for i in range(4):
        for j in range(i + 1, 4):
            for sign in (1.0, -1.0):
                q = np.zeros(4)
                q[i], q[j] = half, sign * half
                rotations.append(q)
    for signs in np.ndindex(2, 2, 2):
        rotations.append(np.array([*(0.5 - np.array(signs)), 0.5]))
    return np.array(rotations)


def _hexagonal_rotations() -> np.ndarray:
    """The 12 rotations of the hexagonal prism, its axis along z and a corner
    along x, as polyhedral template matching sets its templates."""
    angle = np.arange(6) * np.pi / 6
    zero = np.zeros(6)
    about_axis = np.stack([zero, zero, np.sin(angle), np.cos(angle)], axis=1)
    half_turns = np.stack([np.cos(angle), np.sin(angle), zero, zero], axis=1)
    return np.concatenate([about_axis, half_turns])


# the rotations of the lattice of each structure of polyhedral template matching
_CUBIC, _HEXAGONAL = _cubic_rotations(), _hexagonal_rotations()
_SYMMETRY = {1: _CUBIC, 3: _CUBIC, 5: _CUBIC, 6: _CUBIC}
_SYMMETRY.update({2: _HEXAGONAL, 7: _HEXAGONAL, 8: _HEXAGONAL})


def _disorientations(
    first: np.ndarray, second: np.ndarray, structure: int
) -> tuple[np.ndarray, np.ndarray]:
    """Disorientation of pairs of lattices of one structure.

    (P, 4) orientations; returns the (P,) angles in degrees and the (P, 3)
    axes in the axes of the crystal, reduced to one triangle of the
    stereogram, NaN for a structure without rotations.
    """
    group = _SYMMETRY.get(int(structure))
    count = len(first)
    if group is None:
        return np.full(count, np.nan), np.full((count, 3), np.nan)
    turns = _quaternion_product(_conjugate(first), second)
    turned = _quaternion_product(turns[:, None], group[None])
    scalar = np.abs(turned[..., 3])
    best = scalar.max(axis=1)
    angle = np.degrees(2 * np.arccos(np.minimum(best, 1.0)))
    length = np.linalg.norm(turned[..., :3], axis=2, keepdims=True)
    axis = np.abs(turned[..., :3]) / np.maximum(length, 1e-300)
    if group is _CUBIC:
        axis = -np.sort(-axis, axis=2)
    else:
        azimuth = np.mod(
            np.arctan2(turned[..., 1], turned[..., 0]), np.pi / 3
        )  # of either sense of the axis
        azimuth = np.minimum(azimuth, np.pi / 3 - azimuth)
        radius = np.hypot(axis[..., 0], axis[..., 1])
        axis = np.stack(
            [radius * np.cos(azimuth), radius * np.sin(azimuth), axis[..., 2]], axis=2
        )
    # several rotations may have the smallest angle: the axis largest in order
    tied = scalar >= best[:, None] - 1e-9
    rounded = np.round(axis, 7)
    order = np.lexsort(
        (rounded[..., 2], rounded[..., 1], rounded[..., 0], tied), axis=-1
    )
    chosen = axis[np.arange(count), order[:, -1]]
    chosen[angle < 1e-6] = (1.0, 0.0, 0.0)
    return angle, chosen


def _nearest_equivalent(
    orientation: np.ndarray, reference: np.ndarray, structure: int
) -> tuple[np.ndarray, float]:
    """The equivalent of an orientation nearest a reference, and the angle in
    degrees between them."""
    group = _SYMMETRY.get(int(structure))
    if group is None:
        return orientation, 0.0
    turned = _quaternion_product(orientation[None], group)
    dot = turned @ reference
    k = int(np.argmax(np.abs(dot)))
    angle = np.degrees(2 * np.arccos(min(abs(dot[k]), 1.0)))
    return turned[k] * (1.0 if dot[k] >= 0 else -1.0), float(angle)


def _overlaps(first: np.ndarray, second: np.ndarray, sizes: tuple[int, int]):
    """The (G, H) numbers of atoms in grain g of one labeling and grain h of
    another, labels -1 for none."""
    both = (first >= 0) & (second >= 0)
    code = first[both] * sizes[1] + second[both]
    return np.bincount(code, minlength=sizes[0] * sizes[1]).reshape(sizes)


@dataclass
class _Track:
    """A grain as it is followed, under a number of its own until it is reported."""

    born: int
    structure: int
    orientation: np.ndarray
    first: np.ndarray
    last: int = 0
    frames: int = 0
    number: int = -1


@dataclass
class _Frame:
    """What is kept of a frame until it is reported."""

    time: float | None
    crystalline: float
    # the track of each atom, -1 for none, and of each track of the frame its
    # number of atoms, center, orientation and share of atoms kept
    label: np.ndarray
    tracks: dict[int, tuple[int, np.ndarray, np.ndarray | None, float]]
    # the faces between atoms of two grains: the atoms, the midpoints and the
    # area vectors from the first atom to the second
    faces: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    box: Any = field(repr=False, default=None)


def _vacuum_points(system: System, token: Any) -> np.ndarray:
    """Points that stand for the vacuum of a system, beyond its free surfaces
    and in its voids, so that the Voronoi cells of the atoms end there."""
    box = system.box
    positions = np.ascontiguousarray(system["positions"])
    matrix = np.ascontiguousarray(box.matrix)
    origin = np.ascontiguousarray(box.origin)
    pbc = np.ascontiguousarray(box.pbc)

    def tree(atoms: np.ndarray) -> Any:
        return _search.KdTree(np.ascontiguousarray(atoms), matrix, origin, pbc)

    def distance(of: Any, points: np.ndarray, k: int = 1) -> np.ndarray:
        return of.nearest(np.ascontiguousarray(points), k, None, token)[2][:, k - 1]

    atoms = tree(positions)
    spacing = float(np.median(distance(atoms, positions, 2)))
    fractional = box.to_fractional(positions)
    margin = _FARTHEST * spacing / np.asarray(box.thickness)
    low = np.where(pbc, 0.0, fractional.min(axis=0) - margin)
    high = np.where(pbc, 1.0, fractional.max(axis=0) + margin)
    count = np.maximum(
        1, np.ceil(np.linalg.norm(matrix, axis=1) * (high - low) / spacing)
    ).astype(int)
    axes = [
        low[d] + (np.arange(count[d]) + 0.5) * (high[d] - low[d]) / count[d]
        for d in range(3)
    ]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    points = box.to_cartesian(grid)
    # off the regular places of the grid, where cells would be degenerate
    points += np.random.default_rng(0).uniform(-0.05, 0.05, points.shape) * spacing
    empty = distance(atoms, points)
    near = (empty > _EMPTY * spacing) & (empty < _FARTHEST * spacing)
    points, empty = points[near], empty[near]
    deep = empty > _DEEP * spacing
    if not deep.any():
        return points[:0]
    return points[distance(tree(points[deep]), points) <= _REACH * spacing]


def _boundary_faces(
    system: System, label: np.ndarray, token: Any, cancel: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The Voronoi faces between atoms of different grains."""
    n = len(system)
    positions = np.asarray(system["positions"])
    empty = _vacuum_points(system, token)
    whole = system
    if len(empty):
        whole = System(np.concatenate([positions, empty]), system.box)
    cells = VoronoiAnalysis(faces=True).compute(whole, cancel=cancel)
    i = np.repeat(np.arange(len(whole)), np.diff(cells.offsets))[: cells.offsets[n]]
    j = np.asarray(cells.j[: cells.offsets[n]], dtype=np.int64)
    keep = np.flatnonzero((j > i) & (j < n))
    i, j = i[keep], j[keep]
    cross = (label[i] != label[j]) & (label[i] >= 0) & (label[j] >= 0)
    keep, i, j = keep[cross], i[cross], j[cross]
    vector = positions[j] - positions[i] + cells.shifts[keep] @ system.box.matrix
    length = np.linalg.norm(vector, axis=1)
    normal = vector / np.maximum(length, 1e-300)[:, None]
    return (
        i.astype(np.int32),
        j.astype(np.int32),
        positions[i] + 0.5 * vector,
        cells.areas[keep][:, None] * normal,
    )


@dataclass(frozen=True)
class GrainTrackingResult(Result):
    """The grains of a trajectory.

    Attributes
    ----------
    grains : polars.DataFrame
        One row for each grain of each frame: frame int64, time float64 (ps,
        null without one), grain int64, atoms int64, structure str, x y z
        float64 (center in Å), qx qy qz qw float64 (orientation, continuous
        through the frames), rotation float64 (degrees since the grain was
        first seen), axis_x axis_y axis_z float64 (axis of that rotation in the
        axes of the box), overlap float64 (share of atoms kept from the
        previous frame, null for a grain without a predecessor), neighbors
        int32.
    boundaries : polars.DataFrame
        One row for each pair of touching grains of each frame: frame int64,
        time float64 (ps), grain_1 int64 < grain_2 int64, angle float64
        (disorientation in degrees), axis_1 axis_2 axis_3 float64 (its axis in
        the axes of the crystal), area float64 (Å²). Angle and axis are null for
        grains of different structures.
    events : polars.DataFrame
        frame int64, time float64 (ps), kind str (appeared, vanished, merged or
        split), grain int64, other int64 (the grain that gave or took most of
        its atoms, -1 for none), atoms int64.
    frames : polars.DataFrame
        frame int64, time float64 (ps), grains int64, crystalline float64 (the
        fraction of atoms that polyhedral template matching recognizes),
        threshold float64 (the threshold of the segmentation of the frame).
    threshold : float64
        The threshold of the segmentation of the first frame.
    atom_grains : numpy.ndarray or None
        (T, N) int32 number of the grain of each atom in each frame, the atoms
        in the order of the first frame, -1 for none; with ``atom_grains=True``.
    """

    grains: pl.DataFrame
    boundaries: pl.DataFrame
    events: pl.DataFrame
    frames: pl.DataFrame
    threshold: float
    atom_grains: np.ndarray | None = None


class GrainTracking:
    """The grains of a polycrystal followed through a trajectory: each frame is
    segmented into grains, and a grain keeps its number as long as it keeps at
    least half of the atoms of the smaller of its two states and its
    orientation.

    Parameters
    ----------
    segmentation : GrainSegmentation, optional
        How the grains of each frame are found, with ``adopt_orphans=True``.
        Default ``GrainSegmentation()``. Without a ``threshold``, each frame
        takes the one chosen for it, but never less than that of the first
        frame.
    max_rotation : float64, optional
        A grain whose orientation changes by more than this angle in degrees
        from one frame to the next is another grain; above 0 and below 30.
        Default 10.
    min_frames : int64, optional
        A grain that appears after the first frame and lasts fewer frames is
        not reported: its atoms go back to the grain that held most of them. A
        grain gone for at most ``min_frames - 2`` frames takes its number
        again. Default 3; 1 reports every grain.
    boundary_smoothing : float64, optional
        The radius in Å over which the normal of a boundary is averaged for its
        area. Default 6.
    atom_grains : bool, optional
        Also keep the grain of every atom in every frame. Default False.
    """

    def __init__(
        self,
        segmentation: GrainSegmentation | None = None,
        *,
        max_rotation: float = 10.0,
        min_frames: int = 3,
        boundary_smoothing: float = 6.0,
        atom_grains: bool = False,
    ):
        if segmentation is None:
            segmentation = GrainSegmentation()
        if not isinstance(segmentation, GrainSegmentation):
            raise InvalidParameter(
                f"segmentation must be a GrainSegmentation, not {segmentation!r}"
            )
        if not segmentation.adopt_orphans:
            raise InvalidParameter(
                "tracking needs every atom in a grain: adopt_orphans=True"
            )
        if not 0 < max_rotation < 30:
            raise InvalidParameter(
                f"max_rotation must be above 0 and below 30, got {max_rotation!r}"
            )
        if (
            isinstance(min_frames, bool)
            or int(min_frames) != min_frames
            or min_frames < 1
        ):
            raise InvalidParameter(
                f"min_frames must be a positive integer, got {min_frames!r}"
            )
        if not 0 < boundary_smoothing < np.inf:
            raise InvalidParameter(
                f"boundary_smoothing must be positive, got {boundary_smoothing!r}"
            )
        self.segmentation = segmentation
        self.max_rotation = float(max_rotation)
        self.min_frames = int(min_frames)
        self.boundary_smoothing = float(boundary_smoothing)
        self.atom_grains = bool(atom_grains)

    def compute(
        self, frames: Iterable[System], *, progress: Any = None, cancel: Any = None
    ) -> GrainTrackingResult:
        """The grains of the frames of one run.

        Parameters
        ----------
        frames : iterable of System
            The frames in the order of time, read once: a ``Trajectory``, a list
            or ``MolecularDynamics.iterate``. The atoms are matched by their
            ``id`` column, or by their order without one. The time of a frame is
            ``info["time"]`` in ps, if it has one.

        Returns
        -------
        GrainTrackingResult
            The grains, their boundaries and what happened to them.

        Raises
        ------
        InvalidParameter
            For no frames, frames with another number of atoms or other ids, and
            what the segmentation raises.
        """
        run = _Run(self, progress, cancel)
        total = len(frames) if isinstance(frames, Sized) else 0
        for t, frame in enumerate(frames):
            run.add(t, frame)
            if progress is not None:
                progress(t + 1, total)
        return run.finish()

    def __repr__(self) -> str:
        return (
            f"GrainTracking({self.segmentation!r}, max_rotation={self.max_rotation}, "
            f"min_frames={self.min_frames}, "
            f"boundary_smoothing={self.boundary_smoothing}, "
            f"atom_grains={self.atom_grains})"
        )


class _Run:
    """One pass over the frames: each is matched to the frames before it as it
    comes, and reported once the frames after it show which of its grains last."""

    def __init__(self, tracking: GrainTracking, progress: Any, cancel: Any):
        self.__tracking = tracking
        self.__cancel = cancel
        self.__token = _native_token(cancel)
        self.__matching = _Matching()
        # the atoms of the first frame by id, and the segmentation of every frame
        self.__by_id: np.ndarray | None = None
        self.__segmentation = tracking.segmentation
        self.__ptm: PolyhedralTemplateMatching | None = None
        self.__threshold = 0.0  # of the first frame
        self.__thresholds: list[float] = []  # of each frame read
        self.__tracks: list[_Track] = []
        self.__held: dict[int, _Frame] = {}
        self.__lag = 2 * (tracking.min_frames - 1)
        self.__count = 0  # frames read
        self.__reported = 0
        # the track of each number, in the order in which they are given
        self.__of_number: list[int] = []
        # the last frame reported: its labels in numbers, and of each number
        # its atoms and its orientation
        self.__previous: (
            tuple[np.ndarray, dict[int, int], dict[int, np.ndarray]] | None
        ) = None
        self.__rows: dict[str, list[tuple]] = {
            "grains": [],
            "boundaries": [],
            "events": [],
            "frames": [],
        }
        self.__atoms: list[np.ndarray] = []

    def __check(self) -> None:
        if self.__token is not None and self.__token.cancelled:
            raise Cancelled("the grain tracking was cancelled")

    def __ordered(self, t: int, frame: System) -> System:
        """The frame with its atoms by id, so that the segmentation, which
        depends on the order of the atoms, does not depend on that of a file."""
        match = self.__matching(frame)
        if t == 0:
            if len(frame) == 0:
                raise InvalidParameter("the frames have no atoms")
            if "id" in frame.table.columns:
                self.__by_id = np.argsort(frame.table["id"].to_numpy(), kind="stable")
        if self.__by_id is None:
            return frame
        order = self.__by_id if match is None else match[self.__by_id]
        return System(table=frame.table[order], box=frame.box)

    def __segment(self, system: System) -> tuple[Any, np.ndarray, float]:
        segmentation = self.__segmentation
        if self.__ptm is None:
            self.__ptm = PolyhedralTemplateMatching(
                segmentation.structures,
                rmsd_cutoff=segmentation.rmsd_cutoff,
                template_neighbors=True,
            )
        ptm = self.__ptm.compute(system, cancel=self.__cancel)
        found = segmentation.compute(system, ptm=ptm, cancel=self.__cancel)
        if segmentation.threshold is None:
            # The threshold chosen from the merges rises as grains grow, so one
            # of an early frame cuts a grown crystal apart; that of a single
            # frame may be low and does the same. Take the larger of the two.
            if self.__count == 0:
                self.__threshold = found.threshold
            elif found.threshold < self.__threshold:
                found = GrainSegmentation(
                    self.__threshold,
                    method=segmentation.method,
                    min_grain_size=segmentation.min_grain_size,
                    stacking_faults=segmentation.stacking_faults,
                    adopt_orphans=segmentation.adopt_orphans,
                    structures=segmentation.structures,
                    rmsd_cutoff=segmentation.rmsd_cutoff,
                ).compute(system, ptm=ptm, cancel=self.__cancel)
        elif self.__count == 0:
            self.__threshold = found.threshold
        self.__thresholds.append(found.threshold)
        # the structure of most atoms of each grain: that of GrainResult is of
        # one atom, which may lie on a stacking fault
        kinds = np.asarray(ptm.structure, dtype=np.int64)
        inside = (found.grain >= 0) & (kinds > 0)
        names = len(PolyhedralTemplateMatching.NAMES)
        counts = np.bincount(
            found.grain[inside] * names + kinds[inside],
            minlength=found.count * names,
        ).reshape(found.count, names)
        return found, counts.argmax(axis=1), float(np.mean(kinds > 0))

    def add(self, t: int, frame: System) -> None:
        self.__check()
        try:
            system = self.__ordered(t, frame)
            found, structure, crystalline = self.__segment(system)
            record = self.__match(t, system, found, structure, crystalline)
        except Cancelled:
            raise
        except MdapyError as error:
            raise InvalidParameter(f"frame {t}: {error}") from None
        time = frame.info.get("time")
        record.time = None if time is None else float(time)
        self.__held[t] = record
        self.__count += 1
        while self.__count - self.__reported > self.__lag:
            self.__report()

    def __links(
        self,
        sources: list[tuple[int, np.ndarray]],
        found: Any,
        structure: np.ndarray,
        free: set[int],
    ) -> list[tuple[int, int, float, np.ndarray]]:
        """The tracks that continue in grains of a frame without a track.

        sources are (frame, tracks of that frame that may continue); returns
        (grain, track, share, orientation) of the links taken, greedily by the
        atoms shared, one to one.
        """
        sizes = np.asarray(found.sizes)
        candidates = []
        for s, tracks in sources:
            before = self.__held[s]
            local = {track: k for k, track in enumerate(tracks.tolist())}
            lookup = np.full(len(self.__tracks), -1)
            lookup[tracks] = np.arange(len(tracks))
            old = np.where(before.label >= 0, lookup[before.label], -1)
            table = _overlaps(old, found.grain, (len(local), len(sizes)))
            held = np.array([before.tracks[k][0] for k in tracks.tolist()])
            smaller = np.minimum.outer(held, sizes)
            for a, b in zip(*np.nonzero(table >= _SHARE * smaller)):
                if b not in free or table[a, b] == 0:
                    continue
                number = int(tracks[a])
                track = self.__tracks[number]
                if track.structure != structure[b]:
                    continue
                turned, angle = _nearest_equivalent(
                    found.orientation[b], track.orientation, track.structure
                )
                if angle > self.__tracking.max_rotation:
                    continue
                first = int(np.argmax(found.grain == b))
                key = (-int(table[a, b]), angle, number, first)
                share = float(table[a, b] / smaller[a, b])
                candidates.append((key, int(b), number, share, turned))
        taken: list[tuple[int, int, float, np.ndarray]] = []
        used: set[int] = set()
        for _, b, number, share, turned in sorted(candidates, key=lambda c: c[0]):
            if b in free and number not in used:
                free.discard(b)
                used.add(number)
                taken.append((b, number, share, turned))
        return taken

    def __match(
        self,
        t: int,
        system: System,
        found: Any,
        structure: np.ndarray,
        crystalline: float,
    ) -> _Frame:
        free = set(range(found.count))
        links = []
        if t > 0:
            last = np.array(sorted(self.__held[t - 1].tracks), dtype=np.int64)
            if len(last):
                links = self.__links([(t - 1, last)], found, structure, free)
            # grains gone for a short while may come back
            gone = []
            for s in range(max(0, t - self.__tracking.min_frames + 1), t - 1):
                back = [k for k in self.__held[s].tracks if self.__tracks[k].last == s]
                if back:
                    gone.append((s, np.array(sorted(back), dtype=np.int64)))
            if gone and free:
                links += self.__links(gone, found, structure, free)
        track_of = np.full(found.count, -1)
        share_of = np.full(found.count, np.nan)
        orientation: list[np.ndarray] = [np.empty(0)] * found.count
        for b, number, share, turned in links:
            track_of[b], share_of[b], orientation[b] = number, share, turned
        for b in sorted(free):
            track_of[b] = len(self.__tracks)
            orientation[b] = np.array(found.orientation[b], dtype=float)
            self.__tracks.append(
                _Track(t, int(structure[b]), orientation[b], orientation[b])
            )
        tracks = {}
        for b, number in enumerate(track_of.tolist()):
            track = self.__tracks[number]
            track.orientation = orientation[b]
            track.last = t
            track.frames += 1
            tracks[number] = (
                int(found.sizes[b]),
                np.asarray(found.center[b]),
                orientation[b],
                float(share_of[b]),
            )
        label = (
            np.where(found.grain >= 0, track_of[np.maximum(found.grain, 0)], -1).astype(
                np.int64
            )
            if found.count
            else np.full(len(system), -1)
        )
        empty = np.empty(0, np.int32), np.empty(0, np.int32)
        faces = (*empty, np.empty((0, 3)), np.empty((0, 3)))
        if found.count > 1:
            faces = _boundary_faces(system, label, self.__token, self.__cancel)
        return _Frame(None, crystalline, label, tracks, faces, system.box)

    def __short(self, number: int) -> bool:
        """Whether a track is flicker: born after the first frame, gone, and
        seen in fewer than min_frames frames."""
        track = self.__tracks[number]
        return (
            track.born > 0
            and track.frames < self.__tracking.min_frames
            and track.last < self.__count - 1
        )

    def __absorb(self, record: _Frame) -> tuple[np.ndarray, dict[int, list]]:
        """The labels of a frame and its grains without those that flicker."""
        label = record.label
        tracks = {k: list(v) for k, v in record.tracks.items()}
        short = [k for k in tracks if self.__short(k)]
        if not short:
            return label, tracks
        label = label.copy()
        previous = self.__previous[0]
        number_of = {
            self.__tracks[k].number: k
            for k in tracks
            if k not in short and self.__tracks[k].number >= 0
        }
        for k in short:
            atoms = np.flatnonzero(label == k)
            held = previous[atoms]
            held = held[np.isin(held, list(number_of))]
            size, center, _, _ = tracks.pop(k)
            if len(held) == 0:
                label[atoms] = -1
                continue
            to = number_of[int(np.bincount(held).argmax())]
            label[atoms] = to
            grown = tracks[to]
            step = record.box.minimum_image(center - grown[1]).reshape(3)
            grown[1] = grown[1] + step * size / (grown[0] + size)
            grown[0] += size
        return label, tracks

    def __report(self) -> None:
        t = self.__reported
        record = self.__held[t]
        label, tracks = self.__absorb(record)
        # new numbers in the order of size, equal sizes in that of their atoms
        first = {k: int(np.argmax(label == k)) for k in tracks}
        fresh = set()  # numbers of grains reported for the first time
        for k in sorted(tracks, key=lambda k: (-tracks[k][0], first[k])):
            if self.__tracks[k].number < 0:
                self.__tracks[k].number = len(self.__of_number)
                fresh.add(len(self.__of_number))
                self.__of_number.append(k)
        lookup = np.full(len(self.__tracks) + 1, -1)
        for k in tracks:
            lookup[k] = self.__tracks[k].number
        numbers = lookup[label]  # -1 of label takes the last entry, -1
        time = record.time
        pairs = self.__boundaries(t, record, numbers, tracks)
        for k in sorted(tracks, key=lambda k: self.__tracks[k].number):
            track = self.__tracks[k]
            size, center, q, share = tracks[k]
            turn = _quaternion_product(q, _conjugate(track.first))
            turn = turn * (1.0 if turn[3] >= 0 else -1.0)
            length = float(np.linalg.norm(turn[:3]))
            angle = float(np.degrees(2 * np.arctan2(length, turn[3])))
            axis = turn[:3] / length if length > 1e-9 else np.zeros(3)
            if int(track.structure) not in _SYMMETRY:
                angle, axis = None, (None, None, None)
            self.__rows["grains"].append(
                (
                    t,
                    time,
                    track.number,
                    size,
                    PolyhedralTemplateMatching.NAMES[track.structure],
                    *center.tolist(),
                    *np.asarray(q).tolist(),
                    angle,
                    *(None if v is None else float(v) for v in axis),
                    None if np.isnan(share) else share,
                    pairs.get(track.number, 0),
                )
            )
        sizes = {self.__tracks[k].number: tracks[k][0] for k in tracks}
        orientations = {self.__tracks[k].number: tracks[k][2] for k in tracks}
        self.__events(t, time, numbers, sizes, orientations, fresh)
        self.__rows["frames"].append(
            (t, time, len(tracks), record.crystalline, self.__thresholds[t])
        )
        if self.__tracking.atom_grains:
            kept = numbers.astype(np.int32)
            if self.__by_id is not None:
                kept = np.empty_like(kept)
                kept[self.__by_id] = numbers
            self.__atoms.append(kept)
        self.__previous = (numbers, sizes, orientations)
        self.__reported += 1
        # no later frame looks further back than this
        self.__held.pop(t - self.__tracking.min_frames, None)

    def __boundaries(
        self, t: int, record: _Frame, numbers: np.ndarray, tracks: dict
    ) -> dict[int, int]:
        """Adds the rows of the pairs of touching grains of a frame; returns the
        number of neighbors of each grain."""
        i, j, midpoints, vectors = record.faces
        a, b = numbers[i], numbers[j]
        cross = (a != b) & (a >= 0) & (b >= 0)
        if not cross.any():
            return {}
        a, b, midpoints, vectors = a[cross], b[cross], midpoints[cross], vectors[cross]
        vectors = np.where((a > b)[:, None], -vectors, vectors)
        width = len(self.__of_number)
        codes, pair = np.unique(
            np.minimum(a, b) * width + np.maximum(a, b), return_inverse=True
        )
        box = record.box
        areas = _native.grain_boundary_areas(
            np.ascontiguousarray(midpoints),
            np.ascontiguousarray(vectors),
            np.ascontiguousarray(pair, dtype=np.int64),
            np.ascontiguousarray(box.matrix),
            np.ascontiguousarray(box.origin),
            np.ascontiguousarray(box.pbc),
            self.__tracking.boundary_smoothing,
            None,
            self.__token,
        )
        areas = np.bincount(pair, areas, len(codes))
        first, second = codes // width, codes % width
        orientations = np.zeros((width, 4))
        structures = np.zeros(width, dtype=int)
        for k, values in tracks.items():
            orientations[self.__tracks[k].number] = values[2]
            structures[self.__tracks[k].number] = self.__tracks[k].structure
        angle = np.full(len(codes), np.nan)
        axis = np.full((len(codes), 3), np.nan)
        for structure in np.unique(structures[first]):
            same = (structures[first] == structure) & (structures[second] == structure)
            angle[same], axis[same] = _disorientations(
                orientations[first[same]], orientations[second[same]], structure
            )
        for g, h, turn, about, area in zip(
            first.tolist(), second.tolist(), angle, axis, areas.tolist()
        ):
            values = [None if np.isnan(v) else float(v) for v in (turn, *about)]
            self.__rows["boundaries"].append((t, record.time, g, h, *values, area))
        counts = np.bincount(np.concatenate([first, second]), minlength=width)
        return dict(enumerate(counts.tolist()))

    def __events(
        self,
        t: int,
        time: float | None,
        numbers: np.ndarray,
        sizes: dict[int, int],
        orientations: dict[int, np.ndarray],
        fresh: set[int],
    ) -> None:
        """Adds what happened between the last frame reported and this one."""
        if self.__previous is None:
            return
        before, held, turned = self.__previous
        old, new = sorted(held), sorted(sizes)
        lookup = np.full((2, len(self.__of_number) + 1), -1)
        lookup[0][old] = np.arange(len(old))
        lookup[1][new] = np.arange(len(new))
        table = _overlaps(lookup[0][before], lookup[1][numbers], (len(old), len(new)))
        staying = set(held) & set(sizes)

        def linked(a: int, b: int) -> bool:
            first, second = (self.__tracks[self.__of_number[g]] for g in (a, b))
            if table[old.index(a), new.index(b)] < max(
                _SHARE * min(held[a], sizes[b]), 1
            ):
                return False
            if first.structure != second.structure:
                return False
            _, angle = _nearest_equivalent(orientations[b], turned[a], second.structure)
            return angle <= self.__tracking.max_rotation

        def add(kind: str, number: int, other: int, atoms: int) -> None:
            self.__rows["events"].append((t, time, kind, number, other, atoms))

        # a number given before is a grain that comes back, not a new one
        for b in sorted(fresh):
            shared = table[:, new.index(b)]
            parents = [a for a in old if a in staying and linked(a, b)]
            if parents:
                add(
                    "split",
                    b,
                    max(parents, key=lambda a: shared[old.index(a)]),
                    sizes[b],
                )
            else:
                other = old[int(shared.argmax())] if shared.any() else -1
                add("appeared", b, other, sizes[b])
        for a in old:
            # a grain seen in a later frame is only gone for a while
            if a in sizes or self.__tracks[self.__of_number[a]].last > t:
                continue
            shared = table[old.index(a)]
            heirs = [b for b in new if b in staying and linked(a, b)]
            if heirs:
                add(
                    "merged", a, max(heirs, key=lambda b: shared[new.index(b)]), held[a]
                )
            else:
                other = new[int(shared.argmax())] if shared.any() else -1
                add("vanished", a, other, held[a])

    def finish(self) -> GrainTrackingResult:
        if self.__count == 0:
            raise InvalidParameter("there are no frames")
        while self.__reported < self.__count:
            self.__report()
        float64, int64 = pl.Float64, pl.Int64
        head = {"frame": int64, "time": float64}
        schemas = {
            "grains": head
            | {"grain": int64, "atoms": int64, "structure": pl.String}
            | dict.fromkeys(("x", "y", "z", "qx", "qy", "qz", "qw"), float64)
            | dict.fromkeys(("rotation", "axis_x", "axis_y", "axis_z"), float64)
            | {"overlap": float64, "neighbors": pl.Int32},
            "boundaries": head
            | {"grain_1": int64, "grain_2": int64}
            | dict.fromkeys(("angle", "axis_1", "axis_2", "axis_3", "area"), float64),
            "events": head
            | {"kind": pl.String, "grain": int64, "other": int64, "atoms": int64},
            "frames": head
            | {"grains": int64, "crystalline": float64, "threshold": float64},
        }
        tables = {
            name: pl.DataFrame(self.__rows[name], schema=schema, orient="row")
            for name, schema in schemas.items()
        }
        overlap = tables["grains"]["overlap"].drop_nulls()
        if len(overlap) and overlap.median() < _LOW_OVERLAP:
            warnings.warn(
                f"a grain keeps {overlap.median():.2f} of its atoms from one frame to "
                "the next (median): the frames may be too far apart to follow the "
                "grains",
                stacklevel=3,
            )
        atoms = np.array(self.__atoms) if self.__tracking.atom_grains else None
        return GrainTrackingResult(
            **tables, threshold=self.__threshold, atom_grains=atoms
        )
