# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Neighbor lists: pairs of atoms within a cutoff, the nearest neighbors of
each atom, or the atoms that share a Voronoi face, including periodic
images."""

import math
import threading
from typing import Any

import numpy as np

from mdapy._core import analysis as _analysis
from mdapy._core import calculators as _calculators
from mdapy._core import core as _core
from mdapy._core import neighbor as _native
from mdapy.core.indices import index_dtype
from mdapy.core.system import System
from mdapy.core.threads import _native_token, get_num_threads
from mdapy.errors import InvalidParameter


def _run(kernel: Any, *args: Any) -> Any:
    """Calls a compiled kernel, its overflow errors as InvalidParameter."""
    try:
        return kernel(*args)
    except OverflowError as error:
        raise InvalidParameter(str(error)) from None


def _voronoi_thresholds(
    face_threshold: float, relative_face_threshold: float, edge_threshold: float
) -> tuple[float, float, float]:
    """The thresholds of the faces of Voronoi cells that count, checked."""
    if not face_threshold >= 0.0:
        raise InvalidParameter(
            f"face_threshold must not be negative, not {face_threshold!r}"
        )
    if not 0.0 <= relative_face_threshold < 1.0:
        raise InvalidParameter(
            "relative_face_threshold must be from 0 to below 1, "
            f"not {relative_face_threshold!r}"
        )
    if not edge_threshold >= 0.0:
        raise InvalidParameter(
            f"edge_threshold must not be negative, not {edge_threshold!r}"
        )
    return float(face_threshold), float(relative_face_threshold), float(edge_threshold)


def _nearer(
    x: np.ndarray,
    matrix: np.ndarray,
    origin: np.ndarray,
    built: tuple[np.ndarray, np.ndarray, np.ndarray],
    reach: float,
) -> float:
    """How much closer than reach, in Å, an atom and an image of another that
    were farther apart can have come since a list of the pairs within reach
    was built: built, the positions, the matrix and the origin of the box
    then, x, matrix and origin those now. The images are counted from the
    same places, so that an atom wrapped since has moved by a box vector.

    With m the matrix that takes the old box to the new one, and u how far an
    atom is at most from where the box took it, two of them d apart then are
    d m and at most 2 u from it apart now, and |d m| >= |d| (1 - |m - 1|): a
    pair beyond reach comes closer than cutoff only if
    2 u + reach |m - 1| >= reach - cutoff. Neighbors::stale of the GPU
    (src/cuda/neighbors.cu) has the same rule."""
    before, old, old_origin = built
    x = np.ascontiguousarray(x, dtype=np.float64)
    before = np.ascontiguousarray(before, dtype=np.float64)
    if np.array_equal(matrix, old) and np.array_equal(origin, old_origin):
        return 2.0 * math.sqrt(_core.largest_step(x, before))
    m = np.linalg.inv(old) @ matrix
    moved = math.sqrt(
        _core.largest_step(x, before, m, tuple(origin), tuple(old_origin))
    )
    return 2.0 * moved + reach * float(np.linalg.norm(m - np.eye(3)))


class NeighborList:
    """Pairs of atoms within a cutoff, the nearest neighbors of each atom, or
    the atoms that share a Voronoi face, including periodic images.

    Build one with ``build``. Pairs are grouped by the first atom: the
    pairs of atom ``i`` are ``offsets[i]:offsets[i + 1]``. The vector from
    atom ``i`` to the image of atom ``j`` is
    ``x[j] - x[i] + shifts @ box.matrix``.

    Attributes
    ----------
    system : System
        The system the list was built for.
    cutoff : float64
        Every pair is closer than it, in Å.
    num_neighbors : int32 or None
        The number of pairs of each atom in a list of nearest neighbors,
        None otherwise.
    voronoi : bool
        Whether the pairs are the atoms that share a Voronoi face.
    offsets : numpy.ndarray
        (N + 1,) int64.
    j : numpy.ndarray
        (P,) ``mdapy.index_dtype``, the second atom of each pair.
    shifts : numpy.ndarray
        (P, 3) int8 periodic image of the second atom.
    distances : numpy.ndarray
        (P,) float64 distances in Å.
    areas : numpy.ndarray or None
        (P,) float64 area in Å² of the Voronoi face of each pair in a list of
        Voronoi neighbors, None otherwise.
    """

    def __init__(
        self,
        system: System,
        cutoff: float,
        offsets: np.ndarray | None,
        j: np.ndarray | None,
        shifts: np.ndarray | None,
        distances: np.ndarray | None,
        num_neighbors: int | None = None,
        areas: np.ndarray | None = None,
    ):
        self.system = system
        self.cutoff = float(cutoff)
        self.num_neighbors = num_neighbors
        self.voronoi = areas is not None
        self.areas = areas
        if offsets is not None:  # else a list of _halved (__getattr__)
            self.offsets, self.j, self.shifts = offsets, j, shifts
        self.__distances: np.ndarray | None = distances
        self.__shares = False  # whether another list has the same arrays
        # whether a row may hold an atom twice, or the atom itself: in the box
        # of the search, whatever the box of a list that reuses its pairs
        thick = system.box.thickness[system.box.pbc]
        self.__thin = bool((thick <= 2.0 * self.cutoff).any())
        for array in (offsets, j, shifts, distances, areas):
            if array is not None:
                array.flags.writeable = False
        # the first _sorted pairs of each atom are its nearest, nearest first
        self._sorted = 0 if num_neighbors is None else num_neighbors
        self.__lock = threading.RLock()
        # what is found from the pairs alone, in their order, shared by the
        # lists that reuse them as they are
        self.__derived: dict[str, Any] = {}

    @classmethod
    def build(
        cls,
        system: System,
        cutoff: float | None = None,
        *,
        num_neighbors: int | None = None,
        voronoi: bool = False,
        face_threshold: float = 0.0,
        relative_face_threshold: float = 0.0,
        edge_threshold: float = 0.0,
        progress: Any = None,
        cancel: Any = None,
    ) -> "NeighborList":
        """All pairs of atoms closer than a cutoff, the nearest neighbors of
        each atom, or the atoms that share a Voronoi face.

        Parameters
        ----------
        system : System
            The atoms and the box. Any box works; a box thinner than the
            cutoff gives several images of the same neighbor, and images of
            the atom itself.
        cutoff : float64, optional
            Cutoff radius in Å, positive.
        num_neighbors : int32, optional
            Number of nearest neighbors of each atom, positive.
        voronoi : bool, optional
            The neighbors of an atom are the atoms across the faces of its
            Voronoi cell that count. Give one of cutoff, num_neighbors and
            voronoi.
        face_threshold, relative_face_threshold, edge_threshold : float64, optional
            With voronoi, the faces that count, as in
            ``mdapy.analysis.VoronoiAnalysis``. Default 0.
        progress : callable, optional
            Called as ``progress(done, total)`` while the list is built.
        cancel : CancelToken, optional
            Stops the search.

        Returns
        -------
        NeighborList
            With a cutoff, every pair closer than it, grouped by the first
            atom. With num_neighbors, that many pairs per atom, nearest first
            (ties by the second atom, then the image). With voronoi, a pair
            for each face that counts of the cell of the first atom, with its
            area; the walls of the box are left out. Lists of nearest and of
            Voronoi neighbors have as cutoff the largest distance, slightly
            enlarged.

        Raises
        ------
        InvalidParameter
            For an invalid cutoff, num_neighbors or threshold, when a system
            without periodic directions has num_neighbors atoms or fewer,
            when a periodic image is more than 127 boxes away, or, with
            voronoi, for two atoms at the same position.
        """
        modes = (cutoff is not None) + (num_neighbors is not None) + bool(voronoi)
        if modes != 1:
            raise InvalidParameter("give one of cutoff, num_neighbors and voronoi")
        thresholds = (face_threshold, relative_face_threshold, edge_threshold)
        if voronoi:
            return cls.__voronoi(
                system, _voronoi_thresholds(*thresholds), progress, cancel
            )
        if any(thresholds):
            raise InvalidParameter("the face and edge thresholds need voronoi")
        box = system.box
        arrays = (
            np.ascontiguousarray(system["positions"]),
            np.ascontiguousarray(box.matrix),
            np.ascontiguousarray(box.origin),
            np.ascontiguousarray(box.pbc),
        )
        if num_neighbors is None:
            if not cutoff > 0 or not math.isfinite(cutoff):
                raise InvalidParameter(
                    f"cutoff must be a positive number, not {cutoff!r}"
                )
            offsets, j, shifts, distances = _run(
                _native.build,
                *arrays,
                float(cutoff),
                progress,
                _native_token(cancel),
            )
            return cls(system, cutoff, offsets, j, shifts, distances)

        if (
            isinstance(num_neighbors, bool)
            or not isinstance(num_neighbors, int | np.integer)
            or num_neighbors < 1
        ):
            raise InvalidParameter(
                f"num_neighbors must be a positive integer, not {num_neighbors!r}"
            )
        k, n = int(num_neighbors), len(system)
        if n > 0 and not box.pbc.any() and n - 1 < k:
            raise InvalidParameter(
                f"num_neighbors is {k}, but the system has only {n} atoms "
                "and no periodic images"
            )
        offsets, j, shifts, distances = _run(
            _native.nearest, *arrays, k, progress, _native_token(cancel)
        )
        reach = float(np.nextafter(_native.largest(distances), np.inf)) if n else 0.0
        return cls(system, reach, offsets, j, shifts, distances, num_neighbors=k)

    @classmethod
    def __voronoi(
        cls,
        system: System,
        thresholds: tuple[float, float, float],
        progress: Any,
        cancel: Any,
    ) -> "NeighborList":
        """The atoms across the faces that count of the Voronoi cells."""
        box = system.box
        positions = np.ascontiguousarray(system["positions"])
        try:
            _, _, _, (offsets, j, shifts, areas, _), _ = _analysis.voronoi(
                positions,
                np.ascontiguousarray(box.matrix),
                np.ascontiguousarray(box.origin),
                np.ascontiguousarray(box.pbc),
                *thresholds,
                True,
                False,
                progress,
                _native_token(cancel),
            )
        except (ValueError, OverflowError) as error:
            raise InvalidParameter(str(error)) from None
        shifts = shifts.reshape(-1, 3)
        if not box.pbc.all():  # only then a face can be a wall
            atoms = j >= 0
            kept = np.concatenate([[0], np.cumsum(atoms)])
            offsets = kept[offsets].astype(np.int64)
            j, shifts, areas = j[atoms], shifts[atoms], areas[atoms]
        distances = _native.pair_distances(
            positions, offsets, j, shifts, np.ascontiguousarray(box.matrix)
        )
        reach = (
            float(np.nextafter(_native.largest(distances), np.inf)) if len(j) else 0.0
        )
        return cls(system, reach, offsets, j, shifts, distances, areas=areas)

    @classmethod
    def _halved(cls, system: System, cutoff: float) -> "NeighborList":
        """build(system, cutoff) for a calculator that takes the pairs of
        _summed. On one thread those are searched alone, each pair once, and
        all of them only when something else asks for them."""
        thin = system.box.thickness[system.box.pbc] <= 2.0 * cutoff
        if get_num_threads() != 1 or thin.any():
            return cls.build(system, cutoff)
        halves = _calculators.build_once(
            np.ascontiguousarray(system["positions"]),
            np.ascontiguousarray(system.box.matrix),
            np.ascontiguousarray(system.box.origin),
            np.ascontiguousarray(system.box.pbc),
            float(cutoff),
            len(system),
            np.arange(len(system), dtype=np.int64),
            False,
        )
        out = cls(system, cutoff, None, None, None, None)
        # the pairs belong to these places, whatever list reuses them
        out.__derived.update(half=halves[:3], search=(system, cutoff))
        return out

    def __getattr__(self, name: str) -> Any:
        # all the pairs of a list of _halved, searched when they are first
        # asked for, once for the lists that reuse them
        if name not in ("offsets", "j", "shifts"):
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            )
        whole = self.__derived.get("whole")
        if whole is None:
            full = NeighborList.build(*self.__derived["search"])
            whole = self.__derived["whole"] = (full.offsets, full.j, full.shifts)
        self.offsets, self.j, self.shifts = whole
        return getattr(self, name)

    def fits(self, system: System) -> bool:
        """Whether the list holds the pairs of a system: the one it was built
        for, or any with the same positions in the same box, whatever its
        other columns.

        Parameters
        ----------
        system : System
            The system.

        Returns
        -------
        bool
            True when the list serves the system.
        """
        own = self.system
        if system is own:
            return True
        if len(system) != len(own) or system.box != own.box:
            return False
        mine, theirs = own["positions"], system["positions"]
        same = mine.ctypes.data == theirs.ctypes.data and mine.strides == theirs.strides
        return same or bool(np.array_equal(mine, theirs))

    @property
    def distances(self) -> np.ndarray:
        # of a list that reuses the pairs of another, found when asked for
        if self.__distances is None:
            with self._reading():
                distances = _native.pair_distances(
                    np.ascontiguousarray(self.system["positions"]),
                    self.offsets,
                    self.j,
                    self.shifts,
                    np.ascontiguousarray(self.system.box.matrix),
                )
            distances.flags.writeable = False
            self.__distances = distances
        return self.__distances

    @property
    def counts(self) -> np.ndarray:
        """(N,) int64 number of pairs of each atom."""
        return np.diff(self.offsets)

    @property
    def i(self) -> np.ndarray:
        """(P,) ``mdapy.index_dtype`` first atom of each pair, made from
        the offsets on each access, not kept."""
        return np.repeat(np.arange(len(self.counts), dtype=index_dtype), self.counts)

    @property
    def vectors(self) -> np.ndarray:
        """(P, 3) float64 vectors from the first atom to the second, in Å,
        computed from the positions and the shifts on each access, not
        kept."""
        with self._reading():
            return _native.pair_vectors(
                np.ascontiguousarray(self.system["positions"]),
                self.offsets,
                self.j,
                self.shifts,
                np.ascontiguousarray(self.system.box.matrix),
            )

    def __len__(self) -> int:
        return len(self.j)

    def _cut(
        self, cutoff: float, limits: np.ndarray, types: np.ndarray | None = None
    ) -> "NeighborList":
        """The pairs closer than their limit, in their order: limits[0, 0]
        for every pair, or limits[types[i], types[j]] with types."""
        offsets, j, shifts, distances = _native.within(
            self.offsets,
            self.j,
            np.ascontiguousarray(self.shifts),
            self.distances,
            None if types is None else np.ascontiguousarray(types, dtype=np.int32),
            np.ascontiguousarray(limits, dtype=np.float64),
        )
        return NeighborList(self.system, cutoff, offsets, j, shifts, distances)

    def within(self, cutoff: float) -> "NeighborList":
        """The pairs closer than a smaller cutoff, without a new search.

        Parameters
        ----------
        cutoff : float64
            Cutoff radius in Å, positive and at most the cutoff of this list.
            For a list of nearest neighbors, also at most the distance to the
            last neighbor of every atom: beyond it, pairs are missing.

        Returns
        -------
        NeighborList
            The pairs closer than cutoff, in their order; a list built with
            a cutoff gives itself for its own cutoff.

        Raises
        ------
        InvalidParameter
            For a cutoff out of these bounds, and for a list of Voronoi
            neighbors.
        """
        if self.voronoi:
            raise InvalidParameter("a list of Voronoi neighbors has no pairs to cut")
        if not 0 < cutoff <= self.cutoff:
            raise InvalidParameter(
                f"cutoff must be positive and at most {self.cutoff}, not {cutoff!r}"
            )
        if self.num_neighbors is not None:
            # an atom may have more neighbors just beyond its last one
            whole = float(self.distances[self.offsets[1:] - 1].min(initial=np.inf))
            if cutoff > whole:
                raise InvalidParameter(
                    f"a list of {self.num_neighbors} nearest neighbors holds every "
                    f"pair only up to {whole} Å, the smallest distance of an atom to "
                    f"its last neighbor, not up to {cutoff!r}; build the list with a "
                    "cutoff"
                )
        if cutoff == self.cutoff:
            return self  # every pair is closer already
        return self._cut(cutoff, np.array([[cutoff]]))

    def __order(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        # the first k pairs of each atom (all when k < 0) in the order of a
        # search of nearest neighbors, and their offsets
        return _native.order_by_distance(
            np.ascontiguousarray(self.system["positions"]),
            self.offsets,
            self.j,
            self.shifts,
            np.ascontiguousarray(self.system.box.matrix),
            k,
        )

    def _reading(self) -> threading.RLock:
        """The lock to hold while a kernel reads the pairs: sorting moves
        them, so one kernel at a time uses the list."""
        return self.__lock

    def _put_nearest_first(self, k: int) -> None:
        """Puts the k nearest pairs of each atom first, nearest first with
        ties by atom and image, in place: the pairs of each atom keep their
        set and change their order, with their shifts and distances."""
        with self.__lock:
            if self._sorted >= k:
                return
            arrays = [self.j, self.shifts, self.distances]
            try:
                if self.__shares:  # the other keeps its pairs and distances
                    raise ValueError
                for array in arrays:
                    array.flags.writeable = True
                self.__derived.clear()
            except ValueError:  # or arrays given read-only: the list takes copies
                arrays = [np.array(array) for array in arrays]
                self.j, self.shifts, self.__distances = arrays
                self.__derived = {}
            try:
                _native.sort_nearest(
                    np.ascontiguousarray(self.system["positions"]),
                    self.offsets,
                    self.j,
                    self.shifts,
                    self.distances,
                    np.ascontiguousarray(self.system.box.matrix),
                    k,
                )
            finally:
                for array in arrays:
                    array.flags.writeable = False
            self._sorted = k

    def _nearest(self, k: int) -> "NeighborList":
        """The k nearest pairs of each atom, nearest first with ties by atom
        and image, or all of an atom with fewer."""
        order, offsets = self.__order(k)
        return NeighborList(
            self.system,
            self.cutoff,
            offsets,
            self.j[order],
            self.shifts[order],
            self.distances[order],
        )

    def __moved(self, system: System, cutoff: float) -> bool:
        """Whether this list no longer holds every pair of system within
        cutoff: a list of nearest neighbors, or the atoms and the box moved
        so far that a pair may be missing (_nearer)."""
        old, box = self.system, system.box
        if (
            self.num_neighbors is not None
            or self.voronoi
            or len(system) != len(old)
            or not np.array_equal(box.pbc, old.box.pbc)
        ):
            return True
        built = (old["positions"], old.box.matrix, old.box.origin)
        nearer = _nearer(
            system["positions"], box.matrix, box.origin, built, self.cutoff
        )
        return not cutoff + nearer < self.cutoff

    def _reuse(self, system: System, cutoff: float) -> "NeighborList | None":
        """This list for the atoms of system, moved, with every pair it has,
        those now beyond cutoff among them, for a calculator that passes over
        them. Both have the same arrays of the pairs, and each distances of
        its own: neither is sorted in place from then on. None as for
        _follow."""
        if self.__moved(system, cutoff):
            return None
        own = vars(self)  # not there yet in a list of _halved
        reused = NeighborList(
            system,
            self.cutoff,
            own.get("offsets"),
            own.get("j"),
            own.get("shifts"),
            None,
        )
        reused.__thin = self.__thin
        self.__shares = reused.__shares = True
        reused.__derived = self.__derived
        return reused

    def _reverse(self) -> np.ndarray:
        """For each pair (i, j, s) of this list, symmetric, the index of the
        pair (j, i, -s): found once for these pairs, by this list and the
        lists that reuse them."""
        reverse = self.__derived.get("reverse")
        if reverse is None:
            reverse = _calculators.reverse_pairs(self.offsets, self.j, self.shifts)
            reverse.flags.writeable = False
            self.__derived["reverse"] = reverse
        return reverse

    def _summed(self) -> tuple[tuple[np.ndarray, ...], bool]:
        """The offsets, atoms and shifts of the pairs of this list, symmetric,
        for a kernel that sums over them, and whether they are the half that
        it computes once on one thread. On several threads each atom gathers
        all its pairs, in the order in which one thread adds them up, so that
        the sums have the same bits. In a box so thin that a row may hold an
        atom twice, or the atom itself, the pairs as they are."""
        if self.__thin:
            return (self.offsets, self.j, self.shifts), False
        half = get_num_threads() == 1
        name = "half" if half else "rows"
        pairs = self.__derived.get(name)
        if pairs is None:
            pairs = _calculators.pairs_in_order(self.offsets, self.j, self.shifts, half)
            self.__derived[name] = pairs
        return pairs, half

    def _follow(self, system: System, cutoff: float) -> "NeighborList | None":
        """The pairs of NeighborList.build(system, cutoff), in another order,
        for the atoms of this list moved to their places in system, from the
        pairs of this list without a new search; None for a list of nearest
        neighbors, or when the atoms and the box moved too far (_nearer)."""
        if self.__moved(system, cutoff):
            return None
        offsets, j, shifts, distances = _native.follow(
            np.ascontiguousarray(system["positions"]),
            self.offsets,
            self.j,
            self.shifts,
            np.ascontiguousarray(system.box.matrix),
            float(cutoff),
        )
        return NeighborList(system, cutoff, offsets, j, shifts, distances)

    def sorted(self) -> "NeighborList":
        """The same pairs, each atom's sorted by distance, ties by atom and
        then image as in a list of nearest neighbors.

        Returns
        -------
        NeighborList
            A list with the pairs of each atom nearest first.
        """
        order, _ = self.__order(-1)
        return NeighborList(
            self.system,
            self.cutoff,
            self.offsets,
            self.j[order],
            self.shifts[order],
            self.distances[order],
            self.num_neighbors,
            None if self.areas is None else self.areas[order],
        )

    def __repr__(self) -> str:
        size = f"NeighborList(atoms={len(self.counts)}, pairs={len(self)}"
        if self.num_neighbors is not None:
            return f"{size}, num_neighbors={self.num_neighbors})"
        if self.voronoi:
            return f"{size}, voronoi=True)"
        return f"{size}, cutoff={self.cutoff!r})"


def _given_or_built(
    system: System, cutoff: float, neighbors: "NeighborList | None"
) -> NeighborList:
    """The given neighbor list after checking that it holds every pair of
    system within cutoff, or a new one."""
    if neighbors is None:
        return NeighborList.build(system, cutoff)
    if not neighbors.fits(system):
        raise InvalidParameter(
            "the neighbor list was built for other positions or another box"
        )
    if neighbors.num_neighbors is not None or neighbors.voronoi:
        kind = "nearest" if neighbors.num_neighbors is not None else "Voronoi"
        raise InvalidParameter(
            f"a list of {kind} neighbors does not hold every pair within a cutoff; "
            "build the list with a cutoff"
        )
    if neighbors.cutoff < cutoff:
        raise InvalidParameter(
            f"the neighbor list has cutoff {neighbors.cutoff}, below the required {cutoff}"
        )
    return neighbors


def _nearest_given_or_built(
    system: System, k: int, neighbors: "NeighborList | None"
) -> NeighborList:
    """A list whose first k pairs of each atom are its k nearest, nearest
    first with ties by atom and image: the given list after checking that it
    holds them, sorted in place as far as needed, or a new search."""
    if neighbors is None:
        return NeighborList.build(system, num_neighbors=k)
    if not neighbors.fits(system):
        raise InvalidParameter(
            "the neighbor list was built for other positions or another box"
        )
    if neighbors.voronoi:
        raise InvalidParameter(
            "a list of Voronoi neighbors does not hold the nearest neighbors; "
            "build the list with a cutoff or num_neighbors"
        )
    fewest = int(neighbors.counts.min(initial=k))
    if fewest < k:
        raise InvalidParameter(
            f"an atom has {fewest} neighbors in the list, fewer than {k}"
        )
    neighbors._put_nearest_first(k)
    return neighbors


def _view(system: System, neighbors: NeighborList) -> tuple:
    """The arguments of a kernel that reads a list where it is: the atoms,
    the pairs and the number of nearest pairs of each atom that come first,
    in order. Call it holding the list's lock."""
    return (
        np.ascontiguousarray(system["positions"]),
        np.ascontiguousarray(system.box.matrix),
        neighbors.offsets,
        neighbors.j,
        neighbors.shifts,
        neighbors.distances,
        neighbors._sorted,
    )


def _voronoi_given_or_built(
    system: System, neighbors: "NeighborList | None"
) -> NeighborList:
    """The given list of Voronoi neighbors after checking it, or a new one."""
    if neighbors is None:
        return NeighborList.build(system, voronoi=True)
    if not neighbors.fits(system):
        raise InvalidParameter(
            "the neighbor list was built for other positions or another box"
        )
    if not neighbors.voronoi:
        raise InvalidParameter("the neighbor list does not hold Voronoi neighbors")
    return neighbors
