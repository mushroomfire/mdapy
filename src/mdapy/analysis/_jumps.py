# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Jumps of the atoms of a trajectory between the sites of a crystal: where each
atom is through time, the jumps, their rates and their correlation factors. The
frames are read once; what is kept grows with the number of jumps and with the
number of frames, never with their product with the number of atoms."""

import itertools
import math
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import ArrayLike

from mdapy._core import neighbor as _search
from mdapy.analysis._distribution import _elements
from mdapy.analysis._time_correlation import _Reader
from mdapy.core._atoms import _mask
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter

# the stretches of time of a run from which the errors follow, and the fewest
# runs or stretches with jumps that give one
_BLOCKS = 8
_FEWEST_BLOCKS = 4
# distances this much apart, relative to them, belong to two shells of sites
_SHELL_GAP = 0.05
# the fraction of atoms outside every core above which the sites are wrong in
# the first frame, and the crystal is melting during a run
_OUTSIDE = 0.1
# the fraction of events of two atoms or more above which the frames are too
# far apart to tell the jumps in their order
_MULTIPLE = 0.1
# values of the jump table, in the order of the columns
_JUMPS = {
    "run": pl.Int64,
    "frame": pl.Int64,
    "time": pl.Float64,
    "atom": pl.Int64,
    "element": pl.String,
    "from": pl.Int32,
    "to": pl.Int32,
    "x": pl.Float64,
    "y": pl.Float64,
    "z": pl.Float64,
    "shell": pl.Int32,
    "event": pl.Int64,
    "mechanism": pl.String,
    "atoms": pl.Int32,
}
_VACANCY_SITES = {
    "run": pl.Int64,
    "frame": pl.Int64,
    "event": pl.Int64,
    "from": pl.Int32,
    "to": pl.Int32,
}


@dataclass(frozen=True)
class AtomicJumpsResult(Result):
    """The jumps of the atoms between the sites, over R runs of T frames in all,
    with N atoms followed.

    Attributes
    ----------
    jumps : polars.DataFrame
        One row for each jump, in the order of the frames: ``run`` and
        ``frame`` (int64, the first frame with the atom on its new site),
        ``time`` (float64, ps from the first frame of the run), ``atom`` (int64,
        its index in that frame), ``element`` (str, empty without an element
        column), ``from`` and ``to`` (int32, sites of the reference), ``x``,
        ``y`` and ``z`` (float64, Å, from the one site to the nearest image of
        the other), ``shell`` (int32, the neighbor shell of ``from`` in which
        ``to`` is, 0 beyond the shells asked for), ``event`` (int64),
        ``mechanism`` (str, ``vacancy``, ``exchange`` or ``unknown``) and
        ``atoms`` (int32, the number of atoms of the event).
    vacancy_sites : polars.DataFrame
        One row for each ``vacancy`` event where the sites are at least half
        full: ``run``, ``frame``, ``event`` (int64), and ``from`` and ``to``
        (int32, the sites the vacancy left and reached).
    rates : polars.DataFrame
        One row for each element and shell: ``element`` (str), ``shell``
        (int32), ``count`` (int64, jumps), ``time`` (float64, ps, the integral
        over time of the number of pairs of an atom and an empty neighbor site
        of that shell), ``rate`` (float64, jumps per such pair and time, 1/ps),
        ``error`` (float64, 1/ps, from the Poisson scatter of the count),
        ``block_error`` (float64, 1/ps, from the scatter over stretches of the
        time or over the runs), ``per_atom`` (float64, jumps per atom of the
        element and time, 1/ps) and ``per_vacancy`` (float64, jumps per vacancy
        and time, 1/ps, NaN where the sites are less than half full).
    vacancies : numpy.ndarray
        (T,) int32 number of sites without an atom in each frame.
    interstitials : numpy.ndarray
        (T,) int32 number of atoms beyond one on each site in each frame.
    initial_sites : numpy.ndarray
        (R, N) int32 site of each atom in the first frame of each run.
    atoms : numpy.ndarray
        (N,) int64 index in the frames of each atom followed.
    run_frames : numpy.ndarray
        (R,) int64 number of frames of each run.
    correlation_factor : float64
        The mean squared displacement of the atoms from site to site over that
        of uncorrelated walks of the same jumps; NaN without jumps.
    correlation_factor_error : float64
        Its standard error, NaN with fewer than four stretches with jumps.
    collective_factor : float64
        The same of the sum of the displacements of all atoms: 1 for one
        vacancy that walks at random.
    collective_factor_error : float64
        Its standard error.
    partial_correlation_factor : dict
        ``correlation_factor`` of the atoms of each element, float64; empty
        without an element column.
    partial_correlation_factor_error : dict
        Their standard errors, float64.
    crossings : int64
        Number of changes of the nearest site of an atom.
    recrossing : float64
        The part of the crossings that are no jumps.
    returns : float64
        The part of the jumps that the next jump at one of their two sites
        undoes.
    multiple : float64
        The part of the events with two atoms or more.
    outside : float64
        The part of the atoms, over all frames, farther from every site than its
        core.
    num_frames : int64
        T.
    time : float64
        The time of the runs in ps.
    """

    jumps: pl.DataFrame
    vacancy_sites: pl.DataFrame
    rates: pl.DataFrame
    vacancies: np.ndarray
    interstitials: np.ndarray
    initial_sites: np.ndarray
    atoms: np.ndarray
    run_frames: np.ndarray
    correlation_factor: float
    correlation_factor_error: float
    collective_factor: float
    collective_factor_error: float
    crossings: int
    recrossing: float
    returns: float
    multiple: float
    outside: float
    num_frames: int
    time: float
    partial_correlation_factor: dict[str, float] = field(default_factory=dict)
    partial_correlation_factor_error: dict[str, float] = field(default_factory=dict)

    def sites_at(self, frame: int, run: int = 0) -> np.ndarray:
        """The site of each atom followed in a frame.

        Parameters
        ----------
        frame : int64
            The frame of the run, counted from 0.
        run : int64, optional
            The run. Default 0.

        Returns
        -------
        numpy.ndarray
            (N,) int32 sites of the reference, in the order of ``atoms``.

        Raises
        ------
        InvalidParameter
            For a run or a frame that there is none of.
        """
        if not 0 <= run < len(self.run_frames):
            raise InvalidParameter(f"there is no run {run}")
        if not 0 <= frame < self.run_frames[run]:
            raise InvalidParameter(f"run {run} has no frame {frame}")
        sites = self.initial_sites[run].copy()
        made = self.jumps.filter((pl.col("run") == run) & (pl.col("frame") <= frame))
        last = made.group_by("atom").agg(pl.col("to").last())
        sites[np.searchsorted(self.atoms, last["atom"].to_numpy())] = last["to"]
        return sites


class _Sites:
    """The sites of a reference: the tree that finds the nearest one, and the
    neighbor shells of each."""

    def __init__(self, reference: System, shells: int):
        m = len(reference)
        if m < 2:
            raise InvalidParameter("the reference needs two sites or more")
        box = reference.box
        self.matrix = np.array(box.matrix)
        self.inverse = np.linalg.inv(self.matrix)
        self.origin = np.array(box.origin)
        self.pbc = np.array(box.pbc)
        self.positions = np.array(reference["positions"], dtype=np.float64)
        self.count = m
        self.__tree = _search.KdTree(
            np.ascontiguousarray(self.positions),
            np.ascontiguousarray(self.matrix),
            np.ascontiguousarray(self.origin),
            np.ascontiguousarray(self.pbc),
        )
        self.__neighbors(shells)

    def __neighbors(self, shells: int) -> None:
        m = self.count
        periodic = self.pbc.any()
        k = 1 + 24 * shells
        while True:
            k = k if periodic else min(k, m)
            j, _, distances = self.__tree.nearest(
                np.ascontiguousarray(self.positions), k, None, None
            )
            # each other site once, at its nearest image, the nearest first
            source = np.repeat(np.arange(m), k)
            target, distance = j.ravel().astype(np.int64), distances.ravel()
            keep = source != target
            source, target, distance = source[keep], target[keep], distance[keep]
            order = np.lexsort((distance, target, source))
            source, target, distance = source[order], target[order], distance[order]
            first = np.ones(len(source), dtype=bool)
            first[1:] = (source[1:] != source[:-1]) | (target[1:] != target[:-1])
            source, target, distance = source[first], target[first], distance[first]
            order = np.lexsort((target, distance, source))
            source, target, distance = source[order], target[order], distance[order]
            starts = np.searchsorted(source, np.arange(m + 1))
            found = np.diff(starts)
            new = np.ones(len(source), dtype=bool)
            new[1:] = distance[1:] > distance[:-1] * (1 + _SHELL_GAP)
            new[starts[:-1][found > 0]] = True
            shell = np.cumsum(new)
            shell -= shell[starts[source]] - 1
            # a site is done with all other sites, or beyond the last shell
            if (found > 0).all():
                done = (found == m - 1) | (shell[starts[1:] - 1] > shells)
                if done.all() or k == m and not periodic:
                    break
            k *= 2
        if (distance <= 0).any():
            raise InvalidParameter("two sites of the reference are at one place")
        self.spacing = distance[starts[:-1]].copy()
        keep = shell <= shells
        source, target, shell = source[keep], target[keep], shell[keep]
        # the neighbors of each site, and the sites of which it is a neighbor
        self.out = (np.searchsorted(source, np.arange(m + 1)), target, shell)
        order = np.argsort(target, kind="stable")
        self.into = (
            np.searchsorted(target[order], np.arange(m + 1)),
            source[order],
            shell[order],
        )

    def shell(self, source: int, target: int) -> int:
        """The shell of ``source`` in which ``target`` is, 0 for none."""
        starts, neighbors, shells = self.out
        a, b = starts[source], starts[source + 1]
        found = np.flatnonzero(neighbors[a:b] == target)
        return int(shells[a + found[0]]) if len(found) else 0

    def fold(self, vectors: np.ndarray) -> np.ndarray:
        """The shortest periodic images of vectors that are short beside the
        box."""
        fractional = vectors @ self.inverse
        fractional[:, self.pbc] -= np.round(fractional[:, self.pbc])
        return fractional @ self.matrix

    def nearest(self, points: np.ndarray, token: Any) -> tuple[np.ndarray, np.ndarray]:
        """The nearest site of each point and the vector from it."""
        found, _, _ = self.__tree.nearest(np.ascontiguousarray(points), 1, None, token)
        site = found[:, 0].astype(np.int64)
        return site, self.fold(points - self.positions[site])


class _Occupancy:
    """The atoms of each element on each site, and the number of pairs of an
    atom of each element and an empty neighbor site of each shell."""

    def __init__(
        self, sites: _Sites, where: np.ndarray, kinds: np.ndarray, e: int, s: int
    ):
        self.__sites = sites
        self.__shells = s
        self.table = np.zeros((sites.count, e), dtype=np.int64)
        np.add.at(self.table, (where, kinds), 1)
        self.total = self.table.sum(axis=1)
        self.pairs = self.__of(np.arange(sites.count))

    def __of(self, chosen: np.ndarray) -> np.ndarray:
        """(E, S) the pairs with their atom or their empty site on a chosen
        site, each once."""
        found = np.zeros((self.table.shape[1], self.__shells), dtype=np.int64)
        starts, neighbors, shells = self.__sites.out
        if len(chosen) == self.__sites.count:
            source = np.repeat(np.arange(self.__sites.count), np.diff(starts))
            target, shell = neighbors, shells
        else:
            index = _ranges(starts, chosen)
            source = np.repeat(chosen, starts[chosen + 1] - starts[chosen])
            target, shell = neighbors[index], shells[index]
            starts, sources, shells = self.__sites.into
            index = _ranges(starts, chosen)
            other = sources[index]
            mine = np.repeat(chosen, starts[chosen + 1] - starts[chosen])
            extra = ~np.isin(other, chosen)
            source = np.concatenate([source, other[extra]])
            target = np.concatenate([target, mine[extra]])
            shell = np.concatenate([shell, shells[index][extra]])
        empty = self.total[target] == 0
        source, shell = source[empty], shell[empty]
        for e in range(len(found)):
            found[e] = np.bincount(
                shell - 1, self.table[source, e], self.__shells
            ).astype(np.int64)
        return found

    def move(self, old: np.ndarray, new: np.ndarray, kinds: np.ndarray) -> None:
        """Atoms of these elements go from the old sites to the new ones."""
        chosen = np.unique(np.concatenate([old, new]))
        before = self.__of(chosen)
        np.subtract.at(self.table, (old, kinds), 1)
        np.add.at(self.table, (new, kinds), 1)
        self.total[chosen] = self.table[chosen].sum(axis=1)
        self.pairs = self.pairs - before + self.__of(chosen)


def _ranges(starts: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    """The indices from starts[k] to starts[k + 1] for each chosen k."""
    length = starts[chosen + 1] - starts[chosen]
    return np.arange(length.sum()) + np.repeat(
        starts[chosen] - np.concatenate([[0], np.cumsum(length)[:-1]]), length
    )


def _events(old: list, new: list) -> list[list[int]]:
    """The moves of one frame interval in groups that share a site."""
    parent: dict[int, int] = {}

    def root(x: int) -> int:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(old, new):
        parent[root(a)] = root(b)
    groups: dict[int, list[int]] = {}
    for k, a in enumerate(old):
        groups.setdefault(root(a), []).append(k)
    return list(groups.values())


def _mechanism(
    old: list, new: list, shells: list, total: dict[int, int]
) -> tuple[str, int, int]:
    """The mechanism of the moves of one event, and for ``vacancy`` the site
    the vacancy left and that it reached. total: the atoms that each of these
    sites had before."""
    unknown = ("unknown", -1, -1)
    if 0 in shells or len(set(old)) < len(old) or len(set(new)) < len(new):
        return unknown
    if any(total[s] > 1 for s in (*old, *new)):
        return unknown
    left = set(old) - set(new)  # the sites that only lose their atom
    reached = set(new) - set(old)
    if not left and not reached:
        return "exchange", -1, -1
    end = reached.pop()  # a path: one end, and one site that it left
    if total[end] != 0:
        return unknown
    return "vacancy", end, left.pop()


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> tuple[float, float]:
    """The sum of the numerators of the blocks over that of the denominators,
    and its standard error from their scatter; NaN where not known."""
    total = denominator.sum()
    if not total > 0:
        return math.nan, math.nan
    value = numerator.sum() / total
    used = denominator > 0
    count = int(used.sum())
    if count < _FEWEST_BLOCKS:
        return float(value), math.nan
    weight = denominator[used] / total
    part = weight * (numerator[used] / denominator[used] - value)
    return float(value), math.sqrt((part**2).sum() * count / (count - 1))


class _Run:
    """The sites of the atoms of one run, one frame after the other."""

    def __init__(
        self,
        analysis: "AtomicJumps",
        sites: _Sites,
        reader: _Reader,
    ):
        self.sites, self.reader = sites, reader
        self.kinds: np.ndarray | None = None  # the element of each atom followed
        self.radius, self.affine = analysis.radius, analysis.affine
        self.drift = analysis.remove_drift
        self.shells = analysis.shells
        radius = 0.5 if self.radius is None else self.radius
        self.core = radius * sites.spacing
        self.frames = 0
        self.site: np.ndarray | None = None
        self.crossings = 0
        self.outside = 0
        self.offset = np.zeros(3)
        self.__host: np.ndarray | None = None
        self.__moved = np.zeros(3)
        self.vacancies: list[int] = []
        self.interstitials: list[int] = []
        self.pairs: list[np.ndarray] = []

    def __mapped(self, x: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The positions in the box of the reference, and their fractional
        coordinates in the box of the frame."""
        matrix, origin, pbc = box[:3], box[3], box[4] != 0
        if not np.array_equal(pbc, self.sites.pbc):
            raise InvalidParameter(
                f"frame {self.frames} and the reference differ in periodicity"
            )
        fractional = (x - origin) @ np.linalg.inv(matrix)
        if self.affine:
            return self.sites.origin + fractional @ self.sites.matrix, fractional
        return x, fractional

    def __follow_host(self, fractional: np.ndarray, box: np.ndarray) -> None:
        """The drift of the atoms not followed since the first frame."""
        if self.__host is not None:
            step = fractional - self.__host
            pbc = self.sites.pbc
            step[:, pbc] -= np.round(step[:, pbc])
            matrix = self.sites.matrix if self.affine else box[:3]
            self.__moved = self.__moved + step.mean(axis=0) @ matrix
        self.__host = fractional

    def add(self, x: np.ndarray, box: np.ndarray, token: Any) -> None | tuple:
        """The next frame; the atoms that changed their site, with their old
        and new ones."""
        keep, kinds, names = self.reader.atoms
        y, fractional = self.__mapped(x, box)
        if keep is not None:
            y = y[keep]
        if self.site is None:
            self.kinds = kinds
            return self.__first(y, fractional, box, kinds, len(names), token)
        host = self.drift and not self.full and self.others is not None
        if host:
            self.__follow_host(fractional[self.others], box)
            self.offset = self.__moved
        near, r = self.sites.nearest(y - self.offset, token)
        if self.drift and self.full:
            held = np.linalg.norm(r, axis=1) >= self.core[near]
            mine = r.copy()
            if self.radius is not None:
                held &= near != self.site
                mine[held] = self.sites.fold(
                    y[held] - self.offset - self.sites.positions[self.site[held]]
                )
            delta = mine.mean(axis=0)
            self.offset = self.offset + delta
            r = r - delta
        inside = np.linalg.norm(r, axis=1) < self.core[near]
        self.outside += int((~inside).sum())
        self.crossings += int((near != self.nearest).sum())
        self.nearest = near
        new = near if self.radius is None else np.where(inside, near, self.site)
        changed = np.flatnonzero(new != self.site)
        old = self.site[changed]
        self.site = new
        if len(changed):
            # the atoms that each of these sites had, not those of all sites
            chosen = np.concatenate([old, new[changed]])
            before = dict(zip(chosen.tolist(), self.occupancy.total[chosen].tolist()))
            self.occupancy.move(old, new[changed], kinds[changed])
        self.__count()
        self.frames += 1
        if not len(changed):
            return None
        return changed, old, new[changed], before

    def __first(
        self,
        y: np.ndarray,
        fractional: np.ndarray,
        box: np.ndarray,
        kinds: np.ndarray,
        elements: int,
        token: Any,
    ) -> None:
        sites = self.sites
        if len(y) > sites.count:
            raise InvalidParameter(
                f"{len(y)} atoms on {sites.count} sites: self-interstitials are not "
                "followed; WignerSeitz finds them in single frames, and atoms of a "
                "sublattice of their own are chosen with atoms"
            )
        self.full = 2 * len(y) >= sites.count
        keep = self.reader.atoms[0]
        self.others = None
        if keep is not None and len(keep) < len(fractional):
            self.others = np.setdiff1d(np.arange(len(fractional)), keep)
        if self.drift and not self.full and self.others is not None:
            self.__follow_host(fractional[self.others], box)
        near, r = sites.nearest(y, token)
        if self.drift and self.full:
            for _ in range(3):
                self.offset = self.offset + r.mean(axis=0)
                near, r = sites.nearest(y - self.offset, token)
        far = np.linalg.norm(r, axis=1)
        self.outside = int((far >= self.core[near]).sum())
        wrong = np.mean(far >= np.maximum(self.core[near], 0.4 * sites.spacing[near]))
        if wrong > _OUTSIDE:
            raise InvalidParameter(
                f"{wrong:.0%} of the atoms of the first frame are outside every core: "
                "the reference does not have the sites of these atoms"
            )
        self.site = self.nearest = near
        self.initial = near.astype(np.int32)
        self.occupancy = _Occupancy(sites, near, kinds, elements, self.shells)
        self.__count()
        self.frames = 1
        return None

    def __count(self) -> None:
        occupied = int(np.count_nonzero(self.occupancy.total))
        self.vacancies.append(self.sites.count - occupied)
        self.interstitials.append(len(self.site) - occupied)
        self.pairs.append(self.occupancy.pairs)


class AtomicJumps:
    """The jumps of the atoms of a trajectory between the sites of a crystal,
    with their rates and correlation factors.

    An atom keeps its site until it is inside the core of another one, a sphere
    around a site. Atoms are followed on sites of their own: more atoms than
    sites, as with self-interstitials, are refused.

    Parameters
    ----------
    reference : System
        The sites, usually the perfect crystal, in a box with the periodicity of
        the frames.
    radius : float64 or None, optional
        The radius of a core as a fraction of the distance from its site to the
        nearest other site, above 0 and at most 0.5. Default 0.4. None takes the
        nearest site, plain Wigner-Seitz cells.
    shells : int32, optional
        The number of neighbor shells of a site into which a jump counts for the
        rates. Default 1.
    affine : bool, optional
        Map the atoms into the box of the reference by their fractional
        coordinates, which removes a change of the box (True, default).
    remove_drift : bool, optional
        Remove the drift of the crystal in each frame (True, default): the mean
        of the atoms from their sites, where they fill half the sites or more,
        else the mean motion of the atoms not followed.

    Raises
    ------
    InvalidParameter
        For a reference with fewer than two sites or two at one place, or an
        invalid radius or number of shells.
    """

    def __init__(
        self,
        reference: System,
        *,
        radius: float | None = 0.4,
        shells: int = 1,
        affine: bool = True,
        remove_drift: bool = True,
    ):
        if radius is not None and not (
            isinstance(radius, (int, float, np.integer, np.floating))
            and 0 < radius <= 0.5
        ):
            raise InvalidParameter(
                f"radius must be above 0 and at most 0.5, or None, not {radius!r}"
            )
        if not (isinstance(shells, (int, np.integer)) and shells >= 1):
            raise InvalidParameter(f"shells must be a positive integer, not {shells!r}")
        self.reference = reference
        self.radius = None if radius is None else float(radius)
        self.shells = int(shells)
        self.affine = bool(affine)
        self.remove_drift = bool(remove_drift)
        self.__sites = _Sites(reference, self.shells)

    def compute(
        self,
        *runs: Iterable[System],
        atoms: ArrayLike | None = None,
        interval: float | None = None,
        progress: Any = None,
        cancel: Any = None,
    ) -> AtomicJumpsResult:
        """The jumps over the frames of a run, or of several runs.

        Parameters
        ----------
        *runs : iterable of System
            The frames of a run, such as a Trajectory, a list, or what
            ``MolecularDynamics.iterate`` gives, read once; or several
            independent runs of the same atoms. The atoms are matched by the
            ``id`` column where the first frame has one, else in the same order.
            Their elements are those of the first frame.
        atoms : array_like, optional
            A boolean mask or indices of the atoms of the first frame of each run
            that live on the sites, such as those of one sublattice. Default all.
        interval : float64, optional
            The time between frames in ps. Default that of the ``time`` in the
            information of the frames, as MDAPY's dynamics gives it.
        progress : callable, optional
            Called as ``progress(done, total)`` with the frames read; total is 0
            when their number is not known.
        cancel : CancelToken, optional
            Stops the calculation, which raises ``mdapy.errors.Cancelled``.

        Returns
        -------
        AtomicJumpsResult
            The jumps, the rates and the correlation factors.

        Raises
        ------
        InvalidParameter
            Without frames or atoms, for a run of one frame, frames of other
            atoms or another periodicity, frames not equally apart in time or
            without a time and no ``interval``, more atoms than sites, or a first
            frame in which more than a tenth of the atoms are in no core.
        Cancelled
            If cancelled.
        """

        def prepare(frame: System):
            found = _elements(frame)
            names = ("",) if found is None else tuple(found[0])
            kinds = np.zeros(len(frame), np.int64) if found is None else found[1]
            keep = None
            if atoms is not None:
                keep = np.flatnonzero(_mask(atoms, len(frame)))
                if len(keep) == 0:
                    raise InvalidParameter("atoms selects no atom")
                kinds = kinds[keep]
            sizes = np.bincount(kinds, minlength=len(names))
            present = np.flatnonzero(sizes)
            kinds = np.searchsorted(present, kinds)
            names = tuple(str(names[k]) for k in present)
            key = (names, tuple(sizes[present].tolist()))
            return key, (keep, kinds, names)

        reader = _Reader(
            runs, ("positions", "box"), interval, False, prepare, progress, cancel
        )
        found: list[_Run] = []
        moves: list[tuple] = []  # run, frame, atoms, old, new sites, occupancy
        for k in range(len(runs)):
            run = _Run(self, self.__sites, reader)
            for positions, boxes in reader.batches(k):
                for x, box in zip(positions, boxes):
                    changed = run.add(x, box, reader.token)
                    if changed is not None:
                        moves.append((k, run.frames - 1, *changed))
            if run.frames < 2:
                raise InvalidParameter(
                    f"run {k} has {run.frames} frames: jumps need two or more"
                )
            found.append(run)
        keep, _, names = reader.atoms
        index = np.arange(reader.n) if keep is None else keep
        result = _result(
            self.__sites, self.shells, found, moves, names, index, reader.dt
        )
        if result.outside > _OUTSIDE:
            warnings.warn(
                f"{result.outside:.0%} of the atoms are in no core: the crystal may "
                "be melting, or radius is small",
                stacklevel=2,
            )
        if result.multiple > _MULTIPLE:
            warnings.warn(
                f"{result.multiple:.0%} of the events have two atoms or more: the "
                "frames may be too far apart to tell the jumps in their order, "
                "unless the atoms jump together",
                stacklevel=2,
            )
        return result

    def __repr__(self) -> str:
        return (
            f"AtomicJumps(sites={len(self.reference)}, radius={self.radius}, "
            f"shells={self.shells}, affine={self.affine}, "
            f"remove_drift={self.remove_drift})"
        )


def _returns(jumps: pl.DataFrame) -> tuple[int, int]:
    """Of the jumps that are followed, in a later frame of their run, by a jump
    that starts or ends at one of their two sites: how many the first such jump
    undoes, and how many there are."""
    undone = followed = 0
    rows = jumps.select("run", "frame", "atom", "from", "to").iter_rows()
    waiting: dict[int, set] = {}  # the jumps not yet followed, at each site
    run = None
    for (this, _), group in itertools.groupby(rows, key=lambda row: row[:2]):
        if this != run:
            run, waiting = this, {}
        group = list(group)
        for _, _, atom, a, b in group:
            for before in list(waiting.get(a, ())) + list(waiting.get(b, ())):
                if before in waiting.get(before[1], ()):
                    followed += 1
                    undone += before == (atom, b, a)
                    waiting[before[1]].discard(before)
                    waiting[before[2]].discard(before)
        for _, _, atom, a, b in group:
            waiting.setdefault(a, set()).add((atom, a, b))
            waiting.setdefault(b, set()).add((atom, a, b))
    return undone, followed


def _result(
    sites: _Sites,
    shells: int,
    runs: list[_Run],
    moves: list[tuple],
    names: tuple[str, ...],
    index: np.ndarray,
    dt: float,
) -> AtomicJumpsResult:
    """The tables and numbers of the moves of all runs."""
    n = len(index)
    full = 2 * n >= sites.count
    rows: dict[str, list] = {name: [] for name in _JUMPS}
    kind_of: list[int] = []  # the element of the atom of each jump
    vacancy_rows: list[tuple] = []
    event = 0
    events = several = 0
    for run, frame, changed, old, new, total in moves:
        a, b = old.tolist(), new.tolist()
        vectors = sites.fold(sites.positions[new] - sites.positions[old])
        shell = [sites.shell(i, j) for i, j in zip(a, b)]
        label = [""] * len(a)
        number = [0] * len(a)
        size = [0] * len(a)
        for group in _events(a, b):
            mechanism, start, end = _mechanism(
                [a[i] for i in group],
                [b[i] for i in group],
                [shell[i] for i in group],
                total,
            )
            for i in group:
                label[i], number[i], size[i] = mechanism, event, len(group)
            if mechanism == "vacancy" and full:
                vacancy_rows.append((run, frame, event, start, end))
            events += 1
            several += len(group) > 1
            event += 1
        count = len(a)
        kinds = runs[run].kinds[changed]
        kind_of.extend(kinds.tolist())
        values = (
            [run] * count,
            [frame] * count,
            [frame * dt] * count,
            index[changed].tolist(),
            [names[k] for k in kinds],
            a,
            b,
            *vectors.T.tolist(),
            shell,
            number,
            label,
            size,
        )
        for column, value in zip(rows.values(), values):
            column.extend(value)
    jumps = pl.DataFrame(rows, schema=_JUMPS)
    vacancy_sites = pl.DataFrame(vacancy_rows, schema=_VACANCY_SITES, orient="row")

    # the blocks of time of the errors: runs when there are enough of them
    by_run = len(runs) >= _FEWEST_BLOCKS
    block_of: list[np.ndarray] = []  # of each interval of a run
    blocks = 0
    for run in runs:
        intervals = run.frames - 1
        if by_run:
            block_of.append(np.full(intervals, blocks))
            blocks += 1
        else:
            parts = np.array_split(np.arange(intervals), min(_BLOCKS, intervals))
            block_of.append(
                np.repeat(
                    np.arange(blocks, blocks + len(parts)), [len(p) for p in parts]
                )
            )
            blocks += len(parts)
    types = len(names)
    exposure = np.zeros((blocks, types, shells))  # ps
    duration = np.zeros(blocks)
    vacancy_time = np.zeros(blocks)
    for run, block in zip(runs, block_of):
        # the state of a frame lasts until the next one
        np.add.at(exposure, block, np.stack(run.pairs[:-1]) * dt)
        np.add.at(duration, block, dt)
        np.add.at(vacancy_time, block, np.array(run.vacancies[:-1]) * dt)

    kind = np.array(kind_of, dtype=np.int64)
    jump_block = np.array(
        [block_of[r][f - 1] for r, f in zip(jumps["run"], jumps["frame"])],
        dtype=np.int64,
    )
    shell = jumps["shell"].to_numpy()
    counts = np.zeros((blocks, types, shells))
    near = shell > 0
    np.add.at(counts, (jump_block[near], kind[near], shell[near] - 1), 1)
    sizes = np.bincount(runs[0].kinds, minlength=types)
    rate_rows = []
    for e, name in enumerate(names):
        for s in range(shells):
            count = int(counts[:, e, s].sum())
            time = float(exposure[:, e, s].sum())
            rate, block_error = _ratio(counts[:, e, s], exposure[:, e, s])
            if count == 0:
                block_error = math.nan
            error = math.sqrt(count) / time if count and time > 0 else math.nan
            per_atom = count / (sizes[e] * duration.sum())
            vacancy = vacancy_time.sum()
            per_vacancy = count / vacancy if full and vacancy > 0 else math.nan
            rate_rows.append(
                (
                    name,
                    s + 1,
                    count,
                    time,
                    rate,
                    error,
                    block_error,
                    per_atom,
                    per_vacancy,
                )
            )
    rates = pl.DataFrame(
        rate_rows,
        schema={
            "element": pl.String,
            "shell": pl.Int32,
            "count": pl.Int64,
            "time": pl.Float64,
            "rate": pl.Float64,
            "error": pl.Float64,
            "block_error": pl.Float64,
            "per_atom": pl.Float64,
            "per_vacancy": pl.Float64,
        },
        orient="row",
    )

    # the displacement of each atom in each block, and of all of them together
    vector = jumps.select("x", "y", "z").to_numpy()
    square = (vector**2).sum(axis=1)
    moved, at, who = np.unique(
        np.column_stack([jump_block, jumps["atom"].to_numpy()]),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    displacement = np.zeros((len(moved), 3))
    np.add.at(displacement, who.ravel(), vector)
    moved_kind = kind[at]
    together = np.zeros((blocks, 3))
    np.add.at(together, jump_block, vector)
    numerator = np.zeros((blocks, types))
    denominator = np.zeros((blocks, types))
    np.add.at(numerator, (moved[:, 0], moved_kind), (displacement**2).sum(axis=1))
    np.add.at(denominator, (jump_block, kind), square)
    tracer = _ratio(numerator.sum(axis=1), denominator.sum(axis=1))
    collective = _ratio((together**2).sum(axis=1), denominator.sum(axis=1))
    partial = {
        name: _ratio(numerator[:, e], denominator[:, e])
        for e, name in enumerate(names)
        if name
    }

    undone, followed = _returns(jumps)
    frames = sum(run.frames for run in runs)
    crossings = sum(run.crossings for run in runs)
    return AtomicJumpsResult(
        jumps=jumps,
        vacancy_sites=vacancy_sites,
        rates=rates,
        vacancies=np.concatenate([run.vacancies for run in runs]).astype(np.int32),
        interstitials=np.concatenate([run.interstitials for run in runs]).astype(
            np.int32
        ),
        initial_sites=np.stack([run.initial for run in runs]),
        atoms=np.array(index, dtype=np.int64),
        run_frames=np.array([run.frames for run in runs], dtype=np.int64),
        correlation_factor=tracer[0],
        correlation_factor_error=tracer[1],
        collective_factor=collective[0],
        collective_factor_error=collective[1],
        partial_correlation_factor={k: v[0] for k, v in partial.items()},
        partial_correlation_factor_error={k: v[1] for k, v in partial.items()},
        crossings=crossings,
        recrossing=1 - len(jumps) / crossings if crossings else math.nan,
        returns=undone / followed if followed else math.nan,
        multiple=several / events if events else math.nan,
        outside=sum(run.outside for run in runs) / (frames * n),
        num_frames=frames,
        time=float(sum(run.frames - 1 for run in runs) * dt),
    )
