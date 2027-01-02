# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Kinetic Monte Carlo of vacancies, interstitials and their clusters with a place each
(monte_carlo/objects.h). Energies, radii and rates are those of cluster dynamics
(mdapy.simulation.rate_theory), whose classes describe the clusters and the history.

A run is several boxes that differ in their random numbers alone. They go from one saved
time to the next together, each on one thread. Where the temperature changes, a stretch of
time is cut into parts in which no rate changes much, with the mean of the rates over the
part."""

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import ArrayLike

from mdapy import _core, units
from mdapy.core.box import Box
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import CancelToken, _native_token
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.simulation._log import _Log, _machine
from mdapy.simulation._rate_theory import (
    _KINDS,
    DefectClusters,
    Stage,
    _check_production,
    _energies,
    _history,
    _number,
    _radius,
    _saved_times,
    _two,
)
from mdapy.simulation.monte_carlo._kmc import _count

_LARGEST = 100_000  # defects in one object
_CHANGE = 0.2  # of the logarithm of a rate within a part of a change of temperature
_FEW = 10  # objects in all boxes together, below which statistics are poor
_NODES = np.array([0.5 - math.sqrt(0.15), 0.5, 0.5 + math.sqrt(0.15)])  # Gauss-Legendre
_WEIGHTS = np.array([5, 8, 5]) / 18
_PLACES = ("x", "y", "z")
_NORMALS = ("normal_x", "normal_y", "normal_z")
_COLUMNS = (
    ("time_s", "{:.6e}", 15),
    ("dose_dpa", "{:.4e}", 12),
    ("temperature", "{:.2f}", 13),
    ("vacancies", "{:.1f}", 11),
    ("v_clusters", "{:.1f}", 12),
    ("interstitials", "{:.1f}", 15),
    ("i_clusters", "{:.1f}", 12),
    ("recombined", "{:.1f}", 12),
    ("events", "{:.3e}", 12),
)


def _defects(name: str, value: Any) -> tuple[np.ndarray, np.ndarray]:
    """The places (K, 3) and the signed sizes (K,) of some defects."""
    try:
        places, sizes = value
        places = np.array(places, np.float64)
        numbers = np.array(sizes, np.float64)
    except (TypeError, ValueError):
        raise InvalidParameter(
            f"{name} must be a pair of places (K, 3) and signed sizes (K,)"
        ) from None
    if (
        places.ndim != 2
        or places.shape[1] != 3
        or numbers.shape != (len(places),)
        or not len(places)
        or not np.isfinite(places).all()
    ):
        raise InvalidParameter(
            f"{name} must be finite places (K, 3) and as many signed sizes, not "
            f"{places.shape} and {numbers.shape}"
        )
    if (numbers != np.rint(numbers)).any() or (numbers == 0).any():
        raise InvalidParameter(
            f"the sizes of {name} must be whole numbers, n for interstitials and -n for "
            "vacancies"
        )
    return places, numbers.astype(np.int32)


@dataclass(frozen=True, eq=False)
class DamageEvents:
    """What a fast particle leaves in the crystal, as the source of
    ``object_monte_carlo``. Each event is one of those given, drawn at random, turned by
    one of the 24 rotations of a cube and put at a random place.

    Parameters
    ----------
    events : sequence of tuple
        Of each event the (K, 3) float64 places of its defects in Å and their (K,) int32
        sizes, n for a cluster of n interstitials and -n for one of n vacancies.
    displacements : float64
        Displaced atoms that one event counts for in the dose.

    Raises
    ------
    mdapy.errors.InvalidParameter
        For events that are not places and sizes.
    """

    events: Sequence[tuple[ArrayLike, ArrayLike]]
    displacements: float

    def __post_init__(self):
        events = []
        for k, event in enumerate(self.events):
            places, sizes = _defects(f"events[{k}]", event)
            places -= (places.min(axis=0) + places.max(axis=0)) / 2
            places.flags.writeable = sizes.flags.writeable = False
            events.append((places, sizes))
        if not events:
            raise InvalidParameter("events must hold one event at least")
        object.__setattr__(self, "events", tuple(events))
        object.__setattr__(
            self, "displacements", _number("displacements", self.displacements)
        )


@dataclass(frozen=True)
class ObjectMonteCarloResult(Result):
    """The outcome of ``object_monte_carlo``. Numbers are those in one box, for each of
    the R runs.

    Attributes
    ----------
    times : numpy.ndarray
        (T,) float64 times in s. The first is the start.
    doses : numpy.ndarray
        (T,) float64 doses in dpa.
    temperatures : numpy.ndarray
        (T,) float64 temperatures in K.
    sizes : numpy.ndarray
        (C,) int64 sizes that were there at any of the times, rising: n interstitials are
        n, n vacancies are -n.
    counts : numpy.ndarray
        (R, T, C) int64 objects of each size.
    absorbed : numpy.ndarray
        (R, T, C) int64 objects of each size that dislocations and surfaces took, from the
        start.
    produced : numpy.ndarray
        (R, T, 2) int64 vacancies and interstitials made by the irradiation from the start.
    recombined : numpy.ndarray
        (R, T) int64 pairs of a vacancy and an interstitial that recombined from the start.
    events : numpy.ndarray
        (R,) int64 steps that were made.
    objects : tuple of polars.DataFrame
        The objects of the first run at each of the times: ``x``, ``y``, ``z`` (float64,
        Å) and ``size`` (int32). With loops also ``normal_x``, ``normal_y`` and
        ``normal_z`` (float64), a unit vector normal to the plane of a loop, 0 for others.
    final : tuple of polars.DataFrame
        The objects of every run at the end.
    draws : numpy.ndarray
        (R, 2) int64 random numbers and events of damage so far, from which a run goes on.
    box : Box
        The box in Å, periodic in x and y, and in z unless it is a film.
    vacancies, interstitials : DefectClusters or None
        The clusters that were given.
    volume : float64
        Volume of an atom in Å³.
    """

    times: np.ndarray
    doses: np.ndarray
    temperatures: np.ndarray
    sizes: np.ndarray
    counts: np.ndarray
    absorbed: np.ndarray
    produced: np.ndarray
    recombined: np.ndarray
    events: np.ndarray
    objects: tuple[pl.DataFrame, ...]
    final: tuple[pl.DataFrame, ...]
    draws: np.ndarray
    box: Box
    vacancies: DefectClusters | None
    interstitials: DefectClusters | None
    volume: float

    def _part(self, kind: str, minimum: int) -> tuple[DefectClusters, np.ndarray]:
        """The clusters of a kind, and which of the sizes are of it and large enough."""
        if kind not in _KINDS:
            raise InvalidParameter(f"kind must be one of {_KINDS}, not {kind!r}")
        minimum = _count("minimum", minimum, 1)
        clusters = getattr(self, kind)
        if clusters is None:
            raise InvalidParameter(f"the run had no {kind}")
        signed = -self.sizes if kind == "vacancies" else self.sizes
        return clusters, signed >= minimum

    def density(self, kind: str, minimum: int = 1) -> np.ndarray:
        """Clusters of a kind per volume, the mean of the runs.

        Parameters
        ----------
        kind : str
            ``"vacancies"`` or ``"interstitials"``.
        minimum : int64, optional
            Smallest size counted, such as that of a cluster a microscope can see.
            Default 1.

        Returns
        -------
        numpy.ndarray
            (T,) float64 in 1/Å³.
        """
        here = self._part(kind, minimum)[1]
        return self.counts[:, :, here].sum(axis=2).mean(axis=0) / self.box.volume

    def density_error(self, kind: str, minimum: int = 1) -> np.ndarray:
        """The standard error of ``density``, from how the runs differ.

        Parameters
        ----------
        kind : str
            ``"vacancies"`` or ``"interstitials"``.
        minimum : int64, optional
            Smallest size counted. Default 1.

        Returns
        -------
        numpy.ndarray
            (T,) float64 in 1/Å³, NaN for a single run.
        """
        here = self._part(kind, minimum)[1]
        each = self.counts[:, :, here].sum(axis=2)
        if len(each) == 1:
            return np.full(each.shape[1], np.nan)
        return each.std(axis=0, ddof=1) / math.sqrt(len(each)) / self.box.volume

    def swelling(self, minimum: int = 2) -> np.ndarray:
        """The volume of the clusters of vacancies over that of the crystal, the mean of
        the runs.

        Parameters
        ----------
        minimum : int64, optional
            Smallest size counted. Default 2.

        Returns
        -------
        numpy.ndarray
            (T,) float64, 0.01 for 1 %.
        """
        here = self._part("vacancies", minimum)[1]
        content = (self.counts[:, :, here] @ -self.sizes[here]).mean(axis=0)
        return content * self.volume / self.box.volume

    def mean_radius(self, kind: str, minimum: int = 2) -> np.ndarray:
        """The mean radius of the clusters of a kind in all runs.

        Parameters
        ----------
        kind : str
            ``"vacancies"`` or ``"interstitials"``.
        minimum : int64, optional
            Smallest size counted. Default 2.

        Returns
        -------
        numpy.ndarray
            (T,) float64 in Å, NaN where there is no such cluster.
        """
        clusters, here = self._part(kind, minimum)
        numbers = self.counts[:, :, here].sum(axis=0)
        radii = _radius(clusters, np.abs(self.sizes[here]), self.volume)
        total = numbers.sum(axis=1)
        out = np.full(total.size, np.nan)
        return np.divide(numbers @ radii, total, out=out, where=total > 0)

    def distribution(
        self, kind: str, index: int = -1, bins: int = 20
    ) -> tuple[np.ndarray, np.ndarray]:
        """How the radii of the clusters of a kind are distributed at one time, in all
        runs.

        Parameters
        ----------
        kind : str
            ``"vacancies"`` or ``"interstitials"``.
        index : int64, optional
            Index into ``times``. Default -1, the end.
        bins : int64, optional
            Number of intervals, from the radius of 2 defects to that of the largest
            cluster. Default 20.

        Returns
        -------
        tuple of numpy.ndarray
            (B,) float64 radii in Å in the middle of each interval, and (B,) float64
            clusters per volume and per Å of the radius, in 1/Å⁴.
        """
        clusters, here = self._part(kind, 2)
        bins = _count("bins", bins, 1)
        numbers = self.counts[:, index, here].sum(axis=0)
        sizes = np.abs(self.sizes[here])
        most = max(3, sizes[numbers > 0].max(initial=0) + 1)
        edges = np.linspace(
            *_radius(clusters, np.array([1.999, most]), self.volume), bins + 1
        )
        found, _ = np.histogram(
            _radius(clusters, sizes, self.volume), edges, weights=numbers
        )
        whole = len(self.counts) * self.box.volume
        return (edges[1:] + edges[:-1]) / 2, found / np.diff(edges) / whole

    def production(self, displacements: float) -> tuple[np.ndarray, np.ndarray]:
        """What an event leaves that was annealed alone, as the ``production`` of the
        ``DefectClusters`` of ``cluster_dynamics``: the clusters at the end and those
        absorbed, the mean of the runs.

        Parameters
        ----------
        displacements : float64
            Displaced atoms that the event counts for.

        Returns
        -------
        tuple of numpy.ndarray
            (J,) float64 clusters of 1, ..., J vacancies per displaced atom, and the same
            for interstitials.
        """
        count = _number("displacements", displacements)
        left = (self.counts[:, -1] + self.absorbed[:, -1]).mean(axis=0) / count
        out = []
        for sign in (-1, 1):
            here = (self.sizes * sign > 0) & (left > 0)
            sizes = np.abs(self.sizes[here])
            made = np.zeros(sizes.max(initial=0))
            made[sizes - 1] = left[here]
            out.append(made)
        return out[0], out[1]

    def system(self, index: int = -1) -> System:
        """The objects of the first run at one time as a system, to draw or to write.

        Parameters
        ----------
        index : int64, optional
            Index into ``times``. Default -1, the end.

        Returns
        -------
        System
            One particle for each object, of ``type`` 1 for vacancies and 2 for
            interstitials, with the columns ``size`` (int32, defects, without a sign) and
            ``radius`` (float64, Å, that of a sphere of their volume).
        """
        table = self.objects[index]
        size = table["size"].to_numpy()
        volume = 3 * np.abs(size) * self.volume / (4 * np.pi)
        return System(
            table.select(_PLACES).to_numpy(),
            self.box,
            types=np.where(size < 0, 1, 2).astype(np.int32),
        ).with_columns(size=np.abs(size), radius=np.cbrt(volume))

    def loops(self, index: int = -1) -> tuple[np.ndarray, ...]:
        """The dislocation loops of the first run at one time as circles, the ``lines`` of
        ``mdapy.visualization.render``.

        Parameters
        ----------
        index : int64, optional
            Index into ``times``. Default -1, the end.

        Returns
        -------
        tuple of numpy.ndarray
            Of each loop the (41, 3) float64 points in Å of its line, the last one the
            first, none where clusters are spheres.
        """
        table = self.objects[index]
        if _NORMALS[0] not in table.columns:
            return ()
        table = table.filter(pl.any_horizontal(pl.col(_NORMALS) != 0))
        angle = np.linspace(0, 2 * np.pi, 41)[:, None]
        out = []
        for row in table.iter_rows(named=True):
            normal = np.array([row[name] for name in _NORMALS])
            across = np.cross(normal, np.eye(3)[np.abs(normal).argmin()])
            across /= np.linalg.norm(across)
            clusters = self.vacancies if row["size"] < 0 else self.interstitials
            radius = _radius(clusters, np.abs(row["size"]), self.volume)
            circle = np.cos(angle) * across + np.sin(angle) * np.cross(normal, across)
            out.append(np.array([row[name] for name in _PLACES]) + radius * circle)
        return tuple(out)


def _sides(box: Any, thickness: Any) -> tuple[np.ndarray, bool]:
    count = 3 if thickness is None else 2
    try:
        sides = [_number("box", side) for side in box]
    except TypeError:
        sides = []
    if len(sides) != count:
        raise InvalidParameter(
            f"box must be the {count} sides in Å"
            + (" besides the thickness" if count == 2 else "")
            + f", not {box!r}"
        )
    if thickness is not None:
        sides.append(_number("thickness", thickness))
    return np.array(sides), thickness is not None


class _Model:
    """The kernel's model of a set of parameters."""

    def __init__(
        self,
        vacancies: DefectClusters | None,
        interstitials: DefectClusters | None,
        *,
        sides: np.ndarray,
        film: bool,
        volume: float,
        contact: float,
        recombination_distance: float,
        lines: tuple[float, float],
        source: DamageEvents | None,
    ):
        self.kinds = (vacancies, interstitials)
        self.volume = volume
        self.atoms = sides.prod() / volume
        present = [c for c in self.kinds if c is not None]
        if not any(c.barriers.size for c in present):
            raise InvalidParameter("no cluster is mobile: give barriers")
        widest = max(1.0, *(f for c in present for f in c.efficiency))
        beyond = max(contact, recombination_distance) / 2
        room = sides[: 2 if film else 3].min() / 8
        kinds, self.largest, self.__energies = [], [0, 0], [np.empty(0)] * 2
        for k, clusters in enumerate(self.kinds):
            if clusters is None:
                kinds.append(
                    _core.calculators.ObjectKind(
                        energies=[],
                        prefactors=[],
                        barriers=[],
                        burgers=0.0,
                        efficiency=(1.0, 1.0),
                        lines=0.0,
                        production=[],
                    )
                )
                continue
            sizes = np.arange(1.0, min(clusters.largest, _LARGEST) + 1)
            outer = np.maximum(
                _radius(clusters, sizes, volume),
                np.cbrt(3 * sizes * volume / (4 * np.pi)),
            )
            outer = np.maximum.accumulate(widest * (outer + beyond))
            fits = int((outer <= room).sum())
            least = max(clusters.barriers.size, clusters.production.size, 1)
            if fits < least:
                raise InvalidParameter(
                    f"the box is too small for clusters of {least} {_KINDS[k]}: its "
                    f"periodic sides must be at least {8 * outer[least - 1]:.4g} Å"
                )
            self.largest[k] = fits
            self.__energies[k] = _energies(clusters, sizes[:fits])
            kinds.append(
                _core.calculators.ObjectKind(
                    energies=self.__energies[k],
                    prefactors=clusters.prefactors * 1e12,  # from Å²/ps
                    barriers=clusters.barriers,
                    burgers=clusters.burgers or 0.0,
                    efficiency=clusters.efficiency,
                    lines=lines[k],
                    production=clusters.production,
                )
            )
        starts, places, sizes = [], np.empty((0, 3)), np.empty(0, np.int32)
        self.hit = 1.0  # displaced atoms of one event
        if source is not None:
            self.hit = source.displacements
            places = np.concatenate([event[0] for event in source.events])
            sizes = np.concatenate([event[1] for event in source.events])
            starts = np.cumsum([0] + [len(event[1]) for event in source.events])
            self.check("source", sizes)
            width = max(np.ptp(event[0], axis=0).max() for event in source.events)
            if width >= 8 * room:
                raise InvalidParameter(
                    f"an event of the source is {width:.4g} Å wide, more than the box"
                )
        self.__model = _core.calculators.ObjectModel(
            sides=tuple(sides),
            film=film,
            volume=volume,
            contact=contact,
            recombination=recombination_distance,
            vacancies=kinds[0],
            interstitials=kinds[1],
            starts=starts,
            places=places,
            sizes=sizes,
        )

    def check(self, name: str, sizes: np.ndarray) -> None:
        for sign, kind, most in zip((-1, 1), _KINDS, self.largest):
            found = int((sizes * sign).max(initial=0))
            if found > most:
                raise InvalidParameter(
                    f"{name} has a cluster of {found} {kind}, and the largest here is "
                    f"{most}: give the {kind}, a larger largest or a larger box"
                )

    def box(self, seed: int, run: int, draws: ArrayLike) -> Any:
        return _core.calculators.ObjectBox(
            self.__model, seed, run, int(draws[0]), int(draws[1])
        )

    def energy(self, duration: float, temperature: float) -> float:
        """The largest activation energy in eV of the rates that count within a time at
        a temperature that is not exceeded."""
        beta = 1 / (units.BOLTZMANN * temperature)
        most = 0.0
        for clusters, energies in zip(self.kinds, self.__energies):
            if clusters is None:
                continue
            jump = clusters.prefactors * 1e12 * duration
            counts = jump * np.exp(-clusters.barriers * beta) > 1e-3
            most = max(most, clusters.barriers[counts].max(initial=0))
            for m, barrier in enumerate(clusters.barriers):
                bound = energies[m] + energies[: energies.size - m - 1]
                bound = bound - energies[m + 1 :]
                least = bound + clusters.barriers.min()
                counts = jump.max() * np.exp(-least * beta) > 1e-3
                most = max(
                    most, (bound + clusters.barriers.max())[counts].max(initial=0)
                )
        return most

    def parts(self, duration: float, ends: tuple[float, float], rate: float) -> Any:
        """(P, 8) the duration, the events of damage per s, and the temperatures as 1/kT
        in 1/eV with their weights, of each part of a stretch of time."""
        first, last = ends
        cuts = np.array([0.0, 1.0])
        if first != last:
            change = abs(1 / first - 1 / last) / units.BOLTZMANN
            count = math.ceil(self.energy(duration, max(ends)) * change / _CHANGE) + 1
            cuts = 1 / np.linspace(1 / first, 1 / last, count + 1)
            cuts = (cuts - first) / (last - first)
            cuts[0], cuts[-1] = 0.0, 1.0
        length = np.diff(cuts)
        nodes = first + (last - first) * (cuts[:-1, None] + length[:, None] * _NODES)
        out = np.empty((length.size, 8))
        out[:, 0] = duration * length
        out[:, 1] = rate * self.atoms / self.hit
        out[:, 2:5] = 1 / (units.BOLTZMANN * nodes)
        out[:, 5:] = _WEIGHTS
        return out


def _start(
    initial: Any, model: _Model, sides: np.ndarray, film: bool, runs: int, seed: int
) -> tuple[list, np.ndarray]:
    """The places, sizes and normals of the objects of each run, and its draws."""
    none = (np.empty((0, 3)), np.empty(0, np.int32), np.empty((0, 3)))
    draws = np.zeros((runs, 2), np.int64)
    if initial is None:
        return [none] * runs, draws
    if isinstance(initial, ObjectMonteCarloResult):
        before = np.diag(initial.box.matrix)
        if len(initial.final) != runs or not np.array_equal(before, sides):
            raise InvalidParameter(
                f"initial is a result of {len(initial.final)} runs in a box of "
                f"{before.tolist()} Å: give the same runs and box"
            )
        start = []
        for table in initial.final:
            place = table.select(_PLACES).to_numpy()
            flat = _NORMALS[0] in table.columns
            normal = table.select(_NORMALS).to_numpy() if flat else np.zeros_like(place)
            size = table["size"].to_numpy()
            model.check("initial", size)
            start.append((place, size, normal))
        return start, initial.draws
    if isinstance(initial, Mapping):
        numbers = {}
        for size, value in initial.items():
            known = isinstance(size, (int, np.integer)) and not isinstance(size, bool)
            if not known or size == 0:
                raise InvalidParameter(
                    "the sizes of initial must be whole numbers, n for interstitials and "
                    f"-n for vacancies, not {size!r}"
                )
            value = _number(f"initial[{size}]", value, zero=True)
            numbers[int(size)] = round(value * model.atoms)
        sizes = np.repeat(np.array(list(numbers), np.int32), list(numbers.values()))
        model.check("initial", sizes)
        start = []
        for run in range(runs):
            random = np.random.default_rng([seed, run])
            places = random.random((sizes.size, 3)) * sides
            start.append((places, sizes, np.zeros_like(places)))
        return start, draws
    places, sizes = _defects("initial", initial)
    model.check("initial", sizes)
    if film and not ((places[:, 2] > 0) & (places[:, 2] < sides[2])).all():
        raise InvalidParameter(f"z of initial must lie within the {sides[2]:g} Å")
    for k in range(2 if film else 3):
        places[:, k] %= sides[k]
    return [(places, sizes, np.zeros_like(places))] * runs, draws


def _table(box: Any, flat: bool) -> pl.DataFrame:
    places, sizes, normals = box.objects()
    columns = dict(zip(_PLACES, places.T)) | {"size": sizes}
    if flat:
        columns |= dict(zip(_NORMALS, normals.T))
    return pl.DataFrame(columns)


def _count_sizes(rows: list[tuple[np.ndarray, np.ndarray]], sizes: np.ndarray) -> Any:
    out = np.zeros((len(rows), sizes.size), np.int64)
    for row, (size, number) in zip(out, rows):
        row[np.searchsorted(sizes, size)] = number
    return out


def _absorbed(box: Any) -> tuple[np.ndarray, np.ndarray]:
    gone = [box.absorbed(0)[::-1], box.absorbed(1)]
    sizes = np.concatenate([np.arange(-gone[0].size, 0), 1 + np.arange(gone[1].size)])
    number = np.concatenate(gone)
    return sizes[number > 0], number[number > 0]


def object_monte_carlo(
    vacancies: DefectClusters | None,
    interstitials: DefectClusters | None,
    stages: Stage | Sequence[Stage],
    *,
    volume: float,
    box: Sequence[float],
    contact: float = 0.0,
    recombination_distance: float = 0.0,
    dislocation_density: float = 0.0,
    dislocation_efficiency: tuple[float, float] = (1.0, 1.0),
    thickness: float | None = None,
    source: DamageEvents | None = None,
    initial: Any = None,
    times: ArrayLike | None = None,
    runs: int = 4,
    seed: int = 0,
    log: Any = None,
    progress: Callable[[int, int], Any] | None = None,
    cancel: CancelToken | None = None,
) -> ObjectMonteCarloResult:
    """Follow vacancies, interstitials and their clusters, each at its place in a box,
    under irradiation or during annealing.

    Parameters
    ----------
    vacancies : DefectClusters or None
        Vacancies and their clusters, None for none.
    interstitials : DefectClusters or None
        Interstitials and their clusters, None for none.
    stages : Stage or sequence of Stage
        Duration, temperature and dose rate of each part of the history.
    volume : float64
        Volume of an atom in Å³.
    box : sequence of float64
        The three sides in Å of the periodic box, or with ``thickness`` the two sides
        along x and y.
    contact : float64, optional
        Distance in Å between the surfaces of two objects at which they react.
        Default 0.
    recombination_distance : float64, optional
        Distance in Å within which a vacancy and an interstitial recombine by themselves,
        the least distance of reaction between opposite objects. Default 0.
    dislocation_density : float64, optional
        Length of dislocations per volume in 1/Å²; 1e14 m⁻² is 1e-6. They have no place
        and take mobile objects anywhere. Default 0.
    dislocation_efficiency : tuple of float64, optional
        Efficiency with which dislocations absorb vacancies and interstitials.
        Default (1.0, 1.0).
    thickness : float64, optional
        Thickness in Å along z of a film whose two surfaces absorb mobile objects.
        Default none, periodic along z.
    source : DamageEvents, optional
        Events of damage. Default None, where the ``production`` of the clusters is made
        at random places far from each other.
    initial : mapping of int64 to float64, tuple or ObjectMonteCarloResult, optional
        Objects at the start of every run: objects per atom by signed size at random
        places, such as ``{-1: 1e-5}`` for vacancies; or a pair of (K, 3) float64 places
        in Å and (K,) int32 signed sizes, such as a cascade; or a former result to go on
        from, in the same box with as many runs. Default the perfect crystal.
    times : array_like, optional
        (T,) float64 times in s from the start at which the state is kept, besides
        the start and the end of each stage. Default 60 in each stage, from a millionth of
        its duration in equal ratios, or in equal steps where the temperature changes.
    runs : int64, optional
        Number of independent runs, over which the results are averaged; as many threads
        are used at most. Default 4.
    seed : int64, optional
        Seed of the random numbers, not negative: the same seed, the same result.
        Default 0.
    log : str, os.PathLike or stream, optional
        Writes a row for each saved time, the mean numbers in a box, to this file, which
        it overwrites, or to this stream. Default None, writing none.
    progress : callable, optional
        Called as ``progress(done, total)`` with the saved times of all runs.
    cancel : CancelToken, optional
        Stops the run, which raises ``mdapy.errors.Cancelled``.

    Returns
    -------
    ObjectMonteCarloResult
        Objects of each size at each time, and their places in the first run.

    Raises
    ------
    mdapy.errors.InvalidParameter
        For values that do not fit each other, or a box that is too small.
    mdapy.errors.CalculationFailed
        If a cluster outgrows the largest size, or a quarter of the box.
    mdapy.errors.Cancelled
        If cancelled.

    Warns
    -----
    UserWarning
        If all boxes together hold fewer than ten objects on average.
    """
    stages = _history(vacancies, interstitials, stages)
    irradiated = any(stage.dose_rate for stage in stages)
    if source is None:
        if irradiated:
            _check_production(vacancies, interstitials)
    elif not isinstance(source, DamageEvents):
        raise InvalidParameter("source must be a DamageEvents or None")
    elif not irradiated:
        raise InvalidParameter("a source needs a Stage with a dose_rate")
    saved = _saved_times(stages, times)
    runs, seed = _count("runs", runs, 1), _count("seed", seed, 0)
    if seed >= 2**64:
        raise InvalidParameter("seed must be below 2^64")
    sides, film = _sides(box, thickness)
    density = _number("dislocation_density", dislocation_density, zero=True)
    volume = _number("volume", volume)
    model = _Model(
        vacancies,
        interstitials,
        sides=sides,
        film=film,
        volume=volume,
        contact=_number("contact", contact, zero=True),
        recombination_distance=_number(
            "recombination_distance", recombination_distance, zero=True
        ),
        lines=tuple(
            density * f for f in _two("dislocation_efficiency", dislocation_efficiency)
        ),
        source=source,
    )
    start, draws = _start(initial, model, sides, film, runs, seed)
    boxes = [model.box(seed, run, draws[run]) for run in range(runs)]
    for one, state in zip(boxes, start):
        one.add(*state)
    flat = any(c is not None and c.shape == "loop" for c in (vacancies, interstitials))
    token = _native_token(cancel)
    clock, dose, temperature = [0.0], [0.0], [stages[0]._ends[0]]
    objects, counts, gone, tallies = [], [], [], []
    total = runs * sum(len(here) for here in saved)

    def keep() -> None:
        tables = [one.objects() for one in boxes]
        objects.append(_table(boxes[0], flat))
        counts.append([np.unique(t[1], return_counts=True) for t in tables])
        gone.append([_absorbed(one) for one in boxes])
        tallies.append([one.tally for one in boxes])
        size = np.concatenate([t[1] for t in tables])
        found = [(size == -1), (size < -1), (size == 1), (size > 1)]
        writer.row(
            clock[-1],
            dose[-1],
            temperature[-1],
            *(float(f.sum()) / runs for f in found),
            np.mean([t[2] for t in tallies[-1]]),
            np.mean([t[0] for t in tallies[-1]]),
        )

    writer = _Log(log)
    try:
        if writer.on:
            writer.title("object kinetic Monte Carlo")
            writer.comment(
                f"box {' x '.join(f'{s:g}' for s in sides)} Å"
                + (", a film" if film else "")
                + f", {model.atoms:.4g} atoms, {runs} runs, seed {seed}",
                "largest clusters: "
                + ", ".join(f"{n} {k}" for n, k in zip(model.largest, _KINDS)),
                f"machine: {_machine()}",
                "numbers in one box, the mean of the runs",
                "",
            )
            writer.columns(_COLUMNS)
        keep()
        for stage, here in zip(stages, saved):
            first, last = stage._ends
            begun, before = (clock[-1], dose[-1]), 0.0
            for end in here:
                done = (len(objects) - 1) * runs
                shown = None
                if progress is not None:

                    def shown(now: int, _: int, done: int = done) -> None:
                        progress(done + now, total)

                ends = [
                    first + (last - first) * (t / stage.duration) for t in (before, end)
                ]
                good = _core.calculators.run_boxes(
                    boxes,
                    model.parts(end - before, ends, stage.dose_rate),
                    shown,
                    token,
                )
                if not good:
                    raise CalculationFailed(
                        f"a cluster outgrew the largest size, {model.largest[0]} vacancies "
                        f"or {model.largest[1]} interstitials, before "
                        f"{begun[0] + end:.6g} s: give a larger largest, or a larger box, "
                        "of whose sides a cluster may take a quarter"
                    )
                clock.append(begun[0] + end)
                dose.append(begun[1] + stage.dose_rate * end)
                temperature.append(ends[1])
                before = end
                keep()
    finally:
        writer.close()
    sizes = np.unique(
        np.concatenate([row[0] for rows in counts + gone for row in rows] + [[]])
    ).astype(np.int64)
    found = np.stack([_count_sizes(rows, sizes) for rows in counts], axis=1)
    table = np.array(tallies, np.int64).transpose(1, 0, 2)  # by run and time
    mean = found.sum(axis=(0, 2)).mean()
    if irradiated and mean < _FEW:
        warnings.warn(
            f"the {runs} boxes hold {mean:.1f} objects on average: take larger ones, more "
            "runs, or cluster_dynamics",
            UserWarning,
            stacklevel=2,
        )
    return ObjectMonteCarloResult(
        times=np.array(clock),
        doses=np.array(dose),
        temperatures=np.array(temperature),
        sizes=sizes,
        counts=found,
        absorbed=np.stack([_count_sizes(rows, sizes) for rows in gone], axis=1),
        produced=table[:, :, 3:5].copy(),
        recombined=table[:, :, 2].copy(),
        events=table[:, -1, 0].copy(),
        objects=tuple(objects),
        final=tuple(_table(one, flat) for one in boxes),
        draws=np.array([(one.blocks, one.tally[1]) for one in boxes], np.int64),
        box=Box(np.diag(sides), pbc=(True, True, not film)),
        vacancies=vacancies,
        interstitials=interstitials,
        volume=volume,
    )
