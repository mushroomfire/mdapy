# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The free energy along a path between two states at a temperature, and the
rate of the event, with everything anharmonic: averages of the force in planes
across the path, as Swinburne and Marinica (2018), the density of the initial
state at its plane from free dynamics, and the trajectories that cross the
plane at the top more than once counted off.

With X(s) the path, s its length, n = dX/ds, k = dn/ds and u = x - X(s), the
plane of s is n.u = 0, and the integral of exp(-V/kT) over it, Z(s), changes as

    d(-kT ln Z)/ds = < (n.grad V) (1 - k.u) >,

whatever the path. The flux through a plane over the population of the initial
state is sqrt(kT sum(n_i^2/m_i) / 2 pi) Z(s) / Z_A, and Z(0) / Z_A is the density
of q = n(0).(x - X(0)) at q = 0 in the initial state."""

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from mdapy import units
from mdapy.calculators._base import Calculator
from mdapy.calculators._lammps import LAMMPS
from mdapy.core._together import together
from mdapy.core.box import Box
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import CancelToken
from mdapy.errors import CalculationFailed, Cancelled, InvalidParameter
from mdapy.fitting._spline import Spline
from mdapy.neighbor import NeighborList
from mdapy.properties._phonons import _masses
from mdapy.simulation import _domain
from mdapy.simulation._log import _apart, _Log, _machine, _on_gpu
from mdapy.simulation._neb import NEBResult
from mdapy.simulation._spins import sources
from mdapy.simulation._tube import _dot, _flight, _Tube

_KB = units.BOLTZMANN
_FRICTION = 10.0  # 1/ps, of the Langevin dynamics
_WARM = 2.0  # ps before the averages begin
_EVERY = 5  # steps between two values of the force
_PIECE = 1.0  # ps, of the pieces the errors come from
_LONG = 4  # pieces of a long one, to see whether they are independent
_FREE = 5  # free runs of the initial state, each as long as that of a plane
_BETWEEN = 0.5  # ps between two states whose trajectories are followed
_CHAINS = 10  # independent runs at the top that these states come from
_LIMIT = 4.0  # ps after which a trajectory counts as going nowhere
_FINE = 10  # points of the profile for each step between planes
_REFUSED = 0.002  # the part of the steps refused from which to warn
# the radius of the tube, of the shortest distance between two atoms: an atom
# halfway to a place beside its own has left for it, and the atoms are then in
# another state, which the initial state must not count
_TUBE = 0.5

_LOG_COLUMNS = (
    ("distance", "{:.4f}", 10),
    ("mean_force", "{:.5f}", 12),
    ("error", "{:.5f}", 10),
    ("refused", "{:.5f}", 10),
)


@dataclass(frozen=True)
class FreeEnergyBarrier(Result):
    """The free energy along a path at a temperature, and the rate.

    Attributes
    ----------
    temperature : float64
        The temperature in K.
    barrier : float64
        The free energy at the top of the profile less that at the initial
        state, in eV. The rate is not an attempt frequency times its
        exponential: see ``rate``.
    barrier_error : float64
        The standard error of ``barrier``, in eV.
    rate : float64
        The rate of the event in 1/s, for this one path: that of transition
        state theory times ``transmission``, where it was computed.
    rate_error : float64
        The standard error of ``rate``, in 1/s.
    transition_state_rate : float64
        The rate of transition state theory in 1/s, which counts every
        crossing of the plane at the top as an event.
    transmission : float64 or None
        The part of the crossings that are events; None with
        ``recrossing=0``.
    transmission_error : float64 or None
        The standard error of ``transmission``.
    top : float64
        The distance along the path of the plane at the top, in Å.
    start_density : float64
        The density of the initial state at its plane, in 1/Å.
    start_density_error : float64
        The standard error of ``start_density``, in 1/Å.
    distances : numpy.ndarray
        (M,) float64 distances along the path, in Å, over all atoms.
    free_energy : numpy.ndarray
        (M,) float64 free energy at ``distances`` less that at the initial
        state, in eV.
    free_energy_error : numpy.ndarray
        (M,) float64 standard error of ``free_energy``, in eV.
    energy : numpy.ndarray
        (M,) float64 potential energy of the path itself at ``distances``
        less that at its start, in eV.
    planes : numpy.ndarray
        (P,) float64 distances along the path of the planes, in Å.
    mean_force : numpy.ndarray
        (P,) float64 slope of the free energy at the planes, in eV/Å.
    mean_force_error : numpy.ndarray
        (P,) float64 standard error of ``mean_force``, in eV/Å.
    refused : numpy.ndarray
        (P,) float64 part of the steps in each plane that would have taken an
        atom out of the tube.
    tube : float64
        The radius of the tube in Å.
    """

    temperature: float
    barrier: float
    barrier_error: float
    rate: float
    rate_error: float
    transition_state_rate: float
    transmission: float | None
    transmission_error: float | None
    top: float
    start_density: float
    start_density_error: float
    distances: np.ndarray
    free_energy: np.ndarray
    free_energy_error: np.ndarray
    energy: np.ndarray
    planes: np.ndarray
    mean_force: np.ndarray
    mean_force_error: np.ndarray
    refused: np.ndarray
    tube: float


class _Path:
    """A smooth curve through images, (M, N, 3), by its length."""

    def __init__(self, images: np.ndarray):
        steps = np.diff(images, axis=0)
        chords = np.sqrt((steps * steps).sum(axis=(1, 2)))
        if not (chords > 1e-6).all():
            raise InvalidParameter("two consecutive images of the path are the same")
        self.__shape = images.shape[1:]
        t = np.append(0.0, np.cumsum(chords))
        self.__curve = Spline(t, images.reshape(len(images), -1))
        # its length up to each value of the parameter, by Gauss's three points
        fine = np.linspace(0.0, t[-1], 100 * len(images))
        half = 0.5 * (fine[1] - fine[0])
        middle = fine[:-1] + half
        length = np.zeros(len(middle))
        for at, weight in ((-math.sqrt(0.6), 5), (0.0, 8), (math.sqrt(0.6), 5)):
            d = self.__curve(middle + at * half, 1)
            length += weight / 9 * half * np.sqrt(np.einsum("ij,ij->i", d, d))
        self.__lengths = np.append(0.0, np.cumsum(length))
        self.__fine = fine
        self.length = float(self.__lengths[-1])

    def __call__(self, s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(N, 3) each: the place at a length, the direction of the path there
        and how it turns, 1/Å."""
        t = np.interp(s, self.__lengths, self.__fine)
        x, d, dd = (self.__curve(t, k) for k in (0, 1, 2))
        speed = math.sqrt(float(np.einsum("i,i->", d, d)))
        n = d / speed
        turn = (dd - n * np.einsum("i,i->", n, dd)) / speed**2
        return (
            x.reshape(self.__shape), n.reshape(self.__shape), turn.reshape(self.__shape)
        )  # fmt: skip


def _error(values: np.ndarray) -> float:
    """The standard error of the mean of independent values."""
    return float(values.std(ddof=1)) / math.sqrt(len(values))


def _pieces(values: np.ndarray, size: int) -> np.ndarray:
    """The means of consecutive pieces of a series."""
    count = len(values) // size
    return values[: count * size].reshape(count, size).mean(axis=1)


def _density(q: np.ndarray, slope: np.ndarray, kt: float, width: float) -> np.ndarray:
    """What averages to the density of q at 0, for states with the slope of the
    energy along q: for a function g that jumps by 1 at 0, the mean of g' +
    (density at 0) is that of g slope / kT; g falls to 0 over the width."""
    near = np.abs(q) < width
    g = 0.5 * np.sign(q) * (1.0 - np.abs(q) / width) * near
    return g * slope / kt + near / (2.0 * width)


def _images(path: Any) -> list[System]:
    images = list(path.images) if isinstance(path, NEBResult) else path
    if (
        not isinstance(images, Sequence)
        or len(images) < 3
        or not all(isinstance(image, System) for image in images)
    ):
        raise InvalidParameter(
            "path must be what neb returns or a sequence of 3 or more System"
        )
    images = list(images)
    first = images[0]
    for image in images[1:]:
        if len(first) != len(image) or any(
            first.table[name].to_list() != image.table[name].to_list()
            for name in ("element", "type")
            if name in first.table.columns and name in image.table.columns
        ):
            raise InvalidParameter("the images need the same atoms in the same order")
        if not (
            np.allclose(first.box.matrix, image.box.matrix, rtol=0, atol=1e-8)
            and np.array_equal(first.box.pbc, image.box.pbc)
        ):
            raise InvalidParameter(
                "the images need the same box: a path whose box changes is not "
                "supported"
            )
    return images


def _in_box(images: list[System], box: Box | None, held: bool) -> tuple[System, Any]:
    """The first image in the box, and the positions of all there, (M, N, 3),
    continuous along the path and, unless atoms are held, with one center."""
    old = images[0].box
    new = old if box is None else box
    if not isinstance(new, Box) or not np.array_equal(new.pbc, old.pbc):
        raise InvalidParameter(
            "box must be a Box, periodic in the directions of that of the path"
        )
    inverse = np.linalg.inv(old.matrix)
    f = np.stack([(image["positions"] - old.origin) @ inverse for image in images])
    steps = np.diff(f, axis=0)
    steps -= np.where(old.pbc, np.round(steps), 0.0)
    f[1:] = f[0] + np.cumsum(steps, axis=0)
    x = f @ new.matrix + new.origin
    if not held:
        centers = x.mean(axis=1, keepdims=True)
        x += centers[:1] - centers
    return images[0].with_box(new).with_columns(positions=x[0]), x


def _shortest(system: System) -> float:
    """The distance of the closest two atoms, in Å."""
    cutoff = 3.0
    while cutoff < 20.0:
        distances = NeighborList.build(system, cutoff).distances
        if len(distances):
            return float(np.min(distances))
        cutoff *= 1.5
    raise InvalidParameter("no two atoms are within 15 Å: give tube")


def free_energy_barrier(
    path: NEBResult | Sequence[System],
    calculator: Calculator,
    temperature: float,
    *,
    box: Box | None = None,
    planes: int = 20,
    time: float = 40.0,
    recrossing: int = 200,
    tube: float | None = None,
    timestep: float = 0.002,
    seed: int = 0,
    log: Any = None,
    progress: Callable[[int, int], Any] | None = None,
    cancel: CancelToken | None = None,
    comm: Any = None,
) -> FreeEnergyBarrier:
    """The free energy along a path between two states at a temperature and
    the rate of the event, such as the jump of a vacancy, from molecular
    dynamics in planes across the path.

    Parameters
    ----------
    path : NEBResult or sequence of System
        The path: what ``neb`` returns, or 3 or more images in order, the
        first the initial state; of one box, with an ``element`` or a
        ``mass`` column. Components that a ``movable`` column holds stay in
        place.
    calculator : Calculator
        Computes the energy and the forces.
    temperature : float64
        The temperature in K.
    box : Box, optional
        The box at the temperature, such as the mean box of a run at constant
        pressure: the path is strained into it. Default None, the box of the
        path.
    planes : int32, optional
        Number of planes, at even distances from the first image to the last.
        Default 20.
    time : float64, optional
        Time in ps of the averages in each plane, after 2 ps to warm up.
        Five free runs of the initial state take the same time each. Default
        40.
    recrossing : int32, optional
        Number of crossings of the plane at the top whose trajectories are
        followed both ways, to count off those that are no event. 0 leaves
        this out: ``rate`` is then that of transition state theory. Default
        200.
    tube : float64, optional
        The farthest an atom may be from its place on the path, in Å.
        Default None: half the distance of the closest two atoms of the
        initial state.
    timestep : float64, optional
        Time step in ps. Default 0.002.
    seed : int32, optional
        Seed of the random numbers; the result does not depend on the number
        of processes. Default 0.
    log : str, os.PathLike or stream, optional
        Writes the planes and the results to this file, which it overwrites,
        or to this stream. Default None.
    progress : callable, optional
        Called as ``progress(done, total)`` with the parts of the work done
        by this process.
    cancel : CancelToken, optional
        Cancels the calculation from another thread.
    comm : mpi4py communicator, optional
        The processes that share the planes. Default None: every process that
        MPI started.

    Returns
    -------
    FreeEnergyBarrier
        The profile, the barrier and the rate, with their errors.

    Raises
    ------
    InvalidParameter
        For invalid options, images that differ in their atoms or their box,
        fewer than two periodic directions without held atoms, atoms that have
        neither a mass nor an element, a calculator
        that does not compute energies and forces, or that moves magnetic
        moments.
    CalculationFailed
        If the free energy is highest at an end of the path, no trajectory
        through the top joins the two states, or a force is not finite.
    Cancelled
        If cancelled.
    """
    images = _images(path)
    for name, value in (("temperature", temperature), ("time", time),
                        ("timestep", timestep), ("tube", 1.0 if tube is None else tube)):  # fmt: skip
        if not (value > 0 and math.isfinite(value)):
            raise InvalidParameter(f"{name} must be positive, not {value!r}")
    for name, value, least in (("planes", planes, 5), ("recrossing", recrossing, 0)):
        if isinstance(value, bool) or int(value) != value or value < least:
            raise InvalidParameter(f"{name} must be an integer of {least} or more")
    if time < 2 * _LONG * _PIECE:
        raise InvalidParameter(
            f"time must be {2 * _LONG * _PIECE:g} ps or more, for the errors"
        )
    if not isinstance(calculator, Calculator) or not (
        {"energy", "forces"} <= set(calculator.implemented)
    ):
        raise InvalidParameter(
            f"{type(calculator).__name__} does not compute energies and forces"
        )
    if sources(calculator):
        raise InvalidParameter(
            "free_energy_barrier does not move magnetic moments: give a potential "
            "without them"
        )
    first = images[0]
    movable = None
    if "movable" in first.table.columns:
        movable = np.asarray(first["movable"], dtype=bool)
        movable = None if movable.all() else movable
    if movable is None and np.count_nonzero(first.box.pbc) < 2:
        raise InvalidParameter(
            "atoms that are periodic in fewer than two directions turn as a whole: "
            "hold some with a movable column"
        )
    masses = _masses(first)
    system, x = _in_box(images, box, movable is not None)
    if movable is not None and not np.allclose(
        x[:, ~movable], x[0, ~movable], atol=1e-6
    ):
        raise InvalidParameter("atoms that movable holds move along the path")
    radius = _TUBE * _shortest(system) if tube is None else float(tube)
    comm = _domain.resolved(comm)
    if (
        comm is not None
        and isinstance(calculator, LAMMPS)
        and calculator._mpi
        and _domain.resolved(calculator.comm) is not None
    ):
        raise InvalidParameter(
            "the processes share the planes, each computing its own: give the LAMMPS "
            "calculator comm=MPI.COMM_SELF"
        )
    _apart(log, calculator)
    _domain.agree(comm, "the path or the options of free_energy_barrier",
                  *_domain.of_system(system), x, temperature, planes, time, recrossing,
                  radius, timestep, seed, type(calculator).__name__)  # fmt: skip
    work = _Work(
        calculator, system, x, masses, movable, float(temperature), radius,
        float(timestep), float(time), int(seed), comm, progress, cancel,
    )  # fmt: skip
    writer = _Log(log, active=comm is None or comm.Get_rank() == 0)
    try:
        if writer.on:
            gpu = _on_gpu(calculator)
            writer.title("free energy along a path")
            writer.comment(
                f"{len(system)} atoms, {temperature:g} K, {len(images)} images, length "
                f"{work.path.length:.4f} Å",
                f"potential: {calculator!r}",
                *([f"GPU: {gpu}"] if gpu is not None else []),
                f"machine: {_machine()}",
                f"{planes} planes of {time:g} ps, time step {timestep:g} ps, tube "
                f"{radius:.3f} Å, seed {seed}",
                "",
            )
        with together(comm):
            return work.run(int(planes), int(recrossing), writer)
    finally:
        writer.close()


class _Work:
    """A calculation of free_energy_barrier: its parts, shared among the
    processes, part k on process k modulo their number, each with random
    numbers of its own."""

    def __init__(
        self, calculator, system, x, masses, movable, temperature, radius, timestep,
        time, seed, comm, progress, cancel,
    ):  # fmt: skip
        self.calculator, self.system = calculator, system
        self.path = _Path(x)
        self.masses, self.movable = masses, movable
        self.temperature, self.kt = temperature, _KB * temperature
        self.radius, self.timestep = radius, timestep
        self.piece = max(1, round(_PIECE / (_EVERY * timestep)))  # values
        self.pieces = int(time / _PIECE + 1e-9)
        self.warm = round(_WARM / timestep)
        self.seed = seed
        self.comm = comm
        self.progress, self.cancel = progress, cancel
        self.done = self.total = 0

    def _part(self) -> None:
        if self.cancel is not None and self.cancel.cancelled:
            raise Cancelled("free_energy_barrier was cancelled")
        self.done += 1
        if self.progress is not None:
            self.progress(min(self.done, self.total), self.total)

    def _shared(self, count: int, compute: Callable[[int], Any], report=None) -> list:
        """compute(k) of each k below count, each on one process, and then on
        all."""
        comm = self.comm
        rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
        out: list[Any] = [None] * count
        for k in range(count):
            if k % size == rank:
                out[k] = compute(k)
                if report is not None and size == 1:
                    report(out[k])
        if comm is not None:
            for part in comm.allgather({k: out[k] for k in range(rank, count, size)}):
                for k, value in part.items():
                    out[k] = value
            if report is not None and size > 1:
                for value in out:
                    report(value)
        return out

    def _tube(self, place, normal, seed: int, before=None) -> _Tube:
        return _Tube(
            self.calculator, self.system.table, self.system.box, self.masses, place,
            movable=self.movable, normal=normal, before=before, radius=self.radius,
            temperature=self.temperature, timestep=self.timestep, friction=_FRICTION,
            seed=seed,
        )  # fmt: skip

    def _series(self, tube: _Tube, value: Callable[[], Any]) -> np.ndarray:
        """A value every few steps, after the warming."""
        tube.advance(self.warm)
        tube.refused = 0
        rows = []
        for _ in range(self.pieces):
            self._part()
            for _ in range(self.piece):
                tube.advance(_EVERY)
                rows.append(value())
        return np.array(rows)

    def _plane(self, s: float, seed: int) -> dict[str, Any]:
        """The averages in the plane of s."""
        place, normal, turn = self.path(s)
        tube = self._tube(place, normal, seed)
        still = -_dot(tube.forces, normal)
        series = self._series(
            tube,
            lambda: -_dot(tube.forces, normal) * (1.0 - _dot(tube.positions - place, turn)),
        )  # fmt: skip
        steps = self.pieces * self.piece * _EVERY
        return dict(
            s=s,
            still=still,
            mean=float(series.mean()),
            error=_error(_pieces(series, self.piece)),
            long=_error(_pieces(series, _LONG * self.piece)),
            refused=tube.refused / steps,
        )

    def _free(self, top: float, seed: int) -> tuple[np.ndarray, float]:
        """The distance from the plane of the start and the slope of the energy
        along it, in free dynamics of the initial state, which ends at the plane
        of the top."""
        place, normal, _ = self.path(0.0)
        tube = self._tube(place, None, seed, self.path(top)[:2])
        series = self._series(
            tube,
            lambda: (_dot(tube.positions - place, normal), -_dot(tube.forces, normal)),
        )
        return series, tube.refused / (len(series) * _EVERY)

    def _crossings(self, s: float, count: int, seed: int) -> list[int]:
        """Of crossings of the plane of s: 1 for an event, 0 for none, -1 where
        a trajectory reached neither state in time. An event is counted at the
        last crossing of its way from one state to the other: forward in time
        the trajectory reaches the final state without passing the plane again,
        and backward the initial state before the final one. A state is reached
        where the displacement along the line between the two ends is that of
        its end."""
        place, normal, _ = self.path(s)
        start, end = self.path(0.0)[0], self.path(self.path.length)[0]
        line = end - start
        line = line / _dot(line, line)
        tube = self._tube(place, normal, seed)
        draws = np.random.default_rng([seed, 1])
        tube.advance(self.warm)

        def side(x: np.ndarray) -> int | None:
            along = _dot(x - start, line)
            return 1 if along >= 1.0 else 0 if along <= 0.0 else None

        def ahead(x: np.ndarray) -> int | None:
            return 0 if _dot(x - place, normal) < 0.0 else side(x)

        out = []
        for _ in range(count):
            self._part()
            tube.advance(round(_BETWEEN / self.timestep))
            v = tube.crossing(draws)
            ends = []
            for sign, ended in ((1.0, ahead), (-1.0, side)):
                ends.append(
                    _flight(
                        self.calculator, self.system.table, self.system.box, self.masses,
                        tube.positions, sign * v, movable=self.movable,
                        timestep=self.timestep, steps=round(_LIMIT / self.timestep),
                        ended=ended,
                    )
                )  # fmt: skip
                if ends[-1] == 0 and sign > 0:
                    break  # it turned back: no event, whatever it came from
            if ends[0] == 0 or ends[-1] == 1 and len(ends) == 2:
                out.append(0)
            else:
                out.append(-1 if None in ends else 1)
        return out

    def _static(self, s: float) -> float:
        """The energy of the path itself."""
        at = self.system.with_columns(positions=self.path(s)[0])
        return float(self.calculator.compute(at, ("energy",)).energy)

    def run(self, planes: int, crossings: int, writer: _Log) -> FreeEnergyBarrier:
        path, kt = self.path, self.kt
        size = 1 if self.comm is None else self.comm.Get_size()
        rank = 0 if self.comm is None else self.comm.Get_rank()
        chains = min(_CHAINS, crossings)
        shares = [crossings // chains + (k < crossings % chains) for k in range(chains)]
        self.total = self.pieces * sum(
            len(range(rank, count, size)) for count in (planes, _FREE)
        ) + sum(shares[rank::size])
        # a seed for each part, of the planes, the free runs and the crossings
        seeds = [int(q) for q in np.random.SeedSequence(self.seed).generate_state(
            planes + _FREE + chains, np.uint64) >> np.uint64(1)]  # fmt: skip
        at = np.linspace(0.0, path.length, planes)

        # -- the planes, and the profile ------------------------------------
        if writer.on:
            writer.columns(_LOG_COLUMNS)
        rows = self._shared(
            planes,
            lambda k: self._plane(float(at[k]), seeds[k]),
            lambda r: writer.row(r["s"], r["mean"], r["error"], r["refused"]),
        )
        mean, error, long, still, refused = (
            np.array([r[key] for r in rows])
            for key in ("mean", "error", "long", "still", "refused")
        )
        # errors of pieces that are independent do not grow with their length
        slow = math.sqrt(float((long**2).sum() / (error**2).sum()))
        error = error * max(1.0, slow)
        fine = np.linspace(0.0, path.length, _FINE * (planes - 1) + 1)
        energy = np.array(
            self._shared(len(fine), lambda k: self._static(float(fine[k])))
        )
        energy -= energy[0]
        # the energy of the path exactly, and the integral of what the
        # temperature adds to its slope, a smooth curve; linear in its values
        each = Spline(at, np.eye(planes), extrapolate=True)
        weights = np.array([each.integral(0.0, float(s)) for s in fine])
        profile = energy + weights @ (mean - still)
        errors = np.sqrt((weights**2) @ error**2)
        # the plane that the fewest cross, with the masses of what moves there
        light = np.array(
            [
                _dot(n, n / self.masses[:, None])
                for n in (path(float(s))[1] for s in fine)
            ]
        )
        top = int(np.argmax(profile - 0.5 * kt * np.log(light)))
        if top in (0, len(fine) - 1):
            raise CalculationFailed(
                "the free energy is highest at an end of the path: there is no "
                "barrier between the two states at this temperature"
            )
        barrier, barrier_error = float(profile[top]), float(errors[top])

        # -- the initial state ------------------------------------------------
        free = self._shared(
            _FREE, lambda k: self._free(float(fine[top]), seeds[planes + k])
        )
        q, slope = np.concatenate([series for series, _ in free]).T
        counted = _density(q, slope, kt, float(q.std()))
        density = float(counted.mean())
        density_error = max(
            _error(_pieces(counted, self.piece)),
            _error(_pieces(counted, _LONG * self.piece)),
        )
        flux = math.sqrt(kt * light[top] / units.AMU_A2_PER_PS2_TO_EV / (2 * math.pi))
        rate = flux * density * math.exp(-barrier / kt) * 1e12
        relative = (barrier_error / kt) ** 2 + (density_error / density) ** 2

        # -- the crossings that are no event ------------------------------------
        transmission = transmission_error = None
        lost = 0
        if crossings:
            fates = np.concatenate(self._shared(chains, lambda k: self._crossings(
                float(fine[top]), shares[k], seeds[planes + _FREE + k])))  # fmt: skip
            lost = int((fates < 0).sum())
            kept = float((fates == 1).mean())
            if kept == 0.0:
                raise CalculationFailed(
                    "no trajectory through the plane at the top joins the two states: "
                    "the path is not the way the atoms take at this temperature"
                )
            transmission = kept
            transmission_error = math.sqrt(
                max(kept * (1.0 - kept), 1.0 / crossings) / crossings
            )
            relative += (transmission_error / kept) ** 2
        final = rate * (1.0 if transmission is None else transmission)
        result = FreeEnergyBarrier(
            temperature=self.temperature,
            barrier=barrier,
            barrier_error=barrier_error,
            rate=final,
            rate_error=final * math.sqrt(relative),
            transition_state_rate=rate,
            transmission=transmission,
            transmission_error=transmission_error,
            top=float(fine[top]),
            start_density=density,
            start_density_error=density_error,
            distances=fine,
            free_energy=profile,
            free_energy_error=errors,
            energy=energy,
            planes=at,
            mean_force=mean,
            mean_force_error=error,
            refused=refused,
            tube=self.radius,
        )
        if writer.on:
            writer.comment(
                "",
                f"free energy barrier {barrier:.5f} +- {barrier_error:.5f} eV at "
                f"{result.top:.4f} Å",
                f"density of the initial state at its plane {density:.5f} +- "
                f"{density_error:.5f} 1/Å",
                f"rate of transition state theory {rate:.5e} 1/s",
            )
            if transmission is not None:
                writer.comment(
                    f"transmission {transmission:.4f} +- {transmission_error:.4f}, of "
                    f"{crossings} crossings, {lost} undecided"
                )
            writer.comment(f"rate {final:.5e} +- {result.rate_error:.2e} 1/s")
        if rank == 0:
            self._warn(result, slow, max(r for _, r in free), lost, crossings)
        return result

    def _warn(self, result, slow, free, lost, crossings) -> None:
        """What makes the result doubtful."""

        def warn(text: str) -> None:
            warnings.warn(text, stacklevel=5)

        worst = max(float(result.refused.max()), free)
        if worst > _REFUSED:
            warn(
                f"up to {100 * worst:.2f} % of the steps in a plane would have taken an "
                f"atom out of the tube of {self.radius:.2f} Å: other atoms jump there, and "
                "the result depends on the tube"
            )
        if slow > 1.5:
            warn(
                "the averages change slowly: pieces of 4 ps scatter "
                f"{slow:.1f} times as much as independent pieces of 1 ps would. The "
                "errors count it, but a longer time is needed to trust them"
            )
        if result.barrier < 2 * self.kt:
            warn(
                f"the barrier is {result.barrier / self.kt:.1f} k_B T: the atoms hardly "
                "rest between two events, and a rate means little. Count the jumps in "
                "a molecular dynamics run"
            )
        if crossings and lost > 0.05 * crossings:
            warn(
                f"{lost} of {crossings} trajectories from the top reached neither state "
                f"within {_LIMIT:g} ps and count as no event: there may be another state "
                "between the two. Give the path up to that state"
            )
        elif result.transmission is not None and result.transmission < 0.3:
            warn(
                f"only {100 * result.transmission:.0f} % of the crossings are events: the "
                "path is far from the way the atoms take at this temperature"
            )
