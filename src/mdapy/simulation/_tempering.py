# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Parallel tempering (Hukushima and Nemoto 1996; for molecular dynamics at
constant pressure as Mori and Okamoto 2010 write it): the same atoms at several
temperatures at once, which trade their temperatures now and then.

The replicas i and j at the inverse temperatures b_i and b_j trade with the
probability min(1, exp((b_i - b_j) (U_i - U_j + P (V_i - V_j)))): the ratio of
the probabilities of the two states after and before. The velocities are scaled
by the root of the ratio of the temperatures, which takes the kinetic energy out
of it; the thermostats and the barostat likewise, _Native.set_temperature.

The neighbors 0-1, 2-3, ... and 1-2, 3-4, ... try in turn, which takes a replica
through the temperatures faster than pairs drawn at random (Syed et al. 2022).
The energies of every replica go to every process, which all draw the same
number for a pair and so decide alike; what trades is the temperature, a number,
and never the atoms."""

import copy
import itertools
import math
import os
import secrets
import time
import weakref
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import polars as pl

from mdapy.calculators._base import Calculator
from mdapy.calculators._lammps import LAMMPS
from mdapy.core._together import together
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.core.threads import CancelToken
from mdapy.errors import Cancelled, InvalidParameter
from mdapy.simulation import _controls, _domain, _restart, _spins
from mdapy.simulation._dynamics import (
    _mixed,
    _planned,
    _restart_settings,
    _thermo_table,
)
from mdapy.simulation._integrator import _Native
from mdapy.simulation._log import _apart, _Log, _machine
from mdapy.units import BOLTZMANN, EV_PER_A3_TO_GPA

_EXCHANGE_STREAM = 9  # of the random numbers: 0 to 8 are those of the runs
_MORE = {"target": pl.Float64, "replica": pl.Int64}  # columns of thermo
_COLUMNS = (
    ("step", "{:d}", 10),
    ("time", "{:.4f}", 12),
    ("target", "{:.3f}", 12),
    ("replica", "{:d}", 9),
    ("temperature", "{:.3f}", 14),
    ("potential_energy", "{:.6f}", 20),
    ("pressure", "{:.6f}", 14),
    ("volume", "{:.4f}", 18),
)


def _temperatures(values: Any, name: str = "temperatures") -> np.ndarray:
    try:
        out = np.array(values, dtype=float)
    except (TypeError, ValueError):
        out = np.zeros(0)
    if (
        out.ndim != 1
        or len(out) < 2
        or not np.isfinite(out).all()
        or not out[0] > 0
        or not (np.diff(out) > 0).all()
    ):
        raise InvalidParameter(
            f"{name} must be two or more positive temperatures in K, each higher "
            f"than the one before, not {values!r}"
        )
    return out


# -- the temperatures -----------------------------------------------------------------


def temperature_ladder(
    temperatures: Any,
    enthalpies: Any,
    *,
    lowest: float,
    highest: float,
    acceptance: float = 0.4,
) -> np.ndarray:
    """Temperatures for ``ParallelTempering`` at which every two neighbors trade
    with the same probability, from the mean energies of a few short runs.

    Parameters
    ----------
    temperatures : array_like
        (K,) float64, two or more temperatures of the short runs in K, rising.
    enthalpies : array_like
        (K,) float64, eV, the mean potential energy of the whole system at each,
        at constant pressure with the pressure times the mean volume added; the
        kinetic energy does not belong in it. It rises with the temperature.
    lowest, highest : float64
        The first and the last temperature of the result in K, within those of
        the short runs.
    acceptance : float64, optional
        The least probability that two neighbors trade, between 0 and 1. The
        number of temperatures is the smallest that reaches it, and the
        probability is then the same for every pair. Default 0.4.

    Returns
    -------
    numpy.ndarray
        (M,) float64, the temperatures in K.

    Raises
    ------
    InvalidParameter
        For temperatures or enthalpies that do not rise, a range outside the
        short runs, or an acceptance not between 0 and 1.
    """
    known = _temperatures(temperatures)
    energy = np.array(enthalpies, dtype=float)
    if (
        energy.shape != known.shape
        or not np.isfinite(energy).all()
        or not (np.diff(energy) > 0).all()
    ):
        raise InvalidParameter(
            "enthalpies must be one energy in eV for each temperature, each higher "
            "than the one before: run longer if they are not"
        )
    lowest, highest = float(lowest), float(highest)
    if not known[0] <= lowest < highest <= known[-1]:
        raise InvalidParameter(
            f"lowest and highest must rise within the temperatures of the runs, "
            f"{known[0]!r} to {known[-1]!r} K, not {lowest!r} and {highest!r}"
        )
    acceptance = float(acceptance)
    if not 0 < acceptance < 1:
        raise InvalidParameter(
            f"acceptance must be between 0 and 1, not {acceptance!r}"
        )

    def between(a: float, b: float) -> float:
        """The mean of the exponent of an exchange, with its sign turned; it
        varies by twice its mean, so that the acceptance is erfc(sqrt(m) / 2)."""
        rise = np.interp(b, known, energy) - np.interp(a, known, energy)
        return float((1 / a - 1 / b) * rise / BOLTZMANN)

    def bisect(low: float, high: float, beyond: Any) -> float:
        """Where beyond turns from False to True."""
        for _ in range(200):
            middle = 0.5 * (low + high)
            if middle in (low, high):
                break
            low, high = (low, middle) if beyond(middle) else (middle, high)
        return high

    def ladder(m: float) -> list[float]:
        """From lowest up in steps of m, until highest is less than one away."""
        out = [lowest]
        while between(out[-1], highest) > m:
            out.append(bisect(out[-1], highest, lambda t, a=out[-1]: between(a, t) > m))
        return [*out, highest]

    largest = bisect(0.0, 100.0, lambda m: math.erfc(math.sqrt(m) / 2) < acceptance)
    count = len(ladder(largest))
    # with a little less in each, as many temperatures reach the highest evenly
    return np.array(ladder(bisect(0.0, largest, lambda m: len(ladder(m)) <= count)))


# -- the replicas ---------------------------------------------------------------------


def _same_shape(first: Box, other: Box, change: str | None) -> bool:
    """Whether a barostat (None for none) may take the first box to the other:
    the exchange of two temperatures supposes that both boxes are among those
    that either replica can come to."""
    pbc = first.pbc
    if change == "tri" and pbc.all():
        return True
    a, b = first.to_lammps(), other.to_lammps()

    def rows(box: Any) -> np.ndarray:
        xy, xz, yz = box.tilt
        lx, ly, lz = np.subtract(box.hi, box.lo)
        return np.array([[lx, 0, 0], [xy, ly, 0], [xz, yz, lz]])

    # the map of the space that takes one to the other
    d = np.linalg.solve(rows(a), rows(b))
    # along a vector that is not periodic the box follows the atoms
    swapped = np.linalg.det(first.matrix) < 0  # as to_lammps orders its vectors
    keep = np.array(pbc[[0, 2, 1]] if swapped else pbc, dtype=bool)
    free = {"iso": "xyz", "aniso": "xyz", "xy": "xy"}.get(change or "", change or "")
    if change in ("iso", "aniso", "tri") and not pbc.all():
        free = "xy"  # a sheet, whose third vector stays
    scale = np.diag(d).copy()
    expected = np.ones(3)
    for k in range(3):
        if "xyz"[k] in free:
            expected[k] = scale[0] if change in ("iso", "xy") else scale[k]
    difference = d - np.diag(expected)
    if change == "tri":
        difference[1, 0] = 0.0
    return bool(np.abs(difference[np.ix_(keep, keep)]).max(initial=0.0) < 1e-8)


def _check_alike(systems: Sequence[System]) -> None:
    """The replicas are the same atoms, which may be in another order."""

    def atoms(system: System) -> tuple:
        table = system.table
        columns = [c for c in ("element", "type", "mass", "movable") if c in table]
        kinds = table.select(columns)
        if "movable" not in columns:  # else each row holds its own atom
            kinds = kinds.sort(columns) if columns else kinds
        return columns, tuple(system.box.pbc), kinds.rows()

    first = atoms(systems[0])
    for k, system in enumerate(systems[1:], 1):
        if atoms(system) != first:
            raise InvalidParameter(
                "every replica needs the same atoms (their number, elements, masses "
                f"and movable column) and periodic directions: system {k} differs "
                "from system 0"
            )


class _Kept(list):
    """The replicas of a restart file, whose held atoms were compared when they
    began."""


def _check_held(systems: Sequence[System]) -> None:
    """The components held by the movable column are at the same places in every
    replica, or at periodic images of them: else each samples states of its own,
    which no trade may mix."""
    if "movable" not in systems[0].table.columns:
        return
    held = ~systems[0]["movable"].astype(bool)
    rows = np.flatnonzero(held.any(axis=1))
    if not len(rows):
        return
    box, held = systems[0].box, held[rows]
    near = np.array(list(itertools.product((-1, 0, 1), repeat=3)))
    near = near[(near[:, ~box.pbc] == 0).all(axis=1)] @ box.matrix
    first = systems[0]["positions"][rows]
    for k, system in enumerate(systems[1:], 1):
        d = system["positions"][rows] - first
        nearest = d - (np.round(d @ box.inverse) * box.pbc) @ box.matrix
        # as given, or an image around the nearest: a free direction may be anywhere
        tried = [d, *(nearest - s for s in near)]
        away = np.min([np.where(held, np.abs(x), 0).max(axis=1) for x in tried], axis=0)
        if away.max() > 1e-8:
            raise InvalidParameter(
                "the atoms that the movable column holds must be at the same places "
                f"in every replica: atom {rows[away.argmax()]} of system {k} is not "
                "where it is in system 0"
            )


class ParallelTempering:
    """Parallel tempering (replica exchange): molecular dynamics of the same
    atoms at several temperatures at once, which now and then trade their
    temperatures, so that a system caught in one state at a low temperature
    leaves it at a high one, and every temperature is still sampled as by a run
    at it. In MDAPY's own dynamics, with every potential, on the processor and
    on the GPU.

    Parameters
    ----------
    system : System or sequence of System
        The atoms every replica starts from, or one system for each temperature,
        the lowest first, of the same atoms; with an ``element`` or a ``mass``
        column.
    potential : Calculator
        The interaction, shared by the replicas.
    temperatures : array_like
        (M,) float64, the temperatures in K, two or more, rising;
        ``temperature_ladder`` chooses them.
    timestep : float64, optional
        Time step in ps, that of every replica: small enough for the highest
        temperature. Default 0.001.
    seed : int64, optional
        Seed of the velocities at the start, of the random forces and of the
        exchanges, positive. Default None, unpredictable.
    log : str, os.PathLike or stream, optional
        Writes the runs to this file, which it overwrites, or to this stream: a
        heading, a row for each temperature every ``thermo`` steps, and the
        exchanges of each run. Default None, writing none.
    comm : mpi4py communicator, optional
        The processes that share the replicas, at most one for each temperature,
        each holding the same systems and taking the same runs. Default None:
        every process that MPI started.

    Attributes
    ----------
    timestep : float64
        Time step in ps.

    Raises
    ------
    InvalidParameter
        For systems that are not the same atoms or hold atoms at other places,
        temperatures that do not rise, a potential with magnetic moments, or more
        processes than temperatures.
    MissingProperty
        If the system has neither a ``mass`` nor an ``element`` column.
    """

    def __init__(
        self,
        system: System | Sequence[System],
        potential: Calculator,
        temperatures: Any,
        *,
        timestep: float = 0.001,
        seed: int | None = None,
        log: Any = None,
        comm: Any = None,
    ):
        levels = _temperatures(temperatures)
        count = len(levels)
        systems = [system] * count if isinstance(system, System) else list(system)
        if len(systems) != count or not all(isinstance(s, System) for s in systems):
            raise InvalidParameter(
                f"system must be a System or one for each of the {count} temperatures"
            )
        _check_alike(systems)
        if not isinstance(system, _Kept):
            _check_held(systems)
        if not isinstance(potential, Calculator):
            raise InvalidParameter("potential must be an MDAPY calculator")
        if not timestep > 0:
            raise InvalidParameter(f"timestep must be positive, not {timestep!r}")
        if seed is not None and (
            isinstance(seed, bool) or int(seed) != seed or not 0 < seed < 2**63
        ):
            raise InvalidParameter(f"seed must be a positive integer, not {seed!r}")
        if _spins.sources(potential):
            raise InvalidParameter(
                "parallel tempering does not move magnetic moments: give a potential "
                "without them"
            )
        _apart(log, potential)
        self.timestep = float(timestep)
        self.__potential = potential
        self.__comm = _domain.resolved(comm)
        rank, size = 0, 1
        if self.__comm is not None:
            rank, size = self.__comm.Get_rank(), self.__comm.Get_size()
            parts = getattr(potential, "calculators", (potential,))
            if any(
                isinstance(p, LAMMPS) and p._mpi and _domain.resolved(p.comm)
                for p in parts
            ):
                raise InvalidParameter(
                    "the replicas are shared among the processes, each computing its "
                    "own: give the LAMMPS calculator comm=MPI.COMM_SELF"
                )
        if size > count:
            raise InvalidParameter(
                f"{size} processes for {count} temperatures: at most one for each"
            )
        _domain.agree(
            self.__comm, "the systems, the temperatures, the time step or the seed",
            *(v for s in {id(s): s for s in systems}.values()
              for v in _domain.of_system(s)),
            levels, self.timestep, seed, type(potential).__name__,
        )  # fmt: skip
        self.__levels = levels
        self.__writes = rank == 0
        self.__seed = self.__shared(
            secrets.randbits(63) or 1 if seed is None else int(seed)
        )
        self.__pbc = systems[0].box.pbc
        self.__count = len(systems[0])
        self.__held = "movable" in systems[0].table.columns and bool(
            (~systems[0]["movable"].astype(bool)).any()
        )
        # the replica at each temperature, and the temperature of each replica
        self.__at = np.arange(count)
        self.__attempt = 0  # the exchanges so far, of all the pairs of a parity
        self.__attempted, self.__accepted = np.zeros((2, count - 1), dtype=np.int64)
        # of each replica: 0 before it was at the lowest temperature, 1 on its way
        # from there to the highest, 2 on its way back
        self.__leg = np.zeros(count, dtype=np.int64)
        self.__leg[0] = 1
        self.__trips = np.zeros(count, dtype=np.int64)
        self.__rows: list[dict] = []
        self.__given: int | None = None  # the step of the last frames given
        self.__reading: Any = None  # the frames of an iterate not read to the end
        self.__runs = 0
        self.__pending: tuple[dict[str, Any], int] | None = None
        self.__engines: dict[int, _Native] = {}
        self.__log = _Log(None)
        self.__closed = False
        with together(self.__comm):
            for replica in range(rank, count, size):
                engine = _Native(systems[replica], potential, self.timestep, None)
                engine.velocities(float(levels[replica]), self.__seed_of(replica))
                self.__engines[replica] = engine
            self.__log = _Log(log, active=self.__writes)
            if self.__log.on:
                self.__heading()

    def __heading(self) -> None:
        engine = next(iter(self.__engines.values()))
        size = 1 if self.__comm is None else self.__comm.Get_size()
        self.__log.title("parallel tempering")
        self.__log.comment(
            f"{len(self.__levels)} replicas of {self.__count} atoms, at "
            f"{', '.join(f'{t:.6g}' for t in self.__levels)} K",
            f"engine: {engine.describe()}"
            + (f", in each of {size} processes" if size > 1 else ""),
            f"machine: {_machine()}",
            f"potential: {self.__potential!r}",
            f"time step: {self.timestep!r} ps; seed {self.__seed}",
        )

    # -- the processes --------------------------------------------------------------

    def __shared(self, value: Any) -> Any:
        """What the main process has, on every process."""
        return value if self.__comm is None else self.__comm.bcast(value, root=0)

    def __gathered(self, mine: dict[int, Any]) -> list:
        """What each replica gives, of every process, in the order of the
        temperatures."""
        everyone = dict(mine)
        if self.__comm is not None:
            for part in self.__comm.allgather(mine):
                everyone.update(part)
        return [everyone[int(replica)] for replica in self.__at]

    def __seed_of(self, replica: int, seed: int | None = None) -> int:
        """A seed of the replica alone, from 1 to 2^63 - 1."""
        seed = self.__seed if seed is None else seed
        return (_mixed(_mixed(seed) ^ (replica + 1)) >> 1) or 1

    # -- reading the state ------------------------------------------------------------

    def __enter__(self) -> "ParallelTempering":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self.__closed else f"step {self.step}"
        low, high = self.__levels[[0, -1]]
        return (
            f"ParallelTempering({len(self.__levels)} replicas of {self.__count} atoms, "
            f"{low:g} to {high:g} K, {state})"
        )

    def close(self) -> None:
        """Ends it and closes its log; ``thermo``, ``exchanges`` and
        ``round_trips`` stay."""
        self.__closed = True
        self.__engines = {}
        self.__log.close()

    def __idle(self) -> None:
        self.__open()
        if self.__reading is not None and self.__reading() is not None:
            raise InvalidParameter(
                "the frames of an iterate are being read: read them to the end "
                "or close them first"
            )

    def __open(self) -> None:
        if self.__closed:
            raise InvalidParameter("this parallel tempering is closed")

    @property
    def step(self) -> int:
        """The steps each replica has run."""
        self.__open()
        return next(iter(self.__engines.values())).step

    @property
    def temperatures(self) -> np.ndarray:
        """(M,) float64, the temperatures in K."""
        return self.__levels.copy()

    @property
    def systems(self) -> tuple[System, ...]:
        """The atoms at each temperature now, the lowest first, with the step,
        the time, the ``temperature`` in K and the ``replica`` in ``info``. Under
        MPI every process has to read it."""
        self.__open()
        found = self.__gathered({k: e.system for k, e in self.__engines.items()})
        return tuple(
            s.with_info(temperature=float(t), replica=int(k))
            for s, t, k in zip(found, self.__levels, self.__at)
        )

    @property
    def thermo(self) -> pl.DataFrame:
        """The thermodynamic state every ``thermo`` steps of the runs, a row for
        each temperature, before the exchange at that step: the columns of the
        ``thermo`` of ``MolecularDynamics``, and ``target`` (float64), the
        temperature in K that the thermostat holds, and ``replica`` (int64), the
        one that is there. The swaps of a named ``SwapAtoms`` are those made at
        the temperature."""
        return _thermo_table(self.__rows, _MORE)

    @property
    def exchanges(self) -> pl.DataFrame:
        """The exchanges so far, a row for each two neighbors: ``lower`` and
        ``upper`` (float64, K), ``attempted`` and ``accepted`` (int64), and
        ``acceptance`` (float64), null before the first."""
        tried = self.__attempted
        return pl.DataFrame(
            {
                "lower": self.__levels[:-1],
                "upper": self.__levels[1:],
                "attempted": tried,
                "accepted": self.__accepted,
                "acceptance": [
                    a / n if n else None for a, n in zip(self.__accepted, tried)
                ],
            },
            schema_overrides={"acceptance": pl.Float64},
        )

    @property
    def round_trips(self) -> np.ndarray:
        """(M,) int64, how often each replica went from the lowest temperature
        to the highest and back."""
        return self.__trips.copy()

    # -- restarts -----------------------------------------------------------------------

    def __write_restart(
        self, path: str, pending: tuple[dict[str, Any], int] | None
    ) -> None:
        potential = self.__potential
        replicas = self.__gathered(
            {
                k: _restart.packed((e.system, e.state()), potential)
                for k, e in self.__engines.items()
            }
        )
        error = None
        if self.__writes:
            replicas = [_restart.unpacked(data, potential) for data in replicas]
            kept = {k: getattr(self, f"_ParallelTempering__{k}") for k in self._KEPT}
            state = {
                "timestep": self.timestep,
                "replicas": replicas,
                "pending": pending,
                "kept": kept,
            }
            try:
                _restart.write(path, state, first=potential)
            except InvalidParameter as failed:
                error = failed
        error = self.__shared(error)
        if error is not None:
            raise error

    _KEPT = ("levels", "seed", "at", "attempt", "attempted", "accepted", "leg",
             "trips", "rows", "given", "runs")  # fmt: skip

    def save(self, path: str | os.PathLike) -> None:
        """Writes the state of every replica to one restart file, between runs,
        for ``load`` to go on from.

        Parameters
        ----------
        path : str or os.PathLike
            The file, replaced once the new one is whole.

        Raises
        ------
        InvalidParameter
            While the frames of an ``iterate`` are being read, or if the file
            cannot be written.
        """
        self.__idle()
        with together(self.__comm):
            self.__write_restart(os.fspath(path), self.__pending)

    @classmethod
    def load(
        cls,
        path: str | os.PathLike,
        potential: Calculator,
        *,
        log: Any = None,
        comm: Any = None,
    ) -> "ParallelTempering":
        """The replicas of a restart file, to go on from where it was written, on
        as many processes as one likes.

        Parameters
        ----------
        path : str or os.PathLike
            A restart file that this version of MDAPY wrote.
        potential : Calculator
            The potential, as given when it began.
        log : str, os.PathLike or stream, optional
            The log, added to rather than overwritten. Default None.
        comm : mpi4py communicator, optional
            The processes that share the replicas, as for ``ParallelTempering``.

        Returns
        -------
        ParallelTempering
            At the step the file was written; ``resume`` finishes a run the file
            stopped in.

        Raises
        ------
        InvalidParameter
            For a file that is not a restart file of parallel tempering by this
            version of MDAPY, or a potential of another kind than the file's.
        """
        _apart(log, potential)
        state = _restart.read_for(path, potential)
        if "replicas" not in state:
            raise InvalidParameter(
                "this restart file is of a MolecularDynamics: MolecularDynamics.load "
                "reads it"
            )
        kept, pending = state["kept"], state["pending"]
        order = np.argsort(kept["at"])  # the temperature of each replica
        out = cls(_Kept(state["replicas"][int(k)][0] for k in order), potential,
                  kept["levels"], timestep=state["timestep"], seed=kept["seed"],
                  comm=comm)  # fmt: skip
        for name, value in kept.items():
            setattr(out, f"_ParallelTempering__{name}", value)
        out.__pending = pending
        with together(out.__comm):
            for replica, engine in out.__engines.items():
                run = None if pending is None else out.__run_of(pending[0], replica)
                engine.restore(state["replicas"][int(order[replica])][1], run)
            out.__log = _Log(log, active=out.__writes, append=True)
            if out.__log.on:
                out.__log.comment(
                    "", f"continued from {os.fspath(path)} at step {out.step}"
                )
        return out

    def resume(
        self, *, progress: Any = None, cancel: CancelToken | None = None
    ) -> None:
        """Finishes the run that a restart file stopped in, with its settings,
        controls and restart files, as if it had not stopped.

        Parameters
        ----------
        progress : callable, optional
            Called as ``progress(done, total)`` with the steps of the run.
        cancel : CancelToken, optional
            Stops the run, which raises ``mdapy.errors.Cancelled``.

        Raises
        ------
        InvalidParameter
            If no run was stopped: the file was written between runs.
        """
        if self.__pending is None:
            raise InvalidParameter(
                "no run to resume: the restart file was written between runs"
            )
        self.__idle()
        spec, done = self.__pending
        self.__pending = None
        for _ in self.__steps(spec, progress, cancel, resumed=done):
            pass

    # -- running --------------------------------------------------------------------------

    def run(
        self,
        steps: int,
        *,
        exchange_every: int = 100,
        ensemble: str = "nvt",
        pressure: float | None = None,
        barostat: str = "iso",
        thermostat: str = "langevin",
        thermostat_damping: float | None = None,
        barostat_damping: float | None = None,
        thermo: int = 100,
        controls: Any = None,
        progress: Any = None,
        cancel: CancelToken | None = None,
        restart: str | os.PathLike | None = None,
        restart_every: int | None = None,
    ) -> None:
        """Runs every replica at its temperature, with exchanges between.

        Parameters
        ----------
        steps : int32
            Number of steps of each replica.
        exchange_every : int32, optional
            Steps between the exchanges, positive: every two neighbors try every
            other time. Default 100.
        ensemble : {"nvt", "npt"}, optional
            A thermostat, for replicas with one and the same box, or a thermostat
            and a barostat. Default "nvt".
        pressure : float64, optional
            Pressure in GPa of the barostat, one for every replica; needed for
            "npt".
        barostat : {"iso", "aniso", "tri", "xy", "x", "y", "z"}, optional
            How the box changes, as in the ``run`` of ``MolecularDynamics``. The
            boxes of the replicas may differ only by what it changes. Default
            "iso".
        thermostat : {"langevin", "nose-hoover"}, optional
            Langevin dynamics, whose random forces sum to zero where every atom is
            free, or a chain of Nosé-Hoover thermostats. Default "langevin".
        thermostat_damping : float64, optional
            Damping time of the thermostat in ps. Default 100 time steps.
        barostat_damping : float64, optional
            Damping time of the barostat in ps. Default 1000 time steps.
        thermo : int32, optional
            Records the thermodynamic state of every replica every this many
            steps, and at the start and the end. Default 100.
        controls : sequence of controls, optional
            ``SwapAtoms`` without a temperature of its own, at that of the
            replica, and ``Indenter`` that stay where they are, whose energy
            counts in the exchanges; no others. Default none.
        progress : callable, optional
            Called as ``progress(done, total)`` with the steps of the run.
        cancel : CancelToken, optional
            Stops the run, which raises ``mdapy.errors.Cancelled``.
        restart : str or os.PathLike, optional
            Writes a restart file of every replica here every restart_every steps
            and at the end. Default None, writing none.
        restart_every : int32, optional
            Steps between two restart files. Default 1000.

        Raises
        ------
        InvalidParameter
            For invalid options, boxes that the run would not bring to each other,
            or while the frames of an ``iterate`` are being read.
        CalculationFailed
            If the energy or the forces stop being finite.
        Cancelled
            If cancelled.
        """
        spec = self.__plan(steps, exchange_every, ensemble, pressure, barostat,
                           thermostat, thermostat_damping, barostat_damping, thermo,
                           None, controls, restart, restart_every)  # fmt: skip
        for _ in self.__steps(spec, progress, cancel):
            pass

    def iterate(
        self,
        steps: int,
        *,
        save_every: int,
        exchange_every: int = 100,
        ensemble: str = "nvt",
        pressure: float | None = None,
        barostat: str = "iso",
        thermostat: str = "langevin",
        thermostat_damping: float | None = None,
        barostat_damping: float | None = None,
        thermo: int = 100,
        controls: Any = None,
        progress: Any = None,
        cancel: CancelToken | None = None,
        restart: str | os.PathLike | None = None,
        restart_every: int | None = None,
    ) -> Iterator[tuple[System, ...]]:
        """Runs as ``run`` does, giving the atoms at every temperature each
        save_every steps as the run reaches them: it goes on as they are read, and
        stops where their reading ends.

        Parameters
        ----------
        steps : int32
            Number of steps of each replica.
        save_every : int32
            Gives the atoms every this many steps, before the exchange at that
            step, and at the start unless the run before gave them there.
        exchange_every : int32, optional
            Steps between the exchanges, positive. Default 100.
        ensemble : {"nvt", "npt"}, optional
            A thermostat, or a thermostat and a barostat. Default "nvt".
        pressure : float64, optional
            Pressure in GPa of the barostat; needed for "npt".
        barostat : {"iso", "aniso", "tri", "xy", "x", "y", "z"}, optional
            How the box changes. Default "iso".
        thermostat : {"langevin", "nose-hoover"}, optional
            The thermostat. Default "langevin".
        thermostat_damping : float64, optional
            Damping time of the thermostat in ps. Default 100 time steps.
        barostat_damping : float64, optional
            Damping time of the barostat in ps. Default 1000 time steps.
        thermo : int32, optional
            Records the thermodynamic state every this many steps. Default 100.
        controls : sequence of controls, optional
            As for ``run``. Default none.
        progress : callable, optional
            Called as ``progress(done, total)`` with the steps of the run.
        cancel : CancelToken, optional
            Stops the run, which raises ``mdapy.errors.Cancelled``.
        restart : str or os.PathLike, optional
            Writes a restart file here. Default None, writing none.
        restart_every : int32, optional
            Steps between two restart files. Default 1000.

        Returns
        -------
        iterator of tuple of System
            The atoms at each temperature, the lowest first, as ``systems`` gives
            them.

        Raises
        ------
        InvalidParameter
            As for ``run``; the options are checked at once.
        CalculationFailed
            If the energy or the forces stop being finite.
        Cancelled
            If cancelled.
        """
        if save_every is None:
            raise InvalidParameter("iterate needs save_every")
        spec = self.__plan(steps, exchange_every, ensemble, pressure, barostat,
                           thermostat, thermostat_damping, barostat_damping, thermo,
                           save_every, controls, restart, restart_every)  # fmt: skip
        return self.__read(spec, progress, cancel)

    def __read(
        self, spec: dict[str, Any], progress: Any, cancel: CancelToken | None
    ) -> Iterator[tuple[System, ...]]:
        """The frames of an iterate, no other run while they are being read."""
        self.__idle()
        frames = self.__steps(spec, progress, cancel)
        self.__reading = weakref.ref(frames)
        try:
            yield from frames
        finally:
            frames.close()
            self.__reading = None

    def __plan(
        self,
        steps: int,
        exchange_every: int,
        ensemble: str,
        pressure: float | None,
        barostat: str,
        thermostat: str,
        thermostat_damping: float | None,
        barostat_damping: float | None,
        thermo: int,
        save_every: int | None,
        controls: Any,
        restart: Any,
        restart_every: int | None,
    ) -> dict[str, Any]:
        """The checked options of a run, those of its temperature and seeds set
        for each replica by __run_of."""
        self.__idle()
        if ensemble not in ("nvt", "npt"):
            raise InvalidParameter(
                f'ensemble must be "nvt" or "npt" in parallel tempering, not {ensemble!r}'
            )
        if ensemble == "npt" and self.__held:
            raise InvalidParameter(
                "parallel tempering at constant pressure takes no atoms held by a "
                'movable column: use "nvt", or let them move'
            )
        if pressure is not None and (ensemble == "nvt" or np.ndim(pressure) != 0):
            raise InvalidParameter(
                'pressure is one number for every replica, for "npt" alone, not '
                f"{pressure!r}"
            )
        if thermostat_damping is not None and math.isinf(thermostat_damping):
            raise InvalidParameter("thermostat_damping must be finite")
        if (
            isinstance(exchange_every, bool)
            or not isinstance(exchange_every, (int, np.integer))
            or exchange_every < 1
        ):
            raise InvalidParameter(
                f"exchange_every must be a positive integer, not {exchange_every!r}"
            )
        spec = _planned(self.__count, self.__pbc, self.timestep, steps, ensemble,
                        float(self.__levels[0]), pressure, barostat, thermostat,
                        thermostat_damping, barostat_damping, None, thermo, save_every,
                        controls)  # fmt: skip
        still = True
        for control in spec["controls"]:
            if isinstance(control, _controls.SwapAtoms):
                if control.temperature is not None:
                    raise InvalidParameter(
                        "a SwapAtoms in parallel tempering takes the temperature of "
                        "its replica: leave out its own"
                    )
            elif isinstance(control, _controls.ChangeElements):
                raise InvalidParameter(
                    "parallel tempering does not take a ChangeElements: replicas of "
                    "different compositions would need another rule to exchange"
                )
            elif isinstance(control, _controls.ExchangeAtoms):
                raise InvalidParameter(
                    "parallel tempering does not take an ExchangeAtoms: replicas of "
                    "different numbers of atoms would need another rule to exchange"
                )
            elif isinstance(control, _controls.Indenter):
                still = False
                if np.any(control.velocity):
                    raise InvalidParameter(
                        "an Indenter in parallel tempering stays where it is"
                    )
            else:
                raise InvalidParameter(
                    "parallel tempering takes SwapAtoms and Indenter controls only, "
                    f"not {type(control).__name__}: the others drive the atoms away "
                    "from equilibrium or act beside its thermostat"
                )
        spec["keep_momentum"] = thermostat == "langevin" and still and not self.__held
        spec["exchange_every"] = int(exchange_every)
        spec["restart"] = _restart_settings(restart, restart_every)
        _domain.agree(
            self.__comm,
            "the settings of a run",
            *(value for key, value in spec.items() if key != "controls"),
            *spec["controls"],
        )
        change = barostat if ensemble == "npt" else None
        boxes = self.__gathered({k: e.system.box for k, e in self.__engines.items()})
        for level, box in zip(self.__levels, boxes):
            if not _same_shape(boxes[0], box, change):
                raise InvalidParameter(
                    f"the box at {level:g} K is not one that "
                    + (
                        '"nvt" keeps: every replica needs the same box'
                        if change is None
                        else f'the barostat "{change}" can bring that at '
                        f"{self.__levels[0]:g} K to"
                    )
                )
        return spec

    def __run_of(self, spec: dict[str, Any], replica: int) -> dict[str, Any]:
        """The run of a replica: its temperature now and seeds of its own."""
        level = float(self.__levels[int(np.flatnonzero(self.__at == replica)[0])])
        controls = []
        for control in spec["controls"]:
            if isinstance(control, _controls.SwapAtoms):
                seed = self.__seed_of(replica, control.seed)
                control = copy.copy(control)
                control.seed = seed
            controls.append(control)
        return spec | {
            "temperatures": (level, level),
            "seed": self.__seed_of(replica),
            "controls": tuple(controls),
        }

    def __record(self) -> None:
        rows = self.__gathered({k: e.record() for k, e in self.__engines.items()})
        for row, level, replica in zip(rows, self.__levels, self.__at):
            row = row | {"target": float(level), "replica": int(replica)}
            self.__rows.append(row)
            self.__log.row(*(row[name] for name, _, _ in _COLUMNS))

    def __exchange(self, pressure: float) -> None:
        """The exchanges at a step, of every other pair of neighbors; pressure in
        eV/Å³."""
        count = len(self.__levels)
        states = self.__gathered({k: e.exchanging for k, e in self.__engines.items()})
        # a single pair tries every time
        first = 0 if count == 2 else self.__attempt % 2
        for low in range(first, count - 1, 2):
            (u0, v0, _), (u1, v1, _) = states[low], states[low + 1]
            t0, t1 = self.__levels[low], self.__levels[low + 1]
            exponent = (1 / t0 - 1 / t1) * (u0 - u1 + pressure * (v0 - v1)) / BOLTZMANN
            draw = np.random.Philox(
                counter=np.array([self.__attempt, low, 0, 0], dtype=np.uint64),
                key=np.array([self.__seed, _EXCHANGE_STREAM], dtype=np.uint64),
            )
            self.__attempted[low] += 1
            if np.random.Generator(draw).random() >= math.exp(min(exponent, 0.0)):
                continue
            self.__accepted[low] += 1
            down, up = int(self.__at[low + 1]), int(self.__at[low])
            self.__at[low], self.__at[low + 1] = down, up
            for replica, k in ((down, low), (up, low + 1)):
                if replica in self.__engines:
                    self.__engines[replica].set_temperature(
                        float(self.__levels[k]), states[k][2]
                    )
        self.__attempt += 1
        coldest, hottest = self.__at[0], self.__at[-1]
        self.__trips[coldest] += self.__leg[coldest] == 2
        self.__leg[coldest] = 1
        if self.__leg[hottest] == 1:
            self.__leg[hottest] = 2

    def __steps(
        self,
        spec: dict[str, Any],
        progress: Any,
        cancel: CancelToken | None,
        resumed: int | None = None,
    ) -> Iterator[tuple[System, ...]]:
        """Runs, giving the atoms every save_every steps; the run ends where they
        stop being read. A run resumed from a restart goes on from its steps."""
        steps, every = spec["steps"], spec["save_every"]
        restart, restart_every = spec["restart"] or (None, steps + 1)
        exchange_every, thermo = spec["exchange_every"], spec["thermo"]
        pressure = (spec["pressures"] or (0.0,))[0] / EV_PER_A3_TO_GPA
        done = 0 if resumed is None else resumed
        finished, log, engines = False, self.__log, self.__engines
        before = self.__attempted.copy(), self.__accepted.copy(), self.__trips.sum()
        if resumed is None:
            self.__runs += 1
        if log.on:
            log.comment(
                "",
                self.__settings(spec)
                if resumed is None
                else f"run {self.__runs} resumed after {resumed} of {steps} steps",
            )
            log.columns(_COLUMNS)
        began = time.perf_counter()
        try:
            with together(self.__comm):
                if resumed is None:
                    for replica, engine in engines.items():
                        engine.start(self.__run_of(spec, replica))
                    if not self.__rows or self.__rows[-1]["step"] != self.step:
                        self.__record()
                    if every is not None and self.__given != self.step:
                        self.__given = self.step
                        yield self.systems
                pauses = [thermo, exchange_every, restart_every]
                if every is not None:
                    pauses.append(every)
                while done < steps:
                    stop = min(steps, *((done // b + 1) * b for b in pauses))
                    if self.__anywhere(cancel is not None and cancel.cancelled):
                        raise Cancelled("parallel tempering cancelled")
                    for engine in engines.values():
                        engine.advance(stop - done)
                    done = stop
                    if done % thermo == 0 or done == steps:
                        self.__record()
                    if progress is not None:
                        progress(done, steps)
                    if every is not None and done % every == 0:
                        self.__given = self.step
                        yield self.systems
                    if done % exchange_every == 0:
                        self.__exchange(pressure)
                    if restart is not None and done % restart_every == 0:
                        if done < steps:
                            self.__write_restart(restart, (spec, done))
                finished = True
                for engine in engines.values():
                    engine.finish()
                if restart is not None:
                    self.__write_restart(restart, None)
        finally:
            if not finished:
                for engine in engines.values():
                    engine.finish()
            if log.on:
                tried = self.__attempted - before[0]
                made = self.__accepted - before[1]
                seconds = time.perf_counter() - began
                rates = ", ".join(
                    f"{a / n:.3f}" if n else "none" for a, n in zip(made, tried)
                )
                log.comment(
                    f"run {self.__runs}{'' if finished else ' stopped'}: {done} of "
                    f"{steps} steps in {seconds:.2f} s",
                    f"share of the exchanges accepted, from the lowest pair: {rates}; "
                    f"{self.__trips.sum() - before[2]} round trips",
                )

    def __anywhere(self, flag: bool) -> bool:
        """Whether any process has the flag."""
        return bool(flag if self.__comm is None else self.__comm.allreduce(int(flag)))

    def __settings(self, spec: dict[str, Any]) -> str:
        """The settings of a run, for the log."""
        parts = [
            f"run {self.__runs}: {spec['steps']} steps, {spec['ensemble']}, "
            f"{spec['thermostat']} with damping {spec['thermostat_damping']!r} ps",
            f"exchanges every {spec['exchange_every']} steps",
        ]
        if spec["ensemble"] == "npt":
            parts.append(
                f"{spec['pressures'][0]!r} GPa, barostat {spec['barostat']} with "
                f"damping {spec['barostat_damping']!r} ps"
            )
        parts.extend(repr(control) for control in spec["controls"])
        return "; ".join(parts)
