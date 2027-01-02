# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Kinetic Monte Carlo of an alloy whose atoms move by the jumps of one vacancy
(monte_carlo/vacancy.h), and its time at the concentration of vacancies of the
alloy. An atom has the same place in the run whatever happens to it: what the walk
gives back is where it went."""

import math
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import _native_token
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.simulation import _restart
from mdapy.simulation._log import _Log, _machine
from mdapy.simulation.monte_carlo._kmc import _count, _positive
from mdapy.simulation.monte_carlo._vacancy_model import VacancyJumpModel

_COMPUTED = ("forces", "atomic_energies", "atomic_virials", "velocities")
_COLUMNS = (
    ("jumps", "{:d}", 16),
    ("time_s", "{:.6e}", 16),
    ("energy", "{:.4f}", 14),
)
_SHARE = ("matrix_share", "{:.5f}", 14)
_ALL = ("all_jumps", "{:.6e}", 16)


@dataclass(frozen=True)
class VacancyMonteCarloResult(Result):
    """The outcome of ``vacancy_monte_carlo``, which also goes on from it.

    Attributes
    ----------
    system : System
        The atoms after the last jump, each at the site it has reached, in the order
        of the system at the start, with the column ``displacements``, (N, 3) float64
        in Å, how far each has moved since then, not wrapped into the box. Velocities,
        forces and atomic energies are left out.
    states : tuple of System
        The same after every ``save_every`` jumps, empty without.
    records : polars.DataFrame
        The start and then one row every ``record_every`` jumps: ``jumps`` (int64, with
        basins of steps),
        ``time_s`` (float64, in seconds), ``energy`` (float64, eV, of the pairs of the
        model, against the start), with ``matrix`` also ``matrix_share`` (float64,
        the part of the time since the row before in which the vacancy had only atoms
        of the matrix around it), and for every element ``jumps_Cu`` and so on
        (float64), counts of the jumps of its atoms, with basins the expected number of
        the skipped ones.
    jumps : int64
        Number of jumps, with basins of steps, those of the runs it went on from
        included.
    time : float64
        The time in seconds, theirs included.
    raised : float64
        The part of the jumps whose barrier had to be raised because the model
        gave one below 0.02 eV, for it or for the jump back.
    """

    system: System
    states: tuple[System, ...]
    records: pl.DataFrame
    jumps: int
    time: float
    raised: float

    def write(self, path: str | os.PathLike) -> None:
        """Writes the result to a file that ``read`` gives back.

        Parameters
        ----------
        path : str or os.PathLike
            The file, replaced once the new one is whole.
        """
        _restart.write(path, {"vacancy_monte_carlo": dict(vars(self))})

    @classmethod
    def read(cls, path: str | os.PathLike) -> "VacancyMonteCarloResult":
        """The result of a file of ``write`` or of the ``restart`` of a run.

        Parameters
        ----------
        path : str or os.PathLike
            The file, written by the same version of MDAPY.

        Returns
        -------
        VacancyMonteCarloResult
            The same numbers; ``vacancy_monte_carlo`` goes on from it.

        Raises
        ------
        InvalidParameter
            If the file holds no such result.
        """
        state, _ = _restart.read(path, [])
        if "vacancy_monte_carlo" not in state:
            raise InvalidParameter(f"{os.fspath(path)} is of another kind of run")
        return cls(**state["vacancy_monte_carlo"])


def _every(name: str, value: Any, jumps: int) -> int:
    return jumps + 1 if value is None else _count(name, value, 1)


class _Run:
    """The walk of one call, and what is measured of it."""

    def __init__(
        self,
        system: System,
        model: VacancyJumpModel,
        temperature: float,
        concentration: float,
        matrix: str | None,
        seed: int,
        before: VacancyMonteCarloResult | None,
        basins: bool,
    ):
        self.model, self.__before = model, before
        self.__matrix, self.__concentration = matrix, concentration
        self.sites, occupants, vacancy = model._placed(system)
        names = model.elements
        present = np.bincount(
            occupants[self.sites.index(self.sites.places)], minlength=len(names)
        )
        if matrix is None:
            host = int(present.argmax())
        elif matrix not in names:
            raise InvalidParameter(f"matrix must be one of {names}, not {matrix!r}")
        else:
            host = names.index(matrix)
        self.composition = {e: int(n) for e, n in zip(names, present)}
        first = 0 if before is None else before.jumps
        self.walk = model._walk(
            self.sites,
            occupants,
            vacancy,
            temperature=temperature,
            host=host,
            seed=seed,
            first=first,
            basins=basins,
        )
        self.__steps, self.__raised, self.__made = first, 0.0, 0.0
        if before is not None:
            last = before.records.row(-1, named=True)
            self.__made = sum(last.get(f"jumps_{e}", 0.0) for e in names)
            self.__raised = before.raised * self.__made
        if matrix is not None and self.walk.matrix_sites == 0:
            raise InvalidParameter(
                f"no site of this alloy has only {matrix} in its {model.shells} shells: "
                "leave matrix out, with the vacancy_concentration of the alloy"
            )
        # an atom is known by the site it began at
        self.__start = self.sites.index(self.sites.places)
        table = system.table
        table = table.drop(
            [c for c in (*_COMPUTED, "displacements") if c in table.columns]
        )
        info = {
            k: v
            for k, v in system.info.items()
            if k not in ("energy", "virial", "stress")
        }
        self.__system = System(
            table=table, box=system.box, info=info, topology=system.topology
        )
        self.__moved = (
            np.zeros((len(system), 3)) if before is None else system["displacements"]
        )
        self.__energy = self.walk.energy(*model._energies())
        self.__last = (0.0, 0.0)  # the time of the walk, and that at matrix sites

    @property
    def time(self) -> float:
        """In s, from the time of the one vacancy of the box."""
        walk = self.walk
        if self.__matrix is None:
            passed = walk.time / self.sites.count
        else:
            passed = walk.time_per_site
        start = 0.0 if self.__before is None else self.__before.time
        return start + passed / self.__concentration

    @property
    def raised(self) -> float:
        return (self.walk.raised + self.__raised) / (
            float(self.walk.jumps.sum()) + self.__made
        )

    def run(self, steps: int, progress: Any, token: Any) -> None:
        self.walk.run(steps, progress, token)
        self.__steps += steps

    def row(self) -> tuple:
        jumps = self.walk.jumps
        energy = self.walk.energy(*self.model._energies()) - self.__energy
        if self.__before is not None:
            last = self.__before.records.row(-1, named=True)
            jumps += [last.get(f"jumps_{e}", 0) for e in self.model.elements]
            energy += last["energy"]
        time = self.time
        if not (math.isfinite(time) and math.isfinite(energy)):
            raise CalculationFailed("the time is not finite: the jumps are too slow")
        row = (self.__steps, time, energy)
        if self.__matrix is not None:
            now = (self.walk.time, self.walk.matrix_time)
            passed = now[0] - self.__last[0]
            row += ((now[1] - self.__last[1]) / passed if passed else math.nan,)
            self.__last = now
        return (*row, *jumps.tolist())

    def system(self) -> System:
        """The atoms where they are now."""
        steps = self.walk.displacements.reshape(-1, 3)[self.__start]
        positions = self.sites.positions(self.sites.places + steps)
        return self.__system.with_columns(
            positions=self.__system.box.wrap(positions)[0],
            displacements=self.__moved
            + positions
            - self.sites.positions(self.sites.places),
        )


def vacancy_monte_carlo(
    system: System | VacancyMonteCarloResult,
    model: VacancyJumpModel,
    *,
    temperature: float,
    jumps: int,
    vacancy_concentration: float,
    matrix: str | None = None,
    record_every: int | None = None,
    save_every: int | None = None,
    basins: bool = False,
    seed: int = 0,
    restart: str | os.PathLike | None = None,
    log: Any = None,
    progress: Any = None,
    cancel: Any = None,
) -> VacancyMonteCarloResult:
    """Kinetic Monte Carlo of an alloy on a crystal lattice, whose atoms change places
    with one vacancy: how the arrangement of the elements changes with time.

    Parameters
    ----------
    system : System or VacancyMonteCarloResult
        The crystal, fcc, bcc or hcp, in any orientation, periodic in all directions, with
        an ``element`` column and exactly one vacant site, relaxed or not; or the
        result of a run, which goes on.
    model : VacancyJumpModel
        The barriers of the jumps.
    temperature : float64
        Temperature in K, positive.
    jumps : int64
        Number of jumps of the vacancy, with ``basins`` of steps.
    vacancy_concentration : float64
        Vacancies per site, above 0 and below 1, to which the time belongs: with
        ``matrix`` in that pure element, without in the alloy.
    matrix : str, optional
        The element of the matrix of a dilute alloy. The time then follows from that
        which the vacancy spends where only atoms of it are in the shells of the model.
        Default None, all of the time counts.
    record_every : int64, optional
        Jumps between two records. Default a hundredth of ``jumps``.
    save_every : int64, optional
        Jumps between two states that are kept. Default None, keeping none.
    basins : bool, optional
        Takes a stay in up to eight states, between which the vacancy goes back and
        forth, and the jump that ends it in one step. Default False. The chances of the
        ways out are exact, and so are the means of the time and of the numbers of
        jumps; how the time scatters about its mean within one stay is not.
    seed : int64, optional
        Seed of the random numbers, not negative: the same seed, the same jumps.
        Default 0. A run that goes on with the seed it had makes the jumps that
        one longer run would have made.
    restart : str or os.PathLike, optional
        Writes the run so far to this file at every record, each time in the place
        of the one before. ``VacancyMonteCarloResult.read`` gives it back.
    log : str, os.PathLike or stream, optional
        Writes each record to this file, which it overwrites, or to this stream.
        Default None, writing none.
    progress : callable, optional
        Called as ``progress(done, total)`` with the jumps.
    cancel : CancelToken, optional
        Stops the run, which raises ``mdapy.errors.Cancelled``.

    Returns
    -------
    VacancyMonteCarloResult
        The atoms at the end, the records and the time.

    Raises
    ------
    InvalidParameter
        For invalid options, atoms that are not one whole crystal of the lattice with
        one vacant site, a box so small that a jump meets its own image, or a
        ``matrix`` that the alloy has nowhere.
    MissingProperty
        If the system has no elements.
    CalculationFailed
        If the time is not finite.
    Cancelled
        If cancelled.
    """
    if not isinstance(model, VacancyJumpModel):
        raise InvalidParameter(f"model must be a VacancyJumpModel, not {model!r}")
    temperature = _positive("temperature", temperature)
    jumps = _count("jumps", jumps, 1)
    concentration = _positive("vacancy_concentration", vacancy_concentration)
    if concentration >= 1:
        raise InvalidParameter(
            f"vacancy_concentration is a part of the sites, below 1, not {concentration}"
        )
    seed = _count("seed", seed, 0)
    if seed >= 2**64:
        raise InvalidParameter("seed must be below 2^64")
    record = (
        -(-jumps // 100)
        if record_every is None
        else _count("record_every", record_every, 1)
    )
    save = _every("save_every", save_every, jumps)
    before = system if isinstance(system, VacancyMonteCarloResult) else None
    if before is not None:
        system = before.system
    run = _Run(
        system, model, temperature, concentration, matrix, seed, before, bool(basins)
    )
    columns = _COLUMNS if matrix is None else (*_COLUMNS, _SHARE)
    names = [c[0] for c in columns] + [f"jumps_{e}" for e in model.elements]
    rows = [run.row()]
    states: list[System] = []

    def result() -> VacancyMonteCarloResult:
        return VacancyMonteCarloResult(
            system=run.system(),
            states=tuple(states),
            records=pl.DataFrame(rows, schema=names, orient="row"),
            jumps=rows[-1][0],
            time=rows[-1][1],
            raised=run.raised if done else 0.0,
        )

    def noted() -> None:
        row = rows[-1]
        every = (sum(row[len(columns) :]),) if basins else ()
        writer.row(*row[: len(columns)], *every)

    done = 0
    writer = _Log(log)
    try:
        if writer.on:
            writer.title("kinetic Monte Carlo of a vacancy")
            writer.comment(
                f"{run.sites.count} sites of {model.lattice}, "
                + ", ".join(f"{n} {e}" for e, n in run.composition.items())
                + ", one vacancy",
                f"barriers: {model!r}",
                f"machine: {_machine()}",
                f"temperature {temperature!r} K, {concentration!r} vacancies a site"
                + (" of the alloy" if matrix is None else f" of pure {matrix}")
                + f", seed {seed}"
                + (", basins: jumps counts steps" if basins else ""),
                "",
            )
            writer.columns((*columns, _ALL) if basins else columns)
            noted()
        token = _native_token(cancel)
        while done < jumps:
            until = min(jumps, (done // record + 1) * record, (done // save + 1) * save)

            def shown(now: int, _: int, start: int = done) -> None:
                progress(start + now, jumps)

            run.run(until - done, None if progress is None else shown, token)
            done = until
            if done % record == 0 or done == jumps:
                rows.append(run.row())
                noted()
            if done % save == 0:
                states.append(run.system())
            if restart is not None and rows[-1][0] - rows[0][0] == done:
                result().write(restart)
        return result()
    finally:
        writer.close()
