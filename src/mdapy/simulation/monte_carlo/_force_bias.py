# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Force-bias Monte Carlo (Mees et al. 2012, Bal and Neyts 2014): every atom
moves in every move, drawn towards its force, and no move is rejected. The
rule and its derivation are in monte_carlo/force_bias.h; the atoms are those
of the dynamics (_integrator.py), on the processor or on the GPU."""

from dataclasses import dataclass
from typing import Any

import polars as pl

from mdapy.calculators._base import Calculator
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import Cancelled, InvalidParameter
from mdapy.simulation._integrator import _Native
from mdapy.simulation._log import _apart, _Log, _machine
from mdapy.simulation.monte_carlo._kmc import _count, _positive
from mdapy.simulation.monte_carlo._swap import _mask_of

_COLUMNS = (
    ("moves", "{:d}", 12),
    ("energy", "{:.6f}", 18),
    ("sampled_temperature", "{:.3f}", 21),
)


@dataclass(frozen=True)
class ForceBiasResult(Result):
    """The outcome of ``force_bias_monte_carlo``.

    Attributes
    ----------
    system : System
        The atoms after the last move, with ``energy`` in ``info`` and their
        periodic images in the column ``image``; the velocities are those
        the system came with.
    records : polars.DataFrame
        The start and then one row every ``record_every`` moves and at the
        last: ``moves`` (int64), ``energy`` (float64, eV) and
        ``sampled_temperature`` (float64, K), the temperature at which atoms
        of a solid near equilibrium feel the forces that these feel. The
        part above the temperature given is the error of the length of the
        moves. During a relaxation it tells nothing.
    """

    system: System
    records: pl.DataFrame


def force_bias_monte_carlo(
    system: System,
    calculator: Calculator,
    *,
    temperature: float,
    moves: int,
    max_move: float,
    mask: Any = None,
    record_every: int = 100,
    seed: int = 0,
    log: Any = None,
    progress: Any = None,
    cancel: Any = None,
) -> ForceBiasResult:
    """Force-bias Monte Carlo of the places of the atoms: in each move every
    atom moves at random, drawn towards the force on it, in a box that stays.
    The moves lead to equilibrium at a temperature, but not along a path in
    time, and the longer they are, the higher the temperature they sample.

    Parameters
    ----------
    system : System
        The atoms, with a ``mass`` or an ``element`` column; a ``movable``
        column, (N, 3) bool, keeps each atom still along the directions
        where it is False.
    calculator : Calculator
        The potential, any that gives energies and forces, without magnetic
        moments.
    temperature : float64
        Temperature in K, positive.
    moves : int64
        Number of moves, each of every atom with one computation of the
        forces.
    max_move : float64
        The longest move along an axis of the lightest atom of the system in
        Å, positive. That of an atom of mass m is shorter by the fourth root
        of the ratio of the masses.
    mask : numpy.ndarray, optional
        (N,) bool, the atoms that move. Default all.
    record_every : int64, optional
        Records the energy every this many moves. Default 100.
    seed : int64, optional
        Seed of the draws, not negative: the same seed, the same moves, for
        any number of threads. Default 0.
    log : str, os.PathLike or stream, optional
        Writes each record to this file, which it overwrites, or to this
        stream. Default None, writing none.
    progress : callable, optional
        Called as ``progress(done, total)`` with the moves, at each record.
    cancel : CancelToken, optional
        Stops the run, which raises ``mdapy.errors.Cancelled``.

    Returns
    -------
    ForceBiasResult
        The atoms at the end and the records.

    Raises
    ------
    InvalidParameter
        For invalid options, a calculator without forces or with magnetic
        moments, or no atom that moves.
    MissingProperty
        If the system has neither masses nor elements.
    CalculationFailed
        If the energy or the forces are not finite.
    Cancelled
        If cancelled.
    """
    temperature = _positive("temperature", temperature)
    moves = _count("moves", moves, 1)
    max_move = _positive("max_move", max_move)
    every = _count("record_every", record_every, 1)
    seed = _count("seed", seed, 0)
    if seed >= 2**64:
        raise InvalidParameter("seed must be below 2^64")
    mask = _mask_of(mask, len(system))
    _apart(log, calculator)
    atoms = _Native(system, calculator, 1.0)  # the time step is not used
    atoms.set_force_bias(max_move, mask, seed)

    def asked() -> None:
        if cancel is not None and cancel.cancelled:
            raise Cancelled("force-bias Monte Carlo was cancelled")

    writer = _Log(log)
    try:
        rows = [(0, *atoms.force_bias(0, temperature))]
        if writer.on:
            moving = len(system) if mask is None else int(mask.sum())
            writer.title("force-bias Monte Carlo")
            writer.comment(
                f"{len(system)} atoms, {moving} of them may move",
                f"potential: {calculator!r}",
                f"machine: {_machine()}",
                atoms.describe(),
                f"temperature {temperature!r} K, max_move {max_move!r} Å, seed {seed}",
                "",
            )
            writer.columns(_COLUMNS)
            writer.row(*rows[0])
        for start in range(0, moves, every):
            done = min(start + every, moves)
            rows.append((done, *atoms.force_bias(done - start, temperature, asked)))
            writer.row(*rows[-1])
            if progress is not None:
                progress(done, moves)
    finally:
        writer.close()
    out = atoms.system
    table = out.table
    if "velocities" not in system.table.columns:
        table = table.drop("velocities")
    else:  # not turned to the frame of the dynamics and back
        table = table.with_columns(system.table["velocities"])
    info = {k: v for k, v in system.info.items() if k not in _OUT_OF_DATE}
    return ForceBiasResult(
        system=System(table=table, box=out.box, info=info | {"energy": rows[-1][1]}),
        records=pl.DataFrame(
            rows,
            schema={
                name: pl.Int64 if form == "{:d}" else pl.Float64
                for name, form, _ in _COLUMNS
            },
            orient="row",
        ),
    )


# what was computed of the system before the moves
_OUT_OF_DATE = ("virial", "stress", "entropy_term")
