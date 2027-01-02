# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Structures of a glass or a liquid that a potential and measured scattering
both favor, by molecular dynamics that cools with the energy of the measured
data added to the potential (mdapy.calculators.MeasuredScattering)."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from mdapy.calculators._base import Calculator
from mdapy.calculators._overlay import Overlay
from mdapy.calculators._scattering import (
    MeasuredScattering,
    ScatteringComparison,
    ScatteringData,
)
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.simulation._controls import _temperatures
from mdapy.simulation._dynamics import MolecularDynamics
from mdapy.simulation._log import _apart, _Log, _machine
from mdapy.simulation.monte_carlo._kmc import _count, _positive

# the part of the steps at the first temperature before the cooling, in which
# the starts of two models forget each other
_HELD = 0.1


@dataclass(frozen=True)
class StructureRefinementResult(Result):
    """Models of a structure and how near they are to the measurement.

    Attributes
    ----------
    systems : tuple of System
        The models at the end of their runs.
    comparison : ScatteringComparison
        The measured curves beside the mean of the models, with the scatter
        among them.
    records : polars.DataFrame
        For each model every ``record_every`` steps: ``model`` and ``step``
        (int64), ``temperature`` in K, ``energy``, the energy of the potential
        alone in eV, ``misfit``, the mean squared difference from the data in
        units of the squared error, and ``misfit_0``, ``misfit_1``, ..., that
        of each curve (float64).
    """

    systems: tuple[System, ...]
    comparison: ScatteringComparison
    records: pl.DataFrame


def refine_structure(
    system: System,
    potential: Calculator,
    data: ScatteringData | Sequence[ScatteringData],
    *,
    weight: float,
    temperature: float | tuple[float, float],
    steps: int,
    timestep: float = 0.002,
    cutoff: float = 15.0,
    models: int = 5,
    record_every: int = 100,
    seed: int = 0,
    log: Any = None,
    progress: Any = None,
    cancel: Any = None,
) -> StructureRefinementResult:
    """Models of a glass or a liquid that agree with measured scattering and
    have a low energy: several runs of molecular dynamics in a box that stays,
    from different velocities, with ``MeasuredScattering`` added to the
    potential.

    Parameters
    ----------
    system : System
        The atoms, at the density of the sample, in a box periodic in every
        direction and at least twice the cutoff across.
    potential : Calculator
        The potential, on the processor.
    data : ScatteringData or sequence of ScatteringData
        The measured curves.
    weight : float64
        The weight of the data in eV per atom, as of ``MeasuredScattering``.
    temperature : float64 or (float64, float64)
        The temperature of the runs in K, or the first and the last: then a
        tenth of the steps at the first, and the rest cooling evenly.
    steps : int64
        Steps of each run, at least 10.
    timestep : float64, optional
        Time step in ps. Default 0.002.
    cutoff : float64, optional
        The longest distance in Å of the pairs that count for the data.
        Default 15.
    models : int32, optional
        Number of runs, and of models. Default 5.
    record_every : int64, optional
        Records the energy and the agreement every this many steps.
        Default 100.
    seed : int64, optional
        Seed of the velocities and the thermostats, not negative: the same
        seed, the same models. Default 0.
    log : str, os.PathLike or stream, optional
        Writes each record to this file, which it overwrites, or to this
        stream. Default None, writing none.
    progress : callable, optional
        Called as ``progress(done, total)`` with the steps of all the runs.
    cancel : CancelToken, optional
        Stops the runs, which raises ``mdapy.errors.Cancelled``.

    Returns
    -------
    StructureRefinementResult
        The models, the comparison and the records.

    Raises
    ------
    InvalidParameter
        For invalid options, or data, a box or a potential that cannot be
        used.
    CalculationFailed
        If a fitted scale is not positive, or the run is not stable.
    Cancelled
        If cancelled.
    """
    if not isinstance(potential, Calculator):
        raise InvalidParameter(f"potential must be a Calculator, not {potential!r}")
    if potential.device != "cpu":
        raise InvalidParameter(
            "the measured scattering is computed on the processor: take the "
            'potential with device="cpu"'
        )
    if temperature is None:
        raise InvalidParameter("temperature is needed, one or the first and the last")
    first, last = _temperatures(temperature)
    steps = _count("steps", steps, 10)
    timestep = _positive("timestep", timestep)
    models = _count("models", models, 1)
    every = _count("record_every", record_every, 1)
    seed = _count("seed", seed, 0)
    measured = MeasuredScattering(data, _positive("weight", weight), cutoff)
    both = Overlay([potential, measured])
    held = int(_HELD * steps) if first != last else 0
    stages = (
        [(held, first), (steps - held, (first, last))] if held else [(steps, first)]
    )
    _apart(log, potential)
    sets = len(measured.data)
    columns = (
        ("model", "{:d}", 7),
        ("step", "{:d}", 10),
        ("temperature", "{:.3f}", 14),
        ("energy", "{:.8f}", 20),
        ("misfit", "{:.4f}", 14),
        *((f"misfit_{k}", "{:.4f}", 14) for k in range(sets)),
    )
    measured._misfits(system)  # raises now what the box or the elements are not for
    writer = _Log(log)
    rows: list[tuple] = []
    systems = []
    try:
        if writer.on:
            writer.title("refinement of a structure against measured scattering")
            writer.comment(
                f"{len(system)} atoms, {models} models",
                f"potential: {potential!r}",
                *(f"data: {d!r}" for d in measured.data),
                f"machine: {_machine()}",
                f"weight {measured.weight!r} eV per atom, cutoff "
                f"{measured.pair_cutoff!r} Å, {first!r} to {last!r} K in {steps} "
                f"steps of {timestep!r} ps, seed {seed}",
                "",
            )
            writer.columns(columns)
        for model in range(models):
            # two numbers of each model, whatever the number of models
            velocities, thermostat = (
                int(v)
                for v in np.random.default_rng([seed, model]).integers(1, 2**31, 2)
            )
            with MolecularDynamics(system, both, timestep=timestep) as md:
                md.velocities(first, seed=velocities)
                done = model * steps
                for count, target in stages:
                    run = md.iterate(
                        count,
                        save_every=every,
                        thermo=every,
                        ensemble="nvt",
                        temperature=target,
                        thermostat="langevin",
                        seed=thermostat,
                        progress=_after(progress, done, models * steps),
                        cancel=cancel,
                    )
                    try:
                        for frame in run:
                            rows.append(_record(model, md, measured, frame))
                            writer.row(*rows[-1])
                    except InvalidParameter as error:  # atoms far away
                        raise CalculationFailed(
                            f"the run of model {model} did not stay stable, as when "
                            "the data pull too hard at a structure far from them: "
                            "take a smaller weight first, or a shorter time step "
                            f"({error})"
                        ) from None
                    done += count
                systems.append(md.system)
                if rows[-1][1] != md.step:
                    rows.append(_record(model, md, measured, systems[-1]))
                    writer.row(*rows[-1])
    finally:
        writer.close()
    return StructureRefinementResult(
        systems=tuple(systems),
        comparison=measured.compare(systems),
        records=pl.DataFrame(
            rows,
            schema={
                name: pl.Int64 if form == "{:d}" else pl.Float64
                for name, form, _ in columns
            },
            orient="row",
        ),
    )


def _after(progress: Any, before: int, total: int) -> Any:
    """What a run after that many steps of other runs reports, to progress."""
    if progress is None:
        return None
    return lambda now, _: progress(before + now, total)


def _record(
    model: int, md: MolecularDynamics, measured: MeasuredScattering, frame: System
) -> tuple:
    """The row of a model at the step that the dynamics recorded last."""
    state = md._latest
    misfits, energy = measured._misfits(frame)
    return (
        model,
        int(state["step"]),
        float(state["temperature"]),
        float(state["potential_energy"]) - energy,
        *misfits,
    )
