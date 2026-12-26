# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""A saddle point of the energy from one state by the dimer method of
Henkelman and Jónsson (1999): two images a short distance apart turn toward
the direction of lowest curvature, and their middle climbs along it while it
relaxes in every other direction. Each turn, conjugate to those before it,
takes one trial rotation and the curvature fitted as a function of the angle
(Heyden, Bell and Keil 2005), the force on the far image after it
interpolated. Where the curvature along the dimer is negative, the steps are
those of FIRE 2.0 on the force with its part along the dimer reversed; where
it is positive, the dimer steps up along itself by the largest step."""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from mdapy.calculators._base import Calculator
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.simulation._log import _Log, _machine, _on_gpu
from mdapy.simulation._minimize import _FTM2V, _dot, _Fire, _masses, _Neighbors
from mdapy.simulation._neb import _largest

# the columns of the log: name, format, width
_LOG_COLUMNS = (
    ("step", "{:d}", 10),
    ("max_force", "{:.6e}", 14),
    ("energy", "{:.8f}", 18),
    ("curvature", "{:.6f}", 14),
    ("turns", "{:d}", 8),
)

# A turn of the dimer by less than this, in radians, ends its turning at a
# step; at the saddle point it turns at most _POLISH times more, both of its
# images computed, until a turn is smaller than _ANGLE_SADDLE.
_ANGLE = 1e-3
_POLISH = 20
_ANGLE_SADDLE = 1e-6
# The smallest trial turn, in radians: the fit of the curvature through a
# smaller one divides by its square.
_TRIAL = 0.05


@dataclass(frozen=True)
class DimerResult(Result):
    """The outcome of ``dimer``.

    Attributes
    ----------
    system : System
        The last configuration, on the saddle point when converged, with a
        ``forces`` column and ``energy`` in ``info``.
    energy : float64
        Its energy in eV.
    mode : numpy.ndarray
        (N, 3) float64 direction of the dimer, of unit length: the direction
        of lowest curvature of the energy, along which the saddle point is a
        maximum.
    curvature : float64
        Curvature of the energy along ``mode``, in eV/Å²; negative at a
        saddle point.
    converged : bool
        Whether no force on an atom exceeds ``max_force`` and the curvature
        is negative.
    steps : int32
        Number of steps taken.
    max_force : float64
        Largest force on an atom, in eV/Å.
    computations : int32
        Number of energies and forces computed: of the middle and the far
        image of the dimer, and at the saddle point of both images.
    """

    system: System
    energy: float
    mode: np.ndarray
    curvature: float
    converged: bool
    steps: int
    max_force: float
    computations: int


def dimer(
    system: System,
    calculator: Calculator,
    *,
    mode: np.ndarray | None = None,
    seed: int = 0,
    separation: float = 0.01,
    max_force: float = 0.01,
    max_steps: int = 1000,
    max_step: float = 0.1,
    timestep: float = 0.001,
    turns: int = 4,
    callback: Any = None,
    log: Any = None,
    log_every: int = 10,
) -> DimerResult:
    """Finds a saddle point of the energy near a configuration with the
    dimer method, which needs only forces: from a state displaced from a
    minimum, the saddle point of a way out of it.

    Parameters
    ----------
    system : System
        The configuration to start from, usually a minimum with some atoms
        displaced; a ``mass`` or an ``element`` column; a ``movable`` column,
        (N, 3) bool, keeps each atom still along the directions where it is
        False.
    calculator : Calculator
        Computes energies and forces.
    mode : numpy.ndarray, optional
        (N, 3) float64 direction of the dimer to start from, of any length;
        the displacement that led away from the minimum is a good one.
        Default None: a random direction of ``seed``.
    seed : int32, optional
        Seed of the random direction to start from. Default 0.
    separation : float64, optional
        Distance between the middle of the dimer and its far image, in Å.
        Default 0.01.
    max_force : float64, optional
        Convergence: the largest force on an atom, in eV/Å. Default 0.01.
    max_steps : int32, optional
        Largest number of steps. Default 1000.
    max_step : float64, optional
        Largest displacement of an atom along x, y or z in one step, in Å,
        and that of each step up along the dimer where its curvature is
        positive. Default 0.1.
    timestep : float64, optional
        First time step of the FIRE 2.0 dynamics, in ps. Default 0.001.
    turns : int32, optional
        Largest number of turns of the dimer at each step, each computing
        the forces once more. Default 4.
    callback : callable, optional
        Called after every step as ``callback(step, system, energy,
        curvature, max_force)``; returning True stops it.
    log : str, os.PathLike or stream, optional
        Writes the search to this file, which it overwrites, or to this
        stream: a heading, the largest force, the energy, the curvature and
        the turns of the dimer every ``log_every`` steps and at the last,
        and how it ended. Lines that are not rows of numbers start with #.
        Default None, writing none.
    log_every : int32, optional
        Writes a row to the log every this many steps. Default 10.

    Returns
    -------
    DimerResult
        The saddle point, its energy, the direction of the dimer and its
        curvature.

    Raises
    ------
    InvalidParameter
        For invalid options, a mode of another shape or with no part along
        the directions the atoms may move, or a calculator that does not
        compute energies and forces.
    MissingProperty
        If the system has neither masses nor elements.
    CalculationFailed
        If an energy or a force is not finite.
    """
    if not separation > 0 or not max_force > 0:
        raise InvalidParameter("separation and max_force must be positive")
    if max_steps < 0 or not max_step > 0 or not timestep > 0:
        raise InvalidParameter(
            "max_steps must be at least 0, and max_step and timestep positive"
        )
    if isinstance(turns, bool) or not isinstance(turns, int) or turns < 1:
        raise InvalidParameter(f"turns must be a positive integer, not {turns!r}")
    if isinstance(log_every, bool) or not isinstance(log_every, int) or log_every < 1:
        raise InvalidParameter(
            f"log_every must be a positive integer, not {log_every!r}"
        )
    if (
        not isinstance(calculator, Calculator)
        or not {
            "energy",
            "forces",
        }
        <= calculator.implemented
    ):
        raise InvalidParameter("the calculator must compute energies and forces")
    masses = _masses(system)
    n = len(system)
    movable = (
        system.table["movable"].to_numpy().astype(bool)
        if "movable" in system.table.columns
        else np.ones((n, 3), dtype=bool)
    )
    # a shift of all the atoms together changes nothing: unless atoms are
    # held, the dimer neither points nor steps along one
    shifts = n > 1 and bool(movable.all()) and calculator._translation_invariant

    def free(rows: np.ndarray) -> np.ndarray:
        rows = rows * movable
        if shifts:
            rows = rows - rows.mean(axis=0)
        return rows

    def unit(rows: np.ndarray) -> np.ndarray:
        return rows / math.sqrt(_dot(rows, rows))

    if mode is None:
        start = np.random.default_rng(seed).standard_normal((n, 3))
    else:
        start = np.asarray(mode, dtype=float)
        if start.shape != (n, 3) or not np.isfinite(start).all():
            raise InvalidParameter(f"mode must be ({n}, 3) finite numbers")
    start = free(start)
    if not _dot(start, start) > 0.0:
        raise InvalidParameter("mode has no part along the directions the atoms move")
    direction = unit(start)

    neighbors = _Neighbors(calculator)
    computations = 0

    def compute(positions: np.ndarray):
        nonlocal computations
        state = system.with_columns(positions=positions)
        result = calculator.compute(
            state, ("energy", "forces"), neighbors=neighbors.of(state)
        )
        computations += 1
        if not (np.isfinite(result.energy) and np.isfinite(result.forces).all()):
            raise CalculationFailed(
                "the energy or the forces are not finite: atoms may overlap"
            )
        return state, result

    # the middle of the dimer: its state, the result there and the forces,
    # the curvature along the dimer and the turns of the last step
    middle: Any = None
    forces = np.zeros((n, 3))
    curvature = math.nan
    turned = 0

    def ends(positions: np.ndarray, f0: np.ndarray, toward: np.ndarray, central: bool):
        # the forces on the far image and the near one of a dimer along
        # toward: the near computed, or 2 F0 - F1 as if the forces were
        # linear between them
        f1 = compute(positions + separation * toward)[1].forces * movable
        if central:
            return f1, compute(positions - separation * toward)[1].forces * movable
        return f1, 2.0 * f0 - f1

    def turn(
        positions: np.ndarray, f0: np.ndarray, most: int, central: bool, least: float
    ) -> None:
        # the dimer at positions turned toward the lowest curvature, at most
        # most times, until a turn is smaller than least; the curvature
        # (F2 - F1).N / 2 dR of the forces on its images, first order in dR
        # with F2 = 2 F0 - F1, second order with F2 computed
        nonlocal direction, curvature, turned
        f1, f2 = ends(positions, f0, direction, central)
        turned = 0
        # the turning force and the direction of the turn before, this one
        # turned with the dimer
        before: Any = None
        for _ in range(most):
            c0 = _dot(f2 - f1, direction) / (2.0 * separation)
            rotational = free(f1 - f2)
            rotational = rotational - _dot(rotational, direction) * direction
            size = math.sqrt(_dot(rotational, rotational))
            # the turn the force asks for, as the trial turn of Heyden, Bell
            # and Keil
            if 0.5 * math.atan2(size / separation, 2.0 * abs(c0)) < least:
                break
            # conjugate to the turns before (Polak and Ribière), as Henkelman
            # and Jónsson's
            search = rotational
            if before is not None:
                last, along = before
                gamma = _dot(rotational, rotational - last) / _dot(last, last)
                if gamma > 0.0:
                    search = rotational + gamma * along
                    search = search - _dot(search, direction) * direction
                    if _dot(search, rotational) <= 0.0:
                        search = rotational
            length = math.sqrt(_dot(search, search))
            theta = search / length
            slope = -_dot(rotational, theta) / separation  # dC/dphi at the dimer
            trial = -0.5 * math.atan2(slope, 2.0 * abs(c0))
            trial = math.copysign(max(abs(trial), _TRIAL), trial)
            n1 = unit(free(direction * math.cos(trial) + theta * math.sin(trial)))
            f1_trial, f2_trial = ends(positions, f0, n1, central)
            turned += 1
            c1 = _dot(f2_trial - f1_trial, n1) / (2.0 * separation)
            # C(phi) = a0 / 2 + a1 cos 2 phi + b1 sin 2 phi through both
            b1 = 0.5 * slope
            a1 = (c0 - c1 + b1 * math.sin(2.0 * trial)) / (1.0 - math.cos(2.0 * trial))
            a0 = 2.0 * (c0 - a1)
            angle = 0.5 * math.atan(b1 / a1) if a1 != 0.0 else 0.25 * math.pi

            def fitted(phi: float) -> float:
                return 0.5 * a0 + a1 * math.cos(2.0 * phi) + b1 * math.sin(2.0 * phi)

            if fitted(angle) > c0:
                angle += 0.5 * math.pi
            # the forces on both images at the new angle, exact for forces
            # linear between them
            a = math.sin(trial - angle) / math.sin(trial)
            b = math.sin(angle) / math.sin(trial)
            c = 1.0 - math.cos(angle) - math.sin(angle) * math.tan(0.5 * trial)
            f1 = a * f1 + b * f1_trial + c * f0
            f2 = a * f2 + b * f2_trial + c * f0
            before = (
                rotational,
                length * (theta * math.cos(angle) - direction * math.sin(angle)),
            )
            direction = unit(
                free(direction * math.cos(angle) + theta * math.sin(angle))
            )
            if abs(angle) < least:
                break
        curvature = _dot(f2 - f1, direction) / (2.0 * separation)

    def evaluate(positions: np.ndarray) -> np.ndarray:
        nonlocal middle, forces
        middle = compute(positions)
        forces = middle[1].forces * movable
        turn(positions, forces, turns, False, _ANGLE)
        along = _dot(forces, direction)
        if curvature < 0.0:
            effective = forces - 2.0 * along * direction
        else:
            effective = -along * direction
        return free(effective)

    def converged() -> bool:
        return _largest(forces) < max_force and curvature < 0.0

    writer = _Log(log)

    def write() -> None:
        writer.row(step, _largest(forces), float(middle[1].energy), curvature, turned)

    inverse_mass = (_FTM2V / masses)[:, None]
    positions = np.array(system["positions"], dtype=float)
    fire = _Fire(positions, evaluate(positions), inverse_mass, timestep, max_step)
    step = 0

    def climb() -> None:
        # where the curvature is positive, a step of max_step up along the
        # dimer, as Henkelman and Jónsson's, and the dynamics anew from there
        nonlocal fire
        up = -1.0 if _dot(forces, direction) > 0.0 else 1.0
        x = fire.variables + up * max_step / np.abs(direction).max() * direction
        fire = _Fire(x, evaluate(x), inverse_mass, timestep, max_step)

    try:
        if writer.on:
            writer.title("dimer (FIRE 2.0)")
            writer.comment(
                f"{n} atoms",
                f"potential: {calculator!r}",
                *([f"GPU: {on}"] if (on := _on_gpu(calculator)) is not None else []),
                f"machine: {_machine()}",
                f"separation {separation!r} Å, max_force {max_force!r} eV/Å, "
                f"max_steps {max_steps}, turns {turns}",
                "",
            )
            writer.columns(_LOG_COLUMNS)
            if not converged():  # else written with the turned dimer
                write()
        while not converged() and step < max_steps:
            step += 1
            if curvature > 0.0:
                climb()
            else:
                fire.advance(evaluate)
            if step % log_every == 0 and not converged():
                write()
            if callback is not None and callback(
                step,
                middle[1].attach(middle[0]),
                float(middle[1].energy),
                curvature,
                _largest(forces),
            ):
                break
        if converged():
            # the direction and the curvature of the saddle point to the
            # second order in the separation: turned with both images
            # computed, and the curvature along the last direction
            turn(fire.variables, forces, _POLISH, True, _ANGLE_SADDLE)
            f1, f2 = ends(fire.variables, forces, direction, central=True)
            curvature = _dot(f2 - f1, direction) / (2.0 * separation)
        if writer.on:
            if converged() or step % log_every != 0:
                write()
            how = (
                "converged"
                if converged()
                else (
                    "stopped by the callback"
                    if step < max_steps
                    else "reached max_steps"
                )
            )
            writer.comment(f"{how} after {step} steps, {writer.wall:.2f} s")
    finally:
        writer.close()
    return DimerResult(
        system=middle[1].attach(middle[0]),
        energy=float(middle[1].energy),
        mode=direction.copy(),
        curvature=float(curvature),
        converged=converged(),
        steps=step,
        max_force=_largest(forces),
        computations=computations,
    )
