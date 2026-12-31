# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The core of a dislocation relaxed in a small cylinder whose outer atoms
follow as those of an infinite crystal, by the Green function of the lattice."""

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from mdapy._core.core import memory_bytes
from mdapy.calculators import Calculator
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.properties._force_constants import ForceConstants
from mdapy.properties._line_lattice import SHIFTED, LineLattice
from mdapy.properties._phonons import Phonons
from mdapy.simulation._log import _apart, _Log, _machine, _on_gpu

if TYPE_CHECKING:
    from numpy.typing import NDArray

_HISTORY = 20  # the steps that the quasi-Newton method remembers
# a step counts only if the forces fall along it by more than this part
# (Å²/eV) of their change squared
_CURVATURE = 1e-6
# the Green function takes at most this part of the memory of the machine
_MEMORY = 0.5
# the columns of the log: name, format, width
_LOG_COLUMNS = (("step", "{:d}", 8), ("max_force", "{:.6e}", 16))


@dataclass(frozen=True)
class RelaxedDislocationResult(Result):
    """A dislocation core relaxed by ``relax_dislocation``.

    It has no energy: that of the calculator contains the surface of the
    cylinder, which changes as the outer atoms move, and the energy of a
    dislocation in an infinite crystal is infinite.

    Attributes
    ----------
    system : System
        The last configuration, all atoms of the cylinder.
    converged : bool
        Whether every force on the free atoms fell below ``max_force``.
    steps : int32
        Number of steps taken, each with one calculation of the forces.
    forces : numpy.ndarray
        (N, 3) float64 last forces in eV/Å, without those of the surface; NaN
        for the outer atoms, whose forces are not those of a crystal.
    max_forces : numpy.ndarray
        (steps + 1,) float64 largest force on a free atom in eV/Å at the start
        and after each step.
    surface_force : float64
        The largest force in eV/Å that the surface exerts on a free atom of
        the undisplaced cylinder, where it would be zero in a crystal. It is
        subtracted; a large one says that the outer shell is too thin.
    """

    system: System
    converged: bool
    steps: int
    forces: "NDArray[np.float64]"
    max_forces: "NDArray[np.float64]"
    surface_force: float


def _same_atoms(start: System, system: System) -> None:
    if len(start) != len(system) or not np.allclose(
        start.box.matrix, system.box.matrix, atol=1e-6
    ):
        raise InvalidParameter("start must have the atoms and the box of system")


def _regions(system: System, reference: System) -> np.ndarray:
    """The indices of the free atoms, the input checked."""
    if len(system) != len(reference):
        raise InvalidParameter(
            f"reference has {len(reference)} atoms and system {len(system)}: it must be "
            "the same cylinder with displaced=False"
        )
    if tuple(system.box.pbc) != (False, False, True):
        raise InvalidParameter("system must be periodic along z alone")
    if not np.allclose(system.box.matrix, reference.box.matrix, atol=1e-6):
        raise InvalidParameter("system and reference must have the same box")
    if "movable" not in system.table.columns:
        raise InvalidParameter(
            "system needs a movable column, False for the outer atoms, as "
            "dislocation_cylinder makes it"
        )
    movable = system["movable"].astype(bool)
    if movable.ndim != 2 or (movable != movable[:, :1]).any():
        raise InvalidParameter(
            "movable must be the same along x, y and z for each atom"
        )
    free = np.flatnonzero(movable[:, 0])
    if len(free) == 0 or len(free) == len(system):
        raise InvalidParameter(
            "system needs both free atoms and outer atoms: give dislocation_cylinder "
            "a radius larger than fixed, and fixed larger than 0"
        )
    return free


class _Response:
    """The steps of all atoms under forces on the free ones: those of the
    Green function, corrected by what earlier steps showed (L-BFGS)."""

    def __init__(self, green: np.ndarray, free: np.ndarray):
        # the same translation for every force makes it positive definite and
        # changes no force
        translation = 1.5 * np.abs(green).max()
        for axis in range(3):
            green[axis::3, axis::3] += translation
        self.green = green
        self.free = (3 * free[:, None] + np.arange(3)).ravel()
        self.pairs: list = []

    def step(self, forces: np.ndarray) -> np.ndarray:
        """(3 N,) the step in Å for the forces (3 free,)."""
        q, parts = forces.copy(), []
        for step, change, product in reversed(self.pairs):
            part = step[self.free] @ q / product
            q -= part * change
            parts.append(part)
        out = self.green @ q
        for (step, change, product), part in zip(self.pairs, reversed(parts)):
            out += (part - change @ out[self.free] / product) * step
        return out

    def reaching(self, displacements: np.ndarray) -> np.ndarray:
        """(3 N,) the displacements of all atoms when those of the free ones
        are (3 free,)."""
        return self.green @ np.linalg.solve(self.green[self.free], displacements)

    def learn(self, step: np.ndarray, change: np.ndarray) -> None:
        """That the forces fell by change (3 free,) along a step."""
        product = step[self.free] @ change
        if product > _CURVATURE * (change @ change):
            self.pairs = [*self.pairs, (step, change, product)][-_HISTORY:]


def relax_dislocation(
    system: System,
    reference: System,
    calculator: Calculator,
    force_constants: Phonons | ForceConstants,
    *,
    start: System | None = None,
    max_force: float = 1e-3,
    max_steps: int = 200,
    max_step: float = 0.2,
    callback: Any = None,
    log: Any = None,
) -> RelaxedDislocationResult:
    """Relaxes the core of a dislocation in a small cylinder as if it lay in
    an infinite crystal: the outer atoms do not stay fixed but follow the inner
    ones by the Green function of the lattice (flexible boundary).

    Parameters
    ----------
    system : System
        The cylinder of ``dislocation_cylinder``, its atoms in the elastic
        field of the dislocation; give other places to begin with as start.
        The atoms whose ``movable`` is True are free: their forces vanish at
        the end. The others, the shell of thickness ``fixed``, move with
        them, and their forces are ignored. The shell must be so thick that
        the surface hardly acts on the free atoms.
    reference : System
        The same cylinder with ``displaced=False``.
    calculator : Calculator
        Computes the forces.
    force_constants : Phonons or ForceConstants
        The force constants of the crystal, in a cell with the axes and the
        period along z of the cylinder. One cell along z is enough in the
        supercell.
    start : System, optional
        The same atoms in another configuration to begin with, such as one
        whose core was moved a little at random, or the result of an earlier
        relaxation. Only the places of the free atoms count: the outer atoms
        follow them, so that they do not depend on the way to the result.
        Default None, which begins with system.
    max_force : float64, optional
        Convergence: the largest force on a free atom, in eV/Å. Default 1e-3.
    max_steps : int32, optional
        Largest number of steps. Default 200.
    max_step : float64, optional
        Largest displacement of an atom in one step, in Å. Default 0.2.
    callback : callable, optional
        Called after every step as ``callback(step, system, max_force)``;
        returning True stops the relaxation.
    log : str, os.PathLike or stream, optional
        Writes the largest force at the start and after each step to this
        file, which it overwrites, or to this stream, such as ``sys.stdout``.
        Default None, writing none.

    Returns
    -------
    RelaxedDislocationResult
        The relaxed cylinder, its forces and whether it converged. Reaching
        ``max_steps`` before that warns. It contains no energy: that of the
        calculator includes the surface of the cylinder.

    Raises
    ------
    InvalidParameter
        If the cylinders or start do not belong together, have no free or no
        outer atoms, the force constants are not those of their crystal or
        not stable, the sublattices of the crystal shift under strain (as in
        diamond) and ``dislocation_cylinder`` was not given its
        ``force_constants``, the calculator computes no forces, an option is
        invalid, or the Green function would need more than half of the
        memory of the machine.
    """
    if "forces" not in calculator.implemented:
        raise InvalidParameter(f"{type(calculator).__name__} does not compute forces")
    for name, value in (("max_force", max_force), ("max_step", max_step)):
        if not value > 0:
            raise InvalidParameter(f"{name} must be positive, not {value!r}")
    if (
        isinstance(max_steps, bool)
        or not isinstance(max_steps, (int, np.integer))
        or max_steps < 0
    ):
        raise InvalidParameter(
            f"max_steps must be a non-negative integer, not {max_steps!r}"
        )
    free = _regions(system, reference)
    if start is not None:
        _same_atoms(start, system)
    lattice = LineLattice(force_constants)
    height = system.box.matrix[2, 2]
    if abs(lattice.period - height) > 1e-3:
        raise InvalidParameter(
            f"the cell of force_constants is {lattice.period:.4f} Å long along z and "
            f"the cylinder {height:.4f} Å: they must have the same period"
        )
    if lattice.shifted() and not system.info.get(SHIFTED, False):
        raise InvalidParameter(
            "a strain shifts the sublattices of this crystal against each other, which "
            "the elastic field of the outer atoms does not contain: give force_constants "
            "to dislocation_cylinder too"
        )
    size, memory = 72 * len(system) * len(free), memory_bytes()
    if memory and size > _MEMORY * memory:  # 0 where the system does not tell
        raise InvalidParameter(
            f"the Green function between {len(free)} free atoms and all {len(system)} "
            f"takes {size / 1e9:.0f} GB, more than half of the memory of this machine: "
            "take a smaller cylinder"
        )
    _apart(log, calculator)
    writer = _Log(log)
    try:
        if writer.on:
            writer.title("relaxation of a dislocation with a flexible boundary")
            writer.comment(
                f"{len(system)} atoms, {len(free)} of them free",
                f"potential: {calculator!r}",
                *([f"GPU: {on}"] if (on := _on_gpu(calculator)) is not None else []),
                f"machine: {_machine()}",
                f"max_force {max_force!r} eV/Å, max_steps {max_steps}, "
                f"max_step {max_step!r} Å",
            )
        surface = calculator.compute(reference, ("forces",)).forces
        surface_force = float(np.linalg.norm(surface[free], axis=1).max())
        response = _Response(
            lattice.between(reference, np.arange(len(system)), free), free
        )
        writer.comment(f"force of the surface {surface_force:.3e} eV/Å, subtracted", "")
        writer.columns(_LOG_COLUMNS)

        def evaluate(current: System) -> tuple[np.ndarray, float]:
            forces = calculator.compute(current, ("forces",)).forces - surface
            return forces, float(np.linalg.norm(forces[free], axis=1).max())

        current = system
        if start is not None:
            apart = start["positions"][free] - system["positions"][free]
            apart[:, 2] -= np.round(apart[:, 2] / height) * height  # if wrapped
            current = system.with_columns(
                positions=system["positions"]
                + response.reaching(apart.ravel()).reshape(-1, 3)
            )
        forces, largest = evaluate(current)
        history = [largest]
        writer.row(0, largest)
        stopped = False
        while not largest < max_force and len(history) <= max_steps and not stopped:
            step = response.step(forces[free].ravel())
            longest = np.linalg.norm(step.reshape(-1, 3), axis=1).max()
            step *= min(1.0, max_step / longest)
            before = forces[free]
            current = current.with_columns(
                positions=current["positions"] + step.reshape(-1, 3)
            )
            forces, largest = evaluate(current)
            response.learn(step, (before - forces[free]).ravel())
            history.append(largest)
            writer.row(len(history) - 1, largest)
            if callback is not None:
                stopped = bool(callback(len(history) - 1, current, largest))
        converged, steps = largest < max_force, len(history) - 1
        how = (
            "converged" if converged else "stopped" if stopped else "reached max_steps"
        )
        writer.comment(f"{how} after {steps} steps, {writer.wall:.2f} s")
    finally:
        writer.close()
    if not converged and not stopped:
        warnings.warn(
            f"the dislocation is not relaxed after max_steps={max_steps}: the largest "
            f"force is {largest:.3g} eV/Å, max_force {max_force:.3g}; raise max_steps, "
            "and check converged of the result",
            stacklevel=2,
        )
    outside = np.ones(len(system), dtype=bool)
    outside[free] = False
    forces = np.where(outside[:, None], np.nan, forces)
    return RelaxedDislocationResult(
        system=current,
        converged=bool(converged),
        steps=steps,
        forces=forces,
        max_forces=np.array(history),
        surface_force=surface_force,
    )
