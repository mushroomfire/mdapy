# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The electronic stopping power of a projectile in a crystal: an atom taken
at a constant velocity through the others at rest while the electrons follow
the time-dependent equations of Kohn and Sham; what they gain per length of its
path, and the force that holds it back. The electrons are on the GPU
(src/dft/propagation); the runs, their averages, their log and their files
are here."""

import contextlib
import hashlib
import json
import math
import os
import time
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from mdapy import units
from mdapy.calculators._base import Calculator
from mdapy.calculators._dft.calculator import BOHR, DFT, HARTREE
from mdapy.core._together import together
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.properties._phonons import _masses

# the atomic unit of time in ps, hbar / hartree
_TIME = units.PLANCK / (2.0 * math.pi) / HARTREE
# seconds between two writes of the state of a run
_SAVE = 300.0
# a path that comes back this near a line it took before, in Å, meets the
# electrons it disturbed there
_SAME_LINE = 1.0

_COLUMNS = (
    ("energy", "{:.6g}", 12),
    ("step", "{:d}", 8),
    ("time", "{:.6f}", 12),
    ("path", "{:.4f}", 10),
    ("gain", "{:.6f}", 14),
    ("work", "{:.6f}", 14),
    ("force", "{:.6f}", 13),
    ("norm_error", "{:.1e}", 12),
)


@dataclass(frozen=True)
class StoppingPower(Result):
    """The electronic stopping power of a projectile along one line through a
    crystal.

    Attributes
    ----------
    projectile : str
        The element of the projectile.
    direction : numpy.ndarray
        (3,) float64 unit vector of its velocity.
    energies : numpy.ndarray
        (E,) float64 its kinetic energies in eV, ascending.
    velocities : numpy.ndarray
        (E,) float64 its speeds in Å/ps.
    stopping : numpy.ndarray
        (E,) float64 the stopping power in eV/Å at each energy, from the
        energy the electrons gained.
    force_stopping : numpy.ndarray
        (E,) float64 the same from the force on the projectile.
    skip : float64
        The length in Å at the start of the path that the averages leave out.
    paths : tuple of numpy.ndarray
        For each energy the (T,) float64 lengths of the path in Å at the steps
        of the run, from 0.
    gains : tuple of numpy.ndarray
        For each energy the (T,) float64 energy in eV that the electrons and
        the atoms gained since the start.
    forces : tuple of numpy.ndarray
        For each energy the (T,) float64 force on the projectile against its
        velocity in eV/Å.
    """

    projectile: str
    direction: np.ndarray
    energies: np.ndarray
    velocities: np.ndarray
    stopping: np.ndarray
    force_stopping: np.ndarray
    skip: float
    paths: tuple[np.ndarray, ...]
    gains: tuple[np.ndarray, ...]
    forces: tuple[np.ndarray, ...]

    def __post_init__(self):
        super().__post_init__()
        for arrays in (self.paths, self.gains, self.forces):
            for array in arrays:
                array.flags.writeable = False

    def table(self) -> tuple[np.ndarray, np.ndarray]:
        """The table that ``ElectronicStopping`` takes for the element of the
        projectile.

        Returns
        -------
        tuple of numpy.ndarray
            ``energies`` in eV and ``stopping`` in eV/Å, each (E,) float64; a
            stopping power below 0, as the rest of the averages of an
            insulator below its threshold, as 0.
        """
        return self.energies.copy(), np.maximum(self.stopping, 0.0)

    def averaged(self, skip: float, distance: float | None = None) -> "StoppingPower":
        """The stopping power averaged over another part of the paths.

        Parameters
        ----------
        skip : float64
            The length in Å at the start of the path to leave out.
        distance : float64, optional
            The length of the path in Å at which the average ends. Default its
            end.

        Returns
        -------
        StoppingPower
            The same runs with other averages.

        Raises
        ------
        InvalidParameter
            For a part of the path that is empty or beyond its end.
        """
        found = [
            _average(x, e, f, skip, distance)
            for x, e, f in zip(self.paths, self.gains, self.forces)
        ]
        return replace(
            self, skip=float(skip),
            stopping=np.array([a for a, _ in found]),
            force_stopping=np.array([b for _, b in found]),
        )  # fmt: skip


def _average(
    path: np.ndarray, gain: np.ndarray, force: np.ndarray, skip: float,
    distance: float | None = None,
) -> tuple[float, float]:  # fmt: skip
    """The mean rise of gain and the mean of force over path from skip to
    distance under the window sin^2, which goes to 0 with its slope at both
    ends: what repeats along the path leaves the mean without its period being
    known."""
    end = float(path[-1]) if distance is None else float(distance)
    if not 0.0 <= skip < end <= path[-1] * (1.0 + 1e-9):
        raise InvalidParameter(
            f"the average from {skip:g} to {end:g} Å is not within the path of "
            f"{path[-1]:g} Å"
        )
    x = (path - skip) / (end - skip)
    inside = (x > 0.0) & (x < 1.0)
    if np.count_nonzero(inside) < 8:
        raise InvalidParameter("the average holds fewer than 8 steps of the path")
    x, y = x[inside], path[inside]
    window = np.sin(math.pi * x) ** 2
    slope = np.sin(2.0 * math.pi * x)  # of the window, up to a factor
    slope -= slope.mean()
    return (
        float(slope @ gain[inside] / (slope @ y)),
        float(window @ force[inside] / window.sum()),
    )


def _returns(matrix: np.ndarray, direction: np.ndarray, distance: float) -> float:
    """The length in Å after which a path along a unit vector comes within
    _SAME_LINE of a periodic image of its own line; inf when that is not
    before distance."""
    inverse = np.linalg.inv(matrix)
    # every lattice vector within distance + _SAME_LINE of the origin
    reach = np.ceil((distance + _SAME_LINE) * np.linalg.norm(inverse, axis=0))
    counts = np.meshgrid(*(np.arange(-n, n + 1) for n in reach), indexing="ij")
    vectors = np.stack([c.ravel() for c in counts], axis=1) @ matrix
    along = vectors @ direction
    beside = np.linalg.norm(vectors - along[:, None] * direction, axis=1)
    found = along[(along > _SAME_LINE) & (along < distance) & (beside < _SAME_LINE)]
    return float(found.min()) if len(found) else math.inf


def _write(path: Path, arrays: dict[str, Any]) -> None:
    """The arrays in an npz at path, whole or not at all."""
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as file:
        np.savez(file, **arrays)
        file.flush()
        os.fsync(file.fileno())
    os.replace(part, path)


def _read(path: Path, key: str, of: str = "a stopping") -> dict[str, np.ndarray] | None:
    """The arrays of path, None without the file; InvalidParameter for those
    of another run. of: what runs, for the message."""
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as file:
            arrays = {name: file[name] for name in file.files}
        same = str(arrays["key"]) == key
    except (OSError, ValueError, KeyError, EOFError) as error:
        raise InvalidParameter(f"{path} is not a file of {of}: {error}") from None
    if not same:
        raise InvalidParameter(
            f"{path} belongs to a run of another system, calculator or "
            f"{'path' if of == 'a stopping' else 'pulse'}: give restart another folder"
        )
    return arrays


class _Processes:
    """The processes of a calculator that take a run in real time together: the
    first reads and writes the files, and writes the log."""

    def __init__(self, comm: Any):
        self.__comm = None if comm is None or comm.Get_size() == 1 else comm
        self.first = comm is None or comm.Get_rank() == 0

    def agreed(self, value: Any) -> Any:
        """The value of the first process on all of them."""
        return value if self.__comm is None else self.__comm.bcast(value, root=0)

    def read(self, path: Path | None, key: str, of: str = "a stopping") -> dict | None:
        """``_read`` of the first process on all of them; None without a path."""
        if path is None:
            return None
        found = error = None
        if self.first:
            try:
                found = _read(path, key, of)
            except InvalidParameter as wrong:
                error = wrong
        found, error = self.agreed((found, error))
        if error is not None:
            raise error
        return found

    def write(self, path: Path, arrays: dict[str, Any]) -> None:
        """``_write`` of the arrays of the first process and the bands_ of all."""
        if self.__comm is not None:
            own = {k: v for k, v in arrays.items() if k.startswith("bands_")}
            every = self.__comm.gather(own, root=0)
            for bands in every or ():
                arrays = {**arrays, **bands}
        if self.first:
            _write(path, arrays)

    @staticmethod
    def bands(run: Any) -> dict[str, np.ndarray]:
        """The bands of a run that this process holds, for ``write``."""
        found = {f"bands_{i}": run.bands(i) for i in range(run.rows)}
        return {k: v for k, v in found.items() if v.size}


def _record(run: Any, atom: int, direction: np.ndarray) -> tuple[float, float, float]:
    """The energy (hartree), the force against the velocity (eV/Å) and the
    error of the norm of the bands now."""
    try:
        now = run.measure()
    except RuntimeError as error:
        raise CalculationFailed(str(error)) from None
    energy, force = float(now["energy"]), -float(now["forces"][atom] @ direction)
    if not (math.isfinite(energy) and math.isfinite(force)):
        raise CalculationFailed("the energy of the electrons is not a number")
    return energy, force * HARTREE / BOHR, float(now["norm_error"])


def _run(
    dft: Any, taken: dict, ground: dict, atom: int, direction: np.ndarray, energy: float,
    speed: float, steps: int, distance: float, corrections: int, log: Any,
    file: Path | None, key: str, processes: _Processes,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """The path, the gain and the force of one energy; of file, what it
    holds, gone on from where it stopped."""
    path = np.linspace(0.0, distance, steps + 1)
    held = processes.read(file, key)
    if held is not None and len(held["energy"]) == steps + 1:
        log.comment(f"energy {energy:g} eV: done before, from {file}")
        totals = held["energy"]
        return path, (totals - totals[0]) * HARTREE, held["force"]
    velocities = np.zeros((len(taken["kinds"]), 3))
    velocities[atom] = speed * _TIME / BOHR * direction
    dt = distance / steps / speed / _TIME
    first = 0
    if held is None:
        run = dft._propagation(taken, ground, velocities)
        total, force, _ = _record(run, atom, direction)
        totals, forces = [total], [force]
    else:
        bands = {k: v for k, v in held.items() if k.startswith("bands_")}
        run = dft._propagation(taken, {**ground, **bands}, velocities)
        run.restore(float(held["time"]), dt, np.ascontiguousarray(held["history"]))
        totals, forces = held["energy"].tolist(), held["force"].tolist()
        first = len(totals) - 1
        log.comment(f"energy {energy:g} eV: goes on after step {first}, from {file}")
    saved = time.monotonic()
    work = float(np.trapezoid(forces, path[: len(forces)]))
    for step in range(first + 1, steps + 1):
        run.advance(dt, corrections)
        total, force, off = _record(run, atom, direction)
        work += 0.5 * (forces[-1] + force) * (path[step] - path[step - 1])
        totals.append(total)
        forces.append(force)
        log.row(energy, step, step * dt * _TIME * units.PS_TO_FS, float(path[step]),
                (total - totals[0]) * HARTREE, work, force, off)  # fmt: skip
        if file is None:
            continue
        kept = {"key": np.array(key), "energy": np.array(totals), "force": np.array(forces)}  # fmt: skip
        if step == steps:
            processes.write(file, kept)
        elif processes.agreed(time.monotonic() - saved > _SAVE):
            history, _ = run.history
            kept.update(processes.bands(run))
            processes.write(
                file, {**kept, "time": np.array(run.time), "history": history}
            )
            saved = time.monotonic()
    totals = np.array(totals)
    return path, (totals - totals[0]) * HARTREE, np.array(forces)


def _positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or np.ndim(value) or not (
        np.isfinite(value) and value > 0
    ):  # fmt: skip
        raise InvalidParameter(f"{name} must be positive, not {value!r}")
    return float(value)


def _atom(system: System, projectile: Any) -> int:
    count = len(system)
    if (
        isinstance(projectile, bool)
        or not isinstance(projectile, (int, np.integer))
        or not -count <= projectile < count
    ):
        raise InvalidParameter(
            f"projectile must be the index of an atom of the {count}, not {projectile!r}"
        )
    return int(projectile) % count


def _ground(
    dft: Any, taken: dict, folder: Path | None, log: Any, processes: _Processes,
    of: str = "a stopping",
) -> dict:  # fmt: skip
    """The ground state, from the folder of a restart if it is there."""
    key = taken["key"]
    file = None if folder is None else folder / "ground.npz"
    held = processes.read(file, key, of)
    if held is not None:
        log.comment(f"ground state from {file}")
        return held
    log.comment("ground state: step, energy (eV), residual (eV)")

    def on_step(step: int, energy: float, residual: float) -> None:
        log.comment(f"  {step} {energy:.8f} {residual:.2e}")

    ground = dft._real_time_ground(taken, on_step)
    if file is not None:
        processes.write(file, {**ground, "key": np.array(key)})
    return ground


def _energies(energies: ArrayLike) -> np.ndarray:
    values = np.atleast_1d(np.array(energies, dtype=float))
    if (
        values.ndim != 1
        or not len(values)
        or not (np.isfinite(values).all() and (values > 0).all())
        or not (np.diff(values) > 0).all()
    ):
        raise InvalidParameter("energies must be positive and ascending, in eV")
    return values


def _lines(taken: dict, plans: list, distance: float) -> Iterator[str]:
    """The heading of the log: what runs."""
    yield (
        f"{len(taken['kinds'])} atoms, k-points {' x '.join(map(str, taken['mesh']))}, "
        f"functional {taken['options']['functional']}"
    )
    for energy, speed, steps in plans:
        yield (
            f"energy {energy:g} eV: {speed:.6g} Å/ps "
            f"({speed * _TIME / BOHR:.4f} atomic units), {steps} steps of "
            f"{distance / steps:.4f} Å and {distance / steps / speed * 1e6:.3f} as"
        )
    yield "units: energy eV, time fs, path Å, gain eV, work eV, force eV/Å"


def electronic_stopping(
    system: System,
    dft: Calculator,
    energies: ArrayLike,
    direction: ArrayLike,
    *,
    projectile: int = -1,
    distance: float = 20.0,
    skip: float = 4.0,
    step: float = 0.05,
    timestep: float = 5e-6,
    corrections: int = 0,
    restart: str | os.PathLike | None = None,
    log: Any = None,
) -> StoppingPower:
    """The electronic stopping power of an atom that crosses a crystal at
    constant velocity, by time-dependent density-functional theory in real
    time.

    Parameters
    ----------
    system : System
        The crystal and the projectile where its path starts, periodic along
        a, b and c, with an ``element`` column; the mass of the projectile is
        that of its element, or of a ``mass`` column.
    dft : Calculator
        The calculator ``DFT`` of the ground state, with norm-conserving
        pseudopotentials and LDA, PBE or PBEsol, without spin or with
        collinear moments.
    energies : array_like of float64
        (E,) kinetic energies of the projectile in eV, positive and ascending.
    direction : array_like of float64
        (3,) the direction of its velocity, of any length.
    projectile : int32, optional
        The index of the projectile among the atoms. Default -1, the last.
    distance : float64, optional
        The length of its path in Å. Default 20.
    skip : float64, optional
        The length in Å at the start of the path that the averages leave out.
        Default 4.
    step : float64, optional
        The largest step of the path in Å. Default 0.05.
    timestep : float64, optional
        The largest time step in ps. Default 5e-6.
    corrections : int32, optional
        How often each step is taken again from the potential of its own end.
        Default 0.
    restart : str or os.PathLike, optional
        A folder, made if it is not there, that keeps the ground state and,
        every five minutes, the state of the run: the same call goes on from
        there. Default none.
    log : str, os.PathLike or stream, optional
        Where a line of every step goes. Default none.

    Returns
    -------
    StoppingPower
        The stopping power at each energy, with the energy and the force
        along each path.

    Warns
    -----
    UserWarning
        If the path comes back to a line it took before, through the periodic
        cell.

    Raises
    ------
    InvalidParameter
        For another calculator or one with what the propagation lacks,
        parameters that are not as above, or a ``restart`` of another run.
    CalculationFailed
        If the self-consistent field does not converge or the bands lose
        their norm.
    MemoryError
        If the GPU has too little memory.
    """
    from mdapy.simulation._log import _Log, _machine

    if not isinstance(dft, DFT):
        raise InvalidParameter(
            f"electronic_stopping needs the calculator DFT, not {dft!r}"
        )
    energies = _energies(energies)
    line = np.array(direction, dtype=float)
    if line.shape != (3,) or not np.isfinite(line).all() or not line.any():
        raise InvalidParameter(f"direction must be a vector, not {direction!r}")
    line /= np.linalg.norm(line)
    atom = _atom(system, projectile)
    distance = _positive(distance, "distance")
    step, timestep = _positive(step, "step"), _positive(timestep, "timestep")
    if isinstance(corrections, bool) or not (
        isinstance(corrections, (int, np.integer)) and corrections >= 0
    ):
        raise InvalidParameter(
            f"corrections must be an integer of at least 0, not {corrections!r}"
        )
    if not (np.ndim(skip) == 0 and 0 <= skip < distance - 8 * step):
        raise InvalidParameter(
            f"skip must be from 0 to less than the distance, not {skip!r}"
        )
    taken = dft._real_time(system)
    mass = float(_masses(system)[atom]) * units.AMU_A2_PER_PS2_TO_EV
    speeds = np.sqrt(2.0 * energies / mass)
    plans = [
        (float(e), float(v), math.ceil(distance / min(step, v * timestep) - 1e-9))
        for e, v in zip(energies, speeds)
    ]
    back = _returns(system.box.matrix, line, distance)
    if math.isfinite(back):
        warnings.warn(
            f"after {back:.1f} Å the path comes back to its own line through the periodic "
            f"cell, to electrons it has disturbed: a cell longer along it, a distance of "
            f"at most {back:.1f} Å or another direction keeps it on fresh ones",
            stacklevel=2,
        )
    folder = None
    if restart is not None:
        folder = Path(restart)
        folder.mkdir(parents=True, exist_ok=True)
    processes = _Processes(dft.comm)
    going_on = folder is not None and (folder / "ground.npz").exists()
    out = _Log(log if processes.first else None, append=going_on)
    with together(dft.comm), contextlib.closing(out):
        if out.on:
            out.title("electronic stopping")
            out.comment(f"machine: {_machine()}", *_lines(taken, plans, distance))
        ground = _ground(dft, taken, folder, out, processes)
        out.columns(_COLUMNS)
        runs = []
        for energy, speed, steps in plans:
            parts = [taken["key"], atom, line.tolist(), energy, mass, distance, steps,
                     int(corrections)]  # fmt: skip
            key = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
            file = None if folder is None else folder / f"{energy!r}_eV.npz"
            runs.append(
                _run(dft, taken, ground, atom, line, energy, speed, steps, distance,
                     int(corrections), out, file, key, processes)
            )  # fmt: skip
            a, b = _average(*runs[-1], skip)
            out.comment(
                f"energy {energy:g} eV: stopping {a:.5f} eV/Å from the energy, {b:.5f} "
                "eV/Å from the force"
            )
    found = [_average(*r, skip) for r in runs]
    return StoppingPower(
        projectile=str(system.table["element"][atom]),
        direction=line,
        energies=energies,
        velocities=speeds,
        stopping=np.array([a for a, _ in found]),
        force_stopping=np.array([b for _, b in found]),
        skip=float(skip),
        paths=tuple(r[0] for r in runs),
        gains=tuple(r[1] for r in runs),
        forces=tuple(r[2] for r in runs),
    )
