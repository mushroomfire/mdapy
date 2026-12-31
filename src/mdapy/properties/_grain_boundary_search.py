# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The structures of a grain boundary found from random starts, annealed by molecular
dynamics, with varying numbers of atoms and periods."""

import itertools
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from mdapy.build._grain_boundary import GrainBoundary, TwinBoundary, _Bicrystal
from mdapy.calculators import Calculator
from mdapy.core.box import Box
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import CancelToken
from mdapy.errors import CalculationFailed, Cancelled, InvalidParameter
from mdapy.properties._grain_boundary import (
    _CLOSE,
    _STRESS,
    _alike,
    _central,
    _positive,
    _same,
    _Search,
    _whole,
)
from mdapy.simulation._dynamics import MolecularDynamics
from mdapy.simulation._minimize import _FTM2V, _masses
from mdapy.simulation._velocities import thermal_velocities
from mdapy.simulation.controls import Hold, Langevin, Move

# The rigid layers beyond the atoms that move in the annealing, in Å.
_RIGID = 12.0
# The second grain takes a new velocity from the force on it every this many steps, with
# a friction of this time in ps: it slides and sinks to where the boundary holds it.
_EVERY, _FRICTION = 10, 1.0
# The last part of the annealing cools to this part of the temperature.
_COOLING, _COLD = 0.3, 0.1


@dataclass(frozen=True)
class GrainBoundaryStructure(Result):
    """One structure of a grain boundary, relaxed.

    Attributes
    ----------
    energy : float64
        The energy per area of boundary in J/m².
    excess_volume : float64
        The volume the boundary adds per area, in Å.
    excess_atoms : float64
        The atoms at the boundary beyond whole lattice planes, as a fraction of a plane,
        from 0 to 1: the [n] of the literature.
    repeat : tuple of 2 int32
        Periods of the boundary in the cell along the first two box vectors.
    annealed : bool
        Whether it came from the molecular dynamics; False where its start relaxed to it
        directly.
    temperature : float64
        The temperature of the annealing of its start in K.
    system : System
        The relaxed structure, with the ``grain`` column and two like boundaries.
    """

    energy: float
    excess_volume: float
    excess_atoms: float
    repeat: tuple[int, int]
    annealed: bool
    temperature: float
    system: System


@dataclass(frozen=True)
class GrainBoundarySearchResult(Result):
    """The structures of a grain boundary found by a search with annealing.

    Attributes
    ----------
    lowest : GrainBoundaryStructure
        The structure of least energy, relaxed again with grains of twice the thickness
        of the search.
    structures : tuple of GrainBoundaryStructure
        The different structures found, by energy, with the thickness of the search.
    converged : bool
        Whether the energy of ``lowest`` is that of the same structure in the search, to
        5 mJ/m² or 1 %.
    thickness_change : float64
        The energy of ``lowest`` less that of the same structure in the search, in J/m².
    repeats : numpy.ndarray
        (S, 2) int64, the periods of the boundary in the cell of each start.
    excess_atoms : numpy.ndarray
        (S,) float64, the atoms at the boundary beyond whole lattice planes in each
        start, as a fraction of a plane.
    temperatures : numpy.ndarray
        (S,) float64, the temperature in K at which each start was annealed.
    relaxed_energies : numpy.ndarray
        (S,) float64, the energy in J/m² to which each start relaxed before the
        annealing; NaN where it failed.
    annealed_energies : numpy.ndarray
        (S,) float64, the energy in J/m² to which it relaxed after the annealing; NaN
        where it failed.
    """

    lowest: GrainBoundaryStructure
    structures: tuple[GrainBoundaryStructure, ...]
    converged: bool
    thickness_change: float
    repeats: np.ndarray
    excess_atoms: np.ndarray
    temperatures: np.ndarray
    relaxed_energies: np.ndarray
    annealed_energies: np.ndarray


@dataclass(frozen=True)
class _Core:
    """The atoms near one boundary, from which the bicrystal of any thickness follows:
    their positions, from the plane of the boundary up, their sites in the crystal and
    their grains; the translation and the cuts of the perfect grains beyond them, and
    the shift of the second grain that relaxed."""

    positions: np.ndarray
    sites: np.ndarray
    grains: np.ndarray
    translation: np.ndarray
    cuts: tuple[int, int]
    shift: np.ndarray


class _Annealer:
    """The boundaries of one cell in the plane: drawn, relaxed and annealed."""

    def __init__(
        self,
        geometry: _Bicrystal,
        search: _Search,
        calculator: Calculator,
        thickness: float,
        region: float,
        atoms: tuple[float, float],
    ):
        self.geometry = geometry
        self.__search, self.__calculator = search, calculator
        self.__thickness, self.__region = thickness, region
        cuts = itertools.product(*(range(len(g.cuts)) for g in geometry.grains))
        # the atoms beyond whole planes of the starts
        layer = geometry.layer
        first, last = (np.array(atoms) * layer + [-1e-6, 1e-6]).tolist()
        self.__extra = [n for n in range(layer) if first <= n <= last]
        if not self.__extra:
            a, b = (round(float(np.linalg.norm(v)), 1) for v in geometry.cell)
            raise InvalidParameter(
                f"no number of atoms in a cell of {a} by {b} Å is a part of a plane from "
                f"{atoms[0]:g} to {atoms[1]:g}: a plane has {layer}"
            )
        #: the cuts between which the grains have the composition of the crystal
        self.cuts = [
            cut
            for cut in cuts
            if geometry.pure
            or _alike(geometry.build(thickness, (0, 0), 0, cut), geometry.crystal)
        ]
        for cut in self.cuts:
            (x, _, grain), box, center = geometry.stacked(thickness, (0, 0), cut)
            near, far = geometry.split(x, box, center, region)
            if 2 * near.sum() + far.sum() != len(x):
                least = min(np.ptp(x[grain == g, 2]) for g in (0, 1))
                raise InvalidParameter(
                    f"region must be at most half the thickness of the grains, {least:.1f} "
                    f"Å in whole planes, not {region!r}"
                )

    def start(self, rng: np.random.Generator) -> tuple[_Core, float]:
        """A random boundary, and its atoms beyond whole planes: atoms too close are
        merged, and then as many of those next to the boundary removed as leave a number
        drawn."""
        geometry = self.geometry
        cuts = self.cuts[rng.integers(len(self.cuts))]
        t = rng.random(2) @ geometry.period[:, :2]
        # as thick as the atoms near one boundary and the next need
        thickness = 2 * self.__region + _RIGID
        (x, site, grain), box, center = geometry.stacked(thickness, t, cuts)
        extra = geometry.surplus(cuts) % geometry.layer
        if geometry.pure:
            least = _CLOSE * geometry.nearest
            for removed, (distance, table) in enumerate(  # noqa: B007
                geometry.removals(thickness, t, cuts)
            ):
                if distance >= least:
                    break
            x, site, grain = table
        plane = _plane(box, center)
        kept, _ = geometry.split(x, box, center, self.__region)
        if geometry.pure:
            drawn = self.__extra[rng.integers(len(self.__extra))]
            count = (extra - removed - drawn) % geometry.layer
            extra = drawn
            close = np.flatnonzero(kept & (np.abs(x[:, 2] - plane) < geometry.nearest))
            kept[rng.choice(close, count, replace=False)] = False
        core = _Core(
            x[kept] - [0, 0, plane], site[kept], grain[kept], t, cuts, np.zeros(3)
        )
        return core, extra / geometry.layer

    def system(self, core: _Core, thickness: float) -> System:
        """The bicrystal with these atoms at both boundaries: those far from both, those
        near the boundary between the grains, and the images of these by the inversion
        of the second grain."""
        geometry = self.geometry
        (x, site, grain), box, center = geometry.stacked(
            thickness, core.translation, core.cuts
        )
        _, far = geometry.split(x, box, center, self.__region)
        x, site, grain = x[far], site[far], grain[far]
        x = x + np.outer(grain == 1, core.shift)
        near = core.positions + [0, 0, _plane(box, center)]
        matrix = box.matrix.copy()
        matrix[2] += 2 * core.shift
        plane = matrix[:2, :2]  # the third vector as upright as it can be
        matrix[2, :2] -= np.round(matrix[2, :2] @ np.linalg.inv(plane)) @ plane
        images = 2 * (center + core.shift) - near
        images -= np.outer(core.grains == 0, matrix[2])  # below the first grain
        built = geometry.system(
            (
                np.vstack([x, near, images]),
                np.concatenate([site, core.sites, core.sites]),
                np.concatenate([grain, core.grains, core.grains]),
            ),
            Box(matrix),
        )
        # not wrapped into the box, so that a grain is in one piece
        return built.with_columns(positions=np.vstack([x, near, images]))

    def relaxed(
        self, core: _Core, max_force: float
    ) -> tuple[float, float, _Core, System] | None:
        """The energy in J/m², the excess volume in Å, the atoms near the boundary and
        the whole bicrystal, relaxed; None where that fails."""
        start = self.system(core, self.__thickness)
        try:
            energy, volume, system, done = self.__search.relaxed(
                start, max_force, _STRESS
            )
        except CalculationFailed:
            return None
        if not done or not _whole(start, system, self.geometry.nearest):
            return None
        # how far the centers of the grains moved
        x, grain = start["positions"], np.asarray(start["grain"])
        moved = system["positions"] - x
        shifts = []
        for g in (0, 1):
            z = x[grain == g, 2]
            center = np.abs(z - (z.min() + z.max()) / 2) < self.geometry.nearest
            shifts.append(moved[grain == g][center].mean(axis=0))
        count = len(core.positions)
        near = slice(len(x) - 2 * count, len(x) - count)
        core = replace(
            core,
            positions=core.positions + moved[near] - shifts[0],
            shift=core.shift + shifts[1] - shifts[0],
        )
        return energy, volume, core, _tidy(start, system)

    def annealed(
        self,
        core: _Core,
        temperature: float,
        steps: int,
        timestep: float,
        seed: int,
        cancel: CancelToken | None,
    ) -> _Core | None:
        """The atoms near the boundary after molecular dynamics between two rigid parts,
        the first still, the second moved as one body by the force on it; None where the
        dynamics failed."""
        geometry, region = self.geometry, self.__region
        (x, site, grain), box, center = geometry.stacked(
            2 * region + _RIGID, core.translation, core.cuts
        )
        _, far = geometry.split(x, box, center, region)
        x = x[far] + np.outer(grain[far] == 1, core.shift)
        x = np.vstack([x - [0, 0, _plane(box, center)], core.positions])
        grain = np.concatenate([grain[far], core.grains])
        free = np.arange(len(x)) >= int(far.sum())
        lower, upper = ~free & (grain == 0), ~free & (grain == 1)
        matrix = np.diag([1.0, 1.0, np.ptp(x[:, 2]) + 1.0])
        matrix[:2] = box.matrix[:2]
        slab = Box(matrix, origin=(0, 0, x[:, 2].min()), pbc=(True, True, False))
        system = geometry.system(
            (x, np.concatenate([site[far], core.sites]), grain), slab
        )
        velocities = thermal_velocities(system, temperature, seed=seed, mask=free)
        system = system.with_columns(velocities=velocities)
        mass = float(_masses(system)[upper].sum())
        velocity, moved = np.zeros(3), np.zeros(3)
        warm = steps - int(_COOLING * steps)

        def target(step: int) -> float:
            cooled = max(0.0, step - warm) / max(1, steps - warm)
            return temperature * (1 - (1 - _COLD) * cooled)

        try:
            with MolecularDynamics(
                system, self.__calculator, timestep=timestep, engine="mdapy"
            ) as md:
                for first in range(0, steps, _EVERY):
                    count = min(_EVERY, steps - first)
                    time = count * timestep
                    md.run(
                        count,
                        thermo=count,
                        controls=[
                            Hold(lower),
                            Move(upper, velocity, name="grain"),
                            Langevin(
                                free, (target(first), target(first + count)), seed=seed
                            ),
                        ],
                        cancel=cancel,
                    )
                    moved = moved + velocity * time
                    force = np.array(md._latest["grain_force"])
                    velocity = velocity + force / mass * _FTM2V * time
                    velocity = velocity * math.exp(-time / _FRICTION)
                near = md.system["positions"][free]
        except CalculationFailed:
            return None
        return replace(core, positions=near, shift=core.shift + moved)


def _bounds(value: float | Sequence[float]) -> tuple[float, float]:
    """The least and the greatest of a range, or one number twice; NaN for others."""
    given = np.array(value, dtype=float)
    if given.shape not in ((), (2,)):
        return math.nan, math.nan
    first, last = np.broadcast_to(given, 2).tolist()
    return first, last


def _tidy(start: System, relaxed: System) -> System:
    """The relaxed atoms in the box, with the columns of the start."""
    inside = relaxed.box.wrap(relaxed["positions"])[0]
    return start.with_box(relaxed.box).with_columns(positions=inside)


def _plane(box: Box, center: np.ndarray) -> float:
    """The height of the boundary between the grains, from the inversion center of the
    second."""
    return float(2 * center[2] - box.matrix[2, 2])


def _distinct(
    found: Iterable[tuple[GrainBoundaryStructure, Callable[[], System]]],
) -> list[tuple[GrainBoundaryStructure, Callable[[], System]]]:
    """The different structures by energy, of those alike the one in the smallest cell."""
    kept: list[tuple[GrainBoundaryStructure, Callable[[], System]]] = []
    for new in sorted(found, key=lambda item: item[0].energy):
        one = new[0]
        for k, (other, _) in enumerate(kept):
            if (
                _same(one.energy, one.excess_volume, other.energy, other.excess_volume)
                and abs(one.excess_atoms - other.excess_atoms) < 1e-6
            ):
                if len(one.system) < len(other.system):
                    kept[k] = new
                break
        else:
            kept.append(new)
    return sorted(kept, key=lambda item: item[0].energy)


def grain_boundary_search(
    crystal: System,
    boundary: GrainBoundary | TwinBoundary,
    calculator: Calculator,
    *,
    temperature: float | Sequence[float],
    starts: int = 100,
    repeats: Sequence[Sequence[int]] | None = None,
    excess_atoms: float | Sequence[float] | None = None,
    steps: int = 10000,
    timestep: float = 0.002,
    seed: int = 1,
    region: float = 10.0,
    thickness: float = 30.0,
    max_force: float = 1e-3,
    max_steps: int = 10000,
    progress: Callable[[int, int], None] | None = None,
    cancel: CancelToken | None = None,
) -> GrainBoundarySearchResult:
    """The structures of a grain boundary from random starts, each relaxed, annealed by
    molecular dynamics and relaxed again: the periods in the cell, the translation of the
    grains, the number of atoms at the boundary and the temperature are drawn at random.

    Parameters
    ----------
    crystal : System
        The cell with any atoms in it, cubic or for a TwinBoundary hexagonal, as for
        build_bicrystal, at the lattice constants of the calculator. It has an inversion
        center.
    boundary : GrainBoundary or TwinBoundary
        The boundary.
    calculator : Calculator
        The potential, with energies, forces and the virial.
    temperature : float64 or (float64, float64)
        The temperature of the annealing in K, or the least and the greatest between
        which each start draws one.
    starts : int32, optional
        Number of starts. The first of a longer search are those of a shorter one.
        Default 100.
    repeats : sequence of (int32, int32), optional
        The periods of the boundary along the first two box vectors, of which each start
        draws one pair. Default all from (1, 1) to (3, 3).
    excess_atoms : float64 or (float64, float64), optional
        The atoms at the boundary beyond whole lattice planes, as a fraction of a plane
        from 0 to 1, or the least and the greatest between which each start draws them;
        for crystals of one kind of atoms. Default None, any number.
    steps : int32, optional
        Steps of the molecular dynamics of each start; over the last 30 % it cools to a
        tenth of its temperature. Default 10000.
    timestep : float64, optional
        Time step in ps. Default 0.002.
    seed : int32, optional
        Seed of the random numbers, positive. Default 1.
    region : float64, optional
        Atoms within this distance of the boundary in Å move in the annealing; those
        beyond move with their grain as one rigid body. At most half the thickness.
        Default 10.
    thickness : float64, optional
        Thickness of each grain in Å in the search; the lowest boundary is relaxed again
        with twice this. Default 30.
    max_force : float64, optional
        Convergence of the minimizations in eV/Å. Default 1e-3.
    max_steps : int32, optional
        Largest number of steps of each minimization. Default 10000.
    progress : callable, optional
        Called as ``progress(done, total)`` with the starts done.
    cancel : CancelToken, optional
        Stops the search, which raises Cancelled.

    Returns
    -------
    GrainBoundarySearchResult
        The lowest structure, the different structures found, and the energies of the
        starts before and after the annealing.

    Raises
    ------
    InvalidParameter
        For options that are not positive, a region above half the thickness, or a
        boundary that grain_boundary_energy refuses.
    CalculationFailed
        If no start relaxed.
    Cancelled
        If cancelled.
    """
    _positive(
        timestep=timestep, region=region, thickness=thickness, max_force=max_force
    )
    for name, value in {"starts": starts, "steps": steps, "seed": seed}.items():
        if isinstance(value, bool) or int(value) != value or value < 1:
            raise InvalidParameter(f"{name} must be a positive integer, not {value!r}")
    low, high = _bounds(temperature)
    if not 0 < low <= high < np.inf:
        raise InvalidParameter(
            f"temperature must be positive, or (least, greatest), not {temperature!r}"
        )
    atoms = (0.0, 1.0) if excess_atoms is None else _bounds(excess_atoms)
    if not 0 <= atoms[0] <= atoms[1] <= 1:
        raise InvalidParameter(
            "excess_atoms must be from 0 to 1, or (least, greatest), "
            f"not {excess_atoms!r}"
        )
    if repeats is None:
        repeats = list(itertools.product((1, 2, 3), repeat=2))
    if len(repeats) == 0:
        raise InvalidParameter("repeats must hold at least one pair of periods")
    geometries = [
        _central(crystal, boundary, repeat, upright=True) for repeat in repeats
    ]
    search = _Search(crystal, calculator, max_steps)
    cells = [
        _Annealer(geometry, search, calculator, float(thickness), float(region), atoms)
        for geometry in geometries
    ]
    if excess_atoms is not None and not geometries[0].pure:
        raise InvalidParameter("excess_atoms is for crystals of one kind of atoms")
    if not cells[0].cuts:
        raise InvalidParameter(
            "the composition of the grains is not that of the crystal, wherever they are "
            "cut along this plane"
        )
    found: list[tuple[GrainBoundaryStructure, Callable[[], System]]] = []
    drawn: list[tuple[Any, ...]] = []

    for k in range(starts):
        if cancel is not None and cancel.cancelled:
            raise Cancelled("the search for the grain boundary was cancelled")
        rng = np.random.default_rng([seed, k])
        which = int(rng.integers(len(cells)))
        cell, repeat = cells[which], tuple(int(n) for n in repeats[which])
        core, extra = cell.start(rng)
        warm = float(rng.uniform(low, high))
        noise = int(rng.integers(1, 2**31 - 1))
        energies = [np.nan, np.nan]
        for annealed in (False, True):
            if annealed:
                hot = cell.annealed(core, warm, steps, timestep, noise, cancel)
                if hot is None:
                    break
                core = hot
            result = cell.relaxed(core, max_force)
            if result is None:
                continue
            energies[annealed], volume, core, system = result
            found.append(
                (
                    GrainBoundaryStructure(
                        energy=energies[annealed],
                        excess_volume=volume,
                        excess_atoms=extra,
                        repeat=repeat,
                        annealed=annealed,
                        temperature=warm,
                        system=system,
                    ),
                    # the same atoms at the boundary of thicker grains
                    lambda cell=cell, core=core: cell.system(core, 2 * thickness),
                )
            )
        drawn.append((repeat, extra, warm, *energies))
        if progress is not None:
            progress(k + 1, starts)
    if not found:
        raise CalculationFailed("no start of the search relaxed; raise max_steps")

    kept = _distinct(found)
    which, energy, volume, system, start, change, converged = search.lowest(
        [(one.energy, one.excess_volume, thick) for one, thick in kept],
        float(thickness),
        max_force,
        geometries[0].nearest,
    )
    columns = [np.array(column) for column in zip(*drawn)]
    return GrainBoundarySearchResult(
        lowest=replace(
            kept[which][0],
            energy=energy,
            excess_volume=volume,
            system=_tidy(start, system),
        ),
        structures=tuple(one for one, _ in kept),
        converged=converged,
        thickness_change=change,
        repeats=columns[0],
        excess_atoms=columns[1],
        temperatures=columns[2],
        relaxed_energies=columns[3],
        annealed_energies=columns[4],
    )
