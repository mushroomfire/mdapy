# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The energy of a grain boundary, the least over the translations of its grains and
the atoms at the boundary."""

import itertools
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from mdapy import units
from mdapy.build._grain_boundary import GrainBoundary, TwinBoundary, _Bicrystal
from mdapy.calculators import Calculator
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.simulation import _minimize

# Atoms are removed first until no pair is closer than this, in nearest distances of the
# crystal, and then one at a time over this many lattice planes.
_CLOSE = 0.5
_PLANES = 1
# The starts relax to this force, in eV/Å, and stress, in GPa; the lowest again to what
# is asked.
_START_FORCE, _START_STRESS = 0.01, 0.02
_STRESS = 0.002
# Starts that relax to the same energy, in J/m², and excess volume, in Å, are one.
_SAME_ENERGY, _SAME_VOLUME = 2e-4, 2e-3
# The energy is converged when twice the thickness changes it by less than this, in J/m²
# or as a part of it.
_CHANGE, _RELATIVE_CHANGE = 0.005, 0.01
# The stress of the crystal, in GPa, above which the energy is in doubt: relaxing along
# the normal releases about thickness times stress² / 2 C, 0.1 mJ/m² for 60 Å and a
# stiffness C of 200 GPa.
_BULK_STRESS = 0.1
# The atoms at the center of a grain have kept their places when they moved together to
# this, in nearest distances.
_TOGETHER = 0.1


@dataclass(frozen=True)
class GrainBoundaryResult(Result):
    """The energy of a grain boundary, and those of all the starts of the search.

    Attributes
    ----------
    energy : float64
        The least energy found per area of boundary, in J/m², with grains of twice the
        thickness of the search.
    energy_ev : float64
        The same in eV/Å².
    excess_volume : float64
        The volume the boundary adds per area, in Å.
    translation : numpy.ndarray
        (2,) float64, the shift of the second grain along x and y in Å in the relaxed
        structure, to a period of the boundary.
    removed : int32
        Atoms removed at the boundary, of those of two perfect grains cut at a plane.
    fraction : float64
        The same as a fraction of a plane of atoms, from 0 to 1: a whole plane removed
        leaves the same boundary.
    area : float64
        The area of the boundary in Å².
    converged : bool
        Whether the energy with grains of twice the thickness is that of the search, to
        5 mJ/m² or 1 %.
    thickness_change : float64
        The energy with grains of twice the thickness less that of the search, in J/m².
    system : System
        The relaxed structure, with the ``grain`` column and two like boundaries.
    translations : numpy.ndarray
        (C, 2) float64, the shift in Å with which each start began.
    removals : numpy.ndarray
        (C,) int64, the atoms removed in each start.
    energies : numpy.ndarray
        (C,) float64, the energy in J/m² to which each start relaxed; NaN where it
        failed.
    excess_volumes : numpy.ndarray
        (C,) float64, the excess volume in Å of each start, relaxed.
    """

    energy: float
    energy_ev: float
    excess_volume: float
    translation: np.ndarray
    removed: int
    fraction: float
    area: float
    converged: bool
    thickness_change: float
    system: System
    translations: np.ndarray
    removals: np.ndarray
    energies: np.ndarray
    excess_volumes: np.ndarray


class _Search:
    """The relaxation of boundaries in one crystal, and the starts of a search."""

    def __init__(self, crystal: System, calculator: Calculator, max_steps: int):
        self.__calculator, self.__max_steps = calculator, max_steps
        bulk = calculator.compute(crystal, ("energy", "forces", "virial"))
        self.__energy = bulk.energy / len(crystal)
        self.__volume = crystal.box.volume / len(crystal)
        stress = float(np.abs(bulk.stress).max())
        if stress > _BULK_STRESS:
            warnings.warn(
                f"the stress of the crystal is {stress:.2g} GPa: its lattice constants are "
                "not those of the calculator, and the energy of the boundary holds part "
                'of the strain; relax the crystal first with minimize(cell="axes")',
                UserWarning,
                stacklevel=3,
            )

    def starts(
        self, geometry: _Bicrystal, thickness: float, spacing: float
    ) -> Iterator[tuple]:
        """(translation, cuts, removed, system) of each start."""
        lengths = np.linalg.norm(geometry.period, axis=1)
        count = tuple(max(1, int(np.ceil(v / spacing))) for v in lengths)
        cuts = [range(len(grain.cuts)) for grain in geometry.grains]
        for cut in itertools.product(*cuts):
            for t in geometry.distinct(count, cut):
                if not geometry.pure:
                    yield t, cut, 0, geometry.build(thickness, t, 0, cut)
                    continue
                box = geometry.build(thickness, t, 0, cut).box
                least = None
                for removed, (distance, table) in enumerate(
                    geometry.removals(thickness, t, cut)
                ):
                    if distance < _CLOSE * geometry.nearest:
                        continue
                    least = removed if least is None else least
                    if removed > least + _PLANES * geometry.layer:
                        break
                    yield t, cut, removed, geometry.system(table, box)

    def relaxed(
        self, system: System, force: float, stress: float
    ) -> tuple[float, float, System, bool]:
        """The energy in J/m² and the excess volume in Å of a relaxed boundary."""
        result = _minimize.relaxed(
            system,
            self.__calculator,
            cell="c",
            max_force=force,
            max_stress=stress,
            max_steps=self.__max_steps,
        )
        a, b = system.box.matrix[:2]
        n, area = len(system), 2 * float(np.linalg.norm(np.cross(a, b)))
        energy = (result.energy - n * self.__energy) / area
        volume = (result.system.box.volume - n * self.__volume) / area
        return (
            energy * units.EV_PER_A2_TO_J_PER_M2,
            volume,
            result.system,
            result.converged,
        )

    def lowest(
        self,
        found: Iterable[tuple[float, float, Callable[[], System]]],
        thickness: float,
        max_force: float,
        nearest: float,
    ) -> tuple:
        """The lowest of the boundaries found, given from the lowest up as their energy,
        excess volume and start in grains of twice the thickness: each is relaxed there
        until none left can be lower. (which, energy, volume, system, start, change,
        converged)."""
        seen: list[tuple[float, float]] = []
        best = None
        for k, (before, size, start_of) in enumerate(found):
            if best is not None and before >= best[1]:
                break
            if any(_same(before, size, *other) for other in seen):
                continue
            seen.append((before, size))
            start = start_of()
            try:
                energy, volume, system, done = self.relaxed(start, max_force, _STRESS)
            except CalculationFailed:
                continue
            if not _whole(start, system, nearest):
                continue
            if done and (best is None or energy < best[1]):
                best = (k, energy, volume, system, start, float(energy - before))
        if best is None:
            raise CalculationFailed(
                "no boundary relaxed with grains of twice the thickness: raise max_steps, "
                "or the thickness if the two boundaries of the box met"
            )
        change = best[-1]
        converged = abs(change) < max(_CHANGE, _RELATIVE_CHANGE * abs(best[1]))
        if not converged:
            warnings.warn(
                f"the energy of the boundary changes by {change:.2g} J/m² from grains of "
                f"{thickness:g} Å to {2 * thickness:g} Å: raise the thickness",
                UserWarning,
                stacklevel=3,
            )
        return (*best, converged)


def _same(energy: float, volume: float, other: float, size: float) -> bool:
    """Whether two boundaries of these energies and excess volumes are one."""
    return abs(energy - other) < _SAME_ENERGY and abs(volume - size) < _SAME_VOLUME


def grain_boundary_energy(
    crystal: System,
    boundary: GrainBoundary | TwinBoundary,
    calculator: Calculator,
    *,
    spacing: float = 0.7,
    repeat: Sequence[int] = (1, 1),
    thickness: float = 30.0,
    max_force: float = 1e-3,
    max_steps: int = 10000,
) -> GrainBoundaryResult:
    """The energy of a grain boundary: the least of many starts, each relaxed, with the
    grains shifted along the boundary and atoms removed at it.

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
    spacing : float64, optional
        Largest distance in Å between the translations tried. Default 0.7.
    repeat : sequence of 2 int32, optional
        Periods of the boundary in the cell along the first two box vectors. Default
        (1, 1).
    thickness : float64, optional
        Thickness of each grain in Å in the search; the lowest boundaries are relaxed
        again with twice this. Default 30.
    max_force : float64, optional
        Convergence of the last minimizations in eV/Å. Default 1e-3.
    max_steps : int32, optional
        Largest number of steps of each minimization. Default 10000.

    Returns
    -------
    GrainBoundaryResult
        The energy, the structure, and the energies of all the starts.
    """
    _positive(spacing=spacing, thickness=thickness, max_force=max_force)
    geometry = _central(crystal, boundary, repeat)
    search = _Search(crystal, calculator, max_steps)
    starts, relaxed = [], []
    loose = max(max_force, _START_FORCE), max(_STRESS, _START_STRESS)
    for t, cut, removed, system in search.starts(
        geometry, float(thickness), float(spacing)
    ):
        if not geometry.pure and not _alike(system, crystal):
            continue
        starts.append((t, cut, removed))
        try:
            energy, volume, _, done = search.relaxed(system, *loose)
        except CalculationFailed:
            energy, volume, done = np.nan, np.nan, False
        relaxed.append((energy if done else np.nan, volume if done else np.nan))
    if not starts:
        raise InvalidParameter(
            "the composition of the grains is not that of the crystal, wherever they are "
            "cut along this plane"
        )
    energies, volumes = np.array(relaxed).T
    if np.isnan(energies).all():
        raise CalculationFailed("no start of the search relaxed; raise max_steps")

    # the lowest again in thicker grains
    def thick(k: int) -> Callable[[], System]:
        t, cut, removed = starts[k]
        return lambda: geometry.build(2 * float(thickness), t, removed, cut)

    order = [k for k in np.argsort(energies) if not np.isnan(energies[k])]
    which, energy, volume, system, start, change, converged = search.lowest(
        [(energies[k], volumes[k], thick(k)) for k in order],
        float(thickness),
        max_force,
        geometry.nearest,
    )
    k = order[which]
    # the third box vector leans by twice the shift of the grains
    slide = (system.box.matrix[2] - start.box.matrix[2])[:2] / 2
    period = geometry.period[:, :2]
    shift = (starts[k][0] + slide) @ np.linalg.inv(period)
    shift = shift - np.floor(shift + 1e-6)
    removed = starts[k][2]
    return GrainBoundaryResult(
        energy=float(energy),
        energy_ev=float(energy / units.EV_PER_A2_TO_J_PER_M2),
        excess_volume=float(volume),
        translation=shift @ period,
        removed=removed,
        fraction=removed % geometry.layer / geometry.layer,
        area=geometry.area,
        converged=converged,
        thickness_change=change,
        system=system,
        translations=np.array([t for t, _, _ in starts]),
        removals=np.array([n for _, _, n in starts]),
        energies=energies,
        excess_volumes=volumes,
    )


def _positive(**values: float) -> None:
    for name, value in values.items():
        if not value > 0:
            raise InvalidParameter(f"{name} must be positive, not {value!r}")


def _central(
    crystal: System,
    boundary: GrainBoundary | TwinBoundary,
    repeat: Sequence[int],
    *,
    upright: bool = False,
) -> _Bicrystal:
    """The geometry of a boundary, refused where the two of the box would differ."""
    geometry = _Bicrystal(crystal, boundary, repeat, upright=upright)
    if not geometry.central:
        raise InvalidParameter(
            "the crystal has no inversion center: the two boundaries of the box differ, "
            "and only their mean energy is defined"
        )
    return geometry


def _whole(start: System, relaxed: System, nearest: float) -> bool:
    """Whether both grains are left: two boundaries of the box that meet, and vanish or
    become one, have swept over the center of a grain and moved its atoms apart."""
    x, grain = start["positions"], np.asarray(start["grain"])
    moved = relaxed["positions"] - x
    for g in (0, 1):
        z = x[grain == g, 2]
        center = np.abs(z - (z.min() + z.max()) / 2) < nearest
        apart = moved[grain == g][center]
        apart = relaxed.box.minimum_image(apart - apart[0])
        apart = apart - apart.mean(axis=0)
        if np.sqrt((apart**2).sum(axis=1).mean()) > _TOGETHER * nearest:
            return False
    return True


def _alike(system: System, crystal: System) -> bool:
    """Whether a system has the composition of the crystal."""
    counts = [
        dict(s.table["element"].cast(str).value_counts().iter_rows())
        for s in (system, crystal)
    ]
    return all(
        counts[0].get(name, 0) * len(crystal) == n * len(system)
        for name, n in counts[1].items()
    )
