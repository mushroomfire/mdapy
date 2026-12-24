# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Energies of defects: vacancies, interstitials, surfaces and generalized stacking faults."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import ArrayLike

from mdapy import units
from mdapy.build._defects import _axis, add_vacancies, add_vacuum, slip
from mdapy.calculators import Calculator
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter, MissingProperty
from mdapy.neighbor import NeighborList
from mdapy.simulation._minimize import minimize


@dataclass(frozen=True)
class VacancyResult(Result):
    """The formation energy of a vacancy.

    Attributes
    ----------
    energy : float64
        The formation energy in eV.
    perfect : float64
        The energy of the perfect crystal in eV.
    defect : float64
        The energy of the crystal with the vacancy in eV.
    system : System
        The crystal with the vacancy, relaxed.
    """

    energy: float
    perfect: float
    defect: float
    system: System


@dataclass(frozen=True)
class InterstitialResult(Result):
    """The formation energy of an interstitial.

    Attributes
    ----------
    energy : float64
        The formation energy in eV.
    perfect : float64
        The energy of the perfect crystal in eV.
    defect : float64
        The energy of the crystal with the interstitial in eV.
    initial : System
        The crystal with the interstitial as it was put in, the added atom the last.
    system : System
        The same relaxed.
    """

    energy: float
    perfect: float
    defect: float
    initial: System
    system: System


@dataclass(frozen=True)
class SurfaceResult(Result):
    """The energy of a surface.

    Attributes
    ----------
    energy : float64
        The surface energy in J/m².
    bulk : float64
        The energy of the periodic crystal in eV.
    slab : float64
        The energy of the slab in eV.
    area : float64
        The area of one surface in Å².
    system : System
        The slab, relaxed.
    """

    energy: float
    bulk: float
    slab: float
    area: float
    system: System


@dataclass(frozen=True)
class StackingFaultResult(Result):
    """A generalized stacking fault energy curve.

    Attributes
    ----------
    fraction : numpy.ndarray
        (P,) float64 fraction of the slip vector of each point.
    displacement : numpy.ndarray
        (P, 3) float64 displacement in Å of the upper half of each point.
    energy : numpy.ndarray
        (P,) float64 energy per area of the fault in J/m², 0 for no slip.
    area : float64
        The area of the fault in Å².
    """

    fraction: np.ndarray
    displacement: np.ndarray
    energy: np.ndarray
    area: float


@dataclass(frozen=True)
class GammaSurfaceResult(Result):
    """The energy of every slip vector in a plane.

    Attributes
    ----------
    vectors : numpy.ndarray
        (2, 3) float64, the two periods of the map in Å: the box vectors of the
        crystal in the plane.
    energy : numpy.ndarray
        (n1, n2) float64 energy per area in J/m² at the slip i/n1 of the first
        vector and j/n2 of the second, 0 for no slip.
    area : float64
        The area of the fault in Å².
    """

    vectors: np.ndarray
    energy: np.ndarray
    area: float

    def at(self, displacement: ArrayLike) -> np.ndarray:
        """The energy at any slip vector, by the Fourier series through the
        points of the map.

        Parameters
        ----------
        displacement : array_like
            (P, 3) or (3,) float64 slip vectors in Å; their parts normal to the
            plane do not count.

        Returns
        -------
        numpy.ndarray
            (P,) or () float64 energies in J/m².
        """
        d = np.asarray(displacement, dtype=float)
        waves, weights = _fourier(self.vectors, self.energy)
        phase = np.exp(1j * (d.reshape(-1, 3) @ waves.T))
        return (phase @ weights).real.reshape(d.shape[:-1])


def _fourier(vectors: np.ndarray, energy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The wave vectors (W, 3) and complex weights (W,) of the Fourier series
    through a periodic map on the grid of the periods vectors (k, 3)."""
    weights = np.fft.fftn(energy) / energy.size
    numbers = []
    for axis, n in enumerate(energy.shape):
        m = np.fft.fftfreq(n, 1 / n)
        if n % 2 == 0:  # the highest wave half forward, half backward
            half = np.take(weights, [n // 2], axis=axis) / 2
            weights = np.concatenate([weights, half], axis=axis)
            index = [slice(None)] * weights.ndim
            index[axis] = slice(n // 2, n // 2 + 1)
            weights[tuple(index)] = half
            m = np.append(m, n / 2)
        numbers.append(m)
    grid = np.stack(np.meshgrid(*numbers, indexing="ij"), axis=-1)
    reciprocal = 2 * np.pi * np.linalg.pinv(vectors).T
    return grid.reshape(-1, len(vectors)) @ reciprocal, weights.reshape(-1)


def _relaxed(
    system: System, calculator: Calculator, options: dict[str, Any]
) -> tuple[float, System]:
    result = minimize(system, calculator, **options)
    if not result.converged:
        raise InvalidParameter(
            f"the minimization did not converge in {result.steps} steps "
            f"(largest force {result.max_force:.3g} eV/Å); raise max_steps"
        )
    return result.energy, result.system


def _options(
    max_force: float, max_steps: int, cell: str | None = None
) -> dict[str, Any]:
    options: dict[str, Any] = {"max_force": max_force, "max_steps": max_steps}
    if cell is not None:
        options["cell"] = cell
    return options


def vacancy_formation_energy(
    crystal: System,
    calculator: Calculator,
    *,
    atom: int = 0,
    cell: str | None = None,
    max_force: float = 1e-4,
    max_steps: int = 10000,
) -> VacancyResult:
    """The energy to form a vacancy in a perfect crystal.

    Parameters
    ----------
    crystal : System
        The perfect crystal, periodic, large enough that the vacancy does not
        meet its images.
    calculator : Calculator
        The potential.
    atom : int32, optional
        The atom removed. Default 0.
    cell : {None, "isotropic", "axes", "full"}, optional
        How the box relaxes, for both crystals, as in
        ``mdapy.simulation.minimize``. Default None, a fixed box.
    max_force : float64, optional
        Convergence of the minimizations in eV/Å. Default 1e-4.
    max_steps : int32, optional
        Largest number of steps of each minimization. Default 10000.

    Returns
    -------
    VacancyResult
        The formation energy, the two energies and the relaxed defect.
    """
    n = len(crystal)
    if n < 2:
        raise InvalidParameter("the crystal needs two atoms or more")
    options = _options(max_force, max_steps, cell)
    perfect, _ = _relaxed(crystal, calculator, options)
    defect, system = _relaxed(add_vacancies(crystal, atoms=[atom]), calculator, options)
    return VacancyResult(
        energy=defect - (n - 1) / n * perfect,
        perfect=perfect,
        defect=defect,
        system=system,
    )


def interstitial_formation_energy(
    crystal: System,
    calculator: Calculator,
    position: ArrayLike | None = None,
    *,
    dumbbell: ArrayLike | None = None,
    atom: int = 0,
    separation: float | None = None,
    cell: str | None = None,
    max_force: float = 1e-4,
    max_steps: int = 10000,
) -> InterstitialResult:
    """The energy to form a self-interstitial in a perfect crystal of one element:
    an atom at a position between the others, or a dumbbell, two atoms that share
    the place of one.

    Parameters
    ----------
    crystal : System
        The perfect crystal, periodic, large enough that the interstitial does not
        meet its images.
    calculator : Calculator
        The potential.
    position : array_like, optional
        (3,) float64, where the atom is added, in Å.
    dumbbell : array_like, optional
        Instead of position, the (3,) float64 direction of a dumbbell.
    atom : int32, optional
        The atom whose place the dumbbell shares, and whose other columns the
        added atom takes. Default 0.
    separation : float64, optional
        The distance in Å of the two atoms of the dumbbell before the relaxation.
        Default 0.85 of the distance of the atom to its nearest neighbor.
    cell : {None, "isotropic", "axes", "full"}, optional
        How the box relaxes, for both crystals, as in
        ``mdapy.simulation.minimize``. Default None, a fixed box.
    max_force : float64, optional
        Convergence of the minimizations in eV/Å. Default 1e-4.
    max_steps : int32, optional
        Largest number of steps of each minimization. Default 10000.

    Returns
    -------
    InterstitialResult
        The formation energy, the two energies, and the defect before and after the
        relaxation.
    """
    n = len(crystal)
    if n < 2:
        raise InvalidParameter("the crystal needs two atoms or more")
    if "element" not in crystal.table.columns:
        raise MissingProperty("the crystal needs the element column")
    if crystal.table["element"].n_unique() != 1:
        raise InvalidParameter("the crystal must be of one element")
    if not 0 <= atom < n:
        raise InvalidParameter(f"atom must be from 0 to {n - 1}, not {atom!r}")
    if (position is None) == (dumbbell is None):
        raise InvalidParameter("give either position or dumbbell")
    given = np.asarray(position if dumbbell is None else dumbbell, dtype=float)
    if given.shape != (3,) or not np.isfinite(given).all():
        raise InvalidParameter("position and dumbbell are three numbers")
    # the added atom is a copy of the other with all its columns
    table = crystal.table.drop("id", strict=False)
    initial = System(table=pl.concat([table, table[[int(atom)]]]), box=crystal.box)
    positions = initial["positions"].copy()
    if dumbbell is None:
        positions[-1] = given
    else:
        length = float(np.linalg.norm(given))
        if length == 0:
            raise InvalidParameter("the direction of the dumbbell must not be zero")
        if separation is None:
            reach = 2 * (crystal.box.volume / n) ** (1 / 3)
            near = NeighborList.build(crystal, reach)
            separation = 0.85 * float(near.distances[near.i == atom].min())
        if not separation > 0:
            raise InvalidParameter(f"separation must be positive, not {separation!r}")
        half = 0.5 * separation / length * given
        positions[-1] = positions[atom] + half
        positions[atom] -= half
    initial = initial.with_columns(positions=positions)
    options = _options(max_force, max_steps, cell)
    perfect, _ = _relaxed(crystal, calculator, options)
    defect, system = _relaxed(initial, calculator, options)
    return InterstitialResult(
        energy=defect - (n + 1) / n * perfect,
        perfect=perfect,
        defect=defect,
        initial=initial,
        system=system,
    )


def surface_energy(
    crystal: System,
    calculator: Calculator,
    *,
    axis: int | str = 2,
    vacuum: float = 15.0,
    max_force: float = 1e-4,
    max_steps: int = 10000,
) -> SurfaceResult:
    """The energy of the surface of a crystal normal to a box vector.

    Parameters
    ----------
    crystal : System
        The periodic crystal; the slab is this crystal between two surfaces
        normal to the box vector of axis, thick enough not to feel each
        other.
    calculator : Calculator
        The potential.
    axis : int32 or str, optional
        The box vector across the slab, 0, 1, 2 or x, y, z. Default z.
    vacuum : float64, optional
        Thickness in Å of the vacuum between the slab and its image, beyond
        the cutoff of the potential. Default 15.
    max_force : float64, optional
        Convergence of the minimizations in eV/Å. Default 1e-4.
    max_steps : int32, optional
        Largest number of steps of each minimization. Default 10000.

    Returns
    -------
    SurfaceResult
        The surface energy, the two energies, the area and the relaxed slab.
    """
    k = _axis(axis)
    if not crystal.box.pbc.all():
        raise InvalidParameter("the crystal must be periodic in every direction")
    if not vacuum > 0:
        raise InvalidParameter(f"vacuum must be positive, not {vacuum!r}")
    options = _options(max_force, max_steps)
    bulk, _ = _relaxed(crystal, calculator, options)
    slab, system = _relaxed(add_vacuum(crystal, vacuum, axis=k), calculator, options)
    others = [i for i in range(3) if i != k]
    area = float(
        np.linalg.norm(
            np.cross(crystal.box.matrix[others[0]], crystal.box.matrix[others[1]])
        )
    )
    energy = (slab - bulk) / (2 * area) * units.EV_PER_A2_TO_J_PER_M2
    return SurfaceResult(energy=energy, bulk=bulk, slab=slab, area=area, system=system)


def stacking_fault_energy(
    crystal: System,
    calculator: Calculator,
    direction: ArrayLike,
    *,
    points: int = 21,
    height: float | None = None,
    axis: int | str = 2,
    relax: bool = True,
    max_force: float = 1e-4,
    max_steps: int = 10000,
) -> StackingFaultResult:
    """The generalized stacking fault energy along a slip vector.

    Parameters
    ----------
    crystal : System
        The crystal, with the plane of the fault normal to the Cartesian axis
        of axis, such as fcc with z along [111]; periodic along that axis for
        a single fault, else between two free surfaces.
    calculator : Calculator
        The potential.
    direction : array_like
        (3,) float64, the slip vector in Å, in the plane, such as a/2 [1-10].
    points : int32, optional
        Number of displacements from 0 to the whole slip vector, at least 2.
        Default 21.
    height : float64, optional
        The fault, at this fractional coordinate along the box vector of axis.
        Default 0.5.
    axis : int32 or str, optional
        The Cartesian axis normal to the fault. Default z.
    relax : bool, optional
        Relax the atoms along the normal only, as is usual, or not at all.
        Default True.
    max_force : float64, optional
        Convergence of the minimizations in eV/Å. Default 1e-4.
    max_steps : int32, optional
        Largest number of steps of each minimization. Default 10000.

    Returns
    -------
    StackingFaultResult
        The energy per area for each fraction of the slip vector.
    """
    k, area = _fault_plane(crystal, axis)
    if int(points) < 2:
        raise InvalidParameter(f"points must be at least 2, not {points!r}")
    vector = np.asarray(direction, dtype=float)
    fraction = np.linspace(0.0, 1.0, int(points))
    displacement = fraction[:, None] * vector
    energy = _fault_energies(
        crystal,
        calculator,
        displacement,
        height,
        k,
        _options(max_force, max_steps) if relax else None,
    )
    return StackingFaultResult(
        fraction=fraction,
        displacement=displacement,
        energy=energy / area * units.EV_PER_A2_TO_J_PER_M2,
        area=area,
    )


def _fault_plane(crystal: System, axis: int | str) -> tuple[int, float]:
    """The Cartesian axis normal to the plane of a fault, and its area."""
    k = _axis(axis)
    others = [i for i in range(3) if i != k]
    normal = np.cross(crystal.box.matrix[others[0]], crystal.box.matrix[others[1]])
    if np.linalg.norm(np.delete(normal, k)) > 1e-9 * np.linalg.norm(normal):
        raise InvalidParameter(
            "the plane of the fault must be normal to the Cartesian axis"
        )
    return k, float(np.linalg.norm(normal))


def _fault_energies(
    crystal: System,
    calculator: Calculator,
    displacements: np.ndarray,
    height: float | None,
    k: int,
    options: dict[str, Any] | None,
) -> np.ndarray:
    """The energies in eV of the crystal slipped by each displacement, the
    first being none, above that of the first; the atoms relaxed along the
    normal k with options, or not at all."""
    movable = np.zeros((len(crystal), 3), dtype=bool)
    movable[:, k] = True
    energies = []
    for d in displacements:
        faulted = slip(crystal, d, height=height, axis=k)
        if options is None:
            energy = calculator.compute(faulted, ("energy",)).energy
        else:
            energy, _ = _relaxed(
                faulted.with_columns(movable=movable), calculator, options
            )
        energies.append(energy)
    return np.array(energies) - energies[0]


def gamma_surface(
    crystal: System,
    calculator: Calculator,
    points: tuple[int, int],
    *,
    height: float | None = None,
    axis: int | str = 2,
    relax: bool = True,
    max_force: float = 1e-4,
    max_steps: int = 10000,
) -> GammaSurfaceResult:
    """The gamma surface of a plane: the generalized stacking fault energy of
    every slip vector in it, over the box of the crystal.

    Parameters
    ----------
    crystal : System
        The crystal, with the plane of the fault normal to the Cartesian axis
        of axis, such as fcc with z along [111]; periodic along that axis for
        a single fault, else between two free surfaces. Its box in the plane
        should be one period.
    calculator : Calculator
        The potential.
    points : tuple of int32
        (n1, n2), the numbers of slips along the two box vectors in the plane,
        each at least 2.
    height : float64, optional
        The fault, at this fractional coordinate along the box vector of axis.
        Default 0.5.
    axis : int32 or str, optional
        The Cartesian axis normal to the fault. Default z.
    relax : bool, optional
        Relax the atoms along the normal only, as is usual, or not at all.
        Default True.
    max_force : float64, optional
        Convergence of the minimizations in eV/Å. Default 1e-4.
    max_steps : int32, optional
        Largest number of steps of each minimization. Default 10000.

    Returns
    -------
    GammaSurfaceResult
        The energy per area over one period of the plane.
    """
    k, area = _fault_plane(crystal, axis)
    counts = np.asarray(points)
    if (
        counts.shape != (2,)
        or not np.issubdtype(counts.dtype, np.integer)
        or (counts < 2).any()
    ):
        raise InvalidParameter(
            f"points must be two integers of at least 2, not {points!r}"
        )
    vectors = crystal.box.matrix[[i for i in range(3) if i != k]].copy()
    n1, n2 = (int(n) for n in counts)
    steps = np.stack(np.meshgrid(np.arange(n1) / n1, np.arange(n2) / n2, indexing="ij"))
    energy = _fault_energies(
        crystal,
        calculator,
        steps.reshape(2, -1).T @ vectors,
        height,
        k,
        _options(max_force, max_steps) if relax else None,
    )
    return GammaSurfaceResult(
        vectors=vectors,
        energy=energy.reshape(n1, n2) / area * units.EV_PER_A2_TO_J_PER_M2,
        area=area,
    )
