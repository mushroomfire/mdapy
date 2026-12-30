# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Elastic constants and mechanical stability of a crystal under pressure."""

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from mdapy.analysis._symmetry import _rotations, _with_moments
from mdapy.calculators._base import Calculator, for_small_strains
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.properties._elastic import ElasticResult, elastic_constants
from mdapy.simulation import _minimize


@dataclass(frozen=True)
class PressureElasticResult(Result):
    """Elastic constants of a crystal against pressure.

    Attributes
    ----------
    pressures : numpy.ndarray
        (P,) float64 pressures in GPa.
    volumes : numpy.ndarray
        (P,) float64 volumes per atom in Å³.
    constants : numpy.ndarray
        (P, 6, 6) float64 elastic constants in GPa, in Voigt order xx, yy, zz,
        yz, xz, xy: the stress-strain coefficients under each pressure, which
        fix the sound waves and the stability.
    stability : numpy.ndarray
        (P,) float64 the smallest stiffness against a homogeneous strain in GPa,
        as ``ElasticResult.strain_modes`` gives it; the crystal is unstable where it
        is negative.
    results : tuple of ElasticResult
        The elastic constants under each pressure, with the moduli.
    systems : tuple of System
        The relaxed crystal under each pressure.
    """

    pressures: np.ndarray
    volumes: np.ndarray
    constants: np.ndarray
    stability: np.ndarray
    results: tuple[ElasticResult, ...]
    systems: tuple[System, ...]

    def stability_limits(self) -> np.ndarray:
        """The pressures at which the crystal becomes stable or unstable.

        Returns
        -------
        numpy.ndarray
            (M,) float64 pressures in GPa where ``stability`` changes its sign,
            on straight lines between the pressures; empty if it does not.
        """
        order = np.argsort(self.pressures)
        p, s = self.pressures[order], self.stability[order]
        k = np.flatnonzero((s[:-1] > 0) != (s[1:] > 0))
        return p[k] - s[k] * (p[k + 1] - p[k]) / (s[k + 1] - s[k])


def _is_cubic(rotations: np.ndarray) -> bool:
    """Whether a group of rotations (K, 3, 3) leaves a symmetric tensor a single
    number: the mean of the characters of its rotations is that count."""
    squares = np.einsum("kab,kba->k", rotations, rotations)
    traces = np.trace(rotations, axis1=1, axis2=2)
    return bool(np.mean(0.5 * (traces**2 + squares)) < 1.5)


def pressure_elastic_constants(
    system: System,
    calculator: Calculator,
    pressures: ArrayLike,
    *,
    strain: float = 1e-3,
    max_force: float = 1e-4,
    max_stress: float = 1e-3,
    max_steps: int = 5000,
    symmetry: bool | None = None,
) -> PressureElasticResult:
    """Elastic constants of a crystal under hydrostatic pressures, and its
    stability against homogeneous strains.

    Parameters
    ----------
    system : System
        The crystal, periodic in every direction.
    calculator : Calculator
        Computes energies, forces and the virial.
    pressures : array_like
        (P,) float64 pressures in GPa, negative ones for tension. The crystal
        relaxes to each from the one before, so list them in the order of the
        path.
    strain : float64, optional
        Magnitude of the strains, as in ``elastic_constants``. Default 1e-3.
    max_force : float64, optional
        Convergence of each relaxation in eV/Å. Default 1e-4.
    max_stress : float64, optional
        Convergence of the pressure in GPa. Default 1e-3.
    max_steps : int32, optional
        Largest number of steps of each relaxation. Default 5000.
    symmetry : bool, optional
        Keep a cubic crystal cubic as it relaxes, and compute fewer strains, by
        the symmetry operations found by spglib. Default None, which means
        True.

    Returns
    -------
    PressureElasticResult
        The volume, the elastic constants, their smallest stiffness and the
        relaxed crystal at each pressure. If the crystal does not relax to a
        pressure or loses its symmetry on the way there, the function warns and
        returns the pressures before.

    Raises
    ------
    InvalidParameter
        If the box is not periodic in every direction, there are no pressures or
        they are not finite, the calculator does not compute what is needed, the
        crystal does not relax to the first pressure, or an option is invalid.
    """
    if not system.box.pbc.all():
        raise InvalidParameter(
            "elastic constants under pressure need a crystal periodic in every "
            "direction"
        )
    pressures = np.array(pressures, dtype=np.float64, ndmin=1)
    if pressures.ndim != 1 or not pressures.size or not np.isfinite(pressures).all():
        raise InvalidParameter("pressures must be one or more finite numbers in GPa")
    # one mesh of k-points along the whole path
    calculator = for_small_strains(calculator, system)
    rotations = _rotations(_with_moments(system, calculator), symmetry)
    # a cubic crystal beyond its limit stays what it is only in a cubic box
    cell = "isotropic" if _is_cubic(rotations) else "full"
    systems: list[System] = []
    results: list[ElasticResult] = []
    for pressure in pressures:
        relaxed = _minimize.relaxed(
            systems[-1] if systems else system,
            calculator,
            cell=cell,
            pressure=float(pressure),
            max_force=max_force,
            max_stress=max_stress,
            max_steps=max_steps,
        )
        problem = None
        if not relaxed.converged:
            problem = f"did not relax to {pressure:g} GPa in {max_steps} steps"
        elif len(_rotations(_with_moments(relaxed.system, calculator), symmetry)) < len(
            rotations
        ):
            problem = f"lost its symmetry as it relaxed to {pressure:g} GPa"
        if problem is not None:
            if not systems:
                raise InvalidParameter(f"the crystal {problem}")
            warnings.warn(
                f"the crystal {problem}: the result ends at "
                f"{pressures[len(systems) - 1]:g} GPa",
                stacklevel=2,
            )
            break
        systems.append(relaxed.system)
        results.append(
            elastic_constants(
                relaxed.system,
                calculator,
                strain=strain,
                max_force=max_force,
                max_steps=max_steps,
                symmetry=symmetry,
            )
        )
    return PressureElasticResult(
        pressures=pressures[: len(systems)].copy(),
        volumes=np.array([s.box.volume / len(s) for s in systems]),
        constants=np.array([r.constants for r in results]),
        stability=np.array([r.strain_modes()[0][0] for r in results]),
        results=tuple(results),
        systems=tuple(systems),
    )
