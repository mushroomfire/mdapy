# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The rate of a thermally activated event in harmonic transition state
theory (Vineyard): from the normal modes of its initial state and of its
saddle point."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from mdapy import units
from mdapy.calculators import Calculator
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.properties._phonons import _masses

# the frequency in THz of an eigenvalue of 1 eV/(Å² amu) of a dynamical matrix
_THZ = 1 / (2 * np.pi * np.sqrt(units.AMU_A2_PER_PS2_TO_EV))


@dataclass(frozen=True)
class VineyardResult(Result):
    """The rate of an event in harmonic transition state theory.

    Attributes
    ----------
    barrier : float64
        The energy of the saddle point less that of the initial state, eV.
    prefactor : float64
        The attempt frequency in THz: the product of the frequencies of the
        initial state over that of the stable modes of the saddle point.
    initial : numpy.ndarray
        (3N - 3,) float64 frequencies of the initial state in THz, ascending,
        the three translations left out.
    saddle : numpy.ndarray
        (3N - 4,) float64 frequencies of the stable modes of the saddle point
        in THz, ascending.
    unstable : float64
        The frequency in THz of the unstable mode of the saddle point, the
        magnitude of the imaginary one.
    """

    barrier: float
    prefactor: float
    initial: np.ndarray
    saddle: np.ndarray
    unstable: float

    def rate(self, temperature: float | ArrayLike) -> float | np.ndarray:
        """The rate of the event at a temperature.

        Parameters
        ----------
        temperature : float64 or array_like
            Temperatures in K.

        Returns
        -------
        float64 or numpy.ndarray
            The rate in 1/s, the prefactor times exp(-barrier / k_B T).

        Raises
        ------
        InvalidParameter
            For a temperature that is not positive.
        """
        t = np.asarray(temperature, dtype=float)
        if not (t > 0).all():
            raise InvalidParameter(
                f"temperatures must be positive, not {temperature!r}"
            )
        out = self.prefactor * 1e12 * np.exp(-self.barrier / (units.BOLTZMANN * t))
        return float(out) if out.ndim == 0 else out


def _same_elements(initial: System, saddle: System) -> None:
    """The check that the two states of an event hold the same atoms, in any order.

    Parameters
    ----------
    initial, saddle : System
        The initial state and the saddle point.

    Raises
    ------
    InvalidParameter
        For another number of atoms, or of the atoms of an element or, without
        elements, of a type.
    """
    if len(initial) != len(saddle):
        raise InvalidParameter(
            f"the states have {len(initial)} and {len(saddle)} atoms"
        )
    for name in ("element", "type"):  # numbers of types only without elements
        if name in initial.table.columns and name in saddle.table.columns:
            kinds = (np.sort(np.array(s[name]).astype(str)) for s in (initial, saddle))
            if not np.array_equal(*kinds):
                raise InvalidParameter(
                    f"the states must hold the same atoms: their {name}s differ"
                )
            break


def _hessian(system: System, calculator: Calculator, displacement: float) -> np.ndarray:
    """(3N, 3N) second derivatives of the energy in eV/Å², from central
    differences of the forces, made symmetric."""
    positions = np.asarray(system["positions"], dtype=float)
    n = len(positions)
    out = np.empty((3 * n, 3 * n))
    for i in range(n):
        for a in range(3):
            forces = []
            for sign in (1.0, -1.0):
                moved = positions.copy()
                moved[i, a] += sign * displacement
                found = calculator.compute(system.with_columns(positions=moved))
                forces.append(np.asarray(found.forces, dtype=float).reshape(-1))
            out[3 * i + a] = -(forces[0] - forces[1]) / (2 * displacement)
    return 0.5 * (out + out.T)


def _modes(system: System, calculator: Calculator, displacement: float) -> np.ndarray:
    """(3N - 3,) eigenvalues in eV/(Å² amu) of the dynamical matrix,
    ascending, the three rigid translations projected out and left out."""
    masses = np.repeat(_masses(system), 3)
    root = np.sqrt(masses)
    dynamical = _hessian(system, calculator, displacement) / np.outer(root, root)
    # the rigid translations, along x, y and z, in mass-weighted coordinates
    translations = np.zeros((3, len(masses)))
    for a in range(3):
        translations[a, a::3] = root[a::3]
        translations[a] /= np.linalg.norm(translations[a])
    keep = np.eye(len(masses)) - translations.T @ translations
    values = np.linalg.eigvalsh(keep @ dynamical @ keep)
    # the three translations, now zeros
    drop = np.argsort(np.abs(values))[:3]
    return np.sort(np.delete(values, drop))


def vineyard_rate(
    initial: System,
    saddle: System,
    calculator: Calculator,
    *,
    displacement: float = 0.005,
) -> VineyardResult:
    """The rate of a thermally activated event, such as the jump of a vacancy,
    in harmonic transition state theory.

    Parameters
    ----------
    initial : System
        The initial state, a minimum of the energy, periodic, with a ``mass``
        or an ``element`` column.
    saddle : System
        The saddle point, the same atoms, in any order, in the same box, such
        as the image of highest energy of ``neb`` with the climbing image.
    calculator : Calculator
        Computes the energy and the forces.
    displacement : float64, optional
        Displacement in Å of each atom along x, y and z, by plus and minus,
        for the second derivatives of the energy. Default 0.005.

    Returns
    -------
    VineyardResult
        The barrier, the prefactor, the frequencies of the two states and
        that of the unstable mode; its ``rate`` gives the rate at a
        temperature.

    Raises
    ------
    InvalidParameter
        If a state is not periodic in every direction, the two differ in the
        number, elements or masses of their atoms or in their box, an atom has
        neither an element nor a mass, there are fewer than two atoms, the
        displacement is not positive, the calculator does not compute the
        energy and the forces, the initial state has a mode of negative
        curvature, or the saddle point has not exactly one.
    """
    if not (initial.box.pbc.all() and saddle.box.pbc.all()):
        raise InvalidParameter("both states must be periodic in every direction")
    _same_elements(initial, saddle)
    if not np.allclose(*(np.sort(_masses(s)) for s in (initial, saddle)), rtol=1e-6):
        raise InvalidParameter(
            "the states must hold the same atoms: their masses differ"
        )
    if len(initial) < 2:
        raise InvalidParameter("an event needs two atoms or more")
    box = initial.box.matrix
    if not np.allclose(saddle.box.matrix, box, rtol=0.0, atol=1e-8 * np.abs(box).max()):
        raise InvalidParameter("the two states must be in the same box")
    if not displacement > 0:
        raise InvalidParameter(f"displacement must be positive, not {displacement!r}")
    needed = {"energy", "forces"}
    if not needed <= calculator.implemented:
        raise InvalidParameter(
            f"{type(calculator).__name__} does not compute {sorted(needed)}"
        )
    before = _modes(initial, calculator, displacement)
    negative = int(np.count_nonzero(before < 0))
    if negative:
        raise InvalidParameter(
            f"the initial state is not a minimum: {negative} modes of negative curvature"
        )
    after = _modes(saddle, calculator, displacement)
    unstable = int(np.count_nonzero(after < 0))
    if unstable != 1:
        raise InvalidParameter(
            f"the saddle point has {unstable} unstable modes, not one"
        )
    first = np.sqrt(before) * _THZ
    stable = np.sqrt(after[1:]) * _THZ
    prefactor = math.exp(float(np.log(first).sum() - np.log(stable).sum()))
    energies = [calculator.compute(s).energy for s in (initial, saddle)]
    return VineyardResult(
        barrier=float(energies[1] - energies[0]),
        prefactor=prefactor,
        initial=first,
        saddle=stable,
        unstable=float(np.sqrt(-after[0]) * _THZ),
    )
