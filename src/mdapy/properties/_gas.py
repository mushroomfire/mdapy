# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The chemical potential of an atom in an ideal gas of molecules of two atoms, or
of single atoms: half that of the molecule,

    E + kT ln(p L^3 / kT) - kT ln q,

E the energy of the molecule at rest, L its thermal wavelength and q the sum over its
electronic ground state, vibrations and rotations. The spins of the nuclei weigh the
rotations, but their own number of states is left out, as in the tables of entropies.

The constants of the molecules are those of Huber and Herzberg, Constants of Diatomic
Molecules (1979), in the NIST Chemistry WebBook: the distance r_e, from which the
constant of the rotation follows with the masses, and the vibration."""

import math
from typing import Any, NamedTuple

import numpy as np

from mdapy import units
from mdapy.elements import atomic_masses
from mdapy.errors import InvalidParameter
from mdapy.simulation.monte_carlo._exchange import _finite, _wavelength
from mdapy.simulation.monte_carlo._kmc import _positive

_ATOMS = ("He", "Ne", "Ar")
_PER_CM = units.PLANCK * 2.99792458e10 * 1e-12  # eV


class _Molecule(NamedTuple):
    element: str
    distance: float  # r_e, Å
    vibration: float  # omega_e, 1/cm
    anharmonic: float  # omega_e x_e, 1/cm
    coupling: float  # alpha_e, of the rotation with the vibration, 1/cm
    electrons: int  # states of the electronic ground state
    even: float  # the share of the nuclear spin states with even rotations
    odd: float


_MOLECULES = {
    "H2": _Molecule("H", 0.74144, 4401.213, 121.336, 3.0622, 1, 1 / 4, 3 / 4),
    "N2": _Molecule("N", 1.097685, 2358.57, 14.324, 0.017318, 1, 2 / 3, 1 / 3),
    "O2": _Molecule("O", 1.20752, 1580.193, 11.981, 0.01593, 3, 0.0, 1.0),
}


def _levels(gas: _Molecule, mass: float) -> tuple[float, np.ndarray, np.ndarray]:
    """The zero point, the levels above it in eV, and how many states each has."""
    hbar = units.PLANCK / (2.0 * math.pi)
    inertia = 0.5 * mass * gas.distance**2 * units.AMU_A2_PER_PS2_TO_EV
    rotation = hbar**2 / (2.0 * inertia) / _PER_CM
    v = np.arange(int(gas.vibration / (2.0 * gas.anharmonic)))[:, None] + 0.5
    j = np.arange(200)
    vibration = gas.vibration * v - gas.anharmonic * v**2
    zero = float(vibration[0, 0])
    levels = vibration - zero + (rotation - gas.coupling * v) * j * (j + 1)
    states = gas.electrons * np.where(j % 2 == 0, gas.even, gas.odd) * (2 * j + 1)
    # where the coupling turns the rotation of a high vibration around, no level
    rising = rotation - gas.coupling * v > 0.0
    return zero * _PER_CM, levels * _PER_CM, np.where(rising, states, 0.0)


def gas_chemical_potential(
    gas: str,
    temperature: float,
    pressure: float,
    energy: float,
    *,
    zero_point: bool = True,
) -> float:
    """The chemical potential of an atom in equilibrium with an ideal gas, such as
    that of hydrogen with H2: half that of the molecule, whose vibrations and
    rotations are those measured.

    Parameters
    ----------
    gas : str
        ``"H2"``, ``"N2"``, ``"O2"``, ``"He"``, ``"Ne"`` or ``"Ar"``.
    temperature : float64
        Temperature in K, positive.
    pressure : float64
        Pressure in GPa, positive; 1 bar is 1e-4. At high pressures a real gas
        departs from the ideal one.
    energy : float64
        The energy in eV of one molecule at rest at its minimum, or of a single atom,
        alone in the potential of the simulation, whose zero the result has.
    zero_point : bool, optional
        Whether the energy of the zero-point vibration of the molecule is in.
        Default True, also for a gas in equilibrium with classical atoms; False
        where energies without any zero point are compared.

    Returns
    -------
    float64
        The chemical potential in eV per atom, for ``grand_canonical_monte_carlo``
        and ``ExchangeAtoms``.

    Raises
    ------
    InvalidParameter
        For a gas that is not known or values that are not positive or finite.
    """
    temperature = _positive("temperature", temperature)
    pressure = _positive("pressure", pressure)
    energy = _finite("energy", energy)
    _check_gas(gas)
    kt = units.BOLTZMANN * temperature
    volume = kt / (pressure * units.GPA_TO_EV_PER_A3)  # of each molecule
    if gas in _ATOMS:
        length = _wavelength(float(atomic_masses([gas])[0]), temperature)
        return energy + kt * (3.0 * math.log(length) - math.log(volume))
    molecule = _MOLECULES[gas]
    mass = float(atomic_masses([molecule.element])[0])
    zero, levels, states = _levels(molecule, mass)
    length = _wavelength(2.0 * mass, temperature)
    inside = math.log(float((states * np.exp(-levels / kt)).sum()))
    whole = energy + kt * (3.0 * math.log(length) - math.log(volume) - inside)
    return 0.5 * (whole + (zero if zero_point else 0.0))


def _check_gas(gas: Any) -> None:
    if not isinstance(gas, str) or gas not in (*_MOLECULES, *_ATOMS):
        raise InvalidParameter(
            f"gas must be one of {[*_MOLECULES, *_ATOMS]}, not {gas!r}"
        )
