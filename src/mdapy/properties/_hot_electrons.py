# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The electrons of a metal at a temperature of their own, far above that of
the lattice: the result of ``hot_electrons`` (properties/_electronic.py), its
tables for the two-temperature model, and the integrals over a density of
states that need no DFT: the electron-phonon coupling of Lin, Zhigilei and
Celli (2008) and the Fermi level that a density of states has at zero
temperature."""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from mdapy import units
from mdapy.errors import InvalidParameter

# eV s
_HBAR = units.PLANCK_SI / (2.0 * math.pi * units.ELEMENTARY_CHARGE)
# eV/Å³ to J/m³, and so eV/(K Å³) to J/(m³ K) and eV/(s K Å³) to W/(m³ K)
_PER_VOLUME = units.ELEMENTARY_CHARGE * 1e30
# the points of the integrals over the energies per kT, at most this far apart
# in eV, as those of the thermal properties of a density of states
_PER_KT = 100
_FINEST = 1e-3
# the integrals of the coupling reach this many kT below the chemical
# potential, and as many above it where the density of states does; it must
# reach _LEAST kT above, where -df/de is e^-11 of its largest value: the bands
# of a self-consistent field at a temperature reach 11.5 kT
_REACH = 20.0
_LEAST = 11.0

_TABLES = ("heat_capacity", "coupling")


class _Short(Exception):
    """The density of states ends below the energies that a temperature
    needs."""


def _occupation(x: np.ndarray) -> np.ndarray:
    """1 / (e^x + 1) of any x."""
    return 0.5 * (1.0 - np.tanh(0.5 * x))


def _nodes(low: float, high: float, kt: float) -> np.ndarray:
    """Energies from low to high on multiples of the step of a temperature."""
    step = min(kt / _PER_KT, _FINEST)
    return step * np.arange(np.floor(low / step), np.ceil(high / step) + 1)


def _cold_fermi(energies: np.ndarray, density: np.ndarray, kt: float) -> float:
    """The Fermi level at zero temperature, in eV, of the electrons that the
    density of states density (F,), states per eV at energies (F,) in eV
    relative to the chemical potential, ascending, holds at the temperature of
    kt (eV): as many states below it as the Fermi-Dirac occupations fill.
    Below energies[0] the states are full at both; a density that ends below
    _LEAST kT raises _Short."""
    high = min(_REACH * kt, float(energies[-1]))
    if high < _LEAST * kt:
        raise _Short
    e = _nodes(float(energies[0]), high, kt)
    g = np.interp(e, energies, density, left=0.0)
    electrons = float(np.trapezoid(g * _occupation(e / kt), e))
    below = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(e))])
    return float(np.interp(electrons, below, e))


def _coupling(
    energies: np.ndarray,
    density: np.ndarray,
    temperatures: np.ndarray,
    potentials: np.ndarray,
    fermi: float,
) -> np.ndarray:
    """(T,) the integral over the energies of g² (-df/de) over g at the Fermi
    level fermi (eV), in states per eV, of the density of states density (F,)
    at energies (F,) in eV, ascending, at temperatures (T,) in K with the
    chemical potentials (T,) in eV; at 0 K g at the Fermi level itself. A
    density that ends below _LEAST kT above a chemical potential raises
    _Short; one that is zero at the Fermi level, InvalidParameter."""
    at_fermi = float(np.interp(fermi, energies, density, left=0.0, right=0.0))
    if not at_fermi > 0.0:
        raise InvalidParameter(
            "the density of states is zero at the Fermi level: the coupling of "
            "this form is that of a metal"
        )
    out = np.full(len(temperatures), at_fermi)
    for i, (t, mu) in enumerate(zip(temperatures, potentials)):
        if t == 0:
            continue
        kt = units.BOLTZMANN * float(t)
        high = min(float(mu) + _REACH * kt, float(energies[-1]))
        if high < float(mu) + _LEAST * kt:
            raise _Short
        e = _nodes(float(mu) - _REACH * kt, high, kt)
        g = np.interp(e, energies, density, left=0.0)
        x = (e - mu) / kt
        w = _occupation(x) * _occupation(-x) / kt
        out[i] = float(np.trapezoid(g * g * w, e)) / at_fermi
    return out


def _coupling_si(integral: np.ndarray, moment: float, volume: float) -> np.ndarray:
    """The coupling in W/(m³ K) of the integrals of _coupling (states per eV
    of a cell of volume Å³) and the moment λ⟨ω²⟩ of the electron-phonon
    spectral function times ħ², in meV²."""
    rate = math.pi * units.BOLTZMANN * moment * 1e-6 / _HBAR  # eV²/(s K)
    return rate * np.asarray(integral, dtype=float) / volume * _PER_VOLUME


def _read_only(*arrays: Any) -> None:
    for a in arrays:
        if isinstance(a, np.ndarray):
            a.flags.writeable = False


@dataclass(frozen=True)
class HotElectrons:
    """The electrons of a crystal at temperatures of their own, its atoms
    fixed, per atom. Made by ``hot_electrons``.

    Attributes
    ----------
    method : str
        ``"self-consistent"``: of the self-consistent field at each
        temperature; ``"fixed-dos"``: of the density of states of the ground
        state, which the temperature does not change.
    temperatures : numpy.ndarray
        (T,) float64 temperatures of the electrons in K.
    free_energy : numpy.ndarray
        (T,) float64 free energy in eV relative to the energy of the ground
        state.
    energy : numpy.ndarray
        (T,) float64 energy in eV relative to that of the ground state.
    entropy : numpy.ndarray
        (T,) float64 entropy in eV/K.
    heat_capacity : numpy.ndarray
        (T,) float64 heat capacity at constant volume in eV/K.
    chemical_potential : numpy.ndarray
        (T,) float64 chemical potential of the electrons in eV relative to
        the Fermi level of the ground state.
    volume : float64
        The volume per atom in Å³.
    pressure : numpy.ndarray or None
        (T,) float64 pressure in GPa, of the cell with its electrons at each
        temperature; None with ``"fixed-dos"``.
    electronic_pressure : numpy.ndarray or None
        (T,) float64 pressure in GPa less that of the ground state; None with
        ``"fixed-dos"``.
    coupling : numpy.ndarray or None
        (T,) float64 electron-phonon coupling in W/(m³ K); None without a
        ``coupling_moment``.
    consistency : numpy.ndarray or None
        (T,) float64, the relative difference of the heat capacity from the
        energies and that from the entropies of the fields, which a converged
        field with enough bands makes equal; None with ``"fixed-dos"``.
    magnetization : numpy.ndarray or None
        (T,) float64 magnetization of the cell in Bohr magnetons, of spinors
        its length; None without spin and with ``"fixed-dos"``.
    bands : numpy.ndarray or None
        (T,) int32 bands of the fields at each temperature; None with
        ``"fixed-dos"``.
    fixed_dos : HotElectrons or None
        With ``"self-consistent"``, the same at the density of states of the
        ground state; else None.
    """

    method: str
    temperatures: np.ndarray
    free_energy: np.ndarray
    energy: np.ndarray
    entropy: np.ndarray
    heat_capacity: np.ndarray
    chemical_potential: np.ndarray
    volume: float
    pressure: np.ndarray | None = None
    electronic_pressure: np.ndarray | None = None
    coupling: np.ndarray | None = None
    consistency: np.ndarray | None = None
    magnetization: np.ndarray | None = None
    bands: np.ndarray | None = None
    fixed_dos: "HotElectrons | None" = None

    def __post_init__(self):
        _read_only(*vars(self).values())

    def table(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """A coefficient of the two-temperature model with the temperature
        of the electrons, as ``TwoTemperature`` takes it.

        Parameters
        ----------
        name : str
            ``"heat_capacity"`` or ``"coupling"``.

        Returns
        -------
        (numpy.ndarray, numpy.ndarray)
            (T,) float64 each: the temperatures in K, ascending, and the heat
            capacity per volume in J/(m³ K) or the coupling in W/(m³ K) at
            each.

        Raises
        ------
        InvalidParameter
            For another name, a coupling that was not computed, fewer than two
            temperatures, or values that are not positive, which
            ``TwoTemperature`` does not take.
        """
        if name not in _TABLES:
            raise InvalidParameter(f"name must be one of {list(_TABLES)}, not {name!r}")
        if name == "coupling":
            if self.coupling is None:
                raise InvalidParameter(
                    "no coupling was computed: give coupling_moment to hot_electrons"
                )
            values = self.coupling
        else:
            values = self.heat_capacity / self.volume * _PER_VOLUME
        order = np.argsort(self.temperatures, kind="stable")
        temperatures, values = self.temperatures[order], np.asarray(values)[order]
        if (
            len(temperatures) < 2
            or not (np.diff(temperatures) > 0).all()
            or not (temperatures > 0).all()
            or not (values > 0).all()
        ):
            raise InvalidParameter(
                f"a table of {name} needs two or more different positive temperatures "
                "and positive values at each"
            )
        return temperatures.copy(), values.copy()
