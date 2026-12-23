# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The electron-phonon coupling of a metal from the elements of its
first-order potentials: the result of ``ElectronicStructure.electron_phonon``
(properties/_electronic.py), and the integrals over the Brillouin zone and
over the energies it is made of, which need no DFT.

Of the bands n at k and m at k + q and the displacement p = (atom, direction)
of wave vector q, d^p = <k+q m|dV/du_p|k n>, and with the phonon nu of
polarization e, |g|^2 = hbar / (2 omega) |sum_p e_p d^p / sqrt(M_p)|^2.
Two sums over the pairs of states carry everything, both spinless and per
cell, the mean over k and q understood:
  W_pp'(q) = sum_nm conj(d^p) d^p' delta(e_n - E_F) delta(e_m - E_F),
  H(e) = sum_nm sum_p hbar^2 / (2 M_p) |d^p|^2 delta(e_n - e) delta(e_m - e).
|g|^2 hbar omega summed over the modes is sum_p hbar^2 / (2 M_p) |d^p|^2: H,
and the coupling made of it, take no phonon.

The product of the two delta functions is that of delta(e_n - e_m) and of
delta((e_n + e_m) / 2 - e). Each is a normalized Gaussian exp(-(x / z)^2) whose
width z follows the change of its argument over a step of the mesh of k
(Yates, Wang, Vanderbilt and Souza, Phys. Rev. B 75, 195121 (2007)), so that
fast and flat bands are both resolved."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from mdapy import units
from mdapy.core.result import Result
from mdapy.errors import InvalidParameter
from mdapy.properties._hot_electrons import (
    _HBAR,
    _LEAST,
    _PER_VOLUME,
    _REACH,
    _nodes,
    _occupation,
)
from mdapy.properties._phonons import Phonons

# the width of a Gaussian over the change of its argument from one point of the
# mesh to the next, and the least width in eV. With 12 points a side of each of
# 8 wave vectors 0.7 is 4 % below the limit in aluminium and 4 % above it in
# copper, whose d bands begin 1.5 eV below the Fermi level: there 1.0 is 16 %
# too high, as it reaches them, and 0.5 is 8 % too low in aluminium; linear
# tetrahedra take 48 points in a model of aluminium
_WIDTH = 0.7
_NARROWEST = 0.02
# Gaussians end at this many widths (1e-7 of the top)
_TAIL = 4.0
# eV between the energies of the coupling strength
_STEP = 0.02
# pairs of states and energies treated at once
_PAIRS = 1 << 21
# amu Å² eV: hbar^2, and of omega^2 in eV/(Å² amu) (hbar omega)^2 in eV²
_HBAR2 = (_HBAR * 1e12) ** 2 / units.AMU_A2_PER_PS2_TO_EV
# omega^2 in eV/(Å² amu) below which a mode has no frequency (0.05 THz)
_STILL = (2.0 * math.pi * 0.05) ** 2 * units.AMU_A2_PER_PS2_TO_EV


def offsets(count: int) -> np.ndarray:
    """Where the meshes of k of count wave vectors q start: (count, 3)
    fractions of a step, spread evenly and off every plane of symmetry. On a
    mesh through Γ the symmetry of the crystal puts e_n(k) = e_m(k + q) on
    planes of its points; and as the meshes differ, so do their errors."""
    ratio = 1.2207440846057596  # x^4 = x + 1: the sequence of R3
    return (0.5 + np.arange(1, count + 1)[:, None] / ratio ** np.arange(1, 4)) % 1.0


def slopes(energies: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """(K, B, 3) the change of the energies (K, B) of a mesh of counts, the
    last index the fastest, over a step along each of its directions, by
    central differences."""
    mesh = energies.reshape(*(int(c) for c in counts), -1)
    parts = [0.5 * (np.roll(mesh, -1, i) - np.roll(mesh, 1, i)) for i in range(3)]
    return np.stack(parts, axis=-1).reshape(*energies.shape, 3)


def widths(
    first: np.ndarray, second: np.ndarray, sigma: float | None, cell: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """The widths (K, N, M) of the Gaussians of e_n - e_m and of (e_n + e_m)
    / 2 of bands with the slopes first (K, N, 3) and second (K, M, 3); with
    sigma those that make the product the one of two Gaussians of width sigma,
    of e_n and of e_m. cell: at q = 0, the steps of the mesh of k from Γ to the
    border of the cell of q, a ball: the mean of delta(e_n(k) - e_m(k + q))
    over it is added, 3 / (4 v r) of a band of slope v that is both n and m."""
    a, b = first[:, :, None, :], second[:, None, :, :]
    if sigma is not None:
        shape = np.broadcast_shapes(a.shape, b.shape)[:-1]
        apart = np.full(shape, math.sqrt(2.0) * sigma)
        middle = np.full(shape, math.sqrt(0.5) * sigma)
    else:
        apart = _WIDTH * np.linalg.norm(a - b, axis=-1)
        middle = _WIDTH * np.linalg.norm(0.5 * (a + b), axis=-1)
        middle = np.maximum(middle, _NARROWEST)
        apart = np.maximum(apart, _NARROWEST)
    if cell:
        ball = 4.0 / (3.0 * math.sqrt(math.pi)) * cell * np.linalg.norm(b, axis=-1)
        apart = np.hypot(apart, ball)
    return apart, middle


def without_translations(elements: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """The elements d (K, 3 N, B, B) of q = 0 less those of the translations of
    the crystal, which couple no two states of one energy but, as (e_n - e_m)
    times a momentum, those that a Gaussian of a finite width takes for equal:
    of each atom the part of its mass (N,), which leaves the sum over the atoms
    of every other mode as it is."""
    d = elements.reshape(len(elements), -1, 3, *elements.shape[2:])
    share = (masses / masses.sum())[:, None, None, None]
    return (d - share * d.sum(axis=1, keepdims=True)).reshape(elements.shape)


def _gaussian(x: np.ndarray, width: np.ndarray) -> np.ndarray:
    return np.exp(-((x / width) ** 2)) / (width * math.sqrt(math.pi))


def fermi_tensor(
    first: np.ndarray, second: np.ndarray, elements: np.ndarray, apart: np.ndarray,
    middle: np.ndarray,
) -> np.ndarray:  # fmt: skip
    """W (P, P) complex of one q, in eV^-2 times the square of the unit of the
    elements d (K, P, N, M), with the energies first (K, N) and second (K, M)
    from the Fermi level and the widths apart and middle (K, N, M)."""
    a, b = first[:, :, None], second[:, None, :]
    weight = _gaussian(a - b, apart) * _gaussian(0.5 * (a + b), middle)
    d = elements.transpose(1, 0, 2, 3).reshape(elements.shape[1], -1)
    held = np.flatnonzero(weight.ravel() > 0)
    d = d[:, held]
    return (d.conj() * weight.ravel()[held]) @ d.T / len(first)


def strength(
    first: np.ndarray, second: np.ndarray, squares: np.ndarray, apart: np.ndarray,
    middle: np.ndarray, grid: np.ndarray,
) -> np.ndarray:  # fmt: skip
    """(F,) the mean over k of sum_nm squares delta(e_n - e) delta(e_m - e) at
    the evenly spaced energies e of grid (F,), of squares (K, N, M), the
    energies first (K, N) and second (K, M), and the widths."""
    a, b = first[:, :, None], second[:, None, :]
    held = np.nonzero(np.abs(a - b) < _TAIL * apart)
    narrow, wide = apart[held], middle[held]
    left, right = first[held[0], held[1]], second[held[0], held[2]]
    value = squares[held] * _gaussian(left - right, narrow)
    centre = 0.5 * (left + right)
    step = grid[1] - grid[0]
    reach = _TAIL * wide
    start = np.clip(np.ceil((centre - reach - grid[0]) / step), 0, len(grid)).astype(
        int
    )
    stop = np.clip(np.floor((centre + reach - grid[0]) / step) + 1, 0, len(grid)).astype(int)  # fmt: skip
    count = np.maximum(stop - start, 0)
    ends = np.cumsum(count)
    out = np.zeros(len(grid))
    if not len(ends) or not ends[-1]:
        return out
    cuts = np.searchsorted(ends, np.arange(_PAIRS, ends[-1], _PAIRS))
    bounds = np.unique(np.concatenate([[0], cuts, [len(count)]]))
    for one, two in zip(bounds[:-1], bounds[1:]):
        w = count[one:two]
        row = np.repeat(np.arange(one, two), w)
        place = start[row] + np.arange(len(row)) - np.repeat(np.cumsum(w) - w, w)
        terms = value[row] * _gaussian(grid[place] - centre[row], wide[row])
        out += np.bincount(place, weights=terms, minlength=len(grid))
    return out / len(first)


def mode_couplings(
    tensor: np.ndarray, matrix: np.ndarray, masses: np.ndarray, density: float
) -> tuple[np.ndarray, np.ndarray]:
    """The frequencies (P,) in THz, ascending, negative of a mode that is not
    stable, and the couplings lambda (P,) of the phonons of a wave vector: of W
    (P, P) in (eV/Å)² eV^-2, its dynamical matrix (P, P) in eV/Å², the masses
    (N,) in amu and the density of states of one spin at the Fermi level, per
    eV. A mode without a stable frequency gets the coupling 0."""
    root = np.repeat(np.sqrt(masses), 3)
    scale = 1.0 / (root[:, None] * root[None, :])
    squares, modes = np.linalg.eigh(matrix * scale)
    overlap = np.einsum("pn,pr,rn->n", modes.conj(), tensor * scale, modes).real
    stable = squares > _STILL
    coupling = np.where(stable, overlap / (density * np.where(stable, squares, 1.0)), 0)
    omega = np.sqrt(np.abs(squares) / units.AMU_A2_PER_PS2_TO_EV)
    return np.sign(squares) * omega / (2.0 * math.pi), coupling


def coupling_integral(
    energies: np.ndarray, strengths: np.ndarray, temperature: float, potential: float
) -> float:
    """The integral over the energies of H(e) (-df/de), in the unit of H, of
    strengths H (F,) at energies (F,) in eV at a temperature in K with the
    chemical potential in eV."""
    kt = units.BOLTZMANN * temperature
    e = _nodes(potential - _REACH * kt, min(potential + _REACH * kt, energies[-1]), kt)
    x = (e - potential) / kt
    weight = _occupation(x) * _occupation(-x) / kt
    return float(np.trapezoid(np.interp(e, energies, strengths, left=0.0) * weight, e))


@dataclass(frozen=True)
class ElectronPhononCoupling(Result):
    """The coupling of the electrons of a metal to its phonons. Made by
    ``ElectronicStructure.electron_phonon``.

    Attributes
    ----------
    phonons : Phonons
        The phonons of the same first-order potentials.
    wave_vectors : numpy.ndarray
        (Q, 3) float64 wave vectors of the phonons, the whole mesh, in units
        of the reciprocal lattice vectors.
    frequencies : numpy.ndarray
        (Q, 3 N) float64 frequencies in THz, ascending at each wave vector.
    mode_couplings : numpy.ndarray
        (Q, 3 N) float64 the coupling λ of each phonon, zero for the
        translations at Γ and for a mode that is not stable.
    fermi_density : float64
        Density of states at the Fermi level in states per eV of the cell,
        both spins.
    energies : numpy.ndarray
        (F,) float64 energies of the electrons in eV relative to the Fermi
        level, ascending.
    strengths : numpy.ndarray
        (F,) float64 the strength of the coupling at each energy in eV: the
        squares of the matrix elements times twice the energy of the phonon,
        halved, over every pair of states of that energy, of one spin and per
        cell.
    dos_energies : numpy.ndarray
        (D,) float64 energies in eV relative to the Fermi level, ascending.
    dos : numpy.ndarray
        (D,) float64 density of states at ``dos_energies`` in states per eV of
        the cell, both spins.
    volume : float64
        The volume of the cell in Å³.
    mesh : numpy.ndarray
        (3,) int32 wave vectors of the electrons along each reciprocal
        lattice vector of the sums over the Fermi surface.
    """

    phonons: Phonons
    wave_vectors: np.ndarray
    frequencies: np.ndarray
    mode_couplings: np.ndarray
    fermi_density: float
    energies: np.ndarray
    strengths: np.ndarray
    dos_energies: np.ndarray
    dos: np.ndarray
    volume: float
    mesh: np.ndarray

    @property
    def coupling_constant(self) -> float:
        """float64 λ, the sum of ``mode_couplings`` over the phonons of a
        wave vector, averaged over the wave vectors."""
        return float(self.mode_couplings.sum(axis=1).mean())

    @property
    def coupling_moment(self) -> float:
        """float64 λ⟨ω²⟩ times ħ² in meV², as ``hot_electrons`` takes it: of
        the matrix elements at the Fermi level, whatever the frequencies."""
        at_fermi = float(np.interp(0.0, self.energies, self.strengths))
        return 4.0 * at_fermi / self.fermi_density * 1e6

    def spectral_function(
        self, frequencies: ArrayLike, sigma: float = 0.2
    ) -> np.ndarray:
        """The Eliashberg spectral function α²F.

        Parameters
        ----------
        frequencies : array_like of float64
            (W,) frequencies in THz.
        sigma : float64, optional
            Width in THz of the Gaussian, its standard deviation, of each
            phonon. Default 0.2.

        Returns
        -------
        numpy.ndarray
            (W,) float64 α²F at each frequency, without a unit.

        Raises
        ------
        InvalidParameter
            For a ``sigma`` that is not positive.
        """
        if not sigma > 0:
            raise InvalidParameter(f"sigma must be positive, not {sigma!r}")
        grid = np.asarray(frequencies, dtype=float)
        coupled = self.mode_couplings != 0
        omega = self.frequencies[coupled]
        weight = 0.5 * self.mode_couplings[coupled] * omega / len(self.wave_vectors)
        out = np.zeros(grid.shape)
        for f, w in zip(omega, weight):
            out += w * _gaussian(grid - f, math.sqrt(2.0) * sigma)
        return out

    def coupling(self, temperatures: ArrayLike) -> np.ndarray:
        """The electron-phonon coupling of the two-temperature model at
        temperatures of the electrons, with the matrix elements of the states
        at each energy.

        Parameters
        ----------
        temperatures : array_like of float64
            (T,) temperatures of the electrons in K, positive.

        Returns
        -------
        numpy.ndarray
            (T,) float64 coupling in W/(m³ K).

        Raises
        ------
        InvalidParameter
            For temperatures that are not positive, or above those for which
            the bands were computed.
        """
        from mdapy.properties._electronic import _thermal
        from mdapy.properties._hot_electrons import _Short

        t = np.atleast_1d(np.asarray(temperatures, dtype=float))
        if t.ndim != 1 or not (np.isfinite(t).all() and (t > 0).all()):
            raise InvalidParameter("temperatures must be positive")
        try:
            potentials = _thermal(self.dos_energies, self.dos, t)[3]
        except _Short:
            potentials = np.full(len(t), np.inf)
        if (potentials + _LEAST * units.BOLTZMANN * t > self.energies[-1]).any():
            raise InvalidParameter(
                f"the bands do not reach the energies of {t.max():g} K: give "
                "electron_phonon a higher temperature"
            )
        integrals = [
            coupling_integral(self.energies, self.strengths, float(x), float(mu))
            for x, mu in zip(t, potentials)
        ]
        rate = 4.0 * math.pi * units.BOLTZMANN / _HBAR  # eV/K times 1/(eV s)
        return rate * np.array(integrals) / self.volume * _PER_VOLUME

    def table(self, temperatures: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """The coupling with the temperature of the electrons, as
        ``TwoTemperature`` takes it.

        Parameters
        ----------
        temperatures : array_like of float64
            (T,) two or more different temperatures in K, positive.

        Returns
        -------
        (numpy.ndarray, numpy.ndarray)
            (T,) float64 each: the temperatures in K, ascending, and the
            coupling in W/(m³ K) at each.

        Raises
        ------
        InvalidParameter
            As ``coupling``, or for fewer than two different temperatures.
        """
        t = np.unique(np.asarray(temperatures, dtype=float))
        if len(t) < 2:
            raise InvalidParameter("a table needs two or more different temperatures")
        return t, self.coupling(t)
