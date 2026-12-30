# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The density of the atoms of a harmonic crystal at a temperature: a Gaussian,
of quantum or of classical statistics."""

from functools import cached_property

import numpy as np

from mdapy import units

# eigenvalues of the dynamical matrix below this part of the largest are not of
# a stable crystal
_STABLE = 1e-8
# an eigenvalue that is not positive becomes its size, and at least that of this
# part of the highest frequency
_LIFTED = 0.05
# eigenvalues that differ by less than this part of their sum are equal in a
# difference quotient
_EQUAL = 1e-5
_HBAR = units.PLANCK / (2 * np.pi)  # eV ps


def _expanded(constants: np.ndarray, moved: np.ndarray) -> np.ndarray:
    """(3N, 3N) the force constants between all atoms of the supercell, from
    those of the first cell and the atom that each atom is, moved by each cell."""
    n, count = constants.shape[:2]
    full = np.empty((len(moved), n, count, 3, 3))
    for cell, atoms in enumerate(moved):
        full[cell][:, atoms] = constants
    return full.transpose(0, 1, 3, 2, 4).reshape(3 * count, 3 * count)


def _harmonic_free_energy(
    frequencies: np.ndarray, temperature: float, quantum: bool
) -> np.ndarray:
    """The free energy in eV of harmonic oscillators of frequencies in THz."""
    quanta = units.PLANCK * frequencies
    kt = units.BOLTZMANN * temperature
    if not quantum:
        return kt * np.log(quanta / kt)
    if kt == 0:
        return 0.5 * quanta
    return 0.5 * quanta + kt * np.log(-np.expm1(-quanta / kt))


class _Gaussian:
    """The density of the displacements of the atoms of a supercell from their
    mean places at a temperature, for force constants (3N, 3N) in eV/Å². The
    center of the atoms does not move. Eigenvalues of the dynamical matrix that
    are not positive are ``lifted`` when asked, else ``stable`` is False."""

    def __init__(
        self,
        constants: np.ndarray,
        masses: np.ndarray,
        temperature: float,
        quantum: bool,
        *,
        lift: bool = False,
    ):
        self.root = np.sqrt(np.repeat(masses, 3))
        dynamical = constants / np.outer(self.root, self.root)
        dynamical = 0.5 * (dynamical + dynamical.T)
        # the three translations go above all other modes and are left out
        moves = (self.root.reshape(-1, 3)[:, :, None] * np.eye(3)).reshape(-1, 3)
        moves /= np.linalg.norm(moves, axis=0)
        above = 10 * np.abs(dynamical).sum(axis=1).max() + 1.0
        dynamical += above * moves @ moves.T
        values, vectors = np.linalg.eigh(dynamical)
        self.values, self.vectors = values[:-3], vectors[:, :-3]
        largest = np.abs(self.values).max()
        low = self.values <= _STABLE * largest
        self.stable = not low.any()
        self.lifted = bool(lift and low.any() and largest > 0)
        if self.lifted:
            self.values = np.where(
                low,
                np.maximum(np.abs(self.values), _LIFTED**2 * largest),
                self.values,
            )
            self.stable = True
        self.temperature, self.quantum = temperature, quantum

    @cached_property
    def frequencies(self) -> np.ndarray:
        """Frequencies in THz, from low to high; imaginary ones negative."""
        size = np.sqrt(np.abs(self.values) / units.AMU_A2_PER_PS2_TO_EV)
        return np.sign(self.values) * size / (2 * np.pi)

    @cached_property
    def spread(self) -> np.ndarray:
        """The standard deviation of each mode, in Å amu^1/2."""
        kt = units.BOLTZMANN * self.temperature
        if self.quantum:
            quanta = units.PLANCK * self.frequencies
            x = np.inf if kt == 0 else quanta / (2 * kt)
            return np.sqrt(0.5 * quanta / np.tanh(x) / self.values)
        return np.sqrt(kt / self.values)

    @cached_property
    def response_root(self) -> np.ndarray:
        """(M, M) the root of minus the change of the covariance of two modes
        with the dynamical matrix between them."""
        # the covariance is a function of the dynamical matrix, whose derivative
        # in the modes is the difference quotient of the function
        values, squares = self.values, self.spread**2
        gap = values[:, None] - values
        total = values[:, None] + values
        same = np.abs(gap) < _EQUAL * total
        rise = squares - squares[:, None]
        middle = 0.5 * total[same]
        quotient = rise / np.where(same, 1.0, gap)
        kt = units.BOLTZMANN * self.temperature
        if self.quantum:
            quanta = _HBAR * np.sqrt(middle / units.AMU_A2_PER_PS2_TO_EV)
            slope = 0.25 * quanta / middle**2
            if kt > 0:
                x = np.minimum(quanta / (2 * kt), 300.0)  # beyond, zero
                slope = slope * (1 / np.tanh(x) + x / np.sinh(x) ** 2)
        else:
            slope = kt / middle**2
        quotient[same] = slope
        return np.sqrt(quotient)

    def constants(self) -> np.ndarray:
        """(3N, 3N) the force constants in eV/Å² of these eigenvalues."""
        return ((self.vectors * self.values) @ self.vectors.T) * np.outer(
            self.root, self.root
        )

    def least_change(self, constants: np.ndarray) -> float:
        """The lowest change that force constants (3N, 3N) added to these make
        along any displacement, relative to these."""
        change = constants / np.outer(self.root, self.root)
        change = self.vectors.T @ change @ self.vectors
        size = np.sqrt(self.values)
        return float(np.linalg.eigvalsh(change / np.outer(size, size))[0])

    def draw(self, generator: np.random.Generator, pairs: int) -> np.ndarray:
        """(2 pairs, N, 3) displacements in Å, each followed by its opposite."""
        # by the symmetric root of the covariance, which does not depend on how
        # modes of one frequency are chosen
        numbers = generator.normal(size=(pairs, len(self.root)))
        moves = ((numbers @ self.vectors) * self.spread) @ self.vectors.T / self.root
        both = np.stack([moves, -moves], axis=1)
        return both.reshape(2 * pairs, -1, 3)

    def log_density(self, moves: np.ndarray) -> np.ndarray:
        """(F,) the logarithm of the density at displacements (F, N, 3), but for
        a constant that is the same for every Gaussian of these atoms."""
        parts = (moves.reshape(len(moves), -1) * self.root) @ self.vectors
        parts /= self.spread
        return -0.5 * (parts**2).sum(axis=1) - np.log(self.spread).sum()

    def free_energy(self) -> float:
        """The free energy in eV of the modes."""
        return float(
            _harmonic_free_energy(
                self.frequencies, self.temperature, self.quantum
            ).sum()
        )
