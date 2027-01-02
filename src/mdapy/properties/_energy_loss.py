# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The result of the energy loss of fast electrons and X-rays at a finite
momentum transfer."""

from dataclasses import dataclass

import numpy as np

from mdapy import units
from mdapy.core.result import Result
from mdapy.properties._optics import _COULOMB


@dataclass(frozen=True)
class EnergyLoss(Result):
    """The response of the valence electrons of a crystal at momentum transfers
    and energies, as electron energy-loss spectroscopy and inelastic X-ray
    scattering measure it.

    Attributes
    ----------
    q : numpy.ndarray
        (Q, 3) float64 momentum transfers in 1/Å, with the factor 2π.
    energies : numpy.ndarray
        (W,) float64 energy losses in eV.
    inverse_epsilon : numpy.ndarray
        (Q, W) complex128 the inverse of the dielectric function at each
        momentum transfer and energy, with local fields.
    f_sum : numpy.ndarray
        (Q,) float64 the electrons of the cell that the sum rule of the loss
        counts at each momentum transfer.
    volume : float64
        The volume of the cell in Å³.
    temperature : float64
        The temperature of the electrons in K, 0 unless the calculator has an
        ``electron_temperature``.
    broadening : float64
        Half width at half maximum of the Lorentzian of each transition in eV.
    mesh : numpy.ndarray
        (3,) int32 wave vectors of the mesh along each reciprocal lattice
        vector.
    """

    q: np.ndarray
    energies: np.ndarray
    inverse_epsilon: np.ndarray
    f_sum: np.ndarray
    volume: float
    temperature: float
    broadening: float
    mesh: np.ndarray

    @property
    def loss(self) -> np.ndarray:
        """(Q, W) float64 the energy-loss function, -Im 1/ε."""
        return -self.inverse_epsilon.imag

    @property
    def plasmon_energies(self) -> np.ndarray:
        """(Q,) float64 the energy of the highest peak of the loss at each
        momentum transfer in eV, by a parabola through its three points; NaN
        where the loss is highest at the first or the last of ``energies``, so
        that they do not hold the peak."""
        out = np.full(len(self.q), np.nan)
        for i, values in enumerate(self.loss):
            top = int(np.argmax(values))
            if 0 < top < len(values) - 1:
                at = slice(top - 1, top + 2)
                x = self.energies[at] - self.energies[top]
                a, b, _ = np.polyfit(x, values[at], 2)
                out[i] = self.energies[top] - 0.5 * b / a
        return out

    @property
    def structure_factor(self) -> np.ndarray:
        """(Q, W) float64 the dynamic structure factor of the electrons of the
        cell in 1/eV, at ``temperature``."""
        square = np.square(self.q).sum(axis=1)
        factor = np.ones(len(self.energies))
        if self.temperature > 0:
            x = self.energies / (units.BOLTZMANN * self.temperature)
            factor = -1.0 / np.expm1(-x)
        scale = self.volume * square / (4 * np.pi**2 * _COULOMB)
        return scale[:, None] * self.loss * factor
