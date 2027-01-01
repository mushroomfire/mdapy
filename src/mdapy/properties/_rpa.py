# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The result of the total energy with exact exchange and the correlation of the
random-phase approximation."""

from dataclasses import dataclass

import numpy as np

from mdapy.core.result import Result


@dataclass(frozen=True)
class RPAEnergy(Result):
    """The energy of a cell with the exact exchange and the correlation energy
    of the random-phase approximation of the bands of its self-consistent
    field.

    Attributes
    ----------
    energy : float64
        The energy in eV: that of the self-consistent field with ``semilocal``
        replaced by ``exchange`` and ``correlation``. With a smearing it is
        extrapolated to zero width, unlike the free energy that ``DFT``
        gives: ``energy + entropy_term / 2`` is the free energy with the
        same two replaced.
    error : float64
        The uncertainty in eV of ``correlation`` from the cutoff of the
        response, by how much the limit changes when it is taken from the upper
        half of ``cutoffs``. It holds nothing of the mesh or of ``encut``.
    exchange : float64
        The exact exchange energy of the valence electrons in eV.
    correlation : float64
        Their correlation energy in eV, without a cutoff of the response; of a
        metal with the part of the zero wave vector of both.
    semilocal : float64
        The exchange-correlation energy of the density of the valence electrons
        in eV, by the functional of the self-consistent field.
    entropy_term : float64
        -TS of the occupations of the self-consistent field in eV, zero or
        below, and zero of an insulator with ``smearing="fixed"``.
    cutoffs : numpy.ndarray
        (C,) float64 cutoffs of the response in eV, from the largest.
    correlations : numpy.ndarray
        (C,) float64 the correlation energy in eV with each of ``cutoffs``.
    frequencies : numpy.ndarray
        (F,) float64 the imaginary frequencies in eV.
    dielectric : numpy.ndarray
        (F, 3, 3) float64 the dielectric tensor at each of ``frequencies``, of
        the transitions between the bands, with local fields.
    plasma_frequency : numpy.ndarray
        (3, 3) float64 the squared plasma frequency of the free carriers in
        eV², zero of an insulator.
    mesh : numpy.ndarray
        (3,) int32 wave vectors along each reciprocal lattice vector.
    exchange_mesh : numpy.ndarray
        (3,) int32 those of the exchange.
    bands : int32
        Number of bands: as many as plane waves.
    """

    energy: float
    error: float
    exchange: float
    correlation: float
    semilocal: float
    entropy_term: float
    cutoffs: np.ndarray
    correlations: np.ndarray
    frequencies: np.ndarray
    dielectric: np.ndarray
    plasma_frequency: np.ndarray
    mesh: np.ndarray
    exchange_mesh: np.ndarray
    bands: int
