# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The electrons above the bands of a hot field, as a free electron gas.

The bands of a field at an electron temperature end where they hold a small
part of a full band. What the states above them add to the free energy is
taken from free electrons in the same volume: the whole gas less the gas of
only its lowest states, as many as there are bands, both of the same number of
electrons. That number is the one for which the cut gas has the chemical
potential of the field above the bottom of its free states. It is not the
number of the electrons of the field, of which some are bound. Hartree and
bohr throughout."""

import math

import numpy as np

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(200)
# the highest bands tell the bottom of the free states, with weights that fall
# smoothly from one of the last to zero this many k_B T below it: over fewer
# the shells of a small cell show, and lower bands are less free
_WINDOW = 4.0


def _level(pairs, volume: float):
    """The energy of free electrons below which a volume has so many states of
    two electrons."""
    return 0.5 * (6 * math.pi**2 * np.asarray(pairs, dtype=float) / volume) ** (2 / 3)


def _gas(mu: float, top: float, volume: float, kt: float) -> tuple[float, float, float]:
    """The electrons, the energy and the grand potential of free electrons in
    states up to the energy top, at a chemical potential."""
    # in k = sqrt(e), smooth at the bottom, in pieces about the Fermi level
    ends = [0.0, *(e for e in mu + kt * np.array([-30, -10, 0, 10, 30]) if 0 < e < top)]
    k = np.sqrt([*ends, top])
    half = 0.5 * np.diff(k)[:, None]
    x = 0.5 * (k[1:] + k[:-1])[:, None] + half * _NODES
    e = x * x
    states = math.sqrt(2.0) * volume / math.pi**2 * 2 * e * half * _WEIGHTS
    z = (e - mu) / kt
    held = states * np.exp(-np.logaddexp(0.0, z))
    potential = -kt * float((states * np.logaddexp(0.0, -z)).sum())
    return float(held.sum()), float((held * e).sum()), potential


def missing(
    electrons: float, volume: float, kt: float, pairs: float
) -> tuple[float, float, float]:
    """What the states of a free electron gas above its lowest add.

    Parameters
    ----------
    electrons : float64
        The electrons of the gas, fewer than two for each of ``pairs``.
    volume : float64
        The volume (bohr³).
    kt : float64
        k_B T (hartree).
    pairs : float64
        The lowest states, each of two electrons.

    Returns
    -------
    tuple of float64
        The free energy (hartree), -T S (hartree) and the pressure
        (hartree/bohr³) of the gas less those of the gas of the lowest states
        alone: the last two its derivatives at fixed electrons and pairs.
    """
    if not 0 < electrons < 2 * pairs:
        raise ValueError("the electrons of the gas must fit in its lowest states")
    cut = float(_level(pairs, volume))
    parts = []
    for whole in (True, False):
        low, high = -kt, float(_level(0.5 * electrons, volume)) + kt
        top = lambda mu: max(mu, 0.0) + 60 * kt if whole else cut  # noqa: E731
        while _gas(low, top(low), volume, kt)[0] > electrons:
            low -= 2 * (high - low)
        while _gas(high, top(high), volume, kt)[0] < electrons:
            high += 2 * (high - low)
        for _ in range(70):  # to the last bits
            mu = 0.5 * (low + high)
            if _gas(mu, top(mu), volume, kt)[0] < electrons:
                low = mu
            else:
                high = mu
        mu = 0.5 * (low + high)
        held, energy, potential = _gas(mu, top(mu), volume, kt)
        parts.append((potential + mu * held, energy))
    free = parts[0][0] - parts[1][0]
    energy = parts[0][1] - parts[1][1]
    # every level goes as V^(-2/3)
    return free, free - energy, 2 * energy / (3 * volume)


def electrons(
    eigenvalues, weights, fermi: float, volume: float, kt: float, held: int = 2
) -> float:
    """The electrons of the gas that stands for a field.

    Parameters
    ----------
    eigenvalues : array_like
        (K, B) float64 the bands of each k-point (hartree).
    weights : array_like
        (K,) float64 the weights of the k-points.
    fermi : float64
        The chemical potential (hartree).
    volume, kt : float64
        The volume (bohr³) and k_B T (hartree).
    held : int32, optional
        The electrons that two free electrons of either spin take as bands:
        2 where a band stands for both, 1 where each is a band of its own, as of
        spinors. Default 2.

    Returns
    -------
    float64
        The electrons for which the free gas, cut to as many states as there
        are bands, has this chemical potential above the bottom of the free
        states: the weighted mean distance of the highest bands from the
        levels of free electrons of the same rank.
    """
    levels = np.sort(np.asarray(eigenvalues, dtype=float), axis=-1)
    share = np.asarray(weights, dtype=float) / np.sum(weights)
    bands = levels.shape[-1]
    ranks = np.arange(bands) // (2 // held) + 0.5
    free = _level(ranks, volume)
    below = np.minimum((levels[:, -1:] - levels) / (_WINDOW * kt), 1.0)
    window = np.cos(0.5 * math.pi * below) ** 2
    window /= window.sum(axis=1, keepdims=True)
    bottom = float(share @ (window * (levels - free)).sum(axis=1))
    return _gas(fermi - bottom, float(_level(bands * held / 2, volume)), volume, kt)[0]


def correction(eigenvalues, weights, fermi, volume: float, kt: float, spinors=False):
    """What the states above the bands of a field add.

    Parameters
    ----------
    eigenvalues : array_like
        (S, K, B) float64 the bands of each spin and k-point (hartree); S is 1
        without spin and of spinors, 2 of collinear spins.
    weights : array_like
        (K,) float64 the weights of the k-points.
    fermi : array_like
        (S,) float64 the chemical potential of each spin (hartree), NaN of
        one without electrons.
    volume, kt : float64
        The volume (bohr³) and k_B T (hartree).
    spinors : bool, optional
        Whether each band is a spinor of one electron. Default False.

    Returns
    -------
    tuple of float64
        The free energy and -T S (hartree), the pressure (hartree/bohr³) and
        the electrons of the gas, summed over the spins.
    """
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    spins, _, bands = eigenvalues.shape
    held = 1 if spinors else 2
    total = np.zeros(4)
    for levels, mu in zip(eigenvalues, np.broadcast_to(fermi, (spins,))):
        if not np.isfinite(mu):
            continue
        # one spin is half of a gas of both
        n = electrons(levels, weights, float(mu), volume, kt, held)
        if n > 0:
            total += [*missing(n, volume, kt, bands * held / 2), n]
    return tuple(float(x) for x in total / spins)
