# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The kernel of the kinetic functional of Wang, Govind and Carter as
dft/orbital_free/pointwise.h takes it (CarterTable), over the constant C of
Thomas and Fermi. In t = ln eta, eta = q / 2 kF, it solves

  w'' - (10 - gamma) w' + 20 w = 20 G,   G = 1 / F - 3 eta^2 - 1,

F the Lindhard function. The solutions of the equation without G grow with eta,
so one is bounded, with A = (10 - gamma) / 2 and W^2 = 20 - A^2:

  w(t) = (20 / W) int_t^inf exp(-A (s - t)) sin(W (s - t)) G(s) ds."""

import functools
import math

import numpy as np

GAMMA = 2.7
FIRST, STEP = -9.0, 0.005  # of t; one point is eta = 1, where G'' has no bound
POINTS = 1941  # to t = 0.7; the series in 1 / eta^2 beyond
SERIES = 24  # its terms, kCarterSeries
_DECAY = (10 - GAMMA) / 2
_WAVE = math.sqrt(20 - _DECAY**2)


def lindhard(eta: np.ndarray) -> np.ndarray:
    """G of eta below 3: by its series below 0.5, else in closed form."""
    e2 = eta * eta
    rest = np.zeros_like(eta)
    for k in range(27, 0, -1):
        rest = (rest + 1 / ((2 * k - 1) * (2 * k + 1))) * e2
    off = np.abs(1 - eta)
    log = np.log((1 + eta) / np.where(off > 0, off, 1.0))
    f = np.where(eta < 0.5, 1 - rest, 0.5 + (1 - e2) / (4 * eta) * log)
    small = rest / (1 - rest) - 3 * e2
    return np.where(eta < 0.5, small, 1 / f - 3 * e2 - 1)


def series(terms: int) -> tuple[np.ndarray, np.ndarray]:
    """The coefficients of G and of w in powers of 1 / eta^2."""
    c = 1 / (4 * (np.arange(terms) + 2.0) ** 2 - 1)
    q = np.concatenate([[1.0], 3 * c[:-1]])
    inverse = np.zeros(terms)
    inverse[0] = 1
    for k in range(1, terms):
        inverse[k] = -(q[1 : k + 1] * inverse[k - 1 :: -1][:k]).sum()
    g = -9 * np.convolve(c, inverse)[:terms]
    g[0] -= 1
    k = np.arange(terms)
    return g, 20 * g / (4 * k * k + 2 * k * (10 - GAMMA) + 20)


@functools.cache
def table() -> np.ndarray:
    """(3 POINTS + SERIES,) float64: w, its slope and its second derivative by
    t at each point, every STEP from FIRST, then the coefficients of the series."""
    t = FIRST + STEP * np.arange(POINTS)
    t[round(-FIRST / STEP)] = 0.0
    x, weight = np.polynomial.legendre.leggauss(20)
    zeta = _DECAY - 1j * _WAVE
    _, w = series(60)
    k = np.arange(len(w))
    y = np.exp(-2.0 * k * t[-1])
    last, slope = (w * y).sum(), (-2 * k * w * y).sum()
    # the integral with exp(-zeta (s - t)), of which w and w' are parts
    whole = complex(last * _DECAY - slope, last * _WAVE) / 20
    out = np.empty(POINTS, complex)
    out[-1] = whole
    for i in range(POINTS - 2, -1, -1):
        a, b = t[i], t[i + 1]
        cuts = np.array([a, b])
        if a == 0.0 or b == 0.0:  # ever shorter towards the logarithm at eta = 1
            cuts = np.concatenate([[0.0], 2.0 ** np.arange(-30, 1)]) * STEP
            cuts = cuts if a == 0.0 else -cuts[::-1]
        half = 0.5 * np.diff(cuts)[:, None]
        s = 0.5 * (cuts[1:] + cuts[:-1])[:, None] + half * x
        piece = (half * weight * np.exp(-zeta * (s - a)) * lindhard(np.exp(s))).sum()
        whole = piece + np.exp(-zeta * (b - a)) * whole
        out[i] = whole
    value = 20 / _WAVE * out.imag
    slope = 20 / _WAVE * (zeta * out).imag
    second = 20 * (lindhard(np.exp(t)) - value) + (10 - GAMMA) * slope
    rows = np.column_stack([value, slope, second]).ravel()
    result = np.concatenate([rows, series(SERIES)[1]])
    result.flags.writeable = False
    return result
