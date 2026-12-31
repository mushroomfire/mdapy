# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The uniform gas of electrons at a temperature as the kinetic functionals
take it (dft/orbital_free/pointwise.h, gas_at): functions of L = ln t alone, t
= kT / e_F(n), with x = mu / kT and I_a the Fermi integrals int s^a / (1 +
exp(s - x)) ds,

  I_1/2(x) = (2/3) t^(-3/2),
  kappa = f_TF / (C n^(5/3)) = (5/2) t^(5/2) (x I_1/2 - (2/3) I_3/2),
  d kappa / dL = (5/2) (kappa - x t),
  h = 6 I_1/2 I'_-1/2 / I_-1/2^2, 72 times the coefficient of Perrot's gradient
  term: 1 at T = 0 and 3 for T to infinity."""

import functools
import math

import numpy as np

FIRST, STEP, POINTS = -5.0, 0.0025, 6001  # of L, to 10; series beyond both ends
_SOMMERFELD = 60.0  # x from which the integrals are those of the expansion


def _integrals(x: np.ndarray) -> np.ndarray:
    """(6, len(x)): I_1/2, I_3/2 and I_-1/2 with its first three derivatives. By
    the trapezoidal rule in the square root of s, which converges
    exponentially for these even functions, or by Sommerfeld's expansion."""
    out = np.empty((6, len(x)))
    cold = x > _SOMMERFELD
    for start in range(0, int((~cold).sum()), 256):
        rows = np.flatnonzero(~cold)[start : start + 256]
        width = 0.02
        u = (np.arange(600) + 0.5) * width
        f = 1 / (1 + np.exp(np.minimum(u * u - x[rows, None], 700.0)))
        g = f * (1 - f)
        for k, y in enumerate(
            (f * u * u, f * u**4, f, g, g * (1 - 2 * f), g * (1 - 6 * g))
        ):
            out[k, rows] = 2 * width * y.sum(axis=1)
    y = x[cold]
    # 2 (1 - 2^(1 - 2k)) zeta(2k)
    c = (1.0, math.pi**2 / 6, 7 * math.pi**4 / 360, 31 * math.pi**6 / 15120,
         127 * math.pi**8 / 604800, 73 * math.pi**10 / 3421440)  # fmt: skip

    def expansion(power: float, order: int) -> np.ndarray:
        """The derivative of an order of I_power."""
        total = np.zeros(len(y))
        factor, exponent = 1 / (power + 1), power + 1
        for each in c:
            value, e = each * factor, exponent
            for _ in range(order):
                value, e = value * e, e - 1
            total += value * y**e
            factor *= exponent * (exponent - 1)
            exponent -= 2
        return total

    for k, (power, order) in enumerate(
        ((0.5, 0), (1.5, 0), (-0.5, 0), (-0.5, 1), (-0.5, 2), (-0.5, 3))
    ):
        out[k, cold] = expansion(power, order)
    return out


def _levels(t: np.ndarray) -> np.ndarray:
    """x = mu / kT at t, by Newton's method for ln I_1/2."""
    target = np.log(2 / 3 * t**-1.5)
    x = np.where(t < 0.8, 1 / t, target + math.log(2 / math.sqrt(math.pi)))
    for _ in range(100):
        half, _, slope, *_ = _integrals(x)
        change = np.clip((np.log(half) - target) * 2 * half / slope, -3, 3)
        x = x - change
        if np.abs(change / np.maximum(1, np.abs(x))).max() < 1e-14:
            break
    return x


@functools.cache
def table() -> np.ndarray:
    """(POINTS, 8) float64: kappa, its slope by L, mu / e_F, its slope, h, its
    slope and second derivative, and zeros, every STEP of L from FIRST."""
    log = FIRST + STEP * np.arange(POINTS)
    t = np.exp(log)
    x = _levels(t)
    half, three, j0, j1, j2, j3 = _integrals(x)
    kappa = 2.5 * t**2.5 * (x * half - 2 / 3 * three)
    level = x * t
    x_l = -3 * half / j0
    h = 6 * half * j1 / j0**2
    # d ln h / dx and its derivative
    a = j0 / (2 * half) + j2 / j1 - 2 * j1 / j0
    a_x = (j1 / (2 * half) - j0**2 / (4 * half**2) + j3 / j1 - (j2 / j1) ** 2
           - 2 * j2 / j0 + 2 * (j1 / j0) ** 2)  # fmt: skip
    x_lx = -1.5 + 3 * half * j1 / j0**2
    h_l = h * a * x_l
    h_ll = x_l * h * (a * a * x_l + a_x * x_l + a * x_lx)
    out = np.column_stack(
        [kappa, 2.5 * (kappa - level), level, x_l * t + level, h, h_l, h_ll, 0 * h]
    )
    out.flags.writeable = False
    return out


def response(density: float, kt: float) -> float:
    """d mu / dn at a temperature of the uniform gas of a density less that of
    the ground state, hartree bohr^3."""
    if kt <= 0:
        return 0.0
    fermi = 0.5 * (3 * math.pi**2 * density) ** (2 / 3)
    x = _levels(np.array([kt / fermi]))
    half, _, slope, *_ = _integrals(x)[:, 0]
    # n = sqrt(2) / pi^2 kT^(3/2) I_1/2(mu / kT) and I'_1/2 = I_-1/2 / 2
    by_level = math.sqrt(2) / math.pi**2 * math.sqrt(kt) * 0.5 * slope
    return 1 / by_level - 2 / 3 * fermi / density
