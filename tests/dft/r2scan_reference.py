# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""r2SCAN and PBE of spin densities in NumPy, from the equations of Furness et
al. (J. Phys. Chem. Lett. 11, 8208, 2020, with its erratum) and of Perdew, Burke
and Ernzerhof (1996), the references of the processor's tests: the energy per
volume and its derivatives by the complex step. Densities of 1e-12 and less
hold no energy, gradients and kinetic energy densities have the floors of the
GPU's kernel."""

import math

import numpy as np

from mdapy.calculators._dft.core_spin import _energy

_ETA, _DP2 = 0.001, 0.361
_CX = (1.0, -0.667, -0.4445555, -0.663086601049, 1.451297044490,
       -0.887998041597, 0.234528941479, -0.023185843322)  # fmt: skip
_CC = (1.0, -0.64, -0.4352, -1.535685604549, 3.061560252175,
       -1.915710236206, 0.516884468372, -0.051848879792)  # fmt: skip


def _interpolation(a, c, c1, c2, d):
    """f(alpha): exp(-c1 a / (1 - a)) below 0, a polynomial to 2.5, -d exp(c2
    / (1 - a)) beyond."""
    x = a.real
    out = np.empty_like(a)
    low, high = x <= 0, x > 2.5
    mid = ~(low | high)
    out[low] = np.exp(-c1 * a[low] / (1 - a[low]))
    out[mid] = np.polyval(c[::-1], a[mid])
    out[high] = -d * np.exp(c2 / (1 - a[high]))
    return out


def _pw92(rs, a, a1, b1, b2, b3, b4):
    """G of Perdew and Wang (1992) and its derivative by rs."""
    x = np.sqrt(rs)
    q = b1 * x + b2 * rs + b3 * rs * x + b4 * rs * rs
    slope = 0.5 * b1 / x + b2 + 1.5 * b3 * x + 2 * b4 * rs
    log = np.log(1 + 1 / (2 * a * q))
    g = -2 * a * (1 + a1 * rs) * log
    dg = -2 * a * a1 * log + 2 * a * (1 + a1 * rs) * slope / (q * (2 * a * q + 1))
    return g, dg


def _exchange(n, s, tau):
    """Of one spin: that of twice its density without spin, halved."""
    n, s, tau = 2 * n, 4 * s, 2 * tau
    p = s / (4 * (3 * math.pi**2) ** (2 / 3) * n ** (8 / 3))
    uniform = 0.3 * (3 * math.pi**2) ** (2 / 3) * n ** (5 / 3)
    weizsaecker = s / (8 * n)
    alpha = (tau - weizsaecker) / (uniform + _ETA * weizsaecker)
    slope = sum(i * c for i, c in enumerate(_CX))  # f'(1) of the polynomial
    c2 = -slope * (1 - 1.174)
    x = ((20 / 27 + _ETA * 5 / 3) * c2 * np.exp(-p * p / _DP2**4) + 10 / 81) * p
    h1 = 1 + 0.065 * x / (0.065 + x)
    f = _interpolation(alpha, _CX, 0.667, 0.8, 1.24)
    g = 1 - np.exp(-4.9479 / np.sqrt(np.sqrt(p + 1e-60)))
    lda = -0.75 * (3 / math.pi) ** (1 / 3) * n ** (4 / 3)
    return 0.5 * lda * (h1 + f * (1.174 - h1)) * g


def _correlation(up, down, s, tau):
    n = up + down
    z = (up - down) / n
    z = np.where(np.abs(z.real) > 1 - 1e-12, np.sign(z.real) * (1 - 1e-12), z)
    rs = (3 / (4 * math.pi * n)) ** (1 / 3)
    p = s / (4 * (3 * math.pi**2) ** (2 / 3) * n ** (8 / 3))

    def mean(power):
        return 0.5 * ((1 + z) ** power + (1 - z) ** power)

    phi3, ds = mean(2 / 3) ** 3, mean(5 / 3)
    uniform = 0.3 * (3 * math.pi**2) ** (2 / 3) * n ** (5 / 3) * ds
    weizsaecker = s / (8 * n)
    alpha = (tau - weizsaecker) / (uniform + _ETA * weizsaecker)
    g0, d0 = _pw92(rs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
    g1, d1 = _pw92(rs, 0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)
    g2, d2 = _pw92(rs, 0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671)
    fz = (2 * mean(4 / 3) - 2) / (2 ** (4 / 3) - 2)
    z4, curvature = z**4, 1.709920934161365617563962776245
    e1 = g0 + z4 * fz * (g1 - g0 + g2 / curvature) - fz * g2 / curvature
    de1 = d0 + z4 * fz * (d1 - d0 + d2 / curvature) - fz * d2 / curvature
    gamma = (1 - math.log(2)) / math.pi**2
    beta = 0.066724550603149220 * (1 + 0.1 * rs) / (1 + 0.1778 * rs)
    w1 = np.expm1(-e1 / (gamma * phi3))
    t2 = (3 * math.pi**2 / 16) ** (2 / 3) * p / (mean(2 / 3) ** 2 * rs)
    y = beta * t2 / (gamma * w1)
    b1, b2, b3 = 0.0285764, 0.0889, 0.125541
    x = np.sqrt(rs)
    bottom = 1 + b2 * x + b3 * rs
    lda0, slope0 = -b1 / bottom, b1 * (0.5 * b2 / x + b3) / bottom**2
    gc = (1 - 2.363 * (2 ** (1 / 3) - 1) * fz) * (1 - z4**3)
    slope = sum(i * c for i, c in enumerate(_CC))
    dy = slope / (27 * gamma * ds * phi3 * w1) * p * np.exp(-p * p / _DP2**4) * (
        20 * rs * (slope0 * gc - de1) - 45 * _ETA * (lda0 * gc - e1)
    )  # fmt: skip
    h1 = gamma * phi3 * np.log(1 + w1 * (1 - (1 + 4 * (y - dy)) ** -0.25))
    chi = 0.12802585262625815
    h0 = b1 * np.log(1 + np.expm1(-lda0 / b1) * (1 - (1 + 4 * chi * p) ** -0.25))
    f = _interpolation(alpha, _CC, 0.64, 1.5, 0.7)
    return n * (e1 + h1 + f * ((lda0 + h0) * gc - e1 - h1))


def energy(name: str, x: list) -> np.ndarray:
    """(n,) of the inputs n_up, n_down, s_uu, s_ud, s_dd, tau_up, tau_down."""
    up, down, uu, ud, dd, tu, td = x
    if name == "pbe":
        return _energy("pbe", up, down, uu, ud, dd)
    out = _correlation(up, down, uu + 2 * ud + dd, tu + td)
    for n, s, t in ((up, uu, tu), (down, dd, td)):  # none of an empty spin
        out = out + np.where(n.real > 1e-12, _exchange(n, s, t), 0.0)
    return out


def xc(name: str, rho, sigma, tau) -> tuple:
    """(f, v, vs, vt), (n,), (n, 2), (n, 3) and (n, 2), of ``"r2scan"`` or
    ``"pbe"`` from rho (n, 2), sigma (n, 3) and tau (n, 2)."""
    rho, sigma, tau = (np.asarray(a, dtype=float) for a in (rho, sigma, tau))
    keep = np.abs(rho).sum(1) >= 1e-12
    base = [np.maximum(np.abs(rho[keep, s]), 1e-12) for s in range(2)]
    uu, dd = (np.maximum(sigma[keep, k], 1e-24) for k in (0, 2))
    ud = np.clip(sigma[keep, 1], -0.5 * (uu + dd), 0.5 * (uu + dd))
    base += [uu, ud, dd] + [np.maximum(tau[keep, s], 1e-10) for s in range(2)]
    f, d = np.zeros(len(rho)), np.zeros((len(rho), 7))
    h = 1e-30
    for i in range(7):
        x = [b.astype(complex) for b in base]
        x[i] = x[i] + 1j * h
        value = energy(name, x)
        d[keep, i] = value.imag / h
    f[keep] = value.real
    return f, d[:, :2], d[:, 2:5], d[:, 5:]
