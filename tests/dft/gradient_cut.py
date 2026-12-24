# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What pw.x leaves out of the energy of PBE where the density or its gradient
is small, in NumPy, for the tests that compare energies with it."""

import numpy as np

from mdapy.calculators._dft import scf

from dft import gpu


def left_out(r, cell, positions, kinds, pseudos, density_cutoff):
    """The gradient terms of PBE, hartree, that pw.x leaves out, from the
    density of the field r and the core charges: where the size of the density
    is not above 1e-6 bohr^-3, or the square of its gradient not above 1e-10
    without spin and 1e-12 with it. Without spin the terms of the exchange and
    the correlation, PBE's H on the gas of Perdew and Wang (1992); with spin
    those of the correlation (pw.x cuts the exchange of a spin far lower).
    Odd in the density, as MDAPY's functional, which has no such cut."""
    _dft = gpu.module()
    n = np.asarray(r["density"], dtype=np.float64)
    grid = list(n.shape[-3:])
    n = n.reshape(-1, *grid)
    spin = len(n) == 2
    if not spin:
        n = np.concatenate([n, n]) / 2
    miller = np.ascontiguousarray(
        _dft.sphere(cell, [0.0, 0.0, 0.0], density_cutoff, grid)[0], dtype=np.int32
    )
    core = np.ascontiguousarray(scf.form_factors(cell, pseudos, miller)[1])
    core = _dft.structure_sum(
        miller,
        np.ascontiguousarray(positions),
        np.array(kinds, dtype=np.int32),
        np.ones(len(kinds)),
        core,
    )
    n = n + 0.5 * np.asarray(scf.on_grid(core, miller, grid)).real
    whole = n.sum(axis=0)
    waves = np.fft.fftn(whole)
    m = np.meshgrid(*(np.fft.fftfreq(k, 1 / k) for k in grid), indexing="ij")
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    squared = sum(
        np.fft.ifftn(1j * sum(m[a] * reciprocal[a, k] for a in range(3)) * waves).real
        ** 2
        for k in range(3)
    )
    cut = (np.abs(whole) <= 1e-6) | (squared <= (1e-12 if spin else 1e-10))
    total, squared = whole[cut], squared[cut]
    size, edge = np.abs(total), 1.0 - 1e-6
    zeta = np.clip((n[0][cut] - n[1][cut]) / total, -edge, edge)
    rs = np.cbrt(3.0 / (4.0 * np.pi * size))

    def gas(a, a1, b1, b2, b3, b4):
        q = 2 * a * (b1 * np.sqrt(rs) + b2 * rs + b3 * rs**1.5 + b4 * rs**2)
        return -2 * a * (1 + a1 * rs) * np.log1p(1 / q)

    e0 = gas(0.031091, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
    e1 = gas(0.015545, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)
    stiff = -gas(0.016887, 0.11125, 10.357, 3.6231, 0.88026, 0.49671)
    f = ((1 + zeta) ** (4 / 3) + (1 - zeta) ** (4 / 3) - 2) / (2 ** (4 / 3) - 2)
    ec = e0 + stiff * f / 1.709921 * (1 - zeta**4) + (e1 - e0) * f * zeta**4
    gamma, beta = (1 - np.log(2)) / np.pi**2, 0.06672455060314922
    phi = 0.5 * ((1 + zeta) ** (2 / 3) + (1 - zeta) ** (2 / 3))
    ks2 = 4 * np.cbrt(3 * np.pi**2 * size) / np.pi
    t2 = squared / (4 * phi**2 * ks2 * size**2)
    a = beta / gamma / np.expm1(-ec / (gamma * phi**3))
    ratio = t2 * (1 + a * t2) / (1 + a * t2 + (a * t2) ** 2)
    each = gamma * phi**3 * np.log1p(beta / gamma * ratio)
    if not spin:
        s2 = squared / (4 * np.cbrt(3 * np.pi**2) ** 2 * size ** (8 / 3))
        mu, kappa = beta * np.pi**2 / 3, 0.804
        gain = kappa - kappa / (1 + mu * s2 / kappa)
        each = each - 0.75 * np.cbrt(3 * size / np.pi) * gain
    return (total * each).sum() * abs(np.linalg.det(cell)) / whole.size
