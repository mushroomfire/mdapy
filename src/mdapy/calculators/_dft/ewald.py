# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The electrostatic energy of the ions, point charges in a uniform background
that makes the cell neutral, by the Ewald sum, in hartree atomic units:

  E = 1/2 sum_ij sum'_R z_i z_j erfc(sqrt(eta) |t_ij + R|) / |t_ij + R|
      + (2 pi / Omega) sum_{G != 0} exp(-G^2 / 4 eta) / G^2 |S(G)|^2
      - sqrt(eta / pi) sum_i z_i^2 - pi (sum_i z_i)^2 / (2 Omega eta),

S(G) = sum_i z_i exp(i G.t_i). It does not depend on eta once both sums are
converged, which the cutoffs here make so to 1e-12 of the terms."""

import itertools
import math

import numpy as np


def ewald(cell: np.ndarray, positions: np.ndarray, charges: np.ndarray, forces=False,
          strain=False):  # fmt: skip
    """The Ewald energy in hartree of the charges at the positions (bohr) in the
    cell of rows (bohr); with forces also the forces on them (N, 3) in hartree
    / bohr, and with strain also dE/d epsilon (3, 3) of a homogeneous strain in
    hartree."""
    cell = np.asarray(cell, dtype=float)
    x = np.asarray(positions, dtype=float)
    z = np.asarray(charges, dtype=float)
    volume = abs(np.linalg.det(cell))
    recip = 2 * math.pi * np.linalg.inv(cell).T
    # the split: the real-space sum to erfc(sqrt(eta) r) < 1e-16 and the
    # reciprocal one to exp(-G^2 / 4 eta) < 1e-16, eta from the cell's size
    eta = (math.sqrt(math.pi) / volume ** (1 / 3)) ** 2
    rmax = 8.5 / math.sqrt(eta)
    gmax = 2 * math.sqrt(eta) * 6.1
    total = 0.0
    force = np.zeros_like(x)
    derivative = np.zeros((3, 3))
    # reciprocal space: F_i = (4 pi / Omega) z_i sum_G w(G) G Im[exp(iG.x_i) conj(S)]
    span = [
        int(math.ceil(gmax * np.linalg.norm(cell[i]) / (2 * math.pi))) for i in range(3)
    ]
    m = np.array(list(itertools.product(*(range(-s, s + 1) for s in span))))
    g = m @ recip
    g2 = (g * g).sum(axis=1)
    keep = (g2 > 1e-12) & (g2 <= gmax * gmax)
    g, g2 = g[keep], g2[keep]
    w = np.exp(-g2 / (4 * eta)) / g2
    phase = np.exp(1j * (x @ g.T))  # (atoms, G)
    s = (z[:, None] * phase).sum(axis=0)
    reciprocal = 2 * math.pi / volume * float((w * np.abs(s) ** 2).sum())
    total += reciprocal
    force += 4 * math.pi / volume * z[:, None] * ((w * (phase * s.conj()).imag) @ g)
    # -delta E_G + (4 pi / Omega) sum |S|^2 w (1/(4 eta) + 1/G^2) G_a G_b
    derivative -= reciprocal * np.eye(3)
    scale = np.abs(s) ** 2 * w * (1 / (4 * eta) + 1 / g2)
    derivative += 4 * math.pi / volume * (g.T * scale) @ g
    # real space: F_i = z_i sum_j z_j [erfc/r^2 + 2 sqrt(eta/pi) exp(-eta r^2)/r] d/r
    span = [
        int(math.ceil(rmax * np.linalg.norm(recip[i]) / (2 * math.pi))) + 1
        for i in range(3)
    ]
    images = np.array(list(itertools.product(*(range(-s, s + 1) for s in span)))) @ cell
    root = math.sqrt(eta)
    for i in range(len(z)):
        d = x[i] - x[None, :, :] + images[:, None, :]  # (images, atoms, 3)
        r = np.linalg.norm(d, axis=-1)
        keep = (r > 1e-10) & (r < rmax)
        rk = r[keep]
        erfc = np.vectorize(math.erfc)(root * rk)
        zz = np.broadcast_to(z[None, :], r.shape)[keep]
        total += 0.5 * z[i] * float((zz * erfc / rk).sum())
        radial = zz * (
            erfc / rk**2 + 2 * root / math.sqrt(math.pi) * np.exp(-eta * rk * rk) / rk
        )
        force[i] += z[i] * ((radial / rk)[:, None] * d[keep]).sum(axis=0)
        # 1/2 sum z_i z_j phi'(r) d_a d_b / r, phi' = -radial / zz
        dk = d[keep]
        derivative -= 0.5 * z[i] * (dk.T * (radial / rk)) @ dk
    total -= math.sqrt(eta / math.pi) * float((z * z).sum())
    background = math.pi * float(z.sum()) ** 2 / (2 * volume * eta)
    total -= background
    derivative += background * np.eye(3)
    out = (total,) + ((force,) if forces else ()) + ((derivative,) if strain else ())
    return out if len(out) > 1 else total


def field_gradients(
    cell: np.ndarray, positions: np.ndarray, charges: np.ndarray
) -> np.ndarray:
    """(N, 3, 3) the second derivatives in hartree / (e bohr^2) of the
    potential at each of the charges at the positions (bohr) in the cell of rows
    (bohr), of all the others and of its own images in the uniform background,
    less a third of the trace: the sum of Z_J (3 R_a R_b - delta_ab R^2) / R^5."""
    cell = np.asarray(cell, dtype=float)
    x = np.asarray(positions, dtype=float)
    z = np.asarray(charges, dtype=float)
    n, volume = len(z), abs(np.linalg.det(cell))
    recip = 2 * math.pi * np.linalg.inv(cell).T
    # the split grows with the number of charges, for two sums of the same length
    root = math.sqrt(math.pi) * (n / volume**2) ** (1 / 6)
    eta = root * root
    rmax, gmax = 6.1 / root, 2 * root * 6.1
    # reciprocal space: -(4 pi / Omega) sum_G G_a G_b exp(-G^2 / 4 eta) / G^2
    # Re[exp(iG.x_i) conj(S)], one of each pair of G and -G counted twice
    span = [
        int(math.ceil(gmax * np.linalg.norm(cell[i]) / (2 * math.pi))) for i in range(3)
    ]
    m = np.array(list(itertools.product(*(range(-s, s + 1) for s in span))))
    m = m[len(m) // 2 + 1 :]  # m and -m lie opposite about the middle, 0
    g = m @ recip
    g2 = (g * g).sum(axis=1)
    keep = g2 <= gmax * gmax
    g, g2 = g[keep], g2[keep]
    out = np.zeros((n, 3, 3))
    for block in np.array_split(np.arange(len(g)), 1 + len(g) * n // 4_000_000):
        k, k2 = g[block], g2[block]
        phase = np.exp(1j * (x @ k.T))  # (atoms, G)
        weight = (phase * (z @ phase).conj()).real * np.exp(-k2 / (4 * eta)) / k2
        products = (k[:, :, None] * k[:, None, :]).reshape(-1, 9)
        out -= 8 * math.pi / volume * (weight @ products).reshape(n, 3, 3)
    # real space: the second derivatives of erfc(root r) / r, without the part
    # that is a multiple of delta_ab
    span = [
        int(math.ceil(rmax * np.linalg.norm(recip[i]) / (2 * math.pi))) + 1
        for i in range(3)
    ]
    images = np.array(list(itertools.product(*(range(-s, s + 1) for s in span)))) @ cell
    for i in range(n):
        d = x - x[i]
        d -= np.round(d @ np.linalg.inv(cell)) @ cell
        for part in range(0, n, 64):  # 64 charges with their images at a time
            dk = (d[part : part + 64, None] + images).reshape(-1, 3)
            zk = np.repeat(z[part : part + 64], len(images))
            r2 = (dk * dk).sum(axis=1)
            keep = (r2 > 1e-20) & (r2 < rmax * rmax)
            dk, zk, rk = dk[keep], zk[keep], np.sqrt(r2[keep])
            erfc = np.vectorize(math.erfc, otypes=[float])(root * rk)
            gauss = 2 * root / math.sqrt(math.pi) * np.exp(-eta * rk * rk)
            along = 3 * erfc / rk**3 + gauss * (3 / rk**2 + 2 * eta)
            out[i] += (dk.T * (zk * along / rk**2)) @ dk
    out = (out + np.swapaxes(out, 1, 2)) / 2
    return out - np.trace(out, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3


def dynamical(
    cell: np.ndarray, positions: np.ndarray, charges: np.ndarray, q: np.ndarray
) -> np.ndarray:
    """The dynamical matrix of the Ewald energy at the wave vector q (fractions
    of the reciprocal vectors), (3 N, 3 N) complex in hartree / bohr^2, rows
    and columns 3 I + a: the second derivative of the energy per cell by
    conj(u_Ia) and u_Jb, atom J of the cell at R moving by u_Jb exp(iq.R); the
    charges at the positions (bohr) in the cell of rows (bohr). At q = 0
    without the term of G = 0, the field of the uniform displacement of the
    charges, which the electrons cancel."""
    cell = np.asarray(cell, dtype=float)
    x = np.asarray(positions, dtype=float)
    z = np.asarray(charges, dtype=float)
    n = len(z)
    volume = abs(np.linalg.det(cell))
    recip = 2 * math.pi * np.linalg.inv(cell).T
    wave = np.asarray(q, dtype=float) @ recip
    eta = (math.sqrt(math.pi) / volume ** (1 / 3)) ** 2
    rmax = 8.5 / math.sqrt(eta)
    gmax = 2 * math.sqrt(eta) * 6.1 + float(np.linalg.norm(wave))
    # reciprocal space: (4 pi / Omega) z_I z_J sum_G K(q+G) exp(i (q+G).(x_I -
    # x_J)), K_ab(k) = k_a k_b exp(-k^2 / 4 eta) / k^2, less on each atom the
    # same at q = 0 summed over the others
    span = [
        int(math.ceil(gmax * np.linalg.norm(cell[i]) / (2 * math.pi))) + 1
        for i in range(3)
    ]
    m = np.array(list(itertools.product(*(range(-s, s + 1) for s in span))))

    def kernel(k):
        k2 = (k * k).sum(axis=1)
        keep = (k2 > 1e-12) & (k2 <= gmax * gmax)
        k, k2 = k[keep], k2[keep]
        return k, np.exp(-k2 / (4 * eta)) / k2

    out = np.zeros((n, 3, n, 3), dtype=complex)
    k, w = kernel(m @ recip + wave)
    phase = np.exp(1j * (x @ k.T))  # (atoms, G)
    out += (
        4 * math.pi / volume
        * np.einsum("i,j,g,ig,jg,ga,gb->iajb", z, z, w, phase, phase.conj(), k, k)
    )  # fmt: skip
    k, w = kernel(m @ recip)
    phase = np.exp(1j * (x @ k.T))
    total = (z[:, None] * phase).sum(axis=0)
    site = (
        4 * math.pi / volume
        * np.einsum("i,g,ig,g,ga,gb->iab", z, w, phase, total.conj(), k, k).real
    )  # fmt: skip
    # real space: the second derivatives H of erfc(sqrt(eta) r) / r between
    # the atoms, -z_I z_J sum_R H(x_I - x_J - R) exp(iq.R), and on each atom
    # their sum over the others
    span = [
        int(math.ceil(rmax * np.linalg.norm(recip[i]) / (2 * math.pi))) + 1
        for i in range(3)
    ]
    shifts = np.array(list(itertools.product(*(range(-s, s + 1) for s in span))))
    images = shifts @ cell
    turns = np.exp(1j * (images @ wave))
    root = math.sqrt(eta)
    for i in range(n):
        for j in range(n):
            d = x[i] - x[j] - images
            r = np.linalg.norm(d, axis=1)
            keep = (r > 1e-10) & (r < rmax)
            dk, rk = d[keep], r[keep]
            erfc = np.vectorize(math.erfc)(root * rk)
            gauss = 2 * root / math.sqrt(math.pi) * np.exp(-eta * rk * rk)
            along = 3 * erfc / rk**3 + gauss * (3 / rk**2 + 2 * eta)
            same = erfc / rk**3 + gauss / rk**2
            h = (
                np.einsum("r,ra,rb->rab", along / rk**2, dk, dk)
                - same[:, None, None] * np.eye(3)
            )  # fmt: skip
            out[i, :, j, :] -= z[i] * z[j] * np.einsum("r,rab->ab", turns[keep], h)
            site[i] -= z[i] * z[j] * h.sum(axis=0)
    for i in range(n):
        out[i, :, i, :] -= site[i]
    return out.reshape(3 * n, 3 * n)
