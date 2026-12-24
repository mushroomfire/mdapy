# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The electric polarization of an insulator from the Berry phase of its bands
(King-Smith and Vanderbilt, Phys. Rev. B 47, 1651 (1993)), with ultrasoft
pseudopotentials as Vanderbilt and King-Smith, arXiv:cond-mat/9801177 (1998),
whose two terms are the first two orders of Q_ij(b) in b: a reference for the
Born effective charges that takes nothing of the response. The bands of a
string of k-points at a converged density, one string for each k-point of a
mesh across it, and their overlaps with the charges Q_ij(b) of the atoms."""

import math

import numpy as np

from mdapy.calculators._dft import angular, augmentation, radial

from dft import at_density


def charges(pp, b):
    """(w, w) int Q_ij(r) exp(-i b.r) dr of an atom at the origin."""
    data = augmentation.terms(pp, float(np.linalg.norm(b)) + 0.1, 1.0)
    w, start = data["functions"], data["pair_start"]
    b = b[None]
    y = angular.real_harmonics(data["lmax"], b)[:, 0]
    values = radial.interpolate(data["tables"], np.linalg.norm(b, axis=1))[:, 0]
    out = np.zeros((w, w), dtype=complex)
    for pair, (i, j) in enumerate(augmentation.pairs(pp)):
        total = sum(
            (-1j) ** data["term_l"][t] * data["term_coef"][t]
            * values[data["term_table"][t]] * y[data["term_lm"][t]]
            for t in range(start[pair], start[pair + 1])
        )  # fmt: skip
        out[i, j] = out[j, i] = total
    return out


def _onto(miller, other):
    """For each row of miller its place in other, and whether it is there."""
    key = [(m + 512) @ np.array([1 << 20, 1 << 10, 1]) for m in (miller, other)]
    order = np.argsort(key[1])
    at = np.minimum(np.searchsorted(key[1][order], key[0]), len(order) - 1)
    return order[at], key[1][order][at] == key[0]


def string_products(run, axis, across, count):
    """For each spin the products over the string of det <u_k|S|u_k+b>, of the
    whole string and of every second k-point: (spins, 2) complex numbers whose
    phases are 2 pi times the sum of the centres of the bands along the
    lattice vector axis, in fractions. run: a dict of cell, positions, kinds,
    pseudos, cutoff, functional, occupied (each spin) and the result r of
    scf.run; across, the k-point of the string at its start, count even."""
    r, pps, cell = run["r"], run["pseudos"], run["cell"]
    density = np.asarray(r["density"])
    out = []
    for spin, bands in enumerate(run["occupied"]):
        h = at_density.hamiltonian(cell, run["positions"], run["kinds"], pps, density, tuple(r["grid"]), run["cutoff"],
                             r["density_cutoff"], run["functional"], spin=spin, smooth_grid=r["smooth_grid"],
                             becsum=r.get("becsum"))  # fmt: skip
        points = []
        for j in range(count):
            k = np.array(across, dtype=float)
            k[axis] += j / count
            _, (psi,) = at_density.snapshots(h, [k], bands + 2, tolerance=1e-10, seed=j)
            miller = np.asarray(h.miller).copy()
            points.append(
                (miller, psi[:bands], psi[:bands].conj() @ np.asarray(h.beta).T)
            )
        shift = np.zeros(3, dtype=int)
        shift[axis] = 1
        miller, psi, left = points[0]
        points.append((miller - shift, psi, left))  # u_k+G0(G) = u_k(G + G0)
        both = []
        for every in (1, 2):
            fraction = every / count
            b = fraction * 2 * math.pi * np.linalg.inv(cell)[:, axis]
            blocks = [charges(pp, b) if pp.ultrasoft else None for pp in pps]
            product = 1.0
            for first in range(0, count, every):
                (m0, u0, p0), (m1, u1, p1) = points[first], points[first + every]
                at, there = _onto(m0, m1)
                overlap = u0[:, there].conj() @ u1[:, at[there]].T
                start = 0
                for kind, x in zip(run["kinds"], run["positions"]):
                    width = len(augmentation.functions(pps[kind]))
                    if blocks[kind] is not None:
                        phase = np.exp(-2j * math.pi * fraction * x[axis])
                        part = slice(start, start + width)
                        overlap += (
                            phase * p0[:, part] @ blocks[kind] @ p1[:, part].conj().T
                        )
                    start += width
                product *= np.linalg.det(overlap)
            both.append(product / abs(product))
        out.append(both)
    return np.array(out)


def charge(ahead, behind, atom, direction, step, axis, across, weights, count):
    """The Born effective charge of atom displaced along a Cartesian direction,
    by the change of the polarization along the reciprocal vector axis, sum_a
    (b_a / |b|) Z*_{a, direction}: runs as string_products with the atom at
    +step and -step bohr; the error of the string, of the square of its step,
    extrapolated from both. The charge and its change by that extrapolation."""
    column = np.linalg.inv(ahead["cell"])[:, axis]
    spins = len(ahead["occupied"])
    f = 2.0 if spins == 1 else 1.0
    centres = np.zeros(2)
    for k, w in zip(across, weights):
        ratio = string_products(ahead, axis, k, count) * string_products(behind, axis, k, count).conj()  # fmt: skip
        centres += w * f * -np.angle(ratio).sum(axis=0) / (2 * math.pi)
    valence = ahead["pseudos"][ahead["kinds"][atom]].valence
    ions = valence * column[direction] * 2 * step
    fine, coarse = (ions - centres) / (2 * step * np.linalg.norm(column))
    return fine + (fine - coarse) / 3, (fine - coarse) / 3
