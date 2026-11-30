# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The projections of the bands on the pseudo-orbitals of the atoms, made
orthonormal as Löwdin did, as Quantum ESPRESSO's projwfc.x makes them: P =
O^-1/2 <phi|S|psi> with O = <phi|S|phi>, S the overlap of ultrasoft and PAW
pseudopotentials (1 for norm-conserving ones). The pseudo-orbitals and the
projectors at k + G are built as the GPU builds them, from the same tables:
(-i)^l f(|k + G|) Y_lm(k + G) exp(-i (k + G) . tau). NumPy, on the
processor, from the bands the GPU kept."""

import math

import numpy as np

from mdapy.calculators._dft import angular, radial


def labels(kinds, pseudos) -> list[tuple[int, int, int, int]]:
    """(atom, pseudo-orbital of its species, l, m) of each projected function,
    m from -l to l, in the order of the projections."""
    out = []
    for atom, s in enumerate(kinds):
        for orbital, o in enumerate(pseudos[s].orbitals):
            out.extend(
                (atom, orbital, o.angular, m) for m in range(-o.angular, o.angular + 1)
            )
    return out


def _functions(table: np.ndarray, ells, q: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """(F, n): of each radial function of angular momentum l its 2l + 1 real
    harmonics, (-i)^l table(|q|) Y_lm(q) phase."""
    if not len(ells):
        return np.zeros((0, len(q)), dtype=complex)
    values = radial.interpolate(table, np.linalg.norm(q, axis=1))
    harmonics = angular.real_harmonics(max(ells), q)
    rows = [
        (-1j) ** l * values[p] * harmonics[angular.index(l, m)] * phase
        for p, l in enumerate(ells)  # noqa: E741
        for m in range(-l, l + 1)
    ]
    return np.array(rows)


def weights(
    psi: np.ndarray,
    miller: np.ndarray,
    kpoint: np.ndarray,
    cell: np.ndarray,
    fractions: np.ndarray,
    kinds,
    pseudos,
) -> tuple[np.ndarray, np.ndarray]:
    """The squared projections of the bands of a k-point.

    Parameters
    ----------
    psi : numpy.ndarray
        (B, n) complex128 coefficients of the bands on the plane waves.
    miller : numpy.ndarray
        (n, 3) int32 Miller indices of the plane waves.
    kpoint : numpy.ndarray
        (3,) float64 k-point in units of the reciprocal lattice vectors.
    cell : numpy.ndarray
        (3, 3) float64 rows of the cell in bohr.
    fractions : numpy.ndarray
        (N, 3) float64 positions of the atoms in fractions of the cell.
    kinds : sequence of int32
        Species of each atom.
    pseudos : sequence of Pseudopotential
        Of each species.

    Returns
    -------
    tuple of numpy.ndarray
        (B, F) float64 |<phi~_f|S|psi_b>|^2 of each band on each function of
        ``labels``, and (B,) float64 their sum over the functions, less than
        1 by the spilling of each band.
    """
    cell = np.asarray(cell, dtype=float)
    volume = abs(np.linalg.det(cell))
    reciprocal = 2 * math.pi * np.linalg.inv(cell).T
    shifted = np.asarray(miller, dtype=float) + np.asarray(kpoint, dtype=float)
    q = shifted @ reciprocal
    qmax = float(np.linalg.norm(q, axis=1).max()) + 1.0
    phi, beta, blocks = [], [], []
    for atom, s in enumerate(kinds):
        pp = pseudos[s]
        phase = np.exp(
            -2j * math.pi * (shifted @ np.asarray(fractions[atom], dtype=float))
        )
        phi.append(_functions(radial.orbital_table(pp, qmax, volume),
                              [o.angular for o in pp.orbitals], q, phase))  # fmt: skip
        if pp.q is not None:
            ells = [p.angular for p in pp.projectors]
            beta.append(
                _functions(radial.projector_table(pp, qmax, volume), ells, q, phase)
            )
            # q_ij between functions of the same l and m
            sizes = [2 * l + 1 for l in ells]  # noqa: E741
            starts = np.concatenate([[0], np.cumsum(sizes)])
            block = np.zeros((starts[-1], starts[-1]))
            for i, li in enumerate(ells):
                for j, lj in enumerate(ells):
                    if li == lj:
                        for m in range(2 * li + 1):
                            block[starts[i] + m, starts[j] + m] = pp.q[i, j]
            blocks.append(block)
    phi = np.vstack(phi)
    psi = np.asarray(psi)
    overlap = np.conj(phi) @ phi.T
    product = np.conj(phi) @ psi.T
    for b, block in zip(beta, blocks):
        left = np.conj(phi) @ b.T
        overlap += left @ block @ (np.conj(b) @ phi.T)
        product += left @ block @ (np.conj(b) @ psi.T)
    values, vectors = np.linalg.eigh(overlap)
    inverse_root = (vectors / np.sqrt(values)) @ np.conj(vectors).T
    squared = np.abs(inverse_root @ product).T ** 2
    return squared, squared.sum(axis=1)
