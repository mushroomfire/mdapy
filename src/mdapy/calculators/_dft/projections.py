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
processor, from the bands the GPU kept. Spinors project on each
scalar-relativistic pseudo-orbital with spin up and with spin down, and on the
states |l j m_j> of each orbital of a fully relativistic pseudopotential, as
projwfc.x does."""

import math

import numpy as np

from mdapy.calculators._dft import angular, radial, spin_orbit


def labels(kinds, pseudos, spinors: bool = False) -> list[tuple[int, int, int, int]]:
    """(atom, pseudo-orbital of its species, l, m) of each projected function,
    m from -l to l, in the order of the projections. Of spinors the functions
    of each orbital are counted from 0 instead of m: of a scalar-relativistic
    one its 2l + 1 with spin up, then those with spin down; of a fully
    relativistic one its 2j + 1 states of m_j from -j to j."""
    out = []
    for atom, s in enumerate(kinds):
        for orbital, o in enumerate(pseudos[s].orbitals):
            if not spinors:
                out.extend(
                    (atom, orbital, o.angular, m)
                    for m in range(-o.angular, o.angular + 1)
                )
                continue
            count = (
                2 * (2 * o.angular + 1)
                if o.total_angular is None
                else int(round(2 * o.total_angular)) + 1
            )
            out.extend((atom, orbital, o.angular, i) for i in range(count))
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


def _spinor_functions(scalar: np.ndarray, orbitals) -> np.ndarray:
    """(F, 2, n): the functions of labels of spinors from scalar (2l + 1 of
    each orbital, as _functions gives them), up and down components."""
    out = []
    first = 0
    for o in orbitals:
        width = 2 * o.angular + 1
        f = scalar[first : first + width]
        first += width
        if o.total_angular is None:  # each with spin up, then with spin down
            block = np.zeros((2 * width, 2, f.shape[1]), dtype=complex)
            block[:width, 0] = f
            block[width:, 1] = f
        else:  # sum_(s, m) U_(s m),mu f_m |s>
            u = spin_orbit.spin_angle_states(o.angular, o.total_angular)
            block = np.stack([u[:width].T @ f, u[width:].T @ f], axis=1)
        out.append(block)
    return np.concatenate(out) if out else np.zeros((0, 2, scalar.shape[1]), complex)


def amplitudes(
    psi: np.ndarray,
    miller: np.ndarray,
    kpoint: np.ndarray,
    cell: np.ndarray,
    fractions: np.ndarray,
    kinds,
    pseudos,
    overlap: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """The projections of the bands of a k-point.

    Parameters
    ----------
    psi : numpy.ndarray
        (B, n) complex128 coefficients of the bands on the plane waves, or
        (B, 2, n) of spinors, up and down.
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
    overlap : bool, optional
        Whether to return the overlap of the functions too. Default False.

    Returns
    -------
    numpy.ndarray or tuple of numpy.ndarray
        (B, F) complex128 <phi~_f|S|psi_b> of each band on each function of
        ``labels``; with overlap, and (F, F) complex128 <phi_f|S|phi_g> of
        the functions before they were made orthonormal.

    Raises
    ------
    ValueError
        For spinors with fully relativistic ultrasoft or PAW
        pseudopotentials.
    """
    psi = np.asarray(psi)
    spinors = psi.ndim == 3
    if spinors and any(
        pseudos[s].q is not None and pseudos[s].spin_orbit for s in set(kinds)
    ):
        raise ValueError(
            "the projections of spinors take scalar-relativistic ultrasoft and "
            "PAW pseudopotentials"
        )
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
        scalar = _functions(radial.orbital_table(pp, qmax, volume),
                            [o.angular for o in pp.orbitals], q, phase)  # fmt: skip
        phi.append(_spinor_functions(scalar, pp.orbitals) if spinors else scalar)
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
    phi = np.concatenate(phi)
    if spinors:  # both components
        gram = np.einsum("fsn,gsn->fg", np.conj(phi), phi)
        product = np.einsum("fsn,bsn->fb", np.conj(phi), psi)
    else:
        gram = np.conj(phi) @ phi.T
        product = np.conj(phi) @ psi.T
    # S on each component of spinors alike
    parts = [(phi[:, c], psi[:, c]) for c in range(2)] if spinors else [(phi, psi)]
    for b, block in zip(beta, blocks):
        for f, x in parts:
            left = np.conj(f) @ b.T
            gram += left @ block @ (np.conj(b) @ f.T)
            product += left @ block @ (np.conj(b) @ x.T)
    values, vectors = np.linalg.eigh(gram)
    inverse_root = (vectors / np.sqrt(values)) @ np.conj(vectors).T
    projected = (inverse_root @ product).T
    return (projected, gram) if overlap else projected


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
    psi, miller, kpoint, cell, fractions, kinds, pseudos
        As ``amplitudes``.

    Returns
    -------
    tuple of numpy.ndarray
        (B, F) float64 |<phi~_f|S|psi_b>|^2 of each band on each function of
        ``labels``, and (B,) float64 their sum over the functions, less than
        1 by the spilling of each band.
    """
    squared = (
        np.abs(amplitudes(psi, miller, kpoint, cell, fractions, kinds, pseudos)) ** 2
    )
    return squared, squared.sum(axis=1)


def moments(projected: np.ndarray, kinds, pseudos) -> np.ndarray:
    """The spin of each band in each pseudo-orbital of each atom, from the
    projections of spinors on scalar-relativistic pseudo-orbitals.

    Parameters
    ----------
    projected : numpy.ndarray
        (B, F) complex128 projections of spinors, as ``amplitudes`` gives
        them.
    kinds : sequence of int32
        Species of each atom.
    pseudos : sequence of Pseudopotential
        Of each species, scalar-relativistic.

    Returns
    -------
    numpy.ndarray
        (B, O, 3) float64 (m_x, m_y, m_z) of each band in each (atom,
        orbital), in the order of ``labels``, sum_m of 2 Re(u* d), 2 Im(u* d)
        and |u|^2 - |d|^2, u and d its projections with spin up and down.
    """
    out = []
    first = 0
    for s in kinds:
        for o in pseudos[s].orbitals:
            width = 2 * o.angular + 1
            up = projected[:, first : first + width]
            down = projected[:, first + width : first + 2 * width]
            first += 2 * width
            cross = (np.conj(up) * down).sum(axis=1)
            along = (np.abs(up) ** 2 - np.abs(down) ** 2).sum(axis=1)
            out.append(np.stack([2 * cross.real, 2 * cross.imag, along], axis=-1))
    return np.stack(out, axis=1)
