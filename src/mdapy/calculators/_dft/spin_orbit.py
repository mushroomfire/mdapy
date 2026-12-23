# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The nonlocal part of a fully relativistic norm-conserving pseudopotential
on spinors, as Quantum ESPRESSO's fcoef and dvan_so: the projectors beta of
(l, j) act through the spin-angle functions of j,

    V = sum_{n n'} D_{n n'} sum_{m_j} |beta_n Y_{l j m_j}> <beta_n' Y_{l j m_j}|,

Y_{l j m_j} = sum_s c_s(l, j, m_j) Y_{l, m_j - s} chi_s the coupling of l and
spin 1/2. On the real spherical harmonics of the projector columns (m from
-l to l) and the two spins, this is D_{n n'} F^{l j}, F^{l j} the projector
on the states of total angular momentum j: (l + 1 + 2 L.S) / (2l + 1) for
j = l + 1/2 and (l - 2 L.S) / (2l + 1) for j = l - 1/2. Of an ultrasoft or
PAW one the augmentation acts through the same F of each projector alone
(spin_angles), as Quantum ESPRESSO's qq_so, newd_so and add_becsum_so
(Dal Corso and Mosca Conte, PRB 71, 115106; Dal Corso, PRB 82, 075116)."""

import math

import numpy as np


def complex_from_real(ell: int) -> np.ndarray:
    """U (2l+1, 2l+1): the complex spherical harmonics Y_l^m (rows, m from -l
    to l, with Condon and Shortley's phase) in the real ones of the
    projectors (columns, sines of m < 0 and cosines of m > 0, those of the
    GPU)."""
    u = np.zeros((2 * ell + 1, 2 * ell + 1), dtype=complex)
    u[ell, ell] = 1.0
    for m in range(1, ell + 1):
        u[ell + m, ell + m] = (-1) ** m / math.sqrt(2.0)
        u[ell + m, ell - m] = 1j * (-1) ** m / math.sqrt(2.0)
        u[ell - m, ell + m] = 1.0 / math.sqrt(2.0)
        u[ell - m, ell - m] = -1j / math.sqrt(2.0)
    return u


def spin_angle_states(ell: int, j: float) -> np.ndarray:
    """(2 (2l+1), 2j + 1): the states |l j m_j> of l and total angular
    momentum j, columns from m_j = -j to j, on the rows (spin, m) with the
    spin, up then down, the slowest and m of the real harmonics from -l to
    l; orthonormal."""
    if ell < 0 or abs(abs(j - ell) - 0.5) > 1e-9 or j < 0:
        raise ValueError(f"j = {j} is not l +- 1/2 of l = {ell}")
    width = 2 * ell + 1
    u = complex_from_real(ell)
    count = int(round(2 * j)) + 1
    out = np.zeros((2 * width, count), dtype=complex)
    plus = j > ell
    for k in range(count):
        mj = -j + k
        # the coefficients of |l, m_j - 1/2> up and |l, m_j + 1/2> down
        up = math.sqrt(max(ell + mj + 0.5, 0.0) / width)
        down = math.sqrt(max(ell - mj + 0.5, 0.0) / width)
        if not plus:
            up, down = -down, up
        for s, c, m in ((0, up, mj - 0.5), (1, down, mj + 0.5)):
            m = int(round(m))
            if abs(m) <= ell and c != 0.0:
                out[s * width : (s + 1) * width, k] += c * u[ell + m]
    return out


def spin_angle(ell: int, j: float) -> np.ndarray:
    """F^{l j} (2 (2l+1), 2 (2l+1)): the projector on the states of l and
    total angular momentum j, rows and columns (spin, m) with the spin, up
    then down, the slowest and m of the real harmonics from -l to l."""
    states = spin_angle_states(ell, j)
    # sum of |state><state| on the real columns, V = sum_ij |col_i> F_ij <col_j|
    return states @ states.conj().T


def strengths(pseudo) -> np.ndarray:
    """D on spinors of the projectors of a species, (2 w, 2 w) complex in
    hartree, w the projector columns (each projector and its m), rows and
    columns (spin, column) with the spin the slowest: D_{n n'} F^{l j} between
    the projectors of the same l and j of a fully relativistic one; of a
    scalar-relativistic one D alike on both spins."""
    angular = [p.angular for p in pseudo.projectors]
    first = np.cumsum([0] + [2 * ell + 1 for ell in angular])
    width = int(first[-1])
    out = np.zeros((2 * width, 2 * width), dtype=complex)
    for a, pa in enumerate(pseudo.projectors):
        for b, pb in enumerate(pseudo.projectors):
            ell = pa.angular
            if pb.angular != ell or pseudo.dij[a, b] == 0.0:
                continue
            size = 2 * ell + 1
            if pa.total_angular is None:
                block = np.kron(np.eye(2), np.eye(size)).astype(complex)
            elif (
                pb.total_angular is None
                or abs(pa.total_angular - pb.total_angular) > 1e-9
            ):
                continue
            else:
                block = spin_angle(ell, pa.total_angular)
            for s in range(2):
                for t in range(2):
                    rows = slice(s * width + first[a], s * width + first[a] + size)
                    columns = slice(t * width + first[b], t * width + first[b] + size)
                    out[rows, columns] += pseudo.dij[a, b] * block[s * size : (s + 1) * size,
                                                                   t * size : (t + 1) * size]  # fmt: skip
    return out


def couplings(pseudo) -> np.ndarray:
    """x (3, w, w) float64 in hartree, real and antisymmetric, of the
    projector columns of a species: its spin-orbit coupling is the operator
    sum_a sum_ij |p_i> i x_a,ij S_a <p_j|, the part of ``strengths`` that
    turns the spins; the rest acts alike on both spins, that of
    upf.scalar_part. Zeros of a scalar-relativistic one."""
    d = strengths(pseudo)
    w = len(d) // 2
    up_down, down_up = d[:w, w:], d[w:, :w]
    # D = D_0 1 + sum_a X_a sigma_a / 2
    x = np.array([up_down + down_up, 1j * (up_down - down_up), d[:w, :w] - d[w:, w:]])
    return x.imag.copy()


def spin_angles(pseudo) -> np.ndarray:
    """F (2 w, 2 w) complex of a fully relativistic species, rows and columns
    as those of strengths: on the columns of each projector of l and j the
    projector F^{l j}, zero between projectors, as Quantum ESPRESSO's fcoef
    after init_us_1 (same beta alone). The augmentation acts through it:
    the overlaps on spinors are F (q x 1) F (qq_so), the strengths F M F of
    those of the four functions n, x, y, z (newd_so), and the occupations
    those of F P (add_becsum_so)."""
    angular = [p.angular for p in pseudo.projectors]
    first = np.cumsum([0] + [2 * ell + 1 for ell in angular])
    width = int(first[-1])
    out = np.zeros((2 * width, 2 * width), dtype=complex)
    for a, p in enumerate(pseudo.projectors):
        ell, size = p.angular, 2 * p.angular + 1
        block = (
            np.eye(2 * size)
            if p.total_angular is None
            else spin_angle(ell, p.total_angular)
        )
        for s in range(2):
            for t in range(2):
                rows = slice(s * width + first[a], s * width + first[a] + size)
                columns = slice(t * width + first[a], t * width + first[a] + size)
                out[rows, columns] = block[
                    s * size : (s + 1) * size, t * size : (t + 1) * size
                ]
    return out
