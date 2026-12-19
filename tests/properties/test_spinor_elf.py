# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The von Weizsäcker term of the ELF of magnetized spinors, at points of
random spinor orbitals and their gradients: never above the kinetic energy
density, which one orbital exceeds by its current alone; the quantum Fisher
information of the spin density matrix over eight (its least kinetic energy
density, computed by the symmetric logarithmic derivative); the collinear
term where the magnetization keeps its direction, its sign changes included;
unchanged by a rotation of the spins; continuous where the magnetization
vanishes."""

import numpy as np
import pytest

from mdapy.properties._electronic import _spinor_weizsaecker

PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
POINTS = 400


def orbitals(count, seed):
    """count spinor orbitals at POINTS points: values (count, 2, P),
    gradients (3, count, 2, P) and occupations (count,)."""
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=(count, 2, POINTS)) + 1j * rng.normal(size=(count, 2, POINTS))
    grad = rng.normal(size=(3, count, 2, POINTS)) + 1j * rng.normal(
        size=(3, count, 2, POINTS)
    )
    return psi, grad, rng.uniform(0.05, 1.0, count)


def fields(psi, grad, f):
    """n (P,), grad n (3, P), m (3, P), grad m (3, 3, P), tau (P,), the
    current j (3, P), the spin density matrix (P, 2, 2) and its gradient (3,
    P, 2, 2)."""
    rho = np.einsum("i,iap,ibp->pab", f, psi, psi.conj())
    grad_rho = np.einsum("i,diap,ibp->dpab", f, grad, psi.conj())
    grad_rho = grad_rho + np.conj(np.swapaxes(grad_rho, -1, -2))
    n = np.einsum("paa->p", rho).real
    m = np.einsum("pab,cba->cp", rho, PAULI).real
    grad_n = np.einsum("dpaa->dp", grad_rho).real
    grad_m = np.einsum("dpab,cba->cdp", grad_rho, PAULI).real
    tau = 0.5 * np.einsum("i,diap->p", f, np.abs(grad) ** 2)
    j = np.einsum("i,iap,diap->dp", f, psi.conj(), grad).imag
    return n, grad_n, m, grad_m, tau, j, rho, grad_rho


def fisher(rho, grad_rho):
    """(1/8) sum_d tr(rho L_d^2), {rho, L_d} = 2 d rho / dx_d: the quantum
    Fisher information of rho over eight."""
    w, u = np.linalg.eigh(rho)
    out = np.zeros(len(w))
    for g in grad_rho:
        x = np.conj(np.swapaxes(u, -1, -2)) @ g @ u
        sym = 2 * x / (w[:, :, None] + w[:, None, :])
        out += np.einsum("pk,pkl->p", w, np.abs(sym) ** 2) / 8
    return out


@pytest.mark.parametrize("count", [1, 2, 3, 8])
def test_below_the_kinetic_energy_density(count):
    psi, grad, f = orbitals(count, count)
    n, grad_n, m, grad_m, tau, j, rho, grad_rho = fields(psi, grad, f)
    weizsaecker, up, down = _spinor_weizsaecker(n, grad_n, m, grad_m)
    size = np.linalg.norm(m, axis=0)
    np.testing.assert_allclose(up, 0.5 * (n + size), rtol=1e-14)
    np.testing.assert_allclose(down, 0.5 * (n - size), rtol=1e-12, atol=1e-12 * n.max())
    assert np.all(tau - weizsaecker > -1e-12 * tau)
    if count == 1:  # one orbital: tau - tau_W is its current alone
        np.testing.assert_allclose(
            tau - weizsaecker, (j**2).sum(axis=0) / (2 * n), rtol=1e-8
        )
    else:  # its least kinetic energy density
        np.testing.assert_allclose(weizsaecker, fisher(rho, grad_rho), rtol=1e-10)


def test_collinear_spins():
    rng = np.random.default_rng(7)
    n = rng.uniform(0.5, 2.0, POINTS)
    mz = n * rng.uniform(-0.9, 0.9, POINTS)  # either sign
    grad_n, grad_mz = rng.normal(size=(2, 3, POINTS))
    m = np.zeros((3, POINTS))
    m[2] = mz
    grad_m = np.zeros((3, 3, POINTS))
    grad_m[2] = grad_mz
    weizsaecker, up, down = _spinor_weizsaecker(n, grad_n, m, grad_m)
    expected = sum(
        (0.25 * (grad_n + s * grad_mz) ** 2).sum(axis=0) / (4 * (n + s * mz))
        for s in (1, -1)
    )
    np.testing.assert_allclose(weizsaecker, expected, rtol=1e-13)
    np.testing.assert_allclose(up, 0.5 * (n + np.abs(mz)), rtol=1e-14)


def test_rotation_of_the_spins():
    psi, grad, f = orbitals(3, 11)
    n, grad_n, m, grad_m, *_ = fields(psi, grad, f)
    q, r = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
    rotation = q * np.sign(np.diag(r))
    rotation *= np.linalg.det(rotation)
    turned = _spinor_weizsaecker(
        n, grad_n, rotation @ m, np.einsum("ab,bdp->adp", rotation, grad_m)
    )
    for mine, theirs in zip(turned, _spinor_weizsaecker(n, grad_n, m, grad_m)):
        np.testing.assert_allclose(mine, theirs, rtol=1e-12)


def test_where_the_magnetization_vanishes():
    rng = np.random.default_rng(5)
    n = np.full(3, 1.3)
    grad_n = np.repeat(rng.normal(size=(3, 1)), 3, axis=1)
    grad_m = np.repeat(rng.normal(size=(3, 3, 1)), 3, axis=2)
    limit = ((grad_n**2).sum(axis=0) + (grad_m**2).sum(axis=(0, 1))) / (8 * n)
    for size in (1e-7, 0.0):
        weizsaecker, _, _ = _spinor_weizsaecker(n, grad_n, size * np.eye(3), grad_m)
        np.testing.assert_allclose(weizsaecker, limit, rtol=1e-6)
    # no density: nothing
    weizsaecker, up, down = _spinor_weizsaecker(np.zeros(1), np.ones((3, 1)), np.zeros((3, 1)),
                                                np.ones((3, 3, 1)))  # fmt: skip
    assert weizsaecker[0] == 0.0 and up[0] == 0.0 and down[0] == 0.0
