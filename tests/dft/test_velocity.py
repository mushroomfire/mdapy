# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The velocity of bands of an overlap, against matrices of NumPy: dH/dk - e
dS/dk against central differences of H(k) and S(k); between the bands, its
matrix Hermitian, its diagonal the slopes of the bands, and the position it
gives between two bands the overlap of the true orbitals of k and of k + b
over b, with the charges exp(-i b.tau) (q_ij - i b.d_ij) of the atoms at tau,
their dipoles d_ij as large as q_ij."""

import math

import numpy as np
import pytest

from dft import gpu
from dft.hamiltonians import reference, setup

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

K = [0.125, -0.25, 0.375]
WIDTH = 1 + 3 + 3 + 5 + 7  # the projector functions of an atom
BANDS = 8


def dense(parts):
    zero = np.zeros((WIDTH, WIDTH))
    return np.block([[parts[0], zero], [zero, parts[1]]])


class Crystal:
    """The Hamiltonian of two atoms with random strengths, overlaps and
    dipoles, and its matrices at any k."""

    def __init__(self, k):
        self.h, *self.rest = setup(list(k), cutoff=5.0, potential=0.05, nonlocal_=0.0)
        self.miller = self.h.miller.copy()
        rng = np.random.default_rng(5)
        a = rng.normal(size=(2, WIDTH, WIDTH))
        self.d = 1e-3 * (a + a.transpose(0, 2, 1))
        a = rng.normal(size=(2, WIDTH, WIDTH))
        self.q = 1e-3 * a @ a.transpose(0, 2, 1)
        a = rng.normal(size=(3, 2, WIDTH, WIDTH))
        self.dipoles = 1e-2 * (a + a.transpose(0, 1, 3, 2))
        self.h.set_strengths(self.d.copy())
        self.h.set_overlaps(self.q.copy())
        self.h.set_dipoles(self.dipoles.copy())
        self.k = np.array(k, dtype=float)
        self.b = 2 * math.pi * np.linalg.inv(self.rest[0]).T  # rows

    def fractions(self, vector):
        return np.linalg.solve(self.b.T, vector)

    def matrices(self, shift=(0.0, 0.0, 0.0)):
        """beta, H and S at k + shift, a Cartesian vector."""
        k = self.k + self.fractions(np.asarray(shift))
        beta, matrix = reference(self.h, *self.rest, k)
        return (beta, matrix + beta.T @ dense(self.d) @ beta.conj(),
                np.eye(len(matrix)) + beta.T @ dense(self.q) @ beta.conj())  # fmt: skip

    def bands(self, shift=(0.0, 0.0, 0.0)):
        """The energies and the lowest bands (BANDS, n), orthonormal in S."""
        beta, matrix, s = self.matrices(shift)
        inverse = np.linalg.inv(np.linalg.cholesky(s))
        e, y = np.linalg.eigh(inverse @ matrix @ inverse.conj().T)
        return beta, e[:BANDS], (inverse.conj().T @ y[:, :BANDS]).T


@pytest.mark.parametrize("k", [(0.0, 0.0, 0.0), K])
def test_against_differences_of_the_matrices(k):
    c = Crystal(k)
    rng = np.random.default_rng(1)
    n = len(c.miller)
    psi, phi = rng.normal(size=(2, 3, n)) + 1j * rng.normal(size=(2, 3, n))
    e = np.array([0.3, -0.7, 1.9])
    step = 1e-5
    for d in range(3):
        velocity = c.h.apply_velocity(psi, d, e)
        (_, h1, s1), (_, h0, s0) = (c.matrices(x * np.eye(3)[d]) for x in (step, -step))
        dh, ds = (h1 - h0) / (2 * step), (s1 - s0) / (2 * step)
        expected = psi @ dh.T - e[:, None] * (psi @ ds.T)
        mine, theirs = phi.conj() @ velocity.T, phi.conj() @ expected.T
        # as test_dielectric: the tables' slopes step between their points
        np.testing.assert_allclose(mine, theirs, atol=2e-6 * np.abs(mine).max())
    with pytest.raises(ValueError, match="need"):
        c.h.apply_velocity(psi, 0)


def test_between_bands():
    c = Crystal(K)
    beta, e, psi = c.bands()
    assert np.diff(e).min() > 1e-3  # nowhere degenerate
    v = c.h.velocity_matrices(np.ascontiguousarray(psi), e)
    assert v.shape == (3, BANDS, BANDS)
    np.testing.assert_allclose(v, v.conj().transpose(0, 2, 1), atol=1e-12)
    step = 1e-4
    q = dense(c.q)
    cell, places = c.rest[0], c.rest[4]
    places = np.repeat(places @ cell, WIDTH, axis=0)  # of each projector, bohr
    gaps = e[:, None] - e + np.eye(BANDS)
    for d in range(3):
        axis = np.eye(3)[d]
        dipole = dense(c.dipoles[d])
        overlaps, energies = [], []
        for x in (step, -step):
            there, shifted, u = c.bands(x * axis)
            energies.append(shifted)
            left = psi.conj() @ beta.T  # <psi_n|beta_i> of k
            right = there.conj() @ u.T  # <beta_j|u_m> of k + b
            charges = np.exp(-1j * x * places[:, d])[:, None] * (q - 1j * x * dipole)
            m = psi.conj() @ u.T + left @ charges @ right
            phase = np.diag(m) / np.abs(np.diag(m))
            overlaps.append(m / phase)  # u_m in phase with psi_m
        slopes = (energies[0] - energies[1]) / (2 * step)
        np.testing.assert_allclose(np.diagonal(v[d]).real, slopes, atol=2e-6)
        # M_nm(b) = -i b r_nm, r_nm = -i v_nm / (e_n - e_m)
        position = 1j * (overlaps[0] - overlaps[1]) / (2 * step)
        mine = -1j * v[d] / gaps
        off = ~np.eye(BANDS, dtype=bool)
        assert np.abs(mine[off]).max() > 0.1
        np.testing.assert_allclose(mine[off], position[off], atol=2e-5)
        # each part of the overlap matters here
        c.h.set_dipoles(0.0 * c.dipoles)
        without = c.h.velocity_matrices(np.ascontiguousarray(psi), e)[d]
        c.h.set_dipoles(c.dipoles.copy())
        assert np.abs((without - v[d])[off]).max() > 1e-4


def test_refusals():
    c = Crystal(K)
    with pytest.raises(ValueError, match="blocks of the atoms"):
        c.h.set_dipoles(np.zeros(5))
    psi = np.zeros((2, len(c.miller)), dtype=complex)
    with pytest.raises(ValueError, match="one energy for each band"):
        c.h.velocity_matrices(psi, np.zeros(3))
    h, *_ = setup(K, cutoff=5.0)
    psi = np.zeros((2, len(h.miller)), dtype=complex)
    h.set_overlaps(np.zeros(2 * WIDTH * WIDTH))
    with pytest.raises(ValueError, match="dipoles of the augmentation"):
        h.velocity_matrices(psi, np.zeros(2))
