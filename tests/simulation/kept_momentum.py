# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The noise of the Langevin dynamics that keeps the momentum, checked exactly:
the linear map from the free noise to the kept one, found from a few draws, gives
the covariance of the velocities without the errors of a sample."""

import numpy as np

MASSES = np.array([16.0, 64.0, 16.0, 1.0, 64.0, 195.0, 16.0])


def equal_shares(noise, masses):
    """The noise less an equal share of its momentum, as LAMMPS's zero yes."""
    return noise - (masses @ noise) / len(masses) / masses[:, None]


def covariance(free, kept, masses, kt):
    """The covariance (n, n) of a component of the kept noise, from draws
    (k, n, 3) of the free noise, of variance kt / m, and of the kept one."""
    n = len(masses)
    a = np.moveaxis(free, 1, 2).reshape(-1, n)
    b = np.moveaxis(kept, 1, 2).reshape(-1, n)
    found, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
    assert rank == n
    np.testing.assert_allclose(a @ found, b, rtol=0, atol=1e-10 * np.abs(b).max())
    return found.T @ np.diag(kt / masses) @ found


def equilibrium(masses, kt):
    """The covariance of a component of the velocities at zero momentum."""
    return kt * (np.diag(1.0 / masses) - 1.0 / masses.sum())


def on_device(cuda, halves):
    """draw of check with the atoms of the GPU's module, in one call or in the
    two that the processes of a split run make."""
    n = len(MASSES)
    atoms = cuda.Atoms(n)
    atoms.set_species(np.zeros(n, dtype=np.int32))
    atoms.set_positions(np.zeros((n, 3)))
    atoms.set_masses(MASSES)

    def draw(c1, c2, kt, counter, keep, v):
        atoms.set_velocities(v)
        if keep and halves:
            total = np.asarray(atoms.draw_noise(c2, kt, 7, counter))
            atoms.keep_noise(c1, total[:3] / total[3])
        else:
            atoms.langevin(c1, c2, kt, 7, counter, keep)
        return np.array(atoms.velocities())

    return draw


def check(draw):
    """draw(c1, c2, kt, counter, keep, v): the velocities (n, 3) of atoms of
    MASSES after the noise, from v."""
    m, kt, c1 = MASSES, 2.5, 0.8
    c2 = np.sqrt(1.0 - c1 * c1)
    rest = np.zeros((len(m), 3))
    free, kept = (
        np.array([draw(c1, c2, kt, k, keep, rest) for k in range(6)])
        for keep in (False, True)
    )
    wanted = equilibrium(m, kt)
    scale = np.abs(wanted).max()

    def after(noise):
        """The covariance after a step from the equilibrium."""
        return c1 * c1 * wanted + covariance(free, noise, m, c2 * c2 * kt)

    np.testing.assert_allclose(after(kept), wanted, rtol=0, atol=1e-10 * scale)
    # what the noise with equal shares misses, and only for unequal masses
    old = np.array([equal_shares(x, m) for x in free])
    assert np.abs(after(old) - wanted).max() > 0.05 * scale
    one = np.full(len(m), 16.0)
    np.testing.assert_allclose(
        equal_shares(free[0], one), free[0] - free[0].mean(axis=0), atol=1e-12
    )
    # the momentum of the noise, and that of the velocities before, damped
    assert np.abs(np.einsum("i,kij->kj", m, kept)).max() < 1e-11
    v = np.random.default_rng(3).normal(size=(len(m), 3))
    np.testing.assert_allclose(
        m @ draw(c1, c2, kt, 0, True, v), c1 * (m @ v), rtol=0, atol=1e-11
    )
