# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The targets of the relaxation of the moments (_dft/relaxation.py) on a
model whose held fields are exact: E(M) = 1/2 (M - M*)^T K (M - M*), the field
held at t the minimum of E + lambda |M - t|^2, its fields mu = 2 lambda (M - t)
= -dE/dM. No GPU."""

import numpy as np
import pytest

from mdapy.calculators._dft.relaxation import Targets


def model(seed=0, n=12):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    # stiff and soft directions: curvatures from 2 down to 0.005 hartree/muB^2
    k = q @ np.diag(np.logspace(np.log10(2.0), np.log10(0.005), n)) @ q.T
    best = rng.normal(scale=2.0, size=n)
    return k, best


def held(k, best, targets, strength):
    """The moments and fields of the field held at the targets."""
    m = np.linalg.solve(
        k + 2 * strength * np.eye(len(best)), k @ best + 2 * strength * targets
    )
    return m, 2 * strength * (m - targets)


def relax(targets_of, k, best, strength=0.05, tolerance=1e-8, steps=500):
    t = best + np.random.default_rng(1).normal(scale=1.5, size=len(best))
    for step in range(steps):
        m, mu = held(k, best, t, strength)
        if np.abs(mu).max() < tolerance:
            return m, step
        t = targets_of.next(t, m, mu)
    return m, steps


def test_the_moments_relax_to_the_minimum():
    k, best = model()
    plain, plain_steps = relax(Targets(eta=1.0, history=0, largest=10.0), k, best)
    mixed, mixed_steps = relax(Targets(eta=1.0, history=6, largest=10.0), k, best)
    np.testing.assert_allclose(mixed, best, atol=1e-6)
    # Anderson's mixing over the soft directions: far fewer steps than the plain one
    assert mixed_steps < 60 and mixed_steps < plain_steps / 3


def test_the_largest_step():
    k, best = model(2)
    targets = Targets(eta=100.0, history=0, largest=0.5)
    t = np.zeros(len(best))
    m, mu = held(k, best, t, 0.05)
    nxt = targets.next(t, m, mu)
    assert np.abs(nxt - m).max() == pytest.approx(0.5)
    mixed, steps = relax(Targets(eta=1.0, history=6, largest=0.5), k, best)
    np.testing.assert_allclose(mixed, best, atol=1e-6)
