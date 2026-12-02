# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The proximal relaxation of the moments (_dft/relaxation.py) on a model
whose held fields are exact: E(M) = 1/2 (M - M*)^T K (M - M*), the field held
at t the minimum of E + lambda |M - t|^2, its fields mu = 2 lambda (M - t) =
-dE/dM; a held field weaker than K's softest curvature over ten does not
converge, as a free field that wanders. No GPU."""

import numpy as np

from mdapy.calculators._dft.relaxation import Strengths


def model(seed=0, n=12):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    # stiff and soft directions: curvatures from 2 down to 0.005 hartree/muB^2
    k = q @ np.diag(np.logspace(np.log10(2.0), np.log10(0.005), n)) @ q.T
    best = rng.normal(scale=2.0, size=n)
    return k, best


def held(k, best, targets, strength):
    """The moments and fields of the field held at the targets, whether it
    converges (not below a strength of 5e-4) and its steps (more the weaker
    the hold)."""
    m = np.linalg.solve(
        k + 2 * strength * np.eye(len(best)), k @ best + 2 * strength * targets
    )
    steps = int(10 + 0.05 / strength)
    return m, 2 * strength * (m - targets), strength >= 5e-4, steps


def relax(strengths, k, best, tolerance=1e-8, fields=500):
    t = best + np.random.default_rng(1).normal(scale=1.5, size=len(best))
    for count in range(fields):
        m, mu, converged, steps = held(k, best, t, strengths.strength)
        if converged and np.abs(mu).max() < tolerance:
            return m, count
        if converged:
            t = m
        strengths.after(converged, steps)
    return m, fields


def test_the_moments_relax_to_the_minimum():
    k, best = model()
    fixed, fixed_count = relax(Strengths(0.5, 0.5, 0.5), k, best)
    adaptive, count = relax(Strengths(0.5, 1e-4, 8.0), k, best)
    # the fields below 1e-8 along curvatures down to 0.005: within 2e-6
    np.testing.assert_allclose(adaptive, best, atol=1e-5)
    # longer steps along the soft directions: far fewer held fields
    assert count < 60 and count < fixed_count / 5
    print(f"\nheld fields: {count} adaptive, {fixed_count} at a fixed strength")


def test_the_strengths():
    s = Strengths(1.0, 0.1, 4.0, quick=40)
    assert s.after(True, 30) == 0.5
    assert s.after(True, 41) == 0.5
    assert s.after(False, 100) == 1.0
    for _ in range(10):
        s.after(True, 10)
    assert s.strength == 0.1
    for _ in range(10):
        s.after(False, 100)
    assert s.strength == 4.0
