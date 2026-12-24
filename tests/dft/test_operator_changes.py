# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What the changes of the density may still add up to when a hybrid makes its
exact exchange again and again: on made-up changes whose sums are known."""

import numpy as np
import pytest

from dft import gpu

_dft = gpu.module()


def remaining(changes, whole=None):
    """The bound after each of the changes, as a length."""
    changes = np.ascontiguousarray(changes, dtype=float)
    return np.sqrt(_dft.operator_changes(changes, whole or [True] * len(changes)))


def one_sign(changes):
    """The rule of changes of one sign: the last by q / (1 - q), at least 1
    and at most 20 times, q the ratio of the last two changes, or its mean
    over three."""
    size = np.linalg.norm(changes, axis=1)
    out = []
    for k, c in enumerate(size):
        q = 0.1**0.5
        if k == 1:
            q = c / size[0]
        elif k > 1:
            q = (c / size[k - 2]) ** 0.5
        q = np.clip(q, 0.1, 1.0)
        out.append(c * np.clip(q / max(1 - q, 1e-3), 1.0, 20.0))
    return np.array(out)


def direction(seed=0, size=40):
    u = np.random.default_rng(seed).normal(size=size)
    return u / np.linalg.norm(u)


@pytest.mark.parametrize("ratio", [0.05, 0.3, 0.7, 0.9, 0.95, 1.0])
def test_changes_of_one_sign(ratio):
    changes = 1e-3 * ratio ** np.arange(12)[:, None] * direction()
    bound = remaining(changes)
    np.testing.assert_allclose(bound, one_sign(changes), rtol=1e-12)
    if ratio < 1.0:  # from the second change on the ratio is known
        left = np.linalg.norm(changes, axis=1) * ratio / (1 - ratio)
        assert np.all(bound[1:] >= left[1:] * (1 - 1e-9))


@pytest.mark.parametrize("ratio", [0.3, 0.7, 0.9, 0.99, 1.0])
def test_changes_that_turn_over(ratio):
    changes = (-ratio) ** np.arange(12)[:, None] * direction()
    size, bound, strict = (
        np.linalg.norm(changes, axis=1),
        remaining(changes),
        one_sign(changes),
    )
    # after three changes, two turns; the last change at least, though only
    # ratio / (1 + ratio) of it is left
    np.testing.assert_allclose(bound[:2], strict[:2], rtol=1e-12)
    assert np.all(bound >= size * (1 - 1e-12))
    expected = np.minimum(strict, size * (1 + 20 * (1 / ratio - 1)))
    np.testing.assert_allclose(bound[2:], expected[2:], rtol=1e-6)


def test_a_cycle_of_two_at_the_floor_of_rounding():
    """The cycle of O2 in HSE06: changes of 1.9e-7 that no longer fall."""
    noise = 1e-3 * np.random.default_rng(1).normal(size=(12, 40)) / 40**0.5
    changes = 1.9e-7 * ((-1.0) ** np.arange(12)[:, None] * direction() + noise)
    size, bound = np.linalg.norm(changes, axis=1), remaining(changes)
    assert np.all(bound[1:2] > 19 * size[1:2])
    assert np.all((bound[2:] >= size[2:]) & (bound[2:] < 1.1 * size[2:]))


def test_changes_that_turn_over_and_drift():
    u, v = direction(0), direction(2)
    swing = (-1.0) ** np.arange(8)[:, None] * u
    # after the swing the changes go one way: the rule of one sign from the
    # first of them that does not turn over
    changes = np.concatenate([swing, np.tile(swing[-1], (6, 1))])
    bound = remaining(changes)
    np.testing.assert_allclose(bound[8:], one_sign(changes)[8:], rtol=1e-12)
    assert np.all(bound[8:] > 19)
    # a drift below the swing: 20 operators of it at least
    for drift in (1e-3, 1e-2, 0.1):
        changes = swing + drift * v
        assert np.all(remaining(changes)[2:] >= 1 - drift + 20 * drift)
    # a swing that grows is no smaller than the last change and what 20 more add
    changes = 1.05 ** np.arange(8)[:, None] * swing
    assert np.all(remaining(changes)[2:] >= 1.9 * np.linalg.norm(changes, axis=1)[2:])


def test_mixed_and_short_histories():
    u = direction()
    signs = np.array([1, -1, -1, 1, 1, -1, -1, 1, 1, -1])  # never two turns in a row
    changes = signs[:, None] * u
    np.testing.assert_allclose(remaining(changes), one_sign(changes), rtol=1e-12)
    # an exchange that is a mixture says nothing of the turn, nor the next one
    changes = (-1.0) ** np.arange(8)[:, None] * u
    whole = [True] * 8
    whole[4] = False
    bound, strict = remaining(changes, whole), one_sign(changes)
    np.testing.assert_allclose(bound[[0, 1, 4, 5]], strict[[0, 1, 4, 5]], rtol=1e-12)
    np.testing.assert_allclose(bound[[2, 3, 6, 7]], 1.0, rtol=1e-6)
    # any changes: the last at least, the rule of one sign at most
    for seed in range(200):
        rng = np.random.default_rng(seed)
        changes = rng.normal(size=(10, 3)) * np.exp(rng.normal(size=(10, 1)))
        bound, size = remaining(changes), np.linalg.norm(changes, axis=1)
        assert np.all(bound >= size * (1 - 1e-12))
        assert np.all(bound <= one_sign(changes) * (1 + 1e-12))
