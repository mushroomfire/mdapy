# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What force-bias Monte Carlo should give, written apart from its kernel: the
density of a move as it is published, and what it makes of an oscillator."""

import numpy as np

import mdapy
from mdapy.calculators import Springs

_CELL = 10.0  # Å


def density(g, xi):
    """Eq. 1 of Bal and Neyts, J. Chem. Phys. 141, 204104 (2014), both halves
    divided by exp(|g|); g not 0."""
    a, x = np.abs(g), np.where(np.signbit(g), -xi, xi)
    below = np.exp(2 * a * np.minimum(x, 0)) - np.exp(-2 * a)
    above = 1 - np.exp(2 * a * (np.maximum(x, 0) - 1))
    return np.where(x < 0, below, above) / (1 - np.exp(-2 * a))


def oscillator(step, points=1601):
    """The variance that moves of up to step give an oscillator, both in units of
    its thermal width: of the density that the moves keep, on a grid."""
    x = np.linspace(-7 - step, 7 + step, points)
    d = x - x[:, None]
    g = np.where(x == 0, 1e-12, -x * step / 2)[:, None]
    moves = np.where(np.abs(d) < step, density(g, np.clip(d / step, -1, 1)), 0.0)
    moves /= moves.sum(axis=1, keepdims=True)
    equations = moves.T - np.eye(points)
    equations[-1] = 1.0  # the density sums to 1
    p = np.linalg.solve(equations, np.eye(points)[-1])
    return float(p @ x**2)


def sampled(temperature, strength):
    """The temperature recorded, of the mean square of F D / kT."""
    return temperature * (1 + np.sqrt(1 + 4 * strength / 15)) / 2


def springs(constants, masses, seed=0, pbc=True, matrix=None):
    """Atoms on springs in the middle of a box, each a crystal of its own, at
    their sites; with the calculator."""
    n = len(masses)
    matrix = _CELL * np.eye(3) if matrix is None else np.asarray(matrix, dtype=float)
    at = np.random.default_rng(seed).uniform(0.3, 0.7, (n, 3)) @ matrix
    system = mdapy.System(at, mdapy.Box(matrix, pbc=(pbc,) * 3))
    system = system.with_columns(mass=np.asarray(masses, dtype=float))
    return system, Springs(at, constants)
