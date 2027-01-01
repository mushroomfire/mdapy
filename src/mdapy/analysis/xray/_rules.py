# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Nodes and weights of the averages over a pixel, the band and the divergence
of a beam. An axis is known by its coherence, the Fourier transform of its
density: a rule serves a sample when its own transform is that of the density
for the separations that occur in the sample."""

import math
from collections.abc import Callable

import numpy as np

from mdapy.errors import InvalidParameter

Rule = tuple[np.ndarray, np.ndarray]

# the full width at half maximum of a Gaussian over its standard deviation
FWHM = 2.0 * math.sqrt(2.0 * math.log(2.0))
# the separations along an axis, in units of the length of the sample
_SEPARATIONS = (np.arange(300) + 0.5) / 300
# where a Gaussian is cut, in standard deviations: 6e-5, 6e-7 and 2e-9 of it
# lie beyond
_CUTS = (4.0, 5.0, 6.0)
# the most nodes of one axis
MOST_NODES = 2000


def box(m: int) -> Rule:
    """Gauss-Legendre, for a uniform density from -1/2 to 1/2."""
    x, w = np.polynomial.legendre.leggauss(m)
    return x / 2, w / 2


def box_coherence(t: np.ndarray) -> np.ndarray:
    return np.sinc(t / (2 * np.pi))


def gaussian(m: int) -> list[Rule]:
    """Gauss-Hermite and trapezoid rules for a Gaussian of unit variance."""
    rules = []
    if m <= 40:
        x, w = np.polynomial.hermite_e.hermegauss(m)
        rules.append((x, w / w.sum()))
    if m > 2:
        for cut in _CUTS:
            x = np.linspace(-cut, cut, m)
            w = np.exp(-0.5 * x * x)
            rules.append((x, w / w.sum()))
    return rules


def gaussian_coherence(t: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * t * t)


class Table:
    """A density given at points and linear between them, in units of its
    standard deviation from its mean, with its Gauss rules."""

    def __init__(self, x: np.ndarray, density: np.ndarray):
        # a fine sampling, 4000 points or more: Gauss-Legendre points in equal parts
        # of each interval
        parts = math.ceil(4000 / (16 * (len(x) - 1)))
        fine = np.linspace(x[:-1], x[1:], parts, endpoint=False, axis=1).ravel()
        fine = np.append(fine, x[-1])
        x, density = fine, np.interp(fine, x, density)
        t, w = np.polynomial.legendre.leggauss(16)
        share = (t + 1) / 2
        step = np.diff(x)[:, None]
        points = x[:-1, None] + step * share
        mass = (density[:-1, None] * (1 - share) + density[1:, None] * share) * step * w
        points, mass = points.ravel(), mass.ravel() / mass.sum()
        self.mean = float(mass @ points)
        self.width = math.sqrt(float(mass @ (points - self.mean) ** 2))
        keep = mass > 0
        self.__x = (points[keep] - self.mean) / self.width
        self.__mass = mass[keep] / mass[keep].sum()
        self.__diagonal: list[float] = []
        self.__beside: list[float] = []
        self.__vectors = [np.sqrt(self.__mass)]

    def coherence(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t)
        out = np.empty(t.shape, dtype=np.complex128)
        for i, value in np.ndenumerate(t):
            out[i] = np.exp(1j * value * self.__x) @ self.__mass
        return out

    def rules(self, m: int) -> list[Rule]:
        """The Gauss rule of m nodes, from the three-term recurrence of the
        density (Lanczos, orthogonalized in full)."""
        if m > len(self.__x):
            return []
        while len(self.__diagonal) < m:
            v = self.__vectors[-1]
            r = self.__x * v
            self.__diagonal.append(float(v @ r))
            basis = np.array(self.__vectors)
            for _ in range(2):
                r = r - basis.T @ (basis @ r)
            size = float(np.linalg.norm(r))
            self.__beside.append(size)
            self.__vectors.append(r / size if size > 0 else r)
        beside = self.__beside[: m - 1]
        matrix = np.diag(self.__diagonal[:m]) + np.diag(beside, 1) + np.diag(beside, -1)
        nodes, vectors = np.linalg.eigh(matrix)
        return [(nodes, vectors[0] ** 2)]


def _error(rule: Rule, coherence: np.ndarray, reach: float) -> float:
    """The error of the transform of a rule over the separations of a block of
    atoms, whose number falls as 1 - u, against the coherence itself."""
    t, w = rule
    u = _SEPARATIONS
    off = np.abs(np.exp(1j * np.outer(reach * u, t)) @ w - coherence) ** 2
    norm = (1 - u) @ np.abs(coherence) ** 2
    return math.sqrt(((1 - u) @ off) / norm)


def choose(
    rules: Callable[[int], list[Rule]],
    coherence: Callable[[np.ndarray], np.ndarray],
    reach: float,
    tolerance: float,
    name: str,
) -> Rule:
    """The rule of fewest nodes within a tolerance. reach: the phase between the
    two ends of the sample that one unit of the axis makes."""
    exact = coherence(reach * _SEPARATIONS)
    m = 1
    while m <= MOST_NODES:
        for rule in rules(m):
            if _error(rule, exact, reach) <= tolerance:
                return rule
        m += 1 + m // 24
    raise InvalidParameter(
        f"{name} needs more than {MOST_NODES} nodes for a sample of this size: the "
        f"phase changes by {reach:.3g} across it. Take a smaller sample or a larger "
        "tolerance"
    )
