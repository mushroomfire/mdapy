# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What ``thermal_conductivity`` does with the phonons of a mesh beside their
scattering with each other: scattering by the masses of the atoms, the
linearized Boltzmann equation solved with its whole collision matrix, and the
coherences between the modes of one wave vector. Rates are the imaginary part
of the self energy, gamma in THz, as in ``ThermalConductivity``."""

from collections.abc import Callable
from functools import partial

import numpy as np

from mdapy._core import analysis as _scattering
from mdapy._core.core import memory_bytes
from mdapy.errors import InvalidParameter
from mdapy.properties._phonons import _SAME_VELOCITY

# the residual at which the direct solution has converged, relative
_TOLERANCE = 1e-10
# a direction along which the collision matrix is smaller than this part of
# its diagonal shows that it is not positive definite
_SMALLEST = 1e-6
# the levels of elastic scattering are those of the corners of the tetrahedra
# themselves, where rounding would decide on which side of a corner, or of a
# face of one frequency, they lie: the mean of the weights this far (THz) below
# and above
_BESIDE = 1e-6


def _degenerate_means(frequencies: np.ndarray) -> np.ndarray:
    """(Q, B, B) the matrix of each wave vector that replaces values over its
    bands by their means over each set of degenerate bands."""
    new = np.ones(frequencies.shape, dtype=bool)
    new[:, 1:] = np.diff(frequencies, axis=1) >= _SAME_VELOCITY
    group = np.cumsum(new, axis=1)
    same = group[:, :, None] == group[:, None, :]
    return same / same.sum(axis=2, keepdims=True)


def _elastic_points(index: int, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The wave vectors that the one at an index scatters to elastically, one
    of each set that the operations (R, Q) ``images`` that keep it turn into
    each other, and how many each stands for."""
    kept = images[images[:, index] == index]
    points, times = np.unique(kept.min(axis=0), return_counts=True)
    return points, times.astype(float)


class _MassDisorder:
    """Elastic scattering by atoms of different masses at one site: Tamura's
    rate, π/2 of ω² sum_b g_b |e_b* e_b'|² times the deltas of the
    frequencies, summed over the modes of the mesh."""

    def __init__(self, frequencies, vectors, variances, images, star, sigma):
        # vectors (N, B, B) over the square roots of the masses; variances (n,)
        # of the masses, no longer over their squares
        self.__frequencies = frequencies
        self.__vectors = vectors
        self.__variances = variances
        self.__images = images
        self.__star = star
        self.__sigma = sigma
        self.__means = _degenerate_means(frequencies)

    def scattering(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(B,) the rates of the modes of the wave vector at an index; the
        wave vectors that it scatters to, one of each set that the operations
        which keep it turn into each other; and (K, B, B) the coupling of its
        modes to those of each set."""
        points, times = _elastic_points(index, self.__images)
        levels = self.__frequencies[index]
        live = levels > _SAME_VELOCITY
        if self.__sigma is None:
            weights = 0.5 * sum(
                _scattering.tetrahedron_weights(
                    self.__frequencies, near, points, _SAME_VELOCITY, **self.__star
                ).transpose(0, 2, 1)
                for near in (levels - _BESIDE, levels + _BESIDE)
            )
        else:
            z = (levels[None, :, None] - self.__frequencies[points][:, None, :]) / (
                self.__sigma
            )
            weights = np.exp(-0.5 * z**2) / (self.__sigma * np.sqrt(2 * np.pi))
        weights = weights * live[None, :, None]
        weights *= (self.__frequencies[points] > _SAME_VELOCITY)[:, None, :]
        means = self.__means[points]
        here = self.__means[index]
        # each site scatters by itself: the products over its three axes
        strength = np.zeros((len(points), len(levels), len(levels)))
        for atom, variance in enumerate(self.__variances):
            axes = slice(3 * atom, 3 * atom + 3)
            overlap = np.conj(self.__vectors[index][:, axes]) @ (
                self.__vectors[points][:, :, axes].transpose(0, 2, 1)
            )
            strength += variance * np.abs(overlap) ** 2
        rates = (here @ weights @ means) * (here @ strength @ means)
        rates *= np.pi / 4 / len(self.__frequencies) * times[:, None, None]
        widths = levels**2 * rates.sum(axis=(0, 2))
        # of one frequency by the deltas: symmetric where these have a width
        theirs = self.__frequencies[points][:, None, :]
        return widths, points, levels[:, None] * rates * theirs


class _CollisionMatrix:
    """The symmetrized collision matrix of each temperature over the modes of
    the irreducible wave vectors and the axes x, y and z (Chaput 2013).

    The deviation of the occupation of a mode is a vector, F times the
    gradient of the temperature. It turns with the crystal, and changes its
    sign from q to -q, so that the irreducible wave vectors hold all of it.
    The matrix takes y = sqrt(n (n + 1)) ω F of each of them to
    sqrt(n (n + 1)) ω v, times the root of the number of wave vectors it
    stands for on both sides."""

    def __init__(
        self,
        temperatures: int,
        frequencies: np.ndarray,
        irreducible: np.ndarray,
        first: np.ndarray,
        weights: np.ndarray,
        rotations: np.ndarray,
        images: np.ndarray,
    ):
        q, b = len(irreducible), frequencies.shape[1]
        self.__temperatures = temperatures
        self.__shape = (q, b, 3, q, b, 3)
        self.__matrix = None
        self.__slots = np.searchsorted(irreducible, first)
        self.__points = irreducible
        self.__roots = np.sqrt(weights)
        self.__means = _degenerate_means(frequencies[irreducible])
        # the rotation from the irreducible wave vector to each of the mesh,
        # the mean of all that do it
        turns = np.zeros((len(first), 3, 3))
        np.add.at(turns, images[:, irreducible], rotations[:, None])
        self.__turns = turns * (weights / len(rotations))[self.__slots][:, None, None]

    @property
    def layout(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """What the kernels of the GPU take: the slot of the irreducible wave
        vector of each of the mesh, the rotation from that to it, and the
        roots of the weights."""
        return self.__slots.astype(np.int64), self.__turns, self.__roots

    def reserve(self) -> None:
        """The memory of the matrix, all zero; refuses what would take more
        than half of that of the machine."""
        size = 3 * self.__shape[0] * self.__shape[1]
        _check_memory(self.__temperatures, size)
        self.__matrix = np.zeros((self.__temperatures, size, size))

    def put(self, slot: int, rows: np.ndarray) -> None:
        """The rows (T, 3B, S) of the modes of an irreducible wave vector."""
        width = rows.shape[1]
        self.__matrix[:, slot * width : (slot + 1) * width] = rows

    def add(self, slot: int, points: np.ndarray, coupling: np.ndarray) -> None:
        """Takes the coupling of the modes of an irreducible wave vector to
        those of points of the mesh, positive, away from its rows: (K, T, B,
        B) by temperature, or (K, 1, B, B) for one that is the same at
        every."""
        order = np.argsort(self.__slots[points], kind="stable")
        slots = self.__slots[points][order]
        starts = np.flatnonzero(np.diff(slots, prepend=-1))
        others = slots[starts]
        turns = self.__turns[self.__points[slot]] @ self.__turns[points[order]]
        turns *= (self.__roots[slot] / self.__roots[slots])[:, None, None]
        rows = self.__matrix.reshape(-1, *self.__shape)[:, slot]
        for t in range(coupling.shape[1]):
            each = self.__means[slot] @ coupling[order, t] @ self.__means[slots]
            each = each[:, :, None, :, None] * turns[:, None, :, None, :]
            block = np.add.reduceat(each, starts, axis=0).transpose(1, 2, 0, 3, 4)
            for row in rows if coupling.shape[1] == 1 else rows[t : t + 1]:
                row[:, :, others] -= block

    def solve(
        self,
        temperatures: np.ndarray,
        widths: np.ndarray,
        heat: np.ndarray,
        velocities: np.ndarray,
        product: Callable[[int, np.ndarray], np.ndarray] | None = None,
    ) -> np.ndarray:
        """(T, Q, B, 3) F of each mode in Å: for modes of widths (T, Q, B),
        zero for those that do not scatter, of heat capacities (T, Q, B),
        proportional to n (n + 1) ω², and group velocities (Q, B, 3); with
        the products of a matrix that is elsewhere, of a temperature by its
        number and a vector."""
        out = np.zeros((*widths.shape, 3))
        for t in range(len(out)):
            moving = widths[t] > 0
            root = np.sqrt(heat[t]) * moving * self.__roots[:, None]
            force = (root[..., None] * velocities).reshape(-1) / (4 * np.pi)
            diagonal = np.repeat(np.where(moving, widths[t], 1.0), 3)
            rest = self.__matrix[t] if product is None else partial(product, t)
            found = _conjugate_gradients(rest, diagonal, force)
            if found is None:
                raise InvalidParameter(
                    "the collision matrix is not positive definite at "
                    f"{temperatures[t]:g} K, so that the direct solution has no "
                    "meaning: at this temperature the mesh is too coarse, or sigma "
                    "too small"
                )
            found = found.reshape(*moving.shape, 3)
            out[t] = found / np.where(root > 0, root, np.inf)[..., None]
        return out


def _conjugate_gradients(
    rest: np.ndarray | Callable[[np.ndarray], np.ndarray],
    diagonal: np.ndarray,
    force: np.ndarray,
) -> np.ndarray | None:
    """The solution of a symmetric positive definite matrix, given as its
    diagonal and as a matrix of the rest that is symmetrized here, or the
    products of a symmetric one with vectors, for a force, from that of the
    diagonal alone; None where a direction shows that the matrix is not
    positive definite."""
    found = np.zeros_like(force)
    left = force.copy()
    step = left / diagonal
    size = first = left @ step
    for _ in range(len(force) + 100):
        if size <= _TOLERANCE**2 * first:
            return found
        other = rest(step) if callable(rest) else 0.5 * (rest @ step + step @ rest)
        product = diagonal * step + other
        curvature = step @ product
        # a fraction of what the diagonal alone gives
        if curvature <= _SMALLEST * (step @ (diagonal * step)):
            return None
        found += size / curvature * step
        left -= size / curvature * product
        scaled = left / diagonal
        size, before = left @ scaled, size
        step = scaled + size / before * step
    return None


def _check_memory(temperatures: int, size: int) -> None:
    """Refuses collision matrices that would take more than half of the memory
    of the machine."""
    needed = temperatures * size**2 * 8
    memory = memory_bytes()  # 0 where the system does not tell
    if memory and needed > memory / 2:
        raise InvalidParameter(
            f"the collision matrix takes {needed / 1e9:.1f} GB for {temperatures} "
            f"temperatures, more than half of the memory of {memory / 1e9:.0f} GB: "
            "take fewer temperatures at once or a coarser mesh"
        )


def _wigner(
    frequencies: np.ndarray,
    operator: np.ndarray,
    widths: np.ndarray,
    carried: np.ndarray,
) -> np.ndarray:
    """(T, 3, 3) the sum over every pair of modes of one wave vector of the
    heat capacities (carried), the velocity operator and the overlap of
    their lines (Simoncelli 2022), the modes themselves among them."""
    out = np.zeros((len(widths), 3, 3))
    for k in range(len(frequencies)):
        nu = np.where(frequencies[k] > _SAME_VELOCITY, frequencies[k], np.inf)
        apart = np.subtract.outer(frequencies[k], frequencies[k])
        pairs = np.einsum("alm,blm->ablm", operator[k], operator[k].conj()).real
        for t in range(len(out)):
            width = np.add.outer(widths[t, k], widths[t, k])
            bottom = apart**2 + width**2
            overlap = width / np.where(bottom > 0, 2 * np.pi * bottom, 1.0)
            each = carried[t, k] / nu
            heat = np.add.outer(frequencies[k], frequencies[k]) / 4
            heat *= np.add.outer(each, each)
            out[t] += np.einsum("ablm,lm->ab", pairs, heat * overlap)
    return out
