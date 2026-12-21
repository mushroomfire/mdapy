# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The sums over atoms at the integer modes m of a periodic box,
T(m) = sum_j s_j exp(-2 pi i m . f_j) with f_j the fractional coordinates of
atom j: a fast Fourier transform for atoms on a grid, a type-1 non-uniform
fast Fourier transform for atoms anywhere. Diffuse scattering and powder
diffraction share them."""

import itertools
import math
from collections.abc import Callable
from typing import Any

import numpy as np

from mdapy import _core
from mdapy.errors import Cancelled

# atoms within this fraction of a step of a grid are on it
_ON_GRID = 1e-9
# the most points of the grid of a fast Fourier transform of atoms on a grid
_MOST_GRID = 2**26
# the most modes of a tile of the non-uniform transform along each axis: its
# grid of at most 384³ points takes 906 MB
_TILE = 191


def _smooth(n: int) -> int:
    """The smallest integer not below n with no prime factor above 5."""
    while True:
        k = n
        for p in (2, 3, 5):
            while k % p == 0:
                k //= p
        if k == 1:
            return n
        n += 1


def _kernel(tolerance: float) -> tuple[int, float]:
    """The width in points of the grid and the shape parameter of the
    kernel of the non-uniform transform for a relative tolerance."""
    width = max(2, math.ceil(-math.log10(tolerance / 10)))
    beta = {2: 2.20, 3: 2.26, 4: 2.38}.get(width, 2.30) * width
    return width, beta


def _kernel_transform(
    modes: np.ndarray, grid: int, width: int, beta: float
) -> np.ndarray:
    """The Fourier transform of the kernel at the modes of a grid, by
    Gauss-Legendre quadrature over its support."""
    x, w = np.polynomial.legendre.leggauss(4 * width + 16)
    phi = np.exp(beta * (np.sqrt(1.0 - x * x) - 1.0)) * w * width / 2
    z = x * width / 2
    return np.cos(2 * np.pi * np.outer(modes, z) / grid) @ phi


def _spans(low: int, high: int) -> list[tuple[int, int]]:
    """The first and the last mode of each of the tiles, at most _TILE
    modes each and as even as can be, that cover the modes low to high."""
    count = high - low + 1
    parts = -(-count // _TILE)
    edges = [low + i * count // parts for i in range(parts + 1)]
    return [(first, end - 1) for first, end in zip(edges[:-1], edges[1:])]


def _tile_count(reach: np.ndarray) -> int:
    """The number of tiles of a cube of modes from -reach to reach."""
    return math.prod(len(_spans(-int(m), int(m))) for m in reach)


def _grid_steps(fractional: np.ndarray) -> np.ndarray | None:
    """The number of points along each axis of a grid of the box through
    the origin that holds every atom within a tiny fraction of a step, from
    the smallest gap between the fractional coordinates; None when there is
    none or its transform would be too large."""
    steps = []
    for e in range(3):
        x = np.mod(fractional[:, e], 1.0)
        found = np.unique(x)
        gaps = np.diff(np.append(found, found[0] + 1.0))
        gaps = gaps[gaps > 1e-7]
        count = 1 if len(gaps) == 0 else round(1.0 / gaps.min())
        s = x * count
        if np.abs(s - np.rint(s)).max() > _ON_GRID:
            return None
        steps.append(count)
    if math.prod(steps) > _MOST_GRID:
        return None
    return np.array(steps, dtype=np.int64)


class _Report:
    """Progress over several native calls as one, never decreasing."""

    _SCALE = 1000

    def __init__(self, progress: Callable[[int, int], Any] | None, calls: int):
        self.progress = progress
        self.calls = max(calls, 1)
        self.done = 0

    def part(self) -> Callable[[int, int], Any] | None:
        """The callback of the next native call."""
        if self.progress is None:
            return None
        first = self.done * self._SCALE
        self.done += 1

        def report(done: int, total: int) -> Any:
            share = done * self._SCALE // total if total > 0 else self._SCALE
            return self.progress(first + share, self.calls * self._SCALE)

        return report

    def finish(self) -> None:
        if self.progress is not None:
            self.progress(self.calls * self._SCALE, self.calls * self._SCALE)


class _GridTransform:
    """The sums over atoms on a grid of the box, from a fast Fourier
    transform of the grid: exact at every mode."""

    def __init__(self, steps: np.ndarray, shape: tuple[int, ...], cancel: Any):
        self.cancel = cancel
        self.shape = tuple(int(n) for n in shape)
        site = np.rint(steps).astype(np.int64) % np.array(self.shape)
        self.flat = np.ravel_multi_index(tuple(site.T), self.shape)

    def spectrum(self, strength: np.ndarray) -> np.ndarray:
        """The transform of the grid of real strengths, the modes of the
        last axis from 0 to half the grid."""
        if self.cancel is not None and self.cancel.cancelled:
            raise Cancelled("the transform was cancelled")
        size = math.prod(self.shape)
        grid = np.bincount(self.flat, strength, minlength=size).reshape(self.shape)
        return np.fft.rfftn(grid)

    def gather(
        self, half: np.ndarray, center: np.ndarray, reach: np.ndarray
    ) -> np.ndarray:
        """The sums in the cube of modes from center - reach to center +
        reach, from a spectrum: F(-k) is the conjugate of F(k)."""
        index = [
            (center[e] + np.arange(-m, m + 1)) % self.shape[e]
            for e, m in enumerate(reach)
        ]
        direct = index[2] <= self.shape[2] // 2
        mirror = [(-i) % n for i, n in zip(index, self.shape)]
        cube = np.empty(tuple(len(i) for i in index), dtype=np.complex128)
        cube[:, :, direct] = half[np.ix_(index[0], index[1], index[2][direct])]
        cube[:, :, ~direct] = np.conj(
            half[np.ix_(mirror[0], mirror[1], mirror[2][~direct])]
        )
        return cube

    def __call__(
        self, strength: np.ndarray, centers: list[np.ndarray], reach: np.ndarray
    ) -> list[np.ndarray]:
        half = self.spectrum(strength)
        return [self.gather(half, center, reach) for center in centers]


class _NonUniformTransform:
    """The sums over atoms anywhere, from a type-1 non-uniform fast Fourier
    transform shifted to the center of the cube: the strengths spread onto
    a finer periodic grid by the exponential of semicircle kernel, a fast
    Fourier transform of the grid, divided by the transform of the kernel."""

    def __init__(
        self, fractional: np.ndarray, tolerance: float, report: _Report, token: Any
    ):
        self.fractional = np.ascontiguousarray(fractional, dtype=np.float64)
        self.width, self.beta = _kernel(tolerance)
        self.report = report
        self.token = token

    def __call__(
        self, strength: np.ndarray, centers: list[np.ndarray], reach: np.ndarray
    ) -> list[np.ndarray]:
        """The sums in the cube of modes from center - reach to center +
        reach around each center, tile by tile for a large cube: one
        transform of the whole cube when it fits in one tile."""
        strength = np.ascontiguousarray(strength, dtype=np.float64)
        reach = np.asarray(reach, dtype=np.int64)
        cubes = []
        for center in centers:
            tiles = list(itertools.product(*(_spans(-int(m), int(m)) for m in reach)))
            if len(tiles) == 1:
                cubes.append(self.__window(strength, center, reach))
                continue
            cube = np.empty(tuple(2 * reach + 1), dtype=np.complex128)
            for spans in tiles:
                first = np.array([f for f, _ in spans])
                last = np.array([g for _, g in spans])
                middle = (first + last) // 2
                half = last - middle
                part = self.__window(strength, center + middle, half)
                start = first - (middle - half)
                cube[
                    tuple(
                        slice(f + m, g + m + 1) for f, g, m in zip(first, last, reach)
                    )
                ] = part[
                    tuple(
                        slice(s, s + g - f + 1) for s, f, g in zip(start, first, last)
                    )
                ]
            cubes.append(cube)
        return cubes

    def __window(
        self, strength: np.ndarray, center: np.ndarray, reach: np.ndarray
    ) -> np.ndarray:
        """The sums in one cube of modes around a center."""
        grid = np.array(
            [_smooth(max(2 * (2 * int(m) + 1), 2 * (self.width + 1))) for m in reach],
            dtype=np.int64,
        )
        offsets = [np.arange(-m, m + 1) for m in reach]
        kernel = [
            _kernel_transform(o, int(g), self.width, self.beta)
            for o, g in zip(offsets, grid)
        ]
        values = _core.analysis.es_spread(
            self.fractional,
            strength,
            np.ascontiguousarray(center, dtype=np.int64),
            grid,
            self.width,
            self.beta,
            self.report.part(),
            self.token,
        ).view(np.complex128)[..., 0]
        np.fft.fftn(values, out=values)
        cube = values[np.ix_(*(o % g for o, g in zip(offsets, grid)))]
        del values
        cube /= kernel[0][:, None, None]
        cube /= kernel[1][None, :, None]
        cube /= kernel[2][None, None, :]
        return cube
