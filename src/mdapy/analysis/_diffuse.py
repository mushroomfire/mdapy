# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Diffuse scattering: the intensity of the wave vectors of a periodic box
in a cube of reciprocal space, in reciprocal lattice units of its cubic
cells."""

import itertools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from mdapy import _core
from mdapy.analysis._bonds import _elements
from mdapy.analysis._scattering import RADIATIONS
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import _native_token
from mdapy.elements import neutron_scattering_lengths, xray_form_factors
from mdapy.errors import Cancelled, InvalidParameter, MissingProperty

# the symmetries the intensity can be averaged over
_SYMMETRIES = ("cubic",)

# atoms within this fraction of a step of the grid of half cells are on it
_ON_GRID = 1e-9
# a point given in reciprocal lattice units is on the grid of the box within
# this fraction of a step
_ON_MODE = 1e-6
_AXES = ("h", "k", "l")


def _finite(x: object) -> bool:
    """Whether x is a finite real number, not text or a bool."""
    return (
        isinstance(x, (int, float, np.integer, np.floating))
        and not isinstance(x, bool)
        and bool(np.isfinite(x))
    )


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


def _signed_permutations():
    """The 48 rotations and reflections of a cube as the permutation and the
    signs of the axes, (g v)_i = s_i v_(p_i)."""
    for p in itertools.permutations(range(3)):
        for s in itertools.product((1, -1), repeat=3):
            yield p, s


def _bins(
    offsets: tuple[np.ndarray, ...], width: float, reach: float
) -> tuple[np.ndarray, np.ndarray]:
    """The bin of each point of the cube by its distance from the center, -1
    beyond the last bin, and the centers of the bins."""
    count = int(math.floor(reach / width + 1e-9))
    if count < 1:
        raise InvalidParameter(
            f"width {width!r} is wider than the half width of the cube, {reach:.6g}"
        )
    d0, d1, d2 = np.meshgrid(*(o / width for o in offsets), indexing="ij")
    # distances of the points on the edges of the bins are whole numbers up
    # to rounding: they go to the bin above
    which = np.floor(np.sqrt(d0 * d0 + d1 * d1 + d2 * d2) + 1e-9).astype(np.int64)
    which[which >= count] = -1
    return which, (np.arange(count) + 0.5) * width


def _mean_by_bin(
    values: np.ndarray, which: np.ndarray, keep: np.ndarray, count: int
) -> np.ndarray:
    """The mean of the values in each bin, NaN in bins without points."""
    keep = keep & (which >= 0)
    total = np.bincount(which[keep], values[keep], minlength=count)
    points = np.bincount(which[keep], minlength=count)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(points > 0, total / points, np.nan)


@dataclass(frozen=True)
class DiffuseScatteringResult(Result):
    """The intensity in a cube of reciprocal space around a point.

    Attributes
    ----------
    h : numpy.ndarray
        (2 m_0 + 1,) float64 first coordinate of the points of the cube in
        reciprocal lattice units, increasing.
    k : numpy.ndarray
        (2 m_1 + 1,) float64 second coordinate.
    l : numpy.ndarray
        (2 m_2 + 1,) float64 third coordinate.
    intensity : numpy.ndarray
        (len(h), len(k), len(l)) float64 intensity per atom at each point, in
        the squared units of the weights, or in Laue units.
    center : numpy.ndarray
        (3,) float64 point at the center of the cube in reciprocal lattice
        units.
    cells : numpy.ndarray
        (3,) int64 numbers of cubic cells of the box along x, y and z; the
        points are spaced by one over them.
    a : numpy.ndarray
        (3,) float64 lattice constant along x, y and z in Å, the length of
        the box over its cells; a point (h, k, l) is the wave vector
        2π (h / a_x, k / a_y, l / a_z).
    method : str
        ``"fft"`` when the atoms sit on the grid of half cells and the sums
        are a fast Fourier transform of it, exact up to rounding;
        ``"nufft"`` otherwise, a non-uniform fast Fourier transform within
        its tolerance.
    """

    h: np.ndarray
    k: np.ndarray
    l: np.ndarray  # noqa: E741
    intensity: np.ndarray
    center: np.ndarray
    cells: np.ndarray
    a: np.ndarray
    method: str

    def __offsets(self) -> tuple[np.ndarray, ...]:
        return tuple(x - c for x, c in zip((self.h, self.k, self.l), self.center))

    def __reach(self) -> float:
        return float(
            min(x[-1] - c for x, c in zip((self.h, self.k, self.l), self.center))
        )

    def at(self, h: float, k: float, l: float) -> float:  # noqa: E741
        """The intensity at a point of the cube.

        Parameters
        ----------
        h, k, l : float64
            The point in reciprocal lattice units.

        Returns
        -------
        float64
            The intensity there.

        Raises
        ------
        InvalidParameter
            For a point outside the cube or not on its grid.
        """
        index = []
        for name, axis, value, n in zip(
            _AXES, (self.h, self.k, self.l), (h, k, l), self.cells
        ):
            step = (float(value) - axis[0]) * n
            i = round(step)
            if not (abs(step - i) <= _ON_MODE and 0 <= i < len(axis)):
                raise InvalidParameter(
                    f"{name} = {value!r} is not on the grid of the cube, from "
                    f"{axis[0]:.6g} to {axis[-1]:.6g} in steps of 1/{n}"
                )
            index.append(i)
        return float(self.intensity[tuple(index)])

    def section(self, axis: str, value: float) -> np.ndarray:
        """The intensity on a plane of the cube normal to an axis.

        Parameters
        ----------
        axis : {"h", "k", "l"}
            The axis normal to the plane.
        value : float64
            The coordinate of the plane along it in reciprocal lattice units,
            on the grid of the cube.

        Returns
        -------
        numpy.ndarray
            (2D) float64 intensity over the other two axes in order, as
            ``h`` by ``k`` for ``axis="l"``.

        Raises
        ------
        InvalidParameter
            For an unknown axis or a plane outside the cube or not on its
            grid.
        """
        if axis not in _AXES:
            raise InvalidParameter(f"axis must be one of {_AXES}, not {axis!r}")
        e = _AXES.index(axis)
        coordinates = (self.h, self.k, self.l)[e]
        step = (float(value) - coordinates[0]) * self.cells[e]
        i = round(step)
        if not (abs(step - i) <= _ON_MODE and 0 <= i < len(coordinates)):
            raise InvalidParameter(
                f"{axis} = {value!r} is not on the grid of the cube, from "
                f"{coordinates[0]:.6g} to {coordinates[-1]:.6g} in steps of "
                f"1/{self.cells[e]}"
            )
        return np.take(self.intensity, i, axis=e)

    def radial(self, width: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The mean intensity on spherical shells around the center.

        Parameters
        ----------
        width : float64, optional
            Width of the shells in reciprocal lattice units, the first from
            the center; they reach the half width of the cube. Default one
            step of the grid, one over the fewest cells along an axis.

        Returns
        -------
        distance : numpy.ndarray
            (bins,) float64 middle of each shell, its distance from the
            center in reciprocal lattice units.
        intensity : numpy.ndarray
            (bins,) float64 mean intensity of the points in each shell, NaN
            in shells without points.

        Raises
        ------
        InvalidParameter
            For a width that is not positive or wider than half the cube.
        """
        width = self.__width(width)
        which, middle = _bins(self.__offsets(), width, self.__reach())
        keep = np.ones(which.shape, dtype=bool)
        return middle, _mean_by_bin(self.intensity, which, keep, len(middle))

    def directional(
        self,
        directions: ArrayLike,
        within: float = 15.0,
        width: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The mean intensity on spherical shells around the center along
        some directions: of the points whose offset from the center is
        within an angle of one of the directions or its opposite.

        Parameters
        ----------
        directions : array_like
            (3,) or (D, 3) float64 directions in reciprocal lattice units,
            as (1, 1, 0).
        within : float64, optional
            The angle from a direction in degrees, from 0 to 90. Default 15.
        width : float64, optional
            Width of the shells, as ``radial``.

        Returns
        -------
        distance : numpy.ndarray
            (bins,) float64 middle of each shell in reciprocal lattice units.
        intensity : numpy.ndarray
            (bins,) float64 mean intensity of the points of each shell along
            the directions, NaN in shells without such points.

        Raises
        ------
        InvalidParameter
            For a zero or malformed direction, an angle outside 0 to 90
            degrees, or a width as ``radial``.
        """
        directions = np.asarray(directions, dtype=np.float64)
        if directions.ndim == 1:
            directions = directions[None, :]
        if directions.ndim != 2 or directions.shape[1] != 3 or len(directions) == 0:
            raise InvalidParameter("directions must be (3,) or (D, 3) numbers")
        lengths = np.linalg.norm(directions, axis=1)
        if not (np.isfinite(directions).all() and (lengths > 0).all()):
            raise InvalidParameter("directions must be finite and not zero")
        if not (_finite(within) and 0 < within <= 90):
            raise InvalidParameter(
                f"within must be above 0 and at most 90 degrees, not {within!r}"
            )
        width = self.__width(width)
        offsets = self.__offsets()
        which, middle = _bins(offsets, width, self.__reach())
        d = np.stack(np.meshgrid(*offsets, indexing="ij"), axis=-1)
        distance = np.sqrt((d * d).sum(axis=-1))
        cosine = np.abs(d @ (directions / lengths[:, None]).T)  # (..., D)
        limit = math.cos(math.radians(within))
        with np.errstate(invalid="ignore"):
            keep = (cosine > limit * distance[..., None]).any(axis=-1) & (distance > 0)
        return middle, _mean_by_bin(self.intensity, which, keep, len(middle))

    def __width(self, width: float | None) -> float:
        if width is None:
            return 1.0 / float(self.cells.min())
        if not (_finite(width) and width > 0):
            raise InvalidParameter(
                f"width must be a positive finite number, not {width!r}"
            )
        return float(width)


class DiffuseScattering:
    """The intensity of the wave vectors of a periodic box in a cube of
    reciprocal space around a point, the diffuse scattering of a crystal
    between and around its Bragg peaks: of X-rays, neutrons or weights given
    for the elements, as +1 and -1 for two kinds of atoms of an order.

    The box holds whole cubic cells along x, y and z, and the wave vectors
    of the box are the points of a grid in reciprocal lattice units, spaced
    by one over the cells along each axis. With the atoms on the grid of
    half cells, as in a crystal without displacements, the sums over the
    atoms are a fast Fourier transform of that grid; otherwise a non-uniform
    fast Fourier transform within a tolerance.

    Parameters
    ----------
    a : float64
        The lattice constant in Å, approximate: the box holds the whole
        number of cubic cells nearest its length over a along each axis.
    radiation : {"xray", "neutron"}, optional
        What scatters: X-rays, weighted by the form factors of neutral atoms
        at the length of each wave vector, or neutrons, by the coherent
        scattering lengths of the natural elements. Default None, every
        element weighted by ``weights``.
    weights : dict of str to float64, optional
        Weights that replace those of the radiation for some elements, or of
        all without a radiation.
    center : array_like, optional
        (3,) float64 point at the center of the cube in reciprocal lattice
        units, on the grid: times the cells along each axis a whole number.
        Default (0, 0, 0).
    half_width : float64, optional
        Half the edge of the cube in reciprocal lattice units: along each
        axis it reaches the whole number of steps nearest half_width times
        the cells. Default 0.5.
    subtract_mean : bool, optional
        Whether the mean weight of the atoms is subtracted from each, which
        leaves the scattering of their differences, without the Bragg peaks
        of the average atom. Default True.
    laue : bool, optional
        Whether the intensity is in Laue units, over the variance of the
        weights of the atoms: 1 for atoms of random kinds on the sites.
        Default False.
    symmetrize : {"cubic"}, optional
        Average the intensity at each point over its images by the 48
        rotations and reflections of a cube, which needs the same number of
        cells along each axis. Default None.
    tolerance : float64, optional
        Relative tolerance of the non-uniform transform, from 1e-14 to 0.1.
        Default 1e-6.
    """

    def __init__(
        self,
        a: float,
        radiation: str | None = None,
        *,
        weights: Mapping[str, float] | None = None,
        center: ArrayLike = (0.0, 0.0, 0.0),
        half_width: float = 0.5,
        subtract_mean: bool = True,
        laue: bool = False,
        symmetrize: str | None = None,
        tolerance: float = 1e-6,
    ):
        if not (_finite(a) and a > 0):
            raise InvalidParameter(f"a must be a positive finite number, not {a!r}")
        if radiation is not None and radiation not in RADIATIONS:
            raise InvalidParameter(
                f"radiation must be one of {RADIATIONS} or None, not {radiation!r}"
            )
        weights = dict(weights or {})
        for element, weight in weights.items():
            if not _finite(weight):
                raise InvalidParameter(
                    f"the weight of {element!r} must be a finite number, not {weight!r}"
                )
        center = np.asarray(center, dtype=np.float64)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise InvalidParameter("center must be three finite numbers")
        if not (_finite(half_width) and half_width > 0):
            raise InvalidParameter(
                f"half_width must be a positive finite number, not {half_width!r}"
            )
        if symmetrize is not None and symmetrize not in _SYMMETRIES:
            raise InvalidParameter(
                f"symmetrize must be one of {_SYMMETRIES} or None, not {symmetrize!r}"
            )
        if not (_finite(tolerance) and 1e-14 <= tolerance <= 0.1):
            raise InvalidParameter(
                f"tolerance must be from 1e-14 to 0.1, not {tolerance!r}"
            )
        self.a = float(a)
        self.radiation = radiation
        self.weights = {e: float(w) for e, w in weights.items()}
        self.center = center
        self.half_width = float(half_width)
        self.subtract_mean = bool(subtract_mean)
        self.laue = bool(laue)
        self.symmetrize = symmetrize
        self.tolerance = float(tolerance)

    def compute(
        self,
        system: System,
        *,
        progress: Any = None,
        cancel: Any = None,
    ) -> DiffuseScatteringResult:
        """The intensity of a system.

        Parameters
        ----------
        system : System
            The atoms, with an ``element`` column, in a box periodic along x,
            y and z and with its edges along them.

        Returns
        -------
        DiffuseScatteringResult
            The intensity in the cube.

        Raises
        ------
        MissingProperty
            Without an ``element`` column.
        InvalidParameter
            For no atoms, an element without a weight, a box that is not
            periodic or not along x, y and z, a center not on the grid of
            the box, cubic symmetry with different numbers of cells along
            the axes, or weights that are all the same in Laue units.
        """
        if len(system) == 0:
            raise InvalidParameter("the system has no atoms")
        found = _elements(system)
        if found is None:
            raise MissingProperty("DiffuseScattering needs the element column")
        elements, kind = found
        box = system.box
        if not box.is_orthogonal:
            raise InvalidParameter("the box must have its edges along x, y and z")
        if not box.pbc.all():
            raise InvalidParameter("the box must be periodic along x, y and z")
        lengths = np.diag(box.matrix).astype(np.float64)
        cells = np.rint(lengths / self.a).astype(np.int64)
        if (cells < 1).any():
            raise InvalidParameter(
                f"the box {lengths} Å holds no cubic cell of a = {self.a} Å"
            )
        modes = self.center * cells
        center = np.rint(modes).astype(np.int64)
        if (np.abs(modes - center) > _ON_MODE).any():
            raise InvalidParameter(
                f"center {tuple(self.center)} is not on the grid of the box: "
                f"times the cells {tuple(cells)} it must give whole numbers"
            )
        if self.symmetrize == "cubic" and not (cells == cells[0]).all():
            raise InvalidParameter(
                f"cubic symmetry needs the same number of cells along each axis, "
                f"not {tuple(cells)}"
            )
        reach = np.rint(self.half_width * cells).astype(np.int64)
        fractions = np.bincount(kind, minlength=len(elements)) / len(kind)
        constant = {}
        for t, e in enumerate(elements):
            if e in self.weights:
                constant[t] = self.weights[e]
            elif self.radiation == "neutron":
                constant[t] = float(neutron_scattering_lengths([e])[0])
            elif self.radiation != "xray":
                raise InvalidParameter(
                    f"no weight for {e}: give a radiation or a weight for it"
                )
        fractional = (np.asarray(system["positions"]) - box.origin) / lengths
        steps = fractional * (2 * cells)
        on_grid = bool(np.abs(steps - np.rint(steps)).max() <= _ON_GRID)
        if self.symmetrize == "cubic":
            images = [
                (p, s, np.array([s[i] * center[p[i]] for i in range(3)]))
                for p, s in _signed_permutations()
            ]
        else:
            images = [((0, 1, 2), (1, 1, 1), center)]
        # the distinct centers up to sign: I(-q) = I(q) for real weights
        centers: list[np.ndarray] = []
        for _, _, image in images:
            if not any((image == c).all() or (image == -c).all() for c in centers):
                centers.append(image)
        calls = len(centers) * (1 if len(constant) == len(elements) else len(elements))
        report = _Report(progress, calls if not on_grid else 0)
        token = _native_token(cancel)
        if on_grid:
            transform = _GridTransform(steps, cells, cancel)
        else:
            transform = _NonUniformTransform(fractional, self.tolerance, report, token)
        cubes = self.__intensities(
            transform, centers, reach, lengths, kind, fractions, constant, elements
        )
        if self.symmetrize == "cubic":
            intensity = np.zeros(tuple(2 * reach + 1))
            for p, s, image in images:
                i = next(
                    j
                    for j, c in enumerate(centers)
                    if (image == c).all() or (image == -c).all()
                )
                # the cube around this image, I(image + e) at the index of e
                cube = (
                    cubes[i]
                    if (image == centers[i]).all()
                    else cubes[i][::-1, ::-1, ::-1]
                )
                flips = tuple(axis for axis in range(3) if s[axis] < 0)
                if flips:
                    cube = np.flip(cube, axis=flips)
                intensity += np.transpose(cube, np.argsort(p))
            intensity /= len(images)
        else:
            intensity = cubes[0]
        report.finish()
        h, k, l = (  # noqa: E741
            (center[e] + np.arange(-reach[e], reach[e] + 1)) / cells[e]
            for e in range(3)
        )
        return DiffuseScatteringResult(
            h=h,
            k=k,
            l=l,
            intensity=intensity,
            center=center / cells,
            cells=cells,
            a=lengths / cells,
            method="fft" if on_grid else "nufft",
        )

    def __intensities(
        self, transform, centers, reach, lengths, kind, fractions, constant, elements
    ) -> list[np.ndarray]:
        """The intensity per atom in the cube around each center."""
        if len(constant) == len(elements):
            weight = np.array([constant[t] for t in range(len(elements))])
            mean = float(fractions @ weight)
            variances = [float(fractions @ (weight - mean) ** 2)] * len(centers)
            self.__check_laue(variances, [float(fractions @ weight**2)])
            strength = weight[kind] - mean if self.subtract_mean else weight[kind]
            amplitudes = transform(strength, centers, reach)
        else:
            # the weight of each element at the length of each wave vector
            factors = []
            for center in centers:
                q = np.meshgrid(
                    *(
                        2 * np.pi * (center[e] + np.arange(-m, m + 1)) / lengths[e]
                        for e, m in enumerate(reach)
                    ),
                    indexing="ij",
                    sparse=True,
                )
                length = np.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2)
                factors.append(
                    [
                        np.full(length.shape, constant[t])
                        if t in constant
                        else xray_form_factors([e], length.ravel())[0].reshape(
                            length.shape
                        )
                        for t, e in enumerate(elements)
                    ]
                )
            means = [sum(c * f for c, f in zip(fractions, row)) for row in factors]
            variances = [
                sum(c * (f - mean) ** 2 for c, f in zip(fractions, row))
                for row, mean in zip(factors, means)
            ]
            self.__check_laue(
                variances,
                [sum(c * f * f for c, f in zip(fractions, row)) for row in factors],
            )
            amplitudes = [
                np.zeros(tuple(2 * reach + 1), np.complex128) for _ in centers
            ]
            for t in range(len(elements)):
                sums = transform((kind == t).astype(np.float64), centers, reach)
                for i, part in enumerate(sums):
                    weight = (
                        factors[i][t] - means[i]
                        if self.subtract_mean
                        else factors[i][t]
                    )
                    amplitudes[i] += weight * part
        intensities = []
        for amplitude, variance in zip(amplitudes, variances):
            intensity = (amplitude.real**2 + amplitude.imag**2) / len(kind)
            if self.laue:
                intensity /= variance
            intensities.append(intensity)
        return intensities

    def __check_laue(self, variances: list[Any], scales: list[Any]) -> None:
        """Refuses Laue units for weights that are all the same, whose
        variance is zero up to rounding."""
        if self.laue and any(np.any(v <= 1e-16 * s) for v, s in zip(variances, scales)):
            raise InvalidParameter(
                "the weights of the atoms are all the same: no Laue units"
            )

    def __repr__(self) -> str:
        return f"DiffuseScattering({self.a!r}, {self.radiation!r})"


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
    """The sums over atoms on the grid of half cells, from a fast Fourier
    transform of the grid: exact at every wave vector of the box."""

    def __init__(self, steps: np.ndarray, cells: np.ndarray, cancel: Any):
        self.cancel = cancel
        self.shape = tuple(int(n) for n in 2 * cells)
        site = np.rint(steps).astype(np.int64) % np.array(self.shape)
        self.flat = np.ravel_multi_index(tuple(site.T), self.shape)

    def __call__(
        self, strength: np.ndarray, centers: list[np.ndarray], reach: np.ndarray
    ) -> list[np.ndarray]:
        if self.cancel is not None and self.cancel.cancelled:
            raise Cancelled("the diffuse scattering was cancelled")
        size = math.prod(self.shape)
        grid = np.bincount(self.flat, strength, minlength=size).reshape(self.shape)
        half = np.fft.rfftn(grid)
        del grid
        # the transform of a real grid: F(-k) is the conjugate of F(k), and
        # the last axis holds the modes from 0 to half the grid
        cubes = []
        for center in centers:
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
            cubes.append(cube)
        return cubes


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
        grid = np.array(
            [_smooth(max(2 * (2 * int(m) + 1), 2 * (self.width + 1))) for m in reach],
            dtype=np.int64,
        )
        offsets = [np.arange(-m, m + 1) for m in reach]
        kernel = [
            _kernel_transform(o, int(g), self.width, self.beta)
            for o, g in zip(offsets, grid)
        ]
        strength = np.ascontiguousarray(strength, dtype=np.float64)
        cubes = []
        for center in centers:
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
            cubes.append(cube)
        return cubes
