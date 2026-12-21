# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Diffuse scattering: the intensity of the wave vectors of a periodic box
in a cube of reciprocal space, in reciprocal lattice units of its cubic
cells."""

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from mdapy.analysis._bonds import _elements
from mdapy.analysis._fourier import (
    _ON_GRID,
    _GridTransform,
    _NonUniformTransform,
    _Report,
    _tile_count,
)
from mdapy.analysis._scattering import (
    _GAUSSIAN_REACH,
    _POLARIZATIONS,
    RADIATIONS,
    PowderDiffractionResult,
    _anomalous_terms,
    _broaden,
    _finite,
    _lorentz_polarization,
)
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import _native_token
from mdapy.elements import neutron_scattering_lengths, xray_form_factors
from mdapy.errors import InvalidParameter, MissingProperty

# the symmetries the intensity can be averaged over
_SYMMETRIES = ("cubic",)

# a point given in reciprocal lattice units is on the grid of the box within
# this fraction of a step
_ON_MODE = 1e-6
_AXES = ("h", "k", "l")
# the planes of a cube reduced at once by the powder average, about 4
# million points
_SLAB = 2**22
# the powder average takes cells whose lattice constants differ by at most
# this fraction of their mean
_CUBIC = 1e-3


def _square(x: np.ndarray) -> np.ndarray:
    """|x|², real or complex."""
    return x.real**2 + x.imag**2 if np.iscomplexobj(x) else x**2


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
    radiation : str or None
        ``"xray"``, ``"neutron"``, or None for weights given for every
        element.
    amplitudes : dict of str to numpy.ndarray or None
        (len(h), len(k), len(l)) complex128 sum of exp(i q . r_j) over the
        atoms j of each element at each point, over the square root of the
        number of atoms, with ``partials=True``; None otherwise.
    subtract_mean : bool
        Whether the mean weight was subtracted from each atom's, leaving out
        the Bragg peaks of the average lattice.
    laue : bool
        Whether the intensity is in Laue units.
    """

    h: np.ndarray
    k: np.ndarray
    l: np.ndarray  # noqa: E741
    intensity: np.ndarray
    center: np.ndarray
    cells: np.ndarray
    a: np.ndarray
    method: str
    radiation: str | None = None
    amplitudes: dict[str, np.ndarray] | None = None
    subtract_mean: bool = True
    laue: bool = False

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

    def partial(self, s: str, t: str) -> np.ndarray:
        """The partial intensity of two elements, Re(A_s A_t*) at each point,
        A the amplitudes. The mean intensity of q and -q of a radiation
        weighs them by Re(f_s f_t*), each pair of different elements twice;
        at a single point, form factors with an imaginary part f'' add
        -Im(f_s f_t*) Im(A_s A_t*) for each pair of different elements twice.

        Parameters
        ----------
        s, t : str
            The two elements, the same for the intensity of one.

        Returns
        -------
        numpy.ndarray
            (len(h), len(k), len(l)) float64 partial intensity per atom.

        Raises
        ------
        InvalidParameter
            Without amplitudes, computed with ``partials=False``, or for an
            element not in the system.
        """
        a, b = (self.__amplitude(e) for e in (s, t))
        return a.real * b.real + a.imag * b.imag

    def powder(self, width: float | None = None) -> "PowderProfile":
        """The powder average of the cube around the origin: the mean
        intensity on spherical shells between the Bragg peaks, and the sum
        of the intensity over each family of Bragg peaks, h, k and l whole
        numbers of the same h² + k² + l², up to the outer edge of the last
        shell; for each pair of elements too, with amplitudes. The intensity
        is that of the result, without the mean or in Laue units as it was
        computed.

        Parameters
        ----------
        width : float64, optional
            Width of the shells in reciprocal lattice units, as ``radial``.
            Default one step of the grid.

        Returns
        -------
        PowderProfile
            The shells and the families of Bragg peaks.

        Raises
        ------
        InvalidParameter
            For a cube not around the origin, cells whose lattice constants
            differ by more than 1e-3 of their mean, or a width as ``radial``.
        """
        if np.any(self.center != 0):
            raise InvalidParameter(
                "the powder average needs the cube around the origin, center "
                f"(0, 0, 0), not {tuple(self.center)}"
            )
        a = np.asarray(self.a, dtype=np.float64)
        if a.max() - a.min() > _CUBIC * a.mean():
            raise InvalidParameter(
                "the powder average needs cubic cells, one lattice constant, "
                f"not a = ({a[0]:.6g}, {a[1]:.6g}, {a[2]:.6g}) Å: "
                "PowderDiffraction takes any box"
            )
        width = self.__width(width)
        reach = self.__reach()
        which, middle = _bins(self.__offsets(), width, reach)
        count = len(middle)
        whole = [
            np.rint(x * n).astype(np.int64) % n == 0
            for x, n in zip((self.h, self.k, self.l), self.cells)
        ]
        on = whole[0][:, None, None] & whole[1][None, :, None] & whole[2][None, None, :]
        # the points between the Bragg peaks in each shell, the rest in a
        # last bin left out
        which[on | (which < 0)] = count
        counts = np.bincount(which.ravel(), minlength=count + 1)[:count]
        # the Bragg peaks by h² + k² + l², up to the outer edge of the last
        # shell, within which no h, k or l reaches beyond the cube
        index = np.flatnonzero(on)
        point = np.unravel_index(index, on.shape)
        squared = sum(
            np.rint(x[i]) ** 2 for x, i in zip((self.h, self.k, self.l), point)
        ).astype(np.int64)
        kept = (squared > 0) & (np.sqrt(squared) / width <= count + 1e-9)
        index, squared = index[kept], squared[kept]
        families, family, multiplicity = np.unique(
            squared, return_inverse=True, return_counts=True
        )

        def shells(values) -> np.ndarray:
            """The mean on each shell of the values that values(i, j) gives
            for planes i to j of the cube, a few planes at a time."""
            sums = np.zeros(count + 1)
            slab = max(1, _SLAB // (which.shape[1] * which.shape[2]))
            for i in range(0, which.shape[0], slab):
                j = min(i + slab, which.shape[0])
                sums += np.bincount(
                    which[i:j].ravel(), values(i, j).ravel(), minlength=count + 1
                )
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(counts > 0, sums[:count] / counts, np.nan)

        diffuse = shells(lambda i, j: self.intensity[i:j])
        bragg = np.bincount(
            family, self.intensity.ravel()[index], minlength=len(families)
        )
        partial_diffuse = partial_bragg = None
        if self.amplitudes is not None:
            partial_diffuse, partial_bragg = {}, {}
            names = list(self.amplitudes)
            for x, s in enumerate(names):
                for t in names[x:]:
                    a, b = self.amplitudes[s], self.amplitudes[t]
                    partial_diffuse[s, t] = shells(
                        lambda i, j, a=a, b=b: (
                            a[i:j].real * b[i:j].real + a[i:j].imag * b[i:j].imag
                        )
                    )
                    pa, pb = a.ravel()[index], b.ravel()[index]
                    partial_bragg[s, t] = np.bincount(
                        family,
                        pa.real * pb.real + pa.imag * pb.imag,
                        minlength=len(families),
                    )
        return PowderProfile(
            h=middle,
            diffuse=diffuse,
            counts=counts,
            families=families,
            multiplicity=multiplicity,
            bragg=bragg,
            cells=self.cells,
            a=self.a,
            radiation=self.radiation,
            subtract_mean=self.subtract_mean,
            laue=self.laue,
            partial_diffuse=partial_diffuse,
            partial_bragg=partial_bragg,
        )

    def __amplitude(self, element: str) -> np.ndarray:
        if self.amplitudes is None:
            raise InvalidParameter(
                "the result holds no amplitudes: compute it with partials=True"
            )
        if element not in self.amplitudes:
            raise InvalidParameter(
                f"no element {element!r}: the system holds {tuple(self.amplitudes)}"
            )
        return self.amplitudes[element]

    def __width(self, width: float | None) -> float:
        if width is None:
            return 1.0 / float(self.cells.min())
        if not (_finite(width) and width > 0):
            raise InvalidParameter(
                f"width must be a positive finite number, not {width!r}"
            )
        return float(width)


@dataclass(frozen=True)
class PowderProfile(Result):
    """The powder average of the intensity in a cube of reciprocal space
    around the origin: its mean on spherical shells between the Bragg
    peaks, and its sum over each family of Bragg peaks.

    Attributes
    ----------
    h : numpy.ndarray
        (bins,) float64 middle of each shell, its distance |h| from the
        origin in reciprocal lattice units.
    diffuse : numpy.ndarray
        (bins,) float64 mean intensity per atom of the points of each shell
        that are not Bragg peaks, NaN in shells without such points.
    counts : numpy.ndarray
        (bins,) int64 number of those points.
    families : numpy.ndarray
        (F,) int64 h² + k² + l² of each family of Bragg peaks, h, k and l
        whole numbers, increasing, up to the outer edge of the last shell.
    multiplicity : numpy.ndarray
        (F,) int64 number of the Bragg peaks of each family.
    bragg : numpy.ndarray
        (F,) float64 sum of the intensity per atom over the Bragg peaks of
        each family.
    cells : numpy.ndarray
        (3,) int64 cubic cells of the box along x, y and z: a volume of one
        r.l.u.³ holds their product of points.
    a : numpy.ndarray
        (3,) float64 lattice constant along x, y and z in Å.
    radiation : str or None
        ``"xray"``, ``"neutron"``, or None for weights given for every
        element.
    subtract_mean : bool
        Whether the intensity is without the mean weight, as the diffuse
        scattering was computed; the partial profiles are always the full
        intensity.
    laue : bool
        Whether the intensity is in Laue units.
    partial_diffuse : dict or None
        (bins,) float64 the ``diffuse`` of the partial intensity of each pair
        of elements ``(s, t)``, ``s`` not after ``t`` by atomic number, with
        amplitudes; None otherwise.
    partial_bragg : dict or None
        (F,) float64 the ``bragg`` of the partial intensity of each pair.
    """

    h: np.ndarray
    diffuse: np.ndarray
    counts: np.ndarray
    families: np.ndarray
    multiplicity: np.ndarray
    bragg: np.ndarray
    cells: np.ndarray
    a: np.ndarray
    radiation: str | None = None
    subtract_mean: bool = True
    laue: bool = False
    partial_diffuse: dict[tuple[str, str], np.ndarray] | None = None
    partial_bragg: dict[tuple[str, str], np.ndarray] | None = None

    def weighted(
        self,
        radiation: str | None = None,
        *,
        weights: Mapping[str, float] | None = None,
        anomalous: Mapping[str, tuple[float, float]] | None = None,
    ) -> "PowderProfile":
        """The profile of another radiation from the partial profiles, the
        full intensity, with the Bragg peaks of the average atom and not in
        Laue units, each element weighted at the middle of each shell and of
        each family.

        Parameters
        ----------
        radiation : {"xray", "neutron"}, optional
            X-rays, weighted by the form factors of neutral atoms, or
            neutrons, by the coherent scattering lengths. Default None,
            every element weighted by ``weights``.
        weights : dict of str to float64, optional
            Weights that replace those of the radiation for some elements,
            or of all without a radiation.
        anomalous : dict of str to tuple of float64, optional
            The anomalous terms f' and f'' in electrons of some elements, as
            ``DiffuseScattering`` takes them; X-rays only.

        Returns
        -------
        PowderProfile
            The profile of the radiation, with the same partial profiles.

        Raises
        ------
        InvalidParameter
            Without partial profiles, for an unknown radiation, a weight or
            an anomalous term that is not a finite number, anomalous terms
            of neutrons or of an element with a weight, or an element without
            a weight.
        """
        if self.partial_diffuse is None or self.partial_bragg is None:
            raise InvalidParameter(
                "the profile holds no partial profiles: compute the diffuse "
                "scattering with partials=True"
            )
        weights, terms = _checked_weights(radiation, weights, anomalous)
        names = [s for s, t in self.partial_diffuse if s == t]
        a = float(np.mean(self.a))

        def factors(h: np.ndarray) -> dict[str, np.ndarray]:
            q = 2 * np.pi * h / a
            return {e: _factor(e, q, radiation, weights, terms) for e in names}

        on_shells = factors(self.h)
        on_peaks = factors(np.sqrt(self.families.astype(np.float64)))
        diffuse = np.zeros(len(self.h))
        bragg = np.zeros(len(self.families))
        # Re(f_s f_t*) alone: the -Im(f_s f_t*) Im(A_s A_t*) of f'' cancel
        # between q and -q, which each shell and family holds
        for (s, t), shell in self.partial_diffuse.items():
            both = 1.0 if s == t else 2.0
            diffuse += both * np.real(on_shells[s] * np.conj(on_shells[t])) * shell
            bragg += (
                both
                * np.real(on_peaks[s] * np.conj(on_peaks[t]))
                * self.partial_bragg[s, t]
            )
        return PowderProfile(
            h=self.h,
            diffuse=diffuse,
            counts=self.counts,
            families=self.families,
            multiplicity=self.multiplicity,
            bragg=bragg,
            cells=self.cells,
            a=self.a,
            radiation=radiation,
            subtract_mean=False,
            laue=False,
            partial_diffuse=self.partial_diffuse,
            partial_bragg=self.partial_bragg,
        )

    def pattern(
        self,
        wavelength: float = 1.5406,
        two_theta: tuple[float, float] = (10.0, 90.0),
        bins: int = 1600,
        *,
        lattice_constant: float | None = None,
        lorentz: bool = True,
        polarization: str | None = "unpolarized",
        broadening: float | None = None,
    ) -> PowderDiffractionResult:
        """The powder diffraction pattern of the profile, in the units of
        ``PowderDiffraction``: each bin of 2θ the mean intensity of its
        shell times the number of points of the box the shell holds on
        average, and each family of Bragg peaks its sum at its angle.

        Parameters
        ----------
        wavelength : float64, optional
            Wavelength in Å. Default 1.5406, Cu Kα1.
        two_theta : tuple of float64, optional
            Range of 2θ in degrees, ``(low, high)``, within 0 to 180, whose
            shells the profile holds. Default (10, 90).
        bins : int32, optional
            Number of bins of 2θ. Default 1600.
        lattice_constant : float64, optional
            The lattice constant in Å that sets the angles, |q| = 2π |h| / a,
            as a measured one; the profile and its weights stay those of the
            box. Default the mean of ``a``.
        lorentz : bool, optional
            Whether to multiply by the Lorentz factor of a powder. Default
            True.
        polarization : {"unpolarized", None}, optional
            The polarization factor of X-rays, as ``PowderDiffraction``;
            neutrons take none. Default "unpolarized".
        broadening : float64, optional
            Full width at half maximum of a Gaussian in degrees of 2θ: the
            part between the Bragg peaks spread over it as by
            ``PowderDiffraction``, and each family of Bragg peaks that
            Gaussian at its exact angle. Default None: each family in the bin
            of its angle.

        Returns
        -------
        PowderDiffractionResult
            The pattern, with its parts between and of the Bragg peaks.

        Raises
        ------
        InvalidParameter
            For a profile without the mean weight or in Laue units, a
            wavelength, number of bins, lattice constant or broadening that
            is not positive, a range of 2θ outside 0 to 180 or not
            increasing, an unknown polarization, or a range beyond the
            shells of the profile.
        """
        if self.subtract_mean or self.laue:
            raise InvalidParameter(
                "a pattern in the units of PowderDiffraction needs the full "
                "intensity: compute the diffuse scattering with "
                "subtract_mean=False, laue=False"
            )
        if not (_finite(wavelength) and wavelength > 0):
            raise InvalidParameter(f"wavelength must be positive, not {wavelength!r}")
        low, high = (float(v) for v in two_theta)
        if not 0.0 <= low < high <= 180.0:
            raise InvalidParameter(
                "two_theta must be increasing, within 0 to 180 degrees"
            )
        if not (isinstance(bins, (int, np.integer)) and bins >= 1):
            raise InvalidParameter(f"bins must be at least 1, not {bins!r}")
        if lattice_constant is not None and not (
            _finite(lattice_constant) and lattice_constant > 0
        ):
            raise InvalidParameter(
                f"lattice_constant must be positive, not {lattice_constant!r}"
            )
        if polarization not in _POLARIZATIONS:
            raise InvalidParameter(
                f"polarization must be one of {_POLARIZATIONS}, not {polarization!r}"
            )
        if broadening is not None and not (_finite(broadening) and broadening > 0):
            raise InvalidParameter(f"broadening must be positive, not {broadening!r}")
        a = float(np.mean(self.a)) if lattice_constant is None else lattice_constant
        # the outer edge of the last shell, the first from 0
        reach = float(self.h[-1] + self.h[0])
        farthest = 2 * a * math.sin(math.radians(high) / 2) / wavelength
        if farthest > reach + 1e-9:
            raise InvalidParameter(
                f"2θ = {high:g} degrees reaches |h| = {farthest:.4g} r.l.u., beyond "
                f"the shells of the profile, {reach:.4g}: compute the diffuse "
                "scattering with a larger half width"
            )
        edges = np.linspace(low, high, int(bins) + 1)
        centers = 0.5 * (edges[1:] + edges[:-1])
        step = edges[1] - edges[0]
        # the shells between the Bragg peaks, at the middle of each bin
        theta = np.radians(centers) / 2
        h = 2 * a * np.sin(theta) / wavelength
        # the mean of the shells, linear in 2θ between their middles
        sine = self.h * wavelength / (2 * a)
        full = (self.counts > 0) & (sine < 1)
        middles = np.degrees(2 * np.arcsin(sine[full]))
        mean = np.interp(centers, middles, self.diffuse[full])
        # the points of the box in a bin on average, the density of points
        # times the volume of its shell, 4π h² dh
        points = (
            float(np.prod(self.cells))
            * 4 * np.pi * h**2
            * (a / wavelength) * np.cos(theta) * np.radians(step)
        )  # fmt: skip
        factor = _lorentz_polarization(theta, lorentz, polarization, self.radiation)
        diffuse = mean * points if factor is None else mean * points * factor
        if broadening is not None:
            diffuse = _broaden(diffuse, step, broadening)
        # the families of Bragg peaks at their angles
        sine = np.sqrt(self.families.astype(np.float64)) * wavelength / (2 * a)
        seen = sine < 1
        peak_theta = np.arcsin(sine[seen])
        peak = self.bragg[seen]
        factor = _lorentz_polarization(
            peak_theta, lorentz, polarization, self.radiation
        )
        if factor is not None:
            peak = peak * factor
        angle = np.degrees(2 * peak_theta)
        if broadening is None:
            which = np.searchsorted(edges, angle, side="right") - 1
            inside = (which >= 0) & (which < len(centers))
            bragg = np.bincount(which[inside], peak[inside], len(centers))
        else:
            sigma = broadening / (2 * math.sqrt(2 * math.log(2)))
            bragg = np.zeros(len(centers))
            for at, intensity in zip(angle, peak):
                near = np.abs(centers - at) <= _GAUSSIAN_REACH * sigma
                bragg[near] += (
                    intensity
                    * np.exp(-0.5 * ((centers[near] - at) / sigma) ** 2)
                    / (sigma * math.sqrt(2 * math.pi))
                    * step
                )
        return PowderDiffractionResult(
            two_theta=centers,
            intensity=diffuse + bragg,
            wavelength=float(wavelength),
            radiation=self.radiation,
            diffuse=diffuse,
            bragg=bragg,
        )


def _checked_weights(
    radiation: str | None,
    weights: Mapping[str, float] | None,
    anomalous: Mapping[str, tuple[float, float]] | None,
) -> tuple[dict[str, float], dict[str, complex]]:
    """The weights and the anomalous terms of a radiation, checked."""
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
    terms = _anomalous_terms(anomalous, radiation, weights)
    return {e: float(w) for e, w in weights.items()}, terms


def _factor(
    element: str,
    q: np.ndarray,
    radiation: str | None,
    weights: Mapping[str, float],
    terms: Mapping[str, complex],
) -> np.ndarray:
    """The weight of an element at the wave numbers q in 1/Å: given, its
    scattering length, or its form factor with its anomalous terms."""
    if element in weights:
        return np.full(q.shape, weights[element])
    if radiation == "neutron":
        return np.full(q.shape, float(neutron_scattering_lengths([element])[0]))
    if radiation != "xray":
        raise InvalidParameter(
            f"no weight for {element}: give a radiation or a weight for it"
        )
    f = xray_form_factors([element], q.ravel())[0].reshape(q.shape)
    return f + terms[element] if element in terms else f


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
        cells along each axis; the images hold q and -q, so the average
        leaves no difference between them. Default None.
    tolerance : float64, optional
        Relative tolerance of the non-uniform transform, from 1e-14 to 0.1.
        Default 1e-6.
    anomalous : dict of str to tuple of float64, optional
        The anomalous terms f' and f'' in electrons of some elements, which
        their X-ray form factors take as f(q) + f' + i f'', so that q and
        -q may scatter differently; X-rays only, for elements without a
        weight.
    partials : bool, optional
        Whether the result keeps the amplitudes of each element, for the
        partial intensities of pairs of elements and other weights of them.
        Not with ``symmetrize``. Default False.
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
        anomalous: Mapping[str, tuple[float, float]] | None = None,
        partials: bool = False,
    ):
        if not (_finite(a) and a > 0):
            raise InvalidParameter(f"a must be a positive finite number, not {a!r}")
        weights, terms = _checked_weights(radiation, weights, anomalous)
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
        if partials and symmetrize is not None:
            raise InvalidParameter(
                "partials keeps the amplitudes of the cube, which symmetrize "
                "averages away: not both"
            )
        self.a = float(a)
        self.radiation = radiation
        self.weights = weights
        self.center = center
        self.half_width = float(half_width)
        self.subtract_mean = bool(subtract_mean)
        self.laue = bool(laue)
        self.symmetrize = symmetrize
        self.tolerance = float(tolerance)
        self.anomalous = terms
        self.partials = bool(partials)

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
        # the distinct centers up to sign: the sums of one give the other
        centers: list[np.ndarray] = []
        for _, _, image in images:
            if not any((image == c).all() or (image == -c).all() for c in centers):
                centers.append(image)
        one = len(constant) == len(elements) and not self.partials
        calls = len(centers) * (1 if one else len(elements)) * _tile_count(reach)
        report = _Report(progress, calls if not on_grid else 0)
        token = _native_token(cancel)
        if on_grid:
            transform = _GridTransform(steps, tuple(2 * cells), cancel)
        else:
            transform = _NonUniformTransform(fractional, self.tolerance, report, token)
        cubes, opposites, amplitudes = self.__intensities(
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
                    else opposites[i][::-1, ::-1, ::-1]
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
            radiation=self.radiation,
            amplitudes=amplitudes,
            subtract_mean=self.subtract_mean,
            laue=self.laue,
        )

    def __intensities(
        self, transform, centers, reach, lengths, kind, fractions, constant, elements
    ) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, np.ndarray] | None]:
        """The intensity per atom in the cube around each center, and around
        its opposite with the cube turned over, I(-c - e) at the index of e;
        with partials, the amplitudes of each element around the center."""
        atoms = len(kind)
        kept = None
        if len(constant) == len(elements) and not self.partials:
            weight = np.array([constant[t] for t in range(len(elements))])
            mean = float(fractions @ weight)
            variances = [float(fractions @ (weight - mean) ** 2)] * len(centers)
            self.__check_laue(variances, [float(fractions @ weight**2)])
            strength = weight[kind] - mean if self.subtract_mean else weight[kind]
            sums = transform(strength, centers, reach)
            amplitudes = opposites = sums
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
                # a weight that does not depend on q stays one number
                factors.append(
                    [
                        np.float64(constant[t])
                        if t in constant
                        else _factor(e, length, "xray", {}, self.anomalous)
                        for t, e in enumerate(elements)
                    ]
                )
            means = [sum(c * f for c, f in zip(fractions, row)) for row in factors]
            variances = [
                sum(c * _square(f - mean) for c, f in zip(fractions, row))
                for row, mean in zip(factors, means)
            ]
            self.__check_laue(
                variances,
                [
                    sum(c * _square(f) for c, f in zip(fractions, row))
                    for row in factors
                ],
            )
            # the transforms sum exp(-i q.r), the amplitude is that of
            # exp(i q.r): sum_t w_t T_t* at q, sum_t w_t T_t at -q, whose
            # squares are the same for real weights
            complex_weights = any(np.iscomplexobj(f) for f in factors[0])
            amplitudes = [
                np.zeros(tuple(2 * reach + 1), np.complex128) for _ in centers
            ]
            opposites = (
                [np.zeros(tuple(2 * reach + 1), np.complex128) for _ in centers]
                if complex_weights
                else amplitudes
            )
            if self.partials:
                kept = {}
            for t in range(len(elements)):
                sums = transform((kind == t).astype(np.float64), centers, reach)
                for i, part in enumerate(sums):
                    weight = (
                        factors[i][t] - means[i]
                        if self.subtract_mean
                        else factors[i][t]
                    )
                    if complex_weights:
                        amplitudes[i] += np.conj(weight) * part
                        opposites[i] += weight * part
                    else:
                        amplitudes[i] += weight * part
                if kept is not None:
                    kept[elements[t]] = np.conj(sums[0]) / math.sqrt(atoms)
        intensities, turned = [], []
        for amplitude, opposite, variance in zip(amplitudes, opposites, variances):
            intensity = (amplitude.real**2 + amplitude.imag**2) / atoms
            if self.laue:
                intensity /= variance
            intensities.append(intensity)
            if opposite is amplitude:
                turned.append(intensity)
            else:
                other = (opposite.real**2 + opposite.imag**2) / atoms
                if self.laue:
                    other /= variance
                turned.append(other)
        return intensities, turned, kept

    def __check_laue(self, variances: list[Any], scales: list[Any]) -> None:
        """Refuses Laue units for weights that are all the same, whose
        variance is zero up to rounding."""
        if self.laue and any(np.any(v <= 1e-16 * s) for v, s in zip(variances, scales)):
            raise InvalidParameter(
                "the weights of the atoms are all the same: no Laue units"
            )

    def __repr__(self) -> str:
        return f"DiffuseScattering({self.a!r}, {self.radiation!r})"
