# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The lens of the microscope: its aberrations, its aperture and how coherent
its illumination is."""

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from mdapy.analysis._scattering import _electron_wavelength, _finite
from mdapy.errors import InvalidParameter

# the tails of the Gaussians of the illumination beyond this many standard
# deviations, and what the sum over points in place of the integral leaves,
# are about 1e-3
_REACH = 3.3
_MARGIN = 3.7
# the most images that one partially coherent image is summed from
_MOST_IMAGES = 20000


def _nodes(phase: float) -> tuple[np.ndarray, np.ndarray]:
    """Points, in standard deviations, and weights of an integral over a
    Gaussian of a function whose phase changes by up to phase over a standard
    deviation: evenly spaced, so close that what the sum folds back is small."""
    step = 2.0 * math.pi / (phase + _MARGIN)
    half = math.ceil(_REACH / step)
    if 2 * half + 1 > _MOST_IMAGES:
        raise _too_many()
    x = np.arange(-half, half + 1) * min(step, _REACH / half)
    w = np.exp(-0.5 * x * x)
    return x, w / w.sum()


def _too_many() -> InvalidParameter:
    return InvalidParameter(
        "the waves go so far out of phase over the spreads of the focus and of the "
        f"angle that an image needs more than {_MOST_IMAGES} coherent ones: give the "
        "lens a smaller aperture"
    )


@dataclass(frozen=True)
class Lens:
    """The lens that forms an image, or the probe of a convergent beam.

    Parameters
    ----------
    defocus : float64 or "scherzer", optional
        How far the focus lies before the exit surface of the sample, in Å:
        positive for underfocus. "scherzer" takes 1.2 sqrt(C λ) with C the
        spherical aberration. Default 0.
    spherical : float64, optional
        The spherical aberration of third order, C_S or C30, in Å (1 mm = 1e7
        Å). Default 0.
    aperture : float64, optional
        The semi-angle of the aperture in mrad, for a probe the semi-angle of
        convergence. Default None, no aperture.
    focal_spread : float64, optional
        The standard deviation of the focus in Å, from the spread of the energy
        of the electrons and the noise of the lens. Default 0.
    angular_spread : float64, optional
        The standard deviation of the angle of the illumination in mrad along
        each direction. Default 0.
    aberrations : dict of str to tuple of float64, optional
        Further aberrations C_nm of the wave front by name, up to n = 5, each a
        coefficient in Å and an angle in degrees: "C12", twofold astigmatism;
        "C21", coma; "C23", threefold astigmatism; "C50", spherical aberration
        of fifth order. Default none.

    Raises
    ------
    InvalidParameter
        For a number that is not finite, a negative spread or an aperture not
        above 0, "scherzer" without a positive spherical aberration, or an
        unknown aberration.
    """

    defocus: float | str = 0.0
    spherical: float = 0.0
    aperture: float | None = None
    focal_spread: float = 0.0
    angular_spread: float = 0.0
    aberrations: Mapping[str, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self):
        for name in ("spherical", "focal_spread", "angular_spread"):
            value = getattr(self, name)
            if not _finite(value) or (name != "spherical" and value < 0):
                raise InvalidParameter(
                    f"{name} must be a finite number"
                    f"{'' if name == 'spherical' else ' of at least 0'}, not {value!r}"
                )
        if isinstance(self.defocus, str):
            if self.defocus != "scherzer" or not self.spherical > 0:
                raise InvalidParameter(
                    'defocus must be a number or "scherzer", which needs a positive '
                    f"spherical aberration, not {self.defocus!r}"
                )
        elif not _finite(self.defocus):
            raise InvalidParameter(f"defocus must be finite, not {self.defocus!r}")
        if self.aperture is not None and not (
            _finite(self.aperture) and self.aperture > 0
        ):
            raise InvalidParameter(f"aperture must be positive, not {self.aperture!r}")
        for name, value in self.aberrations.items():
            match = re.fullmatch(r"C([1-5])([0-6])", str(name))
            n, m = (int(match[1]), int(match[2])) if match else (0, 9)
            if m > n + 1 or (n + 1 - m) % 2 or name in ("C10", "C30"):
                raise InvalidParameter(
                    f"{name!r} is no aberration: C_nm with n up to 5, m up to n + 1 and "
                    "n + m odd, such as C12, C21 or C50; C10 is given as -defocus and "
                    "C30 as spherical"
                )
            try:
                size, angle = value
            except (TypeError, ValueError):
                size = angle = math.nan
            if not (_finite(size) and _finite(angle)):
                raise InvalidParameter(
                    f"{name} must be a coefficient in Å and an angle in degrees, not "
                    f"{value!r}"
                )

    def _table(self, wavelength: float) -> np.ndarray:
        """(terms, 4) float64: n, m, the coefficient in Å and the angle in
        radians of every aberration, the focus the first."""
        defocus = self.defocus
        if isinstance(defocus, str):
            defocus = 1.2 * math.sqrt(self.spherical * wavelength)
        rows = [(1, 0, -defocus, 0.0), (3, 0, self.spherical, 0.0)]
        for name, (size, angle) in self.aberrations.items():
            rows.append((int(name[1]), int(name[2]), size, math.radians(angle)))
        return np.array(rows, dtype=np.float64)

    def _cutoff(self, wavelength: float) -> float:
        """The largest wave that passes the aperture in 1/Å."""
        return math.inf if self.aperture is None else 1e-3 * self.aperture / wavelength

    def phase(self, kx, ky, voltage: float) -> np.ndarray:
        """The phase shift χ of the aberrations, exp(-iχ) for a wave.

        Parameters
        ----------
        kx, ky : float64 or array_like
            The wave perpendicular to the axis in 1/Å as 1/d, without the factor
            2π.
        voltage : float64
            Accelerating voltage in kV.

        Returns
        -------
        numpy.ndarray
            The phase in radians, float64, in the shape of kx and ky together.
        """
        wavelength = _electron_wavelength(voltage)
        w = wavelength * (np.asarray(kx, np.float64) + 1j * np.asarray(ky, np.float64))
        r2 = np.abs(w) ** 2
        total = np.zeros(w.shape)
        for n, m, size, angle in self._table(wavelength):
            power = (w * np.exp(-1j * angle)) ** int(m)
            total = total + size / (n + 1) * r2 ** ((n + 1 - m) / 2) * power.real
        return 2.0 * np.pi / wavelength * total

    def contrast_transfer(self, k, voltage: float) -> np.ndarray:
        """How strongly a weak phase shift of the sample shows in the image, along
        x: sin χ within the aperture, damped by the spreads of the focus and of
        the angle to first order in the angle.

        Parameters
        ----------
        k : array_like
            Waves in 1/Å as 1/d, without the factor 2π.
        voltage : float64
            Accelerating voltage in kV.

        Returns
        -------
        numpy.ndarray
            float64 in the shape of k, from -1 to 1. A phase φ cos(2πkx) of the
            exit wave gives an image 1 + 2 φ T cos(2πkx), T this function, for
            aberrations even in k.
        """
        wavelength = _electron_wavelength(voltage)
        k = np.asarray(k, dtype=np.float64)
        zero = np.zeros_like(k)
        step = 1e-5
        slope = [
            (
                self.phase(k + dx, zero + dy, voltage)
                - self.phase(k - dx, zero - dy, voltage)
            )
            / (2 * step)
            for dx, dy in ((step, 0.0), (0.0, step))
        ]
        angle = 1e-3 * self.angular_spread / wavelength
        focus = np.pi * wavelength * k * k * self.focal_spread
        damping = np.exp(-0.5 * (focus**2 + angle**2 * (slope[0] ** 2 + slope[1] ** 2)))
        inside = np.abs(k) <= self._cutoff(wavelength)
        return np.sin(self.phase(k, zero, voltage)) * damping * inside

    def _illumination(self, k_max: float, voltage: float) -> np.ndarray:
        """(points, 4) float64: the weight, the shift of C10 in Å and the wave in
        1/Å of each image whose sum is that of a partially coherent beam, for
        waves up to k_max."""
        wavelength = _electron_wavelength(voltage)
        k = min(k_max, self._cutoff(wavelength))
        focus, focus_weights = np.zeros(1), np.ones(1)
        if self.focal_spread > 0:
            focus, focus_weights = _nodes(
                math.pi * wavelength * self.focal_spread * k * k
            )
        angle, angle_weights = np.zeros((1, 2)), np.ones(1)
        if self.angular_spread > 0:
            spread = 1e-3 * self.angular_spread / wavelength
            r = np.linspace(0.0, k, 200)[:, None]
            phi = np.linspace(0.0, 2 * np.pi, 48, endpoint=False)
            phase = self.phase(r * np.cos(phi), r * np.sin(phi), voltage)
            slope = np.abs(np.diff(phase, axis=0)).max() / (r[1, 0] - r[0, 0])
            # two waves at opposite sides turn against one another
            x, w = _nodes(2.0 * slope * spread)
            if len(x) ** 2 * len(focus) > 2 * _MOST_IMAGES:
                raise _too_many()
            weights = np.outer(w, w)
            kept = weights >= math.exp(-0.5 * _REACH**2) * weights.max()
            angle = spread * np.stack(np.meshgrid(x, x), axis=-1)[kept]
            angle_weights = weights[kept] / weights[kept].sum()
        count = len(focus) * len(angle)
        table = np.empty((count, 4))
        table[:, 0] = np.outer(focus_weights, angle_weights).ravel()
        table[:, 1] = np.repeat(self.focal_spread * focus, len(angle))
        table[:, 2:] = np.tile(angle, (len(focus), 1))
        return table
