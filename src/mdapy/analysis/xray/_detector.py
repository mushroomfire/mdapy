# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""A flat detector: where its pixels are and what they see."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mdapy.analysis._scattering import _finite
from mdapy.analysis.xray._beam import XrayBeam
from mdapy.core.result import Result
from mdapy.errors import InvalidParameter


@dataclass(frozen=True)
class DetectorAngles(Result):
    """What the centers of the pixels of a detector see.

    Attributes
    ----------
    q : numpy.ndarray
        (Y, X) float64 wave number of the scattering in 1/Å, 4π sin(θ) / λ.
    two_theta : numpy.ndarray
        (Y, X) float64 angle from the beam in degrees.
    azimuth : numpy.ndarray
        (Y, X) float64 angle about the beam from x towards y in degrees, -180 to 180.
    solid_angle : numpy.ndarray
        (Y, X) float64 solid angle of each pixel in steradians.
    """

    q: np.ndarray
    two_theta: np.ndarray
    azimuth: np.ndarray
    solid_angle: np.ndarray


class FlatDetector:
    """A flat detector of square or rectangular pixels.

    Without ``tilt`` and ``rotation`` it stands across the beam behind the sample, its
    columns along x and its rows along y of the beam (``XrayBeam``). The pixel (0, 0) is
    at the smallest x and y, the lower left corner seen from the sample, and a picture
    is indexed [row, column]. Coordinates in pixels are those of centers: pixel (0, 0)
    covers -0.5 to 0.5.

    Parameters
    ----------
    distance : float64
        Distance from the sample to the plane of the detector in mm, along the
        perpendicular.
    pixel : float64 or tuple of float64
        Size of a pixel in mm, one for both axes or those along x and y.
    shape : tuple of int32
        Numbers of rows and of columns.
    center : tuple of float64, optional
        Column and row, in pixels, of the point nearest to the sample; the beam meets it
        without ``tilt``. Default the middle.
    tilt : tuple of float64, optional
        Angles in degrees by which the detector is turned about the sample: up, towards
        y, and then to the right, towards x. (0, 90) is a detector beside the sample.
        Default (0, 0).
    rotation : float64, optional
        Angle in degrees by which the detector is turned in its plane about ``center``,
        from x towards y, before ``tilt``. Default 0.

    Raises
    ------
    InvalidParameter
        For a value out of its range.
    """

    def __init__(
        self,
        distance: float,
        pixel: float | Sequence[float],
        shape: tuple[int, int],
        *,
        center: Sequence[float] | None = None,
        tilt: Sequence[float] = (0.0, 0.0),
        rotation: float = 0.0,
    ):
        if not (_finite(distance) and distance > 0):
            raise InvalidParameter(f"distance must be positive, not {distance!r}")
        size = _pair(pixel, "pixel", "one or two lengths in mm", both=True)
        if not (size > 0).all():
            raise InvalidParameter(f"pixel must be positive, not {pixel!r}")
        rows = _pair(shape, "shape", "the numbers of rows and of columns")
        if not ((rows == np.rint(rows)) & (rows >= 1) & (rows <= 2**15)).all():
            raise InvalidParameter(
                f"shape must be two whole numbers from 1 to 32768, not {shape!r}"
            )
        self.distance = float(distance)
        self.pixel = (float(size[0]), float(size[1]))
        self.shape = (int(rows[0]), int(rows[1]))
        middle = ((self.shape[1] - 1) / 2, (self.shape[0] - 1) / 2)
        at = _pair(middle if center is None else center, "center", "a column and a row")
        self.center = (float(at[0]), float(at[1]))
        turned = _pair(tilt, "tilt", "two angles in degrees")
        self.tilt = (float(turned[0]), float(turned[1]))
        if not _finite(rotation):
            raise InvalidParameter("rotation must be an angle in degrees")
        self.rotation = float(rotation)

    def _frame(self, beam: XrayBeam) -> np.ndarray:
        """The unit vectors along the rows and the columns and away from the
        sample, in the coordinates of the system."""
        x, y, along = beam.axes
        c, s = _circle(self.rotation)
        x, y = c * x + s * y, c * y - s * x
        out = []
        for v in (x, y, along):
            # up, about x; then to the right, about y
            a, b, d = beam.axes @ v
            c, s = _circle(self.tilt[0])
            b, d = c * b + s * d, c * d - s * b
            c, s = _circle(self.tilt[1])
            a, d = c * a + s * d, c * d - s * a
            out.append(np.array([a, b, d]) @ beam.axes)
        return np.array(out)

    def _offsets(self) -> tuple[np.ndarray, np.ndarray]:
        """The centers of the columns and of the rows in mm from ``center``."""
        rows, columns = self.shape
        return (
            (np.arange(columns) - self.center[0]) * self.pixel[0],
            (np.arange(rows) - self.center[1]) * self.pixel[1],
        )

    def angles(self, beam: XrayBeam) -> DetectorAngles:
        """The wave number, the angles and the solid angle of each pixel.

        Parameters
        ----------
        beam : XrayBeam
            The beam; its mean energy gives q.

        Returns
        -------
        DetectorAngles
            One number for each pixel.
        """
        right, up, away = self._frame(beam)
        x, y = self._offsets()
        y = y[:, None]
        # along x, y and the beam
        a, b, d = (
            x * (axis @ right) + y * (axis @ up) + self.distance * (axis @ away)
            for axis in beam.axes
        )
        across = np.hypot(a, b)
        two_theta = np.arctan2(across, d)
        return DetectorAngles(
            q=2 * beam._wave_number * np.sin(two_theta / 2),
            two_theta=np.degrees(two_theta),
            azimuth=np.degrees(np.arctan2(b, a)),
            solid_angle=self._solid_angle(x, y),
        )

    def _solid_angle(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The solid angle of each pixel from those of the four rectangles between
        its corners and ``center``."""
        total = np.zeros(self.shape)
        for i in (1, -1):
            for j in (1, -1):
                u, v = x + 0.5 * i * self.pixel[0], y + 0.5 * j * self.pixel[1]
                r = np.sqrt(u * u + v * v + self.distance**2)
                total += i * j * np.arctan2(u * v, self.distance * r)
        return total


def _circle(degrees: float) -> tuple[float, float]:
    angle = math.radians(degrees)
    return math.cos(angle), math.sin(angle)


def _pair(value: object, name: str, what: str, both: bool = False) -> np.ndarray:
    """Two finite numbers; with both, one number stands for two."""
    try:
        pair = np.array(value, dtype=np.float64)
        if both and pair.ndim == 0:
            pair = np.repeat(pair, 2)
        if pair.shape == (2,) and np.isfinite(pair).all():
            return pair
    except (TypeError, ValueError):
        pass
    raise InvalidParameter(f"{name} must be {what}, not {value!r}")
