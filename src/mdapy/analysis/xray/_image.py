# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The picture of a detector and what is read off it."""

from dataclasses import dataclass

import numpy as np

from mdapy.analysis._scattering import _finite
from mdapy.core.result import Result
from mdapy.errors import InvalidParameter

# the classical electron radius in Å
_ELECTRON_RADIUS = 2.8179403205e-5


@dataclass(frozen=True)
class DetectorImage(Result):
    """The picture that a flat detector records.

    Attributes
    ----------
    intensity : numpy.ndarray
        (Y, X) float64 intensity of each pixel in electrons² per atom, with the factor of
        the polarization; the first row is at the smallest y.
    x, y : numpy.ndarray
        (X,) and (Y,) float64 centers of the columns and of the rows in mm from the point
        of the detector nearest to the sample.
    q : numpy.ndarray
        (Y, X) float64 wave number of the scattering at the mean energy in 1/Å.
    two_theta : numpy.ndarray
        (Y, X) float64 angle from the beam in degrees.
    azimuth : numpy.ndarray
        (Y, X) float64 angle about the beam from x towards y in degrees, -180 to 180.
    solid_angle : numpy.ndarray
        (Y, X) float64 solid angle of each pixel in steradians.
    atoms : int64
        Number of atoms of the sample.
    method : str
        "direct" or "transform", how the sums over the atoms were computed.
    nodes : dict of str to int64
        Number of points of the average over each of "pixel_x", "pixel_y", "band",
        "divergence_x" and "divergence_y"; that of the band is the largest of any pixel.
    """

    intensity: np.ndarray
    x: np.ndarray
    y: np.ndarray
    q: np.ndarray
    two_theta: np.ndarray
    azimuth: np.ndarray
    solid_angle: np.ndarray
    atoms: int
    method: str
    nodes: dict[str, int]

    def photons(
        self, fluence: float, *, atoms: float | None = None, seed: int | None = None
    ) -> np.ndarray:
        """The photons that each pixel counts.

        Parameters
        ----------
        fluence : float64
            Photons of the beam per Å² that reach the sample.
        atoms : float64, optional
            Number of atoms in the beam, for a sample larger than the one computed.
            Default ``atoms`` of the picture.
        seed : int32, optional
            Seed of random counts with the Poisson distribution. Default None, the mean
            numbers.

        Returns
        -------
        numpy.ndarray
            (Y, X) float64 number of photons in each pixel.

        Raises
        ------
        InvalidParameter
            For a fluence or a number of atoms that is not positive, or a negative seed.
        """
        atoms = self.atoms if atoms is None else atoms
        for name, value in (("fluence", fluence), ("atoms", atoms)):
            if not (_finite(value) and value > 0):
                raise InvalidParameter(f"{name} must be positive, not {value!r}")
        mean = fluence * atoms * _ELECTRON_RADIUS**2 * self.solid_angle * self.intensity
        if seed is None:
            return mean
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise InvalidParameter(
                f"seed must be an integer of at least 0, not {seed!r}"
            )
        return np.random.default_rng(seed).poisson(mean).astype(np.float64)

    def profile(
        self, bins: int = 500, two_theta: tuple[float, float] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The intensity against the angle from the beam, averaged over the pixels.

        Parameters
        ----------
        bins : int32, optional
            Number of bins. Default 500.
        two_theta : tuple of float64, optional
            Range of 2θ in degrees. Default that of the picture.

        Returns
        -------
        two_theta : numpy.ndarray
            (bins,) float64 middles of the bins in degrees.
        intensity : numpy.ndarray
            (bins,) float64 mean intensity, each pixel by its solid angle; NaN in a bin
            without a pixel.

        Raises
        ------
        InvalidParameter
            For fewer than one bin, or a range that does not increase.
        """
        if two_theta is None:
            low, high = float(self.two_theta.min()), float(self.two_theta.max())
            high = high if high > low else low + 1e-9
        else:
            low, high = _range(two_theta)
        return self.__mean(self.two_theta, low, high, bins, slice(None))

    def ring(
        self, two_theta: tuple[float, float], bins: int = 360
    ) -> tuple[np.ndarray, np.ndarray]:
        """The intensity of a ring against the angle about the beam.

        Parameters
        ----------
        two_theta : tuple of float64
            The smallest and the largest 2θ of the ring in degrees.
        bins : int32, optional
            Number of bins from -180 to 180 degrees. Default 360.

        Returns
        -------
        azimuth : numpy.ndarray
            (bins,) float64 middles of the bins in degrees.
        intensity : numpy.ndarray
            (bins,) float64 mean intensity, each pixel by its solid angle; NaN in a bin
            without a pixel.

        Raises
        ------
        InvalidParameter
            For fewer than one bin, or a range that does not increase.
        """
        low, high = _range(two_theta)
        inside = (self.two_theta >= low) & (self.two_theta <= high)
        return self.__mean(self.azimuth, -180.0, 180.0, bins, inside)

    def __mean(
        self, angle: np.ndarray, low: float, high: float, bins: int, where: object
    ) -> tuple[np.ndarray, np.ndarray]:
        if not isinstance(bins, (int, np.integer)) or bins < 1:
            raise InvalidParameter(f"bins must be at least 1, not {bins!r}")
        edges = np.linspace(low, high, int(bins) + 1)
        angle, weight = angle[where].ravel(), self.solid_angle[where].ravel()
        value = self.intensity[where].ravel()
        total, _ = np.histogram(angle, edges, weights=weight)
        summed, _ = np.histogram(angle, edges, weights=weight * value)
        mean = np.full(len(total), np.nan)
        np.divide(summed, total, out=mean, where=total > 0)
        return 0.5 * (edges[1:] + edges[:-1]), mean


def _range(two_theta: tuple[float, float]) -> tuple[float, float]:
    try:
        low, high = (float(v) for v in two_theta)
    except (TypeError, ValueError):
        low = high = np.nan
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        raise InvalidParameter(
            f"two_theta must be two angles that increase, not {two_theta!r}"
        )
    return low, high
