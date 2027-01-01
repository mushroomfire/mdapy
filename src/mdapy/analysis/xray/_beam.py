# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The X-ray beam: its energies, its directions and its polarization."""

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from mdapy.analysis._scattering import _LIGHT, _finite
from mdapy.analysis.microscopy._specimen import _STRAIGHT, _unit
from mdapy.analysis.xray._rules import FWHM, Table
from mdapy.errors import InvalidParameter
from mdapy.units import ELEMENTARY_CHARGE, PLANCK_SI

# energy in keV times wavelength in Å
_KEV_ANGSTROM = PLANCK_SI * _LIGHT / ELEMENTARY_CHARGE * 1e7
POLARIZATIONS = ("unpolarized", "circular", "linear", None)
# the widest Gaussian band: beyond it the energies would reach zero
_WIDEST = FWHM / 6.5


class XrayBeam:
    """A beam of X-rays.

    Seen along the beam with ``up`` upwards, x points to the right and y up.

    Parameters
    ----------
    energy : float64, optional
        Energy of the photons in keV, the middle of the band. Give one of ``energy``,
        ``wavelength`` and ``spectrum``.
    wavelength : float64, optional
        Wavelength in Å instead of the energy.
    bandwidth : float64, optional
        Full width at half maximum of a Gaussian band over its middle, up to 0.36.
        Default 0, a single energy.
    spectrum : tuple of array_like, optional
        Energies in keV, (M,) float64 and increasing, and the relative number of photons
        per energy at each, (M,) float64, linear between them: instead of ``energy`` and
        ``bandwidth``.
    divergence : float64 or tuple of float64, optional
        Full width at half maximum of the Gaussian spread of the directions in mrad, one
        for both axes or those along x and y. Default 0.
    direction : tuple of float64, optional
        Direction in which the beam travels, in the coordinates of the system. Default
        (0, 0, 1).
    up : tuple of float64, optional
        A direction that is up for the detector, not along the beam. Default y, or z for
        a beam along y.
    polarization : {"unpolarized", "circular", "linear", None}, optional
        Polarization of the beam; None leaves the factor out. Default "unpolarized".
    polarization_angle : float64, optional
        Angle of a linear polarization from x towards y in degrees. Default 0.

    Attributes
    ----------
    energy : float64
        Mean energy in keV.
    wavelength : float64
        Wavelength at the mean energy in Å.
    axes : numpy.ndarray
        (3, 3) float64 unit vectors x, y and that along the beam, in the coordinates of
        the system.

    Raises
    ------
    InvalidParameter
        For none or several of ``energy``, ``wavelength`` and ``spectrum``, or a value
        out of its range.
    """

    def __init__(
        self,
        energy: float | None = None,
        *,
        wavelength: float | None = None,
        bandwidth: float = 0.0,
        spectrum: tuple[Any, Any] | None = None,
        divergence: float | Sequence[float] = 0.0,
        direction: Sequence[float] = (0.0, 0.0, 1.0),
        up: Sequence[float] | None = None,
        polarization: str | None = "unpolarized",
        polarization_angle: float = 0.0,
    ):
        if sum(x is not None for x in (energy, wavelength, spectrum)) != 1:
            raise InvalidParameter("give one of energy, wavelength and spectrum")
        if not (_finite(bandwidth) and 0 <= bandwidth <= _WIDEST):
            raise InvalidParameter(
                f"bandwidth must be from 0 to {_WIDEST:.2f}, not {bandwidth!r}: give a "
                "wider band as a spectrum"
            )
        self._table: Table | None = None
        if spectrum is not None:
            if bandwidth:
                raise InvalidParameter("a spectrum has its own width: no bandwidth")
            self._table = _table(spectrum)
            energy, bandwidth = self._table.mean, 0.0
        else:
            name, value = (
                ("energy", energy) if wavelength is None else ("wavelength", wavelength)
            )
            if not (_finite(value) and value > 0):
                raise InvalidParameter(f"{name} must be positive, not {value!r}")
            energy = value if wavelength is None else _KEV_ANGSTROM / value
        try:
            spread = np.broadcast_to(np.asarray(divergence, dtype=np.float64), (2,))
        except (TypeError, ValueError):
            spread = np.full(2, np.nan)
        if not ((spread >= 0) & (spread <= 100)).all():
            raise InvalidParameter(
                "divergence must be one or two angles from 0 to 100 mrad, not "
                f"{divergence!r}"
            )
        if polarization not in POLARIZATIONS:
            raise InvalidParameter(
                f"polarization must be one of {POLARIZATIONS}, not {polarization!r}"
            )
        if not _finite(polarization_angle):
            raise InvalidParameter("polarization_angle must be an angle in degrees")
        along = _unit(direction, "direction")
        if up is None:
            up = (0.0, 0.0, 1.0) if abs(along[1]) > 1 - _STRAIGHT else (0.0, 1.0, 0.0)
        x = np.cross(along, _unit(up, "up"))
        if np.linalg.norm(x) < _STRAIGHT:
            raise InvalidParameter("up must not be along the beam")
        x /= np.linalg.norm(x)
        self.energy = float(energy)
        self.wavelength = _KEV_ANGSTROM / self.energy
        self.bandwidth = float(bandwidth)
        self.divergence = (float(spread[0]), float(spread[1]))
        self.polarization = polarization
        self.polarization_angle = float(polarization_angle)
        self.axes = np.array([x, np.cross(x, along), along])
        self.axes.flags.writeable = False

    @property
    def _wave_number(self) -> float:
        """2π over the wavelength at the mean energy, in 1/Å."""
        return 2 * np.pi / self.wavelength

    @property
    def _spread(self) -> float:
        """The standard deviation of the wave numbers in 1/Å."""
        relative = (
            self.bandwidth / FWHM
            if self._table is None
            else self._table.width / self.energy
        )
        return relative * self._wave_number

    @property
    def _electric(self) -> np.ndarray:
        """The axis of a linear polarization."""
        angle = math.radians(self.polarization_angle)
        return math.cos(angle) * self.axes[0] + math.sin(angle) * self.axes[1]


def _table(spectrum: Any) -> Table:
    """The checked table of a spectrum."""
    try:
        energies, photons = (np.array(x, dtype=np.float64) for x in spectrum)
    except (TypeError, ValueError):
        raise InvalidParameter("spectrum must be energies and photons") from None
    if (
        energies.ndim != 1
        or energies.shape != photons.shape
        or len(energies) < 2
        or not (np.isfinite(energies).all() and np.isfinite(photons).all())
        or not (np.diff(energies) > 0).all()
        or energies[0] <= 0
        or (photons < 0).any()
        or not photons.any()
    ):
        raise InvalidParameter(
            "spectrum must be two arrays of one length: positive energies that increase, "
            "and numbers of photons of at least 0, not all 0"
        )
    return Table(energies, photons)
