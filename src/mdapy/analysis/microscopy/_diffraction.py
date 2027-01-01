# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Diffraction patterns with multiple scattering: of a parallel beam from its
exit wave, and of a convergent beam."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from mdapy.analysis.microscopy._bonding import BondingPotential
from mdapy.analysis.microscopy._lens import Lens
from mdapy.analysis.microscopy._multislice import _Grid, _Path
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter


@dataclass(frozen=True)
class DiffractionPattern(Result):
    """Diffraction patterns behind samples of one or several thicknesses.

    Attributes
    ----------
    kx, ky : numpy.ndarray
        (X,) and (Y,) float64 waves of the columns and of the rows of the
        patterns in 1/Å as 1/d, without the factor 2π, as those of
        ``ElectronDiffraction``; zero is the direct beam.
    intensity : numpy.ndarray
        (D, Y, X) float64 share of the incident electrons in each wave, for each
        thickness.
    thickness : numpy.ndarray
        (D,) float64 thickness of the sample in Å.
    axes : numpy.ndarray
        (2, 3) float64 directions of x and y in the system.
    wavelength : float64
        Wavelength of the electrons in Å; a wave k leaves at the angle k times
        the wavelength, in radians.
    """

    kx: np.ndarray
    ky: np.ndarray
    intensity: np.ndarray
    thickness: np.ndarray
    axes: np.ndarray
    wavelength: float


class ConvergentBeamDiffraction:
    """The diffraction pattern of a convergent beam focused on a point of the
    sample (CBED), with multiple scattering.

    Parameters
    ----------
    lens : Lens
        The lens that forms the probe. Its aperture is the semi-angle of
        convergence; its defocus is the depth of the focus below the entrance
        surface. The spreads of the focus and of the angle must be zero.
    voltage : float64, optional
        Accelerating voltage in kV. Default 200.
    position : tuple of float64, optional
        x and y of the probe in Å, from the corner of the box. Default the
        middle.
    zone_axis, k_max, slice_thickness, tilt, depths, vibrations, samples, seed, bonding, device, precision
        As those of ``TransmissionMicroscopy``.

    Raises
    ------
    InvalidParameter
        For a lens without an aperture or with a spread, or a value out of its
        range.
    """

    def __init__(
        self,
        lens: Lens,
        voltage: float = 200.0,
        position: tuple[float, float] | None = None,
        *,
        zone_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
        k_max: float = 5.0,
        slice_thickness: float = 1.0,
        tilt: tuple[float, float] = (0.0, 0.0),
        depths: Any = None,
        vibrations: Any = None,
        samples: int = 1,
        seed: int = 0,
        bonding: BondingPotential | None = None,
        device: str = "cpu",
        precision: str = "mixed",
    ):
        self.__path = _Path(
            voltage, k_max, slice_thickness, zone_axis, tilt, depths,
            vibrations, samples, seed, bonding, device, precision,
        )  # fmt: skip
        if not isinstance(lens, Lens) or lens.aperture is None:
            raise InvalidParameter(
                "a convergent beam needs a Lens with an aperture, its semi-angle"
            )
        if lens.focal_spread or lens.angular_spread:
            raise InvalidParameter(
                "the probe is coherent: focal_spread and angular_spread must be 0"
            )
        if lens._cutoff(self.__path.wavelength) > self.__path.k_max:
            raise InvalidParameter(
                f"the aperture reaches {lens._cutoff(self.__path.wavelength):.3g} 1/Å, "
                f"beyond k_max = {self.__path.k_max:g} 1/Å"
            )
        if position is not None:
            at = np.asarray(position, dtype=np.float64)
            if at.shape != (2,) or not np.isfinite(at).all():
                raise InvalidParameter(f"position must be x and y, not {position!r}")
        self.lens, self.position = lens, position

    def compute(
        self,
        system: System | Iterable[System],
        *,
        progress: Any = None,
        cancel: Any = None,
    ) -> DiffractionPattern:
        """The pattern of a system, or the mean of the patterns of frames.

        Parameters
        ----------
        system : System or iterable of System
            As ``TransmissionMicroscopy.compute`` takes. The box must be wide
            enough across the beam for the probe.

        Returns
        -------
        DiffractionPattern
            The patterns at each depth.

        Raises
        ------
        MissingProperty
            Without an ``element`` column.
        InvalidParameter
            As ``TransmissionMicroscopy.compute``.
        """

        def start(grid: _Grid) -> np.ndarray:
            return _probe(self.lens, grid, self.__path, self.position)[None]

        total, count = 0.0, 0
        for grid, spectra in self.__path.waves(system, start, progress, cancel):
            total = total + np.abs(spectra[0].astype(np.complex128)) ** 2
            count += 1
        return _pattern(grid, total / count)


def _probe(
    lens: Lens, grid: _Grid, path: _Path, position: tuple[float, float] | None
) -> np.ndarray:
    """The spectrum of a probe at a position, for one electron."""
    kx, ky = grid.kx, grid.ky[:, None]
    # nothing falls between the waves of an aperture smaller than their spacing:
    # that is a parallel beam
    inside = np.hypot(kx, ky) <= lens._cutoff(path.wavelength)
    x, y = (0.5 * width for width in grid.view.size) if position is None else position
    phase = lens.phase(kx, ky, path.voltage) + 2.0 * np.pi * (kx * x + ky * y)
    return inside * np.exp(-1j * phase) / np.sqrt(np.count_nonzero(inside))


def _pattern(grid: _Grid, intensity: np.ndarray) -> DiffractionPattern:
    """Intensities (D, Y, X) in the order of the kernels as a result."""
    return DiffractionPattern(
        kx=np.fft.fftshift(grid.kx),
        ky=np.fft.fftshift(grid.ky),
        intensity=np.fft.fftshift(intensity, axes=(-2, -1)),
        thickness=np.array(grid.depths),
        axes=np.array(grid.view.axes),
        wavelength=grid.path.wavelength,
    )
