# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""High-resolution images and diffraction patterns of a parallel beam."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from mdapy import _core
from mdapy.analysis._scattering import _finite
from mdapy.analysis.microscopy._bonding import BondingPotential
from mdapy.analysis.microscopy._diffraction import DiffractionPattern
from mdapy.analysis.microscopy._lens import Lens
from mdapy.analysis.microscopy._multislice import _Grid, _grid_size, _Path
from mdapy.calculators import _gpu
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import _native_token
from mdapy.errors import Cancelled, InvalidParameter

_native = _core.analysis


@dataclass(frozen=True)
class Micrograph(Result):
    """An image of a transmission electron microscope.

    Attributes
    ----------
    intensity : numpy.ndarray
        (Y, X) float64 intensity of each pixel over that of the beam without a
        sample, the first row at the smallest y.
    x, y : numpy.ndarray
        (X,) and (Y,) float64 centers of the pixels in Å, from the corner of the
        box.
    axes : numpy.ndarray
        (2, 3) float64 directions of x and y in the system.
    thickness : float64
        Thickness of the sample in Å.
    """

    intensity: np.ndarray
    x: np.ndarray
    y: np.ndarray
    axes: np.ndarray
    thickness: float


@dataclass(frozen=True)
class ExitWave(Result):
    """The wave of a parallel beam behind a sample, or behind samples of several
    thicknesses, from which images and diffraction patterns are formed.

    Attributes
    ----------
    amplitudes : numpy.ndarray
        (F, D, Y, X) complex64, or complex128 in double precision: the amplitude
        of each wave for each arrangement of the atoms (frame) and thickness. The
        squares of their sizes sum to 1 but for the electrons scattered beyond
        ``k_max``.
    kx, ky : numpy.ndarray
        (X,) and (Y,) float64 waves in 1/Å as 1/d, without the factor 2π.
    thickness : numpy.ndarray
        (D,) float64 thickness of the sample in Å.
    size : numpy.ndarray
        (2,) float64 width and height of the box as the beam sees it in Å.
    axes : numpy.ndarray
        (2, 3) float64 directions of x and y in the system.
    voltage : float64
        Accelerating voltage in kV.
    wavelength : float64
        Wavelength of the electrons in Å.
    device : str
        Where the images are computed, "cpu" or "cuda".
    """

    amplitudes: np.ndarray
    kx: np.ndarray
    ky: np.ndarray
    thickness: np.ndarray
    size: np.ndarray
    axes: np.ndarray
    voltage: float
    wavelength: float
    device: str

    def wave(self, frame: int = 0, depth: int = -1) -> np.ndarray:
        """The exit wave at points of the plane.

        Parameters
        ----------
        frame, depth : int32, optional
            Which frame and which of the thicknesses. Default the first frame
            and the largest thickness.

        Returns
        -------
        numpy.ndarray
            (Y, X) complex128, 1 without a sample, at the points i w / X and j h /
            Y from the corner of the box, w and h its width and height.
        """
        spectrum = self.amplitudes[frame, depth]
        shape = tuple(_grid_size(n) for n in spectrum.shape)
        wave = np.zeros(shape, dtype=np.complex128)
        rows, columns = (np.arange(n) - n // 2 for n in spectrum.shape)
        wave[np.ix_(rows, columns)] = spectrum
        return np.fft.ifft2(wave, norm="forward")

    def diffraction(self) -> DiffractionPattern:
        """The diffraction pattern of every thickness, the mean over the frames.

        Returns
        -------
        DiffractionPattern
            The share of the electrons in each wave.
        """
        intensity = np.zeros(self.amplitudes.shape[1:])
        for amplitudes in self.amplitudes:
            intensity += np.abs(amplitudes.astype(np.complex128)) ** 2
        return DiffractionPattern(
            kx=self.kx,
            ky=self.ky,
            intensity=intensity / len(self.amplitudes),
            thickness=self.thickness,
            axes=self.axes,
            wavelength=self.wavelength,
        )

    def image(
        self,
        lens: Lens,
        *,
        depth: int = -1,
        pixel: float | None = None,
        blur: float = 0.0,
        dose: float | None = None,
        seed: int = 0,
        progress: Any = None,
        cancel: Any = None,
    ) -> Micrograph:
        """The image of the exit wave through a lens, the mean over the frames.

        Parameters
        ----------
        lens : Lens
            The objective lens; its focus is measured from the exit surface.
        depth : int32, optional
            Which of the thicknesses. Default the largest.
        pixel : float64, optional
            Largest size of a pixel in Å; a whole number of them fills the box,
            and each has the mean intensity over its area. Default None, the
            intensity at points as fine as the image needs.
        blur : float64, optional
            Standard deviation in Å of the movement of the sample during the
            exposure along each direction. Default 0.
        dose : float64, optional
            Electrons per Å², for the noise of counting them. Default None, no
            noise.
        seed : int64, optional
            Seed of the noise. Default 0.

        Returns
        -------
        Micrograph
            The image.

        Raises
        ------
        InvalidParameter
            For a value out of its range, or a lens whose spreads need more
            images than can be summed: a smaller aperture needs fewer.
        """
        if not isinstance(lens, Lens):
            raise InvalidParameter(f"lens must be a Lens, not {type(lens)}")
        if not _finite(blur) or blur < 0:
            raise InvalidParameter(f"blur must be at least 0, not {blur!r}")
        for name, value in (("pixel", pixel), ("dose", dose)):
            if value is not None and not (_finite(value) and value > 0):
                raise InvalidParameter(f"{name} must be positive, not {value!r}")
        rows, columns = self.amplitudes.shape[2:]
        # the intensity has waves up to twice those of the wave
        ny, nx = _grid_size(2 * rows - 1), _grid_size(2 * columns - 1)
        k_max = float(max(self.kx[-1], self.ky[-1]))
        illumination = lens._illumination(k_max, self.voltage)
        total = np.zeros((ny, nx))
        frames = len(self.amplitudes)
        for index, amplitudes in enumerate(self.amplitudes):

            def report(done: int, count: int, index: int = index) -> None:
                if progress is not None:
                    progress(index * count + done, frames * count)

            total += self.__through(
                nx=nx,
                ny=ny,
                spectrum=np.fft.ifftshift(amplitudes[depth]).astype(np.complex128),
                lx=float(self.size[0]),
                ly=float(self.size[1]),
                wavelength=self.wavelength,
                aperture=lens._cutoff(self.wavelength),
                aberrations=lens._table(self.wavelength),
                illumination=illumination,
                progress=report,
                cancel=cancel,
            )
        total /= frames
        shape = (ny, nx)
        if pixel is not None:
            shape = tuple(
                max(1, math.ceil(side / pixel - 1e-9))
                for side in self.size[::-1].tolist()
            )
        if pixel is not None or blur > 0:
            total = self.__pixels(total, shape, blur, pixel is not None)
        ly, lx = self.size[::-1]
        if dose is not None:
            electrons = dose * lx * ly / (shape[0] * shape[1])
            counts = np.random.default_rng(seed).poisson(
                np.maximum(total, 0.0) * electrons
            )
            total = counts / electrons
        # a point stands for the area around it, a pixel starts at the corner
        shift = 0.0 if pixel is None else 0.5
        return Micrograph(
            intensity=total,
            x=(np.arange(shape[1]) + shift) * lx / shape[1],
            y=(np.arange(shape[0]) + shift) * ly / shape[0],
            axes=self.axes,
            thickness=float(self.thickness[depth]),
        )

    def __through(self, *, illumination, progress, cancel, **arguments) -> np.ndarray:
        """The sum of the coherent images of the points of the illumination."""
        module = _native if self.device == "cpu" else _gpu.cuda()
        token = _native_token(cancel)
        # a GPU is not interrupted: some images at a time
        count, total = len(illumination), 0.0
        for first in range(0, count, 64):
            if cancel is not None and cancel.cancelled:
                raise Cancelled("the image was cancelled")
            part = illumination[first : first + 64]
            total += module.lens_image(illumination=part, cancel=token, **arguments)
            progress(first + len(part), count)
        return total

    def __pixels(
        self, image: np.ndarray, shape: tuple[int, int], blur: float, mean: bool
    ) -> np.ndarray:
        """An image blurred, and with mean averaged over the pixels of another
        grid, each Fourier coefficient by its factor."""
        waves = np.fft.fft2(image, norm="forward")
        for axis, length in ((0, self.size[1]), (1, self.size[0])):
            n, m = image.shape[axis], shape[axis]
            h = np.rint(np.fft.fftfreq(n) * n)
            factor = np.exp(-2.0 * (np.pi * blur * h / length) ** 2).astype(complex)
            if mean:
                factor *= np.sinc(h / m) * np.exp(1j * np.pi * h / m)
            waves = np.moveaxis(waves, axis, -1) * factor
            # waves that differ by whole periods of the pixels are one on them
            folded = np.zeros((waves.shape[0], m), dtype=complex)
            np.add.at(folded.T, h.astype(np.int64) % m, waves.T)
            waves = np.moveaxis(folded, -1, axis)
        return np.fft.ifft2(waves, norm="forward").real


class TransmissionMicroscopy:
    """The path of a parallel beam of electrons through a sample, with multiple
    scattering, for high-resolution images (HRTEM) and diffraction patterns
    (SAED).

    Parameters
    ----------
    voltage : float64, optional
        Accelerating voltage in kV. Default 200.
    zone_axis : tuple of float64, optional
        Cartesian direction from the sample toward the source, the beam going the
        other way. Two vectors of the box must lie across it at right angles.
        Default (0, 0, 1).
    k_max : float64, optional
        Largest wave across the beam that the electrons may have, in 1/Å as 1/d,
        without the factor 2π. Default 5.
    slice_thickness : float64, optional
        Largest distance between the planes in which the potential of the atoms
        is gathered, in Å. Default 1.
    tilt : tuple of float64, optional
        Angles between the beam and the zone axis along x and y in mrad, for a
        sample that is a little off the axis; the microscope stays aligned to the
        beam. Default (0, 0).
    depths : array_like, optional
        Depths in Å below the entrance surface at which the wave is kept, for
        samples of these thicknesses, each at the nearest plane; at most the
        height of the box, for the whole sample. Default None, the whole sample.
    vibrations : float64, dict of str to float64, or array_like, optional
        Mean square displacements of the atoms in Å², along the three axes
        together, for random displacements: one, one of each element, or one of
        each atom, as ``AtomicVibrations`` returns. Default None, the atoms where
        they are.
    samples : int32, optional
        Number of random arrangements of each frame. Default 1.
    seed : int64, optional
        Seed of the displacements. Default 0.
    bonding : BondingPotential, optional
        What the bonds of the crystal change in its potential, as
        ``ElectronicStructure.bonding_potential`` returns. The sample must be whole
        cells of that crystal across the beam, with an atom on every site. Default
        None, free atoms.
    device : {"cpu", "cuda"}, optional
        The processor or a GPU. Default "cpu".
    precision : {"mixed", "double"}, optional
        "mixed", the waves in single precision, or "double". Default "mixed".

    Raises
    ------
    InvalidParameter
        For a value out of its range.
    """

    def __init__(
        self,
        voltage: float = 200.0,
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

    def compute(
        self,
        system: System | Iterable[System],
        *,
        progress: Any = None,
        cancel: Any = None,
    ) -> ExitWave:
        """The wave behind a system, or behind each of several frames.

        Parameters
        ----------
        system : System or iterable of System
            The atoms, with an ``element`` column, or frames of a simulation in
            one box, whose intensities are averaged. Across the beam the sample
            is periodic with its box; along it, the box is the sample when it is
            periodic in that direction, otherwise what the atoms extend over.

        Returns
        -------
        ExitWave
            The waves at each depth.

        Raises
        ------
        MissingProperty
            Without an ``element`` column.
        InvalidParameter
            For a box without two vectors across the beam at right angles, frames
            with different boxes, a depth behind the box, or a device that is
            not there.
        """

        def start(grid: _Grid) -> np.ndarray:
            wave = np.zeros((1, len(grid.ky), len(grid.kx)), dtype=np.complex128)
            wave[0, 0, 0] = 1.0
            return wave

        kept = []
        for grid, spectra in self.__path.waves(system, start, progress, cancel):
            kept.append(np.fft.fftshift(spectra[0], axes=(-2, -1)))
        return ExitWave(
            amplitudes=np.stack(kept),
            kx=np.fft.fftshift(grid.kx),
            ky=np.fft.fftshift(grid.ky),
            thickness=np.array(grid.depths),
            size=np.array(grid.view.size),
            axes=np.array(grid.view.axes),
            voltage=self.__path.voltage,
            wavelength=self.__path.wavelength,
            device=self.__path.device,
        )
