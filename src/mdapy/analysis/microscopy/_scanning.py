# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Scanning transmission electron microscopy: a focused beam goes from point to
point over the sample, and detectors behind it count the scattered electrons."""

import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from mdapy.analysis._scattering import _finite
from mdapy.analysis.microscopy._bonding import BondingPotential
from mdapy.analysis.microscopy._diffraction import _probe
from mdapy.analysis.microscopy._lens import Lens
from mdapy.analysis.microscopy._multislice import _Grid, _Path
from mdapy.analysis.microscopy._transmission import Micrograph
from mdapy.calculators import _gpu
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import _native_token
from mdapy.errors import InvalidParameter

# the bytes of transmissions and of waves held at a time on the processor
_KEPT = 2**31
_WAVES = 2**28
# the most probes at a time on a GPU
_PROBES = 1024


@dataclass(frozen=True)
class Detector:
    """A ring that counts the electrons scattered by angles between two bounds.

    Parameters
    ----------
    inner, outer : float64
        The bounds in mrad; an inner bound of 0 is a disk.
    segments : int32, optional
        Number of equal parts around the axis, each counted for itself. Default
        1.
    rotation : float64, optional
        Angle of the middle of the first part from the x axis of the image toward
        y, in degrees. Default 0.

    Raises
    ------
    InvalidParameter
        Unless 0 <= inner < outer and segments is a positive integer.
    """

    inner: float
    outer: float
    segments: int = 1
    rotation: float = 0.0

    def __post_init__(self):
        if not (
            _finite(self.inner) and _finite(self.outer) and 0 <= self.inner < self.outer
        ):
            raise InvalidParameter(
                "a detector lies between two angles in mrad, 0 <= inner < outer, not "
                f"{self.inner!r} and {self.outer!r}"
            )
        if (
            isinstance(self.segments, bool)
            or not isinstance(self.segments, (int, np.integer))
            or self.segments < 1
        ):
            raise InvalidParameter(
                f"segments must be a positive integer, not {self.segments!r}"
            )
        if not _finite(self.rotation):
            raise InvalidParameter(f"rotation must be finite, not {self.rotation!r}")

    def _weights(self, kx: np.ndarray, ky: np.ndarray, wavelength: float) -> np.ndarray:
        """(segments, rows, columns) float64: the share of each wave that falls on
        each part. A wave stands for the square around it, so that a detector does
        not grow by jumps."""
        kx, ky = kx[None, :], ky[:, None]
        width = max(abs(kx[0, 1] - kx[0, 0]), abs(ky[1, 0] - ky[0, 0]))

        def beyond(distance: np.ndarray) -> np.ndarray:
            return np.clip(distance / width + 0.5, 0.0, 1.0)

        k = np.hypot(kx, ky)
        inner, outer = (1e-3 * a / wavelength for a in (self.inner, self.outer))
        ring = beyond(outer - k) * (beyond(k - inner) if inner > 0 else 1.0)
        if self.segments == 1:
            return ring[None]
        half = math.pi / self.segments
        middle = math.radians(self.rotation) + 2.0 * half * np.arange(self.segments)
        angle = np.arctan2(ky, kx) - middle[:, None, None]
        parts = beyond(k * np.sin(half + angle)) * beyond(k * np.sin(half - angle))
        # sin is positive on the far side too, for halves
        if self.segments == 2:
            parts = beyond(k * np.cos(angle))
        return ring * parts / parts.sum(axis=0)


@dataclass(frozen=True)
class Scan(Result):
    """What the detectors of a scanning microscope count at each point.

    Attributes
    ----------
    signals : dict of str to numpy.ndarray
        For each detector (D, Y, X) float64, or (D, S, Y, X) for one of S > 1
        parts: the share of the incident electrons that falls on it, for each
        thickness and position of the probe.
    center_of_mass : numpy.ndarray
        (D, 2, Y, X) float64 mean wave of the electrons across the beam, along x
        and along y, in 1/Å as 1/d.
    x, y : numpy.ndarray
        (X,) and (Y,) float64 positions of the probe in Å, from the corner of the
        box.
    size : numpy.ndarray
        (2,) float64 width and height of the scanned area in Å.
    thickness : numpy.ndarray
        (D,) float64 thickness of the sample in Å.
    axes : numpy.ndarray
        (2, 3) float64 directions of x and y in the system.
    patterns : numpy.ndarray or None
        (D, Y, X, KY, KX) float32 share of the incident electrons in each wave, for
        each position of the probe, when they were asked for.
    kx, ky : numpy.ndarray or None
        (KX,) and (KY,) float64 waves of the patterns in 1/Å as 1/d.
    detectors : dict of str to Detector
        The detectors.
    aperture : float64
        The largest wave of the probe in 1/Å.
    wavelength : float64
        Wavelength of the electrons in Å.
    whole : bool
        Whether the scanned area is the whole box and repeats.
    """

    signals: dict[str, np.ndarray]
    center_of_mass: np.ndarray
    x: np.ndarray
    y: np.ndarray
    size: np.ndarray
    thickness: np.ndarray
    axes: np.ndarray
    patterns: np.ndarray | None
    kx: np.ndarray | None
    ky: np.ndarray | None
    detectors: dict[str, Detector]
    aperture: float
    wavelength: float
    whole: bool

    def image(
        self,
        detector: str,
        *,
        depth: int = -1,
        pixel: float | None = None,
        blur: float = 0.0,
        dose: float | None = None,
        seed: int = 0,
    ) -> Micrograph:
        """The image of a detector.

        Parameters
        ----------
        detector : str
            Name of the detector; the parts of one are added.
        depth : int32, optional
            Which of the thicknesses. Default the largest.
        pixel : float64, optional
            Largest distance of the points of the image in Å. Default None, the
            positions of the probe.
        blur : float64, optional
            Standard deviation in Å of the Gaussian by which the source of the
            electrons, as large as it appears on the sample, blurs the image.
            Default 0.
        dose : float64, optional
            Electrons per Å², for the noise of counting them. Default None, no
            noise.
        seed : int64, optional
            Seed of the noise. Default 0.

        Returns
        -------
        Micrograph
            The image, its intensity the share of the incident electrons.

        Raises
        ------
        InvalidParameter
            For an unknown detector, a value out of its range, or a scan too
            coarse for points between its own.
        """
        if detector not in self.signals:
            raise InvalidParameter(
                f"no detector {detector!r}: there are {sorted(self.signals)}"
            )
        signal = self.signals[detector][depth]
        if signal.ndim == 3:
            signal = signal.sum(axis=0)
        return self.__micrograph(signal, depth, pixel, blur, dose, seed)

    def phase(
        self,
        detector: str | None = None,
        *,
        depth: int = -1,
        pixel: float | None = None,
        blur: float = 0.0,
    ) -> Micrograph:
        """The image of the phase of the sample, integrated from how it deflects
        the probe (iCOM), or how it moves electrons between the parts of a
        detector (iDPC).

        Parameters
        ----------
        detector : str, optional
            Name of a detector of at least three parts, the edge of the probe's
            disk on it. Default None, the center of mass.
        depth, pixel, blur
            As those of ``image``.

        Returns
        -------
        Micrograph
            Its intensity is the phase in radians, zero in the mean: for a thin
            sample the projected potential times the interaction constant, blurred
            by the probe.

        Raises
        ------
        InvalidParameter
            As ``image``, or for a detector without such parts.
        """
        shift = self.center_of_mass[depth]
        if detector is not None:
            if detector not in self.signals:
                raise InvalidParameter(
                    f"no detector {detector!r}: there are {sorted(self.signals)}"
                )
            ring = self.detectors[detector]
            inner, outer = (
                1e-3 * a / self.wavelength for a in (ring.inner, ring.outer)
            )
            if ring.segments < 3 or not inner < self.aperture < outer:
                raise InvalidParameter(
                    "the phase needs a detector of at least three segments with the "
                    f"edge of the probe, {1e3 * self.aperture * self.wavelength:g} "
                    "mrad, between its angles"
                )
            n = ring.segments
            angles = math.radians(ring.rotation) + 2.0 * np.pi * np.arange(n) / n
            # a disk of even intensity moved by d gives a part, over its share of
            # the edge, 2 sin(π/n) d·u / (π aperture) more, u its direction
            scale = np.pi * self.aperture / (n * math.sin(np.pi / n))
            directions = np.stack([np.cos(angles), np.sin(angles)])
            shift = scale * np.einsum(
                "as,syx->ayx", directions, self.signals[detector][depth]
            )
        # the gradient of the phase is 2π times the shift
        if not self.whole:
            shift = np.stack(
                [_mirrored(shift[0], (1, -1)), _mirrored(shift[1], (-1, 1))]
            )
        rows, columns = shift.shape[1:]
        sides = self.size * (1 if self.whole else 2)
        qx, qy = np.fft.fftfreq(columns) * columns, np.fft.fftfreq(rows) * rows
        # half of the sampling frequency has no direction
        qx = np.where(2 * np.abs(qx) == columns, 0.0, qx)[None] / sides[0]
        qy = np.where(2 * np.abs(qy) == rows, 0.0, qy)[:, None] / sides[1]
        q2 = qx**2 + qy**2
        waves = qx * np.fft.fft2(shift[0]) + qy * np.fft.fft2(shift[1])
        waves = np.where(q2 > 0, waves / (1j * np.where(q2 > 0, q2, 1.0)), 0.0)
        phase = np.fft.ifft2(waves).real[: len(self.y), : len(self.x)]
        return self.__micrograph(phase - phase.mean(), depth, pixel, blur, None, 0)

    def __micrograph(
        self,
        signal: np.ndarray,
        depth: int,
        pixel: float | None,
        blur: float,
        dose: float | None,
        seed: int,
    ) -> Micrograph:
        if not _finite(blur) or blur < 0:
            raise InvalidParameter(f"blur must be at least 0, not {blur!r}")
        for name, value in (("pixel", pixel), ("dose", dose)):
            if value is not None and not (_finite(value) and value > 0):
                raise InvalidParameter(f"{name} must be positive, not {value!r}")
        x, y = self.x, self.y
        if pixel is not None or blur > 0:
            steps = self.size / [len(x), len(y)]
            if steps.max() * 4.0 * self.aperture > 1.0 + 1e-9:
                raise InvalidParameter(
                    f"the probe was moved by {steps.max():.3g} Å from point to point, "
                    f"but an image between the points needs {0.25 / self.aperture:.3g} "
                    "Å or less: compute the scan without step"
                )
            along = []
            for points, side in zip((x, y), self.size.tolist()):
                places = points
                if pixel is not None:
                    n = math.ceil(side / pixel - 1e-9)
                    # as the pixels of an exit wave, or within the region
                    start = 0.0 if self.whole else points[0] - 0.5 * side / len(points)
                    places = start + (np.arange(n) + 0.5) * side / n
                along.append((places, _between(points, places, side, blur, self.whole)))
            (x, across), (y, up) = along
            signal = up @ signal @ across.T
        if dose is not None:
            electrons = dose * float(np.prod(self.size)) / signal.size
            counts = np.random.default_rng(seed).poisson(
                np.maximum(signal, 0.0) * electrons
            )
            signal = counts / electrons
        return Micrograph(
            intensity=np.array(signal, dtype=np.float64),
            x=np.array(x),
            y=np.array(y),
            axes=self.axes,
            thickness=float(self.thickness[depth]),
        )


def _mirrored(field: np.ndarray, signs: tuple[int, int]) -> np.ndarray:
    """An array with its mirror image behind it along both axes, times the sign of
    each."""
    field = np.concatenate([field, signs[0] * field[::-1]])
    return np.concatenate([field, signs[1] * field[:, ::-1]], axis=1)


def _between(
    points: np.ndarray, places: np.ndarray, side: float, blur: float, whole: bool
) -> np.ndarray:
    """(places, points) float64: the values at places, blurred, from those at
    evenly spaced points, by their Fourier series: of an area that repeats, or of
    one with its mirror image behind it."""
    n, period = (len(points), side) if whole else (2 * len(points), 2.0 * side)
    q = np.arange(n // 2 + 1)
    weight = np.where((q == 0) | (2 * q == n), 1.0, 2.0) / n
    weight = weight * np.exp(-2.0 * (np.pi * blur * q / period) ** 2)

    def series(distance: np.ndarray) -> np.ndarray:
        return np.cos(2.0 * np.pi * distance[..., None] * q / period) @ weight

    direct = series(places[:, None] - points)
    if whole:
        return direct
    edge = points[0] - 0.5 * side / len(points)
    return direct + series(places[:, None] + points - 2.0 * edge)


def _windows(at: np.ndarray, grid: _Grid) -> tuple[np.ndarray, np.ndarray]:
    """For probes at (N, 2) places in points of the grid of the sample: their
    places in the window around each, and its corner."""
    points, shape = np.array(grid.points), np.array(grid.shape)
    corners = np.where(points < shape, np.rint(at - 0.5 * points), 0.0)
    return at - corners, np.ascontiguousarray((corners % shape).astype(np.int32))


def _memory(grid: _Grid) -> tuple[int, int]:
    """How many probes go through the sample at a time, and the most bytes of
    transmissions held."""
    size = np.dtype(grid.kind).itemsize
    wave = 2 * grid.points[1] * len(grid.kx) * size
    if grid.path.device == "cpu":
        return max(1, _WAVES // wave), _KEPT
    free = _gpu.cuda().device_memory()["free"]
    # the potentials of two planes are computed on a grid twice as fine
    work = 4 * grid.bytes_of_plane * (5 + (len(grid.elements) > 1))
    free = max(0.8 * free - work, 0.2 * free)
    waves = max(1, min(_PROBES, int(0.4 * free) // wave))
    return waves, int(free - waves * wave)


def _beams(
    grid: _Grid, probe: np.ndarray, probes: int, positions: int, kept: int
) -> np.ndarray | None:
    """The waves (places in a spectrum) of a probe, when fewer beams than probes have
    to go through the sample, of which every probe is a sum, and there is room."""
    beams = np.flatnonzero(probe)
    # the window is the whole sample: the beams of one probe are those of all
    if grid.points != grid.shape or len(beams) >= probes:
        return None
    held = len(beams) * len(grid.stops) * probe.size * np.dtype(grid.kind).itemsize
    if grid.path.device == "cpu":
        room = _KEPT
    else:
        held += 4 * kept * positions
        room = int(0.5 * _gpu.cuda().device_memory()["free"])
    return beams if held <= room else None


class ScanningMicroscopy:
    """Scanning transmission electron microscopy (STEM) of a sample, with multiple
    scattering: images of ring detectors (BF, ABF, HAADF), of segmented detectors
    (DPC), of the phase, and the diffraction pattern at every point (4D-STEM).

    Parameters
    ----------
    lens : Lens
        The lens that forms the probe. Its aperture is the semi-angle of
        convergence; its defocus is the depth of the focus below the entrance
        surface. Its angular_spread must be zero: the size of the
        source is the ``blur`` of an image.
    detectors : dict of str to tuple of float64 or Detector
        The detectors by name, each a pair of angles in mrad, inner and outer, or
        a ``Detector``.
    voltage : float64, optional
        Accelerating voltage in kV. Default 200.
    region : tuple of float64, optional
        The area scanned: the smallest x and y, then the largest, in Å from the
        corner of the box. Default None, the whole box.
    step : float64, optional
        Largest distance between the positions of the probe in Å. Default None,
        as close as an image needs to hold everything between them too.
    patterns : float64, optional
        Largest angle in mrad of the diffraction patterns to keep for every
        position. Default None, no patterns.
    window : float64, optional
        Width in Å of the part of the sample around the probe in which its
        electrons move. Default None, from the lens and the thickness.
    k_max : float64, optional
        Largest wave across the beam that the electrons may have, in 1/Å as 1/d.
        Default None: 5, or 1.2 times the widest angle of the detectors and the
        patterns, or that angle and the aperture together, whichever is the most.
    zone_axis, slice_thickness, tilt, depths, vibrations, samples, seed, bonding, device, precision
        As those of ``TransmissionMicroscopy``.

    Raises
    ------
    InvalidParameter
        For a lens without an aperture or with an angular spread, a detector that
        reaches beyond k_max, or a value out of its range.
    """

    def __init__(
        self,
        lens: Lens,
        detectors: Mapping[str, tuple[float, float] | Detector],
        voltage: float = 200.0,
        *,
        region: tuple[float, float, float, float] | None = None,
        step: float | None = None,
        patterns: float | None = None,
        window: float | None = None,
        zone_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
        k_max: float | None = None,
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
        if not isinstance(lens, Lens) or lens.aperture is None:
            raise InvalidParameter(
                "a probe needs a Lens with an aperture, the semi-angle of convergence"
            )
        if lens.angular_spread:
            raise InvalidParameter(
                "angular_spread must be 0 for a probe: the size of the source is the "
                "blur of Scan.image"
            )
        self.lens = lens
        self.detectors = {}
        for name, value in dict(detectors).items():
            if not isinstance(value, Detector):
                try:
                    inner, outer = value
                except (TypeError, ValueError):
                    raise InvalidParameter(
                        f"the detector {name!r} must be two angles in mrad or a "
                        f"Detector, not {value!r}"
                    ) from None
                value = Detector(inner, outer)
            self.detectors[str(name)] = value
        for name, value in (("step", step), ("patterns", patterns), ("window", window)):
            if value is not None and not (_finite(value) and value > 0):
                raise InvalidParameter(f"{name} must be positive, not {value!r}")
        self.step, self.patterns, self.window = step, patterns, window
        self.region = None
        if region is not None:
            corners = np.asarray(region, dtype=np.float64)
            if (
                corners.shape != (4,)
                or not np.isfinite(corners).all()
                or not (corners[2:] > corners[:2]).all()
            ):
                raise InvalidParameter(
                    "region must be the smallest x and y and the largest, not "
                    f"{region!r}"
                )
            self.region = corners
        widest = max(
            [d.outer for d in self.detectors.values()]
            + [patterns or 0.0, float(lens.aperture)]
        )
        path = _Path(
            voltage, 1.0 if k_max is None else k_max, slice_thickness, zone_axis,
            tilt, depths, vibrations, samples, seed, bonding, device, precision,
        )  # fmt: skip
        needed = 1e-3 * widest / path.wavelength
        if k_max is None:
            # the electrons of one edge of the probe that the other edge of a
            # detector counts, and some that come back from beyond
            most = max(5.0, 1.2 * needed, needed + lens._cutoff(path.wavelength))
            path = _Path(
                voltage, most, slice_thickness, zone_axis, tilt, depths,
                vibrations, samples, seed, bonding, device, precision,
            )  # fmt: skip
        elif needed > path.k_max * (1 + 1e-9):
            raise InvalidParameter(
                f"k_max = {path.k_max:g} 1/Å is {1e3 * path.k_max * path.wavelength:.4g} "
                f"mrad, but the detectors, the patterns or the aperture reach "
                f"{widest:g} mrad"
            )
        self.__path = path

    def compute(
        self,
        system: System | Iterable[System],
        *,
        progress: Any = None,
        cancel: Any = None,
    ) -> Scan:
        """Scans a system, or frames of one and averages what is counted.

        Parameters
        ----------
        system : System or iterable of System
            As ``TransmissionMicroscopy.compute`` takes.
        progress : callable, optional
            Called with the numbers of probes done and in all.
        cancel : CancelToken, optional
            Stops the calculation.

        Returns
        -------
        Scan
            The share of the electrons on each detector for each position.

        Raises
        ------
        MissingProperty
            Without an ``element`` column.
        InvalidParameter
            As ``TransmissionMicroscopy.compute``.
        """
        path, lens = self.__path, self.lens
        aperture = lens._cutoff(path.wavelength)
        illumination = lens._illumination(path.k_max, path.voltage)
        sums = None
        for grid, kernel, index, total in path.kernels(system, self.__width):
            if sums is None:
                x, y, size = self.__positions(grid, aperture)
                at = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
                parts = [
                    d._weights(grid.kx, grid.ky, path.wavelength)
                    for d in self.detectors.values()
                ]
                along = np.broadcast_arrays(grid.kx[None, :], grid.ky[:, None])
                weights = np.concatenate([*parts, np.stack(along)])
                sums = np.zeros((len(grid.depths), len(at), len(weights)))
                probe = _probe(lens, grid, path, (0.0, 0.0))
                k2 = grid.kx**2 + grid.ky[:, None] ** 2
                keep = self.__kept(grid)
                patterns = None
                if keep is not None:
                    rows, columns = keep
                    shape = (len(grid.depths), len(at), len(rows), len(columns))
                    patterns = np.zeros(shape, dtype=np.float32)
                points = grid.view.size / np.array(grid.shape)
                places, corners = _windows(at / points, grid)
                count = total * len(illumination) * len(at)
                turns = tuple(
                    np.exp(-2j * np.pi * np.outer(place, k))
                    for place, k in ((x, grid.kx), (y, grid.ky))
                )
                beams = _beams(
                    grid,
                    probe,
                    len(illumination) * len(at),
                    len(at),
                    0 if keep is None else len(rows) * len(columns),
                )
            if beams is not None:
                spectra = [
                    probe * np.exp(-1j * np.pi * path.wavelength * focus * k2)
                    for _, focus, _, _ in illumination
                ]
                for number, stop, found, seen in self.__combined(
                    grid, kernel, beams, spectra, turns, weights, keep, cancel,
                    None if progress is None else lambda part: progress(
                        round((index + part) * count / total), count
                    ),
                ):  # fmt: skip
                    w = illumination[number][0]
                    sums[stop] += w * found.reshape(len(at), -1)
                    if patterns is not None:
                        seen = seen.reshape(len(rows), len(columns), len(at))
                        patterns[stop] += (w / total) * np.moveaxis(seen, 2, 0)
                kernel = None
                grid.forget()
                continue
            waves, transmissions = _memory(grid)
            for number, (weight, focus, _, _) in enumerate(illumination):
                spectrum = probe * np.exp(-1j * np.pi * path.wavelength * focus * k2)
                spectrum = np.ascontiguousarray(spectrum, dtype=grid.kind)
                for first in range(0, len(at), waves):
                    here = slice(first, min(first + waves, len(at)))
                    kernel.probes(spectrum, places[here], corners[here])

                    def record(
                        stop: int, here: slice = here, w: float = weight
                    ) -> None:
                        sums[stop, here] += w * kernel.detect(weights)
                        if patterns is not None:
                            part = kernel.spectra()[:, rows[:, None], columns]
                            patterns[stop, here] += (w / total) * np.abs(part) ** 2

                    grid.through(kernel, transmissions, record, lambda *_: None, cancel)
                    if progress is not None:
                        done = (index * len(illumination) + number) * len(at)
                        progress(done + here.stop, count)
            # the memory of this arrangement before that of the next
            kernel = None
            grid.forget()
        sums /= total
        sums = np.moveaxis(sums, 2, 1).reshape(
            len(grid.depths), len(weights), len(y), len(x)
        )
        signals, first = {}, 0
        for (name, detector), part in zip(self.detectors.items(), parts):
            signal = sums[:, first : first + len(part)]
            signals[name] = np.array(signal if detector.segments > 1 else signal[:, 0])
            first += len(part)
        if patterns is not None:
            patterns = patterns.reshape(
                len(grid.depths), len(y), len(x), *patterns.shape[2:]
            )
        return Scan(
            signals=signals,
            center_of_mass=np.array(sums[:, -2:]),
            x=x,
            y=y,
            size=size,
            thickness=np.array(grid.depths),
            axes=np.array(grid.view.axes),
            patterns=patterns,
            kx=None if keep is None else grid.kx[columns],
            ky=None if keep is None else grid.ky[rows],
            detectors=dict(self.detectors),
            aperture=aperture,
            wavelength=path.wavelength,
            whole=self.region is None,
        )

    @staticmethod
    def __combined(
        grid: _Grid,
        kernel: Any,
        beams: np.ndarray,
        spectra: list[np.ndarray],
        turns: tuple[np.ndarray, np.ndarray],
        weights: np.ndarray,
        keep: tuple[np.ndarray, np.ndarray] | None,
        cancel: Any,
        report: Any,
    ) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
        """Takes the beams through the sample, then yields the number of each
        spectrum of a probe and of each stop, with the signals (y, x, detectors) of
        its probes and their patterns (waves, y, x)."""
        rows, columns = np.divmod(beams, len(grid.kx))
        shape = (len(grid.ky), len(grid.kx))
        kernel.hold(len(beams), len(grid.stops))
        waves, transmissions = _memory(grid)
        size = len(grid.ky) * len(grid.kx) * np.dtype(grid.kind).itemsize
        waves = min(waves, max(1, _WAVES // size))
        for first in range(0, len(beams), waves):
            here = np.arange(first, min(first + waves, len(beams)))
            entering = np.zeros((len(here), *shape), dtype=grid.kind)
            entering[here - first, rows[here], columns[here]] = 1.0
            kernel.start(entering)
            grid.through(
                kernel,
                transmissions,
                lambda stop, first=first: kernel.keep(stop, first),
                lambda *_: None,
                cancel,
            )
            if report is not None:
                report((here[-1] + 1) / (len(beams) + 1))
        places = np.full(shape, -1, dtype=np.int32)
        if keep is not None:
            places[np.ix_(*keep)] = np.arange(len(keep[0]) * len(keep[1])).reshape(
                len(keep[0]), len(keep[1])
            )
        # only the rows and the columns of the aperture
        used_x, column = np.unique(columns, return_inverse=True)
        used_y, row = np.unique(rows, return_inverse=True)
        for number, spectrum in enumerate(spectra):
            for stop in range(len(grid.stops)):
                signals, seen = kernel.combine(
                    stop,
                    column.astype(np.int32),
                    row.astype(np.int32),
                    np.asarray(spectrum, dtype=np.complex128).ravel()[beams],
                    np.ascontiguousarray(turns[0][:, used_x]),
                    np.ascontiguousarray(turns[1][:, used_y]),
                    weights,
                    places,
                    _native_token(cancel),
                )
                yield number, stop, signals, seen
        if report is not None:
            report(1.0)

    def __width(self, thickness: float) -> float:
        """Of the window in Å."""
        if self.window is not None:
            return self.window
        path = self.__path
        # where the outermost waves of the probe meet the two surfaces
        angle = np.arange(72) * np.pi / 36
        k = np.linspace(0.05, 1.0, 20)[:, None] * self.lens._cutoff(path.wavelength)
        kx, ky, step = k * np.cos(angle), k * np.sin(angle), 1e-5
        away = [
            (
                self.lens.phase(kx + dx, ky + dy, path.voltage)
                - self.lens.phase(kx - dx, ky - dy, path.voltage)
            )
            / (4.0 * np.pi * step)
            for dx, dy in ((step, 0.0), (0.0, step))
        ]
        radius = max(
            float(np.hypot(x, y).max())
            for x, y in (
                away,
                (
                    away[0] + thickness * path.wavelength * kx,
                    away[1] + thickness * path.wavelength * ky,
                ),
            )
        )
        return max(25.0, 15.0 + 2.0 * radius)

    def __positions(
        self, grid: _Grid, aperture: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """x and y of the probe, and the size of the area scanned."""
        size = np.array(grid.view.size, dtype=np.float64)
        start = np.zeros(2)
        if self.region is not None:
            start, size = self.region[:2], self.region[2:] - self.region[:2]
        axes = []
        for low, side in zip(start.tolist(), size.tolist()):
            # an image has waves up to twice the aperture
            n = math.floor(4.0 * aperture * side) + 1
            if self.step is not None:
                n = max(1, math.ceil(side / self.step - 1e-9))
            # the points of a region lie in the middle of their steps
            shift = 0.0 if self.region is None else 0.5
            axes.append(low + (np.arange(n) + shift) * side / n)
        return axes[0], axes[1], size

    def __kept(self, grid: _Grid) -> tuple[np.ndarray, np.ndarray] | None:
        """The rows and the columns of the patterns, by increasing wave."""
        if self.patterns is None:
            return None
        most = 1e-3 * self.patterns / grid.path.wavelength * (1 + 1e-9)
        rows, columns = np.argsort(grid.ky), np.argsort(grid.kx)
        return (
            rows[np.abs(grid.ky[rows]) <= most],
            columns[np.abs(grid.kx[columns]) <= most],
        )
