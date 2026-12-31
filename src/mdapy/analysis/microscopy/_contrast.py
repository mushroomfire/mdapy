# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Images of crystal defects by diffraction contrast: the electrons as a few beams,
each a plane wave with an amplitude that varies slowly across the image."""

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from mdapy import _core
from mdapy.analysis._bonds import _elements
from mdapy.analysis._fourier import _kernel_transform
from mdapy.analysis._scattering import (
    _ELECTRON_MASS,
    _LIGHT,
    _electron_wavelength,
    _finite,
)
from mdapy.analysis.microscopy._lens import Lens
from mdapy.analysis.microscopy._multislice import _disc, _grid_size, _order, _voltage
from mdapy.analysis.microscopy._specimen import _frames, _unit, _View
from mdapy.analysis.microscopy._transmission import ExitWave, Micrograph
from mdapy.build._crystal import _directions
from mdapy.calculators import _gpu
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import _native_token
from mdapy.elements import electron_form_factors
from mdapy.errors import Cancelled, InvalidParameter, MissingProperty
from mdapy.units import ELEMENTARY_CHARGE

_native = _core.analysis

# the points of the grid over the waves of the fields, and the width in points of the
# kernel that spreads the atoms, for a relative error of about 1e-6 and 1e-11
_OVERSAMPLING = 1.25
_WIDTH = {"mixed": 10, "double": 20}
# the distance in 1/Å of the points of the tables of the scattering factors
_RADIUS = 0.01
# the angles about the reflection in mrad that are tried when none is given
_ROLLS = np.arange(60.0, 171.0, 2.0)
# the waves in 1/Å up to which other reflections are looked for, and the least
# share of the beam in an answer
_FARTHEST = 4.0
_LEAST = 1e-4
# the largest tilt of the beam in mrad
_STEEPEST = 200.0
_MOST_BEAMS = 64


def _mass_ratio(voltage: float) -> float:
    """The mass of the electrons over that at rest."""
    return 1.0 + ELEMENTARY_CHARGE * voltage * 1e3 / (_ELECTRON_MASS * _LIGHT**2)


def _factors(elements: Sequence[str], k: np.ndarray) -> np.ndarray:
    """(E, K) scattering factors in Å at waves in 1/Å as 1/d."""
    return electron_form_factors(elements, 2.0 * np.pi * k, parametrization="lobato")


def _absorption(element: str, k: np.ndarray, square: float, voltage: float):
    """(K,) float64 the imaginary part in Å of the scattering factor of an atom whose
    mean square displacement is given, from the electrons that it scatters between
    the beams because it moves: half the variance of its phase shift."""
    b = 8.0 * np.pi**2 * square / 3.0
    # over all waves of the plane around the middle of the two: r = t / (1 - t)
    x, w = np.polynomial.legendre.leggauss(160)
    t = 0.5 * (x + 1.0)
    r = 2.0 * t / (1.0 - t)
    weights = w * r / (1.0 - t) ** 2
    x, w = np.polynomial.legendre.leggauss(32)
    angle, turn = 0.25 * np.pi * (x + 1.0), np.pi * w
    across, along = np.outer(r, np.sin(angle)), np.outer(r, np.cos(angle))
    out = np.empty(len(k))
    for i, q in enumerate(k):
        before = np.hypot(along + 0.5 * q, across)
        behind = np.hypot(along - 0.5 * q, across)
        values = _factors([element], np.stack([before, behind]).ravel())[0]
        first, second = values.reshape(2, *before.shape)
        lost = (
            np.exp(-0.25 * b * q * q) - np.exp(-b * (q * q / 8 + 0.5 * r**2))[:, None]
        )
        out[i] = weights @ (first * second * lost) @ turn
    return 0.5 * _mass_ratio(voltage) * _electron_wavelength(voltage) * out


def _between(k: np.ndarray, values: np.ndarray, at: np.ndarray) -> np.ndarray:
    """An even smooth function between its values at the even distances k from 0, by
    the polynomial of degree 7 through the points around."""
    step = k[1]
    every = np.concatenate([values[4:0:-1], values])
    first = np.minimum(np.floor(at / step).astype(np.int64), len(k) - 5)
    t = at / step - first
    out = np.zeros(len(at))
    nodes = np.arange(-3, 5)
    for i, a in enumerate(nodes):
        weight = np.ones(len(at))
        for b in nodes[nodes != a]:
            weight *= (t - b) / (a - b)
        out += weight * every[first + 4 + a]
    return out


@dataclass(frozen=True)
class ContrastWave(Result):
    """The beams behind a crystal, from which bright-field and dark-field images are
    formed.

    Attributes
    ----------
    amplitudes : numpy.ndarray
        (F, D, B, Y, X) complex64, or complex128 in double precision: the amplitude
        of each wave of each beam for each arrangement of the atoms (frame) and
        thickness. The squares of their sizes sum to 1 but for the electrons absorbed.
    beams : numpy.ndarray
        (B, 3) int32 indices of the beams, the first the transmitted one, (0, 0, 0).
    reflection : numpy.ndarray
        (3,) int32 indices of the reflection.
    kx, ky : numpy.ndarray
        (X,) and (Y,) float64 waves from the middle of a beam in 1/Å as 1/d,
        without the factor 2π.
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
    beams: np.ndarray
    reflection: np.ndarray
    kx: np.ndarray
    ky: np.ndarray
    thickness: np.ndarray
    size: np.ndarray
    axes: np.ndarray
    voltage: float
    wavelength: float
    device: str

    def intensity(self) -> np.ndarray:
        """The share of the electrons in each beam, the mean over the frames.

        Returns
        -------
        numpy.ndarray
            (D, B) float64 for each thickness and beam, the mean over the image.
        """
        squares = np.abs(self.amplitudes.astype(np.complex128)) ** 2
        return squares.sum(axis=(3, 4)).mean(axis=0)

    def bright_field(
        self,
        lens: Lens | None = None,
        *,
        depth: int = -1,
        pixel: float | None = None,
        blur: float = 0.0,
        dose: float | None = None,
        seed: int = 0,
        progress: Any = None,
        cancel: Any = None,
    ) -> Micrograph:
        """The image of the transmitted beam, the mean over the frames.

        Parameters
        ----------
        lens : Lens, optional
            The objective lens with its aperture around the beam. Default a lens
            without aberrations that lets all the waves of the beam pass.
        depth : int32, optional
            Which of the thicknesses. Default the largest.
        pixel : float64, optional
            Largest size of a pixel in Å, as for ``ExitWave.image``.
        blur : float64, optional
            Standard deviation in Å of the movement of the sample during the
            exposure along each direction. Default 0.
        dose : float64, optional
            Electrons per Å² of the incident beam, for the noise of counting them.
            Default None, no noise.
        seed : int64, optional
            Seed of the noise. Default 0.

        Returns
        -------
        Micrograph
            The image, its intensity over that of the incident beam.

        Raises
        ------
        InvalidParameter
            For a value out of its range.
        """
        return self.__image(0, lens, depth, pixel, blur, dose, seed, progress, cancel)

    def dark_field(
        self,
        lens: Lens | None = None,
        *,
        beam: tuple[int, int, int] | None = None,
        depth: int = -1,
        pixel: float | None = None,
        blur: float = 0.0,
        dose: float | None = None,
        seed: int = 0,
        progress: Any = None,
        cancel: Any = None,
    ) -> Micrograph:
        """The image of a diffracted beam, the mean over the frames. The beam goes
        along the axis of the lens (centered dark field).

        Parameters
        ----------
        lens : Lens, optional
            As for ``bright_field``, its aperture around the diffracted beam.
        beam : tuple of int32, optional
            The indices of one of ``beams``. Default the reflection.
        depth, pixel, blur, dose, seed : optional
            As for ``bright_field``.

        Returns
        -------
        Micrograph
            The image, its intensity over that of the incident beam.

        Raises
        ------
        InvalidParameter
            For a beam that was not computed or a value out of its range.
        """
        wanted = self.reflection if beam is None else np.asarray(beam)
        found = []
        if wanted.shape == (3,):
            found = np.flatnonzero((self.beams == wanted).all(axis=1)).tolist()
        if not found:
            raise InvalidParameter(
                f"beam must be one of {self.beams.tolist()}, not {beam!r}"
            )
        return self.__image(
            found[0], lens, depth, pixel, blur, dose, seed, progress, cancel
        )

    def __image(
        self, beam, lens, depth, pixel, blur, dose, seed, progress, cancel
    ) -> Micrograph:
        wave = ExitWave(
            amplitudes=self.amplitudes[:, :, beam],
            kx=self.kx,
            ky=self.ky,
            thickness=self.thickness,
            size=self.size,
            axes=self.axes,
            voltage=self.voltage,
            wavelength=self.wavelength,
            device=self.device,
        )
        return wave.image(
            Lens() if lens is None else lens,
            depth=depth,
            pixel=pixel,
            blur=blur,
            dose=dose,
            seed=seed,
            progress=progress,
            cancel=cancel,
        )


class DiffractionContrast:
    """Bright-field, dark-field and weak-beam images of the defects of a crystal in a
    transmission electron microscope, from the positions of the atoms alone.

    Parameters
    ----------
    crystal : System
        The unit cell of the perfect crystal, with an ``element`` column. It names
        the reflection and orients the beam; the sample is not compared with it.
    reflection : tuple of int32
        The indices (h, k, l) of the reflection g in the reciprocal vectors of the
        box of ``crystal``.
    orientation : sequence of three directions, optional
        The directions of the crystal along x, y and z of the sample, as for
        ``build_crystal``. Default the crystal lies in the sample as in its cell.
    excitation_error : float64, optional
        Distance in 1/Å of the reflection from the Ewald sphere along the normal of
        the sample, positive when it lies inside. Default 0, the Bragg condition.
    roll : float64, optional
        Angle in mrad by which the beam is turned about the reflection, away from
        the zone axis. Default None, the angle from 60 to 170 at which the other
        reflections take least from the beam.
    beams : sequence, optional
        The beams that are computed: multiples of the reflection, such as (0, 1),
        or (B, 3) indices. Default None, the row of multiples around those that
        the sphere passes.
    voltage : float64, optional
        Accelerating voltage in kV. Default 200.
    zone_axis : tuple of float64, optional
        The Cartesian direction from the sample toward the source, before the tilt.
        Default (0, 0, 1).
    k_max : float64, optional
        The largest wave in 1/Å, as 1/d, by which the amplitude of a beam varies
        across the image. Default None, 0.15, or less where the beams lie closer
        than 0.3.
    slice_thickness : float64, optional
        Largest thickness in Å of the slabs of the sample. Default 2.5.
    depths : array_like of float64, optional
        Thicknesses in Å at which the beams are kept, each rounded to a slab.
        Default None, the whole sample.
    vibrations : float64 or dict, optional
        Mean square displacement of the atoms <u²>, along the three axes together,
        in Å²: one number, or one for each element. It weakens the reflections and
        absorbs electrons. Default None, atoms at rest and no absorption.
    thermal : bool, optional
        Whether the positions hold the vibrations already, as the frames of a
        simulation: then ``vibrations`` only absorbs. Default False.
    device : {"cpu", "cuda"}, optional
        Where to compute. Default "cpu".
    precision : {"mixed", "double"}, optional
        Precision of the waves. Default "mixed", single precision.

    Attributes
    ----------
    g : numpy.ndarray
        (3,) float64 the reflection in the system in 1/Å as 1/d.
    beams : numpy.ndarray
        (B, 3) int32 indices of the beams.
    roll : float64
        The angle about the reflection in mrad.
    direction : numpy.ndarray
        (3,) float64 the direction in which the electrons travel, a unit vector.
    extinction_distance, absorption_distance : float64
        Of the reflection in Å; the second is infinite without vibrations.

    Raises
    ------
    MissingProperty
        Without an ``element`` column.
    InvalidParameter
        For a value out of its range, a reflection that the crystal does not have or
        that lies along the beam, or beams whose discs of ``k_max`` overlap.
    """

    def __init__(
        self,
        crystal: System,
        reflection: tuple[int, int, int],
        *,
        orientation: Sequence[Sequence[int]] | None = None,
        excitation_error: float = 0.0,
        roll: float | None = None,
        beams: Sequence[int] | Sequence[Sequence[int]] | None = None,
        voltage: float = 200.0,
        zone_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
        k_max: float | None = None,
        slice_thickness: float = 2.5,
        depths: Any = None,
        vibrations: float | Mapping[str, float] | None = None,
        thermal: bool = False,
        device: str = "cpu",
        precision: str = "mixed",
    ):
        if not isinstance(crystal, System):
            raise InvalidParameter(f"crystal must be a System, not {type(crystal)}")
        if "element" not in crystal.table.columns:
            raise MissingProperty("the crystal needs an element column")
        if not len(crystal):
            raise InvalidParameter("the crystal has no atoms")
        self.voltage = _voltage(voltage)
        self.wavelength = _electron_wavelength(self.voltage)
        if not _finite(excitation_error) or abs(excitation_error) > 0.2:
            raise InvalidParameter(
                f"excitation_error must be within 0.2 1/Å, not {excitation_error!r}"
            )
        self.excitation_error = float(excitation_error)
        for name, value in (("slice_thickness", slice_thickness), ("k_max", k_max)):
            if name == "k_max" and value is None:
                continue
            if not _finite(value) or not value > 0:
                raise InvalidParameter(f"{name} must be positive, not {value!r}")
        self.slice_thickness = float(slice_thickness)
        self.depths = None
        if depths is not None:
            d = np.atleast_1d(np.asarray(depths, dtype=np.float64))
            if d.ndim != 1 or not len(d) or not (np.isfinite(d) & (d >= 0)).all():
                raise InvalidParameter("depths must be lengths in Å of at least 0")
            self.depths = np.unique(d)
        if precision not in _gpu.PRECISIONS:
            raise InvalidParameter(
                f"precision must be one of {_gpu.PRECISIONS}, not {precision!r}"
            )
        if device not in _gpu.DEVICES:
            raise InvalidParameter(
                f"device must be one of {_gpu.DEVICES}, not {device!r}"
            )
        self.device, self.precision = device, precision
        self.vibrations, self.thermal = vibrations, bool(thermal)
        if thermal and vibrations is None:
            raise InvalidParameter(
                "thermal needs vibrations too: they set how much is absorbed"
            )
        self.zone_axis = zone_axis
        self.__zone = _unit(zone_axis, "zone_axis")
        self.__crystal = crystal
        matrix = np.asarray(crystal.box.matrix, dtype=np.float64)
        self.__reciprocal = np.linalg.inv(matrix).T @ self.__turn(matrix, orientation).T
        self.__squares(set(crystal["element"].tolist()))
        self.reflection = self.__indices([reflection], "reflection")[0]
        self.g = self.reflection @ self.__reciprocal
        length = np.linalg.norm(self.g)
        across = self.g - (self.g @ self.__zone) * self.__zone
        if not np.linalg.norm(across) > 0.5 * length:
            raise InvalidParameter(
                f"the reflection {self.reflection.tolist()} must be across the beam: "
                "choose another reflection or zone_axis"
            )
        # x along the reflection and y across it, seen from the source
        u = across / np.linalg.norm(across)
        self.__across = np.array([u, np.cross(self.__zone, u)])
        strength = self.__strengths(self.reflection[None])[0]
        total = self.__strengths(np.zeros((1, 3), dtype=np.int32))[0]
        if not abs(strength) > 1e-6 * abs(total):
            raise InvalidParameter(
                f"the crystal has no reflection {self.reflection.tolist()}"
            )
        if roll is None:
            self.roll = self.__best_roll()
        else:
            if not _finite(roll) or abs(roll) > _STEEPEST:
                raise InvalidParameter(
                    f"roll must be an angle of at most {_STEEPEST:.0f} mrad, not {roll!r}"
                )
            self.roll = float(roll)
        self.__incident = self.__beam(self.roll)
        steepest = 1e3 * math.asin(
            min(1.0, float(np.linalg.norm(self.__incident)) * self.wavelength)
        )
        if steepest > _STEEPEST:
            raise InvalidParameter(
                f"the beam would be tilted by {steepest:.0f} mrad, more than "
                f"{_STEEPEST:.0f}: choose a smaller roll, or a zone_axis across which "
                "the reflection lies"
            )
        down = math.sqrt(self.wavelength**-2 - self.__incident @ self.__incident)
        self.direction = self.wavelength * (
            self.__incident @ self.__across - down * self.__zone
        )
        real, imaginary = strength, 0.0
        if vibrations is not None:
            imaginary = self.__strengths(self.reflection[None], lost=True)[0]
        cosine = self.wavelength * math.sqrt(
            down * (down + float(self.__along(self.g[None])[0]))
        )
        self.extinction_distance = float(np.pi * cosine / abs(real))
        self.absorption_distance = (
            float(np.pi * cosine / abs(imaginary)) if imaginary else math.inf
        )
        self.beams = self.__row(beams)
        g = self.beams @ self.__reciprocal @ self.__across.T
        apart = np.linalg.norm(g[:, None] - g[None], axis=2)
        nearest = float(apart[~np.eye(len(g), dtype=bool)].min())
        self.k_max = min(0.15, 0.49 * nearest) if k_max is None else float(k_max)
        if not 2.0 * self.k_max < nearest:
            raise InvalidParameter(
                f"k_max = {self.k_max:g} 1/Å must be below half of the distance of the "
                f"closest beams, {nearest / 2:.4g} 1/Å"
            )

    @staticmethod
    def __turn(matrix: np.ndarray, orientation: Any) -> np.ndarray:
        """(3, 3) the rotation of the crystal from its cell into the sample."""
        if orientation is None:
            return np.eye(3)
        vectors = _directions(orientation, True) @ matrix
        # the first along x and the second in the xy plane, as build_crystal has them
        x = vectors[0] / np.linalg.norm(vectors[0])
        y = vectors[1] - (vectors[1] @ x) * x
        if not np.linalg.norm(y) > 1e-6 * np.linalg.norm(vectors[1]):
            raise InvalidParameter("the directions of orientation must differ")
        y /= np.linalg.norm(y)
        z = np.cross(x, y)
        if not vectors[2] @ z > 0:
            raise InvalidParameter("orientation must be right-handed")
        return np.array([x, y, z])

    @staticmethod
    def __indices(values: Any, name: str) -> np.ndarray:
        """(N, 3) int32 indices of reflections."""
        try:
            hkl = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError):
            hkl = np.zeros(0)
        if hkl.ndim != 2 or hkl.shape[1:] != (3,) or not (hkl == np.rint(hkl)).all():
            raise InvalidParameter(f"{name} must have three integers (h, k, l)")
        if (np.abs(hkl) > 1000).any():
            raise InvalidParameter(f"{name} has indices above 1000")
        return hkl.astype(np.int32)

    def __squares(self, elements: Iterable[str]) -> dict[str, float]:
        """The mean square displacement of each element in Å²."""
        given = self.vibrations
        elements = sorted(elements)
        if given is None:
            return dict.fromkeys(elements, 0.0)
        if isinstance(given, Mapping):
            missing = [e for e in elements if e not in given]
            if missing:
                raise InvalidParameter(f"vibrations have no value for {missing}")
            squares = {e: given[e] for e in elements}
        else:
            squares = dict.fromkeys(elements, given)
        for value in squares.values():
            if not _finite(value) or value < 0:
                raise InvalidParameter(
                    "vibrations must be mean square displacements in Å², at least 0: one "
                    "number, or a dict with one for each element"
                )
        return {e: float(v) for e, v in squares.items()}

    def __strengths(self, hkl: np.ndarray, lost: bool = False) -> np.ndarray:
        """(N,) complex128 by how many radians per Å the crystal turns the phase of
        one beam from another that differs by the reflections; with lost, how much it
        absorbs."""
        symbols = self.__crystal["element"]
        squares = self.__squares(set(symbols.tolist()))
        k = np.linalg.norm(hkl @ self.__reciprocal, axis=1)
        matrix = np.asarray(self.__crystal.box.matrix)
        places = (
            np.asarray(self.__crystal["positions"]) - self.__crystal.box.origin
        ) @ np.linalg.inv(matrix)
        total = np.zeros(len(hkl), dtype=np.complex128)
        for element, square in squares.items():
            if lost:
                f = _absorption(element, k, square, self.voltage)
            else:
                f = _factors([element], k)[0] * np.exp(
                    -2.0 * np.pi**2 * square / 3.0 * k**2
                )
            for place in places[symbols == element]:
                total += f * np.exp(-2j * np.pi * (hkl @ place))
        return total * (
            _mass_ratio(self.voltage) * self.wavelength / abs(np.linalg.det(matrix))
        )

    def __along(self, k: np.ndarray, incident: np.ndarray | None = None) -> np.ndarray:
        """(N,) by how much a beam that differs from the incident one across the
        sample as the vectors k (N, 3) is longer along the normal, in 1/Å."""
        k0 = self.__incident if incident is None else incident
        full = self.wavelength**-2
        sideways = k0 + k @ self.__across.T
        left = full - np.einsum("ij,ij->i", sideways, sideways)
        start = k0 @ k0
        with np.errstate(invalid="ignore"):
            return (start - full + left) / (np.sqrt(left) + math.sqrt(full - start))

    def __beam(self, roll: float) -> np.ndarray:
        """(2,) the incident wave across the sample, along the reflection and across
        it, in 1/Å, for the excitation error of the reflection."""
        across = math.sin(1e-3 * roll) / self.wavelength
        wanted = self.excitation_error - self.g @ self.__zone
        low, high = -0.6 / self.wavelength, 0.6 / self.wavelength
        for _ in range(80):
            middle = 0.5 * (low + high)
            # the error falls as the beam tilts toward the reflection
            here = self.__along(self.g[None], np.array([middle, across]))[0]
            low, high = (middle, high) if here > wanted else (low, middle)
        return np.array([0.5 * (low + high), across])

    def __near(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The reflections (N, 3) within the largest wave, their vectors (N, 3) and
        what they turn the phase (N,) in radians per Å, but for the transmitted
        beam."""
        reach = np.floor(
            (_FARTHEST + 0.7)
            * np.linalg.norm(np.asarray(self.__crystal.box.matrix), axis=1)
        ).astype(int)
        grid = np.meshgrid(*(np.arange(-r, r + 1) for r in reach), indexing="ij")
        hkl = np.stack(grid, axis=-1).reshape(-1, 3).astype(np.int32)
        g = hkl @ self.__reciprocal
        # the Ewald sphere of the tilts that are possible lies within a cone
        height = np.abs(g @ self.__zone)
        flat = np.linalg.norm(g @ self.__across.T, axis=1)
        keep = (flat < _FARTHEST) & (flat > 1e-9)
        keep &= height < 0.21 * flat + self.wavelength * flat**2 + 0.05
        hkl, g = hkl[keep], g[keep]
        return hkl, g, np.abs(self.__strengths(hkl))

    def __excited(self, g: np.ndarray, strengths: np.ndarray, incident: np.ndarray):
        """The excitation errors (N,) in 1/Å and the extinction distances (N,) in Å
        of reflections, and the largest share of the beam (N,) that each would take
        alone."""
        longer = self.__along(g, incident)
        errors = longer + g @ self.__zone
        down = math.sqrt(self.wavelength**-2 - incident @ incident)
        cosines = self.wavelength * np.sqrt(down * (down + longer))
        # one that the crystal does not have is infinitely far
        distances = np.pi * cosines / np.maximum(strengths, 1e-15)
        return errors, distances, 1.0 / (1.0 + (errors * distances) ** 2)

    def __best_roll(self) -> float:
        """The angle at which the reflections outside the row take least."""
        hkl, g, strengths = self.__near()
        others = np.cross(hkl, self.reflection).any(axis=1)
        # those that the crystal does not have would count at an error of 0
        others &= strengths > 1e-6 * strengths.max()
        g, strengths = g[others], strengths[others]
        lost = np.array(
            [self.__excited(g, strengths, self.__beam(r))[2].sum() for r in _ROLLS]
        )
        # the smallest angle among equals, whatever the rounding
        return float(_ROLLS[np.flatnonzero(lost <= lost.min() * (1 + 1e-6))[0]])

    def __row(self, beams: Any) -> np.ndarray:
        """(B, 3) int32 the beams, the transmitted one first, then the reflection."""
        if beams is None:
            # the multiple of the reflection that the sphere passes through
            order = 1.0 + 2.0 * self.excitation_error / (
                self.wavelength * float(self.g @ self.g)
            )
            first, last = math.floor(min(order, 0.0)), math.ceil(max(order, 1.0))
            multiples: Any = np.arange(max(first, -2) - 3, min(last, 3) + 4)
        else:
            multiples = np.asarray(beams)
        if multiples.ndim == 1:
            if multiples.dtype.kind not in "iu":
                raise InvalidParameter("beams must be multiples of the reflection")
            hkl = self.__indices(multiples[:, None] * self.reflection, "beams")
        else:
            hkl = self.__indices(multiples, "beams")
        zero = (hkl == 0).all(axis=1)
        chosen = (hkl == self.reflection).all(axis=1)
        if not zero.any() or not chosen.any():
            raise InvalidParameter(
                "beams must hold the transmitted beam and the reflection"
            )
        if len(np.unique(hkl, axis=0)) < len(hkl) or len(hkl) > _MOST_BEAMS:
            raise InvalidParameter(
                f"beams must differ and be at most {_MOST_BEAMS}, not {hkl.tolist()}"
            )
        return hkl[np.argsort(np.where(zero, 0, np.where(chosen, 1, 2)), kind="stable")]

    def reflections(self) -> pl.DataFrame:
        """The reflections of the crystal that the beam excites, to judge whether the
        two beams are alone.

        Returns
        -------
        polars.DataFrame
            The indices ``h``, ``k``, ``l`` (int32); ``length``, 1/d in 1/Å;
            ``excitation_error`` in 1/Å; ``extinction_distance`` in Å; and
            ``share``, the largest part of the beam that the reflection would take
            alone (float64), the largest first, down to 1e-4.
        """
        hkl, g, strengths = self.__near()
        errors, distances, shares = self.__excited(g, strengths, self.__incident)
        keep = np.flatnonzero((shares > _LEAST) & (strengths > 1e-6 * strengths.max()))
        keep = keep[np.lexsort((*hkl[keep].T[::-1], -shares[keep].round(9)))]
        return pl.DataFrame(
            {
                "h": hkl[keep, 0],
                "k": hkl[keep, 1],
                "l": hkl[keep, 2],
                "length": np.linalg.norm(g[keep], axis=1),
                "excitation_error": errors[keep],
                "extinction_distance": distances[keep],
                "share": shares[keep],
            }
        )

    def compute(
        self,
        system: System | Iterable[System],
        *,
        progress: Any = None,
        cancel: Any = None,
    ) -> ContrastWave:
        """The beams behind a sample.

        Parameters
        ----------
        system : System or iterable of System
            The sample, or frames of it in the same box, with an ``element`` column.
            Across the beam it repeats with its box, of which two vectors must be
            perpendicular to ``zone_axis`` and to each other.

        Returns
        -------
        ContrastWave
            The amplitudes of the beams.

        Raises
        ------
        MissingProperty
            Without an ``element`` column.
        InvalidParameter
            For a box that the beam does not see as a rectangle, an element without a
            scattering factor, or a depth behind the sample.
        """
        frames = _frames(system)
        view = _View.of(frames, self.zone_axis)
        elements = sorted({e for frame in frames for e in _elements(frame)[0]})
        settings, stops = self.__settings(view, elements or ["H"])
        rows, columns = 2 * settings["limits"][0] + 1, 2 * len(settings["limits"]) - 1
        single = self.precision == "mixed"
        amplitudes = np.zeros(
            (len(frames), len(stops), len(self.beams), rows, columns),
            dtype=np.complex64 if single else np.complex128,
        )
        module = _native if self.device == "cpu" else _gpu.cuda()
        kernel_type = getattr(module, "FewBeamsSingle" if single else "FewBeamsDouble")
        for index, frame in enumerate(frames):

            def report(done: int, index: int = index) -> None:
                if progress is not None:
                    count = settings["slabs"]
                    progress(index * count + done, len(frames) * count)

            settings["positions"] = np.ascontiguousarray(
                frame["positions"], dtype=np.float64
            )
            present, among = _elements(frame)
            places = np.array([elements.index(e) for e in present] or [0], np.int32)
            settings["kinds"] = places[among]
            kernel = kernel_type(settings)
            self.__through(kernel, stops, amplitudes[index], report, cancel)
        thickness = np.minimum(stops * settings["step"], view.thickness)
        limits = settings["limits"]
        return ContrastWave(
            amplitudes=np.fft.fftshift(amplitudes, axes=(3, 4)),
            beams=self.beams,
            reflection=self.reflection,
            kx=np.fft.fftshift(_order(len(limits) - 1)) / view.size[0],
            ky=np.fft.fftshift(_order(int(limits[0]))) / view.size[1],
            thickness=thickness,
            size=np.array(view.size),
            axes=view.axes,
            voltage=self.voltage,
            wavelength=self.wavelength,
            device=self.device,
        )

    @staticmethod
    def __through(
        kernel: Any,
        stops: np.ndarray,
        out: np.ndarray,
        report: Callable[[int], None],
        cancel: Any,
    ) -> None:
        """Takes the beams through the sample, their spectra at each stop into out."""
        token = _native_token(cancel)
        at = 0
        for number, stop in enumerate(stops.tolist()):
            while at < stop:
                if cancel is not None and cancel.cancelled:
                    raise Cancelled("the diffraction contrast was cancelled")
                count = min(16, stop - at)
                kernel.advance(at, count, token)
                at += count
                report(at)
            out[number] = kernel.spectra()

    def __settings(
        self, view: _View, elements: list[str]
    ) -> tuple[dict[str, Any], np.ndarray]:
        """What the kernels take but for the atoms, and the slabs behind which the
        beams are kept."""
        size = np.array(view.size)
        slabs = max(1, math.ceil(view.thickness / self.slice_thickness - 1e-9))
        # a layer of atoms has no thickness
        thickness = view.thickness if view.thickness > 0 else 1e-3
        step = thickness / slabs
        stops = np.array([slabs])
        if self.depths is not None:
            if self.depths[-1] > max(view.thickness, view.height) * (1 + 1e-9):
                raise InvalidParameter(
                    f"a depth of {self.depths[-1]:g} Å lies behind the sample, which is "
                    f"{view.thickness:g} Å thick"
                )
            stops = np.unique(np.minimum(np.rint(self.depths / step), slabs))
            stops = stops.astype(np.int64)
        # the beams as waves of the box; those of a row stay evenly spaced
        turn = self.__across @ view.axes.T  # from the frame of the reflection
        waves = np.rint(self.beams @ self.__reciprocal @ view.axes.T * size)
        if not np.cross(self.beams, self.reflection).any():
            along = np.flatnonzero(self.reflection)[0]
            waves = (self.beams[:, along] // self.reflection[along])[:, None] * waves[1]
        waves = waves.astype(np.int32)
        flat = waves / size
        incident = self.__incident @ turn
        down = math.sqrt(self.wavelength**-2 - incident @ incident)
        longer = self.__along(flat @ view.axes)
        # the differences of the beams, one of each pair of opposite ones
        heights = self.beams @ self.__reciprocal @ view.zone
        numbers = {(0, 0): 0}
        depth = [0.0]
        pairs = np.zeros((len(waves), len(waves)), dtype=np.int32)
        for a in range(len(waves)):
            for b in range(len(waves)):
                d = (int(waves[a, 0] - waves[b, 0]), int(waves[a, 1] - waves[b, 1]))
                opposite = d < (0, 0)
                d = (-d[0], -d[1]) if opposite else d
                if d not in numbers:
                    numbers[d] = len(numbers)
                    depth.append(abs(float(heights[a] - heights[b])))
                pairs[a, b] = -(numbers[d] + 1) if opposite else numbers[d] + 1
        # the line along which the transmitted beam and the reflection keep their
        # phases, and across the reflection that of the incident beam
        u = flat[1] / np.linalg.norm(flat[1])
        v = np.array([-u[1], u[0]])
        lean = (incident @ v / down) * v - longer[1] / np.linalg.norm(flat[1]) * u
        limits = _disc(self.k_max, *view.size)
        fields = _disc(2.0 * self.k_max, *view.size)
        width = _WIDTH[self.precision]
        reach = (len(fields) - 1, int(fields[0]))
        shape = [
            _grid_size(
                max(
                    width,
                    math.ceil(2.0 * _OVERSAMPLING * f) + 1,
                    f + 2 * r + 1,
                )
            )
            for f, r in zip(reach, (len(limits) - 1, int(limits[0])))
        ]
        beta = 0.97 * np.pi * (1.0 - 0.5 / _OVERSAMPLING) * width
        corners = (np.abs(np.array(list(numbers))) + reach) / size
        farthest = float(
            np.linalg.norm(np.column_stack([corners, depth]), axis=1).max()
        )
        phases, absorption = self.__tables(elements, farthest, size)
        settings: dict[str, Any] = dict(
            nx=shape[0],
            ny=shape[1],
            limits=limits,
            field_limits=fields,
            unspread_x=1.0
            / _kernel_transform(np.arange(reach[0] + 1), shape[0], width, beta),
            unspread_y=1.0
            / _kernel_transform(np.arange(reach[1] + 1), shape[1], width, beta),
            lx=float(size[0]),
            ly=float(size[1]),
            wavelength=self.wavelength,
            tilt_x=float(incident[0]),
            tilt_y=float(incident[1]),
            slabs=slabs,
            step=step,
            waves=waves,
            shares=1.0 / np.sqrt(self.wavelength * (down + longer)),
            steps=np.array(list(numbers), dtype=np.int32),
            along=np.array(depth),
            pairs=pairs,
            radius=_RADIUS,
            phases=phases,
            absorption=absorption,
            width=width,
            beta=beta,
            axes=np.concatenate([view.axes.ravel(), view.zone]),
            corner=np.asarray(view.corner, dtype=np.float64),
            top=float(view.top),
            thickness=thickness,
            periodic=view.periodic,
            lean=lean,
        )
        return settings, stops

    def __tables(self, elements: list[str], farthest: float, size: np.ndarray):
        """(E, R) float64 the phase shift of a wave by an atom of each element at
        multiples of _RADIUS, and what it absorbs, or None."""
        squares = self.__squares(elements)
        k = np.arange(math.ceil(farthest / _RADIUS) + 5) * _RADIUS
        over = _mass_ratio(self.voltage) * self.wavelength / float(size[0] * size[1])
        phases = _factors(elements, k) * over
        if self.vibrations is None:
            return phases, None
        if not self.thermal:
            for row, element in zip(phases, elements):
                row *= np.exp(-2.0 * np.pi**2 * squares[element] / 3.0 * k**2)
        coarse = np.arange(math.ceil(k[-1] / 0.05) + 6) * 0.05
        absorption = np.array(
            [
                _between(coarse, _absorption(e, coarse, squares[e], self.voltage), k)
                for e in elements
            ]
        )
        return phases, absorption * over
