# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Electron waves through a sample, plane of atoms by plane of atoms."""

import math
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import numpy as np

from mdapy import _core
from mdapy.analysis._fourier import _kernel_transform
from mdapy.analysis._scattering import (
    _ELECTRON_MASS,
    _LIGHT,
    _electron_wavelength,
    _finite,
)
from mdapy.analysis.microscopy._bonding import _REACH as _BONDS
from mdapy.analysis.microscopy._bonding import BondingPotential, _Crystal
from mdapy.analysis.microscopy._specimen import _frames, _samples, _View
from mdapy.calculators import _gpu
from mdapy.core.system import System
from mdapy.core.threads import _native_token
from mdapy.elements import electron_form_factors
from mdapy.errors import Cancelled, InvalidParameter
from mdapy.units import ELEMENTARY_CHARGE

_native = _core.analysis

# how far the potentials reach, in units of k_max, on a grid with room for waves up
# to 3 k_max: near a heavy nucleus the phase is so large that the waves within
# k_max come from those beyond too
_REACH = 2.75
# the width in points of the kernel that spreads the atoms, for a relative error
# of about 1e-6 and 1e-10 at that reach
_WIDTH = {"mixed": 16, "double": 28}
# the potential of an atom between two planes: what varies slowly across the beam
# is shared by both, the rest lies on the nearer one. A wave k changes its phase
# by π λ k² Δ from plane to plane; the shared part falls as exp(-(this / _SHARED)²),
# but at least to 1e-10 at half of the reach, all that its grid of half as many
# points along each axis holds
_SHARED = 0.3
_SHARED_END = 4.8
# the distance in 1/Å of the points at which the scattering factors are computed
_RADIUS = 0.002
# the most bytes of the transmissions kept at a time on the processor
_KEPT = 2**29


def _grid_size(least: int) -> int:
    """The smallest number not below least that is a product of 2, 3, 5 and 7."""
    while True:
        k = least
        for p in (2, 3, 5, 7):
            while k % p == 0:
                k //= p
        if k == 1:
            return least
        least += 1


def _voltage(value: Any) -> float:
    if not _finite(value) or not value > 0:
        raise InvalidParameter(f"voltage must be positive, not {value!r}")
    return float(value)


def _disc(k_max: float, lx: float, ly: float) -> np.ndarray:
    """(reach along x + 1,) int32: the largest wave along y at each along x of the
    waves up to k_max of a box; the first is the reach along y."""
    h = np.arange(int(k_max * lx) + 1)
    across = np.sqrt(np.maximum(k_max**2 - (h / lx) ** 2, 0.0))
    return (across * ly).astype(np.int32)


def _order(reach: int) -> np.ndarray:
    """The waves -reach, ..., reach in the order of the kernels, 0, 1, ...,
    reach, -reach, ..., -1."""
    return np.fft.ifftshift(np.arange(-reach, reach + 1))


class _Path:
    """The settings of a calculation: how electrons go through a sample. The
    classes for images and patterns hold one."""

    def __init__(
        self,
        voltage: Any,
        k_max: Any,
        slice_thickness: Any,
        zone_axis: Any,
        tilt: Any,
        depths: Any,
        vibrations: Any,
        samples: Any,
        seed: Any,
        bonding: Any,
        device: str,
        precision: str,
    ):
        self.voltage = _voltage(voltage)
        self.wavelength = _electron_wavelength(self.voltage)
        for name, value in (("k_max", k_max), ("slice_thickness", slice_thickness)):
            if not _finite(value) or not value > 0:
                raise InvalidParameter(f"{name} must be positive, not {value!r}")
        self.k_max = float(k_max)
        self.slice_thickness = float(slice_thickness)
        self.zone_axis = zone_axis
        angle = np.asarray(tilt, dtype=np.float64)
        if angle.shape != (2,) or not (np.abs(angle) < 200).all():
            raise InvalidParameter(
                f"tilt must be two angles in mrad, below 200, not {tilt!r}"
            )
        self.tilt = (float(angle[0]), float(angle[1]))
        steepest = self.k_max * self.wavelength + np.hypot(*np.sin(1e-3 * angle))
        if steepest >= 1.0:
            raise InvalidParameter(
                f"k_max = {self.k_max:g} 1/Å is no angle for electrons of "
                f"{self.voltage:g} kV: it must be below 1/λ = {1 / self.wavelength:.4g} 1/Å"
            )
        self.depths = None
        if depths is not None:
            d = np.atleast_1d(np.asarray(depths, dtype=np.float64))
            if d.ndim != 1 or not len(d) or not (np.isfinite(d) & (d >= 0)).all():
                raise InvalidParameter("depths must be lengths in Å of at least 0")
            self.depths = np.unique(d)
        if isinstance(samples, bool) or not isinstance(samples, (int, np.integer)):
            samples = 0
        if samples < 1:
            raise InvalidParameter("samples must be a positive integer")
        self.vibrations, self.samples, self.seed = vibrations, int(samples), seed
        if bonding is not None and not isinstance(bonding, BondingPotential):
            raise InvalidParameter(
                f"bonding must be a BondingPotential, not {type(bonding)}"
            )
        self.bonding = bonding
        if precision not in _gpu.PRECISIONS:
            raise InvalidParameter(
                f"precision must be one of {_gpu.PRECISIONS}, not {precision!r}"
            )
        if device not in _gpu.DEVICES:
            raise InvalidParameter(
                f"device must be one of {_gpu.DEVICES}, not {device!r}"
            )
        self.device, self.precision = device, precision

    def kernels(
        self,
        system: System | Iterable[System],
        window: Callable[[float], float] | None = None,
    ) -> Iterator[tuple["_Grid", Any, int, int]]:
        """The grid, the kernel with the atoms, the number and the count of each
        arrangement of the atoms. window returns the width of the windows of probes
        for the thickness of the sample."""
        frames = _frames(system)
        view = _View.of(frames, self.zone_axis)
        elements = sorted({e for f in frames for e in set(f["element"].tolist())})
        total = len(frames) * (1 if self.vibrations is None else self.samples)
        grid = _Grid(
            self,
            view,
            elements or ["H"],
            None if window is None else window(view.thickness),
        )
        crystal = None
        if self.bonding is not None:
            crystal = _Crystal(self.bonding, view, frames[0])
            grid.bind(self.bonding, crystal.members)
        each = 1 if self.vibrations is None else self.samples
        site = None
        for index, (positions, symbols) in enumerate(
            _samples(frames, self.vibrations, self.samples, self.seed)
        ):
            xy, depth = view.place(positions)
            kind = np.searchsorted(np.array(grid.elements), symbols)
            if crystal is not None and index % each == 0:
                # the sites of the frame, which its vibrations do not change
                at = crystal.sites(frames[index // each])
                site = np.searchsorted(crystal.members, at)
            yield grid, grid.kernel(xy, depth, kind, site), index, total

    def waves(
        self,
        system: System | Iterable[System],
        start: Callable[["_Grid"], np.ndarray],
        progress: Any,
        cancel: Any,
    ) -> Iterator[tuple["_Grid", np.ndarray]]:
        """The grid, and the spectra (waves, depths, rows, columns) complex64, or
        complex128 in double precision, in the order of the kernels, for each arrangement of the atoms. start
        returns the spectra (waves, rows, columns) of the waves that enter."""
        entering = None
        for grid, kernel, index, total in self.kernels(system):
            entering = start(grid) if entering is None else entering

            def report(done: int, count: int, index: int = index) -> None:
                if progress is not None:
                    progress(index * count + done, total * count)

            yield grid, grid.run(kernel, entering, report, cancel)


class _Grid:
    """The grids of a sample: the points of the plane, the waves on them and the
    planes of the atoms. With a window, the waves are probes that see the part of
    the sample within this width in Å."""

    def __init__(
        self,
        path: _Path,
        view: _View,
        elements: list[str],
        window: float | None = None,
    ):
        self.path, self.view, self.elements = path, view, elements
        thickness = view.thickness
        lx, ly = view.size
        limits = _disc(path.k_max, lx, ly)
        self.reach = (len(limits) - 1, int(limits[0]))  # of x and y
        least = [3 * r + 1 for r in self.reach]
        if window is not None:
            # so close that the waves of a window of any width fit
            least = [math.ceil(3.0 * path.k_max * side) + 1 for side in view.size]
        self.shape = tuple(_grid_size(max(n, _WIDTH[path.precision])) for n in least)
        #: the points and the width in Å of the grid of the waves
        self.points, self.size = self.shape, view.size
        if window is not None:
            wanted = (
                _grid_size(math.ceil(window / s * n))
                for s, n in zip(view.size, self.shape)
            )
            self.points = tuple(min(m, n) for m, n in zip(wanted, self.shape))
            self.size = tuple(
                s * m / n for s, m, n in zip(view.size, self.points, self.shape)
            )
        self.steps = max(1, math.ceil(thickness / path.slice_thickness - 1e-9))
        if thickness == 0:
            self.steps = 0
        self.step = thickness / max(1, self.steps)
        #: the waves of the columns and of the rows of a spectrum in 1/Å
        wave_limits = _disc(path.k_max, *self.size)
        self.kx = _order(len(wave_limits) - 1) / self.size[0]
        self.ky = _order(int(wave_limits[0])) / self.size[1]
        # the planes before which the waves are kept; the number of planes for
        # the waves behind the sample
        planes = np.array([self.steps + 1])
        if path.depths is not None:
            most = max(thickness, view.height)
            if path.depths[-1] > most * (1 + 1e-9):
                raise InvalidParameter(
                    f"a depth of {path.depths[-1]:g} Å lies behind the box, which is "
                    f"{most:g} Å thick"
                )
            planes = np.rint(path.depths / max(self.step, 1e-30)).astype(np.int64)
            planes = np.unique(np.where(planes >= self.steps, self.steps + 1, planes))
        self.stops = planes
        #: the depths of the waves kept in Å
        self.depths = np.minimum(planes, self.steps) * self.step
        self.__held = None  # the kernel that holds the transmissions of all planes
        width = _WIDTH[path.precision]
        self.__settings: dict[str, Any] = dict(
            nx=self.shape[0],
            ny=self.shape[1],
            size=np.array(view.size, dtype=np.float64),
            wavelength=path.wavelength,
            tilt=np.sin(1e-3 * np.array(path.tilt)) / path.wavelength,
            step=self.step,
            limits=limits,
            phases=self.__phases(),
            radius=_RADIUS,
            bonds=np.zeros((0, 1, 1), dtype=np.complex64),
            width=width,
            beta=self.beta,
            wave_nx=self.points[0],
            wave_ny=self.points[1],
            wave_limits=wave_limits,
        )
        # both parts reach as far on their grids
        for name, finer in (("slow", 1), ("rest", 2)):
            disc = _disc(0.5 * finer * _REACH * path.k_max, lx, ly)
            self.__settings[name] = (
                disc,
                *(
                    1.0
                    / _kernel_transform(np.arange(r + 1), finer * n, width, self.beta)
                    for r, n in zip((len(disc) - 1, int(disc[0])), self.shape)
                ),
            )

    def __strength(self) -> float:
        """The phase shift in radians of a wave of the potential by an atom of a
        scattering factor of 1 Å."""
        # the phase shift is σ times the projected potential, whose transform is
        # h² f / 2π m0 e, with σ = 2π m e λ / h²: (m / m0) λ f; a beam tilted by an
        # angle goes through a slab along a path longer by one over its cosine
        path, (lx, ly) = self.path, self.view.size
        energy = ELEMENTARY_CHARGE * path.voltage * 1e3
        gamma = 1.0 + energy / (_ELECTRON_MASS * _LIGHT**2)
        cosine = math.sqrt(
            1.0 - sum(math.sin(1e-3 * angle) ** 2 for angle in path.tilt)
        )
        return gamma * path.wavelength / (lx * ly * cosine)

    def bind(self, bonding: BondingPotential, members: np.ndarray) -> None:
        """Takes what the bonds of a crystal add to the potentials of the atoms on
        each of these sites, on the grid of what varies slowly."""
        disc, unspread_x, unspread_y = self.__settings["slow"]
        lx, ly = self.view.size
        x = _order(min(int(_BONDS * lx), len(disc) - 1))
        y = _order(min(int(_BONDS * ly), int(disc[0])))
        factors = bonding._factors(x / lx, y / ly, self.view.axes)[members]
        factors = factors * self.__strength() * unspread_x[np.abs(x)]
        factors *= unspread_y[np.abs(y)][:, None]
        self.__settings["bonds"] = factors.astype(np.complex64)

    def __phases(self) -> np.ndarray:
        """(2 elements, radii) float64: the phase shift in radians that an atom at
        the origin gives a wave of the potential, at multiples of _RADIUS: the part
        that is shared by two planes of every element, then the rest of each."""
        path = self.path
        radii = np.arange(math.ceil(_REACH * path.k_max / _RADIUS) + 5) * _RADIUS
        phases = electron_form_factors(
            self.elements, 2.0 * np.pi * radii, parametrization="lobato"
        )
        phases = phases * self.__strength()
        turn = np.pi * path.wavelength * radii**2 * self.step / _SHARED
        end = _SHARED_END * (2.0 * radii / (_REACH * path.k_max)) ** 2
        shared = np.exp(-(np.maximum(turn, end) ** 2))
        return np.concatenate([phases * shared, phases * (1.0 - shared)])

    @property
    def beta(self) -> float:
        """The shape of the kernel that spreads the atoms."""
        # as wide as the waves folded back from beyond the grid allow
        oversampling = 3.0 / _REACH
        return 0.97 * np.pi * (1 - 0.5 / oversampling) * _WIDTH[self.path.precision]

    def kernel(
        self,
        xy: np.ndarray,
        depth: np.ndarray,
        kind: np.ndarray,
        site: np.ndarray | None = None,
    ) -> Any:
        """The compiled multislice of the atoms, and of their sites with bonds."""
        kinds, steps = len(self.elements), self.steps
        every_kind = 2 * kinds + len(self.__settings["bonds"])
        at = depth / self.step if steps else np.zeros(len(depth))
        plane = np.minimum(np.floor(at).astype(np.int64), max(steps - 1, 0))
        part = at - plane
        # an atom on a plane but for rounding belongs to it alone
        part = np.where(part < 1e-9, 0.0, np.where(part > 1 - 1e-9, 1.0, part))
        # the slow part on the plane before the atom and on that behind it, by its
        # distance from them, then the rest on the nearer
        every = np.arange(len(depth))
        atoms = np.concatenate([every, every, every])
        planes = np.concatenate([plane, plane + 1, plane + (part > 0.5)])
        weights = np.concatenate([1.0 - part, part, np.ones(len(depth))])
        parts = [kind, kind, kind + kinds]
        if site is not None:
            # what the bonds add, which varies slowly, as the slow part
            atoms = np.concatenate([atoms, every, every])
            planes = np.concatenate([planes, plane, plane + 1])
            weights = np.concatenate([weights, 1.0 - part, part])
            parts += [2 * kinds + site, 2 * kinds + site]
        blocks = np.concatenate(parts) + planes * every_kind
        there = np.flatnonzero(weights)
        order = there[np.argsort(blocks[there], kind="stable")]
        count = (steps + 1) * every_kind
        offsets = np.zeros(count + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(np.bincount(blocks[there], minlength=count))
        points = 2.0 * xy[atoms[order]] / self.view.size * self.shape
        single = self.path.precision == "mixed"
        module = _native if self.path.device == "cpu" else _gpu.cuda()
        kind_of = "MultisliceSingle" if single else "MultisliceDouble"
        return getattr(module, kind_of)(
            **self.__settings,
            x=np.ascontiguousarray(points[:, 0]),
            y=np.ascontiguousarray(points[:, 1]),
            weights=weights[order],
            offsets=offsets,
        )

    @property
    def kind(self) -> type:
        """The complex numbers of the waves."""
        return np.complex64 if self.path.precision == "mixed" else np.complex128

    @property
    def bytes_of_plane(self) -> int:
        """Of the transmission of a plane."""
        return self.shape[0] * self.shape[1] * np.dtype(self.kind).itemsize

    def run(
        self,
        kernel: Any,
        entering: np.ndarray,
        report: Callable[[int, int], None],
        cancel: Any,
    ) -> np.ndarray:
        """The spectra (waves, depths, rows, columns) of waves of the spectra
        entering at each stop."""
        kernel.start(np.ascontiguousarray(entering, dtype=self.kind))
        spectra: list[np.ndarray] = []
        self.through(
            kernel, _KEPT, lambda _: spectra.append(kernel.spectra()), report, cancel
        )
        return np.stack(spectra, axis=1)

    def forget(self) -> None:
        """Lets the last kernel go."""
        self.__held = None

    def through(
        self,
        kernel: Any,
        kept: int,
        record: Callable[[int], None],
        report: Callable[[int, int], None],
        cancel: Any,
    ) -> None:
        """Takes the waves of a kernel through the sample and calls record with
        the number of each stop there. At most kept bytes of transmissions are
        held at a time; all of them, once computed, serve the next waves too."""
        token = _native_token(cancel)
        chunk = 2 * max(1, kept // (2 * self.bytes_of_plane))
        planes = self.steps + 1
        number = 0
        for first in range(0, planes, chunk):
            last = min(first + chunk, planes)
            if first >= self.stops[-1]:
                break
            if cancel is not None and cancel.cancelled:
                raise Cancelled("the multislice calculation was cancelled")
            if self.__held is not kernel:
                kernel.load(first, last - first, token)
                self.__held = kernel if last - first == planes else None
            at = first
            for stop in self.stops[(self.stops >= first) & (self.stops < last)]:
                kernel.propagate(at, int(stop) - at, token)
                record(number)
                number += 1
                at = int(stop)
            kernel.propagate(at, last - at, token)
            report(last, planes)
        if self.stops[-1] == planes:
            record(number)
