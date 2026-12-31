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
from mdapy.analysis.microscopy._specimen import _frames, _samples, _View
from mdapy.calculators import _gpu
from mdapy.core.system import System
from mdapy.core.threads import _native_token
from mdapy.elements import electron_form_factors
from mdapy.errors import Cancelled, InvalidParameter
from mdapy.units import ELEMENTARY_CHARGE

_native = _core.analysis

# the width in points of the kernel that spreads the atoms, for a relative
# error of about 1e-6 and 1e-10 on a grid 1.5 times as fine as the waves need
_WIDTH = {"mixed": 8, "double": 14}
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
        if precision not in _gpu.PRECISIONS:
            raise InvalidParameter(
                f"precision must be one of {_gpu.PRECISIONS}, not {precision!r}"
            )
        if device not in _gpu.DEVICES:
            raise InvalidParameter(
                f"device must be one of {_gpu.DEVICES}, not {device!r}"
            )
        self.device, self.precision = device, precision

    def waves(
        self,
        system: System | Iterable[System],
        start: Callable[["_Grid"], np.ndarray],
        progress: Any,
        cancel: Any,
    ) -> Iterator[tuple["_Grid", np.ndarray]]:
        """The grid, and the spectra (waves, depths, rows, columns) complex128 in
        the order of the kernels, for each arrangement of the atoms. start
        returns the spectra (waves, rows, columns) of the waves that enter."""
        frames = _frames(system)
        view = _View.of(frames[0].box, self.zone_axis)
        elements = sorted({e for f in frames for e in set(f["element"].tolist())})
        total = len(frames) * (1 if self.vibrations is None else self.samples)
        grid = None
        for index, (positions, symbols) in enumerate(
            _samples(frames, self.vibrations, self.samples, self.seed)
        ):
            xy, depth, thickness = view.place(positions)
            if grid is None or thickness != grid.thickness:
                grid = _Grid(self, view, thickness, elements or ["H"])
                entering = start(grid)
            kind = np.searchsorted(np.array(grid.elements), symbols)
            kernel = grid.kernel(xy, depth, kind)

            def report(done: int, count: int, index: int = index) -> None:
                if progress is not None:
                    progress(index * count + done, total * count)

            yield grid, grid.run(kernel, entering, report, cancel)


class _Grid:
    """The grids of a sample: the points of the plane, the waves on them and the
    planes of the atoms."""

    def __init__(self, path: _Path, view: _View, thickness: float, elements: list[str]):
        self.path, self.view, self.elements = path, view, elements
        self.thickness = thickness
        lx, ly = view.size
        self.reach = (int(path.k_max * lx), int(path.k_max * ly))  # of x and y
        self.shape = tuple(
            _grid_size(max(3 * r + 1, _WIDTH[path.precision])) for r in self.reach
        )
        self.steps = max(1, math.ceil(thickness / path.slice_thickness - 1e-9))
        if thickness == 0:
            self.steps = 0
        self.step = thickness / max(1, self.steps)
        # the largest wave along y at each along x, of the waves and of the
        # potentials, which reach twice as far
        self.limits = [
            np.minimum(
                np.sqrt(np.maximum((n * path.k_max) ** 2 - (h / lx) ** 2, 0.0)) * ly,
                n * self.reach[1],
            ).astype(np.int32)
            for n, h in ((n, np.arange(n * self.reach[0] + 1)) for n in (1, 2))
        ]
        #: the waves of the columns and of the rows of a spectrum in 1/Å
        self.kx = _order(self.reach[0]) / lx
        self.ky = _order(self.reach[1]) / ly
        lam = path.wavelength
        # the change of the wave along the beam: exact for free electrons, where
        # the usual -λ k² / 2 leaves out λ³ k⁴ / 8, which counts at high angles
        kx, ky = np.sin(1e-3 * np.array(path.tilt)) / lam
        across = (self.kx + kx) ** 2 + (self.ky[:, None] + ky) ** 2
        start = kx * kx + ky * ky
        change = (start - across) / (
            np.sqrt(np.maximum(lam**-2 - across, 0.0)) + np.sqrt(lam**-2 - start)
        )
        self.propagator = np.exp(2j * np.pi * self.step * change)
        # the planes before which the waves are kept; the number of planes for
        # the waves behind the sample
        planes = np.array([self.steps + 1])
        if path.depths is not None:
            if path.depths[-1] > thickness * (1 + 1e-9) + 1e-9:
                raise InvalidParameter(
                    f"a depth of {path.depths[-1]:g} Å lies behind the sample, which is "
                    f"{thickness:g} Å thick"
                )
            planes = np.rint(path.depths / max(self.step, 1e-30)).astype(np.int64)
            planes = np.unique(np.where(planes >= self.steps, self.steps + 1, planes))
        self.stops = planes
        #: the depths of the waves kept in Å
        self.depths = np.minimum(planes, self.steps) * self.step
        self.__factors = self.__phases()

    def __phases(self) -> np.ndarray:
        """(elements, 2 reach_y + 1, 2 reach_x + 1) float64: the phase shift in
        radians that an atom at the origin gives each wave from 0 on, over the transform of
        the kernel that spreads the atoms."""
        lx, ly = self.view.size
        width = _WIDTH[self.path.precision]
        h, k = (np.arange(2 * r + 1) for r in self.reach)
        kernel = [
            _kernel_transform(m, 2 * n, width, self.beta)
            for m, n in zip((h, k), self.shape)
        ]
        length = np.hypot(h / lx, (k / ly)[:, None])
        # the phase shift is σ times the projected potential, whose transform is
        # h² f / 2π m0 e, with σ = 2π m e λ / h²: (m / m0) λ f
        energy = ELEMENTARY_CHARGE * self.path.voltage * 1e3
        gamma = 1.0 + energy / (_ELECTRON_MASS * _LIGHT**2)
        scale = gamma * self.path.wavelength / (lx * ly)
        scale = scale / (kernel[1][:, None] * kernel[0])
        q = 2.0 * np.pi * length.ravel()
        phases = np.empty((len(self.elements), *length.shape))
        for phase, element in zip(phases, self.elements):
            f = electron_form_factors([element], q, parametrization="lobato")[0]
            phase[...] = scale * f.reshape(length.shape)
        return phases

    @property
    def beta(self) -> float:
        """The shape of the kernel that spreads the atoms."""
        # the potentials reach up to a third of their grid: 0.97 π (1 - 1/3)
        return 0.97 * np.pi * 2.0 / 3.0 * _WIDTH[self.path.precision]

    def kernel(self, xy: np.ndarray, depth: np.ndarray, kind: np.ndarray) -> Any:
        """The compiled multislice of the atoms: each shared by the two planes
        that it lies between, by its distance from them."""
        at = depth / self.step if self.steps else np.zeros(len(depth))
        plane = np.minimum(np.floor(at).astype(np.int64), max(self.steps - 1, 0))
        part = at - plane
        # an atom on a plane but for rounding belongs to it alone
        part = np.where(part < 1e-9, 0.0, np.where(part > 1 - 1e-9, 1.0, part))
        atoms = np.concatenate([np.flatnonzero(part < 1), np.flatnonzero(part > 0)])
        first = np.count_nonzero(part < 1)
        planes = plane[atoms]
        planes[first:] += 1
        weights = np.concatenate([1.0 - part, part])
        weights = weights[weights > 0]
        blocks = planes * len(self.elements) + kind[atoms]
        order = np.argsort(blocks, kind="stable")
        count = (self.steps + 1) * len(self.elements)
        offsets = np.zeros(count + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(np.bincount(blocks, minlength=count))
        points = 2.0 * xy[atoms[order]] / self.view.size * self.shape
        single = self.path.precision == "mixed"
        arguments = dict(
            nx=self.shape[0],
            ny=self.shape[1],
            limits=self.limits[0],
            fine_limits=self.limits[1],
            factors=self.__factors,
            width=_WIDTH[self.path.precision],
            beta=self.beta,
            x=np.ascontiguousarray(points[:, 0]),
            y=np.ascontiguousarray(points[:, 1]),
            weights=weights[order],
            offsets=offsets,
            propagator=self.propagator,
        )
        module = _native if self.path.device == "cpu" else _gpu.cuda()
        kind_of = "MultisliceSingle" if single else "MultisliceDouble"
        return getattr(module, kind_of)(**arguments)

    def run(
        self,
        kernel: Any,
        entering: np.ndarray,
        report: Callable[[int, int], None],
        cancel: Any,
    ) -> np.ndarray:
        """The spectra (waves, depths, rows, columns) of waves of the spectra
        entering at each stop."""
        token = _native_token(cancel)
        bytes_of_plane = (
            self.shape[0]
            * self.shape[1]
            * (8 if self.path.precision == "mixed" else 16)
        )
        chunk = 2 * max(1, _KEPT // (2 * bytes_of_plane))
        kernel.start(np.ascontiguousarray(entering, dtype=np.complex128))
        spectra = []
        planes = self.steps + 1
        for first in range(0, planes, chunk):
            last = min(first + chunk, planes)
            if first >= self.stops[-1]:
                break
            if cancel is not None and cancel.cancelled:
                raise Cancelled("the multislice calculation was cancelled")
            kernel.load(first, last - first, token)
            at = first
            for stop in self.stops[(self.stops >= first) & (self.stops < last)]:
                kernel.propagate(at, int(stop) - at, token)
                spectra.append(kernel.spectra())
                at = int(stop)
            kernel.propagate(at, last - at, token)
            report(last, planes)
        if self.stops[-1] == planes:
            # behind the last plane the waves went a step too far
            spectra.append(kernel.spectra() * np.conj(self.propagator))
        return np.stack(spectra, axis=1)
