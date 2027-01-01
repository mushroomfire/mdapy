# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The scattering of a beam by the atoms of a sample into the pixels of a flat
detector: single scattering, averaged over each pixel, the band and the divergence
of the beam."""

import itertools
import math
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from mdapy import _core
from mdapy.analysis._bonds import _elements
from mdapy.analysis._fourier import (
    _TILE,
    _kernel,
    _kernel_transform,
    _NonUniformTransform,
    _Report,
    _smooth,
)
from mdapy.analysis._scattering import _anomalous_terms, _finite
from mdapy.analysis.xray import _rules
from mdapy.analysis.xray._beam import XrayBeam
from mdapy.analysis.xray._detector import FlatDetector
from mdapy.analysis.xray._image import DetectorImage
from mdapy.calculators import _gpu
from mdapy.core.system import System
from mdapy.core.threads import _native_token
from mdapy.elements import _XRAY_S_MAX, SYMBOLS
from mdapy.errors import Cancelled, InvalidParameter, MissingProperty

_native = _core.analysis

METHODS = ("auto", "direct", "transform")
# the relative error of the sums of the transform
_ACCURACY = 1e-6
# the box of the transform over the sample: the sums at any wave vector are then
# interpolated between its modes by the kernel that spreads the atoms
_PADDING = 2.0001
# atoms times nodes up to which the sums are direct, on the processor and on a GPU
_DIRECT = {"cpu": 2e8, "cuda": 2e10}
# the most nodes of a pixel
_MOST_NODES = 20000
# the groups of the pixels by their distance from the beam, each with its own
# nodes of the band
_GROUPS = 8


def _systems(system: System | Iterable[System]) -> list[System]:
    """The frames whose pictures are averaged."""
    frames = [system] if isinstance(system, System) else list(system)
    if not frames:
        raise InvalidParameter("no frames")
    for frame in frames:
        if not isinstance(frame, System):
            raise InvalidParameter(f"a frame must be a System, not {type(frame)}")
        if len(frame) != len(frames[0]):
            raise InvalidParameter("the frames must have the same number of atoms")
    return frames


class DetectorDiffraction:
    """The picture of a sample on a flat detector, by single scattering.

    Parameters
    ----------
    beam : XrayBeam
        The beam.
    detector : FlatDetector
        The detector.
    taper : float64, optional
        Part of the sample, 0 to 1, over which the weight of the atoms rises from zero at
        the two faces of each periodic direction of the box together, as a Hann window.
        0 is the plain sum over the atoms. Free surfaces are never weighted. Default 1.
    anomalous : dict of str to tuple of float64, optional
        The terms f' and f'' of some elements in electrons, at the energy of the beam.
    weights : dict of str to float64, optional
        Numbers that replace the form factors of some elements, in electrons.
    tolerance : float64, optional
        Error of the averages over the pixel, the band and the divergence, 1e-6 to 0.1.
        Default 0.01.
    method : {"auto", "direct", "transform"}, optional
        How the sums over the atoms are computed: atom by atom at each wave vector, or by
        a non-uniform fast Fourier transform. Default "auto", the first for small samples.
    device : {"cpu", "cuda"}, optional
        Where to compute. Default "cpu".
    precision : {"mixed", "double"}, optional
        Precision of the waves of the atoms on a GPU; the intensity is summed in double
        precision in both. The processor computes in double precision. Default "mixed",
        single precision.

    Raises
    ------
    InvalidParameter
        For a value out of its range, or an element with both a weight and anomalous
        terms.
    """

    def __init__(
        self,
        beam: XrayBeam,
        detector: FlatDetector,
        *,
        taper: float = 1.0,
        anomalous: Mapping[str, tuple[float, float]] | None = None,
        weights: Mapping[str, float] | None = None,
        tolerance: float = 0.01,
        method: str = "auto",
        device: str = "cpu",
        precision: str = "mixed",
    ):
        if not isinstance(beam, XrayBeam):
            raise InvalidParameter(f"beam must be an XrayBeam, not {beam!r}")
        if not isinstance(detector, FlatDetector):
            raise InvalidParameter(f"detector must be a FlatDetector, not {detector!r}")
        if not (_finite(taper) and 0 <= taper <= 1):
            raise InvalidParameter(f"taper must be from 0 to 1, not {taper!r}")
        if not (_finite(tolerance) and 1e-6 <= tolerance <= 0.1):
            raise InvalidParameter(
                f"tolerance must be from 1e-6 to 0.1, not {tolerance!r}"
            )
        if method not in METHODS:
            raise InvalidParameter(f"method must be one of {METHODS}, not {method!r}")
        if device not in _gpu.DEVICES:
            raise InvalidParameter(
                f"device is one of {', '.join(_gpu.DEVICES)}, not {device!r}"
            )
        if precision not in _gpu.PRECISIONS:
            raise InvalidParameter(
                f"precision is one of {', '.join(_gpu.PRECISIONS)}, not {precision!r}"
            )
        self.weights = dict(weights or {})
        for element, weight in self.weights.items():
            if not _finite(weight):
                raise InvalidParameter(
                    f"the weight of {element!r} must be a number, not {weight!r}"
                )
        self.anomalous = _anomalous_terms(anomalous, "xray", self.weights)
        self.beam, self.detector = beam, detector
        self.taper, self.tolerance = float(taper), float(tolerance)
        self.method = method
        self.device, self.precision = device, precision

    def compute(
        self,
        system: System | Iterable[System],
        *,
        progress: Any = None,
        cancel: Any = None,
    ) -> DetectorImage:
        """The picture of a system, or the mean of the pictures of frames.

        Parameters
        ----------
        system : System or iterable of System
            The atoms, with an ``element`` column. All of them are in the beam, and
            nothing is repeated beyond the box.

        Returns
        -------
        DetectorImage
            The picture.

        Raises
        ------
        MissingProperty
            Without an ``element`` column.
        InvalidParameter
            For no atoms, an element without a form factor, wave vectors beyond the range
            of the form factors, or a sample that needs too many points of the averages.
        MemoryError
            When the GPU has too little memory.
        """
        frames = _systems(system)
        angles = self.detector.angles(self.beam)
        total = np.zeros(angles.q.size)
        nodes: dict[str, int] = {}
        methods = set()
        for index, frame in enumerate(frames):

            def part(done: int, of: int, index: int = index) -> Any:
                share = done * 1000 // of if of > 0 else 1000
                return progress(index * 1000 + share, len(frames) * 1000)

            sample = _Sample(frame, self)
            plan, counts = self.__plan(sample)
            method = self.__sum(
                sample, plan, total, None if progress is None else part, cancel
            )
            methods.add(method)
            nodes = {k: max(n, nodes.get(k, 0)) for k, n in counts.items()}
        x, y = self.detector._offsets()
        return DetectorImage(
            intensity=(total / len(frames)).reshape(self.detector.shape),
            x=x,
            y=y,
            q=np.array(angles.q),
            two_theta=np.array(angles.two_theta),
            azimuth=np.array(angles.azimuth),
            solid_angle=np.array(angles.solid_angle),
            atoms=len(frames[0]),
            method="transform" if "transform" in methods else "direct",
            nodes=nodes,
        )

    def __plan(self, sample: "_Sample") -> tuple[dict[str, Any], dict[str, int]]:
        """The nodes for a sample, as the kernels take them, and their numbers."""
        beam, detector, tolerance = self.beam, self.detector, self.tolerance
        right, up, away = detector._frame(beam)
        x, y = detector._offsets()
        size = sample.size
        k, spread = beam._wave_number, beam._spread
        n = (
            x[None, :, None] * right + y[:, None, None] * up + detector.distance * away
        ).reshape(-1, 3)
        length = np.linalg.norm(n, axis=1)[:, None]
        n /= length
        # the phase between the ends of the sample as the point moves over the pixel
        pixel = []
        for step, name in (
            (detector.pixel[0] * right, "the width of a pixel"),
            (detector.pixel[1] * up, "the height of a pixel"),
        ):
            moved = k * (step - n * (n @ step)[:, None]) / length
            pixel.append(
                _rules.choose(
                    lambda m: [_rules.box(m)], _rules.box_coherence,
                    float((np.abs(moved) @ size).max()), tolerance, name,
                )
            )  # fmt: skip
        turns = []
        for axis, fwhm in zip(beam.axes[:2], beam.divergence):
            sigma = fwhm * 1e-3 / _rules.FWHM
            t, w = _rules.choose(
                _rules.gaussian, _rules.gaussian_coherence,
                k * sigma * float(np.abs(axis) @ size), tolerance, "the divergence",
            )  # fmt: skip
            turns.append((sigma * t, w))
        # the band: a pixel far from the beam needs more nodes than one near it
        phase = spread * (np.abs(n - beam.axes[2]) @ size)
        groups = _GROUPS if spread > 0 else 1
        most = float(phase.max())
        which = np.zeros(len(n), dtype=np.int32)
        if most > 0:
            which = np.minimum(phase / most * groups, groups - 1).astype(np.int32)
        table = beam._table
        waves, shares, begin = [], [], [0]
        for group in range(groups):
            t, w = _rules.choose(
                _rules.gaussian if table is None else table.rules,
                _rules.gaussian_coherence if table is None else table.coherence,
                most * (group + 1) / groups, tolerance, "the band",
            )  # fmt: skip
            waves.append(k + spread * t)
            shares.append(w)
            begin.append(begin[-1] + len(t))
        e, we = [], []
        for (a, wa), (b, wb) in itertools.product(*(zip(*t) for t in turns)):
            v = beam.axes[2] + a * beam.axes[0] + b * beam.axes[1]
            e.append(v / np.linalg.norm(v))
            we.append(wa * wb)
        e = np.array(e)
        electric = beam._electric - (e @ beam._electric)[:, None] * e
        electric /= np.linalg.norm(electric, axis=1)[:, None]
        (u, wu), (v, wv) = pixel
        counts = {
            "pixel_x": len(u),
            "pixel_y": len(v),
            "band": max(len(w) for w in shares),
            "divergence_x": len(turns[0][0]),
            "divergence_y": len(turns[1][0]),
        }
        if math.prod(counts.values()) > _MOST_NODES:
            raise InvalidParameter(
                f"a pixel needs {math.prod(counts.values())} points, more than "
                f"{_MOST_NODES}, for its average over a sample of this size: {counts}. "
                "Take a smaller sample, a narrower beam or a larger tolerance"
            )
        # the intensity of a pixel is the mean over its solid angle
        first = x[0] * right + y[0] * up + detector.distance * away
        seen = np.zeros(len(n))
        for (du, a), (dv, b) in itertools.product(zip(u, wu), zip(v, wv)):
            at = (
                n * length
                + du * detector.pixel[0] * right
                + dv * detector.pixel[1] * up
            )
            seen += a * b * detector.distance / np.linalg.norm(at, axis=1) ** 3
        plan = {
            "first": first,
            "step_x": detector.pixel[0] * right,
            "step_y": detector.pixel[1] * up,
            "normal": away,
            "nx": detector.shape[1],
            "ny": detector.shape[0],
            "u": u, "wu": wu, "v": v, "wv": wv,
            "e": e.ravel(), "we": np.array(we), "axis": electric.ravel(),
            "group": which,
            "begin": np.array(begin, dtype=np.int64),
            "k": np.concatenate(waves), "wk": np.concatenate(shares),
            "polarization": {None: 0, "unpolarized": 1, "circular": 1, "linear": 2}[
                beam.polarization
            ],
            "form": sample.form.ravel(),
        }  # fmt: skip
        sample.seen = seen
        return plan, counts

    def __sum(
        self,
        sample: "_Sample",
        plan: dict[str, Any],
        total: np.ndarray,
        progress: Any,
        cancel: Any,
    ) -> str:
        """Adds the intensity of a sample, and returns the method taken."""
        token = _native_token(cancel)
        low, high, longest = _native.detector_span(plan, None, token)
        if sample.tabulated and longest > 4 * np.pi * _XRAY_S_MAX:
            raise InvalidParameter(
                f"the detector sees wave vectors up to {longest:.4g} 1/Å, beyond the "
                f"{4 * np.pi * _XRAY_S_MAX:.4g} 1/Å of the X-ray form factors"
            )
        in_group = np.bincount(plan["group"], minlength=len(plan["begin"]) - 1)
        nodes = float(in_group @ np.diff(plan["begin"]))
        nodes *= len(plan["u"]) * len(plan["v"]) * len(plan["we"])
        direct = self.method == "direct" or (
            self.method == "auto"
            and nodes * len(sample.strength) <= _DIRECT[self.device]
        )
        intensity = np.zeros(len(total))
        if self.device == "cuda":
            self.__on_gpu(
                sample, plan, np.array(low), np.array(high), intensity, progress, cancel,
                direct,
            )  # fmt: skip
        elif direct:
            _native.detector_direct(
                plan, sample.positions, sample.strength, sample.first, intensity,
                progress, token,
            )  # fmt: skip
        else:
            self.__transform(
                sample, plan, np.array(low), np.array(high), intensity, progress, token,
                cancel,
            )  # fmt: skip
        total += intensity / sample.seen / sample.norm
        return "direct" if direct else "transform"

    def __transform(
        self,
        sample: "_Sample",
        plan: dict[str, Any],
        low: np.ndarray,
        high: np.ndarray,
        intensity: np.ndarray,
        progress: Any,
        token: Any,
        cancel: Any,
    ) -> None:
        """The sums over the atoms at the modes of a box twice the sample, tile by tile
        of the wave vectors, and the nodes of each tile from them."""
        tiles = _Tiles(sample, low, high)
        marks = np.zeros(math.prod(tiles.count.tolist()), dtype=np.uint8)
        _native.detector_mark(plan, *tiles.all, marks, None, token)
        types = len(sample.first) - 1
        marked = np.argwhere(marks.reshape(tiles.count))
        report = _Report(progress, len(marked) * (types + 1))
        sums = []
        for t in range(types):
            part = slice(sample.first[t], sample.first[t + 1])
            sums.append(
                (
                    _NonUniformTransform(
                        tiles.fractional[part], _ACCURACY, report, token
                    ),
                    tiles.strength[part],
                )
            )
        half = tiles.half
        cubes = np.empty((types, *(2 * half + 1)), dtype=np.complex128)
        for tile in marked:
            if cancel is not None and cancel.cancelled:
                raise Cancelled("the picture was cancelled")
            middle = tiles.middle(tile)
            for t, (waves, s) in enumerate(sums):
                cubes[t] = waves(s, [middle], half)[0]
            _native.detector_gather(
                plan, *tiles.all, tile, cubes.view(np.float64).reshape(*cubes.shape, 2),
                middle - half, tiles.width, tiles.beta, intensity, report.part(), token,
            )  # fmt: skip
        report.finish()

    def __on_gpu(
        self,
        sample: "_Sample",
        plan: dict[str, Any],
        low: np.ndarray,
        high: np.ndarray,
        intensity: np.ndarray,
        progress: Any,
        cancel: Any,
        direct: bool,
    ) -> None:
        """The same on a GPU, either way."""
        cuda = _gpu.cuda()

        def watched(report: Any) -> Any:
            """A callback that stops the work once it is cancelled, for the GPU part
            does not see the token."""

            def step(done: int, of: int) -> None:
                if cancel is not None and cancel.cancelled:
                    raise Cancelled("the picture was cancelled")
                if report is not None:
                    report(done, of)

            return step

        single = self.precision == "mixed"
        try:
            if direct:
                cuda.detector_direct(
                    plan, sample.positions, sample.strength, sample.first, intensity,
                    single, watched(progress),
                )  # fmt: skip
                return
            tiles = _Tiles(sample, low, high)
            grid = [_smooth(max(4 * h + 2, 2 * (tiles.width + 1))) for h in tiles.half]
            factors = [
                1.0
                / _kernel_transform(np.arange(-h, h + 1), g, tiles.width, tiles.beta)
                for h, g in zip(tiles.half.tolist(), grid)
            ]
            picture = getattr(
                cuda, "DetectorPictureSingle" if single else "DetectorPictureDouble"
            )(
                plan, *(a.tolist() for a in tiles.all), tiles.fractional, tiles.strength,
                sample.first, grid, tiles.half.tolist(), factors, tiles.width, tiles.beta,
            )  # fmt: skip
            marks = np.zeros(math.prod(tiles.count.tolist()), dtype=np.uint8)
            picture.mark(marks, watched(None))
            marked = np.argwhere(marks.reshape(tiles.count))
            report = _Report(progress, len(marked))
            for tile in marked:
                picture.add(
                    tile.tolist(), tiles.middle(tile).tolist(), watched(report.part())
                )
            picture.intensity(intensity)
            report.finish()
        except MemoryError as error:
            raise MemoryError(
                f"{error}: a picture of {len(sample.strength)} atoms in "
                f"{self.precision} precision needs more. Take "
                + ('precision="mixed", ' if not single else "")
                + "fewer atoms or the processor"
            ) from None


class _Tiles:
    """The modes of a box about twice the sample, in tiles that cover the wave vectors
    low to high, and the atoms in that box, their strengths divided by what the
    interpolation multiplies them by."""

    def __init__(self, sample: "_Sample", low: np.ndarray, high: np.ndarray):
        self.width, self.beta = _kernel(_ACCURACY)
        box = _PADDING * np.maximum(sample.size, 1.0)
        self.fractional = sample.positions / box
        table = np.linspace(-0.26, 0.26, 2**16)
        transform = _kernel_transform(table, 1, self.width, self.beta)
        self.strength = sample.strength.copy()
        for axis in range(3):
            self.strength /= np.interp(self.fractional[:, axis], table, transform)
        scale = box / (2 * np.pi)
        reach = self.width // 2 + 1
        start = np.floor(low * scale).astype(np.int64)
        modes = np.floor(high * scale).astype(np.int64) - start + 2
        self.count = -(-modes // (_TILE - 1 - 2 * reach))
        inner = -(-modes // self.count)
        self.all = (scale, start, inner, self.count)
        self.half = (inner + 2 * reach + 1) // 2
        self.__first = start - reach + self.half
        self.__inner = inner

    def middle(self, tile: np.ndarray) -> np.ndarray:
        """The mode in the middle of those around a tile."""
        return self.__first + tile * self.__inner


class _Sample:
    """The atoms of a frame, sorted by element, about the middle of the sample, with
    their weights and the form factors of the elements."""

    def __init__(self, system: System, run: DetectorDiffraction):
        from mdapy._scattering_tables import XRAY

        found = _elements(system)
        if found is None:
            raise MissingProperty("a picture on a detector needs an element column")
        if not len(system):
            raise InvalidParameter("a picture on a detector needs atoms")
        names, kinds = found
        positions = np.array(system["positions"], dtype=np.float64)
        strength = np.ones(len(positions))
        box = system.box
        pbc = np.asarray(box.pbc, dtype=bool)
        if pbc.any():
            matrix = np.asarray(box.matrix, dtype=np.float64)
            place = (positions - box.origin) @ np.linalg.inv(matrix)
            place[:, pbc] -= np.floor(place[:, pbc])
            positions = place @ matrix
            if run.taper > 0:
                edge = np.minimum(place[:, pbc], 1 - place[:, pbc]) / (run.taper / 2)
                rise = 0.5 - 0.5 * np.cos(np.pi * np.minimum(edge, 1.0))
                strength = rise.prod(axis=1)
        self.norm = float(strength @ strength)
        if not self.norm > 0:
            raise InvalidParameter(
                "every atom lies on a face of the box, where the taper leaves nothing: "
                "give taper=0"
            )
        order = np.argsort(kinds, kind="stable")
        order = order[strength[order] > 0]
        positions = positions[order]
        low, high = positions.min(axis=0), positions.max(axis=0)
        self.size = high - low
        self.positions = np.ascontiguousarray(positions - 0.5 * (low + high))
        self.strength = strength[order]
        self.first = np.concatenate(
            [[0], np.cumsum(np.bincount(kinds[order], minlength=len(names)))]
        ).astype(np.int64)
        self.form = np.zeros((len(names), 12))
        self.tabulated = False
        for row, name in zip(self.form, names):
            if name in run.weights:
                row[10] = run.weights[name]
                continue
            number = SYMBOLS.index(name)
            if not 1 <= number < len(XRAY):
                raise InvalidParameter(f"no X-ray form factor for element {name!r}")
            row[:11] = XRAY[number]
            terms = run.anomalous.get(name, 0j)
            row[10] += terms.real
            row[11] = terms.imag
            self.tabulated = True
        self.seen = np.empty(0)
