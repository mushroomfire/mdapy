# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The distance of a structure from measured scattering as an energy: added to
a potential, it draws the atoms of a molecular dynamics towards structures that
scatter as the sample does, which is hybrid reverse Monte Carlo with forces.

Forces of a measured structure factor: Tóth and Baranyai, J. Chem. Phys. 114,
2027 (2001); with potentials of machine learning: Zarrouk and Caro,
arXiv:2508.17132 and arXiv:2509.22388. Here the structure factor is made of
numbers of pairs shared between the knots of B-splines, so that the forces are
those of pair potentials on the same knots (src/cpp/calculators/scattering.h)."""

import math
import threading
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from mdapy import _core
from mdapy.calculators import _gpu
from mdapy.calculators._base import (
    Calculator,
    CalculatorResult,
    _element_indices,
)
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.elements import SYMBOLS
from mdapy.errors import InvalidParameter, MissingProperty
from mdapy.neighbor import NeighborList

_native = _core.calculators

# the knots are this far apart over the largest q: a cubic spline follows
# sin(qr) to 1e-5 of it there
_KNOTS_PER_Q = 0.25
# of the r that integrals over a window take, over the largest q
_STEP_PER_Q = 0.1
# the steps of q that the transform to G(r) takes, at most, in 1/Å
_PDF_STEP = 0.05
# the pairs are faded out over this much before the cutoff when they make a
# G(r), which is compared below it only
_PDF_MARGIN = 1.0
_LEAST_POINTS = 10
# it finds its pairs itself on the GPU too, where the list, which sorts the
# atoms, needs no more than this, in Å
_DEVICE_LIST = 1.0
# a fitted scale this far from 1 is no error of a normalization
_SCALE_TOLERANCE = 0.05
# S(q) that changes by more than this part of its range over the first
# π / cutoff of the data has its first peak begun there. For a metallic glass
# with the peak at 2.65 1/Å and a cutoff of 15 Å this is so of data from about
# 1.95 1/Å on; those from 2.0 are smoothed to 0.025 at their start and to
# 0.0002 from 2 π / cutoff on, those from 2.4 to 0.4 and 0.004.
_BEGUN = 0.05


def _curve(name: str, x: Any, y: Any, error: Any) -> tuple[np.ndarray, ...]:
    """A measured curve, checked: x increasing and positive, y finite, and
    the error of each point, positive."""
    try:
        x, y, error = (np.array(v, dtype=np.float64) for v in (x, y, error))
    except (TypeError, ValueError):
        raise InvalidParameter(
            f"the measured {name} and its error must be numbers"
        ) from None
    if x.ndim != 1 or x.shape != y.shape:
        raise InvalidParameter(
            f"the measured {name} needs two arrays of one length, not of the "
            f"shapes {x.shape} and {y.shape}"
        )
    if len(x) < _LEAST_POINTS:
        raise InvalidParameter(
            f"the measured {name} needs {_LEAST_POINTS} points at least, not {len(x)}"
        )
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise InvalidParameter(f"the measured {name} must be finite numbers")
    if not (x[0] > 0 and (np.diff(x) > 0).all()):
        raise InvalidParameter(
            f"the points of the measured {name} must be positive and increasing"
        )
    if error.ndim != 0 and error.shape != x.shape:
        raise InvalidParameter(
            f"error must be one number or one for each of the {len(x)} points"
        )
    if not ((error > 0) & np.isfinite(error)).all():
        raise InvalidParameter("error must be positive")
    error = np.broadcast_to(error, x.shape).copy()
    for array in (x, y, error):
        array.flags.writeable = False
    return x, y, error


class ScatteringData:
    """A measured total structure factor S(q), or with ``from_pdf`` a measured
    pair distribution function G(r), of a glass or a liquid.

    Parameters
    ----------
    q : array_like
        (M,) float64 wave vectors in 1/Å, positive and increasing; at most
        75.4 for X-rays.
    s : array_like
        (M,) float64, the total structure factor S(q) in the normalization of
        Faber and Ziman, as ``TotalScattering`` gives it: it tends to 1 at
        large q.
    radiation : {"xray", "neutron"}
        What was scattered.
    error : float64 or array_like
        The standard error of S(q), one number or (M,) float64, positive.
    weights : dict of str to float64, optional
        Weights that replace those of the radiation for some elements, as in
        ``TotalScattering``.
    scale, offset : bool, optional
        Whether to fit the factor a and the constant b of a measurement that
        is a S(q) + b, for data whose normalization is uncertain. Default
        False, a = 1 and b = 0.
    q_damp : float64, optional
        The width in 1/Å of the resolution of the instrument, which damps the
        pair distribution function by exp(−(r q_damp)²/2): the model is damped
        in the same way. Default None, no damping.

    Attributes
    ----------
    kind : str
        ``"s"`` or ``"pdf"``.
    x, y, error : numpy.ndarray
        (M,) float64, the points, q or r, the measured values and their errors.
    radiation : str
        ``"xray"`` or ``"neutron"``.
    weights : dict
        The weights given.
    scale, offset : bool
        Whether the factor and the constant are fitted.
    q_damp : float64 or None
        The damping.
    q_range : tuple of float64 or None
        Of a pair distribution function, the range of q it was made from.
    lorch : bool
        Of a pair distribution function, whether it was made with the function
        of Lorch.
    """

    def __init__(
        self,
        q: Any,
        s: Any,
        *,
        radiation: str,
        error: Any,
        weights: Mapping[str, float] | None = None,
        scale: bool = False,
        offset: bool = False,
        q_damp: float | None = None,
    ):
        self.x, self.y, self.error = _curve("S(q)", q, s, error)
        self.kind = "s"
        self.q_range = None
        self.lorch = False
        self.scale, self.offset = bool(scale), bool(offset)
        self.__set(radiation, weights, q_damp, float(self.x[-1]))

    def __set(
        self, radiation: str, weights: Any, q_damp: float | None, q_max: float
    ) -> None:
        from mdapy.analysis._scattering import _XRAY_Q_MAX, RADIATIONS

        if radiation not in RADIATIONS:
            raise InvalidParameter(
                f"radiation must be one of {RADIATIONS}, not {radiation!r}"
            )
        if radiation == "xray" and q_max > _XRAY_Q_MAX:
            raise InvalidParameter("q of X-rays must be at most 75.40 1/Å")
        if q_damp is not None and not (np.isfinite(q_damp) and q_damp >= 0):
            raise InvalidParameter(f"q_damp must not be negative, not {q_damp!r}")
        self.radiation = radiation
        self.weights = {k: float(v) for k, v in dict(weights or {}).items()}
        self.q_damp = None if q_damp is None else float(q_damp)

    @classmethod
    def from_pdf(
        cls,
        r: Any,
        g: Any,
        *,
        radiation: str,
        q_range: tuple[float, float],
        error: Any,
        lorch: bool = False,
        weights: Mapping[str, float] | None = None,
        scale: bool = False,
        q_damp: float | None = None,
    ) -> "ScatteringData":
        """A measured reduced pair distribution function, G(r) = 4π ρ r
        (g(r) − 1), as the transform of a measured S(q) gives it.

        Parameters
        ----------
        r : array_like
            (M,) float64 distances in Å, positive and increasing; those beyond
            the cutoff of ``MeasuredScattering`` less 1 Å are left out.
        g : array_like
            (M,) float64, G(r) in 1/Å².
        radiation : {"xray", "neutron"}
            What was scattered.
        q_range : (float64, float64)
            The smallest and the largest q in 1/Å that the transform took.
        error : float64 or array_like
            The standard error of G(r) in 1/Å², one number or (M,) float64.
        lorch : bool, optional
            Whether the transform took the function of Lorch. Default False.
        weights : dict of str to float64, optional
            Weights that replace those of the radiation for some elements.
        scale : bool, optional
            Whether to fit the factor of the data. Default False.
        q_damp : float64, optional
            The width in 1/Å of the resolution of the instrument, as of a
            structure factor.

        Returns
        -------
        ScatteringData
            The data.
        """
        try:
            low, high = (float(v) for v in q_range)
        except (TypeError, ValueError):
            low, high = 0.0, 0.0
        if not 0.0 <= low < high < np.inf:
            raise InvalidParameter(
                f"q_range must be two increasing numbers in 1/Å, not {q_range!r}"
            )
        data = cls.__new__(cls)
        data.x, data.y, data.error = _curve("G(r)", r, g, error)
        data.kind = "pdf"
        data.q_range = (low, high)
        data.lorch = bool(lorch)
        data.scale, data.offset = bool(scale), False
        data.__set(radiation, weights, q_damp, high)
        return data

    def __len__(self) -> int:
        return len(self.x)

    def __repr__(self) -> str:
        what, unit = ("S(q)", "1/Å") if self.kind == "s" else ("G(r)", "Å")
        return (
            f"ScatteringData({what}, {self.radiation}, {len(self)} points, "
            f"{self.x[0]:g} to {self.x[-1]:g} {unit})"
        )


def _simpson(points: int, step: float) -> np.ndarray:
    """The weights of Simpson's rule for an odd number of points."""
    weights = np.full(points, 2.0)
    weights[1::2] = 4.0
    weights[[0, -1]] = 1.0
    return weights * step / 3.0


def _window(data: ScatteringData, r: np.ndarray, cutoff: float) -> np.ndarray:
    """What a pair of the model at each distance counts, even in r.

    For S(q) the function sinc(r / cutoff), which takes the ripples of the cut
    at the cutoff; the measured S(q) is smoothed by the same (_smoothed). For
    G(r), which is compared well below the cutoff only, pairs count fully and
    fade out over the last ångström, that the energy stays continuous."""
    if data.kind == "s":
        window = np.sinc(r / cutoff)
    else:
        past = (np.abs(r) - (cutoff - _PDF_MARGIN)) / _PDF_MARGIN
        window = np.cos(0.5 * np.pi * np.clip(past, 0.0, 1.0)) ** 2
    if data.q_damp:
        window = window * np.exp(-0.5 * (r * data.q_damp) ** 2)
    return window


def _smoothed(q: np.ndarray, s: np.ndarray, cutoff: float) -> np.ndarray:
    """A measured S(q) as it would be with the correlations of the pairs taken
    to the cutoff with the window of the model, sinc(r / cutoff): in turn to
    the distances, times the window, and back.

    Below the first point S(q) goes on with the mean of the first three, as a
    liquid's hardly changes there; beyond the last it is 1. Each errs within
    about 2 π / cutoff of that end only, where _Set leaves the points out.

    The window has no q_damp: what the instrument damped is damped in the
    measured curve already, and only the model is still to be damped."""
    step = float(q[1] - q[0])
    before = np.arange(q[0] - step, 0.0, -step)[::-1]
    full = np.concatenate([before, q])
    values = np.concatenate([np.full(len(before), s[:3].mean()), s])
    # the trapezoids of the points, from 0, where q (S - 1) is 0
    edges = np.concatenate([[0.0], full, full[-1:]])
    weights = 0.5 * (edges[2:] - edges[:-2])
    points = 2 * math.ceil(0.5 * cutoff * q[-1] / _STEP_PER_Q) + 1
    r = np.linspace(0.0, cutoff, points)
    pdf = (2.0 / np.pi) * (
        np.sin(np.outer(r, full)) @ (full * (values - 1.0) * weights)
    )
    integrand = pdf * np.sinc(r / cutoff) * _simpson(points, r[1])
    return 1.0 + np.sin(np.outer(q, r)) @ integrand / q


def _splined(kernel: np.ndarray, margin: int) -> np.ndarray:
    """The coefficients of the cubic B-splines that pass through the values
    of each row at evenly spaced knots, of the columns margin from the ends,
    beyond which a value no longer matters."""
    pole = math.sqrt(3.0) - 2.0
    out = kernel[:, margin:-margin].copy()
    for k in range(1, margin + 1):
        stop = kernel.shape[1] - margin
        out += pole**k * (
            kernel[:, margin - k : stop - k] + kernel[:, margin + k : stop + k]
        )
    return math.sqrt(3.0) * out


class _Set:
    """A measured curve made ready for a cutoff: what it is compared with,
    the points that count, and the matrices from the pairs to the model."""

    def __init__(self, data: ScatteringData, cutoff: float, intervals: int):
        from mdapy.analysis._distribution import _debye_kernel

        self.data = data
        x = data.x
        self.transform: np.ndarray | None = None
        if data.kind == "s":
            self.q = np.array(x)
            gap = float(np.diff(x).max())
            if gap > np.pi / cutoff:
                raise InvalidParameter(
                    f"the points of the measured S(q) are up to {gap:.3g} 1/Å apart, "
                    f"more than π / cutoff = {np.pi / cutoff:.3g}: they do not tell "
                    "the pairs up to the cutoff; take a smaller cutoff"
                )
            self.target = _smoothed(x, data.y, cutoff)
            self.used = x <= x[-1] - 2.0 * np.pi / cutoff
            self.__leave_out_start(cutoff)
        else:
            low, high = data.q_range
            count = math.ceil((high - low) / min(_PDF_STEP, 0.5 * np.pi / cutoff))
            edges = np.linspace(low, high, count + 1)
            self.q = 0.5 * (edges[1:] + edges[:-1])
            self.target = np.array(data.y)
            self.used = x <= cutoff - _PDF_MARGIN
            factor = (2.0 / np.pi) * self.q * (edges[1] - edges[0])
            if data.lorch:
                factor = factor * np.sinc(self.q / high)
            self.transform = np.sin(np.outer(x[self.used], self.q)) * factor
        if self.used.sum() < _LEAST_POINTS:
            raise InvalidParameter(
                f"only {int(self.used.sum())} points of {data!r} can be compared "
                f"with a cutoff of {cutoff:g} Å"
            )
        # what a pair at each knot adds to S(q), on knots beyond both ends,
        # where the function goes on
        margin = 24
        step = cutoff / intervals
        r = np.arange(-1 - margin, intervals + 2 + margin) * step
        window = _window(data, r, cutoff)
        square = np.where(r == 0.0, 1.0, r * r)
        kernel = _debye_kernel(self.q, r, window) / square
        kernel[:, r == 0.0] = window[r == 0.0]
        self.kernel = np.ascontiguousarray(_splined(kernel, margin))
        # and what atoms of a uniform density of 1 add, which is taken off
        points = 2 * math.ceil(0.5 * cutoff * self.q[-1] / _STEP_PER_Q) + 1
        r = np.linspace(0.0, cutoff, points)
        self.uniform = (
            4.0
            * np.pi
            * _debye_kernel(self.q, r, _window(data, r, cutoff))
            @ _simpson(points, r[1])
        )
        # all that turns the sums over pairs at each q into the energy
        self.curve = (
            repr(data),
            np.ascontiguousarray(self.uniform),
            np.flatnonzero(self.used).astype(np.int64),
            None if self.transform is None else np.ascontiguousarray(self.transform),
            np.ascontiguousarray(self.target[self.used]),
            np.ascontiguousarray(data.error[self.used]),
            data.scale,
            data.offset,
        )
        self.native = _native.ScatteringCurve(*self.curve)
        self.__weights: dict[str, np.ndarray] = {}

    def __leave_out_start(self, cutoff: float) -> None:
        """Leaves out the points near the first one when what lies below it
        matters: when the first peak has begun there."""
        x, y = self.data.x, self.data.y
        later = y[x >= x[0] + np.pi / cutoff][:3]
        if not len(later) or abs(later.mean() - y[:3].mean()) <= _BEGUN * np.ptp(y):
            return
        self.used &= x >= x[0] + 2.0 * np.pi / cutoff
        warnings.warn(
            f"{self.data!r} begins where S(q) already changes: what lies below is "
            f"not known, and the points up to {x[0] + 2.0 * np.pi / cutoff:.3g} 1/Å "
            "are left out",
            stacklevel=4,
        )

    def weight_of(self, element: str) -> np.ndarray:
        """What an atom of an element weighs at each q."""
        from mdapy.analysis._scattering import _scattering_weight

        if element not in self.__weights:
            self.__weights[element] = np.broadcast_to(
                _scattering_weight(
                    element, self.q, self.data.radiation, self.data.weights
                ),
                self.q.shape,
            )
        return self.__weights[element]

    def pair_weights(self, elements: Sequence[str], counts: np.ndarray) -> np.ndarray:
        """What a pair of each two elements weighs in S(q) at each q, both its
        orders counted: (len(q), channels)."""
        each = np.stack([self.weight_of(e) for e in elements], axis=1)
        return _native.scattering_pair_weights(each, counts)

    def model(self, pairs: np.ndarray, density: float) -> np.ndarray:
        """The S(q), or the G(r), at the points that count, from what the
        pairs add to S at each q."""
        less = pairs - density * self.uniform
        if self.transform is None:
            return 1.0 + less[self.used]
        ones = np.ones((len(self.transform), 1))
        return _native.project(self.transform, ones, less[None, :])

    def fit(self, model: np.ndarray) -> tuple[float, float, np.ndarray]:
        """The factor and the constant that bring the model, at the points that
        count, nearest to the data, and what then is left, in errors."""
        a, b = _native.fit_scattering(self.native, model)
        target, error = self.curve[4], self.curve[5]
        return a, b, (a * model + b - target) / error


@dataclass(frozen=True)
class FittedScattering(Result):
    """One measured curve beside that of a structure.

    Attributes
    ----------
    data : ScatteringData
        The measurement.
    q : numpy.ndarray or None
        (M,) float64 wave vectors in 1/Å of a structure factor.
    r : numpy.ndarray or None
        (M,) float64 distances in Å of a pair distribution function.
    measured : numpy.ndarray
        (M,) float64, the values measured.
    smoothed : numpy.ndarray
        (M,) float64, what the model is compared with: a structure factor as
        pairs up to the cutoff show it, a pair distribution function as
        measured.
    model : numpy.ndarray
        (M,) float64, the curve of the structure, the mean of the frames,
        times ``scale`` plus ``offset``.
    scatter : numpy.ndarray
        (M,) float64 standard deviation of the model among the frames, 0 for
        one frame.
    scale, offset : float64
        The factor and the constant fitted to the mean, or 1 and 0.
    misfit : float64
        The mean over the points of the squared difference between the mean of
        the frames and the data, in units of the squared error: about 1 when
        they agree within the error.
    """

    data: ScatteringData
    q: np.ndarray | None
    r: np.ndarray | None
    measured: np.ndarray
    smoothed: np.ndarray
    model: np.ndarray
    scatter: np.ndarray
    scale: float
    offset: float
    misfit: float


@dataclass(frozen=True)
class ScatteringComparison(Result):
    """Measured scattering beside that of one structure or several.

    Attributes
    ----------
    misfit : float64
        The mean over the points of every curve of the squared difference from
        the mean of the structures, in units of the squared error.
    energies : numpy.ndarray
        (frames,) float64, the energy in eV that ``MeasuredScattering`` gives
        each structure.
    sets : tuple of FittedScattering
        The curves, in the order of the data. Their arrays hold the points
        that count: a structure factor up to 2 π / cutoff before its last
        point (and from 2 π / cutoff after its first, where a peak has begun
        there), a pair distribution function up to 1 Å below the cutoff.
    """

    misfit: float
    energies: np.ndarray
    sets: tuple[FittedScattering, ...]


class MeasuredScattering(Calculator):
    """The distance of the scattering of the atoms from measured scattering as
    an energy, with its forces and its virial. Added to a potential by an
    ``Overlay`` it makes the structures that both favor: hybrid reverse Monte
    Carlo, with molecular dynamics in place of its moves.

    The energy is half of ``weight`` times the number of atoms times the mean
    over all points of all the curves of the squared difference between the
    model and the measured value, in units of the squared error.

    Parameters
    ----------
    data : ScatteringData or sequence of ScatteringData
        The curves measured of one sample.
    weight : float64
        What a mean squared difference of two squared errors costs in eV per
        atom, not negative.
    cutoff : float64, optional
        The longest distance in Å of the pairs that count, at most half the
        box across each pair of its faces. Default 15.
    device : {"cpu", "cuda"}, optional
        Where to compute: on the processor or on a GPU, NVIDIA or AMD. An
        ``Overlay`` needs its potential there too. Default "cpu".
    precision : {"mixed", "double"}, optional
        On the GPU, "mixed" computes each pair in single precision and adds in
        double. Default "mixed" on the GPU, "double" on the processor.

    Attributes
    ----------
    data : tuple of ScatteringData
        The curves.
    weight : float64
        The weight in eV per atom.
    pair_cutoff : float64
        The cutoff given in Å.
    cutoff : float64
        0: it finds its pairs itself and takes no neighbor list.
    device, precision : str
        As given.
    """

    implemented = frozenset({"energy", "forces", "virial"})
    _concurrent = True
    # it uses no list, so the potential beside it gets the one it takes
    _takes_wider_lists = True
    # in an Overlay on the GPU it counts the atoms by the species of the other
    _any_species = True

    def __init__(
        self,
        data: ScatteringData | Sequence[ScatteringData],
        weight: float,
        cutoff: float = 15.0,
        *,
        device: str = "cpu",
        precision: str | None = None,
    ):
        self.device, self.precision = _gpu.resolve(device, precision)
        given = (data,) if isinstance(data, ScatteringData) else data
        sets = tuple(given) if isinstance(given, Iterable) else (given,)
        if not all(isinstance(d, ScatteringData) for d in sets):
            raise InvalidParameter(
                f"data must be ScatteringData or a sequence of them, not {data!r}"
            )
        if not sets:
            raise InvalidParameter("data holds no measured curve")
        for name, value, least in (("weight", weight, 0.0), ("cutoff", cutoff, 1e-3)):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not (np.isfinite(value) and value >= least)
            ):
                raise InvalidParameter(
                    f"{name} must be a positive number, not {value!r}"
                )
        self.data = sets
        self.weight = float(weight)
        self.pair_cutoff = float(cutoff)
        # a potential beside it in an Overlay gets its own short list
        self.cutoff = 0.0
        largest = max(d.x[-1] if d.kind == "s" else d.q_range[1] for d in sets)
        self.__intervals = math.ceil(self.pair_cutoff * largest / _KNOTS_PER_Q)
        self.__sets = tuple(_Set(d, self.pair_cutoff, self.__intervals) for d in sets)
        self.__points = sum(int(s.used.sum()) for s in self.__sets)
        # the sets have their rows of q one after the other
        ends = np.cumsum([len(s.q) for s in self.__sets])
        self.__rows = [slice(e - len(s.q), e) for s, e in zip(self.__sets, ends)]
        self.__lock = threading.Lock()
        self.__devices: dict[tuple[str, ...], _gpu.OnDevice] = {}
        self.__double: MeasuredScattering | None = None
        if self.device == "cuda":
            _gpu.cuda()  # raises now where there is none

    def __repr__(self) -> str:
        return (
            f"MeasuredScattering({list(self.data)!r}, weight={self.weight!r}, "
            f"cutoff={self.pair_cutoff!r}"
            + (
                f", device='cuda', precision={self.precision!r})"
                if self.device == "cuda"
                else ")"
            )
        )

    def _in_double(self) -> "MeasuredScattering":
        if self.precision == "double":
            return self
        if self.__double is None:
            self.__double = MeasuredScattering(
                self.data, self.weight, self.pair_cutoff, device=self.device,
                precision="double",
            )  # fmt: skip
        return self.__double

    def _for_elements(self, elements: tuple[str, ...]) -> _gpu.OnDevice:
        """This calculator on the GPU for atoms whose species count these
        elements, in their order."""
        with self.__lock:
            if elements not in self.__devices:

                def weight(s: _Set, element: str) -> np.ndarray:
                    try:
                        return s.weight_of(element)
                    except (InvalidParameter, MissingProperty):
                        # refused when there are atoms of it
                        return np.full(len(s.q), np.nan)

                made = _gpu.cuda().make_scattering(
                    list(elements),
                    np.ascontiguousarray(
                        np.concatenate([s.kernel for s in self.__sets])
                    ),
                    np.concatenate(
                        [
                            np.stack([weight(s, e) for e in elements], axis=1)
                            for s in self.__sets
                        ]
                    ),
                    [s.curve for s in self.__sets],
                    self.pair_cutoff,
                    self.weight / self.__points,
                    self.precision,
                )
                self.__devices[elements] = _gpu.OnDevice(made, _DEVICE_LIST)
            return self.__devices[elements]

    @property
    def _on_device(self) -> _gpu.OnDevice | None:
        """This calculator alone on the GPU, the species the atomic numbers."""
        return None if self.device == "cpu" else self._for_elements(SYMBOLS)

    def _species(self, system: System) -> np.ndarray:
        """On the GPU, the atomic number of each atom."""
        return _element_indices(system, SYMBOLS, "measured scattering")

    def __check(self, system: System) -> tuple[tuple[str, ...], np.ndarray]:
        """Refuses a system whose scattering cannot be compared; its elements
        and the numbers of their atoms."""
        if not len(system):
            raise InvalidParameter("a system without atoms scatters nothing")
        box = system.box
        if not box.pbc.all():
            raise InvalidParameter(
                "measured scattering needs a box periodic in every direction"
            )
        if box.thickness.min() < 2.0 * self.pair_cutoff * (1.0 - 1e-12):
            raise InvalidParameter(
                f"the box is {box.thickness.min():.4g} Å across, less than twice the "
                f"cutoff of {self.pair_cutoff:g} Å: take a larger box or a smaller "
                "cutoff"
            )
        if "element" not in system.table.columns:
            raise MissingProperty("measured scattering needs the element column")
        numbers = np.bincount(
            system.table["element"].to_physical().to_numpy(), minlength=len(SYMBOLS)
        )
        present = np.flatnonzero(numbers)
        elements = tuple(SYMBOLS[z] for z in present)
        for s in self.__sets:
            for e in elements:
                s.weight_of(e)  # raises for one that has none
        return elements, numbers[present]

    def __pairs(
        self, system: System, elements: tuple[str, ...], numbers: np.ndarray
    ) -> tuple[Any, np.ndarray, list[np.ndarray]]:
        """The search of the pairs of a system, what they add to S at each q,
        set after set, and what they weigh in each."""
        box = system.box
        weights = [s.pair_weights(elements, numbers) for s in self.__sets]
        pairs = _native.scattering_pairs(
            np.ascontiguousarray(system["positions"]),
            _element_indices(system, elements, "measured scattering"),
            len(elements),
            np.ascontiguousarray(box.matrix),
            np.ascontiguousarray(box.origin),
            self.pair_cutoff,
            self.__intervals,
        )
        counts, unit = pairs.histogram()
        shared = counts * unit
        each = [
            _native.project(s.kernel, w, shared) for s, w in zip(self.__sets, weights)
        ]
        return pairs, np.concatenate(each), weights

    def compute(
        self,
        system: System,
        properties: Iterable[str] = ("energy", "forces"),
        *,
        neighbors: NeighborList | None = None,
    ) -> CalculatorResult:
        """The energy, forces and virial of a system.

        Parameters
        ----------
        system : System
            The atoms, with an ``element`` column, in a box periodic in every
            direction and at least twice the cutoff across.
        properties : iterable of str, optional
            Any of ``energy``, ``forces`` and ``virial``.
        neighbors : NeighborList, optional
            Not used: the pairs are searched in each call.

        Returns
        -------
        CalculatorResult
            The energy, and the forces and the virial when asked.

        Raises
        ------
        CalculationFailed
            When a fitted scale is not positive.
        """
        wanted = self._check_properties(properties)
        present = self.__check(system)
        if self.device == "cuda":
            on = self._on_device
            return on.compute(system, self._species(system), wanted)
        pairs, by_pairs, weights = self.__pairs(system, *present)
        volume = float(system.box.volume)
        energy, uniform, by_q = _native.scattering_energy(
            [s.native for s in self.__sets],
            by_pairs,
            len(system) / volume,
            self.weight * len(system) / self.__points,
        )
        forces = virial = None
        if wanted & {"forces", "virial"}:
            splines = sum(
                _native.project_back(s.kernel, w, by_q[rows])
                for s, w, rows in zip(self.__sets, weights, self.__rows)
            )
            forces, virial = pairs.forces(splines, len(system))
            virial = virial + uniform * np.eye(3)
        return CalculatorResult(
            energy=energy, forces=forces, virial=virial, volume=volume
        )

    def __evaluate(self, system: System) -> tuple[list[np.ndarray], list[float], float]:
        """The curves of a system at the points that count, their sums of
        squared differences in errors, and the energy."""
        present = self.__check(system)
        if self.device == "cuda":
            on = self._on_device
            with self.__lock:  # the sums are those of the last computation
                on.compute(system, self._species(system), {"energy"})
                by_pairs = on.potential.sums()
        else:
            by_pairs = self.__pairs(system, *present)[1]
        density = len(system) / float(system.box.volume)
        curves, sums = [], []
        for s, rows in zip(self.__sets, self.__rows):
            curves.append(s.model(by_pairs[rows], density))
            left = s.fit(curves[-1])[2]
            sums.append(float(left @ left))
        each = self.weight * len(system) / self.__points
        return curves, sums, 0.5 * each * sum(sums)

    def _misfits(self, system: System) -> tuple[tuple[float, ...], float]:
        """The misfit of a system over all the curves and that of each, and
        its energy."""
        _, sums, energy = self.__evaluate(system)
        counts = [int(s.used.sum()) for s in self.__sets]
        return (
            sum(sums) / self.__points,
            *(each / count for each, count in zip(sums, counts)),
        ), energy

    def compare(self, systems: System | Iterable[System]) -> ScatteringComparison:
        """The measured curves beside those of a structure, or of the mean of
        several, such as the frames of a run or models made from different
        starts.

        Parameters
        ----------
        systems : System or iterable of System
            The structure, or the frames.

        Returns
        -------
        ScatteringComparison
            The curves, the difference and the energies.

        Warns
        -----
        UserWarning
            When a fitted scale is more than 5 % from 1.
        """
        frames = [systems] if isinstance(systems, System) else list(systems)
        if not frames or not all(isinstance(f, System) for f in frames):
            raise InvalidParameter("compare takes a System or several")
        found = [self.__evaluate(frame) for frame in frames]
        sets, total = [], 0.0
        for s, curves in zip(self.__sets, zip(*(curves for curves, _, _ in found))):
            mean = np.mean(curves, axis=0)
            a, b, left = s.fit(mean)
            if abs(a - 1.0) > _SCALE_TOLERANCE:
                warnings.warn(
                    f"the fitted scale of {s.data!r} is {a:.3g}, more than "
                    f"{_SCALE_TOLERANCE:.0%} from 1: check the normalization and "
                    "the density before trusting the fit",
                    stacklevel=2,
                )
            total += float(left @ left)
            x = s.data.x[s.used]
            sets.append(
                FittedScattering(
                    data=s.data,
                    q=x if s.data.kind == "s" else None,
                    r=x if s.data.kind == "pdf" else None,
                    measured=s.data.y[s.used],
                    smoothed=s.target[s.used],
                    model=a * mean + b,
                    scatter=a * np.std(curves, axis=0),
                    scale=a,
                    offset=b,
                    misfit=float(left @ left) / len(left),
                )
            )
        return ScatteringComparison(
            misfit=total / self.__points,
            energies=np.array([energy for _, _, energy in found]),
            sets=tuple(sets),
        )
