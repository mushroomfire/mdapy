# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""EXAFS: the fine structure above an X-ray absorption edge, from the positions of the
atoms."""

import math
import os
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mdapy import _core
from mdapy.analysis._scattering import _finite
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import _native_token
from mdapy.elements import atomic_numbers
from mdapy.errors import Cancelled, InvalidParameter, MissingProperty
from mdapy.neighbor import NeighborList

_native = _core.analysis

_EDGES = ("K", "L1", "L2", "L3")
_WINDOWS = ("hanning", "kaiser-bessel")
_ENERGY = 3.80998211  # eV Å^2, hbar^2 / 2 m
_STEP = 0.05  # 1/Å, of k in the result
_COARSE = 0.25  # 1/Å, of the amplitudes
_BIN = 0.002  # Å, of distances and of half the lengths of paths
_FADE = 1.0  # Å over which the longest paths fade out
_AROUND = 8.5  # Å, the neighbors whose potentials are superposed
_LEGS = 2.5  # nearest distances, the half length from which five legs are possible
_BLOCKS = 64  # parts of the absorbers, whose spread gives the error
_PROBES = (3.0, 5.0, 7.0, 9.0, 12.0, 15.0)  # 1/Å, where paths are judged
_NODES = 16  # distances of the amplitude of single scattering
_CLOSEST = 0.5  # Å


@dataclass(frozen=True)
class EXAFSTransform(Result):
    """The Fourier transform of a fine structure.

    Attributes
    ----------
    r : numpy.ndarray
        (R,) float64 half the path length in Å, from 0 to 10 in steps of 0.02.
    chi_r : numpy.ndarray
        (R,) complex128 the transform; its modulus peaks somewhat below the distances
        of the neighbors. In Å^-(n + 1) for the weight n.
    k : numpy.ndarray
        (K,) float64 the wave numbers in 1/Å.
    window : numpy.ndarray
        (K,) float64 the window, from 0 to 1.
    weight : int32
        The power of k.
    """

    r: np.ndarray
    chi_r: np.ndarray
    k: np.ndarray
    window: np.ndarray
    weight: int


@dataclass(frozen=True)
class EXAFSResult(Result):
    """The fine structure of an absorption edge.

    Attributes
    ----------
    k : numpy.ndarray
        (K,) float64 the wave number of the electron in 1/Å, in steps of 0.05.
    chi : numpy.ndarray
        (K,) float64 the fine structure.
    chi_error : numpy.ndarray
        (K,) float64 the standard error of chi because multiple scattering was
        computed for a part of the absorbers; 0 when it was computed for all, or for
        none.
    single : numpy.ndarray
        (K,) float64 the part of single scattering, from all absorbers.
    partial : dict of str to numpy.ndarray
        For each element (K,) float64 the single scattering by its atoms.
    mean_free_path : numpy.ndarray
        (K,) float64 the mean free path of the electron in Å, including the lifetime of
        the hole.
    element : str
        The absorbing element.
    edge : str
        The edge.
    cutoff : float64
        Half the length of the longest path in Å, as given or chosen.
    num_absorbers : int32
        The number of atoms whose multiple scattering was computed.
    num_frames : int32
        The number of frames read.
    """

    k: np.ndarray
    chi: np.ndarray
    chi_error: np.ndarray
    single: np.ndarray
    partial: dict[str, np.ndarray]
    mean_free_path: np.ndarray
    element: str
    edge: str
    cutoff: float
    num_absorbers: int
    num_frames: int

    def transform(
        self,
        weight: int = 2,
        window: tuple[float, float] = (3.0, 14.0),
        *,
        taper: float = 1.0,
        kind: str = "hanning",
    ) -> EXAFSTransform:
        """The Fourier transform of k^n chi(k) to distances.

        Parameters
        ----------
        weight : int32, optional
            The power n of k, 0 to 3. Default 2.
        window : tuple of float64, optional
            The range of k in 1/Å. Default (3, 14).
        taper : float64, optional
            With "hanning" the width in 1/Å of the rise, which is centered at the
            lower end of the window, and of the fall at the upper end. With
            "kaiser-bessel" the shape of the window, a positive number without unit:
            the larger, the narrower. Default 1.
        kind : {"hanning", "kaiser-bessel"}, optional
            The window. Default "hanning".

        Returns
        -------
        EXAFSTransform
            The transform from 0 to 10 Å.

        Raises
        ------
        InvalidParameter
            For a value out of its range, such as a window that ends beyond k.
        """
        if isinstance(weight, bool) or weight not in (0, 1, 2, 3):
            raise InvalidParameter(f"weight must be 0, 1, 2 or 3, not {weight!r}")
        if kind not in _WINDOWS:
            raise InvalidParameter(f"kind must be one of {_WINDOWS}, not {kind!r}")
        if not (_finite(taper) and taper > 0):
            raise InvalidParameter(f"taper must be positive, not {taper!r}")
        try:
            low, high = (float(x) for x in window)
        except (TypeError, ValueError):
            low = high = math.nan
        last = float(self.k[-1])
        if not 0 <= low < high <= last + 1e-9:
            raise InvalidParameter(
                f"window must be two increasing wave numbers from 0 to {last:g} 1/Å, "
                f"not {window!r}"
            )
        k = self.k
        if kind == "hanning":
            if taper > high - low:
                raise InvalidParameter("taper must not be wider than the window")
            # the squared sine rises over the taper around each end
            rise = np.clip((k - low) / taper + 0.5, 0, 1)
            fall = np.clip((high - k) / taper + 0.5, 0, 1)
            shape = np.sin(0.5 * np.pi * np.minimum(rise, fall)) ** 2
        else:
            place = (2 * k - low - high) / (high - low)
            inside = np.sqrt(np.clip(1 - place**2, 0, None))
            shape = np.where(
                np.abs(place) <= 1, np.i0(taper * inside) / np.i0(taper), 0
            )
        r = np.linspace(0, 10, 501)
        values = k**weight * self.chi * shape * (k[1] - k[0]) / math.sqrt(math.pi)
        return EXAFSTransform(
            r, np.exp(2j * np.outer(r, k)) @ values, k.copy(), shape, int(weight)
        )

    def write(self, path: str | os.PathLike) -> None:
        """Writes the fine structure as a table that fitting programs read: columns of
        numbers below lines that begin with #.

        Parameters
        ----------
        path : str or os.PathLike
            The file: k in 1/Å, chi, its error, and chi of single scattering.
        """
        header = (
            f"EXAFS of the {self.edge} edge of {self.element}, computed by MDAPY\n"
            f"paths up to {self.cutoff:.4f} Angstrom (half the length), "
            f"{self.num_frames} frames\n"
            "k  chi  chi_error  chi_single"
        )
        table = np.stack([self.k, self.chi, self.chi_error, self.single], axis=1)
        np.savetxt(path, table, fmt=("%8.4f", "%15.8e", "%15.8e", "%15.8e"),
                   header=header)  # fmt: skip


@dataclass
class _Sample:
    """What one pass over the frames keeps: for each pair of elements the distances in
    bins, and the neighborhoods of some absorbers, drawn alike from all."""

    element: str
    most: int  # neighborhoods
    seed: int
    counts: dict = field(default_factory=dict)
    places: dict = field(default_factory=dict)
    atoms: dict = field(default_factory=dict)
    frames: int = 0
    drawn: list = field(default_factory=list)  # (number, positions, symbols)

    def __post_init__(self):
        self.__random = np.random.default_rng(self.seed)
        self.__limit = math.inf

    def read(self, frame: System, cutoff: float) -> None:
        """Adds a frame."""
        self.frames += 1
        symbols = frame["element"]
        names, kinds = np.unique(symbols, return_inverse=True)
        reach = max(cutoff, _AROUND)
        pairs = NeighborList.build(frame, reach)
        if len(pairs.distances) and pairs.distances.min() < _CLOSEST:
            raise InvalidParameter(
                f"two atoms are {pairs.distances.min():.3g} Å apart: closer than "
                f"{_CLOSEST:g} Å, no molecule or crystal has them"
            )
        counts, places = _native.bin_distances(
            np.asarray(pairs.offsets), np.asarray(pairs.j), np.asarray(pairs.distances),
            kinds.astype(np.int32), len(names), _BIN, math.ceil(reach / _BIN) + 1,
        )  # fmt: skip
        sizes = np.bincount(kinds, minlength=len(names))
        for i, a in enumerate(names.tolist()):
            self.atoms[a] = self.atoms.get(a, 0) + int(sizes[i])
            for j, b in enumerate(names.tolist()):
                for kept, new in ((self.counts, counts), (self.places, places)):
                    kept[a, b] = kept.get((a, b), 0) + new[i, j]
        if self.most:
            self.__draw(frame, pairs, np.flatnonzero(symbols == self.element), cutoff)

    def __draw(self, frame: System, pairs: Any, absorbers: np.ndarray, cutoff: float):
        """Keeps the absorbers of the lowest random numbers of all frames so far."""
        numbers = self.__random.random(len(absorbers))
        x, matrix, symbols = frame["positions"], frame.box.matrix, frame["element"]
        offsets = np.asarray(pairs.offsets)
        for at in np.argsort(numbers)[: self.most]:
            if numbers[at] >= self.__limit:
                break
            i = absorbers[at]
            row = slice(offsets[i], offsets[i + 1])
            near = np.flatnonzero(pairs.distances[row] < cutoff) + offsets[i]
            j = pairs.j[near]
            around = x[j] - x[i] + pairs.shifts[near] @ matrix
            self.drawn.append((float(numbers[at]), around, symbols[j]))
        self.drawn.sort(key=lambda one: one[0])
        del self.drawn[self.most :]
        if len(self.drawn) == self.most:
            self.__limit = self.drawn[-1][0]

    def shells(
        self, pair: tuple[str, str], width: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """The mean distance in each group of width bins with atoms, and the mean number
        of atoms there around one of the first element."""
        counts, places = self.counts[pair], self.places[pair]
        pad = -len(counts) % width
        total = np.pad(counts, (0, pad)).reshape(-1, width)
        sums = np.arange(len(counts)) * counts + places / 2.0**32
        sums = np.pad(sums, (0, pad)).reshape(-1, width).sum(axis=1)
        total = total.sum(axis=1)
        used = total > 0
        return _BIN * sums[used] / total[used], total[used] / self.atoms[pair[0]]


class EXAFS:
    """The extended X-ray absorption fine structure (EXAFS) of an element: the
    oscillations of the absorption above an edge, which depend on the neighbors of the
    absorbing atoms. It is the mean over all atoms of the element and over directions,
    as of a powder, a glass or a liquid.

    Parameters
    ----------
    element : str
        The absorbing element, Li to Lr.
    edge : {"K", "L1", "L2", "L3"}, optional
        The shell that the photon empties. Default "K".
    k_max : float64, optional
        The largest wave number of the electron in 1/Å, 4 to 20. Default 16.
    cutoff : float64, optional
        Half the length of the longest path in Å: the distance of the farthest neighbor
        that counts. Paths fade out over the last Å. Default 2.5 times the mean distance
        from an absorbing atom to its nearest neighbor other than hydrogen, in the first
        frame that has absorbing atoms.
    multiple_scattering : bool, optional
        Include paths over two and three atoms. Default True.
    absorbers : int32, optional
        The number of absorbing atoms, drawn at random from all frames, whose multiple
        scattering is computed; single scattering is computed for all. Default 1000.
    amplitude : float64, optional
        The factor S0² of the whole fine structure, which is measured with a standard.
        Default 1.
    energy_shift : float64, optional
        What is added to the energy of k = 0 in eV, -30 to 30. Default 0.
    core_hole_width : float64, optional
        The full width of the level of the hole in eV. Default that of a table.
    tolerance : float64, optional
        Paths over two and three atoms that are estimated to be weaker than this part
        of the single scattering by one nearest neighbor are left out, 0 to 0.1.
        Default 0.01.
    seed : int64, optional
        The seed of the choice of absorbers. Default 0.

    Raises
    ------
    InvalidParameter
        For an unknown element or edge, or a value out of its range.
    """

    def __init__(
        self,
        element: str,
        edge: str = "K",
        *,
        k_max: float = 16.0,
        cutoff: float | None = None,
        multiple_scattering: bool = True,
        absorbers: int = 1000,
        amplitude: float = 1.0,
        energy_shift: float = 0.0,
        core_hole_width: float | None = None,
        tolerance: float = 0.01,
        seed: int = 0,
    ):
        number = int(atomic_numbers([element])[0])
        if not 3 <= number <= 103:
            raise InvalidParameter(f"element must be from Li to Lr, not {element!r}")
        if edge not in _EDGES:
            raise InvalidParameter(f"edge must be one of {_EDGES}, not {edge!r}")
        if edge != "K" and number < 11:
            raise InvalidParameter(f"{element} has no {edge} edge with fine structure")

        def within(name: str, value: Any, low: float, high: float) -> float:
            if not (_finite(value) and low <= value <= high):
                raise InvalidParameter(
                    f"{name} must be from {low:g} to {high:g}, not {value!r}"
                )
            return float(value)

        self.element, self.edge = element, edge
        self.k_max = within("k_max", k_max, 4, 20)
        self.cutoff = None if cutoff is None else within("cutoff", cutoff, 1, 20)
        self.multiple_scattering = bool(multiple_scattering)
        if not (_finite(absorbers) and absorbers == int(absorbers) and absorbers >= 1):
            raise InvalidParameter(f"absorbers must be at least 1, not {absorbers!r}")
        self.absorbers = int(absorbers)
        if not (_finite(amplitude) and amplitude > 0):
            raise InvalidParameter(f"amplitude must be positive, not {amplitude!r}")
        self.amplitude = float(amplitude)
        self.energy_shift = within("energy_shift", energy_shift, -30, 30)
        if core_hole_width is None:
            from mdapy.analysis.xray._hole_widths import WIDTHS

            at, widths = WIDTHS[edge]
            core_hole_width = math.exp(np.interp(number, at, np.log(widths)))
        self.core_hole_width = within("core_hole_width", core_hole_width, 0, 1000)
        self.tolerance = within("tolerance", tolerance, 0, 0.1)
        if not (_finite(seed) and seed == int(seed) and seed >= 0):
            raise InvalidParameter(f"seed must be a whole number from 0, not {seed!r}")
        self.seed = int(seed)

    def compute(
        self,
        frames: System | Iterable[System],
        *,
        progress: Any = None,
        cancel: Any = None,
    ) -> EXAFSResult:
        """The fine structure of a structure or of the mean of many.

        Parameters
        ----------
        frames : System or iterable of System
            The atoms, with an ``element`` column, or the frames of a simulation, read
            once.
        progress : callable, optional
            Called as ``progress(done, total)``: first with the frames read and a total
            of 0, then with the finished parts of the multiple scattering.
        cancel : CancelToken, optional
            Stops the calculation, which raises ``mdapy.errors.Cancelled``.

        Returns
        -------
        EXAFSResult
            The fine structure and its parts.

        Raises
        ------
        MissingProperty
            Without an ``element`` column.
        InvalidParameter
            Without atoms of the element, without a neighbor of them, or for atoms
            closer than 0.5 Å.
        """
        token = _native_token(cancel)
        sample = _Sample(
            self.element, self.absorbers if self.multiple_scattering else 0, self.seed
        )
        cutoff = self.cutoff
        early: list[System] = []  # frames before the first absorber
        for frame in [frames] if isinstance(frames, System) else frames:
            if token is not None and token.cancelled:
                raise Cancelled("the fine structure was cancelled")
            if "element" not in frame.table.columns:
                raise MissingProperty("EXAFS needs an element column")
            early.append(frame)
            if cutoff is None and not (frame["element"] == self.element).any():
                continue
            if sample.frames == 0:
                nearest = self.__nearest(frame)
                if cutoff is None:
                    cutoff = self.__chosen(nearest)
                elif self.multiple_scattering and cutoff > 1.1 * _LEGS * nearest:
                    warnings.warn(
                        f"the cutoff of {cutoff:g} Å is long enough for paths over four "
                        f"and more atoms, which are left out; they begin near "
                        f"{_LEGS * nearest:.1f} Å, 2.5 times the nearest distance",
                        stacklevel=2,
                    )
            for one in early:
                sample.read(one, cutoff)
                if progress is not None:
                    progress(sample.frames, 0)
            early = []
        if not sample.atoms.get(self.element):
            raise InvalidParameter(f"there is no atom of {self.element}")
        assert cutoff is not None
        return self.__result(sample, cutoff, progress, cancel)

    def __nearest(self, frame: System) -> float:
        """The mean distance from the absorbers to their nearest neighbor, hydrogen
        left out if there are others; infinite without any."""
        symbols = frame["element"]
        pairs = NeighborList.build(frame, _AROUND)
        offsets, far = np.asarray(pairs.offsets), np.asarray(pairs.distances)
        own = np.repeat(symbols == self.element, np.diff(offsets))
        for wanted in (own & (symbols[pairs.j] != "H"), own):
            distances = np.where(wanted, far, np.inf)
            full = np.diff(offsets) > 0
            least = np.minimum.reduceat(distances, offsets[:-1][full])
            least = least[np.isfinite(least)]
            if len(least):
                return float(least.mean())
        return math.inf

    def __chosen(self, nearest: float) -> float:
        if nearest == math.inf:
            raise InvalidParameter(
                f"no atom is within {_AROUND:g} Å of an atom of {self.element}"
            )
        return _LEGS * nearest

    def __result(
        self, sample: _Sample, cutoff: float, progress: Any, cancel: Any
    ) -> EXAFSResult:
        # the free atoms are needed only now
        from mdapy.analysis.xray._muffin_tins import BOHR, HARTREE, scattering

        k = _STEP * np.arange(round(self.k_max / _STEP) + 1)
        square = k**2 + self.energy_shift / _ENERGY
        above = square >= 0
        inner = np.sqrt(np.maximum(square, 0))  # from the Fermi level of the potentials
        coarse = _COARSE * np.arange(max(4, math.ceil(inner[-1] / _COARSE) + 1))
        own = self.element
        total = sum(sample.atoms.values())
        shells = {}
        for pair in sample.counts:
            distances, numbers = sample.shells(pair, 10)
            if len(distances):
                shells[pair] = (distances / BOHR, numbers)
        found = scattering(
            shells,
            {a: n / total for a, n in sample.atoms.items()},
            own, self.edge, coarse * BOHR, self.core_hole_width / HARTREE,
        )  # fmt: skip
        momentum = found.momentum / BOHR  # 1/Å from here on
        weights = _spline(coarse, inner)
        fine = weights @ momentum

        partial, unit = {}, 0.0
        probes = np.unique(
            [np.abs(coarse - q).argmin() for q in _PROBES if q <= coarse[-1]]
        )
        for s, b in enumerate(found.elements):
            distances, numbers = sample.shells((own, b), 1)
            near = distances < cutoff
            distances, numbers = (
                distances[near],
                numbers[near] * _fade(distances[near], cutoff),
            )
            chi = np.zeros(len(k))
            if len(distances):
                chi = _single(found, s, momentum, distances, numbers, weights, fine)
                # how strong one atom at the nearest distance is
                r = distances[0]
                back = np.abs((-1.0) ** np.arange(found.t.shape[2])
                              * (2 * np.arange(found.t.shape[2]) + 1)
                              @ found.t[s, probes].T)  # fmt: skip
                p = momentum[probes]
                unit = max(
                    unit, np.mean(back * np.exp(-2 * p.imag * r) / (p.real * r) ** 2)
                )
            partial[b] = self.amplitude * np.where(above, chi, 0)
        single = sum(partial.values())

        chi, error = single, np.zeros(len(k))
        if sample.drawn:
            parts, sizes = self.__paths(
                sample, found, momentum, probes, unit, cutoff, weights, fine,
                progress, cancel,
            )  # fmt: skip
            parts = self.amplitude * np.where(above, parts, 0)
            share = sizes / sizes.sum()
            chi = single + share @ parts
            if len(sizes) > 1:
                # of the mean of the parts; none when every absorber is there
                rest = 1 - sizes.sum() / sample.atoms[own]
                spread = share**2 @ (parts - share @ parts) ** 2
                error = np.sqrt(rest * spread * len(sizes) / (len(sizes) - 1))
        return EXAFSResult(
            k=k, chi=chi, chi_error=error, single=single, partial=partial,
            mean_free_path=1 / np.maximum(fine.imag, 1e-12), element=own,
            edge=self.edge, cutoff=float(cutoff), num_absorbers=len(sample.drawn),
            num_frames=sample.frames,
        )  # fmt: skip

    def __paths(
        self, sample, found, momentum, probes, unit, cutoff, weights, fine, progress,
        cancel,
    ) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """The multiple scattering of each part of the absorbers, and its size."""
        drawn = sample.drawn
        index = {a: s for s, a in enumerate(found.elements)}
        kinds = [
            np.array([index[a] for a in symbols], np.int32) for _, _, symbols in drawn
        ]
        starts = np.cumsum([0, *map(len, kinds)], dtype=np.int64)
        blocks = min(len(drawn), _BLOCKS)
        values, _, _ = _native.scattering_paths(
            starts=starts,
            positions=np.concatenate([around for _, around, _ in drawn]).reshape(-1, 3),
            kinds=np.concatenate(kinds),
            t=found.t, momentum=momentum, probes=probes.astype(np.int32),
            final_waves=found.final_waves, finals=found.finals,
            longest=cutoff, fade=min(_FADE, cutoff), weakest=self.tolerance * unit,
            bin=_BIN, blocks=blocks, fine=fine, interpolation=weights,
            progress=progress, cancel=_native_token(cancel),
        )  # fmt: skip
        edges = np.arange(blocks + 1) * len(drawn) // blocks
        return values.imag, np.diff(edges).astype(float)

    def __repr__(self) -> str:
        return (
            f"EXAFS({self.element!r}, {self.edge!r}, k_max={self.k_max:g}, "
            f"cutoff={self.cutoff}, multiple_scattering={self.multiple_scattering}, "
            f"absorbers={self.absorbers})"
        )


def _fade(distances: np.ndarray, cutoff: float) -> np.ndarray:
    """1, falling to 0 as a squared cosine before the cutoff."""
    place = np.clip((distances - cutoff) / min(_FADE, cutoff) + 1, 0, 1)
    return np.cos(0.5 * np.pi * place) ** 2


def _spline(x: np.ndarray, at: np.ndarray) -> np.ndarray:
    """(A, X) float64 the weights of values on an even mesh in the cubic spline through
    them at other points; its third derivative is continuous at the second and at the
    last but one."""
    n, h = len(x), x[1] - x[0]
    left, right = np.eye(n), np.zeros((n, n))
    inside = np.arange(1, n - 1)
    left[inside, inside - 1] = left[inside, inside + 1] = 1 / 6
    left[inside, inside] = 2 / 3
    right[inside, inside - 1] = right[inside, inside + 1] = 1 / h**2
    right[inside, inside] = -2 / h**2
    left[0, :3] = left[-1, -3:] = (1, -2, 1)
    second = np.linalg.solve(left, right)
    i = np.clip((at / h).astype(int), 0, n - 2)
    t = (at / h - i)[:, None]
    unit = np.eye(n)
    return (
        (1 - t) * unit[i] + t * unit[i + 1]
        + h**2 / 6 * ((1 - t) ** 3 - (1 - t)) * second[i]
        + h**2 / 6 * (t**3 - t) * second[i + 1]
    )  # fmt: skip


def _three_j(a: int, b: int, c: int) -> float:
    """The square of the 3j symbol of a, b and c without projections."""
    total = a + b + c
    if total % 2 or c < abs(a - b) or c > a + b:
        return 0.0
    half, f = total // 2, math.factorial
    return (
        f(total - 2 * a) * f(total - 2 * b) * f(total - 2 * c) / f(total + 1)
        * (f(half) / (f(half - a) * f(half - b) * f(half - c))) ** 2
    )  # fmt: skip


def _bare_hankel(z: np.ndarray, top: int) -> np.ndarray:
    """h_l(z) exp(-i z) of the outgoing spherical Hankel functions, l = 0 to top."""
    h = np.empty((top + 1, *z.shape), complex)
    h[0] = -1j / z
    h[1] = h[0] * (1 / z - 1j)
    for l in range(1, top):  # noqa: E741
        h[l + 1] = (2 * l + 1) / z * h[l] - h[l - 1]
    return h


def _amplitude(t: np.ndarray, p: np.ndarray, r: np.ndarray, wave: int) -> np.ndarray:
    """(R, K) complex128 r² times the amplitude of an atom at the distances r for a
    final wave: chi is the imaginary part of amplitude exp(2 i p r) / r², with the
    factor exp(2 i delta) of the absorber."""
    waves = t.shape[1]
    square = _bare_hankel(np.outer(r, p), waves + wave) ** 2
    total = np.zeros((len(r), len(p)), complex)
    for l in range(waves):  # noqa: E741
        for m in range(abs(l - wave), l + wave + 1, 2):
            total += (
                (2 * l + 1) * (2 * m + 1) * _three_j(wave, l, m) * t[:, l] * square[m]
            )
    return -total * (r**2)[:, None]


def _single(
    found: Any, kind: int, momentum: np.ndarray, distances: np.ndarray,
    numbers: np.ndarray, weights: np.ndarray, fine: np.ndarray,
) -> np.ndarray:  # fmt: skip
    """(K,) float64 the single scattering by the atoms of one element at distances."""
    # smooth in 1 / r: a cubic between the nearest four of a few distances
    ends = 1 / (distances[0] * 0.999), 1 / (distances[-1] * 1.001)
    nodes = np.linspace(*ends, _NODES)
    amplitude = sum(
        final * _amplitude(found.t[kind], momentum, 1 / nodes, int(wave))
        for wave, final in zip(found.final_waves, found.finals)
    )
    amplitude = amplitude @ weights.T
    at = (1 / distances - nodes[0]) / (nodes[1] - nodes[0])
    first = np.clip(at.astype(int) - 1, 0, _NODES - 4)
    shares = [
        math.prod((at - first - m) / (j - m) for m in range(4) if m != j)
        for j in range(4)
    ]
    out = np.zeros(len(fine), complex)
    for part in np.array_split(np.arange(len(distances)), len(distances) // 1000 + 1):
        value = sum(
            s[part, None] * amplitude[first[part] + j] for j, s in enumerate(shares)
        )
        r = distances[part]
        out += (numbers[part] / r**2) @ (value * np.exp(2j * np.outer(r, fine)))
    return out.imag
