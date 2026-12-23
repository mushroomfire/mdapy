# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The dynamic structure factor of a trajectory, its intermediate scattering
functions and the correlations of its currents."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mdapy import units
from mdapy._core import analysis as _native
from mdapy.analysis._distribution import _elements
from mdapy.analysis._scattering import RADIATIONS
from mdapy.analysis._time_correlation import (
    _SLICE,
    _checked_resolution,
    _correlate,
    _frequencies,
    _in_slices,
    _Reader,
    _spectrum,
)
from mdapy.analysis._waves import WaveVectors
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.elements import neutron_scattering_lengths, xray_form_factors
from mdapy.errors import InvalidParameter, MissingProperty

# the largest difference of the box from that of the wave vectors, relative
_SAME_BOX = 1e-6


def _checked_waves(waves: Any) -> WaveVectors:
    if not isinstance(waves, WaveVectors):
        raise InvalidParameter(
            "waves must be a WaveVectors, from its path, shells or points, "
            f"not {type(waves).__name__}"
        )
    return waves


def _check_box(waves: WaveVectors, frame: System) -> None:
    """Whether the box of a frame is that of the wave vectors."""
    scale = np.linalg.norm(waves.matrix, axis=1)
    change = np.abs(frame.box.matrix - waves.matrix).max(axis=1)
    if (change > _SAME_BOX * scale).any():
        raise InvalidParameter(
            "the box of the frames is not that of the wave vectors: make "
            "them with a frame of the run"
        )


@dataclass(frozen=True)
class DynamicStructureFactorResult(Result):
    """The dynamic structure factor and what comes with it, for Q groups of
    wave vectors, L + 1 lags and as many frequencies.

    Attributes
    ----------
    waves : WaveVectors
        The wave vectors, the first axis of the arrays.
    times : numpy.ndarray
        (L + 1,) float64 lags in ps, from 0.
    frequencies : numpy.ndarray
        (L + 1,) float64 frequencies in THz, from 0 to half the number of
        frames in a ps.
    f : numpy.ndarray
        (Q, L + 1) float64, the coherent intermediate scattering function
        F(q, t); F(q, 0) is the static structure factor.
    s : numpy.ndarray
        (Q, L + 1) float64, the dynamic structure factor S(q, ν) in 1/THz,
        the same at -ν: twice its integral over the frequencies is F(q, 0).
    f_error, s_error : numpy.ndarray or None
        (Q, L + 1) float64 their standard errors, from blocks of the time or
        from the runs; None with fewer than four blocks.
    partial_f, partial_s : dict
        (Q, L + 1) float64 parts of each pair of elements ``(a, b)``, ``a``
        not after ``b`` by atomic number, such that the whole is the sum of
        those of (a, a) and twice those of (a, b); empty without an element
        column.
    longitudinal, transverse : numpy.ndarray or None
        (Q, L + 1) float64 spectra of the currents along the wave vector and,
        for each of the two directions, across it, in Å²/ps² per THz; NaN at
        q = 0; None without ``currents``.
    longitudinal_f, transverse_f : numpy.ndarray or None
        (Q, L + 1) float64 the correlations in time in Å²/ps².
    longitudinal_error, transverse_error : numpy.ndarray or None
        (Q, L + 1) float64 the standard errors of the spectra.
    incoherent, incoherent_f, incoherent_error : numpy.ndarray or None
        (Q, L + 1) float64 the incoherent dynamic structure factor in 1/THz,
        the self intermediate scattering function, 1 at t = 0, and the
        standard error of the latter; None without ``incoherent``.
    partial_incoherent, partial_incoherent_f : dict
        (Q, L + 1) float64 those of the atoms of each element, per atom of
        it; empty without ``incoherent`` or an element column.
    fractions : dict
        The fraction of the atoms of each element, float64.
    num_frames : int32
        The number of frames read.
    num_blocks : int32
        The number of blocks behind the errors.
    """

    waves: WaveVectors
    times: np.ndarray
    frequencies: np.ndarray
    f: np.ndarray
    s: np.ndarray
    f_error: np.ndarray | None
    s_error: np.ndarray | None
    partial_f: dict[tuple[str, str], np.ndarray]
    partial_s: dict[tuple[str, str], np.ndarray]
    longitudinal: np.ndarray | None = None
    transverse: np.ndarray | None = None
    longitudinal_f: np.ndarray | None = None
    transverse_f: np.ndarray | None = None
    longitudinal_error: np.ndarray | None = None
    transverse_error: np.ndarray | None = None
    incoherent: np.ndarray | None = None
    incoherent_f: np.ndarray | None = None
    incoherent_error: np.ndarray | None = None
    partial_incoherent: dict[str, np.ndarray] = field(default_factory=dict)
    partial_incoherent_f: dict[str, np.ndarray] = field(default_factory=dict)
    fractions: dict[str, float] = field(default_factory=dict)
    num_frames: int = 0
    num_blocks: int = 0

    @property
    def energies(self) -> np.ndarray:
        """(L + 1,) float64 the energies h ν of the frequencies in meV."""
        return self.frequencies * units.PLANCK * 1e3

    def weighted(
        self, radiation: str, *, weights: Mapping[str, float] | None = None
    ) -> np.ndarray:
        """The coherent dynamic structure factor as X-rays or neutrons see
        it: the parts of the pairs of elements times the weights of both.

        Parameters
        ----------
        radiation : {"xray", "neutron"}
            The form factors of neutral atoms at the length of each wave
            vector, or the coherent scattering lengths of the natural
            elements.
        weights : dict of str to float64, optional
            Weights that replace those of the radiation for some elements.

        Returns
        -------
        numpy.ndarray
            (Q, L + 1) float64, per atom, in electrons² per THz for X-rays
            and fm² per THz for neutrons.

        Raises
        ------
        InvalidParameter
            For another radiation or an element without a weight.
        MissingProperty
            If the frames had no ``element`` column.
        """
        if radiation not in RADIATIONS:
            raise InvalidParameter(
                f"radiation must be one of {RADIATIONS}, not {radiation!r}"
            )
        if not self.partial_s:
            raise MissingProperty("the weights of the elements need an element column")
        given = dict(weights or {})
        scale = {}
        for element in self.fractions:
            if element in given:
                scale[element] = np.full(len(self.waves), float(given[element]))
            elif radiation == "xray":
                scale[element] = xray_form_factors([element], self.waves.length)[0]
            else:
                length = float(neutron_scattering_lengths([element])[0])
                scale[element] = np.full(len(self.waves), length)
        total = np.zeros_like(self.s)
        for (a, b), part in self.partial_s.items():
            both = 1.0 if a == b else 2.0
            total += both * (scale[a] * scale[b])[:, None] * part
        return total


class DynamicStructureFactor:
    """The dynamic structure factor S(q, ν) of a trajectory at wave vectors of
    its box, with the intermediate scattering functions.

    Parameters
    ----------
    waves : WaveVectors
        The wave vectors.
    resolution : float64, optional
        The full width at half maximum in THz of the Gaussian that broadens
        the spectra; the correlations reach lags of 1.5 over it. Default 0.2.
    currents : bool, optional
        Also the longitudinal and the transverse correlations of the
        currents, which need the velocities. Default False.
    incoherent : bool, optional
        Also the incoherent part, that of each atom with itself, which takes
        far longer and memory for the positions of twice as many frames as
        lags. Default False.
    """

    def __init__(
        self,
        waves: WaveVectors,
        resolution: float = 0.2,
        *,
        currents: bool = False,
        incoherent: bool = False,
    ):
        self.waves = _checked_waves(waves)
        self.resolution = _checked_resolution(resolution)
        self.currents = bool(currents)
        self.incoherent = bool(incoherent)

    def compute(
        self,
        *runs: Iterable[System],
        interval: float | None = None,
        progress: Any = None,
        cancel: Any = None,
    ) -> DynamicStructureFactorResult:
        """The correlations over the frames of a run, or of several runs.

        Parameters
        ----------
        *runs : iterable of System
            The frames of a run, such as a Trajectory, a list, or what
            ``MolecularDynamics.iterate`` gives, read once; or several
            independent runs of the same atoms. The box, that of ``waves``,
            stays as it is. The atoms are matched by the ``id`` column where
            the first frame has one, else in the same order; positions may
            be wrapped or not.
        interval : float64, optional
            The time between frames in ps. Default that of the ``time`` in
            the information of the frames, as MDAPY's dynamics gives it.
        progress : callable, optional
            Called as ``progress(done, total)`` with the frames read; total
            is 0 when their number is not known.
        cancel : CancelToken, optional
            Stops the calculation, which raises ``mdapy.errors.Cancelled``.

        Returns
        -------
        DynamicStructureFactorResult
            The functions of time and of frequency at each group of wave
            vectors.

        Raises
        ------
        InvalidParameter
            Without frames or atoms, for frames of other atoms, not equally
            apart in time or without a time and no ``interval``, for a box
            that changes or is not that of ``waves``, or a run shorter than
            the longest lag.
        MissingProperty
            With ``currents``, without velocities.
        """
        waves = self.waves
        hkl = np.ascontiguousarray(waves.indices, dtype=np.int32)
        inverse = np.linalg.inv(waves.matrix)
        columns = ("positions", "velocities") if self.currents else ("positions",)

        def prepare(frame: System):
            _check_box(waves, frame)
            if self.currents and "velocities" not in frame.table.columns:
                raise MissingProperty("the currents need the velocities column")
            found = _elements(frame)
            names = ("",) if found is None else tuple(found[0])
            index = np.zeros(len(frame), np.int64) if found is None else found[1]
            sizes = np.bincount(index, minlength=len(names))
            return (names, tuple(sizes.tolist())), index.astype(np.int32)

        reader = _Reader(runs, columns, interval, True, prepare, progress, cancel)

        def modes(batches: Iterator[list[np.ndarray]]) -> Iterator[list[np.ndarray]]:
            for batch in batches:
                fractional = np.ascontiguousarray(batch[0] @ inverse)
                values = _native.wave_modes(
                    fractional,
                    reader.atoms,
                    len(reader.key[0]),
                    hkl,
                    strengths=batch[1] if self.currents else None,
                    cancel=reader.token,
                ).view(np.complex128)[..., 0]
                yield [values, fractional] if self.incoherent else [values]

        lengths = waves.length > 0
        along = waves.indices @ np.linalg.inv(waves.matrix).T
        norm = np.linalg.norm(along, axis=1, keepdims=True)
        along = np.divide(along, norm, out=np.zeros_like(along), where=norm > 0)

        def sums(arrays: list[np.ndarray], origins: int, size: int) -> dict:
            made = _mode_sums(arrays[0], origins, size, waves, along, reader.check)
            if self.incoherent:
                made["self"] = _self_sums(
                    arrays[1],
                    origins,
                    size,
                    waves,
                    reader.atoms,
                    reader.key,
                    reader.check,
                )
            return made

        tracked = ("coherent",)
        tracked += ("longitudinal", "transverse") if self.currents else ()
        tracked += ("self",) if self.incoherent else ()
        blocks, lags = _correlate(reader, self.resolution, tracked, modes, sums)
        dt, n = reader.dt, reader.n
        names, sizes = reader.key
        named = names != ("",)
        members = waves.counts[:, None]

        def estimate(c: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            f = c["coherent"] / (members * n)
            made = {"f": f, "s": _spectrum(f, dt, self.resolution)}
            for name in ("longitudinal", "transverse"):
                if name in c:
                    f = np.where(lengths[:, None], c[name] / (members * n), np.nan)
                    made[f"{name}_f"] = f
                    made[name] = _spectrum(f, dt, self.resolution)
            if "self" in c:
                f = c["self"].sum(axis=0) / (members * n)
                made["incoherent_f"] = f
                made["incoherent"] = _spectrum(f, dt, self.resolution)
            return made

        mean = blocks.mean()
        made = estimate(mean)
        errors = blocks.errors(estimate) or {}
        errors = {
            "f_error": errors.get("f"),
            "s_error": errors.get("s"),
            "longitudinal_error": errors.get("longitudinal"),
            "transverse_error": errors.get("transverse"),
            "incoherent_error": errors.get("incoherent_f"),
        }
        partial_f, own_f = {}, {}
        if named:
            pairs = [(a, b) for a in range(len(names)) for b in range(a, len(names))]
            partial_f = {
                (names[a], names[b]): part / (members * n)
                for (a, b), part in zip(pairs, mean["pairs"])
            }
            if self.incoherent:
                own_f = {
                    name: part / (members * count)
                    for name, count, part in zip(names, sizes, mean["self"])
                }

        def spectra(functions: dict) -> dict:
            return {
                key: _spectrum(value, dt, self.resolution)
                for key, value in functions.items()
            }

        return DynamicStructureFactorResult(
            waves=waves,
            times=np.arange(lags + 1) * dt,
            frequencies=_frequencies(lags, dt),
            **made,
            **errors,
            partial_f=partial_f,
            partial_s=spectra(partial_f),
            partial_incoherent_f=own_f,
            partial_incoherent=spectra(own_f),
            fractions=dict(zip(names, (count / n for count in sizes))) if named else {},
            num_frames=reader.num_frames,
            num_blocks=blocks.num_blocks,
        )

    def __repr__(self) -> str:
        return (
            f"DynamicStructureFactor({self.waves!r}, resolution={self.resolution}, "
            f"currents={self.currents}, incoherent={self.incoherent})"
        )


def _mode_sums(
    modes: np.ndarray,
    origins: int,
    size: int,
    waves: WaveVectors,
    along: np.ndarray,
    check: Any,
) -> dict[str, np.ndarray]:
    """The products of the modes (M, W, types, 1 or 4) at the time origins and
    at every frame, summed over the origins and the waves of each group: of
    the pairs of types (P, Q, size), of all the atoms (Q, size), and of their
    currents along and across each wave, whose directions are (W, 3)."""
    _, count, types, strengths = modes.shape
    group = waves.group
    pairs = [(a, b) for a in range(types) for b in range(a, types)]

    def part(first: int, last: int) -> tuple[int, int, list[np.ndarray]]:
        x = np.ascontiguousarray(modes[:, first:last].transpose(1, 2, 3, 0))
        a = np.conj(np.fft.fft(x[..., :origins], n=size))
        b = np.fft.fft(x, n=size)
        a0, b0 = a[:, :, 0], b[:, :, 0]
        found = [
            0.5 * (a0[:, i] * b0[:, j] + a0[:, j] * b0[:, i])
            if i != j
            else a0[:, i] * b0[:, i]
            for i, j in pairs
        ]
        found.append(a0.sum(axis=1) * b0.sum(axis=1))
        if strengths > 1:
            ja, jb = a[:, :, 1:].sum(axis=1), b[:, :, 1:].sum(axis=1)
            unit = along[first:last, :, None]
            parallel = (ja * unit).sum(axis=1) * (jb * unit).sum(axis=1)
            found.append(parallel)
            found.append(0.5 * ((ja * jb).sum(axis=1) - parallel))
        starts = np.flatnonzero(np.diff(group[first:last], prepend=-1))
        low = int(group[first])
        return low, low + len(starts), [np.add.reduceat(p, starts) for p in found]

    outputs = len(pairs) + 1 + (2 if strengths > 1 else 0)
    total = np.zeros((outputs, len(waves), size), dtype=np.complex128)
    step = max(1, _SLICE // (types * strengths * size))
    for low, high, found in _in_slices(part, count, step, check):
        for k, values in enumerate(found):
            total[k, low:high] += values
    lagged = np.fft.ifft(total).real
    made = {"pairs": lagged[: len(pairs)], "coherent": lagged[len(pairs)]}
    if strengths > 1:
        made["longitudinal"], made["transverse"] = lagged[-2], lagged[-1]
    return made


def _self_sums(
    fractional: np.ndarray,
    origins: int,
    size: int,
    waves: WaveVectors,
    type_of: np.ndarray,
    key: tuple,
    check: Any,
) -> np.ndarray:
    """(types, Q, size) the products of exp(-i q · r) of each atom at the time
    origins and at every frame, summed over the origins, the atoms of each
    type and the waves of each group, from positions (M, N, 3) along the
    vectors of the box."""
    member = (type_of[None, :] == np.arange(len(key[0]))[:, None]).astype(np.float64)

    def part(first: int, last: int) -> np.ndarray:
        x = np.ascontiguousarray(fractional[:, first:last].transpose(2, 1, 0))
        total = np.zeros((len(member), len(waves), size), dtype=np.complex128)
        phase = np.empty(x.shape[1:], dtype=np.complex128)
        for index, group in zip(waves.indices.astype(np.float64), waves.group):
            h, k, m = index
            angle = -2 * np.pi * (h * x[0] + k * x[1] + m * x[2])
            np.cos(angle, out=phase.real)
            np.sin(angle, out=phase.imag)
            cross = np.conj(np.fft.fft(phase[:, :origins], n=size))
            cross *= np.fft.fft(phase, n=size)
            total[:, group] += np.einsum("ta,af->tf", member[:, first:last], cross)
        return total

    step = max(1, _SLICE // size)
    total = sum(_in_slices(part, fractional.shape[1], step, check))
    return np.fft.ifft(total).real
