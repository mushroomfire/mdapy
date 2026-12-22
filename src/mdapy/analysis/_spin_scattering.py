# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The dynamic structure factor of the magnetic moments of a trajectory."""

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from mdapy import units
from mdapy._core import analysis as _native
from mdapy.analysis._dynamic_scattering import _check_box, _checked_waves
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
from mdapy.errors import InvalidParameter, MissingProperty

# the smallest mean moment, over the mean size of the moments, that is taken
# for a direction of a magnet and not for the scatter of moments without one
_ORDERED = 0.1
# the components kept of a symmetric tensor, and where each goes in it
_COMPONENTS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
_PLACES = np.array([[0, 3, 4], [3, 1, 5], [4, 5, 2]])


@dataclass(frozen=True)
class SpinStructureFactorResult(Result):
    """The dynamic structure factor of the moments, for Q groups of wave
    vectors, L + 1 lags and as many frequencies.

    Attributes
    ----------
    waves : WaveVectors
        The wave vectors, the first axis of the arrays.
    times : numpy.ndarray
        (L + 1,) float64 lags in ps, from 0.
    frequencies : numpy.ndarray
        (L + 1,) float64 frequencies in THz, from 0 to half the number of
        frames in a ps.
    total : numpy.ndarray
        (Q, L + 1) float64, the dynamic structure factor of the three
        components of the moments together, in μB²/THz per atom, the same at
        -ν.
    longitudinal, transverse : numpy.ndarray or None
        (Q, L + 1) float64, the parts along ``axis`` and, for each of the two
        directions, across it, in μB²/THz; None without an axis.
    total_error, longitudinal_error, transverse_error : numpy.ndarray or None
        (Q, L + 1) float64 their standard errors, from blocks of the time or
        from the runs; None with fewer than four blocks.
    tensor : numpy.ndarray
        (Q, L + 1, 3, 3) float64, that of each two components x, y, z of the
        moments, symmetric, in μB²/THz.
    tensor_f : numpy.ndarray
        (Q, L + 1, 3, 3) float64, the correlations in time in μB².
    axis : numpy.ndarray or None
        (3,) float64 unit vector, that given or the direction of
        ``magnetization``; None when none was given and the moments have no
        common direction, their mean below a tenth of their size.
    magnetization : numpy.ndarray
        (3,) float64 the mean moment of the atoms over all the frames, μB.
    mean_moment : float64
        The mean size of the moments, μB.
    num_frames : int32
        The number of frames read.
    num_blocks : int32
        The number of blocks behind the errors.
    """

    waves: WaveVectors
    times: np.ndarray
    frequencies: np.ndarray
    total: np.ndarray
    longitudinal: np.ndarray | None
    transverse: np.ndarray | None
    total_error: np.ndarray | None
    longitudinal_error: np.ndarray | None
    transverse_error: np.ndarray | None
    tensor: np.ndarray
    tensor_f: np.ndarray
    axis: np.ndarray | None
    magnetization: np.ndarray
    mean_moment: float
    num_frames: int = 0
    num_blocks: int = 0

    @property
    def energies(self) -> np.ndarray:
        """(L + 1,) float64 the energies h ν of the frequencies in meV."""
        return self.frequencies * units.PLANCK * 1e3


class SpinStructureFactor:
    """The dynamic structure factor S(q, ν) of the magnetic moments of a
    trajectory at wave vectors of its box, which shows the spin waves.

    Parameters
    ----------
    waves : WaveVectors
        The wave vectors.
    resolution : float64, optional
        The full width at half maximum in THz of the Gaussian that broadens
        the spectra; the correlations reach lags of 1.5 over it. Default 0.2.
    axis : array_like, optional
        (3,) float64 the direction, of any length, that the longitudinal and
        the transverse parts refer to, as an antiferromagnet needs. Default
        that of the mean moment.
    """

    def __init__(
        self,
        waves: WaveVectors,
        resolution: float = 0.2,
        *,
        axis: ArrayLike | None = None,
    ):
        self.waves = _checked_waves(waves)
        self.resolution = _checked_resolution(resolution)
        self.axis = None
        if axis is not None:
            try:
                given = np.array(axis, dtype=np.float64)
            except (TypeError, ValueError):
                given = np.zeros(0)
            length = np.linalg.norm(given)
            if given.shape != (3,) or not 0 < length < math.inf:
                raise InvalidParameter(
                    f"axis must be three numbers, not all zero, not {axis!r}"
                )
            self.axis = given / length

    def compute(
        self,
        *runs: Iterable[System],
        interval: float | None = None,
        progress: Any = None,
        cancel: Any = None,
    ) -> SpinStructureFactorResult:
        """The correlations over the frames of a run, or of several runs.

        Parameters
        ----------
        *runs : iterable of System
            The frames of a run, such as a Trajectory, a list, or what
            ``MolecularDynamics.iterate`` gives, read once; or several
            independent runs of the same atoms, with the same axis. Each
            frame has the ``magmoms`` of its atoms, (N, 3) in μB. The box,
            that of ``waves``, stays as it is. The atoms are matched by the
            ``id`` column where the first frame has one, else in the same
            order.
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
        SpinStructureFactorResult
            The functions of time and of frequency at each group of wave
            vectors.

        Raises
        ------
        InvalidParameter
            Without frames or atoms, for frames of other atoms, not equally
            apart in time or without a time and no ``interval``, for a box
            that changes or is not that of ``waves``, moments that are not
            vectors, or a run shorter than the longest lag.
        MissingProperty
            Without ``magmoms``.
        """
        waves = self.waves
        hkl = np.ascontiguousarray(waves.indices, dtype=np.int32)
        inverse = np.linalg.inv(waves.matrix)

        def prepare(frame: System):
            _check_box(waves, frame)
            if "magmoms" not in frame.table.columns:
                raise MissingProperty("the frames need the magmoms column")
            if frame["magmoms"].shape != (len(frame), 3):
                raise InvalidParameter(
                    "the magmoms must be vectors, (N, 3): moments that are numbers "
                    "do not turn"
                )
            return (), np.zeros(len(frame), dtype=np.int32)

        reader = _Reader(
            runs, ("positions", "magmoms"), interval, True, prepare, progress, cancel
        )
        summed, sizes = np.zeros(3), 0.0

        def modes(batches: Iterator[list[np.ndarray]]) -> Iterator[list[np.ndarray]]:
            nonlocal summed, sizes
            for positions, moments in batches:
                summed = summed + moments.sum(axis=(0, 1))
                sizes += float(np.sqrt((moments**2).sum(axis=2)).sum())
                values = _native.wave_modes(
                    np.ascontiguousarray(positions @ inverse),
                    reader.atoms,
                    1,
                    hkl,
                    strengths=moments,
                    density=False,
                    cancel=reader.token,
                )
                yield [values.view(np.complex128)[:, :, 0, :, 0]]

        def sums(arrays: list[np.ndarray], origins: int, size: int) -> dict:
            return {"tensor": _tensor_sums(arrays[0], origins, size, waves, reader)}

        blocks, lags = _correlate(reader, self.resolution, ("tensor",), modes, sums)
        dt, n = reader.dt, reader.n
        magnetization = summed / (n * reader.num_frames)
        mean_moment = sizes / (n * reader.num_frames)
        axis = self.axis
        if axis is None:
            length = float(np.linalg.norm(magnetization))
            if length > _ORDERED * mean_moment:
                axis = magnetization / length
        members = waves.counts[:, None]

        def estimate(c: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            s = _spectrum(c["tensor"] / (members * n), dt, self.resolution)
            made = {"total": s[0] + s[1] + s[2]}
            if axis is not None:
                along = sum(
                    (1 if a == b else 2) * axis[a] * axis[b] * part
                    for (a, b), part in zip(_COMPONENTS, s)
                )
                made["longitudinal"] = along
                made["transverse"] = 0.5 * (made["total"] - along)
            return made

        mean = blocks.mean()
        made = estimate(mean)
        errors = blocks.errors(estimate) or {}
        f = mean["tensor"] / (members * n)

        def full(six: np.ndarray) -> np.ndarray:
            return np.moveaxis(six[_PLACES], (0, 1), (2, 3))

        return SpinStructureFactorResult(
            waves=waves,
            times=np.arange(lags + 1) * dt,
            frequencies=_frequencies(lags, dt),
            total=made["total"],
            longitudinal=made.get("longitudinal"),
            transverse=made.get("transverse"),
            total_error=errors.get("total"),
            longitudinal_error=errors.get("longitudinal"),
            transverse_error=errors.get("transverse"),
            tensor=full(_spectrum(f, dt, self.resolution)),
            tensor_f=full(f),
            axis=axis,
            magnetization=magnetization,
            mean_moment=mean_moment,
            num_frames=reader.num_frames,
            num_blocks=blocks.num_blocks,
        )

    def __repr__(self) -> str:
        axis = None if self.axis is None else self.axis.tolist()
        return (
            f"SpinStructureFactor({self.waves!r}, resolution={self.resolution}, "
            f"axis={axis})"
        )


def _tensor_sums(
    modes: np.ndarray, origins: int, size: int, waves: WaveVectors, reader: _Reader
) -> np.ndarray:
    """(6, Q, size) the products of each two components of the modes (M, W, 3)
    at the time origins and at every frame, summed over the origins and the
    waves of each group."""
    group = waves.group

    def part(first: int, last: int) -> tuple[int, int, np.ndarray]:
        x = np.ascontiguousarray(modes[:, first:last].transpose(1, 2, 0))
        a = np.conj(np.fft.fft(x[..., :origins], n=size))
        b = np.fft.fft(x, n=size)
        found = np.stack(
            [0.5 * (a[:, i] * b[:, j] + a[:, j] * b[:, i]) for i, j in _COMPONENTS]
        )
        starts = np.flatnonzero(np.diff(group[first:last], prepend=-1))
        low = int(group[first])
        return low, low + len(starts), np.add.reduceat(found, starts, axis=1)

    total = np.zeros((len(_COMPONENTS), len(waves), size), dtype=np.complex128)
    step = max(1, _SLICE // (3 * size))
    for low, high, found in _in_slices(part, modes.shape[1], step, reader.check):
        total[:, low:high] += found
    return np.fft.ifft(total).real
