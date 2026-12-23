# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The self part of the Van Hove function: how far atoms go in a time."""

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from mdapy.analysis._distribution import _elements
from mdapy.analysis._time_correlation import _Reader
from mdapy.core._atoms import _mask
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter


@dataclass(frozen=True)
class SelfVanHoveResult(Result):
    """The displacements of the atoms after each of T times.

    Attributes
    ----------
    times : numpy.ndarray
        (T,) float64 the times in ps, the shortest first: the multiples of
        the time between frames nearest to those asked for, each once.
    r : numpy.ndarray
        (B,) float64 the middles of the bins of the displacement, Å.
    density : numpy.ndarray
        (T, B) float64 the density of the displacements 4πr² G(r, t), in 1/Å;
        its integral is the fraction of the atoms that went less than the
        last bin.
    msd : numpy.ndarray
        (T,) float64 the mean squared displacement in Å², of any length.
    non_gaussian : numpy.ndarray
        (T,) float64 the non-Gaussian parameter, 0 for a Gaussian motion; NaN
        where no atom moved.
    partial_density, partial_msd, partial_non_gaussian : dict
        The same of the atoms of each element; empty without an element
        column.
    num_frames : int32
        The number of frames read.
    """

    times: np.ndarray
    r: np.ndarray
    density: np.ndarray
    msd: np.ndarray
    non_gaussian: np.ndarray
    partial_density: dict[str, np.ndarray] = field(default_factory=dict)
    partial_msd: dict[str, np.ndarray] = field(default_factory=dict)
    partial_non_gaussian: dict[str, np.ndarray] = field(default_factory=dict)
    num_frames: int = 0


class SelfVanHove:
    """The self part of the Van Hove function of a trajectory: the
    distribution of the distances that atoms go in given times, with the
    mean squared displacement and the non-Gaussian parameter.

    Parameters
    ----------
    times : array_like
        float64 or (T,) float64 the times in ps, each taken to the nearest
        multiple of the time between frames.
    r_max : float64, optional
        The largest displacement of the bins in Å. Default 10.
    bins : int32, optional
        The number of bins. Default 200.
    unwrap : bool, optional
        Follow the atoms through the periodic boundaries (True, default), or
        take the positions as they are, already unwrapped (False).
    """

    def __init__(
        self,
        times: ArrayLike,
        r_max: float = 10.0,
        bins: int = 200,
        *,
        unwrap: bool = True,
    ):
        try:
            given = np.atleast_1d(np.array(times, dtype=np.float64))
        except (TypeError, ValueError):
            given = np.zeros(0)
        if given.ndim != 1 or len(given) == 0 or not (given > 0).all():
            raise InvalidParameter(f"times must be positive numbers, not {times!r}")
        if not np.isfinite(given).all():
            raise InvalidParameter("times must be finite")
        if not 0 < r_max < math.inf:
            raise InvalidParameter(f"r_max must be positive, not {r_max!r}")
        if int(bins) != bins or bins < 1:
            raise InvalidParameter(f"bins must be a positive integer, not {bins!r}")
        self.times = given
        self.r_max = float(r_max)
        self.bins = int(bins)
        self.unwrap = bool(unwrap)

    def compute(
        self,
        *runs: Iterable[System],
        atoms: ArrayLike | None = None,
        interval: float | None = None,
        progress: Any = None,
        cancel: Any = None,
    ) -> SelfVanHoveResult:
        """The displacements over the frames of a run, or of several runs,
        every frame a time origin.

        Parameters
        ----------
        *runs : iterable of System
            The frames of a run, such as a Trajectory, a list, or what
            ``MolecularDynamics.iterate`` gives, read once; or several
            independent runs of the same atoms. The atoms are matched by the
            ``id`` column where the first frame has one, else in the same
            order. With ``unwrap`` and without an ``image`` column, atoms must
            move less than half the box between frames.
        atoms : array_like, optional
            A boolean mask or indices of the atoms of the first frame of each
            run to take. Default all.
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
        SelfVanHoveResult
            The density of the displacements and its moments at each time.

        Raises
        ------
        InvalidParameter
            Without frames or atoms, for frames of other atoms, not equally
            apart in time or without a time and no ``interval``, for a time
            less than half that between frames, or a run not longer than the
            longest time.
        """

        def prepare(frame: System):
            found = _elements(frame)
            names = ("",) if found is None else tuple(found[0])
            index = np.zeros(len(frame), np.int64) if found is None else found[1]
            keep = None if atoms is None else np.flatnonzero(_mask(atoms, len(frame)))
            if keep is not None:
                if len(keep) == 0:
                    raise InvalidParameter("atoms selects no atom")
                index = index[keep]
            sizes = np.bincount(index, minlength=len(names))
            present = np.flatnonzero(sizes)
            index = np.searchsorted(present, index)
            key = (tuple(names[k] for k in present), tuple(sizes[present].tolist()))
            return key, (keep, index)

        reader = _Reader(
            runs, ("positions",), interval, False, prepare, progress, cancel,
            unwrap=self.unwrap,
        )  # fmt: skip
        lags: np.ndarray | None = None
        for k in range(len(runs)):
            kept = None  # the last frames, as many as the longest lag
            t = 0
            for (positions,) in reader.batches(k):
                keep, index = reader.atoms
                if lags is None:
                    lags = self.__lags(reader.dt)
                    types = len(reader.key[0])
                    counts = np.zeros((len(lags), types * (self.bins + 1)), np.int64)
                    squares = np.zeros((len(lags), types))
                    fourths = np.zeros((len(lags), types))
                    origins = np.zeros(len(lags), dtype=np.int64)
                if kept is None:
                    kept = np.empty((lags.max(), len(index), 3))
                    start = index * (self.bins + 1)
                for frame in positions:
                    x = frame if keep is None else frame[keep]
                    for i, lag in enumerate(lags):
                        if lag > t:
                            continue
                        step = x - kept[(t - lag) % len(kept)]
                        square = np.einsum("na,na->n", step, step)
                        place = np.sqrt(square) * (self.bins / self.r_max)
                        place = np.minimum(place, self.bins).astype(np.int64)
                        counts[i] += np.bincount(
                            start + place, minlength=len(counts[i])
                        )
                        squares[i] += np.bincount(index, square, types)
                        fourths[i] += np.bincount(index, square * square, types)
                        origins[i] += 1
                    kept[t % len(kept)] = x
                    t += 1
            if t == 0:
                raise InvalidParameter(f"run {k} has no frames")
            if t <= lags.max():
                raise InvalidParameter(
                    f"run {k} has {t} frames, {(t - 1) * reader.dt:.6g} ps, not more "
                    f"than the longest time, {lags.max() * reader.dt:.6g} ps"
                )

        names, sizes = reader.key
        width = self.r_max / self.bins
        counts = counts.reshape(len(lags), types, self.bins + 1)[:, :, : self.bins]

        def made(which: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            number = origins * np.array(sizes)[which].sum()
            density = counts[:, which].sum(axis=1) / (number[:, None] * width)
            second = squares[:, which].sum(axis=1) / number
            fourth = fourths[:, which].sum(axis=1) / number
            moved = np.where(second > 0, second, np.nan)
            return density, second, 0.6 * fourth / moved**2 - 1

        density, msd, non_gaussian = made(slice(None))
        partial = {}
        if names != ("",):
            own = {name: made([k]) for k, name in enumerate(names)}
            partial = {
                key: {name: values[i] for name, values in own.items()}
                for i, key in enumerate(
                    ("partial_density", "partial_msd", "partial_non_gaussian")
                )
            }
        return SelfVanHoveResult(
            times=lags * reader.dt,
            r=(np.arange(self.bins) + 0.5) * width,
            density=density,
            msd=msd,
            non_gaussian=non_gaussian,
            **partial,
            num_frames=reader.num_frames,
        )

    def __lags(self, dt: float) -> np.ndarray:
        """The times in frames, each once, the shortest first."""
        lags = np.round(self.times / dt).astype(np.int64)
        if (lags < 1).any():
            raise InvalidParameter(
                f"the time {self.times.min():.6g} ps is shorter than half that "
                f"between frames, {dt:.6g} ps"
            )
        return np.unique(lags)

    def __repr__(self) -> str:
        return (
            f"SelfVanHove(times={self.times.tolist()}, r_max={self.r_max}, "
            f"bins={self.bins}, unwrap={self.unwrap})"
        )
