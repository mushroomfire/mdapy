# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What the time correlations of trajectories share: frames read once and in
bounded memory, sums over every time origin by fast Fourier transforms,
spectra of a chosen resolution, and errors from blocks of the time."""

import itertools
import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from mdapy.analysis._dynamics import _Matching, _Unwrapping
from mdapy.analysis._fourier import _smooth
from mdapy.core.system import System
from mdapy.core.threads import _native_token, get_num_threads
from mdapy.errors import Cancelled, InvalidParameter

# the time of the longest lag times the resolution: the Gaussian that sets the
# resolution has fallen to 3e-4 there
_REACH = 1.5
# the most bytes of the frames read together, and the most of them
_BATCH_BYTES = 64_000_000
_BATCH_FRAMES = 256
# the most blocks of time kept for the errors, of which half are left when
# they are merged two by two, and the fewest that give an error
_MOST_BLOCKS = 32
_FEWEST_BLOCKS = 4
# values transformed together, few enough for the cache
_SLICE = 1 << 17
# the largest change of the time between frames, relative to it
_UNEVEN = 1e-4
# the largest change of the vectors of the box, relative to their length
_SAME_BOX = 1e-6


def _checked_resolution(resolution: float) -> float:
    try:
        value = float(resolution)
    except (TypeError, ValueError):
        value = math.nan
    if not 0 < value < math.inf:
        raise InvalidParameter(
            f"resolution must be a positive number, not {resolution!r}"
        )
    return value


def _check_runs(runs: tuple) -> None:
    """Whether each run is a sequence of frames, not a frame."""
    if not runs:
        raise InvalidParameter("there are no frames: give one run or more")
    for run in runs:
        if isinstance(run, System) or not isinstance(run, Iterable):
            raise InvalidParameter(
                "each run is a sequence of frames, such as a Trajectory or a list "
                f"of systems, not {type(run).__name__}"
            )


class _Reader:
    """The columns of the frames of the runs of one calculation, the atoms in
    the order of the first frame of each run, and what the runs must share.
    With unwrap the positions follow the atoms through the boundaries. The
    column "box" is the box of the frame, (5, 3) float64: its vectors, its
    origin and its periodic directions."""

    def __init__(
        self,
        runs: tuple,
        columns: tuple[str, ...],
        interval: float | None,
        fixed_box: bool,
        prepare: Callable[[System], tuple[Any, Any]],
        progress: Any,
        cancel: Any,
        *,
        unwrap: bool = False,
    ):
        _check_runs(runs)
        if interval is not None and not (
            isinstance(interval, (int, float, np.integer, np.floating))
            and 0 < interval < math.inf
        ):
            raise InvalidParameter(f"interval must be positive, not {interval!r}")
        self.runs = runs
        self.columns = columns
        self.interval = None if interval is None else float(interval)
        self.dt = self.interval  # ps, known once two frames are read
        self.n: int | None = None
        # what prepare gives for the first frame of a run: a key, the same for
        # every run, and what belongs to the atoms of the run as they come
        self.key: Any = None
        self.atoms: Any = None
        self.num_frames = 0
        self.__size = 2  # frames read together
        self.__prepare = prepare
        self.__fixed_box = fixed_box
        self.__unwrap = unwrap
        self.__matrix: np.ndarray | None = None
        self.__progress = progress
        self.__token = _native_token(cancel)
        self.__total = (
            sum(len(run) for run in runs)
            if progress is not None and all(isinstance(run, Sequence) for run in runs)
            else 0
        )

    @property
    def token(self) -> Any:
        return self.__token

    def check(self) -> None:
        if self.__token is not None and self.__token.cancelled:
            raise Cancelled("the time correlation was cancelled")

    def report(self) -> None:
        if self.__progress is not None:
            self.__progress(self.num_frames, self.__total)

    def __frames(self, k: int) -> Iterator[list[np.ndarray]]:
        """The columns of each frame of run k, checked."""
        matching = _Matching()
        unwrapping = _Unwrapping() if self.__unwrap else None
        before = None
        where = f"run {k}: " if len(self.runs) > 1 else ""
        for t, frame in enumerate(self.runs[k]):
            try:
                match = matching(frame)
            except InvalidParameter as error:
                raise InvalidParameter(f"{where}{error}") from None
            if t == 0:
                if len(frame) == 0:
                    raise InvalidParameter("the frames have no atoms")
                key, self.atoms = self.__prepare(frame)
                if self.n is None:
                    self.n, self.key = len(frame), key
                elif len(frame) != self.n or key != self.key:
                    raise InvalidParameter(
                        f"{where}its atoms are not those of the first run"
                    )
            if self.__fixed_box:
                self.__same_box(frame, f"{where}frame {t}")
            if self.interval is None:
                time = frame.info.get("time")
                if time is None:
                    raise InvalidParameter(
                        f"{where}frame {t} has no time in its info: give interval, "
                        "the time between frames in ps"
                    )
                time = float(time)
                if before is not None:
                    step = time - before
                    if self.dt is None and step > 0:
                        self.dt = step
                    if self.dt is None or abs(step - self.dt) > (
                        _UNEVEN * self.dt + 1e-9 * abs(time)
                    ):
                        raise InvalidParameter(
                            f"{where}the frames are not equally apart in time: "
                            f"{step:.6g} ps before frame {t}"
                            + ("" if self.dt is None else f", {self.dt:.6g} ps before")
                        )
                before = time
            values = []
            for column in self.columns:
                if column == "box":
                    box = frame.box
                    values.append(np.vstack([box.matrix, box.origin, box.pbc]))
                    continue
                x = np.asarray(frame[column], dtype=np.float64)
                x = x if match is None else x[match]
                if unwrapping is not None and column == "positions":
                    x = unwrapping(frame, x, match)
                values.append(x)
            self.num_frames += 1
            yield values

    def __same_box(self, frame: System, name: str) -> None:
        if not frame.box.pbc.all():
            raise InvalidParameter(
                f"{name}: wave vectors need a box periodic in every direction"
            )
        matrix = frame.box.matrix
        if self.__matrix is None:
            self.__matrix = matrix
        lengths = np.linalg.norm(self.__matrix, axis=1)
        if (np.abs(matrix - self.__matrix).max(axis=1) > _SAME_BOX * lengths).any():
            raise InvalidParameter(
                f"{name} has another box than the first: the wave vectors need a box "
                "that does not change, as at constant volume"
            )

    def batches(self, k: int) -> Iterator[list[np.ndarray]]:
        """The columns of the frames of run k, some frames at a time as a
        first axis; the time between frames is known at the first batch."""
        held: list[list[np.ndarray]] = []
        for values in self.__frames(k):
            held.append(values)
            if self.num_frames == 1:
                room = _BATCH_BYTES // sum(v.nbytes for v in values)
                self.__size = max(2, min(_BATCH_FRAMES, room))
            if len(held) >= self.__size:
                self.check()
                yield [np.stack(column) for column in zip(*held)]
                self.report()
                held = []
        if held and self.dt is None:
            raise InvalidParameter(
                "one frame has no time between frames: give two or more"
            )
        if held:
            self.check()
            yield [np.stack(column) for column in zip(*held)]
            self.report()


def _num_lags(resolution: float, dt: float) -> int:
    """The longest lag, in frames, for a resolution in THz."""
    lags = math.ceil(_REACH / (resolution * dt) * (1 - 1e-12))
    if lags < 2:
        raise InvalidParameter(
            f"frames {dt:.6g} ps apart are too far apart for a resolution of "
            f"{resolution:.6g} THz: give a finer one, below {_REACH / (2 * dt):.3g} THz"
        )
    return lags


def _segments(
    batches: Iterable[list[np.ndarray]], lags: int
) -> Iterator[tuple[list[np.ndarray], int]]:
    """The frames in segments of ``lags`` time origins: the values of the
    frames from the first origin on, those a lag after the last one
    included, and the number of origins, less at the end of a run."""
    most = 2 * lags
    buffers: list[np.ndarray] = []
    held = 0
    for batch in batches:
        if not buffers:
            buffers = [np.empty((most, *b.shape[1:]), dtype=b.dtype) for b in batch]
        at = 0
        while at < len(batch[0]):
            take = min(most - held, len(batch[0]) - at)
            for buffer, values in zip(buffers, batch):
                buffer[held : held + take] = values[at : at + take]
            held += take
            at += take
            if held == most:
                yield buffers, lags
                for buffer in buffers:
                    buffer[:lags] = buffer[lags:]
                held = lags
    while held > 0:
        origins = min(lags, held)
        yield [buffer[:held] for buffer in buffers], origins
        for buffer in buffers:
            buffer[: held - origins] = buffer[origins:held].copy()
        held -= origins


def _pairs(frames: int, origins: int, lags: int) -> np.ndarray:
    """(lags + 1,) the pairs of an origin and a frame each lag later."""
    return np.clip(frames - np.arange(lags + 1), 0, origins)


def _transform_size(lags: int) -> int:
    """The length of the transforms: twice the lags and one more, so that the
    lags from 0 to ``lags`` hold no pair wrapped around."""
    return _smooth(2 * lags + 1)


def _in_slices(
    function: Callable[[int, int], Any], count: int, step: int, check: Callable
) -> Iterator[Any]:
    """function(first, last) for slices of ``step`` of ``count``, in order,
    several at once; the slices do not depend on the number of threads."""
    spans = [(k, min(k + step, count)) for k in range(0, count, step)]
    threads = min(get_num_threads(), len(spans))
    if threads <= 1:
        for span in spans:
            check()
            yield function(*span)
        return
    with ThreadPoolExecutor(threads) as pool:
        for k in range(0, len(spans), 2 * threads):  # few results held at once
            check()
            yield from pool.map(
                lambda span: function(*span), spans[k : k + 2 * threads]
            )


def _spectrum(correlation: np.ndarray, dt: float, resolution: float) -> np.ndarray:
    """The spectra (..., L + 1) of correlations (..., L + 1) even in time, two
    sided densities at the frequencies k / (2 L dt), broadened by a Gaussian
    of full width ``resolution`` at half its maximum."""
    lags = correlation.shape[-1] - 1
    t = np.arange(lags + 1) * dt
    taper = np.exp(-((math.pi * resolution * t) ** 2) / (4 * math.log(2)))
    y = correlation * taper
    return dt * np.fft.rfft(np.concatenate([y, y[..., -2:0:-1]], axis=-1)).real


def _frequencies(lags: int, dt: float) -> np.ndarray:
    """(lags + 1,) the frequencies of ``_spectrum`` in THz."""
    return np.arange(lags + 1) / (2 * lags * dt)


class _Blocks:
    """Sums over time origins of correlations (..., lags + 1), of all the runs
    and of blocks for the errors: runs when there are four or more, else
    stretches of time of equal length whose number stays bounded."""

    def __init__(self, tracked: tuple[str, ...], num_runs: int, lags: int):
        self.total: dict[str, np.ndarray] = {}
        self.pairs = np.zeros(lags + 1, dtype=np.int64)
        self.__tracked = tracked
        self.__by_run = num_runs >= _FEWEST_BLOCKS
        self.__blocks: list[tuple[dict[str, np.ndarray], np.ndarray]] = []
        self.__length = 1  # segments of a block
        self.__open: tuple[dict[str, np.ndarray], np.ndarray] | None = None
        self.__held = 0

    def add(self, sums: dict[str, np.ndarray], pairs: np.ndarray, full: bool) -> None:
        """The sums of a segment; full when each origin has every lag."""
        for name, values in sums.items():
            if name in self.total:
                self.total[name] += values
            else:
                self.total[name] = values.copy()
        self.pairs += pairs
        if not (full or self.__by_run):
            return
        if self.__open is None:
            self.__open = ({k: sums[k].copy() for k in self.__tracked}, pairs.copy())
        else:
            for name in self.__tracked:
                self.__open[0][name] += sums[name]
            self.__open[1][:] += pairs
        self.__held += 1
        if not self.__by_run and self.__held == self.__length:
            self.__close()

    def end_run(self) -> None:
        """After the last segment of a run."""
        if self.__by_run:
            self.__close()

    def __close(self) -> None:
        self.__blocks.append(self.__open)
        self.__open, self.__held = None, 0
        if not self.__by_run and len(self.__blocks) == _MOST_BLOCKS:
            merged = []
            for (a, m), (b, n) in zip(self.__blocks[::2], self.__blocks[1::2]):
                for name in a:
                    a[name] += b[name]
                merged.append((a, m + n))
            self.__blocks = merged
            self.__length *= 2

    @property
    def num_blocks(self) -> int:
        return len(self.__blocks)

    def mean(self) -> dict[str, np.ndarray]:
        """The correlations averaged over every origin."""
        return {name: total / self.pairs for name, total in self.total.items()}

    def errors(
        self, estimate: Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]]
    ) -> dict[str, np.ndarray] | None:
        """The standard errors of what ``estimate`` makes of the correlations,
        from its scatter over the blocks weighted by their time; None with
        fewer than four blocks."""
        count = len(self.__blocks)
        if count < _FEWEST_BLOCKS:
            return None
        weights = np.array([pairs[0] for _, pairs in self.__blocks], dtype=np.float64)
        weights /= weights.sum()
        # two passes, as the estimates of all the blocks may not fit in memory
        means: dict[str, np.ndarray] = {}
        squares: dict[str, np.ndarray] = {}
        for weight, (sums, pairs) in zip(weights, self.__blocks):
            made = estimate({name: values / pairs for name, values in sums.items()})
            for name, value in made.items():
                means[name] = means.get(name, 0.0) + weight * value
        for weight, (sums, pairs) in zip(weights, self.__blocks):
            made = estimate({name: values / pairs for name, values in sums.items()})
            for name, value in made.items():
                part = (weight * (value - means[name])) ** 2
                squares[name] = squares.get(name, 0.0) + part
        return {k: np.sqrt(v * count / (count - 1)) for k, v in squares.items()}


def _correlate(
    reader: _Reader,
    resolution: float,
    tracked: tuple[str, ...],
    prepare: Callable[[Iterator[list[np.ndarray]]], Iterable[list[np.ndarray]]],
    sums: Callable[[list[np.ndarray], int, int], dict[str, np.ndarray]],
) -> tuple[_Blocks, int]:
    """The correlations of all the runs of a reader and the longest lag.
    ``prepare`` makes what is correlated of the batches of a run;
    ``sums(arrays, origins, size)`` gives the products of the values at the
    origins and of all the frames of a segment, summed over the origins, at
    the lags of a circle of ``size`` frames; ``tracked`` are those whose
    errors are wanted."""
    blocks: _Blocks | None = None
    lags = size = 0
    for k in range(len(reader.runs)):
        before = reader.num_frames
        batches = prepare(reader.batches(k))
        first = next(batches, None)
        if first is None:
            raise InvalidParameter(f"run {k} has no frames")
        if blocks is None:
            lags = _num_lags(resolution, reader.dt)
            size = _transform_size(lags)
            blocks = _Blocks(tracked, len(reader.runs), lags)
        for arrays, origins in _segments(itertools.chain([first], batches), lags):
            frames = len(arrays[0])
            found = sums(arrays, origins, size)
            blocks.add(
                {name: values[..., : lags + 1] for name, values in found.items()},
                _pairs(frames, origins, lags),
                full=frames == 2 * lags,
            )
        blocks.end_run()
        frames = reader.num_frames - before
        if frames <= lags:
            raise InvalidParameter(
                f"run {k} has {frames} frames, {(frames - 1) * reader.dt:.6g} ps, and "
                f"a resolution of {resolution:.6g} THz takes more than "
                f"{lags * reader.dt:.6g} ps: a longer run or a coarser resolution"
            )
    return blocks, lags
