# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Analyses of trajectories: mean squared displacement, Lindemann index
and time averages."""

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from mdapy._core import analysis as _native
from mdapy.core import _conditions
from mdapy.core._atoms import _mask
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import _native_token
from mdapy.errors import InvalidParameter

#: Values of the positions over the frames transformed together by the
#: mean squared displacement, some atoms at a time.
_BLOCK = 1 << 20


class _Matching:
    """The atoms of the frames of a trajectory in the order of its first
    frame: matched by their ids where it has an id column."""

    def __init__(self) -> None:
        self.__count = 0  # frames seen
        self.__n = 0
        self.__order = self.__ids = None

    def __call__(self, frame: System) -> np.ndarray | None:
        """The index in the next frame of each atom of the first one; None
        when they are in the same order."""
        t, n = self.__count, self.__n
        self.__count += 1
        table = frame.table
        if t == 0:
            self.__n = len(frame)
            if "id" in table.columns:
                ids = table["id"].to_numpy()
                self.__order = np.argsort(ids, kind="stable")
                self.__ids = ids[self.__order]
                if (self.__ids[1:] == self.__ids[:-1]).any():
                    raise InvalidParameter("frame 0 has repeated ids")
            return None
        if len(frame) != n:
            raise InvalidParameter(f"frame {t} has {len(frame)} atoms, frame 0 has {n}")
        if self.__ids is None:
            return None
        if "id" not in table.columns:
            raise InvalidParameter(f"frame {t} has no id column, frame 0 has one")
        mine = table["id"].to_numpy()
        order = np.argsort(mine, kind="stable")
        if not np.array_equal(mine[order], self.__ids):
            raise InvalidParameter(f"frame {t} has other ids than frame 0")
        # the atom of this frame with the id of each atom of the first
        match = np.empty(n, dtype=np.int64)
        match[self.__order] = order
        return match


class _Unwrapping:
    """The positions of the frames of a trajectory, given one after the
    other, that follow each atom through the periodic boundaries: by its
    image flags where both frames have an image column, else by the periodic
    image nearest to its previous position."""

    def __init__(self) -> None:
        self.__last = self.__previous = self.__before = None

    def __call__(
        self, frame: System, x: np.ndarray, match: np.ndarray | None
    ) -> np.ndarray:
        """The positions of the next frame: x are its positions in the order
        of the first frame, which match gives, None for the same order."""
        table = frame.table
        now = None
        if "image" in table.columns:
            image = table["image"].to_numpy()
            image = image if match is None else image[match]
            now = x + image @ frame.box.matrix
        if self.__last is None:
            last = x if now is None else now
        elif now is not None and self.__before is not None:
            last = self.__last + (now - self.__before)
        else:
            # the step in the fractional coordinates of this frame, by the
            # nearest image
            step = frame.box.to_fractional(x) - frame.box.to_fractional(self.__previous)
            periodic = frame.box.pbc
            step[:, periodic] -= np.round(step[:, periodic])
            last = self.__last + step @ frame.box.matrix
        self.__last, self.__previous, self.__before = last, x, now
        return last


def _reads_positions(column: str, frame: System) -> bool:
    """Whether a column, a component or an expression is of the positions of
    the atoms, as they are in the frame: not with their image flags."""
    schema = frame.table.schema
    found = _conditions.reference(column, schema)
    if found is not None:
        return found[0] == "positions"
    read = _conditions.expression(column, schema).meta.root_names()
    return "positions" in read and "image" not in read


def _follow(
    frames: Iterable[System], unwrap: bool, column: str = "positions"
) -> Iterator[np.ndarray]:
    """The values of a column in each frame, the atoms in the order of the
    first frame, matched by their ids where it has an id column. With
    unwrap, positions follow each atom from frame to frame, also in a component
    of them or an expression, unless it reads the image flags itself."""
    unwrapping = _Unwrapping() if unwrap else None
    matching = _Matching()
    t = -1
    for t, frame in enumerate(frames):
        match = matching(frame)
        if unwrapping is not None and _reads_positions(column, frame):
            x = frame["positions"]
            x = unwrapping(frame, x if match is None else x[match], match)
            if column == "positions":
                yield x
                continue
            if match is not None:  # in the order of this frame
                x = x[np.argsort(match)]
            frame = frame.with_columns(positions=x)
        try:
            x = np.asarray(frame[column], dtype=np.float64)
        except (TypeError, ValueError):
            raise InvalidParameter(f"{column} is not numbers") from None
        if match is not None:
            x = x[match]
        yield x
    if t < 0:
        raise InvalidParameter("there are no frames")


def _followed(frames: Iterable[System], unwrap: bool) -> np.ndarray:
    """(T, N, 3) positions of the frames, as _follow gives them."""
    return np.stack(list(_follow(frames, unwrap)))


@dataclass(frozen=True)
class DisplacementResult(Result):
    """Mean squared displacement against the lag.

    Attributes
    ----------
    lag : numpy.ndarray
        (T,) int64 lag in frames.
    msd : numpy.ndarray
        (T,) float64 mean squared displacement in Å², averaged over the atoms.
    components : numpy.ndarray
        (T, 3) float64, its x, y and z parts.
    """

    lag: np.ndarray
    msd: np.ndarray
    components: np.ndarray


class MeanSquaredDisplacement:
    """Mean squared displacement of the atoms of a trajectory.

    Parameters
    ----------
    window : bool, optional
        Average over every time origin, by fast Fourier transforms (True,
        default), or measure from the first frame only (False).
    unwrap : bool, optional
        Follow the atoms through the periodic boundaries (True, default), or
        take the positions as they are, already unwrapped (False).
    """

    def __init__(self, *, window: bool = True, unwrap: bool = True):
        self.window = bool(window)
        self.unwrap = bool(unwrap)

    def compute(self, frames: Sequence[System]) -> DisplacementResult:
        """The displacement of a sequence of frames, such as a Trajectory.

        Parameters
        ----------
        frames : sequence of System
            The same atoms in every frame: matched by the ``id`` column where
            the first frame has one, else in the same order. With ``unwrap``
            and without an ``image`` column, atoms must move less than half
            the box between frames.

        Returns
        -------
        DisplacementResult
            The mean squared displacement for each lag.
        """
        steps = list(_follow(frames, self.unwrap))  # (N, 3) in each frame
        count, n = len(steps), len(steps[0])
        if n == 0:
            raise InvalidParameter("the frames have no atoms")
        # some atoms at a time, so that the Fourier transforms stay small
        block = max(1, _BLOCK // count)
        parts = np.zeros((count, 3))
        for first in range(0, n, block):
            r = np.stack([x[first : first + block] for x in steps])  # (T, b, 3)
            if not self.window:
                parts += ((r - r[0]) ** 2).sum(axis=1)
                continue
            # MSD(m) = S1(m) - 2 S2(m) per atom and direction, with S2 the
            # autocorrelation of the positions from their Fourier transform
            size = 2 * count
            spectrum = np.fft.rfft(r, n=size, axis=0)
            auto = np.fft.irfft(spectrum * np.conj(spectrum), n=size, axis=0)[:count]
            s2 = auto / (count - np.arange(count))[:, None, None]
            square = r * r
            total = 2.0 * square.sum(axis=0)
            s1 = np.empty_like(s2)
            for m in range(count):
                if m > 0:
                    total = total - square[m - 1] - square[count - m]
                s1[m] = total / (count - m)
            parts += (s1 - 2.0 * s2).sum(axis=1)
        parts /= n
        return DisplacementResult(
            lag=np.arange(count), msd=parts.sum(axis=1), components=parts
        )

    def __repr__(self) -> str:
        return f"MeanSquaredDisplacement(window={self.window}, unwrap={self.unwrap})"


@dataclass(frozen=True)
class LindemannResult(Result):
    """Lindemann index of a trajectory.

    Attributes
    ----------
    index : float64
        The index averaged over every pair of atoms.
    atomic : numpy.ndarray
        (N,) float64, the index of each atom, averaged over its pairs, the atoms in
        the order of the first frame. The index of a pair divides by its mean
        distance: it is NaN for two atoms at one position in every frame.
    running : numpy.ndarray
        (T,) float64, the index of the frames up to each one.
    """

    index: float
    atomic: np.ndarray
    running: np.ndarray

    def columns(self) -> dict[str, np.ndarray]:
        return {"lindemann": self.atomic}


class LindemannIndex:
    """Lindemann index: the fluctuation of the distances between atoms
    relative to their mean, which rises sharply at melting.

    Parameters
    ----------
    unwrap : bool, optional
        Follow the atoms through the periodic boundaries (True, default), or
        take the positions as they are, already unwrapped (False).
    """

    def __init__(self, *, unwrap: bool = True):
        self.unwrap = bool(unwrap)

    def compute(
        self, frames: Sequence[System], *, progress: Any = None, cancel: Any = None
    ) -> LindemannResult:
        """The index of a sequence of frames.

        Parameters
        ----------
        frames : sequence of System
            The same atoms in every frame: matched by the ``id`` column where
            the first frame has one, else in the same order. With ``unwrap``
            and without an ``image`` column, atoms must move less than half
            the box between frames.
            Time grows as the square of the number of atoms.

        Returns
        -------
        LindemannResult
            The index over every pair, of each atom and of each prefix of the
            frames.
        """
        r = _followed(frames, self.unwrap)
        if r.shape[1] < 2:
            raise InvalidParameter("the Lindemann index needs two atoms or more")
        atomic, running = _native.lindemann(
            np.ascontiguousarray(r.transpose(1, 0, 2)), progress, _native_token(cancel)
        )
        return LindemannResult(index=float(running[-1]), atomic=atomic, running=running)

    def __repr__(self) -> str:
        return f"LindemannIndex(unwrap={self.unwrap})"


def trajectory_lines(
    frames: Iterable[System], *, atoms: Any = None, unwrap: bool = True
) -> np.ndarray:
    """The paths of atoms over the frames of a trajectory, as OVITO's
    generate trajectory lines.

    Parameters
    ----------
    frames : iterable of System
        The same atoms in every frame: matched by the ``id`` column where
        the first frame has one, else in the same order.
    atoms : array_like, optional
        A boolean mask or indices of the atoms of the first frame whose
        paths are wanted. Default all.
    unwrap : bool, optional
        Follow the atoms through the periodic boundaries (True, default), or
        take the positions as they are.

    Returns
    -------
    numpy.ndarray
        (M, T, 3) float64, the positions of each atom in each frame, the atoms in the
        order of the first frame.
    """
    chosen = None
    paths = []
    for positions in _follow(frames, unwrap):
        if chosen is None:
            n = len(positions)
            chosen = np.arange(n) if atoms is None else np.flatnonzero(_mask(atoms, n))
        paths.append(positions[chosen])
    return np.ascontiguousarray(np.stack(paths, axis=1))


@dataclass(frozen=True)
class TimeAverageResult(Result):
    """Time average of a quantity.

    Attributes
    ----------
    value : numpy.ndarray
        The float64 mean over the frames: of each atom in the order of the first
        frame for a column, (3, 3) for the box, of the shape the function
        gives otherwise.
    num_frames : int32
        The number of frames.
    name : str or None
        The column averaged; None for the box or a function.
    """

    value: np.ndarray
    num_frames: int
    name: str | None = None

    def columns(self) -> dict[str, np.ndarray]:
        if self.name is None:
            return {}
        return {f"{self.name.replace('.', '_')}_average": self.value}


class TimeAverage:
    """The mean of a quantity over the frames of a trajectory, as OVITO's
    time averaging modifier.

    Parameters
    ----------
    quantity : str or callable
        A column of numbers of the atoms, such as ``"positions"`` or
        ``"csp"``, a component such as ``"positions.z"`` or an expression over
        the columns; ``"box"`` for the lattice vectors; or a function of a frame
        that gives a number, or an array of the same shape in every frame,
        such as the g(r) of a radial distribution function.
    unwrap : bool, optional
        For positions, their components and the expressions that read them
        without the ``image`` column: follow the atoms through the periodic
        boundaries (True, default), or take the positions as they are.
    """

    def __init__(self, quantity: str | Callable[[System], Any], *, unwrap: bool = True):
        if not (isinstance(quantity, str) or callable(quantity)):
            raise InvalidParameter(
                f"quantity must be a column name, box or a function, not {quantity!r}"
            )
        self.quantity = quantity
        self.unwrap = bool(unwrap)

    def compute(self, frames: Iterable[System]) -> TimeAverageResult:
        """The mean over frames, such as a Trajectory or a slice of one.

        Parameters
        ----------
        frames : iterable of System
            For a column, the same atoms in every frame: matched by the
            ``id`` column where the first frame has one, else in the same
            order. With ``unwrap`` and without an ``image`` column, atoms
            must move less than half the box between frames.

        Returns
        -------
        TimeAverageResult
            The mean and the number of frames.
        """
        quantity = self.quantity
        if quantity == "box":
            values = (frame.box.matrix for frame in frames)
        elif isinstance(quantity, str):
            values = _follow(frames, self.unwrap, quantity)
        else:
            values = (quantity(frame) for frame in frames)
        total, count = None, 0
        for value in values:
            value = np.asarray(value, dtype=np.float64)
            if total is None:
                total = value.copy()
            elif value.shape != total.shape:
                raise InvalidParameter(
                    f"frame {count} gives shape {value.shape}, frame 0 {total.shape}"
                )
            else:
                total += value
            count += 1
        if total is None:
            raise InvalidParameter("there are no frames")
        name = quantity if isinstance(quantity, str) and quantity != "box" else None
        return TimeAverageResult(value=total / count, num_frames=count, name=name)

    def __repr__(self) -> str:
        return f"TimeAverage({self.quantity!r}, unwrap={self.unwrap})"


@dataclass(frozen=True)
class TimeSeriesResult(Result):
    """A quantity in each frame.

    Attributes
    ----------
    frame : numpy.ndarray
        (F,) int64 the place of each frame among those given, from 0.
    values : numpy.ndarray
        (F,) float64, the quantity in each frame; (F, k) for one of k components or
        values.
    timestep : numpy.ndarray or None
        (F,) int64 the timestep of each frame, where every frame has one in
        its information.
    name : str or None
        The column; None for a function.
    """

    frame: np.ndarray
    values: np.ndarray
    timestep: np.ndarray | None
    name: str | None = None


class TimeSeries:
    """A quantity in every frame of a trajectory, as OVITO's time series
    modifier: a column reduced to one number per frame, or any function of
    a frame.

    Parameters
    ----------
    quantity : str or callable
        A column of numbers, a component such as ``"positions.z"`` or an
        expression over the columns, reduced by ``operation`` in each frame;
        or a function of a frame that gives a number, or an array of the
        same shape in every frame. Positions are those in the frame, not
        followed through the periodic boundaries.
    operation : str, optional
        For a column, one of ``OPERATIONS`` of ``reduce``. Default mean.
    """

    def __init__(
        self, quantity: str | Callable[[System], Any], operation: str = "mean"
    ):
        from mdapy.analysis._statistics import OPERATIONS

        if not (isinstance(quantity, str) or callable(quantity)):
            raise InvalidParameter(
                f"quantity must be a column name or a function, not {quantity!r}"
            )
        if operation not in OPERATIONS:
            raise InvalidParameter(
                f"operation must be one of {OPERATIONS}, not {operation!r}"
            )
        self.quantity = quantity
        self.operation = operation

    def compute(self, frames: Iterable[System]) -> TimeSeriesResult:
        """The quantity in each frame, such as of a Trajectory or a slice of
        one.

        Parameters
        ----------
        frames : iterable of System
            The frames, in order.

        Returns
        -------
        TimeSeriesResult
            The values and the timesteps.
        """
        from mdapy.analysis._statistics import reduce

        values, steps = [], []
        for frame in frames:
            if isinstance(self.quantity, str):
                value = reduce(frame, self.quantity, self.operation)
            else:
                value = self.quantity(frame)
            value = np.asarray(value, dtype=np.float64)
            if values and value.shape != values[0].shape:
                raise InvalidParameter(
                    f"frame {len(values)} gives shape {value.shape}, frame 0 "
                    f"{values[0].shape}"
                )
            values.append(value)
            steps.append(frame.info.get("timestep"))
        if not values:
            raise InvalidParameter("there are no frames")
        timestep = (
            None
            if any(step is None for step in steps)
            else np.asarray(steps, dtype=np.int64)
        )
        return TimeSeriesResult(
            frame=np.arange(len(values), dtype=np.int64),
            values=np.stack(values),
            timestep=timestep,
            name=self.quantity if isinstance(self.quantity, str) else None,
        )

    def __repr__(self) -> str:
        return f"TimeSeries({self.quantity!r}, {self.operation!r})"


@dataclass(frozen=True)
class FrameDifferenceResult(Result):
    """A column minus its values in a reference frame.

    Attributes
    ----------
    difference : numpy.ndarray
        (N,) or (N, k) float64, the change of each atom of the system; added by
        ``System.with_columns`` as the column, its dots as underscores,
        followed by ``_change``.
    name : str
        The column.
    """

    difference: np.ndarray
    name: str

    def columns(self) -> dict[str, np.ndarray]:
        return {f"{self.name.replace('.', '_')}_change": self.difference}


class FrameDifference:
    """The change of a column of each atom from a reference frame, as
    OVITO's difference between frames.

    Parameters
    ----------
    column : str
        A column of numbers, a component such as ``"pe.1"`` or an expression
        over the columns. Positions change through the periodic boundaries
        as given: use ``AtomicDisplacement`` for displacements.
    """

    def __init__(self, column: str):
        if not isinstance(column, str):
            raise InvalidParameter(f"column must be a name, not {column!r}")
        self.column = column

    def compute(self, system: System, reference: System) -> FrameDifferenceResult:
        """The change from the reference.

        Parameters
        ----------
        system : System
            The frame.
        reference : System
            The reference frame, such as the first of the trajectory: its
            atoms matched by the ``id`` column where both have one, else in
            the same order.

        Returns
        -------
        FrameDifferenceResult
            The values of the system minus those of the reference.
        """
        from mdapy.core._atoms import _matching

        match = _matching(reference, system)
        try:
            now = np.asarray(system[self.column], dtype=np.float64)
            then = np.asarray(reference[self.column], dtype=np.float64)
        except (TypeError, ValueError):
            raise InvalidParameter(f"{self.column} is not numbers") from None
        return FrameDifferenceResult(difference=now - then[match], name=self.column)

    def __repr__(self) -> str:
        return f"FrameDifference({self.column!r})"
