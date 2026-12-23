# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The vibration of each atom about its mean position."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np

from mdapy.analysis._bonds import _weights
from mdapy.analysis._dynamics import _follow
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter


@dataclass(frozen=True)
class AtomicVibrationsResult(Result):
    """The vibration of each atom, the atoms in the order of the first frame.

    Attributes
    ----------
    amplitude : numpy.ndarray
        (N,) float64 mean square displacement of each atom from its mean
        position in Å², along the three axes together.
    tensor : numpy.ndarray
        (N, 3, 3) float64 mean products of the displacements of each atom along
        each pair of axes, in Å².
    mean_positions : numpy.ndarray
        (N, 3) float64 mean position of each atom in Å.
    num_frames : int32
        The number of frames.
    """

    amplitude: np.ndarray
    tensor: np.ndarray
    mean_positions: np.ndarray
    num_frames: int

    def columns(self) -> dict[str, np.ndarray]:
        return {"vibration": self.amplitude}


class AtomicVibrations:
    """The mean square displacement of each atom from its mean position over
    the frames of a trajectory, in a box of fixed shape and size.

    Parameters
    ----------
    unwrap : bool, optional
        Follow the atoms through the periodic boundaries (True, default), or
        take the positions as they are, already unwrapped (False).
    """

    def __init__(self, *, unwrap: bool = True):
        self.unwrap = bool(unwrap)

    def compute(self, frames: Iterable[System]) -> AtomicVibrationsResult:
        """The vibrations over frames, which are read once.

        Parameters
        ----------
        frames : iterable of System
            Two or more frames in one box, with the same atoms in each: matched
            by the ``id`` column where the first frame has one, else in the
            same order. With ``unwrap`` and without an ``image`` column, atoms
            must move less than half the box between frames.

        Returns
        -------
        AtomicVibrationsResult
            The vibration of each atom. The motion of the center of mass is
            taken off each frame.
        """
        first: list[System] = []

        def checked() -> Iterator[System]:
            for t, frame in enumerate(frames):
                if t == 0:
                    first.append(frame)
                elif not np.allclose(
                    frame.box.matrix, first[0].box.matrix, rtol=1e-6, atol=1e-6
                ):
                    raise InvalidParameter(
                        f"the box of frame {t} is not that of frame 0: vibrations "
                        "need a run in a fixed box, such as nvt"
                    )
                yield frame

        start = total = products = share = None
        count = 0
        for x in _follow(checked(), self.unwrap):
            if start is None:
                if len(x) == 0:
                    raise InvalidParameter("the frames have no atoms")
                start = x.copy()
                total, products = np.zeros_like(x), np.zeros((len(x), 3, 3))
                mass = _weights(first[0])
                share = mass / mass.sum()
            # from the first frame, whose center the others are moved to
            u = x - start
            u -= share @ u
            total += u
            products += u[:, :, None] * u[:, None, :]
            count += 1
        if count < 2:
            raise InvalidParameter("vibrations need two frames or more")
        mean = total / count
        tensor = products / count - mean[:, :, None] * mean[:, None, :]
        return AtomicVibrationsResult(
            amplitude=np.trace(tensor, axis1=1, axis2=2),
            tensor=tensor,
            mean_positions=start + mean,
            num_frames=count,
        )

    def __repr__(self) -> str:
        return f"AtomicVibrations(unwrap={self.unwrap})"
