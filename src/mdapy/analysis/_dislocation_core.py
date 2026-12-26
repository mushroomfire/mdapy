# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The core of a straight dislocation against the perfect crystal: the
differential displacements of Vitek, and the disregistry of the glide plane."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from mdapy.build._defects import _axis
from mdapy.core._atoms import _matching
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.neighbor import NeighborList

# atoms and pairs closer than this in Å in projection are of one column
_SAME = 0.01


def _burgers_vector(burgers: ArrayLike) -> np.ndarray:
    b = np.asarray(burgers, dtype=float)
    if b.shape != (3,) or not np.linalg.norm(b) > 0:
        raise InvalidParameter("burgers must be a nonzero vector of three numbers")
    return b


def _groups(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The group of each row of values (P, k), rows equal within _SAME being
    one, and the first row of each group."""
    label = np.zeros(len(values), dtype=np.int64)
    for column in values.T:
        order = np.argsort(column, kind="stable")
        steps = np.diff(column[order], prepend=column[order[:1]]) > _SAME
        level = np.empty(len(values), dtype=np.int64)
        level[order] = np.cumsum(steps)
        label = np.unique(label * (len(values) + 1) + level, return_inverse=True)[1]
    first = np.unique(label, return_index=True)[1]
    return label, first


@dataclass(frozen=True)
class DifferentialDisplacementResult(Result):
    """The differential displacements between the columns of atoms along a
    dislocation line.

    Attributes
    ----------
    start, end : numpy.ndarray
        (P, 3) float64 positions in Å, in the reference, of two neighboring
        atoms of each pair of columns.
    displacement : numpy.ndarray
        (P, 3) float64 displacement in Å of the column at end relative to that
        at start, against the reference, less whole Burgers vectors.
    screw : numpy.ndarray
        (P,) float64, its component along the line in Å.
    edge : numpy.ndarray
        (P,) float64, its component in Å along the edge part of the Burgers
        vector; for a pure screw along the first of the two axes across the
        line, y, z, x for x, y, z.
    burgers : numpy.ndarray
        (3,) float64 Burgers vector in Å.
    line : int32
        The Cartesian axis along the line.
    spacing : float64
        The distance in Å between the atoms of a column along the line.
    """

    start: np.ndarray
    end: np.ndarray
    displacement: np.ndarray
    screw: np.ndarray
    edge: np.ndarray
    burgers: np.ndarray
    line: int
    spacing: float


def _one_to_one(reference: System, system: System) -> np.ndarray:
    """(N,) the index in the reference of each atom of a system of as many."""
    index = _matching(reference, system)
    if (np.bincount(index, minlength=len(index)) != 1).any():
        raise InvalidParameter("the system has repeated ids")
    return index


class DifferentialDisplacement:
    """The differential displacements of a dislocation core: how far each
    column of atoms along the line moved relative to its neighbors, against
    the perfect crystal, as Vitek maps them.

    Parameters
    ----------
    reference : System
        The perfect crystal, with the same atoms as the systems to compare:
        matched by the ``id`` column where both have one, else in the same
        order.
    burgers : array_like
        (3,) float64 Burgers vector in Å; displacements are taken less whole
        multiples of it.
    cutoff : float64
        Atoms of the reference closer than cutoff, in Å, are neighbors.
    line : int32 or str, optional
        The Cartesian axis along the dislocation line, 0, 1, 2 or x, y, z.
        Default z.
    """

    def __init__(
        self,
        reference: System,
        burgers: ArrayLike,
        cutoff: float,
        *,
        line: int | str = 2,
    ):
        self.reference = reference
        self.burgers = _burgers_vector(burgers)
        if not cutoff > 0:
            raise InvalidParameter(f"cutoff must be positive, not {cutoff!r}")
        self.cutoff = float(cutoff)
        self.line = _axis(line)

    def __folded(self, vectors: np.ndarray) -> np.ndarray:
        b = self.burgers
        return vectors - np.round(vectors @ b / (b @ b))[:, None] * b

    def __spacing(self) -> float:
        """The smallest distance along the line between two atoms of a column."""
        k = self.line
        places = np.asarray(self.reference["positions"])
        group, _ = _groups(np.delete(places, k, axis=1))
        order = np.lexsort((places[:, k], group))
        steps = np.diff(places[order, k])[np.diff(group[order]) == 0]
        period = float(np.linalg.norm(self.reference.box.matrix[k]))
        return min(period, float(steps.min())) if len(steps) else period

    def compute(self, system: System) -> DifferentialDisplacementResult:
        """The differential displacements of a configuration.

        Parameters
        ----------
        system : System
            The atoms of the reference around a dislocation.

        Returns
        -------
        DifferentialDisplacementResult
            One displacement for each pair of neighboring columns, the mean of
            the pairs of atoms at the same place in projection.
        """
        reference, box = self.reference, system.box
        if len(system) != len(reference):
            raise InvalidParameter(
                f"the system has {len(system)} atoms, the reference {len(reference)}"
            )
        back = _one_to_one(reference, system)
        order = np.empty(len(system), dtype=np.int64)
        order[back] = np.arange(len(system))
        pairs = NeighborList.build(reference, self.cutoff)
        i, j, before = pairs.i, pairs.j, pairs.vectors
        k = self.line
        first, second = (k + 1) % 3, (k + 2) % 3
        # one of the two directions of each pair, none within a column
        a, b = before[:, first], before[:, second]
        keep = (a > _SAME) | ((np.abs(a) <= _SAME) & (b > _SAME))
        i, j, before = i[keep], j[keep], before[keep]
        if len(i) == 0:
            raise InvalidParameter("no two columns of atoms are closer than cutoff")
        positions = np.asarray(system["positions"])
        moved = positions[order[j]] - positions[order[i]]
        moved = moved + pairs.shifts[keep] @ box.matrix - before
        # atoms wrapped back into the box since
        moved -= np.where(box.pbc, np.round(moved @ box.inverse), 0.0) @ box.matrix
        moved = self.__folded(moved)
        start = np.asarray(reference["positions"])[i]
        place = [start[:, first], start[:, second], before[:, first], before[:, second]]
        group, one = _groups(np.stack(place, axis=1))
        # the mean of each group, near half a Burgers vector on one side of it
        near = moved[one][group] + self.__folded(moved - moved[one][group])
        count = np.bincount(group)
        mean = np.stack(
            [np.bincount(group, weights=near[:, c]) / count for c in range(3)], axis=1
        )
        mean = self.__folded(mean)
        edge = self.burgers.copy()
        edge[k] = 0.0
        if np.linalg.norm(edge) > 1e-9 * np.linalg.norm(self.burgers):
            across = edge / np.linalg.norm(edge)
        else:
            across = np.eye(3)[first]
        return DifferentialDisplacementResult(
            start=start[one],
            end=start[one] + before[one],
            displacement=mean,
            screw=mean[:, k].copy(),
            edge=mean @ across,
            burgers=self.burgers.copy(),
            line=k,
            spacing=self.__spacing(),
        )

    def __repr__(self) -> str:
        return (
            f"DifferentialDisplacement(burgers={self.burgers.tolist()}, "
            f"cutoff={self.cutoff!r}, line={self.line})"
        )


@dataclass(frozen=True)
class DisregistryResult(Result):
    """The disregistry across the glide plane of a dislocation.

    Attributes
    ----------
    x : numpy.ndarray
        (M,) float64 position in Å in the glide plane across the line, along the
        normal of the plane times the line.
    disregistry : numpy.ndarray
        (M, 3) float64 displacement in Å of the plane of atoms above relative to
        that below, from about 0 to about the Burgers vector.
    burgers : numpy.ndarray
        (3,) float64 Burgers vector in Å.
    width : float64
        The distance in Å between the places where a quarter and three
        quarters of the Burgers vector are reached: twice the half-width of a
        compact core, the distance between the partials of a split one.
    """

    x: np.ndarray
    disregistry: np.ndarray
    burgers: np.ndarray
    width: float


def _width(x: np.ndarray, disregistry: np.ndarray, burgers: np.ndarray) -> float:
    """The distance between the quarter and the three quarters of burgers; what
    a crystal of finite size leaves out of the tails is shared by both."""
    part = disregistry @ burgers / (burgers @ burgers)
    part = part + (1 - part[0] - part[-1]) / 2
    ends = []
    for level in (0.25, 0.75):
        above = part >= level
        crossed = np.flatnonzero(~above[:-1] & above[1:])
        k = crossed[0] if level < 0.5 else crossed[-1]
        ends.append(
            x[k] + (level - part[k]) / (part[k + 1] - part[k]) * (x[k + 1] - x[k])
        )
    return float(ends[1] - ends[0])


def disregistry(
    system: System,
    reference: System,
    burgers: ArrayLike,
    *,
    line: int | str = 2,
    normal: int | str = 1,
    height: float | None = None,
) -> DisregistryResult:
    """The disregistry across the glide plane of a straight dislocation: how
    far the plane of atoms above it moved relative to that below.

    Parameters
    ----------
    system : System
        The atoms of the reference around one dislocation, not wrapped back
        into the box.
    reference : System
        The perfect crystal, with the same atoms: matched by the ``id`` column
        where both have one, else in the same order.
    burgers : array_like
        (3,) float64 Burgers vector in Å, that of the dislocation analysis along
        +line.
    line : int32 or str, optional
        The Cartesian axis along the dislocation line, 0, 1, 2 or x, y, z.
        Default z.
    normal : int32 or str, optional
        The Cartesian axis normal to the glide plane. Default y.
    height : float64, optional
        A position in Å along normal in the reference: the planes of atoms
        nearest above and below it are taken. Default the middle of the box.

    Returns
    -------
    DisregistryResult
        The disregistry across the line, and the width of the core.

    Raises
    ------
    InvalidParameter
        For repeated ids, no plane of atoms on one side of height, atoms wrapped into the
        box, or planes between which the disregistry does not grow by about one
        Burgers vector: no dislocation, or two of opposite signs.
    """
    b = _burgers_vector(burgers)
    t, n = _axis(line), _axis(normal)
    if t == n:
        raise InvalidParameter("normal must differ from line")
    across = np.cross(np.eye(3)[n], np.eye(3)[t])
    if len(system) != len(reference):
        raise InvalidParameter(
            f"the system has {len(system)} atoms, the reference {len(reference)}"
        )
    index = _one_to_one(reference, system)
    start = np.asarray(reference["positions"])[index]
    moved = np.asarray(system["positions"]) - start
    levels = start[:, n]
    box = reference.box
    if height is None:
        height = box.origin[n] + box.matrix[:, n].sum() / 2
    sides = []
    for side in (levels[levels > height], levels[levels <= height]):
        if len(side) == 0:
            raise InvalidParameter("no plane of atoms on one side of height")
        plane = side.min() if side.min() > height else side.max()
        on = np.abs(levels - plane) < _SAME
        x = start[on] @ across
        group, one = _groups(x[:, None])
        count = np.bincount(group)
        mean = np.stack(
            [np.bincount(group, weights=moved[on, c]) / count for c in range(3)], axis=1
        )
        order = np.argsort(x[one])
        sides.append((x[one][order], mean[order]))
    (x1, above), (x2, below) = sides
    x = np.union1d(x1, x2)
    x = x[np.diff(x, prepend=-np.inf) > _SAME]
    x = x[(x >= max(x1[0], x2[0]) - _SAME) & (x <= min(x1[-1], x2[-1]) + _SAME)]
    if len(x) < 2:
        raise InvalidParameter("the planes at height have fewer than two rows of atoms")
    delta = np.stack(
        [
            np.interp(x, x1, above[:, c]) - np.interp(x, x2, below[:, c])
            for c in range(3)
        ],
        axis=1,
    )
    step = (delta[-1] - delta[0]) @ b / (b @ b)
    if not 0.5 < step < 1.5:
        raise InvalidParameter(
            f"the disregistry grows by {step:.2f} of the Burgers vector across the "
            "crystal, not by 1: no dislocation of it lies between the planes at "
            "height, one of the opposite sign lies there too, as in a dipole or "
            "quadrupole, or the atoms of system are wrapped into the box"
        )
    # neighbors of one plane move apart by half a Burgers vector at most, atoms
    # put back into the box by a period of the line
    for _, mean in sides:
        jumps = np.linalg.norm(np.diff(mean, axis=0), axis=1)
        if (jumps > 0.75 * np.linalg.norm(b)).any():
            raise InvalidParameter(
                "neighboring rows of a plane moved apart by most of a Burgers "
                "vector: the atoms of system are wrapped into the box"
            )
    delta = delta - np.round(delta[0] @ b / (b @ b)) * b
    return DisregistryResult(
        x=x, disregistry=delta, burgers=b.copy(), width=_width(x, delta, b)
    )
