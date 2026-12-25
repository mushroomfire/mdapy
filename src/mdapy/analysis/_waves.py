# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The wave vectors of a periodic box, on a path of a crystal, in shells of
their length, or given one by one."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from mdapy.core.system import System
from mdapy.errors import InvalidParameter

# how far, as an index of the box, a wave vector may be from one of the box
_ON_BOX = 1e-6
# how far the vectors of the box may be strained from those of the supercell
_MOST_STRAIN = 0.05
# the most wave vectors looked through for shells
_MOST_WAVES = 2e7


def _reciprocal(matrix: np.ndarray) -> np.ndarray:
    """The reciprocal lattice vectors, rows in 1/Å, 2π included."""
    return 2 * np.pi * np.linalg.inv(matrix).T


def _half(indices: np.ndarray) -> np.ndarray:
    """One of each pair of indices h, -h: the first that is not 0 positive."""
    first = np.argmax(indices != 0, axis=1)
    sign = np.sign(np.take_along_axis(indices, first[:, None], axis=1))
    return indices * np.where(sign < 0, -1, 1)


def _check_box(system: System) -> np.ndarray:
    if not isinstance(system, System):
        raise InvalidParameter(
            f"the wave vectors are those of the box of a System, not of a "
            f"{type(system).__name__}"
        )
    if not system.box.pbc.all():
        raise InvalidParameter("wave vectors need a box periodic in every direction")
    return np.array(system.box.matrix, dtype=np.float64)


def _supercell_of(matrix: np.ndarray, cell: System) -> np.ndarray:
    """(3, 3) the integers whose rows times the vectors of the cell are those
    of the box, but for a strain."""
    own = cell.box.matrix
    found = matrix @ np.linalg.inv(own)
    whole = np.rint(found)
    off = np.linalg.norm((found - whole) @ own, axis=1)
    if (off > _MOST_STRAIN * np.linalg.norm(matrix, axis=1)).any() or abs(
        np.linalg.det(whole)
    ) < 0.5:
        raise InvalidParameter(
            "the box is not a supercell of the cell: its vectors are "
            f"{np.round(found, 3).tolist()} times those of the cell"
        )
    return whole.astype(np.int64)


@dataclass(frozen=True, eq=False, repr=False)
class WaveVectors:
    """Wave vectors that fit a periodic box, in groups whose correlations are
    averaged. Create them with ``path``, ``shells`` or ``points``.

    Attributes
    ----------
    indices : numpy.ndarray
        (W, 3) int64 each wave vector in units of the reciprocal lattice
        vectors of the box, those of a group together.
    group : numpy.ndarray
        (W,) int64 the group of each wave vector, from 0, ascending.
    length : numpy.ndarray
        (Q,) float64 the length of the wave vectors of each group in 1/Å,
        their mean in a shell.
    matrix : numpy.ndarray
        (3, 3) float64 the vectors of the box in Å, rows.
    q : numpy.ndarray or None
        (Q, 3) float64 the wave vector of each group in 1/Å, its first one
        with ``symmetry``; None for shells.
    reduced : numpy.ndarray or None
        (Q, 3) float64 the same in units of the reciprocal lattice vectors of
        the cell, as ``Phonons.frequencies`` takes them; None without a cell.
    distances : numpy.ndarray or None
        (Q,) float64 where each lies along the path in 1/Å, as in the
        ``BandStructure`` of the cell; None without a path.
    labels : tuple of (float64, str) or None
        The distance and the name of each special point of the path; None
        without a path.
    """

    indices: np.ndarray
    group: np.ndarray
    length: np.ndarray
    matrix: np.ndarray
    q: np.ndarray | None = None
    reduced: np.ndarray | None = None
    distances: np.ndarray | None = None
    labels: tuple[tuple[float, str], ...] | None = None

    def __post_init__(self):
        for value in vars(self).values():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False

    def __len__(self) -> int:
        return len(self.length)

    @property
    def counts(self) -> np.ndarray:
        """(Q,) int64 the number of wave vectors of each group."""
        return np.bincount(self.group, minlength=len(self)).astype(np.int64)

    def __repr__(self) -> str:
        kind = "a path" if self.distances is not None else "points"
        if self.q is None:
            kind = "shells"
        return f"WaveVectors({len(self)} {kind}, {len(self.indices)} wave vectors)"

    @classmethod
    def path(
        cls,
        system: System,
        cell: System,
        path: str | Sequence[Sequence[tuple[str, ArrayLike]]] = "auto",
        *,
        symmetry: bool = False,
    ) -> "WaveVectors":
        """The wave vectors of the box that lie on a path through the
        Brillouin zone of a crystal.

        Parameters
        ----------
        system : System
            A frame: its box, a supercell of the cell in the same
            orientation, strained by less than 5 %.
        cell : System
            The cell of the crystal, such as its primitive cell.
        path : str or sequence of sequences of (str, array_like), optional
            As ``Phonons.band_structure`` takes it: "auto", the standard path
            of the crystal by its symmetry, from seekpath; "sc", "fcc", "bcc"
            or "hexagonal"; or sections of labeled wave vectors in units of
            the reciprocal lattice vectors of the cell. Default "auto".
        symmetry : bool, optional
            Average over the wave vectors that the symmetry operations of the
            cell, from spglib, relate to each one. Default False.

        Returns
        -------
        WaveVectors
            A group for each wave vector of the path, in its order.

        Raises
        ------
        InvalidParameter
            If the box is not periodic or no supercell of the cell, for an
            unknown path, or if no wave vector of the box lies on it.
        """
        # loaded when used: the properties import the analyses
        from mdapy.properties import _paths
        from mdapy.properties._phonons import _kinds, _without_moments, primitive_cell

        matrix = _check_box(system)
        _check_box(cell)
        supercell = _supercell_of(matrix, cell)
        if isinstance(path, str) and path == "auto":
            sections = _paths.auto_path(cell, _kinds(cell))
        elif isinstance(path, str):
            sections = _paths.standard_path(
                cell.box.matrix, primitive_cell(_without_moments(cell)).box.matrix, path
            )
        else:
            sections = _paths.given_path(path)
        own = _reciprocal(cell.box.matrix)
        # the distances and the labels of the special points
        _, _, labels, _ = _paths.sample(sections, 2, own)
        found: list[np.ndarray] = []
        distances: list[float] = []
        reached = 0.0
        for section in sections:
            for (_, start), (_, end) in zip(section, section[1:]):
                length = float(np.linalg.norm((end - start) @ own))
                for index, t in _on_line(supercell @ start, supercell @ end):
                    at = reached + t * length
                    if not (
                        found
                        and np.array_equal(found[-1], index)
                        and abs(distances[-1] - at) < 1e-9
                    ):
                        found.append(index)
                        distances.append(at)
                reached += length
        if not found:
            raise InvalidParameter("no wave vector of the box lies on the path")
        points = np.array(found, dtype=np.int64)
        if symmetry:
            from mdapy.analysis._symmetry import _rotations

            masses = cell["mass"] if "mass" in cell.table.columns else None
            turns = _rotations(cell, True, supercell, masses=masses)
            # Cartesian rows of the cell, turned, back in units of the box
            back = np.linalg.inv(supercell).T @ own
            stars = np.rint(
                np.einsum("qa,kba,bc->qkc", points @ back, turns, np.linalg.inv(back))
            ).astype(np.int64)
            members = [
                _unique(np.concatenate([p[None], s])) for p, s in zip(points, stars)
            ]
        else:
            members = [p[None] for p in points]
        q = points @ _reciprocal(matrix)
        return cls(
            indices=np.concatenate(members),
            group=np.repeat(np.arange(len(points)), [len(m) for m in members]),
            length=np.linalg.norm(q, axis=1),
            matrix=matrix,
            q=q,
            reduced=points @ np.linalg.inv(supercell).T,
            distances=np.array(distances),
            labels=labels,
        )

    @classmethod
    def shells(
        cls,
        system: System,
        q_max: float,
        bins: int = 50,
        *,
        q_min: float = 0.0,
        most: int | None = 50,
        seed: int = 1,
    ) -> "WaveVectors":
        """The wave vectors of the box in bins of their length, for liquids,
        glasses and powders.

        Parameters
        ----------
        system : System
            A frame: its box.
        q_max : float64
            The largest length in 1/Å.
        bins : int32, optional
            Number of bins of equal width from q_min to q_max. Default 50.
        q_min : float64, optional
            The smallest length in 1/Å; zero itself is left out. Default 0.
        most : int32 or None, optional
            At most this many wave vectors in a bin, drawn at random; None,
            all. Default 50.
        seed : int32, optional
            Seed of the drawing. Default 1.

        Returns
        -------
        WaveVectors
            A group for each bin that holds wave vectors, one of each pair
            q, -q.

        Raises
        ------
        InvalidParameter
            If the box is not periodic, the range or the numbers are not
            valid, no wave vector is in the range, or there are too many.
        """
        matrix = _check_box(system)
        if not 0 <= q_min < q_max < np.inf:
            raise InvalidParameter(
                f"q_max must be above q_min, not {q_min!r} to {q_max!r}"
            )
        if bins < 1 or (most is not None and most < 1):
            raise InvalidParameter("bins and most must be at least 1")
        reciprocal = _reciprocal(matrix)
        reach = np.floor(q_max * np.linalg.norm(matrix, axis=1) / (2 * np.pi)).astype(
            np.int64
        )
        if np.prod(2.0 * reach + 1) > _MOST_WAVES:
            raise InvalidParameter("q_max gives too many wave vectors in this box")
        grid = np.stack(
            np.meshgrid(*[np.arange(-m, m + 1) for m in reach], indexing="ij"), axis=-1
        ).reshape(-1, 3)
        grid = grid[len(grid) // 2 + 1 :]  # one of each pair, without zero
        length = np.linalg.norm(grid @ reciprocal, axis=1)
        inside = (length >= q_min) & (length <= q_max)
        grid, length = grid[inside], length[inside]
        if len(grid) == 0:
            raise InvalidParameter(
                f"no wave vector of the box is {q_min:.4g} to {q_max:.4g} 1/Å long"
            )
        width = (q_max - q_min) / int(bins)
        bin_of = np.minimum(((length - q_min) / width).astype(np.int64), int(bins) - 1)
        rng = np.random.default_rng(int(seed))
        chosen = []
        for k in np.unique(bin_of):
            members = np.flatnonzero(bin_of == k)
            if most is not None and len(members) > most:
                members = np.sort(rng.choice(members, int(most), replace=False))
            chosen.append(members)
        kept = np.concatenate(chosen)
        return cls(
            indices=grid[kept],
            group=np.repeat(np.arange(len(chosen)), [len(c) for c in chosen]),
            length=np.array([length[c].mean() for c in chosen]),
            matrix=matrix,
        )

    @classmethod
    def points(
        cls, system: System, q: ArrayLike, *, cell: System | None = None
    ) -> "WaveVectors":
        """Given wave vectors, each a group of its own.

        Parameters
        ----------
        system : System
            A frame: its box.
        q : array_like of float64
            (3,) or (Q, 3) wave vectors in 1/Å, or with cell in units of its
            reciprocal lattice vectors.
        cell : System, optional
            A cell of which the box is a supercell, as in ``path``.

        Returns
        -------
        WaveVectors
            The wave vectors, in their order.

        Raises
        ------
        InvalidParameter
            If the box is not periodic or no supercell of the cell, or a wave
            vector does not fit it.
        """
        matrix = _check_box(system)
        given = np.atleast_2d(np.asarray(q, dtype=np.float64))
        if (
            given.ndim != 2
            or given.shape[1] != 3
            or len(given) == 0
            or not np.isfinite(given).all()
        ):
            raise InvalidParameter("q must be (3,) or (Q, 3) finite wave vectors")
        if cell is None:
            to_box = matrix.T / (2 * np.pi)
        else:
            _check_box(cell)
            to_box = _supercell_of(matrix, cell).T.astype(np.float64)
        found = given @ to_box
        whole = np.rint(found)
        # wave vectors in 1/Å may be written with few digits
        off = np.abs(found - whole).max(axis=1) > (1e-3 if cell is None else _ON_BOX)
        if off.any():
            k = int(np.flatnonzero(off)[0])
            near = whole[k] @ np.linalg.inv(to_box)
            raise InvalidParameter(
                f"the wave vector {given[k].tolist()} does not fit the box; the "
                f"nearest that does is {np.round(near, 6).tolist()}"
            )
        points = whole.astype(np.int64)
        cartesian = points @ _reciprocal(matrix)
        return cls(
            indices=points,
            group=np.arange(len(points)),
            length=np.linalg.norm(cartesian, axis=1),
            matrix=matrix,
            q=cartesian,
            reduced=None if cell is None else points @ np.linalg.inv(to_box),
        )


def _on_line(start: np.ndarray, end: np.ndarray) -> list[tuple[np.ndarray, float]]:
    """The whole points on the line from start to end, in its order, and
    where each lies on it, from 0 to 1."""
    step = end - start
    axis = int(np.argmax(np.abs(step)))
    if abs(step[axis]) < _ON_BOX:
        whole = np.rint(start)
        on = np.abs(start - whole).max() < _ON_BOX
        return [(whole.astype(np.int64), 0.0)] if on else []
    low, high = sorted((start[axis], end[axis]))
    counts = np.arange(np.ceil(low - _ON_BOX), np.floor(high + _ON_BOX) + 1)
    found: list[tuple[np.ndarray, Any]] = []
    for count in counts if step[axis] > 0 else counts[::-1]:
        t = (count - start[axis]) / step[axis]
        point = start + t * step
        whole = np.rint(point)
        if np.abs(point - whole).max() < _ON_BOX:
            found.append((whole.astype(np.int64), float(min(max(t, 0.0), 1.0))))
    return found


def _unique(indices: np.ndarray) -> np.ndarray:
    """The different wave vectors but for their sign, the first one first."""
    half = _half(indices)
    _, first = np.unique(half, axis=0, return_index=True)
    return indices[np.sort(first)]
