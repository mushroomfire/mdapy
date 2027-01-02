# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The lattice of a vacancy: the sites near a jump, and the site of every atom
of a system, in any orientation and any periodic box."""

import itertools
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.neighbor import NeighborList

# twice the vectors of the cell, in units of the lattice parameter; and the sites of
# the cubic cell
_CELLS = {
    "fcc": (np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]), 4),
    "bcc": (np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]), 2),
}
_SHELLS = 5  # at most


@dataclass(frozen=True)
class Surroundings:
    """The S sites near the Z jumps of a vacancy at the origin.

    offsets: (S, 3) int32 along the vectors of the cell, first the Z neighbors.
    shells: (S,) int32, the shell of each around the vacancy, 0 beyond the last.
    others: (Z, S) int32, the same around the atom that jumps.
    orbits: (Z, S) int32, the number of the pair of the two, in any order.
    """

    offsets: np.ndarray
    shells: np.ndarray
    others: np.ndarray
    orbits: np.ndarray
    pairs: tuple[tuple[int, int], ...]

    @property
    def jumps(self) -> int:
        return len(self.others)


@lru_cache(maxsize=16)
def surroundings(lattice: str, shells: int) -> Surroundings:
    cell = _CELLS[lattice][0]
    grid = np.array(list(itertools.product(range(-7, 8), repeat=3)), dtype=np.int32)
    squares = ((grid @ cell) ** 2).sum(1)  # of the distances, whole numbers
    radii = np.unique(squares)[1 : shells + 1]

    def shell(offsets: np.ndarray) -> np.ndarray:
        d2 = ((offsets @ cell) ** 2).sum(-1)
        at = np.minimum(np.searchsorted(radii, d2), shells - 1)
        return np.where((radii[at] == d2) & (d2 > 0), at + 1, 0).astype(np.int32)

    first = grid[squares == radii[0]]
    near = (shell(grid) > 0) | (shell(grid[:, None] - first) > 0).any(1)
    near &= squares > 0
    order = np.lexsort((*grid[near].T, squares[near]))  # the neighbors come first
    offsets = grid[near][order]
    own = shell(offsets)
    others = shell(offsets[None] - offsets[: len(first), None])
    both = np.stack([np.minimum(own, others), np.maximum(own, others)], -1)
    both[np.arange(len(first)), np.arange(len(first))] = 0  # the atom that jumps
    names = sorted({(int(a), int(b)) for a, b in both.reshape(-1, 2) if b > 0})
    orbits = np.full(others.shape, -1, dtype=np.int32)
    for k, pair in enumerate(names):
        orbits[(both == pair).all(-1)] = k
    return Surroundings(offsets, own, others, orbits, tuple(names))


def triangular(box: np.ndarray) -> np.ndarray:
    """(3, 3) int64, the same box of whole numbers with vectors that form an upper
    triangle with a positive diagonal."""
    rows = [[int(v) for v in row] for row in box]
    for c in range(3):
        for k in range(c + 1, 3):
            while rows[k][c]:  # Euclid
                n = rows[c][c] // rows[k][c]
                rows[c] = [a - n * b for a, b in zip(rows[c], rows[k])]
                rows[c], rows[k] = rows[k], rows[c]
        if rows[c][c] < 0:
            rows[c] = [-v for v in rows[c]]
        for k in range(c):
            n = rows[k][c] // rows[c][c]
            rows[k] = [a - n * b for a, b in zip(rows[k], rows[c])]
    return np.array(rows, dtype=np.int64)


@dataclass(frozen=True)
class Sites:
    """The atoms of a system on the sites of a lattice.

    cell: (3, 3) float64, the vectors of the cell in Å.
    box: (3, 3) int64, triangular.
    places: (N, 3) int64, the site of each atom along the vectors, not wrapped.
    origin: (3,) float64, the place of the site (0, 0, 0) along them.
    """

    cell: np.ndarray
    box: np.ndarray
    places: np.ndarray
    origin: np.ndarray

    @property
    def count(self) -> int:
        return int(np.prod(np.diag(self.box)))

    def index(self, places: np.ndarray) -> np.ndarray:
        """(N,) int64, the number of the site of each place in the box."""
        x = np.array(places, dtype=np.int64)
        for c in range(3):
            x -= (x[:, c] // self.box[c, c])[:, None] * self.box[c]
        return (x[:, 0] * self.box[1, 1] + x[:, 1]) * self.box[2, 2] + x[:, 2]

    def positions(self, places: np.ndarray) -> np.ndarray:
        return (places + self.origin) @ self.cell

    def vacancy(self) -> int:
        """The number of the one site without an atom."""
        taken = np.zeros(self.count, dtype=bool)
        taken[self.index(self.places)] = True
        empty = np.flatnonzero(~taken)
        if len(empty) != 1:
            raise InvalidParameter(
                f"the crystal has {self.count} sites and {len(self.places)} atoms: "
                "exactly one site must be vacant, as add_vacancies(crystal, 1) gives it"
            )
        return int(empty[0])


def _not_a(lattice: str, why: str) -> InvalidParameter:
    return InvalidParameter(f"the atoms are not a whole {lattice} crystal: {why}")


def _first_cell(lattice: str, system: System, length: float) -> np.ndarray:
    """Three vectors between neighbors of one atom that are nearly those of a cell."""
    cell = 0.5 * _CELLS[lattice][0]
    ideal = cell @ cell.T * length**2
    nearest = np.sqrt(ideal[0, 0])
    found = NeighborList.build(system, 0.5 * (nearest + length))
    offsets, vectors = found.offsets, found.vectors
    best, error = None, np.inf
    for i in np.linspace(0, len(system) - 1, min(len(system), 50)).astype(int):
        v = vectors[offsets[i] : offsets[i + 1]]
        if not 3 <= len(v) <= 20:
            continue
        gram = v @ v.T
        off = np.abs(np.diag(gram) - ideal[0, 0])
        pair = np.abs(gram - ideal[0, 1])
        worst = np.maximum(
            np.maximum(
                np.maximum(off[:, None, None], off[None, :, None]), off[None, None]
            ),
            np.maximum(np.maximum(pair[:, :, None], pair[:, None]), pair[None]),
        )
        k = np.unravel_index(np.argmin(worst), worst.shape)
        if worst[k] < error:
            best, error = v[list(k)], worst[k]
    if best is None or error > 0.25 * ideal[0, 0]:
        raise _not_a(lattice, "no atom has the neighbors of one")
    return best


@lru_cache(maxsize=2)
def _turned(lattice: str) -> np.ndarray:
    """(48, 3, 3) whole numbers, every cell of the lattice in the vectors of one."""
    near = surroundings(lattice, 1).offsets.astype(int)
    shape = _CELLS[lattice][0]
    whole = np.array(list(itertools.permutations(near, 3)))
    x = whole @ shape
    return whole[(x @ x.transpose(0, 2, 1) == shape @ shape.T).all((1, 2))]


def _canonical(lattice: str, cell: np.ndarray) -> np.ndarray:
    """Of the cells of the same lattice turned into each other, always the same one."""
    cells = _turned(lattice) @ cell
    # steps on whose edge no component of a common direction lies
    keys = np.floor(1000 * cells.reshape(-1, 9) / np.linalg.norm(cell[0]) + 0.317)
    return cells[np.lexsort(keys.T[::-1])[-1]]


def sites_of(system: System, lattice: str) -> Sites:
    """The site of every atom; raises InvalidParameter unless the system is one
    crystal of this lattice, periodic in all directions, each atom near a site."""
    n = len(system)
    if not np.all(system.box.pbc):
        raise InvalidParameter("the crystal must be periodic in all three directions")
    if n < 20:
        raise InvalidParameter("the crystal is too small")
    matrix = np.asarray(system.box.matrix)
    length = (_CELLS[lattice][1] * system.box.volume / (n + 1)) ** (1 / 3)
    cell = _first_cell(lattice, system, length)
    nearest = np.linalg.norm(cell[0])
    vectors = NeighborList.build(system, 1.12 * nearest).vectors
    shape = _CELLS[lattice][0].astype(float)
    for _ in range(3):  # the mean over all neighbors, free of what displaces them
        whole = np.rint(vectors @ np.linalg.inv(cell))
        good = ((whole @ shape) ** 2).sum(1) == (shape[0] ** 2).sum()
        near = whole[good]
        cell = np.linalg.solve(near.T @ near, near.T @ vectors[good])
    cell = _canonical(lattice, cell)
    box = np.rint(matrix @ np.linalg.inv(cell)).astype(np.int64)
    if round(abs(np.linalg.det(box))) == 0:
        raise _not_a(lattice, "the box holds no whole number of cells")
    cell = np.linalg.inv(box) @ matrix
    ideal = 0.25 * shape @ shape.T * length**2
    if np.abs(cell @ cell.T - ideal).max() > 0.15 * ideal[0, 0]:  # such as an hcp one
        raise _not_a(lattice, "it is strained by several per cent, or another lattice")
    x = system["positions"] @ np.linalg.inv(cell)
    origin = np.angle(np.exp(2j * np.pi * x).mean(0)) / (2 * np.pi)
    places = np.rint(x - origin).astype(np.int64)
    origin = (x - places).mean(0)
    sites = Sites(cell, triangular(box), places, origin)
    away = np.linalg.norm((x - places - origin) @ cell, axis=1)
    if away.max() > 0.25 * nearest:
        raise _not_a(
            lattice,
            f"atom {int(away.argmax())} is {away.max():.2f} Å from the nearest site, more "
            "than a quarter of the distance of neighbors",
        )
    if len(np.unique(sites.index(places))) < n:
        raise _not_a(lattice, "two atoms are at one site")
    return sites
