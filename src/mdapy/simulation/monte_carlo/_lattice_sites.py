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

# A site is three whole numbers along the vectors of a cell: in fcc and bcc those of
# the primitive cell, in hcp a1, a2 (120 degrees apart) and c / 2, so that the third
# number is that of the layer. There the sites of the odd layers lie (a1 + 2 a2) / 3
# beside the whole numbers, and what is around them is what is around those of the
# even layers, inverted: their offsets have the other sign.

# twice the vectors of the cell, in units of the lattice parameter; and the sites of
# the cubic cell
_CELLS = {
    "fcc": (np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]), 4),
    "bcc": (np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]), 2),
}
LATTICES = (*_CELLS, "hcp")
# The fewest and the most shells. In hcp a shell holds the neighbors that are alike by
# symmetry, in the order of their distances in a crystal of ideal c / a, those in the
# plane first: 6 in it and 6 beside it at a, 6 at 1.41 a, 2 at 1.63 a along c, 6 in the
# plane and 12 beside it at 1.73 a
SHELLS = {"fcc": (1, 5), "bcc": (1, 5), "hcp": (2, 6)}
DEFAULT_SHELLS = {"fcc": 3, "bcc": 3, "hcp": 6}
_ASIDE = np.array([1 / 3, 2 / 3, 0.0])  # of the odd layers of hcp
_RATIOS = (1.5, 1.95)  # of c and a


@dataclass(frozen=True)
class Surroundings:
    """The S sites near the Z jumps of a vacancy at the origin.

    offsets: (S, 3) int32 along the vectors of the cell, first the Z neighbors.
    shells: (S,) int32, the shell of each around the vacancy, 0 beyond the last.
    others: (Z, S) int32, the same around the atom that jumps.
    orbits: (Z, S) int32, the number of the pair of the two, in any order, those of
        each kind of jump for themselves.
    pairs: the pair of shells of each orbit.
    kinds: (Z,) int32, in hcp 0 for a jump in the plane, 1 for one out of it, else 0.
    """

    offsets: np.ndarray
    shells: np.ndarray
    others: np.ndarray
    orbits: np.ndarray
    pairs: tuple[tuple[int, int], ...]
    kinds: np.ndarray

    @property
    def jumps(self) -> int:
        return len(self.others)

    def places(self, place: np.ndarray, alternate: bool) -> np.ndarray:
        """(S, 3) int64, the sites near the jumps of a vacancy at this place."""
        sign = -1 if alternate and place[2] % 2 else 1
        return place + sign * self.offsets.astype(np.int64)


def _points(lattice: str, grid: np.ndarray) -> np.ndarray:
    """Whole numbers in which the differences of sites are those of their places."""
    if lattice != "hcp":
        return grid @ _CELLS[lattice][0]
    points = grid * [3, 3, 1]
    points[:, :2] += (grid[:, 2:] % 2) * [1, 2]
    return points


def _keys(lattice: str, x: np.ndarray) -> np.ndarray:
    """Whole numbers that differ for neighbors that are not alike, and grow with the
    distance, x differences of points."""
    if lattice != "hcp":
        return (x**2).sum(-1)
    square = (
        x[..., 0] ** 2 + x[..., 1] ** 2 - x[..., 0] * x[..., 1] + 6 * x[..., 2] ** 2
    )
    return 100 * square + np.abs(x[..., 2])


@lru_cache(maxsize=16)
def surroundings(lattice: str, shells: int) -> Surroundings:
    grid = np.array(list(itertools.product(range(-7, 8), repeat=3)), dtype=np.int32)
    points = _points(lattice, grid)
    keys = _keys(lattice, points)
    radii = np.unique(keys)[1 : shells + 1]

    def shell(x: np.ndarray) -> np.ndarray:
        key = _keys(lattice, x)
        at = np.minimum(np.searchsorted(radii, key), shells - 1)
        return np.where((radii[at] == key) & (key > 0), at + 1, 0).astype(np.int32)

    first = keys == radii[0]
    if lattice == "hcp":
        first |= keys == radii[1]
    near = (shell(points) > 0) | (shell(points[:, None] - points[first]) > 0).any(1)
    near &= keys > 0
    if lattice == "hcp":
        # Where an atom changes, the walk forgets the rates of the sites at these
        # offsets. That reaches every site whose rates depend on it only if the set
        # holds the inverse of each offset within one kind of layer (to the other kind
        # the sign changes, and the offset itself leads back). With 3 to 5 shells six
        # have none: they are added, of no shell and no orbit, and count nothing.
        even = near & (grid[:, 2] % 2 == 0)
        near |= (grid[:, None] == -grid[even]).all(-1).any(1)
    order = np.lexsort((*grid[near].T, keys[near]))  # the neighbors come first
    offsets, points = grid[near][order], points[near][order]
    z = int(first.sum())
    own = shell(points)
    others = shell(points[None] - points[:z, None])
    kinds = own[:z] - 1
    both = np.stack([np.minimum(own, others), np.maximum(own, others)], -1)
    both[np.arange(z), np.arange(z)] = 0  # the atom that jumps
    both = np.concatenate(
        [np.broadcast_to(kinds[:, None, None], (*others.shape, 1)), both], -1
    )
    names = sorted({tuple(map(int, t)) for t in both.reshape(-1, 3) if t[2] > 0})
    orbits = np.full(others.shape, -1, dtype=np.int32)
    for k, name in enumerate(names):
        orbits[(both == name).all(-1)] = k
    return Surroundings(
        offsets, own, others, orbits, tuple((a, b) for _, a, b in names), kinds
    )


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
    alternate: whether the sites of the odd layers are those of hcp.
    """

    cell: np.ndarray
    box: np.ndarray
    places: np.ndarray
    origin: np.ndarray
    alternate: bool = False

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
        x = places + self.origin
        if self.alternate:
            x = x + (places[:, 2:] % 2) * _ASIDE
        return x @ self.cell

    def place(self, number: int) -> np.ndarray:
        """(3,) int64, the place of the site of this number."""
        b = self.box
        return np.array(
            [
                number // (b[1, 1] * b[2, 2]),
                number // b[2, 2] % b[1, 1],
                number % b[2, 2],
            ]
        )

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
    return _first_of(cells)


def _first_of(cells: np.ndarray) -> np.ndarray:
    # steps on whose edge no component of a common direction lies
    keys = np.floor(1000 * cells.reshape(-1, 9) / np.linalg.norm(cells[0, 0]) + 0.317)
    return cells[np.lexsort(keys.T[::-1])[-1]]


def _hexagonal(system: System, nearest: float) -> np.ndarray:
    """a1, a2 and c / 2 of an hcp crystal with c / a near the ideal one or not, from
    what is around one atom. The neighbors in its plane are those with one opposite."""
    found = NeighborList.build(system, 1.2 * nearest)
    offsets, vectors = found.offsets, found.vectors
    best, error = None, np.inf
    whole = np.flatnonzero(np.diff(offsets) == 12)
    for i in whole[np.linspace(0, len(whole) - 1, min(len(whole), 50)).astype(int)]:
        v = vectors[offsets[i] : offsets[i + 1]]
        opposite = np.linalg.norm(v[:, None] + v, axis=2).min(1)
        flat = opposite < 0.3 * nearest
        if flat.sum() != 6:
            continue
        plane, beside = v[flat], v[~flat]
        normal = np.linalg.svd(plane)[2][2]
        up = beside @ normal > 0
        if up.sum() != 3:
            continue
        a1 = plane[0]
        a2 = plane[np.argmin(np.abs(plane @ a1 / (a1 @ a1) + 0.5))]
        if opposite[flat].max() < error:
            error = opposite[flat].max()
            best = np.stack([a1, a2, 0.5 * (beside[up].mean(0) - beside[~up].mean(0))])
    if best is None:
        raise _not_a("hcp", "no atom has the neighbors of one")
    for _ in range(3):  # the mean over all neighbors, as in the cubic crystals
        x = np.rint(vectors @ np.linalg.inv(best) * [3, 3, 1]).astype(int)
        good = np.isin(_keys("hcp", x), (900, 901))
        x = x[good] / [3, 3, 1]
        best = np.linalg.solve(x.T @ x, x.T @ vectors[good])
    a1, a2, half = best
    cells = []  # all that are the same crystal turned or seen in a mirror
    for first, second in ((a1, a2), (a2, a1)):
        for _ in range(6):
            first, second = first + second, -first
            cells += [(first, second, half), (first, second, -half)]
    return _first_of(np.array(cells))


def _hexagonal_sites(system: System) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cell, the box in it and the origin of an hcp crystal."""
    n = len(system)
    matrix = np.asarray(system.box.matrix)
    nearest = (2**0.5 * system.box.volume / (n + 1)) ** (1 / 3)
    cell = _hexagonal(system, nearest)
    box = np.rint(matrix @ np.linalg.inv(cell)).astype(np.int64)
    if round(abs(np.linalg.det(box))) == 0 or (box[:, 2] % 2).any():
        raise _not_a("hcp", "the box holds no whole number of cells")
    cell = np.linalg.inv(box) @ matrix
    gram = cell @ cell.T
    a2 = (gram[0, 0] + gram[1, 1] - gram[0, 1]) / 2.5
    ideal = np.array([[a2, -0.5 * a2, 0], [-0.5 * a2, a2, 0], [0, 0, gram[2, 2]]])
    if np.abs(gram - ideal).max() > 0.15 * a2:
        raise _not_a("hcp", "it is strained by several per cent")
    ratio = 2 * (gram[2, 2] / a2) ** 0.5
    if not _RATIOS[0] <= round(ratio, 6) <= _RATIOS[1]:  # 1.5 itself may round below
        raise _not_a(
            "hcp", f"c / a is {ratio:.3f}, beyond {_RATIOS[0]} to {_RATIOS[1]}"
        )
    x = system["positions"] @ np.linalg.inv(cell)
    # half of the atoms lie at the origin of the plane, half aside
    origin = np.angle(np.exp(2j * np.pi * x).mean(0)) / (2 * np.pi)
    origin -= 0.5 * _ASIDE + [0, 0.5, 0]
    odd = np.rint(x[:, 2] - origin[2]) % 2
    apart = [
        np.abs(
            np.exp(2j * np.pi * (x - origin - layer[:, None] * _ASIDE)[:, :2]) - 1
        ).sum()
        for layer in (odd, 1 - odd)
    ]
    origin[2] += apart[1] < apart[0]
    return cell, box, origin


def _cubic_sites(
    system: System, lattice: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cell, the box in it and the origin of an fcc or bcc crystal."""
    n = len(system)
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
    return cell, box, origin


def sites_of(system: System, lattice: str) -> Sites:
    """The site of every atom; raises InvalidParameter unless the system is one
    crystal of this lattice, periodic in all directions, each atom near a site."""
    n = len(system)
    if not np.all(system.box.pbc):
        raise InvalidParameter("the crystal must be periodic in all three directions")
    if n < 20:
        raise InvalidParameter("the crystal is too small")
    hcp = lattice == "hcp"
    cell, box, origin = (
        _hexagonal_sites(system) if hcp else _cubic_sites(system, lattice)
    )
    x = system["positions"] @ np.linalg.inv(cell)
    aside = np.zeros((n, 3))
    if hcp:
        aside = np.rint(x[:, 2:] - origin[2]) % 2 * _ASIDE
    x = x - aside
    places = np.rint(x - origin).astype(np.int64)
    origin = (x - places).mean(0)
    sites = Sites(cell, triangular(box), places, origin, hcp)
    nearest = np.linalg.norm(cell[0])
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
