# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Interfaces of two crystals in a cell that fits both, and twisted layers."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import gcd, isqrt

import numpy as np
import polars as pl
from numpy.typing import ArrayLike

from mdapy.build._grain_boundary import _coprime, _echelon, _shortest
from mdapy.build._polycrystal import _NOT_CARRIED
from mdapy.core.box import Box
from mdapy.core.system import VECTOR, System
from mdapy.errors import InvalidParameter
from mdapy.transform._combine import combine

# positions of a crystal that agree within this, in Å, are one
_SAME = 1e-3
# a crystal whose widest gap between planes is above this, in Å, is a sheet in vacuum
_VACUUM = 5.0


# ----- surfaces -----------------------------------------------------------------


def _indices(name: str, value: Sequence[int], crystal: System, plane: bool):
    """Three coprime integers of a plane or a direction; of four, for a hexagonal cell,
    (hkil) is the plane (hkl) and [hkil] the direction [2h + k, h + 2k, l]."""
    try:
        v = np.array(value, dtype=float)
    except (TypeError, ValueError):
        v = np.zeros(0)
    if v.shape not in ((3,), (4,)) or (v != np.round(v)).any() or not v.any():
        raise InvalidParameter(f"{name} must be three or four integers, not {value!r}")
    if len(v) == 4:
        a, b = crystal.box.matrix[:2]
        if abs(a @ a - b @ b) > 1e-4 * (a @ a) or abs(2 * a @ b + a @ a) > 1e-4 * (
            a @ a
        ):
            raise InvalidParameter(
                f"four indices are for a hexagonal cell, b at 120° to a: {value!r}"
            )
        h, k, i, w = v
        if h + k + i != 0:
            raise InvalidParameter(f"the third index must be -(h + k) in {value!r}")
        v = np.array([h, k, w] if plane else [2 * h + k, h + 2 * k, w])
    return _coprime(v)


class _Surface:
    """A crystal seen with the normal of a plane along z and a direction along x.

    Its lattice planes are stacked by ``step``, ``step[2]`` apart; the rows of ``plane``
    (2, 2) span each, and ``sites`` are the atoms of one lattice point.
    """

    def __init__(self, crystal: System, plane, direction):
        if not isinstance(crystal, System) or len(crystal) == 0:
            raise InvalidParameter("a crystal must be a system with atoms")
        if not crystal.box.pbc.all():
            raise InvalidParameter("a crystal must be periodic in all directions")
        from mdapy.analysis._symmetry import _dataset

        normal = _indices("a surface", plane, crystal, True)
        matrix = crystal.box.matrix
        # the kinds of atoms, by all their columns
        carried = [c for c in crystal.table.columns if c not in _NOT_CARRIED]
        if "element" in crystal.table.columns:
            carried.append("element")
        kinds = np.zeros(len(crystal), dtype=int)
        if carried:
            rows = crystal.table.select(carried).hash_rows().to_numpy()
            kinds = np.unique(rows, return_inverse=True)[1]
        symmetry = _dataset(crystal, _SAME, kinds)
        turns = np.asarray(symmetry.rotations, dtype=int)
        shifts = np.asarray(symmetry.translations, dtype=float)
        pure = shifts[(turns == np.eye(3, dtype=int)).all(axis=(1, 2))]
        # the lattice in integers, scale times shorter than the cell; repeated len(pure)
        # times, a translation is a whole one
        near = _SAME / crystal.box.thickness.min()
        scale = next(
            q
            for q in range(1, len(pure) + 1)
            if q == len(pure) or np.abs(pure * q - np.round(pure * q)).max() < q * near
        )
        generators = np.vstack([np.eye(3), pure]) * scale
        lattice = np.array(_echelon(np.round(generators), 3)[:3], dtype=object)
        # a step to the next lattice plane, and the two shortest vectors in it
        rows = [[row @ normal, *unit] for row, unit in zip(lattice, np.eye(3))]
        rows = np.array(_echelon(rows, 1), dtype=object)[:, 1:] @ lattice
        step = rows[0] if rows[0] @ normal > 0 else -rows[0]
        metric = matrix @ matrix.T
        first, second = _shortest(rows[1], rows[2], metric)
        if direction is None:
            shortest = [
                v
                for w in (first, second, first + second, first - second)
                for v in (w, -w)
                if v @ metric @ v < (1 + 1e-4) * (first @ metric @ first)
            ]
            along = _coprime(max(shortest, key=tuple))
        else:
            along = _indices("a direction", direction, crystal, False)
            if along @ normal != 0:
                raise InvalidParameter(
                    f"the direction {direction!r} is not in the plane {plane!r}"
                )
        self.crystal = crystal
        self.normal = tuple(int(x) for x in normal)
        self.along = tuple(int(x) for x in along)
        x = along.astype(float) @ matrix
        z = np.linalg.inv(matrix) @ normal.astype(float)
        x, z = x / np.linalg.norm(x), z / np.linalg.norm(z)
        turn = np.array([x, np.cross(z, x), z])
        cell = np.array([first, second], dtype=float) / scale
        if np.linalg.det((cell @ matrix @ turn.T)[:, :2]) < 0:
            cell[1] *= -1
        #: the vectors of the plane in fractions of the cell
        self.fractions = cell
        self.plane = (cell @ matrix @ turn.T)[:, :2]
        self.step = step.astype(float) / scale @ matrix @ turn.T
        self.area = float(np.linalg.det(self.plane))
        self.basis = np.unique(symmetry.mapping_to_primitive, return_index=True)[1]
        self.sites = crystal["positions"][self.basis] @ turn.T

        # the operations that keep the normal and move by whole planes along it, as
        # integer matrices on the vectors of the plane
        planes = float(step @ normal) / scale
        up = (turns.transpose(0, 2, 1) @ normal.astype(int) == normal.astype(int)).all(
            1
        )
        moved = shifts @ normal.astype(float) / planes
        up &= np.abs(moved - np.round(moved)) * self.step[2] < 10 * _SAME
        operations = cell @ turns[up].transpose(0, 2, 1) @ np.linalg.pinv(cell)
        self.operations = np.unique(np.round(operations).astype(np.int64), axis=0)

        # the cuts between planes of atoms, in the middle of the gaps, widest first
        spacing = self.step[2]
        heights = np.sort(np.mod(self.sites[:, 2] + _SAME, spacing) - _SAME)
        heights = heights[np.append(True, np.diff(heights) > _SAME)]
        gaps = np.diff(np.append(heights, heights[0] + spacing))
        order = np.argsort(-np.round(gaps / (10 * _SAME)), kind="stable")
        self.cuts, self.gaps = (heights + gaps / 2)[order], gaps[order]

    def block(self, layers: int, matrix: np.ndarray, cut: int):
        """The atoms of some lattice planes above a cut in the cell of an integer matrix,
        their z from the lowest atom, and the atom of the crystal that each is."""
        rows = _echelon(matrix, 2)
        i, j = np.meshgrid(
            np.arange(abs(rows[0][0])), np.arange(abs(rows[1][1])), indexing="ij"
        )
        points = np.zeros((i.size, 3))
        points[:, :2] = np.stack([i.ravel(), j.ravel()], axis=1) @ self.plane
        low = np.ceil((self.cuts[cut] - self.sites[:, 2]) / self.step[2])
        planes = (low + np.arange(layers)[:, None])[..., None] * self.step
        x = (self.sites + planes)[:, :, None] + points
        site = np.broadcast_to(self.basis[:, None], x.shape[:3])
        x, site = x.reshape(-1, 3), site.reshape(-1)
        order = np.argsort(np.round(x[:, 2], 6), kind="stable")
        x[:, 2] -= x[:, 2].min()
        return x[order], site[order]


def _pair(surfaces, directions, substrate: System, film: System):
    for name, value in (("surfaces", surfaces), ("directions", directions)):
        if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 2:
            raise InvalidParameter(f"{name} must be two, not {value!r}")
    return tuple(
        _Surface(*given) for given in zip((substrate, film), surfaces, directions)
    )


# ----- matches ------------------------------------------------------------------


@dataclass(frozen=True, eq=False, repr=False)
class LatticeMatch:
    """A cell in which the surfaces of two crystals fit together; of each pair of values,
    the first is of the substrate and the second of the film.

    Attributes
    ----------
    area : float64
        The area of the cell on the substrate without strain, in Å².
    cells : tuple of 2 int32
        The primitive cells of each surface in it.
    atoms : tuple of 2 int32
        The atoms of one lattice plane of each crystal in it.
    strain : tuple of 3 float64
        The strain xx, yy and xy that fits the film to the substrate, x along the first
        vector of the cell.
    max_strain : float64
        The larger of the absolute values of its two principal strains.
    angle : float64
        The angle in degrees by which the film is turned on the substrate, from the first
        of directions to the second, counterclockwise seen from above the film.
    vectors : tuple of 2 numpy.ndarray
        (2, 3) float64, the two vectors of the cell in units of the cell vectors of each
        crystal.
    surfaces : tuple of 2 tuple of 3 int32
        The plane (hkl) of each crystal.
    directions : tuple of 2 tuple of 3 int32
        The direction [uvw] of each crystal from which the angle counts.
    spacings : tuple of 2 float64
        The distance between the lattice planes of each crystal in Å: the thickness of
        one layer.
    """

    area: float
    cells: tuple[int, int]
    atoms: tuple[int, int]
    strain: tuple[float, float, float]
    max_strain: float
    angle: float
    vectors: tuple[np.ndarray, np.ndarray]
    surfaces: tuple[tuple[int, int, int], tuple[int, int, int]]
    directions: tuple[tuple[int, int, int], tuple[int, int, int]]
    spacings: tuple[float, float]
    _sides: tuple[_Surface, _Surface]
    _integers: tuple[np.ndarray, np.ndarray]

    def __repr__(self) -> str:
        strain = ", ".join(f"{x + 0.0:.4f}" for x in np.round(self.strain, 4))
        return (
            f"LatticeMatch(area={self.area:.2f}, cells={self.cells}, "
            f"atoms={self.atoms}, strain=({strain}), angle={self.angle:.2f})"
        )


def _deformation(sides, m: np.ndarray, n: np.ndarray) -> np.ndarray:
    """(..., 2, 2) E with n film E = m substrate, on row vectors."""
    lower, upper = (side.plane for side in sides)
    return np.linalg.solve(n @ upper, m @ lower)


def _polar(e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """E = U R on row vectors: the strain U, symmetric, and the turn R."""
    angle = np.arctan2(e[0, 1] - e[1, 0], e[0, 0] + e[1, 1])
    c, s = np.cos(angle), np.sin(angle)
    turn = np.array([[c, s], [-s, c]])
    return e @ turn.T, turn


def _power(u: np.ndarray, exponent: float) -> np.ndarray:
    values, vectors = np.linalg.eigh((u + u.T) / 2)
    return (vectors * values**exponent) @ vectors.T


def _largest(e: np.ndarray) -> np.ndarray:
    """(...,) the larger absolute principal strain of (..., 2, 2) deformations."""
    total = np.hypot(e[..., 0, 0] + e[..., 1, 1], e[..., 0, 1] - e[..., 1, 0])
    apart = np.hypot(e[..., 0, 0] - e[..., 1, 1], e[..., 0, 1] + e[..., 1, 0])
    return np.maximum((total + apart) / 2 - 1, 1 - (total - apart) / 2)


def _whole(m: np.ndarray, n: np.ndarray) -> np.ndarray:
    """(K,) whether no smaller cell fits with the same deformation: the greatest common
    divisor of the 2 x 2 minors of the rows of both is 1."""
    rows = np.concatenate([m, n], axis=2)
    minors = [
        rows[:, 0, i] * rows[:, 1, j] - rows[:, 0, j] * rows[:, 1, i]
        for i in range(4)
        for j in range(i)
    ]
    return np.gcd.reduce(minors, axis=0) == 1


def _sublattices(cells: int, operations: np.ndarray) -> Iterator[tuple[int, ...]]:
    """One of each set of the sublattices of up to so many cells that the operations map
    on each other, as the rows (i, j), (0, k)."""
    turns = operations.tolist()
    for count in range(1, cells + 1):
        seen = set()
        for k in (k for k in range(1, count + 1) if count % k == 0):
            i = count // k
            for j in range(k):
                if (i, j) in seen:
                    continue
                for (a, b), (c, d) in turns:
                    # the rows after the operation, and its first row in echelon form
                    x, y = i * a + j * c, i * b + j * d
                    u, v = k * c, k * d
                    while u:
                        t = x // u
                        x, y, u, v = u, v, x - t * u, y - t * v
                    x, y = abs(x), y if x > 0 else -y
                    seen.add((x, y % (count // x)))
                yield i, j, k


def _search(sides, max_strain: float, max_area: float):
    """All matches within the limits, as the (K, 2, 2) integer matrices of both."""
    lower, upper = sides
    cells = int(max_area / lower.area + 1e-6)
    turns = lower.operations
    if (np.linalg.det(upper.operations) > 0).all():  # a mirror needs one of both
        turns = turns[np.linalg.det(turns) > 0]
    metric = lower.plane @ lower.plane.T
    bases = []
    for i, j, k in _sublattices(cells, turns):
        a, b = _shortest(np.array([i, j]), np.array([0, k]), metric)
        if a[0] * b[1] < a[1] * b[0]:
            b = -b
        bases.append((a, b))
    found = [], []
    if not bases:
        return (np.zeros((0, 2, 2), dtype=np.int64),) * 2
    bases = np.array(bases, dtype=np.int64)
    vectors = bases @ lower.plane
    lengths = np.linalg.norm(vectors, axis=2)
    # the vectors of the film by length
    limit = max_strain + 1e-6
    reach = lengths.max() / (1 - limit)
    counts = np.ceil(reach * np.linalg.norm(np.linalg.inv(upper.plane), axis=0))
    steps = np.stack(
        np.meshgrid(*(np.arange(-n, n + 1) for n in counts), indexing="ij"), -1
    )
    steps = steps.reshape(-1, 2).astype(np.int64)
    points = steps @ upper.plane
    size = np.linalg.norm(points, axis=1)
    order = np.argsort(size)
    order = order[size[order] <= reach]
    steps, points, size = steps[order], points[order], size[order]
    first = np.searchsorted(size, lengths / (1 + limit) - 1e-9)
    last = np.searchsorted(size, lengths / (1 - limit) + 1e-9)
    for m, cell, (i, j), (k, o) in zip(bases, vectors, first, last):
        # each match is known by the two vectors of the film that take the place of
        # those of the substrate
        b, c = points[i:k], points[j:o]
        area = cell[0, 0] * cell[1, 1] - cell[0, 1] * cell[1, 0]
        cross = np.outer(b[:, 0], c[:, 1]) - np.outer(b[:, 1], c[:, 0])
        fit = (cross * (1 + limit) ** 2 > area * (1 - 1e-9)) & (
            cross * (1 - limit) ** 2 < area * (1 + 1e-9)
        )
        p, q = np.nonzero(fit)
        n = np.stack([steps[i:k][p], steps[j:o][q]], axis=1)
        n = n[_largest(_deformation(sides, m, n)) <= limit]
        n = n[_whole(np.broadcast_to(m, n.shape), n)]
        found[0].append(np.broadcast_to(m, n.shape))
        found[1].append(n)
    return np.concatenate(found[0]), np.concatenate(found[1])


def _distinct(sides, m: np.ndarray, n: np.ndarray, near: float):
    """One of each set of matches that the symmetry of the crystals makes alike, turned by
    the angle closest to near: its matrices and the angles."""
    if len(m) == 0:
        return m, n, np.zeros(0)
    lower, upper = sides
    pairs = [
        (p, q)
        for p in lower.operations
        for q in upper.operations
        if round(np.linalg.det(p)) == round(np.linalg.det(q))
    ]
    p, q = (np.array(x)[:, None] for x in zip(*pairs))  # (G, 1, 2, 2)
    # a deformation is known by the fractions n^-1 m: in lowest terms
    count = n[:, 0, 0] * n[:, 1, 1] - n[:, 0, 1] * n[:, 1, 0]
    adjoint = np.empty_like(n)
    adjoint[:, 0, 0], adjoint[:, 1, 1] = n[:, 1, 1], n[:, 0, 0]
    adjoint[:, 0, 1], adjoint[:, 1, 0] = -n[:, 0, 1], -n[:, 1, 0]
    whole = adjoint @ m
    divisor = np.gcd(np.gcd.reduce(whole.reshape(-1, 4), axis=1), count)
    whole = whole // divisor[:, None, None]
    back = np.round(np.linalg.inv(q)).astype(np.int64)
    images = (back @ whole @ p).reshape(len(pairs), -1, 4)
    # the smallest of the images names the set
    least = np.ones(images.shape[:2], dtype=bool)
    key = [count // divisor]
    for column in np.moveaxis(images, 2, 0):
        smallest = np.where(least, column, np.iinfo(np.int64).max).min(axis=0)
        least &= column == smallest
        key.append(smallest)
    kept = np.unique(np.array(key), axis=1, return_index=True)[1]
    m, n = m[kept] @ p, n[kept] @ q  # (G, K, 2, 2)
    e = _deformation(sides, m, n)
    angle = np.arctan2(e[..., 0, 1] - e[..., 1, 0], e[..., 0, 0] + e[..., 1, 1])
    off = np.round(180 - np.mod(180 - (np.degrees(angle) - near), 360), 6)
    best = np.argmin(np.abs(off) - 1e-7 * (off > 0), axis=0)
    k = np.arange(len(kept))
    return m[best, k], n[best, k], near + off[best, k] + 0.0


def _match(sides, m: np.ndarray, n: np.ndarray, angle: float) -> LatticeMatch:
    """A match in its shortest cell, the angle between its vectors from 90° on where there
    is a choice."""
    lower, upper = sides
    metric = lower.plane @ lower.plane.T
    a, b = _shortest(*m, metric)
    if a @ metric @ b > (0.5 - 1e-6) * (a @ metric @ a):
        b = b - a
    if a[0] * b[1] < a[1] * b[0]:
        b = -b
        if a @ metric @ b > (0.5 - 1e-6) * (a @ metric @ a):
            b = b - a
    short = np.array([a, b])
    n = np.round(short @ np.linalg.inv(m)).astype(np.int64) @ n
    m = short
    deformation = _deformation(sides, m, n)
    u, turn = _polar(deformation)
    x = (m @ lower.plane)[0]
    x = x / np.linalg.norm(x)
    axes = np.array([x, [-x[1], x[0]]])
    strain = axes @ turn.T @ u @ turn @ axes.T - np.eye(2)
    cells = tuple(round(abs(np.linalg.det(v))) for v in (m, n))
    vectors = tuple(v @ side.fractions for v, side in zip((m, n), sides))
    for v in vectors:
        v.flags.writeable = False
    return LatticeMatch(
        area=cells[0] * lower.area,
        cells=cells,
        atoms=tuple(c * len(side.basis) for c, side in zip(cells, sides)),
        strain=(float(strain[0, 0]), float(strain[1, 1]), float(strain[0, 1])),
        max_strain=float(_largest(deformation)),
        angle=float(angle),
        vectors=vectors,
        surfaces=(lower.normal, upper.normal),
        directions=(lower.along, upper.along),
        spacings=(float(lower.step[2]), float(upper.step[2])),
        _sides=sides,
        _integers=(m, n),
    )


def match_lattices(
    substrate: System,
    film: System,
    *,
    surfaces: Sequence[Sequence[int]] = ((0, 0, 1), (0, 0, 1)),
    max_strain: float = 0.03,
    max_area: float = 200.0,
    angles: Sequence[float] | None = None,
    directions: Sequence[Sequence[int] | None] = (None, None),
) -> tuple[LatticeMatch, ...]:
    """The cells in which the surfaces of two crystals fit together.

    Parameters
    ----------
    substrate, film : System
        The unit cells of the two crystals, periodic, in any setting.
    surfaces : two sequences of 3 or 4 int32, optional
        The plane (hkl) of the substrate and that of the film, in the axes of their
        cells; (hkil) too for a hexagonal cell. The normal of each points from the
        substrate to the film. Default (001) of both.
    max_strain : float64, optional
        The largest absolute principal strain that fits the film to the substrate.
        Default 0.03.
    max_area : float64, optional
        The largest area of the cell on the substrate in Å². Default 200.
    angles : sequence of 2 float64, optional
        The smallest and the largest angle of the film on the substrate in degrees. By
        default any.
    directions : two sequences of 3 or 4 int32, optional
        The direction [uvw] in the surface of each crystal from which the angle counts;
        [hkil] too for a hexagonal cell. By default a shortest lattice vector.

    Returns
    -------
    tuple of LatticeMatch
        By area, then by strain. Of the matches that the symmetry of the crystals makes
        alike there is one, at the smallest angle or the one closest to the middle of
        angles; larger cells of the same match are left out.
    """
    if not 0 <= max_strain < 0.5:
        raise InvalidParameter(f"max_strain must be from 0 to 0.5, not {max_strain!r}")
    if not 0 < max_area < np.inf:
        raise InvalidParameter(f"max_area must be positive, not {max_area!r}")
    low, high = -np.inf, np.inf
    if angles is not None:
        low, high = _two("angles", angles)
        if low > high:
            raise InvalidParameter(f"angles must be the smaller first, not {angles!r}")
    near = 0.0 if angles is None else (low + high) / 2
    sides = _pair(surfaces, directions, substrate, film)
    found = _distinct(sides, *_search(sides, max_strain, max_area), near)
    matches = [
        _match(sides, m, n, angle)
        for m, n, angle in zip(*found)
        if low - 1e-5 <= angle <= high + 1e-5
    ]
    matches.sort(
        key=lambda x: (x.cells[0], round(x.max_strain, 6), abs(x.angle - near), x.cells)
    )
    return tuple(matches)


def commensurate_twists(
    sheet: System, *, angle: float | None = None, max_atoms: int = 1000
) -> tuple[LatticeMatch, ...]:
    """The angles at which two equal layers of a hexagonal or square lattice have a cell in
    common, without strain.

    Parameters
    ----------
    sheet : System
        The unit cell of the layer, normal to z or to its first two vectors, periodic in
        all directions.
    angle : float64, optional
        The wanted angle in degrees: the closest ones first. By default the smallest
        cells first.
    max_atoms : int32, optional
        The most atoms of the two layers together. Default 1000.

    Returns
    -------
    tuple of LatticeMatch
        One of each set that the symmetry of the layer makes alike, at the angle closest
        to the wanted one, or to 0. Layers that are not turned, or by a symmetry of the
        lattice, are left out.
    """
    near = 0.0
    if angle is not None:
        near = _two("angle", (angle, angle))[0]
    side = _pair(((0, 0, 1),) * 2, (None, None), sheet, sheet)[0]
    sides = (side, side)
    a, b = side.plane
    square, product = a @ a, abs(a @ b)
    equal = abs(b @ b - square) < 1e-4 * square
    if equal and product < 1e-4 * square:
        fold, mixed = 4, 0
    elif equal and abs(2 * product - square) < 1e-4 * square:
        fold, mixed = 6, 1
    else:
        raise InvalidParameter(
            "only hexagonal and square lattices have twists without strain; "
            "match_lattices finds those of others within a small strain"
        )
    cells = int(max_atoms) // (2 * len(side.basis))
    c, s = np.cos(2 * np.pi / fold), np.sin(2 * np.pi / fold)
    turn = side.plane @ np.array([[c, s], [-s, c]]) @ np.linalg.inv(side.plane)
    turn = np.round(turn).astype(np.int64)
    back = np.round(np.linalg.inv(turn)).astype(np.int64)
    unit = np.eye(2, dtype=np.int64)
    # the common cell of the layer and the layer turned by twice the angle of p + q w, w
    # the turn of the lattice, has p² + q² cells, or p² + pq + q²
    m, n = [], []
    for p in range(2, isqrt(max(cells, 0)) + 1):
        for q in range(1, p):
            if gcd(p, q) == 1 and p * p + mixed * p * q + q * q <= cells:
                for k in range(fold):
                    m.append((p * unit + q * turn) @ np.linalg.matrix_power(turn, k))
                    n.append(p * unit + q * back)
    if not m:
        return ()
    m, n = np.array(m), np.array(n)
    whole = _whole(m, n)
    found = _distinct(sides, m[whole], n[whole], near)
    twists = [_match(sides, *each) for each in zip(*found)]
    if angle is None:
        twists.sort(key=lambda x: (x.cells, abs(x.angle)))
    else:
        twists.sort(key=lambda x: (round(abs(x.angle - near), 5), x.cells))
    return tuple(twists)


# ----- structures ---------------------------------------------------------------


def _two(name: str, value: ArrayLike) -> tuple[float, float]:
    try:
        v = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        v = np.zeros(0)
    if v.shape != (2,) or not np.isfinite(v).all():
        raise InvalidParameter(f"{name} must be finite numbers, not {value!r}")
    return float(v[0]), float(v[1])


def build_interface(
    match: LatticeMatch,
    layers: Sequence[int],
    *,
    gap: float | None = None,
    vacuum: float | None = None,
    translation: ArrayLike = (0.0, 0.0),
    film_share: float = 1.0,
    terminations: Sequence[int] = (0, 0),
) -> System:
    """Two crystals on each other in the cell of a match, normal to z.

    Parameters
    ----------
    match : LatticeMatch
        The match, from match_lattices or commensurate_twists.
    layers : sequence of int32
        The lattice planes of the substrate, then of the film, each of a thickness of
        ``match.spacings``; further numbers add substrate and film in turn.
    gap : float64, optional
        The distance along z between the last atoms of one crystal and the first of the
        other in Å. By default the mean of the gaps of the two crystals at their cuts;
        needed for a crystal with a gap above 5 Å, such as a sheet in vacuum.
    vacuum : float64, optional
        The empty space along z in Å. By default there is none: the last crystal meets
        the image of the first.
    translation : array_like, optional
        (2,) float64, the shift of the film along x and y in Å. Default (0, 0), where
        the lattice planes of the film go on from those of the substrate.
    film_share : float64, optional
        The part of the strain that the film carries, from 0 to 1; the substrate carries
        the rest. Default 1.
    terminations : sequence of 2 int32, optional
        Where the substrate and the film are cut: 0 in the widest gap between their planes
        of atoms, 1 in the next. Default (0, 0).

    Returns
    -------
    System
        The atoms with a ``grain`` column, the number of the crystal from the bottom, from
        0. The first box vector is along x and the second in the xy plane.
    """
    if not isinstance(match, LatticeMatch):
        raise InvalidParameter(
            f"match must be from match_lattices or commensurate_twists: {match!r}"
        )
    counts, chosen = np.array(layers), np.array(terminations)
    if (
        counts.ndim != 1
        or len(counts) < 2
        or counts.dtype.kind != "i"
        or counts.min() < 1
    ):
        raise InvalidParameter(
            f"layers must be two or more positive integers, not {layers!r}"
        )
    if chosen.shape != (2,) or chosen.dtype.kind != "i":
        raise InvalidParameter(f"terminations must be two integers: {terminations!r}")
    for name, cut, side in zip(("substrate", "film"), chosen, match._sides):
        if not 0 <= cut < len(side.cuts):
            raise InvalidParameter(
                f"the {name} has {len(side.cuts)} terminations, from 0; not {cut}"
            )
    for name, value in (("gap", gap), ("vacuum", vacuum)):
        if value is not None and not 0 <= value < np.inf:
            raise InvalidParameter(f"{name} must not be negative, not {value!r}")
    if not 0 <= film_share <= 1:
        raise InvalidParameter(f"film_share must be from 0 to 1, not {film_share!r}")
    shift = np.array(_two("translation", translation))
    own = [side.gaps[cut] for side, cut in zip(match._sides, chosen)]
    if gap is None:
        if max(own) > _VACUUM:
            raise InvalidParameter(
                f"give the gap: the planes of a crystal are {max(own):.1f} Å apart"
            )
        gap = sum(own) / 2

    # the strain of each, which leads to the same cell, and its first vector along x
    u, turn = _polar(_deformation(match._sides, *match._integers))
    strains = (
        _power(turn.T @ u @ turn, film_share - 1),
        _power(u, film_share) @ turn,
    )
    cell = match._integers[0] @ match._sides[0].plane @ strains[0]
    x = cell[0] / np.linalg.norm(cell[0])
    axes = np.array([x, [-x[1], x[0]]])
    cell = cell @ axes.T
    cell[0, 1] = 0.0

    parts = [], []
    origin, z = np.zeros(2), 0.0
    for k, count in enumerate(counts):
        side, cut = match._sides[k % 2], chosen[k % 2]
        points, site = side.block(int(count), match._integers[k % 2], cut)
        strain = strains[k % 2] @ axes.T
        points[:, :2] = points[:, :2] @ strain + origin + (k % 2) * shift
        if k:
            z += gap
        points[:, 2] += z
        z = points[:, 2].max()
        origin = origin + count * side.step[:2] @ strain
        parts[k % 2].append((points, site, np.full(len(site), k)))
    if vacuum is None:
        # an odd number ends with the substrate, which goes on in its image
        closing = gap if len(counts) % 2 == 0 else own[0]
        lean = origin - np.round(origin @ np.linalg.inv(cell)) @ cell
    else:
        closing, lean = vacuum, np.zeros(2)
    matrix = np.zeros((3, 3))
    matrix[:2, :2], matrix[2, :2], matrix[2, 2] = cell, lean, z + closing
    box = Box(matrix)
    systems = []
    for side, blocks in zip(match._sides, parts):
        points, site, grain = (np.concatenate(v) for v in zip(*blocks))
        points[:, 2] += closing / 2
        source = side.crystal.table[site]
        columns = {"positions": pl.Series(box.wrap(points)[0], dtype=VECTOR)}
        for name in source.columns:
            if name == "element" or name not in _NOT_CARRIED:
                columns[name] = source[name]
        columns["grain"] = pl.Series(grain, dtype=pl.Int64)
        systems.append(System(table=pl.DataFrame(columns), box=box))
    both = combine(*systems)
    return both.gather(np.argsort(both["grain"], kind="stable"))
