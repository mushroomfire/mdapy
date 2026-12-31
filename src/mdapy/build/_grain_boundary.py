# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Grain boundaries: their coincidence site lattices, and periodic bicrystals."""

import itertools
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import atan2, degrees, gcd, isqrt, sqrt
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import ArrayLike

from mdapy.build._polycrystal import _NOT_CARRIED
from mdapy.core.box import Box
from mdapy.core.system import VECTOR, System
from mdapy.errors import InvalidParameter

# positions of a crystal that agree within this, in cells, are one
_SAME = 1e-6
# atoms this near the boundary, in nearest distances, may be merged
_NEAR = 2.0

# the 48 operations of a cube, as integer matrices
_CUBE = [
    np.diag(signs) @ np.eye(3, dtype=int)[list(order)]
    for order in itertools.permutations(range(3))
    for signs in itertools.product((1, -1), repeat=3)
]
# the 24 of a hexagonal lattice, in fractions of its cell: they keep the lengths in the
# plane, u² - uv + v²
_HEXAGON = [
    np.array([[p, q, 0], [r, s, 0], [0, 0, t]])
    for p, q, r, s in itertools.product((1, 0, -1), repeat=4)
    if p * p - p * r + r * r == q * q - q * s + s * s == 1
    and 2 * p * q - p * s - q * r + 2 * r * s == -1
    for t in (1, -1)
]


# ----- integers -----------------------------------------------------------------


def _coprime(v: Any) -> np.ndarray:
    """An integer vector divided by the greatest common divisor of its numbers."""
    v = [int(x) for x in v]
    return np.array([x // gcd(*v) for x in v], dtype=object)


def _echelon(rows: Any, columns: int) -> list[list[int]]:
    """Integer rows combined, without changing the lattice they span, until the first
    columns are in echelon form."""
    rows = [[int(x) for x in row] for row in rows]
    top = 0
    for k in range(columns):
        while True:
            left = [i for i in range(top, len(rows)) if rows[i][k]]
            if not left:
                break
            i = min(left, key=lambda i: abs(rows[i][k]))
            rows[top], rows[i] = rows[i], rows[top]
            for i in range(top + 1, len(rows)):
                times = rows[i][k] // rows[top][k]
                rows[i] = [x - times * y for x, y in zip(rows[i], rows[top])]
            if not any(rows[i][k] for i in range(top + 1, len(rows))):
                top += 1
                break
    return rows


def _shortest(
    a: np.ndarray, b: np.ndarray, metric: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The two shortest vectors that span the lattice of a and b, their products by the
    metric of the cell; lengths equal to rounding are equal."""
    while True:
        square, other, product = a @ metric @ a, b @ metric @ b, a @ metric @ b
        if square > other * (1 + 1e-9):
            a, b, square = b, a, other
        times = (2 * product + square) // (2 * square)
        if times == 0 or abs(abs(2 * product) - square) <= 1e-9 * square:
            return a, b
        b = b - int(times) * a


# ----- boundaries ---------------------------------------------------------------


def _rotations(axis: np.ndarray, sigma: int) -> Iterator[tuple[int, int]]:
    """The rotations about axis of a sigma, as (m, n) of the quaternion (m, n axis)."""
    square = int(axis @ axis)
    # m² + n² |axis|² is sigma, or 2 or 4 times sigma
    for n in range(1, isqrt(4 * sigma // square) + 1):
        for power in (1, 2, 4):
            rest = power * sigma - n * n * square
            if rest >= 0 and isqrt(rest) ** 2 == rest and gcd(isqrt(rest), n) == 1:
                yield isqrt(rest), n
                if rest:
                    yield isqrt(rest), -n


def _matrix(axis: np.ndarray, m: int, n: int, sigma: int) -> np.ndarray:
    """sigma times the rotation matrix, of integers: a direction of grain 2 in the axes
    of grain 1."""
    h = n * axis
    norm = m * m + int(h @ h)
    cross = np.array(
        [[0, -h[2], h[1]], [h[2], 0, -h[0]], [-h[1], h[0], 0]], dtype=object
    )
    whole = (m * m - int(h @ h)) * np.eye(3, dtype=int).astype(object)
    return (whole + 2 * np.outer(h, h) + 2 * m * cross) // (norm // sigma)


def _direction(name: str, value: Any) -> np.ndarray:
    """Three integers without a common divisor, from what the user gives."""
    try:
        v = np.array(value, dtype=float)
    except (TypeError, ValueError):
        v = np.zeros(0)
    if v.shape != (3,) or not np.array_equal(v, np.round(v)) or not v.any():
        raise InvalidParameter(f"{name} must be three integers, not {value!r}")
    return _coprime(v)


def _family(plane: np.ndarray) -> list[int]:
    return sorted(abs(int(x)) for x in plane)


@dataclass(frozen=True)
class GrainBoundary:
    """A boundary between two grains of a cubic crystal whose lattices coincide in part.

    Attributes
    ----------
    axis : tuple of 3 int32
        The rotation axis [hkl] from one grain to the other, the same in both.
    sigma : int32
        One in sigma lattice sites belongs to both grains; odd, from 3.
    plane : tuple of 3 int32
        The plane (hkl) of the boundary, in the axes of the first grain.
    angle : float64, optional
        The angle of the rotation in degrees, to 0.01. By default the one that makes
        the boundary symmetric, or the smallest one.
    """

    axis: tuple[int, int, int]
    sigma: int
    plane: tuple[int, int, int]
    angle: float | None = None

    def __post_init__(self):
        axis = _direction("axis", self.axis)
        plane = _direction("plane", self.plane)
        sigma = self.sigma
        if (
            isinstance(sigma, bool)
            or not isinstance(sigma, (int, np.integer))
            or sigma < 3
            or sigma % 2 == 0
        ):
            raise InvalidParameter(f"sigma must be odd and at least 3, not {sigma!r}")
        sigma = int(sigma)
        found = []
        for m, n in _rotations(axis, sigma):
            matrix = _matrix(axis, m, n, sigma)
            other = _coprime(plane @ matrix)
            angle = degrees(2 * atan2(abs(n) * sqrt(axis @ axis), m))
            # the angle of a symmetric tilt is counted, as in the literature, from the
            # plane {100} that holds the axis, halfway between the planes of the grains
            halfway = np.count_nonzero(plane + other) == 1
            unlike = _family(other) != _family(plane)
            found.append(((unlike, not halfway, round(angle, 6), n < 0), matrix, other))
        axis_, plane_ = (tuple(int(x) for x in v) for v in (axis, plane))
        angles = sorted({f[0][2] for f in found})
        listed = ", ".join(f"{x:.2f}" for x in angles)
        if not found:
            raise InvalidParameter(
                f"no rotation about {list(axis_)} has sigma {sigma}; "
                "coincidence_boundaries lists those that do"
            )
        if self.angle is not None:
            found = [f for f in found if abs(f[0][2] - float(self.angle)) < 0.01]
            if not found:
                raise InvalidParameter(
                    f"the angles of sigma {sigma} about {list(axis_)} are {listed}, "
                    f"not {self.angle!r}"
                )
        key, matrix, other = min(found, key=lambda f: f[0])
        for name, value in (
            ("axis", axis_),
            ("sigma", sigma),
            ("plane", plane_),
            ("angle", key[2]),
            ("_integers", matrix),
            ("_other", other),
        ):
            object.__setattr__(self, name, value)

    @property
    def other_plane(self) -> tuple[int, int, int]:
        """The plane (hkl) of the boundary in the axes of the second grain."""
        return tuple(int(x) for x in self._other)

    @property
    def rotation(self) -> np.ndarray:
        """(3, 3) float64 matrix R: the direction v of the second grain is R v in the
        axes of the first."""
        return self._integers.astype(float) / self.sigma

    @property
    def kind(self) -> str:
        """ "symmetric tilt" or "asymmetric tilt" with the axis in the plane, "twist"
        with the axis normal to it, else "mixed"."""
        axis, plane = np.array(self.axis), np.array(self.plane)
        if not np.cross(axis, plane).any():
            return "twist"
        if axis @ plane:
            return "mixed"
        alike = _family(plane) == _family(np.array(self.other_plane))
        return "symmetric tilt" if alike else "asymmetric tilt"


@dataclass(frozen=True)
class TwinBoundary:
    """A boundary in a hexagonal crystal between two grains that are mirror images of
    each other in its plane, at any ratio c/a.

    Attributes
    ----------
    plane : tuple of 4 int32
        The plane (hkil) of the boundary, such as (1, 0, -1, 2), the same in both grains.
    """

    plane: tuple[int, int, int, int]

    # A turn by 180° about the normal gives the mirror image, as the lattice has an
    # inversion center, and takes the vectors of the plane to their negatives: as if of
    # sigma 1, whatever c/a.
    sigma = 1
    _integers = -np.eye(3, dtype=int).astype(object)

    def __post_init__(self):
        try:
            v = np.array(self.plane, dtype=float)
        except (TypeError, ValueError):
            v = np.zeros(0)
        if v.shape != (4,) or not np.array_equal(v, np.round(v)) or not v.any():
            raise InvalidParameter(
                f"plane must be four integers (hkil), not {self.plane!r}"
            )
        if v[:3].sum() != 0:
            raise InvalidParameter(f"i must be -(h + k) in {self.plane!r}")
        plane = tuple(int(x) for x in _coprime(v))
        basal, prismatic = not any(plane[:3]), plane[3] == 0
        if basal or (prismatic and _family(plane) in ([0, 0, 1, 1], [0, 1, 1, 2])):
            raise InvalidParameter(
                f"the crystal is its own mirror image in the plane {plane}: "
                "there is no boundary"
            )
        object.__setattr__(self, "plane", plane)


def coincidence_boundaries(
    axis: Sequence[int], *, max_sigma: int = 30
) -> tuple[GrainBoundary, ...]:
    """The symmetric tilt boundaries and the twist boundaries about an axis of a cubic
    crystal, up to a sigma.

    Parameters
    ----------
    axis : sequence of 3 int32
        The rotation axis [hkl].
    max_sigma : int32, optional
        The largest sigma. Default 30.

    Returns
    -------
    tuple of GrainBoundary
        By sigma, the tilt boundaries first, by angle; one of each set that the
        symmetry of the crystal makes alike.
    """
    u = _direction("axis", axis)
    # the operations that keep the axis, and the angle after which a rotation repeats
    keep = [w for w in _CUBE if not np.cross(w @ u, u).any()]
    turns = sum(1 for w in keep if np.linalg.det(w) > 0 and (w @ u == u).all())
    # the planes that hold the axis and mirror the crystal, or are normal to one that does
    mirrors = [
        _coprime(v)
        for v in itertools.product((0, 1, -1), repeat=3)
        if np.count_nonzero(v) in (1, 2) and u @ np.array(v) == 0
    ]
    references = mirrors + [_coprime(np.cross(u, v)) for v in mirrors]
    boundaries = []
    for sigma in range(3, int(max_sigma) + 1, 2):
        tilts, twists = {}, {}
        for m, n in _rotations(u, sigma):
            for p in references:
                # the reference turned by half the angle
                plane = _coprime(m * p + n * np.cross(u, p))
                plane = max(tuple(int(x) for x in w @ plane) for w in keep)
                if plane not in tilts:
                    tilts[plane] = GrainBoundary(u, sigma, plane)
            angle = degrees(2 * atan2(abs(n) * sqrt(u @ u), m))
            if angle < 180 / turns + 1e-6:
                twists[round(angle, 6)] = GrainBoundary(u, sigma, u, angle)
        boundaries += sorted(tilts.values(), key=lambda b: (b.angle, b.plane))
        boundaries += [twists[angle] for angle in sorted(twists)]
    return tuple(boundaries)


# ----- bicrystals ---------------------------------------------------------------


class _Grain:
    """The crystal of one grain, turned with the normal of the boundary along z.

    Its lattice planes are stacked by ``step``, ``spacing`` apart in z; ``plane`` spans
    each, and ``cosets`` are the sites of one plane in the cell of the boundary.
    """

    def __init__(self, turn: np.ndarray, step, plane, cell, sites: np.ndarray):
        self.turn = turn
        self.step = np.array(step, dtype=float) @ turn.T
        if self.step[2] < 0:
            self.step = -self.step
        self.spacing = float(self.step[2])
        self.plane = np.array(plane, dtype=float) @ turn.T
        self.sites = sites @ turn.T
        # the cell of the boundary in vectors of the plane: its rows in echelon form
        # count the sites in it
        rows = _echelon(np.round(cell @ np.linalg.pinv(self.plane)), 2)
        self.count = abs(rows[0][0] * rows[1][1])
        self.cosets = np.array(
            [
                i * self.plane[0] + j * self.plane[1]
                for i in range(abs(rows[0][0]))
                for j in range(abs(rows[1][1]))
            ]
        )
        # the cuts between planes of atoms, in the middle of the gaps, widest first
        heights = np.sort(np.mod(self.sites[:, 2] + _SAME, self.spacing) - _SAME)
        heights = heights[np.append(True, np.diff(heights) > _SAME)]
        gaps = np.diff(np.append(heights, heights[0] + self.spacing))
        order = np.argsort(-np.round(gaps, 6), kind="stable")
        self.cuts = (heights + gaps / 2)[order]

    def between(self, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
        """The atoms between two cuts: their positions and the site of each."""
        points, kinds = [], []
        for site, x in enumerate(self.sites):
            first = int(np.ceil((low - x[2]) / self.spacing))
            last = int(np.floor((high - x[2]) / self.spacing))
            layers = np.arange(first, last + 1)[:, None, None] * self.step
            points.append((x + layers + self.cosets).reshape(-1, 3))
            kinds.append(np.full(len(points[-1]), site))
        x, kind = np.concatenate(points), np.concatenate(kinds)
        order = np.argsort(np.round(x[:, 2], 6), kind="stable")
        return x[order], kind[order]


class _Bicrystal:
    """The geometry of a boundary in a crystal, for every translation of its grains."""

    def __init__(
        self,
        crystal: System,
        boundary: GrainBoundary | TwinBoundary,
        repeat: Sequence[int] = (1, 1),
        *,
        upright: bool = False,
    ):
        if not isinstance(boundary, (GrainBoundary, TwinBoundary)):
            raise InvalidParameter(
                f"boundary must be a GrainBoundary or a TwinBoundary: {boundary!r}"
            )
        if not isinstance(crystal, System) or len(crystal) == 0:
            raise InvalidParameter("crystal must be a system with atoms")
        twin = isinstance(boundary, TwinBoundary)
        matrix, a = crystal.box.matrix, crystal.box.matrix[0, 0]
        # the cell over a, the products of its vectors, and the plane and the tilt axis
        # by it
        shape, metric = np.eye(3), np.eye(3, dtype=int).astype(object)
        if twin:
            h, k, _, l = boundary.plane  # noqa: E741
            axis, normal = (k, -h, 0), (h, k, l)
            shape = np.array(
                [[1, 0, 0], [-0.5, sqrt(0.75), 0], [0, 0, matrix[2, 2] / a]]
            )
            metric = np.array([[1, -0.5, 0], [-0.5, 1, 0], [0, 0, shape[2, 2] ** 2]])
        else:
            axis, normal = boundary.axis, boundary.plane
        if not crystal.box.pbc.all() or not np.allclose(
            matrix, a * shape, rtol=0, atol=_SAME * abs(a)
        ):
            cell = "hexagonal" if twin else "cubic"
            vectors = "a along x, b at 120° to it and c along z"
            raise InvalidParameter(
                f"crystal must be the {cell} cell, periodic, "
                f"{vectors if twin else 'its vectors along x, y and z'}"
            )
        times = np.array(repeat)
        if times.shape != (2,) or times.dtype.kind != "i" or (times < 1).any():
            raise InvalidParameter(f"repeat must be two positive integers: {repeat!r}")
        self.crystal, self.boundary = crystal, boundary
        self.__set_symmetry(crystal, _HEXAGON if twin else _CUBE)
        if twin and not self.central:
            raise InvalidParameter(
                "a TwinBoundary needs a crystal with an inversion center: in others, such "
                "as wurtzite, the second grain would not be the mirror image of the first"
            )
        # in the axes of the box, by which the operations turn
        back = np.linalg.inv(shape)
        self.__turns = [(shape.T @ w @ back.T, s @ shape) for w, s in self.operations]

        # the lattice in integers, scale times shorter than the cell
        generators = np.vstack([np.eye(3), self.__shifts])
        scale = next(
            q
            for q in range(1, 2 * len(crystal) + 1)
            if np.abs(generators * q - np.round(generators * q)).max() < q * _SAME
        )
        lattice = np.array(_echelon(np.round(generators * scale), 3)[:3], dtype=object)
        # the planes of each grain: a step to the next and the two vectors in it
        sigma, turned = boundary.sigma, boundary._integers
        steps, planes = [], []
        for face in (normal, normal if twin else boundary.other_plane):
            face = _coprime(face)
            rows = [[row @ face, *unit] for row, unit in zip(lattice, np.eye(3))]
            rows = np.array(_echelon(rows, 1), dtype=object)[:, 1:] @ lattice
            steps.append(rows[0])
            planes.append(rows[1:])
        # the vectors w planes[0] of the first grain that the second has too: in its
        # axes, times sigma, they are w (planes[0] turned), and whole multiples y of its
        # plane where w across = 0 modulo whole
        gram = planes[1] @ planes[1].T
        adjoint = np.array([[gram[1, 1], -gram[0, 1]], [-gram[1, 0], gram[0, 0]]])
        whole = sigma * (gram[0, 0] * gram[1, 1] - gram[0, 1] * gram[1, 0])
        across = planes[0] @ turned @ planes[1].T @ adjoint
        rows = [
            [*across[0], 1, 0],
            [*across[1], 0, 1],
            [whole, 0, 0, 0],
            [0, whole, 0, 0],
        ]
        inside = np.array(_echelon(rows, 2), dtype=object)[2:, 2:]
        first, second = _shortest(*(inside @ planes[0]), metric)
        axis = _coprime(axis)
        if not np.cross(second, axis).any():  # a tilt axis along x
            first, second = second, first
        normal = _coprime(normal)
        if np.cross(first, second) @ normal < 0:
            second = -second
        # the translations of the second grain that change nothing
        both = np.vstack([sigma * planes[0], planes[1] @ turned.T])
        same = _shortest(*np.array(_echelon(both, 3), dtype=object)[:2], metric)

        x, z = first.astype(float) @ shape, normal.astype(float) @ back.T
        x, z = (v / sqrt(v @ v) for v in (x, z))
        turn = np.array([x, np.cross(z, x), z])
        rotation = 2 * np.outer(z, z) - np.eye(3) if twin else boundary.rotation
        turns = (turn, turn @ rotation)
        unit = a / scale
        cell = np.array([first, second], dtype=float) @ shape @ turn.T * unit
        cell[0, 1:] = cell[1, 2] = 0.0
        self.cell = cell * times[:, None]
        if upright:  # less whole periods along the first vector
            self.cell[1] -= np.round(self.cell[1, 0] / cell[0, 0]) * cell[0]
        period = np.array(same, dtype=float) @ shape @ turn.T * unit / sigma
        for row in period:  # each toward x, or along y
            if row[np.abs(row) > _SAME * a][0] < 0:
                row *= -1
        self.period = period
        self.area = float(abs(np.linalg.det(self.cell[:, :2])))
        sites = crystal.box.to_fractional(crystal["positions"])[self.basis]
        sites = sites @ shape * a
        self.grains = tuple(
            _Grain(t, s @ shape * unit, p @ shape * unit, self.cell, sites)
            for t, s, p in zip(turns, steps, planes)
        )
        #: atoms of one lattice plane, after which removing atoms repeats
        self.layer = gcd(*(g.count for g in self.grains)) * len(sites)
        pairs = self.__distances(sites, a * lattice.astype(float) @ shape / scale)
        self.nearest = float(pairs.min())

    def __set_symmetry(self, crystal: System, candidates: list) -> None:
        # the kinds of atoms, by all their columns, and the operations {W | w}, in
        # fractions of the cell, that map the crystal on itself
        carried = [c for c in crystal.table.columns if c not in _NOT_CARRIED]
        if "element" in crystal.table.columns:
            carried.append("element")
        kinds = np.zeros(len(crystal), dtype=int)
        if carried:
            rows = crystal.table.select(carried).hash_rows().to_numpy()
            kinds = np.unique(rows, return_inverse=True)[1]
        x = crystal.box.to_fractional(crystal["positions"])
        rare = np.flatnonzero(kinds == np.argmin(np.bincount(kinds)))

        def maps(turned: np.ndarray, shift: np.ndarray, kind: np.ndarray):
            # the atom on which each atom falls, None if one falls on none
            off = (turned + shift)[:, None] - x
            on = (np.abs(off - np.round(off)) < _SAME).all(axis=2)
            on &= kind[:, None] == kinds
            return on.argmax(axis=1) if on.any(axis=1).all() else None

        shifts, images = [], []
        for j in rare:
            image = maps(x, x[j] - x[rare[0]], kinds)
            if image is not None:
                shifts.append(x[j] - x[rare[0]])
                images.append(image)
        self.__shifts = np.array(shifts)
        #: one atom of each set that the translations of the lattice join
        self.basis = np.unique(np.min(images, axis=0))
        self.operations = []
        joined = x[self.basis]
        first = np.flatnonzero(np.isin(self.basis, rare))
        for w in candidates:
            turned = joined @ w.T
            for j in first:
                shift = joined[j] - turned[first[0]]
                if maps(turned, shift, kinds[self.basis]) is not None:
                    self.operations.append((w, shift))
                    break
        self.pure = bool((kinds == 0).all())
        #: the crystal has an inversion center
        self.central = any((w == -np.eye(3)).all() for w, _ in self.operations)

    @staticmethod
    def __distances(sites: np.ndarray, lattice: np.ndarray) -> np.ndarray:
        steps = np.array(list(itertools.product(range(-2, 3), repeat=3))) @ lattice
        d = np.linalg.norm(sites[:, None, None] - sites[None, :, None] - steps, axis=3)
        return d[d > 1e-6]

    def distinct(self, count: tuple[int, int], cuts: tuple[int, int]) -> np.ndarray:
        """(T, 2) translations on a grid of count points in the period, one of each set
        that the symmetry of the bicrystal makes alike. The grid holds the translation of
        highest symmetry, if there is one."""
        i, j = np.meshgrid(*(np.arange(n) for n in count), indexing="ij")
        steps = np.stack([i.ravel(), j.ravel()], axis=1)
        grid = steps / count @ self.period[:, :2]
        inverse = np.linalg.inv(self.period[:, :2])
        kept = np.ones(len(grid), dtype=bool)
        operations = self.__symmetry(cuts)
        fixed = np.vstack([np.eye(2) - sign * w for sign, w, _ in operations])
        shifts = np.concatenate([shift for _, _, shift in operations])
        grid = grid + np.linalg.lstsq(fixed, shifts, rcond=None)[0]
        origin = grid[0]
        for sign, w, shift in operations:
            image = (sign * grid @ w.T + shift - origin) @ inverse * count
            on = np.abs(image - np.round(image)).max(axis=1) < 1e-4
            to = np.mod(np.round(image).astype(int), count)
            kept &= ~on | (to[:, 0] * count[1] + to[:, 1] >= np.arange(len(grid)))
        return grid[kept]

    def __symmetry(self, cuts: tuple[int, int]) -> list:
        # the operations that keep the boundary: (sign, W, shift) in the plane, by which
        # the boundary with translation t is that with sign W t + shift. Those with
        # W z = z keep each grain, and those with W z = -z exchange them.
        a = self.crystal.box.matrix[0, 0]
        lower, upper = self.grains
        heights = (lower.cuts[cuts[0]], upper.cuts[cuts[1]])
        found = []

        def onto(source, target, height, wanted):
            # the operations of the crystal from the grain source to the grain target,
            # those that take the cut at height to the cut wanted, by their matrix
            out = {}
            for w, shift in self.__turns:
                turned = target.turn @ w @ source.turn.T
                if abs(abs(turned[2, 2]) - 1) > 1e-9:
                    continue
                move = a * shift @ target.turn.T
                planes = (turned[2, 2] * height + move[2] - wanted) / target.spacing
                if abs(planes - round(planes)) * target.spacing < 1e-4:
                    move = move - round(planes) * target.step
                    out[tuple(np.round(turned, 6).ravel() + 0.0)] = (turned, move)
            return out

        for sign, one, two in (
            (1, onto(lower, lower, heights[0], heights[0]),
             onto(upper, upper, heights[1], heights[1])),
            (-1, onto(upper, lower, heights[1], heights[0]),
             onto(lower, upper, heights[0], heights[1])),
        ):  # fmt: skip
            for key in one.keys() & two.keys():
                turned, move = one[key]
                if turned[2, 2] * sign > 0:
                    found.append((sign, turned[:2, :2], (move - two[key][1])[:2]))
        return found

    def build(
        self,
        thickness: float,
        translation: ArrayLike = (0.0, 0.0),
        removed: int = 0,
        cuts: tuple[int, int] = (0, 0),
    ) -> System:
        """The bicrystal, atoms removed at each boundary."""
        table, box, _ = self.stacked(thickness, translation, cuts)
        if removed:
            left = self.removals(thickness, translation, cuts)
            found = next(itertools.islice(left, removed, None), None)
            if found is None:
                raise InvalidParameter(
                    f"removed={removed} leaves no atoms near the boundaries"
                )
            table = found[1]
        return self.system(table, box)

    def removals(
        self, thickness: float, translation: ArrayLike, cuts: tuple[int, int]
    ) -> Iterator[tuple[float, tuple]]:
        """The bicrystal with 0, 1, 2, ... atoms removed at each boundary, the closest
        pair merged at its middle each time, with the distance of the closest pair."""
        (x, site, grain), box, center = self.stacked(thickness, translation, cuts)
        reach = _NEAR * self.nearest
        near, far = self.split(x, box, center, reach)
        if 2 * near.sum() + far.sum() != len(x):
            raise InvalidParameter(
                f"grains of {thickness} Å are too thin to remove atoms: "
                f"at least {2 * reach:.1f} Å"
            )
        p, s, g = x[near], site[near], grain[near]
        images = 1 + int(np.ceil(self.nearest / box.thickness[:2].min()))
        steps = np.array(list(itertools.product(range(-images, images + 1), repeat=2)))
        steps = steps @ self.cell

        def apart(one: np.ndarray, others: np.ndarray) -> np.ndarray:
            return np.linalg.norm(one - others[:, None] - steps, axis=2)

        # the nearest image of each pair
        d = np.array([apart(q, p) for q in p])
        d[np.arange(len(p)), np.arange(len(p))] = np.inf
        while len(p) > 1:
            i, j, k = np.unravel_index(int(np.argmin(d)), d.shape)
            yield (
                float(d[i, j, k]),
                (
                    np.vstack([x[far], p, 2 * center - p]),
                    np.concatenate([site[far], s, s]),
                    np.concatenate([grain[far], g, g]),
                ),
            )
            p[i] = (p[i] + p[j] + steps[k]) / 2
            left = np.arange(len(p)) != j
            p, s, g, d = p[left], s[left], g[left], d[left][:, left]
            i -= int(j < i)
            d[i] = apart(p[i], p)
            d[:, i] = d[i][:, ::-1]  # the images in the opposite order
            d[i, i] = np.inf

    @staticmethod
    def split(
        x: np.ndarray, box: Box, center: np.ndarray, reach: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """The atoms nearer than reach to the boundary between the grains, and those that
        far from both boundaries; the others are the images of the first by the inversion
        of the second grain."""
        top = box.matrix[2, 2]
        first = np.round(np.abs(x[:, 2] - (2 * center[2] - top)), 6)
        second = np.round(np.minimum(x[:, 2], top - x[:, 2]), 6)
        return first < reach, (first >= reach) & (second >= reach)

    def surplus(self, cuts: tuple[int, int]) -> int:
        """The atoms at a boundary between these cuts, beyond those between the first cut
        of each grain."""
        counts = []
        for grain, cut in zip(self.grains, cuts):
            above = np.mod(grain.sites[:, 2] - grain.cuts[0], grain.spacing)
            height = np.mod(grain.cuts[cut] - grain.cuts[0], grain.spacing)
            counts.append(int((above < height).sum()) * grain.count)
        return counts[0] - counts[1]

    def system(self, table: tuple, box: Box) -> System:
        x, site, grain = table
        source = self.crystal.table[self.basis[site]]
        columns = {"positions": pl.Series(box.wrap(x)[0], dtype=VECTOR)}
        for name in source.columns:
            if name == "element" or name not in _NOT_CARRIED:
                columns[name] = source[name]
        columns["grain"] = pl.Series(grain, dtype=pl.Int64)
        return System(table=pl.DataFrame(columns), box=box)

    def stacked(
        self, thickness: float, translation: ArrayLike, cuts: tuple[int, int]
    ) -> tuple[tuple, Box, np.ndarray]:
        """The two perfect grains: their atoms (positions, sites, grains), not wrapped
        into the box, the box, and the inversion center of the second grain."""
        # Each grain lies between a cut and the image of that cut by an inversion of the
        # crystal, so that it has an inversion center; the inversion of the second grain
        # maps the first on its image a box vector c = 2 (center of 2 - center of 1)
        # above, and one boundary on the other.
        a = self.crystal.box.matrix[0, 0]
        inversion = next(
            (s for w, s in self.__turns if np.allclose(w, -np.eye(3))), None
        )
        parts, centers, faces = [], [], []
        for side, grain, cut in zip((1, -1), self.grains, cuts):
            face = grain.cuts[cut]
            if inversion is None:  # the inversion of the lattice alone
                center = np.array([0.0, 0.0, face])
            else:
                center = a * inversion @ grain.turn.T / 2
            # the other face, a whole number of planes from the image of this one
            image = 2 * center[2] - face
            planes = round((thickness - side * (face - image)) / grain.spacing)
            while side * (face - image) + planes * grain.spacing < 1e-4:
                planes += 1
            back = image - side * planes * grain.spacing
            center = center - side * planes * grain.step / 2
            low, high = sorted((face, back))
            parts.append(grain.between(low, high))
            centers.append(center)
            faces.append((low, high))
        # the first grain from z = 0, the second on it, its origin moved
        height = faces[0][1] - faces[0][0]
        moves = (
            np.array([0.0, 0.0, -faces[0][0]]),
            np.array([*np.asarray(translation, dtype=float), height - faces[1][0]]),
        )
        centers = [c + m for c, m in zip(centers, moves)]
        third = 2 * (centers[1] - centers[0])
        third[:2] -= (
            np.round(third[:2] @ np.linalg.inv(self.cell[:, :2])) @ self.cell[:, :2]
        )
        x = np.vstack([p + m for (p, _), m in zip(parts, moves)])
        site = np.concatenate([s for _, s in parts])
        grain = np.repeat([0, 1], [len(s) for _, s in parts])
        return (x, site, grain), Box(np.vstack([self.cell, third])), centers[1]


def build_bicrystal(
    crystal: System,
    boundary: GrainBoundary | TwinBoundary,
    *,
    thickness: float = 30.0,
    repeat: Sequence[int] = (1, 1),
    translation: ArrayLike = (0.0, 0.0),
    removed: int = 0,
) -> System:
    """Two grains of a cubic or a hexagonal crystal in a periodic box, with two like
    boundaries normal to z.

    Parameters
    ----------
    crystal : System
        The cell with any atoms in it: a cubic one, its vectors along x, y and z, or for
        a TwinBoundary a hexagonal one as build_crystal makes it, a along x and c along
        z. Its other columns, such as charges, are kept, but for what a calculator gives.
    boundary : GrainBoundary or TwinBoundary
        The boundary.
    thickness : float64, optional
        Thickness of each grain along z in Å, to a whole number of lattice planes.
        Default 30.
    repeat : sequence of 2 int32, optional
        Periods of the boundary along the first two box vectors. Default (1, 1).
    translation : array_like, optional
        (2,) float64, the shift of the second grain along x and y in Å. Default (0, 0).
    removed : int32, optional
        Atoms removed at each boundary: each time the closest two become one, halfway
        between them. For crystals of one kind of atoms with an inversion center.
        Default 0.

    Returns
    -------
    System
        The atoms with a ``grain`` column, 0 for the first grain, from z = 0, and 1 for
        the second, on it. The first two box vectors are the shortest period of the
        boundary, the first along x, and along the axis of a tilt boundary; the third
        leans so that the two boundaries are alike, for a crystal with an inversion
        center.
    """
    geometry = _Bicrystal(crystal, boundary, repeat)
    shift = np.asarray(translation, dtype=float)
    if shift.shape != (2,) or not np.isfinite(shift).all():
        raise InvalidParameter("translation must be two numbers")
    if not thickness > 0:
        raise InvalidParameter(f"thickness must be positive, not {thickness!r}")
    if isinstance(removed, bool) or int(removed) != removed or removed < 0:
        raise InvalidParameter(f"removed must not be negative, not {removed!r}")
    if removed and not (geometry.pure and geometry.central):
        raise InvalidParameter(
            "removed is for crystals of one kind of atoms with an inversion center"
        )
    return geometry.build(float(thickness), shift, int(removed))
