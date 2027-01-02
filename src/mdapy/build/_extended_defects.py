# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The extended defects of irradiated and aged metals: dislocation loops, stacking
fault tetrahedra and particles of another crystal."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from mdapy._core import build as _native
from mdapy._core import neighbor as _search
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.neighbor._neighbor_list import NeighborList, _run
from mdapy.transform._combine import combine

# sides of the polygon that stands for a circle, of the same area
_CIRCLE = 64
# periodic images are summed this many times the longest period of the box each way
_REACH = 2.0
# two planes of atoms fit on each other when their atoms are no closer than this times
# the closest distance in the crystal; like planes of fcc on each other come to 0.82
_FITS = 0.88
# and a shifted plane is better where its atoms are this times farther away
_BETTER = 1.08
# atoms at a dislocation line stay this part of the bond length apart
_CORE = 0.8
_PUSHES = 100
# the probe in Å that tells the surface of a particle from the holes between its atoms
_PROBE = 4.0


def _vector(name: str, value: ArrayLike) -> np.ndarray:
    try:
        vector = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        vector = np.empty(0)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise InvalidParameter(f"{name} must be three numbers, not {value!r}")
    return vector


def _direction(name: str, value: ArrayLike) -> np.ndarray:
    vector = _vector(name, value)
    length = np.linalg.norm(vector)
    if not length > 0:
        raise InvalidParameter(f"{name} must not be zero")
    return vector / length


def _check_poisson(poisson: float) -> float:
    if not -1 < poisson < 0.5:
        raise InvalidParameter(f"poisson must be from -1 to below 0.5, not {poisson!r}")
    return float(poisson)


def _middle(box: Box, center: ArrayLike | None) -> np.ndarray:
    if center is None:
        return box.origin + 0.5 * box.matrix.sum(axis=0)
    return _vector("center", center)


def _tree(positions: np.ndarray, box: Box) -> Any:
    frame = (box.matrix, box.origin, box.pbc)
    return _search.KdTree(
        np.ascontiguousarray(positions), *(np.ascontiguousarray(a) for a in frame)
    )


def _nearest(tree: Any, points: np.ndarray, count: int) -> tuple:
    """The indices and distances of the nearest atoms of each point."""
    index, _, distance = _run(tree.nearest, np.ascontiguousarray(points), count)
    return index, distance


class _Fold:
    """The images of points closest to a region, by whole box vectors: a defect in the
    box and the atoms around it then need no periodic boundaries."""

    def __init__(self, box: Box, region: np.ndarray, what: str) -> None:
        fractional = box.to_fractional(region)
        low, high = fractional.min(axis=0), fractional.max(axis=0)
        if (box.pbc & (high - low > 1 - 1e-9)).any():
            raise InvalidParameter(
                f"{what} is larger than the periodic box and would meet its own image"
            )
        self.box, self.middle = box, 0.5 * (low + high)

    def __call__(self, points: np.ndarray) -> np.ndarray:
        turns = np.round(self.box.to_fractional(points) - self.middle)
        turns[:, ~self.box.pbc] = 0.0
        return points - turns @ self.box.matrix


class _Field:
    """The displacements of flat polygonal loops and of their periodic images."""

    def __init__(
        self,
        fold: _Fold,
        corners: list[np.ndarray],
        burgers: list[np.ndarray],
        poisson: float,
    ) -> None:
        box = fold.box
        periods = np.linalg.norm(box.matrix, axis=1)
        longest = periods[box.pbc].max(initial=0.0)
        reach = np.where(box.pbc, np.ceil(_REACH * longest / periods), 0).astype(int)
        images = np.indices(tuple(2 * reach + 1)).reshape(3, -1).T - reach
        self.__arguments = (
            np.concatenate(corners),
            np.cumsum([0] + [len(c) for c in corners], dtype=np.int64),
            np.array(burgers),
            np.ascontiguousarray(images @ box.matrix),
            poisson,
        )
        self.__gradient = np.zeros((3, 3))
        self.__middle = box.to_cartesian(fold.middle[None])
        vectors = box.matrix[box.pbc]
        if not len(vectors):
            return
        # the sum is periodic up to a linear term, which comes from the images left
        # out: it is measured between opposite faces of the box and taken away
        rng = np.random.default_rng(20270102)
        steps = []
        for k in np.flatnonzero(box.pbc):
            points = fold.middle + rng.uniform(-0.5, 0.5, (16, 3))
            points[:, k] = fold.middle[k] - 0.5
            points = box.to_cartesian(points)
            steps.append((self(points + box.matrix[k]) - self(points)).mean(axis=0))
        self.__gradient = np.linalg.pinv(vectors) @ np.array(steps)

    def __call__(self, points: np.ndarray) -> np.ndarray:
        u = _native.loop_displacements(np.ascontiguousarray(points), *self.__arguments)
        return u - (points - self.__middle) @ self.__gradient


def _closest(points: np.ndarray, others: np.ndarray) -> float:
    """The closest distance between two small sets of points."""
    if not len(points) or not len(others):
        return np.inf
    return float(np.linalg.norm(points[:, None] - others[None], axis=2).min())


def _eased(
    system: System, fold: _Fold, outlines: list[np.ndarray], b: np.ndarray, bond: float
) -> System:
    """The system with the atoms at the lines of a defect pushed apart where elasticity,
    which fails there, leaves them closer than a part of the bond length."""
    x = fold(system["positions"])
    ends = np.concatenate(outlines)
    reach = 2 * bond + np.linalg.norm(b)
    near = ((x > ends.min(axis=0) - reach) & (x < ends.max(axis=0) + reach)).all(axis=1)
    index = np.flatnonzero(near)
    core = np.zeros(len(index), dtype=bool)
    for outline in outlines:
        for start, end in zip(outline, np.roll(outline, -1, axis=0)):
            arm, side = x[index] - start, end - start
            along = np.clip(arm @ side / (side @ side), 0, 1)
            core |= ((arm - np.outer(along, side)) ** 2).sum(axis=1) < reach**2
    index = index[core]
    points = x[index]
    for _ in range(_PUSHES):
        pairs = NeighborList.build(System(points, system.box), _CORE * bond)
        i, j = pairs.i, pairs.j
        if not len(i):
            break
        step = points[j] - points[i] + pairs.shifts @ system.box.matrix
        length = np.linalg.norm(step, axis=1)[:, None]
        push = (1.01 * _CORE * bond / np.maximum(length, 1e-9) - 1) / 2 * step
        np.subtract.at(points, i, push)
    positions = system["positions"].copy()
    positions[index] += points - x[index]
    return system.with_columns(positions=positions)


def _regular(
    center: np.ndarray, normal: np.ndarray, radius: float, sides: int, edge: np.ndarray
) -> np.ndarray:
    """A regular polygon, counterclockwise about the normal, a side along edge."""
    across = np.cross(edge, normal)
    angles = 2 * np.pi * (np.arange(sides) + 0.5) / sides
    return (
        center
        + radius * np.cos(angles)[:, None] * across
        + radius * np.sin(angles)[:, None] * edge
    )


def _outline(
    radius: float | None,
    sides: int | None,
    edge: ArrayLike | None,
    corners: ArrayLike | None,
    center: np.ndarray,
    normal: np.ndarray,
) -> np.ndarray:
    """The corners of a loop, counterclockwise about its normal."""
    if corners is not None:
        if radius is not None or sides is not None or edge is not None:
            raise InvalidParameter("give either corners or a radius")
        points = np.asarray(corners, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
            raise InvalidParameter("corners must be (M, 3) points, at least three")
        arms = points - points[0]
        area = 0.5 * np.cross(arms[1:-1], arms[2:]).sum(axis=0) @ normal
        if np.abs(arms @ normal).max() > 1e-3 * np.abs(arms).max() or area == 0:
            raise InvalidParameter("corners must lie in a plane with the given normal")
        return points if area > 0 else points[::-1]
    if radius is None:
        raise InvalidParameter("give a radius or the corners of the loop")
    if not (np.ndim(radius) == 0 and 0 < radius < np.inf):
        raise InvalidParameter(f"radius must be positive, not {radius!r}")
    if sides is None:
        if edge is not None:
            raise InvalidParameter("edge goes with sides")
        along = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))])
        angle = 2 * np.pi / _CIRCLE
        size = radius * np.sqrt(angle / np.sin(angle))
        return _regular(center, normal, size, _CIRCLE, along / np.linalg.norm(along))
    if isinstance(sides, bool) or not isinstance(sides, int | np.integer) or sides < 3:
        raise InvalidParameter(f"sides must be a whole number from 3, not {sides!r}")
    if edge is None:
        raise InvalidParameter("sides needs edge, the direction of one side")
    along = _direction("edge", edge)
    if abs(along @ normal) > 1e-3:
        raise InvalidParameter("edge must lie in the plane of the loop")
    return _regular(center, normal, float(radius), int(sides), along)


def _within(points: np.ndarray, corners: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Whether each point of the plane of a polygon is in it."""
    first = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))])
    plane = np.array([first, np.cross(normal, first)]).T
    middle = corners.mean(axis=0)
    # atoms on an edge are inside, whatever the rounding
    edge = (corners - middle) @ plane * (1 + 1e-7)
    x, y = ((points - middle) @ plane).T
    inside = np.zeros(len(points), dtype=bool)
    for (x0, y0), (x1, y1) in zip(edge, np.roll(edge, -1, axis=0)):
        if y0 != y1:
            crossed = (y0 > y) != (y1 > y)
            inside ^= crossed & (x < x0 + (y - y0) * (x1 - x0) / (y1 - y0))
    return inside


class _Crystal:
    """The crystal about the middle of a loop: where its planes of atoms lie, and
    which shift lets a plane fit on another."""

    def __init__(
        self, system: System, center: np.ndarray, normal: np.ndarray, b
    ) -> None:
        self.normal = normal
        tree = _tree(system["positions"], system.box)
        if len(system) < 13:
            raise InvalidParameter("the crystal is too small for a loop")
        index, _ = _nearest(tree, center[None], 1)
        atom = system["positions"][index[0, 0]]
        others, distance = _nearest(tree, atom[None], 13)
        if distance[0, 1] == 0:
            raise InvalidParameter("two atoms are at the same position")
        vectors = system.box.minimum_image(system["positions"][others[0]] - atom)
        vectors = vectors[distance[0] > 0]
        steep = vectors[np.abs(vectors @ normal) > 0.1 * distance[0, 1]]
        across = steep - np.outer(steep @ normal, normal)
        self.shifts = np.concatenate([np.zeros((1, 3)), across, -across])
        self.reach = 3 * distance[0, 1]
        # the atoms about the center, as far as the planes are compared
        away = system.box.minimum_image(system["positions"] - center)
        near = np.linalg.norm(away, axis=1) < self.reach + 2 * np.linalg.norm(b)
        self.atoms = away[near]
        if len(self.atoms) < 13:
            raise InvalidParameter("there is no crystal at the center of the loop")
        distances = np.linalg.norm(self.atoms[:, None] - self.atoms[None], axis=2)
        self.closest = distances[distances > 1e-9].min()
        heights = np.sort(self.atoms @ normal)
        heights = heights[np.abs(heights) < self.reach]
        gaps = np.diff(heights)
        self.gap = gaps.max()
        wide = gaps > 0.9 * self.gap
        self.middles = (0.5 * (heights[1:] + heights[:-1]))[wide]

    def between(self, height: float) -> float:
        """The middle of the widest gaps between planes that is closest to a height."""
        return float(
            self.middles[np.argmin(np.round(np.abs(self.middles - height), 6))]
        )

    def fits(self, moved: np.ndarray, fixed: np.ndarray, shifts: np.ndarray):
        """The shift, none where that is as good, with which the atoms of moved about
        the middle are farthest from those of fixed; None where they are on each other
        with all."""
        sideways = moved - np.outer(moved @ self.normal, self.normal)
        inner = moved[np.linalg.norm(sideways, axis=1) < 0.5 * self.reach]
        distance = np.round([_closest(inner + s, fixed) for s in shifts], 4)
        best = np.argmax(distance)
        if distance[best] < _BETTER * distance[0]:
            best = 0
        return shifts[best] if distance[best] >= _FITS * self.closest else None


def insert_dislocation_loop(
    system: System,
    burgers: ArrayLike,
    normal: ArrayLike,
    radius: float | None = None,
    *,
    sides: int | None = None,
    edge: ArrayLike | None = None,
    corners: ArrayLike | None = None,
    center: ArrayLike | None = None,
    poisson: float = 1 / 3,
) -> System:
    """The system with a flat dislocation loop, its atoms displaced as isotropic
    elasticity predicts, and atoms inserted or removed where the loop has vacancy or
    interstitial character.

    Parameters
    ----------
    system : System
        The atoms of a crystal.
    burgers : array_like
        (3,) float64 Burgers vector in Å: the crystal on the side of the loop that
        normal points to moves by it against the other side. With a part along normal,
        atoms are inserted, an interstitial loop; with a part against it they are
        removed, a vacancy loop; in the plane of the loop, neither.
    normal : array_like
        (3,) float64 direction normal to the plane of the loop.
    radius : float64, optional
        Radius of the circle in Å, or with sides the distance from the center to the
        corners.
    sides : int32, optional
        Number of sides of a regular polygon. Default a circle.
    edge : array_like, optional
        With sides, the (3,) float64 direction of one side.
    corners : array_like, optional
        Instead of radius and center, the (M, 3) float64 corners of any flat polygon in
        Å, in order.
    center : array_like, optional
        (3,) float64 center of the loop in Å. Default the center of the box. The
        plane of the loop moves to the closest place between two planes of atoms.
    poisson : float64, optional
        Poisson's ratio, from -1 to below 0.5. Default 1/3.

    Returns
    -------
    System
        The atoms of the system in their order, without the removed ones and with the
        inserted ones at the end, displaced. The inserted atoms are copies of the atoms
        next to the loop, with their columns and new ids. The box is unchanged, and the
        displacements are periodic where the box is.

    Raises
    ------
    InvalidParameter
        If the loop is larger than the periodic box or contains no atoms to insert or
        remove, if the Burgers vector puts atoms of this crystal on each other, and for
        values that do not belong together.
    """
    n = _direction("normal", normal)
    b = _vector("burgers", burgers)
    if not np.linalg.norm(b) > 0:
        raise InvalidParameter("burgers must not be zero")
    nu = _check_poisson(poisson)
    if corners is not None and center is not None:
        raise InvalidParameter("corners have their own center")
    box = system.box
    middle = _middle(box, center)
    outline = _outline(radius, sides, edge, corners, middle, n)
    middle = outline.mean(axis=0)
    opening = float(b @ n)
    if abs(opening) < 1e-6 * np.linalg.norm(b):
        opening = 0.0
    crystal = _Crystal(system, middle, n, b)
    # the cut is between planes of atoms, and so are the faces of a slab taken out
    half = max(-opening, 0.0) / 2
    height = crystal.between(-half) + half
    outline = outline + height * n
    fold = _Fold(box, outline, "the loop")

    # the planes on both sides of the closed cut, far from the edge of the loop
    local = crystal.atoms - height * n
    level = local @ n
    lower, upper = local[level < -half], local[level > half] + b
    if opening > 0:
        filling = local[(level > 0) & (level < opening)]
        around = np.concatenate([lower, upper])
        shift = crystal.fits(filling, around, crystal.shifts)
    else:
        shift = crystal.fits(
            upper, lower, crystal.shifts if opening else crystal.shifts[:1]
        )
        if opening and (shift is None or shift.any()):
            # the plane next to the closed cut goes to other places
            first = level[level > half] < half + crystal.gap
            around = np.concatenate([lower, upper[~first]])
            shift = crystal.fits(upper[first], around, crystal.shifts)
    if shift is None:
        raise InvalidParameter(
            f"the Burgers vector {np.round(b, 3).tolist()} puts atoms of this crystal on "
            "each other: check its direction, sign and length, and the normal"
        )

    x = fold(system["positions"])
    level = (x - outline[0]) @ n
    u = _Field(fold, [outline], [b], nu)(x)

    def prism(low: float, high: float) -> np.ndarray:
        """The atoms from low to high above the cut that b takes into the loop."""
        mask = (level > low) & (level < high)
        slanted = x[mask] - np.outer(level[mask] / opening, b)
        mask[mask] = _within(slanted, outline, n)
        return mask

    if opening == 0:
        moved = system.with_columns(positions=system["positions"] + u)
        return _eased(moved, fold, [outline], b, crystal.closest)
    chosen = prism(0.0, opening) if opening > 0 else prism(-half, half)
    if not chosen.any():
        raise InvalidParameter("the loop is too small to contain an atom")
    if opening > 0:
        index = np.flatnonzero(chosen)
        added = system.gather(index)
        added = added.with_columns(positions=added["positions"] + u[index] - b + shift)
        moved = system.with_columns(positions=system["positions"] + u)
        return _eased(combine(moved, added), fold, [outline], b, crystal.closest)
    if shift.any():
        u[prism(half, half + crystal.gap)] += shift
    moved = system.with_columns(positions=system["positions"] + u)
    return _eased(moved.filter(~chosen), fold, [outline], b, crystal.closest)


def _facing(triangle: np.ndarray, point: np.ndarray) -> np.ndarray:
    """The triangle with its corners counterclockwise as seen from a point."""
    normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
    return triangle if normal @ (point - triangle[0]) > 0 else triangle[::-1]


def insert_stacking_fault_tetrahedron(
    system: System,
    size: int,
    *,
    normal: ArrayLike | None = None,
    center: ArrayLike | None = None,
    poisson: float = 1 / 3,
) -> System:
    """The fcc system with a stacking fault tetrahedron, made from a triangle of
    vacancies in a {111} plane.

    Parameters
    ----------
    system : System
        The atoms of an fcc crystal.
    size : int32
        Number of atoms along each side of the triangle, at least 2: size (size + 1) / 2
        atoms are removed.
    normal : array_like, optional
        (3,) float64 direction from the base to the apex, one of the <111> directions of
        the crystal. Default the one closest to z.
    center : array_like, optional
        (3,) float64 center of the tetrahedron in Å, moved to the closest place that
        the lattice allows. Default the center of the box.
    poisson : float64, optional
        Poisson's ratio, from -1 to below 0.5. Default 1/3.

    Returns
    -------
    System
        The other atoms in their order, displaced as isotropic elasticity predicts for
        the partial dislocations along the six edges. The box is unchanged.

    Raises
    ------
    InvalidParameter
        If the crystal at the center is not fcc, the tetrahedron is larger than the
        periodic box or reaches out of the crystal, or a value is not valid.
    """
    if isinstance(size, bool) or not isinstance(size, int | np.integer) or size < 2:
        raise InvalidParameter(f"size must be a whole number from 2, not {size!r}")
    nu = _check_poisson(poisson)
    box = system.box
    middle = _middle(box, center)
    wanted = None if normal is None else _direction("normal", normal)
    if len(system) < 14:
        raise InvalidParameter("the crystal is too small for a tetrahedron")
    positions = system["positions"]
    tree = _tree(positions, box)
    index, _ = _nearest(tree, middle[None], 1)
    atom = positions[index[0, 0]]
    others, distance = _nearest(tree, atom[None], 14)
    bonds = box.minimum_image(positions[others[0, 1:13]] - atom)
    bond = distance[0, 1:13].mean()
    # the twelve neighbors of fcc: pairs of opposite ones, four closer to each of them
    cosines = bonds @ bonds.T / bond**2
    if distance[0, 13] < 1.3 * bond or not np.allclose(
        np.sort(cosines, axis=1),
        [-1] + [-0.5] * 4 + [0] * 2 + [0.5] * 4 + [1],
        atol=0.1,
    ):
        raise InvalidParameter("the crystal at the center is not fcc")
    # the directions <111> lead to the middle of three neighbors of each other
    axes = np.array(
        [
            bonds[i] + bonds[j] + bonds[k]
            for i in range(12)
            for j in range(i)
            for k in range(j)
            if min(cosines[i, j], cosines[i, k], cosines[j, k]) > 0.3
        ]
    )
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    along = axes @ (np.array([0.0, 0.0, 1.0]) if wanted is None else wanted)
    n = axes[np.argmax(np.round(along, 6))]
    if wanted is not None and along.max() < np.cos(np.radians(2)):
        raise InvalidParameter("normal must be a <111> direction of the crystal")
    # the three edges that meet at the apex run down along neighbors
    down = bonds[bonds @ n < -0.5 * bond]
    spacing = -(down @ n).mean()
    side = size + 0.5  # the faces lie half way between planes of atoms
    sideways = down + spacing * n
    base = middle - 0.25 * side * spacing * n

    # the triangle of atoms that go, from the atom at its corner
    corner = base + (size - 1) * sideways[0]
    index, _ = _nearest(tree, corner[None], 1)
    corner = corner + box.minimum_image(positions[index[0]] - corner)[0]
    base = corner - (size - 1) * sideways[0]
    feet = base + side * sideways
    apex = base + side * spacing * n
    fold = _Fold(box, np.vstack([feet, apex]), "the tetrahedron")
    steps = sideways[1] - sideways[0], sideways[2] - sideways[0]
    sites = np.array(
        [
            corner + i * steps[0] + j * steps[1]
            for i in range(size)
            for j in range(size - i)
        ]
    )
    removed, distance = _nearest(tree, sites, 1)
    if distance.max() > 0.3 * bond or len(np.unique(removed)) != len(sites):
        raise InvalidParameter(
            "the tetrahedron does not fit into the crystal: it is too large, or the "
            "crystal is not perfect there"
        )

    # the inside sinks onto the base by one plane, a Frank loop, and glides over each
    # other face by the partial Burgers vector closest to that
    faces, shifts = [_facing(feet, apex)], [-spacing * n]
    for k in range(3):
        face = _facing(np.array([apex, feet[k - 1], feet[k - 2]]), feet[k])
        m = np.cross(face[1] - face[0], face[2] - face[0])
        m /= np.linalg.norm(m)
        steep = bonds[np.abs(bonds @ m) > 0.5 * bond]
        glides = steep - np.outer(steep @ m, m)
        glides = np.concatenate([glides, -glides])
        faces.append(face)
        shifts.append(glides[np.argmin(np.linalg.norm(glides - shifts[0], axis=1))])
    u = _Field(fold, faces, shifts, nu)(fold(positions))
    keep = np.ones(len(system), dtype=bool)
    keep[removed[:, 0]] = False
    moved = system.with_columns(positions=positions + u).filter(keep)
    return _eased(moved, fold, faces, shifts[0], bond)


def insert_particle(
    system: System,
    particle: System,
    center: ArrayLike | None = None,
    *,
    min_distance: float = 2.0,
) -> System:
    """The system with a particle of another crystal in it, such as a precipitate, in
    place of the atoms that were there.

    Parameters
    ----------
    system : System
        The atoms around the particle, and the box.
    particle : System
        The atoms of the particle, of any shape, in one piece; its box is not used.
    center : array_like, optional
        (3,) float64 point in Å where the mean position of the particle goes. Default
        the center of the box.
    min_distance : float64, optional
        Atoms of the system closer than this in Å to an atom of the particle are
        removed, and all inside its surface. Default 2.

    Returns
    -------
    System
        The remaining atoms of the system in their order, then the particle, both as
        they were, joined as by ``mdapy.transform.combine``.

    Raises
    ------
    InvalidParameter
        If the particle is empty or larger than the periodic box, or a value is not
        valid.
    """
    if not isinstance(particle, System) or not len(particle):
        raise InvalidParameter("particle must be a System with atoms")
    if not (np.ndim(min_distance) == 0 and 0 <= min_distance < np.inf):
        raise InvalidParameter(
            f"min_distance must not be negative, not {min_distance!r}"
        )
    box = system.box
    middle = _middle(box, center)
    placed = particle["positions"] - particle["positions"].mean(axis=0) + middle
    fold = _Fold(box, placed, "the particle")
    positions = system["positions"]
    removed = np.zeros(len(system), dtype=bool)
    if len(system):
        tree = _tree(placed, box)
        _, distance = _nearest(tree, positions, 1)
        removed = distance[:, 0] < min_distance
        # a dense particle has removed all inside it by now; an open one has holes
        open_to = np.flatnonzero(~removed & (distance[:, 0] < _PROBE))
        points = fold(positions[open_to])
        removed[open_to[_enclosed(placed, points)]] = True
    return combine(system.filter(~removed), particle.with_columns(positions=placed))


def _enclosed(atoms: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Whether each point is inside the surface of a particle."""
    # loaded here, as the analyses build on the crystals of this package
    from mdapy.analysis import SurfaceMesh

    nothing = np.zeros(len(points), dtype=bool)
    if len(atoms) < 4 or not len(points):
        return nothing
    low, high = atoms.min(axis=0) - 1, atoms.max(axis=0) + 1
    space = Box(np.diag(high - low), origin=low, pbc=False)
    mesh = SurfaceMesh(radius=_PROBE, smoothing=0).compute(System(atoms, space)).mesh
    if not len(mesh.faces):
        return nothing
    triangles = np.ascontiguousarray(mesh.vertices[mesh.faces])
    return _native.points_inside(triangles, np.ascontiguousarray(points)).astype(bool)
