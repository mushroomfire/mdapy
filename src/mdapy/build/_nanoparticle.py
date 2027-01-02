# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Nanoparticles and nanowires: shapes cut out of a crystal by planes."""

from collections.abc import Mapping, Sequence
from math import gcd, pi

import numpy as np
import polars as pl

from mdapy.build._crystal import _directions, _is_translation, _positive
from mdapy.core.box import Box
from mdapy.core.system import VECTOR, System
from mdapy.elements import ELEMENT_DTYPE
from mdapy.errors import InvalidParameter

_SYMPREC = 1e-3  # Å, how far an atom may be from its symmetry image


class WulffShape:
    """The shape of a crystal of the least surface energy for its volume, by
    the Wulff construction, and the particles cut out of the crystal with it.

    Parameters
    ----------
    crystal : System
        A unit cell of the crystal, periodic along all three box vectors, such
        as the conventional cell of `build_crystal`. The Miller indices are in
        its box vectors.
    surface_energies : mapping
        The surface energy of each plane, keyed by its Miller indices (h, k, l),
        or (h, k, i, l) in a hexagonal cell, in any one unit. Every plane
        equivalent to it by the point group of the crystal has the same energy.

    Attributes
    ----------
    miller : numpy.ndarray
        (F, 3) int32, the Miller indices of all the planes, the equivalent ones
        included. A plane may be absent from the shape.
    energies : numpy.ndarray
        (F,) float64, the surface energy of each plane.
    area_fractions : numpy.ndarray
        (F,) float64, the share of the surface that lies on each plane, 0 for
        a plane that is absent.
    family_fractions : dict
        The share of the surface of each key of surface_energies with all the
        planes equivalent to it.
    mean_energy : float64
        The surface energy averaged over the surface, in the unit given.

    Raises
    ------
    InvalidParameter
        If the crystal is not a periodic cell, an index is not integers or all
        zero, an energy is not positive, two equivalent planes have different
        energies, or the planes do not close the shape.
    """

    def __init__(
        self,
        crystal: System,
        surface_energies: Mapping[Sequence[int], float],
    ) -> None:
        self._cell = _Cell(crystal)
        miller, normals, energies, family, keys = self._cell.planes(surface_energies)
        volume, areas, radius = _polyhedron(normals, energies)
        self.miller = miller
        self.energies = energies
        self.area_fractions = areas / areas.sum()
        self.family_fractions = {
            key: float(self.area_fractions[family == i].sum())
            for i, key in enumerate(keys)
        }
        self.mean_energy = float(self.area_fractions @ energies)
        self._normals = normals
        # of the shape whose planes are at the distances of the energies
        self._volume = volume
        self._area = areas.sum()
        self._radius = radius
        for array in (self.miller, self.energies, self.area_fractions):
            array.setflags(write=False)

    def surface_area(self, diameter: float) -> float:
        """The surface area of the shape of a diameter.

        Parameters
        ----------
        diameter : float64
            The diameter in Å of the sphere of the same volume as the shape.

        Returns
        -------
        float64
            The area in Å².
        """
        return float(self._area * self._scale(diameter) ** 2)

    def particle(
        self,
        *,
        diameter: float | None = None,
        atoms: int | None = None,
        center: Sequence[float] | None = None,
        vacuum: float = 10.0,
    ) -> System:
        """A particle of the shape cut out of the crystal, of a diameter or of
        a number of atoms.

        Parameters
        ----------
        diameter : float64, optional
            The diameter in Å of the sphere of the same volume as the shape.
            The particle has the atoms inside that shape or on its planes.
        atoms : int32, optional
            Instead of diameter, the number of atoms wanted. The particle has
            the nearest number that the shape can have around the center.
        center : (3,) float64, optional
            The center of the shape, in fractional coordinates of the cell.
            Default the first atom of the crystal.
        vacuum : float64, optional
            The box is this much wider than the particle along x, y and z, in
            Å. Default 10.

        Returns
        -------
        System
            The particle in the middle of a box periodic in no direction, with
            the columns of the crystal, ordered by z, then y, then x.

        Raises
        ------
        InvalidParameter
            If not exactly one of diameter and atoms is given, it is not
            positive, the particle would have no atom, or center or vacuum is
            invalid.
        """
        if (diameter is None) == (atoms is None):
            raise InvalidParameter("give either diameter or atoms")
        _check_vacuum(vacuum)
        cell = self._cell
        origin = cell.center(center)
        if diameter is not None:
            scale = self._scale(diameter)
        else:
            if (
                not isinstance(atoms, (int, np.integer))
                or isinstance(atoms, bool)
                or atoms < 1
            ):
                raise InvalidParameter(
                    f"atoms must be a positive integer, not {atoms!r}"
                )
            scale = (atoms * cell.volume / len(cell.basis) / self._volume) ** (1 / 3)
        reach = 1.2 * scale + cell.spacing / self.energies.min()
        while True:
            radius = reach * self._radius
            positions, index = cell.atoms_around(
                origin, np.full(3, -radius), np.full(3, radius), np.eye(3)
            )
            # the scale at which the shape reaches each atom
            needed = np.full(len(positions), -np.inf)
            for normal, energy in zip(self._normals, self.energies):
                np.maximum(needed, positions @ normal / energy, out=needed)
            if atoms is None or (needed <= reach).sum() > 1.2 * atoms + 10:
                break
            reach *= 1.5  # pragma: no cover - the first reach is generous
        if atoms is not None:
            order = np.sort(needed[needed <= reach])
            # the numbers of atoms a shape can have: atoms reached at once
            ends = np.flatnonzero(np.diff(order) > 1e-8 * scale) + 1
            ends = np.append(ends, len(order))
            scale = order[ends[np.argmin(np.abs(ends - atoms))] - 1]
        inside = needed <= scale * (1 + 1e-8)
        if not inside.any():
            raise InvalidParameter(f"no atom lies in a shape of diameter {diameter}")
        positions = positions[inside]
        size = np.ptp(positions, axis=0) + vacuum
        positions += size / 2 - 0.5 * (positions.max(axis=0) + positions.min(axis=0))
        return cell.system(positions, index[inside], Box(size, pbc=(False,) * 3))

    def _scale(self, diameter: float) -> float:
        """The factor on the energies that gives the planes' distances in Å of
        the shape of a diameter."""
        if not _positive(diameter):
            raise InvalidParameter(
                f"diameter must be a positive number, not {diameter!r}"
            )
        return (pi * diameter**3 / 6 / self._volume) ** (1 / 3)


def build_nanowire(
    crystal: System,
    direction: Sequence[int],
    diameter: float,
    *,
    sides: int | None = None,
    surface_energies: Mapping[Sequence[int], float] | None = None,
    center: Sequence[float] | None = None,
    vacuum: float = 10.0,
) -> System:
    """A wire cut out of a crystal, endless along a crystal direction, with a
    round, polygonal or Wulff cross-section.

    Parameters
    ----------
    crystal : System
        A unit cell of the crystal, periodic along all three box vectors.
    direction : sequence of int32
        The direction [uvw] of the axis in the box vectors of the crystal, or
        [uvtw] in a hexagonal cell.
    diameter : float64
        The diameter in Å of the circle of the same area as the cross-section.
    sides : int32, optional
        The cross-section is a regular polygon of this many sides, one of them
        normal to x. Default a circle.
    surface_energies : mapping, optional
        The cross-section is the Wulff shape in two dimensions of these planes,
        as in `WulffShape`. Only the planes that contain the axis count.
    center : (3,) float64, optional
        A point on the axis, in fractional coordinates of the cell. Default the
        first atom of the crystal.
    vacuum : float64, optional
        The box is this much wider than the wire along x and y, in Å.
        Default 10.

    Returns
    -------
    System
        One period of the wire, its axis along z in the middle of the box,
        periodic along z only, with the columns of the crystal, ordered by z,
        then y, then x. The x axis is the first box vector of the crystal seen
        along the wire, or the second if the first is the axis.

    Raises
    ------
    InvalidParameter
        If both sides and surface_energies are given, a value is invalid, the
        planes that contain the axis do not close the cross-section, or the
        wire would have no atom.
    """
    cell = _Cell(crystal)
    if sides is not None and surface_energies is not None:
        raise InvalidParameter("give sides or surface_energies, not both")
    if not _positive(diameter):
        raise InvalidParameter(f"diameter must be a positive number, not {diameter!r}")
    _check_vacuum(vacuum)
    vector = cell.translation(direction)
    period = np.linalg.norm(vector)
    axis = vector / period
    for first in cell.matrix[:2]:
        across = first - (first @ axis) * axis
        if np.linalg.norm(across) > 1e-6 * np.linalg.norm(first):
            break
    across /= np.linalg.norm(across)
    frame = np.array([across, np.cross(axis, across), axis])  # rows: x, y, z

    if sides is None and surface_energies is None:
        normals = None
        radius = diameter / 2
    else:
        if surface_energies is None:
            if not isinstance(sides, (int, np.integer)) or sides < 3:
                raise InvalidParameter(f"sides must be at least 3, not {sides!r}")
            angle = 2 * pi * np.arange(sides) / sides
            normals = np.column_stack([np.cos(angle), np.sin(angle), 0 * angle])
            distances = np.ones(sides)
        else:
            _, normals, distances, _, _ = cell.planes(surface_energies)
            normals = normals @ frame.T
            contains = np.abs(normals[:, 2]) < 1e-8
            normals, distances = normals[contains], distances[contains]
            normals[:, 2] = 0.0
        # a prism of height 2: its volume is twice the area of its section
        ends = np.array([[0, 0, 1.0], [0, 0, -1.0]])
        volume, _, corner = _polyhedron(
            np.concatenate([normals, ends]), np.append(distances, [1.0, 1.0])
        )
        scale = np.sqrt(pi * diameter**2 / 4 / (volume / 2))
        distances = distances * scale
        # the corners of the prism are at height 1, those of the section at 0
        radius = scale * np.sqrt(corner**2 - 1)

    positions, index = cell.atoms_around(
        cell.center(center),
        np.array([-radius, -radius, 0.0]),
        np.array([radius, radius, period]),
        frame,
    )
    height = positions[:, 2] / period
    inside = (height > -1e-7) & (height < 1 - 1e-7)
    if normals is None:
        inside &= np.hypot(positions[:, 0], positions[:, 1]) <= radius * (1 + 1e-8)
    else:
        for normal, distance in zip(normals, distances):
            inside &= positions @ normal <= distance * (1 + 1e-8)
    if not inside.any():
        raise InvalidParameter(f"no atom lies in a wire of diameter {diameter}")
    positions = positions[inside]
    positions[:, 2] = np.maximum(positions[:, 2], 0.0)
    width = np.ptp(positions[:, :2], axis=0) + vacuum
    middle = 0.5 * (positions[:, :2].max(axis=0) + positions[:, :2].min(axis=0))
    positions[:, :2] += width / 2 - middle
    box = Box(np.append(width, period), pbc=(False, False, True))
    return cell.system(positions, index[inside], box)


def build_icosahedron(
    shells: int, bond: float, *, element: str = "X", vacuum: float = 10.0
) -> System:
    """A Mackay icosahedron: one atom and closed icosahedral shells around it,
    of 13, 55, 147, 309, ... atoms.

    Parameters
    ----------
    shells : int32
        Number of shells around the central atom, at least 1.
    bond : float64
        Distance in Å between neighboring atoms of a shell. Neighbors of
        successive shells are 4.9 % closer.
    element : str, optional
        The element of every atom. Default "X".
    vacuum : float64, optional
        The box is this much wider than the particle along x, y and z, in Å.
        Default 10.

    Returns
    -------
    System
        The particle in the middle of a box periodic in no direction, the
        central atom first and then shell after shell.

    Raises
    ------
    InvalidParameter
        If shells is below 1, the bond is not positive, the element is unknown
        or the vacuum is negative.
    """
    if not isinstance(shells, (int, np.integer)) or shells < 1:
        raise InvalidParameter(f"shells must be a positive integer, not {shells!r}")
    if not _positive(bond):
        raise InvalidParameter(f"bond must be a positive number, not {bond!r}")
    _check_vacuum(vacuum)
    try:
        symbol = pl.Series([element], dtype=pl.String).cast(ELEMENT_DTYPE)
    except (pl.exceptions.InvalidOperationError, TypeError):
        raise InvalidParameter(f"unknown element {element!r}") from None
    golden = (1 + 5**0.5) / 2
    # the 12 vertices of an icosahedron of edge 2, and its 20 faces
    corners = np.array(
        [
            np.roll((0.0, a, b * golden), turn)
            for turn in range(3)
            for a in (-1, 1)
            for b in (-1, 1)
        ]
    )
    edge = np.isclose(np.linalg.norm(corners[:, None] - corners[None], axis=2), 2)
    faces = [
        (i, j, k)
        for i in range(12)
        for j in range(i + 1, 12)
        for k in range(j + 1, 12)
        if edge[i, j] and edge[j, k] and edge[i, k]
    ]
    layers = [np.zeros((1, 3))]
    for n in range(1, shells + 1):
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        on = i + j <= n
        weights = np.column_stack([i[on], j[on], n - i[on] - j[on]])
        points = np.concatenate([weights @ corners[list(face)] for face in faces])
        _, first = np.unique(np.round(points, 6), axis=0, return_index=True)
        layers.append(points[np.sort(first)])  # edges and corners once
    positions = np.concatenate(layers) * (bond / 2)
    size = np.ptp(positions, axis=0) + vacuum
    table = pl.DataFrame(
        {
            "positions": pl.Series(positions + size / 2, dtype=VECTOR),
            "element": symbol.new_from_index(0, len(positions)),
        }
    )
    return System(table=table, box=Box(size, pbc=(False,) * 3))


def _check_vacuum(vacuum: float) -> None:
    if not (vacuum >= 0 and np.isfinite(vacuum)):
        raise InvalidParameter(f"vacuum must not be negative, not {vacuum!r}")


class _Cell:
    """The unit cell of a crystal: its lattice, its atoms and their
    symmetry."""

    def __init__(self, crystal: System) -> None:
        if not all(crystal.box.pbc) or len(crystal) == 0:
            raise InvalidParameter(
                "the crystal must be a cell periodic along a, b and c"
            )
        self.table = crystal.table
        self.matrix = np.array(crystal.box.matrix)
        self.volume = abs(np.linalg.det(self.matrix))
        # a distance of the order of the spacing of the atoms
        self.spacing = (self.volume / len(crystal)) ** (1 / 3)
        self.basis = crystal.box.to_fractional(crystal["positions"]) % 1.0
        self.kinds = np.zeros(len(crystal), int)
        for name in ("type", "element"):
            if name in self.table.columns:
                values = self.table[name].to_numpy()
                self.kinds = np.unique(values, return_inverse=True)[1].reshape(-1)

    def center(self, center: Sequence[float] | None) -> np.ndarray:
        """The Cartesian point of a center in fractional coordinates."""
        if center is None:
            return self.basis[0] @ self.matrix
        point = np.array(center, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise InvalidParameter(f"center must be three numbers, not {center!r}")
        return point @ self.matrix

    def atoms_around(
        self,
        origin: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        frame: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The atoms of all cells that reach the block from low to high around
        origin, its edges along the rows of frame: their positions in that
        frame relative to origin, and the atom of the cell each one is."""
        corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        points = (low + corners * (high - low)) @ frame + origin
        fractional = points @ np.linalg.inv(self.matrix)
        first = np.floor(fractional.min(axis=0)) - 1
        last = np.ceil(fractional.max(axis=0)) + 1
        cells = np.stack(
            np.meshgrid(
                *[np.arange(a, b + 1) for a, b in zip(first, last)], indexing="ij"
            ),
            -1,
        ).reshape(-1, 1, 3)
        positions = (cells + self.basis).reshape(-1, 3) @ self.matrix - origin
        index = np.tile(np.arange(len(self.basis)), len(cells))
        positions = positions @ frame.T
        near = ((positions > low - 1e-3) & (positions < high + 1e-3)).all(axis=1)
        return positions[near], index[near]

    def system(self, positions: np.ndarray, index: np.ndarray, box: Box) -> System:
        """The atoms at positions, each with the columns of its atom of the
        cell, ordered by z, then y, then x."""
        rounded = np.round(positions, 6)
        order = np.lexsort(rounded.T)
        table = self.table.drop("image", strict=False)[index[order]]
        table = table.with_columns(
            pl.Series("positions", positions[order], dtype=VECTOR)
        )
        return System(table=table, box=box)

    def translation(self, direction: Sequence[int]) -> np.ndarray:
        """The shortest translation of the crystal along a direction."""
        hexagonal = self._hexagonal()
        one = _directions([direction] * 3, hexagonal)[0]
        for parts in range(12, 1, -1):
            if _is_translation(one / parts, self.basis, self.kinds, 1e-4):
                one = one / parts
                break
        return one @ self.matrix

    def _hexagonal(self) -> bool:
        """Whether a and b are as long as each other at 120 degrees."""
        a, b = self.matrix[:2]
        length = np.linalg.norm(a)
        return bool(
            abs(np.linalg.norm(b) - length) < 1e-3
            and abs(a @ b / length**2 + 0.5) < 1e-3
        )

    def rotations(self) -> np.ndarray:
        """(R, 3, 3) the rotations and reflections of the point group, acting
        on Cartesian vectors."""
        import spglib  # loaded when used, so importing MDAPY stays quick

        cell = (self.matrix, self.basis, self.kinds + 1)
        primitive = spglib.standardize_cell(
            cell, to_primitive=True, no_idealize=True, symprec=_SYMPREC
        )
        symmetry = primitive and spglib.get_symmetry(primitive, symprec=_SYMPREC)
        if not symmetry:  # pragma: no cover - spglib fails on overlapping atoms
            raise InvalidParameter("spglib finds no symmetry of the crystal")
        lattice = primitive[0].T
        rotations = lattice @ symmetry["rotations"] @ np.linalg.inv(lattice)
        _, first = np.unique(np.round(rotations, 6), axis=0, return_index=True)
        return rotations[first]

    def planes(
        self, surface_energies: Mapping[Sequence[int], float]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple]]:
        """All planes equivalent to those of surface_energies: their Miller
        indices, unit normals, energies and which key each comes from, and the
        keys."""
        if not isinstance(surface_energies, Mapping) or not surface_energies:
            raise InvalidParameter(
                "surface_energies must be a dict {(h, k, l): energy}"
            )
        rotations = self.rotations()
        hexagonal = self._hexagonal()
        reciprocal = np.linalg.inv(self.matrix)  # columns, without 2 pi
        miller, normals, energies, family, keys = [], [], [], [], []
        for key, energy in surface_energies.items():
            plane = _plane(key, hexagonal)
            if not _positive(energy) or not np.isfinite(energy):
                raise InvalidParameter(
                    f"the surface energy of {key!r} must be positive, not {energy!r}"
                )
            normal = reciprocal @ plane
            length = np.linalg.norm(normal)
            images = rotations @ (normal / length)
            _, first = np.unique(np.round(images, 6), axis=0, return_index=True)
            for image in images[np.sort(first)]:
                same = [
                    i
                    for i, other in enumerate(normals)
                    if np.dot(other, image) > 1 - 1e-8
                ]
                if same:
                    if abs(energies[same[0]] - energy) > 1e-12 * energy:
                        raise InvalidParameter(
                            f"the plane {key!r} is equivalent to {keys[family[same[0]]]!r} "
                            "but has another energy"
                        )
                    continue
                normals.append(image)
                miller.append(_indices(self.matrix @ image * length))
                energies.append(float(energy))
                family.append(len(keys))
            keys.append(tuple(key))
        return (
            np.array(miller, dtype=np.int32),
            np.array(normals),
            np.array(energies),
            np.array(family),
            keys,
        )


def _plane(key: Sequence[int], hexagonal: bool) -> np.ndarray:
    """The three Miller indices of a plane given by three, or four."""
    try:
        values = np.array(key, dtype=float)
    except (TypeError, ValueError):
        raise InvalidParameter(f"{key!r} is not a plane of Miller indices") from None
    if values.ndim != 1 or not np.array_equal(values, np.round(values)):
        raise InvalidParameter(f"{key!r} is not a plane of Miller indices")
    if hexagonal and len(values) == 4:
        if values[:3].sum() != 0:
            raise InvalidParameter(f"the plane {key!r} needs h + k + i = 0")
        values = values[[0, 1, 3]]
    if len(values) != 3 or not values.any():
        raise InvalidParameter(f"{key!r} is not a plane of Miller indices")
    return values


def _indices(plane: np.ndarray) -> list[int]:
    """The smallest integers in the ratio of plane."""
    for multiple in range(1, 25):  # a repeated cell gives fractions
        scaled = plane * multiple
        if np.abs(scaled - np.round(scaled)).max() < 1e-5:
            break
    whole = [int(x) for x in np.round(scaled)]
    divisor = gcd(*map(abs, whole))
    return [x // divisor for x in whole]


def _polyhedron(
    normals: np.ndarray, distances: np.ndarray
) -> tuple[float, np.ndarray, float]:
    """The convex polyhedron of the points x with normals @ x <= distances:
    its volume, the area of the face on each plane, and the largest distance
    of a corner from the origin. It is found from the points where three
    planes meet."""
    size = distances.max()
    # a far cube, which a closed shape does not touch
    normals = np.concatenate([normals, np.eye(3), -np.eye(3)])
    distances = np.append(distances / size, np.full(6, 1e4))
    count = len(normals)
    corners = []
    for i in range(count - 2):
        j, k = np.triu_indices(count - i - 1, 1)
        j, k = j + i + 1, k + i + 1
        jk = np.cross(normals[j], normals[k])
        determinant = jk @ normals[i]
        meet = np.abs(determinant) > 1e-9
        j, k, jk, determinant = j[meet], k[meet], jk[meet], determinant[meet]
        points = (
            distances[i] * jk
            + distances[j, None] * np.cross(normals[k], normals[i])
            + distances[k, None] * np.cross(normals[i], normals[j])
        ) / determinant[:, None]
        inside = (points @ normals.T <= distances + 1e-8).all(axis=1)
        corners.append(points[inside])
    corners = np.concatenate(corners)
    if np.abs(corners).max() > 1e3:
        raise InvalidParameter(
            "the planes do not close the shape: give planes on all sides"
        )
    _, first = np.unique(np.round(corners, 7), axis=0, return_index=True)
    corners = corners[first]
    areas = np.zeros(count - 6)
    for i in range(count - 6):
        face = corners[np.abs(corners @ normals[i] - distances[i]) < 1e-7]
        if len(face) < 3:
            continue
        face = face - face.mean(axis=0)
        u = face[np.argmax(np.linalg.norm(face, axis=1))]
        u = u / np.linalg.norm(u)
        v = np.cross(normals[i], u)
        face = face[np.argsort(np.arctan2(face @ v, face @ u))]
        areas[i] = (
            0.5 * np.cross(face, np.roll(face, -1, axis=0)).sum(axis=0) @ normals[i]
        )
    areas[areas < 1e-9] = 0.0
    volume = areas @ distances[:-6] / 3
    radius = np.linalg.norm(corners, axis=1).max()
    return float(volume * size**3), areas * size**2, float(radius * size)
