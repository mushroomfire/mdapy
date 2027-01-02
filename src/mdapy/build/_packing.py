# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Molecules packed into a box or a part of it without overlaps."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import ArrayLike

from mdapy._core import build as _native
from mdapy._core import neighbor as _search
from mdapy.build._defects import _axis
from mdapy.build._molecules import build_molecule
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.core.threads import _native_token
from mdapy.core.topology import KINDS, Topology
from mdapy.elements import atomic_masses
from mdapy.errors import InvalidParameter
from mdapy.transform._combine import combine
from mdapy.transform._periodic import unwrap

_AVOGADRO = 6.02214076e23
# random points that measure a volume: some _SPACING Å apart, about _POINTS at most
_SPACING = 0.4
_POINTS = 1_000_000
# places tried for the molecules that find no room, at least
_PLACES = 1000
# what does not go with the atoms of a molecule to its copies
_NOT_CARRIED = (
    "velocities",
    "forces",
    "id",
    "image",
    "molecule",
    "atomic_energies",
    "atomic_virials",
)


def _point(center: ArrayLike) -> np.ndarray:
    values = np.asarray(center, dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise InvalidParameter(f"center must be three numbers, not {center!r}")
    return values


def _radius(radius: float) -> float:
    if not (np.ndim(radius) == 0 and 0 < radius < np.inf):
        raise InvalidParameter(f"radius must be positive, not {radius!r}")
    return float(radius)


def _spans(box: Box, low: np.ndarray, high: np.ndarray, what: str) -> np.ndarray:
    """(3, 2) a region from low to high along the normals of the faces, as fractions of
    the box: clipped by the walls, and no longer than a period."""
    spans = (np.stack([low, high], axis=1) - _walls(box)[:, None]) / box.thickness[
        :, None
    ]
    length = spans[:, 1] - spans[:, 0]
    if (box.pbc & (length > 1 + 1e-9)).any():
        raise InvalidParameter(
            f"{what} is larger than the periodic box and would overlap its own image"
        )
    return np.where(box.pbc[:, None], spans, np.clip(spans, 0.0, 1.0))


def _normals(box: Box) -> np.ndarray:
    """(3, 3) the unit normals of the faces that do not hold each box vector."""
    return box.inverse.T * box.thickness[:, None]


def _walls(box: Box) -> np.ndarray:
    """(3,) the lower faces of the box along their normals."""
    return _normals(box) @ box.origin


@dataclass(frozen=True)
class Sphere:
    """A sphere, or all that is outside it, for ``pack_molecules``.

    Parameters
    ----------
    center : array_like
        (3,) float64 center in Å.
    radius : float64
        Radius in Å.
    outside : bool, optional
        Whether the region is what is outside the sphere and its periodic images.
        Default False.
    """

    center: ArrayLike
    radius: float
    outside: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "center", tuple(_point(self.center).tolist()))
        object.__setattr__(self, "radius", _radius(self.radius))

    def _placed(self, box: Box) -> tuple[tuple, np.ndarray]:
        """The numbers of the region for the kernel, and its span in the box."""
        middle = _normals(box) @ self.center
        spans = _spans(box, middle - self.radius, middle + self.radius, "the sphere")
        zero = np.zeros(3)
        center = np.array(self.center)
        return (1, self.outside, center, zero, 2, self.radius), spans


@dataclass(frozen=True)
class Cylinder:
    """A cylinder through the whole box, or all that is outside it, for
    ``pack_molecules``.

    Parameters
    ----------
    center : array_like
        (3,) float64 point on the axis in Å.
    radius : float64
        Radius in Å.
    axis : int32 or str, optional
        The box vector along the cylinder: x, y, z or 0, 1, 2. Default z.
    outside : bool, optional
        Whether the region is what is outside the cylinder and its periodic images.
        Default False.
    """

    center: ArrayLike
    radius: float
    axis: int | str = "z"
    outside: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "center", tuple(_point(self.center).tolist()))
        object.__setattr__(self, "radius", _radius(self.radius))
        _axis(self.axis)

    def _placed(self, box: Box) -> tuple[tuple, np.ndarray]:
        k = _axis(self.axis)
        middle = _normals(box) @ self.center
        low, high = middle - self.radius, middle + self.radius
        low[k] = _walls(box)[k]
        high[k] = low[k] + box.thickness[k]
        spans = _spans(box, low, high, "the cylinder")
        center = np.array(self.center)
        return (2, self.outside, center, np.zeros(3), k, self.radius), spans


@dataclass(frozen=True)
class Block:
    """A part of the box between planes parallel to its faces, or all that is outside
    it, for ``pack_molecules``.

    Parameters
    ----------
    x, y, z : sequence of float64, optional
        The lowest and the highest coordinate in Å; None for a face of the box in
        place of a number, or for both. In a triclinic box, the coordinates are
        measured along the normals of the faces.
    outside : bool, optional
        Whether the region is what is outside the block and its periodic images.
        Default False.
    """

    x: Sequence[float | None] | None = None
    y: Sequence[float | None] | None = None
    z: Sequence[float | None] | None = None
    outside: bool = False

    def __post_init__(self) -> None:
        for name in "xyz":
            given = getattr(self, name)
            if given is None:
                continue
            try:
                low, high = (None if v is None else float(v) for v in given)
            except (TypeError, ValueError):
                raise InvalidParameter(
                    f"{name} must be the lowest and the highest coordinate, "
                    f"not {given!r}"
                ) from None
            if None not in (low, high) and not low < high:
                raise InvalidParameter(f"{name} must rise from {low:g} to {high:g}")
            object.__setattr__(self, name, (low, high))

    def _placed(self, box: Box) -> tuple[tuple, np.ndarray]:
        low = _walls(box)
        high = low + box.thickness
        for k, given in enumerate((self.x, self.y, self.z)):
            if given is not None:
                low[k] = low[k] if given[0] is None else given[0]
                high[k] = high[k] if given[1] is None else given[1]
        if not (low < high).all():
            raise InvalidParameter("the block lies outside the box")
        return (3, self.outside, low, high, 2, 0.0), _spans(box, low, high, "the block")


class _Room:
    """Where the centers of molecules may be: in the region, and no closer than the
    tolerance to a fixed atom."""

    def __init__(
        self,
        box: Box,
        region: Sphere | Cylinder | Block | None,
        fixed: np.ndarray,
        tolerance: float,
    ) -> None:
        whole = np.array([[0.0, 1.0]] * 3)
        numbers, spans = (0, False, np.zeros(3), np.zeros(3), 2, 0.0), whole
        if region is not None:
            numbers, spans = region._placed(box)
            if region.outside:
                spans = whole
        frame = [np.ascontiguousarray(a) for a in (box.matrix, box.origin, box.pbc)]
        self.box, self.tolerance = box, tolerance
        self.everywhere = region is None and len(fixed) == 0
        self.space = _native.packing_space(*frame, *numbers)
        self.tree = _search.KdTree(fixed, *frame) if len(fixed) else None
        self.low, self.length = spans[:, 0], spans[:, 1] - spans[:, 0]
        self.volume = box.volume * float(self.length.prod())
        if not (self.length > 0).all():
            raise InvalidParameter("the region lies outside the box")

    def points(self, spacing: float, rng: np.random.Generator) -> tuple:
        """The free ones of random points, and how many were drawn: eight in each cell
        of a grid, which spreads them evenly. With one in each cell, the grid would
        show in the structure factor of the packed molecules."""
        cells = np.ceil(self.length * self.box.thickness / (2 * spacing)).astype(int)
        cells = np.maximum(cells, 1)
        grid = np.stack(np.indices(tuple(cells)).reshape(3, -1), axis=1)
        grid = np.repeat(grid, 8, axis=0)
        fractions = self.low + (grid + rng.random(grid.shape)) / cells * self.length
        points = self.box.to_cartesian(fractions)
        points = points[self.space.holds(points).astype(bool)]
        if self.tree is not None and len(points):
            distance = self.tree.nearest(points, 1)[2][:, 0]
            points = points[distance >= self.tolerance]
        return points, len(grid)

    def free_volume(self) -> float:
        """The free volume in Å^3, the same for every seed."""
        if self.everywhere:
            return self.volume
        spacing = max(_SPACING, (self.volume / _POINTS) ** (1 / 3))
        points, drawn = self.points(spacing, np.random.default_rng(0))
        return self.volume * len(points) / drawn

    def places(self, count: int, rng: np.random.Generator) -> np.ndarray:
        """At least count free points, as few more as the grid allows."""
        spacing = (self.volume / count) ** (1 / 3)
        for _ in range(100):
            points, _ = self.points(spacing, rng)
            if len(points) >= count:
                return points
            # as many as the share of free points asks for, or a little more
            share = max(len(points), 0.1 * count) / count
            spacing *= min(0.98, share ** (1 / 3))
            if self.volume / spacing**3 > 20 * _POINTS + 100 * count:
                break
        raise InvalidParameter("the region has no room for the molecules")


def _prepared(molecule: str | System) -> System:
    """A molecule to copy: its atoms about their center, without what belongs to where
    it came from."""
    if isinstance(molecule, str):
        molecule = build_molecule(molecule)
    if not isinstance(molecule, System):
        raise InvalidParameter(
            f"a molecule is a name or a System, not {type(molecule).__name__}"
        )
    if len(molecule) == 0:
        raise InvalidParameter("a molecule needs atoms")
    if "image" in molecule.table.columns:
        molecule = unwrap(molecule)
    topology = molecule.topology
    if topology is not None and len(topology.bonds):
        i, j = topology.bonds["atoms"].to_numpy().T
        bonds = molecule["positions"][j] - molecule["positions"][i]
        if not np.allclose(molecule.box.minimum_image(bonds), bonds):
            raise InvalidParameter(
                "the box cuts a bond of the molecule: put the molecule in one piece first"
            )
    positions = molecule["positions"]
    dropped = [c for c in _NOT_CARRIED if c in molecule.table.columns]
    return System(
        table=molecule.table.drop(dropped), box=molecule.box, topology=topology
    ).with_columns(positions=positions - positions.mean(axis=0))


def _mass(molecule: System) -> float:
    """The mass of a molecule in atomic mass units."""
    table = molecule.table
    if "mass" in table.columns:
        masses = table["mass"].to_numpy()
    elif "element" in table.columns and not (table["element"] == "X").any():
        masses = atomic_masses(table["element"].to_list())
    else:
        raise InvalidParameter(
            "a density needs the elements or the masses of the atoms"
        )
    return float(np.sum(masses))


def _copies(molecule: System, count: int, box: Box) -> System:
    """Molecules numbered from 1, with the topology of each."""
    n = len(molecule)
    topology = None
    if molecule.topology is not None:
        tables = {}
        for kind, terms in molecule.topology.tables().items():
            atoms = terms["atoms"].to_numpy() + n * np.arange(count)[:, None, None]
            tables[kind] = terms[np.tile(np.arange(len(terms)), count)].with_columns(
                pl.Series(
                    "atoms",
                    atoms.reshape(-1, KINDS[kind]),
                    dtype=pl.Array(pl.Int64, KINDS[kind]),
                )
            )
        topology = Topology(**tables)
    return System(
        table=molecule.table[np.tile(np.arange(n), count)], box=box, topology=topology
    ).with_columns(molecule=np.repeat(np.arange(1, count + 1), n))


def _numbered_on(kinds: list[System], fixed: System | None) -> list[System]:
    """The molecules with the types of their terms, and of their atoms where any has
    them, numbered on from kind to kind and from the fixed atoms: a force field tells
    apart the same bond in two molecules."""
    typed = any("type" in kind.table.columns for kind in kinds)
    used = dict.fromkeys(KINDS, 0)
    atoms = 0
    if fixed is not None:
        if fixed.topology is not None:
            for name, terms in fixed.topology.tables().items():
                used[name] = terms["type"].max() or 0
        if "type" in fixed.table.columns:
            atoms = fixed.table["type"].max() or 0
    result = []
    for kind in kinds:
        if typed:
            if "type" in kind.table.columns:
                types = kind.table["type"].to_numpy()
            elif "element" in kind.table.columns:
                numbers: dict[str, int] = {}
                types = np.array(
                    [
                        numbers.setdefault(element, len(numbers) + 1)
                        for element in kind.table["element"].to_list()
                    ]
                )
            else:
                types = np.ones(len(kind), dtype=np.int64)
            kind = kind.with_columns(type=(types + atoms).astype(np.int32))
            atoms = int(kind.table["type"].max())
        if kind.topology is not None:
            tables = {
                name: terms.with_columns(pl.col("type") + used[name])
                for name, terms in kind.topology.tables().items()
            }
            for name, terms in tables.items():
                used[name] = terms["type"].max() or used[name]
            kind = kind.with_topology(Topology(**tables))
        result.append(kind)
    return result


def _numbers(
    molecules: list[System],
    counts: int | Sequence[int] | None,
    density: float | None,
    fractions: Sequence[float] | None,
    room: _Room,
) -> np.ndarray:
    """The number of molecules of each kind."""
    kinds = len(molecules)
    if (counts is None) == (density is None):
        raise InvalidParameter("give either counts or density")
    if counts is not None:
        if fractions is not None:
            raise InvalidParameter("fractions go with density, not with counts")
        given = np.atleast_1d(np.asarray(counts))
        if given.dtype.kind not in "iu" or given.shape != (kinds,) or (given < 1).any():
            raise InvalidParameter(
                f"counts must be a whole number of at least 1 for each of the {kinds} "
                f"kinds of molecules, not {counts!r}"
            )
        return given.astype(np.int64)
    if not (np.ndim(density) == 0 and 0 < density < np.inf):
        raise InvalidParameter(f"density must be positive, not {density!r}")
    if fractions is None:
        if kinds > 1:
            raise InvalidParameter(
                "the density of several kinds of molecules needs their fractions"
            )
        fractions = [1.0]
    share = np.asarray(fractions, dtype=float)
    if share.shape != (kinds,) or not ((share > 0) & np.isfinite(share)).all():
        raise InvalidParameter(
            f"fractions must be a positive number for each of the {kinds} kinds"
        )
    share = share / share.sum()
    mass = float(share @ [_mass(m) for m in molecules]) / _AVOGADRO  # g of a molecule
    total = round(density * room.free_volume() * 1e-24 / mass)
    exact = share * total
    numbers = np.floor(exact).astype(np.int64)
    left = total - numbers.sum()
    numbers[np.argsort(-(exact - numbers), kind="stable")[:left]] += 1
    if (numbers < 1).any():
        raise InvalidParameter(
            f"this density gives {total} molecules, too few for one of each kind"
        )
    return numbers


def pack_molecules(
    into: System | Box | ArrayLike,
    molecules: str | System | Sequence[str | System],
    counts: int | Sequence[int] | None = None,
    *,
    density: float | None = None,
    fractions: Sequence[float] | None = None,
    region: Sphere | Cylinder | Block | None = None,
    tolerance: float = 2.0,
    seed: int | np.random.Generator | None = None,
    progress: Any = None,
    cancel: Any = None,
) -> System:
    """Molecules at random places in random orientations, without overlaps: a liquid, a
    mixture, or a solvent around other atoms. The molecules are rigid, and no potential
    is used.

    Parameters
    ----------
    into : System, Box or array_like
        The box to fill, or a system whose atoms stay where they are and whose box is
        filled around them.
    molecules : str or System, or a sequence of them
        The kinds of molecules: names of ``build_molecule``, or systems with the atoms
        of one molecule. Columns such as charges and the topology are kept.
    counts : int32 or sequence of int32, optional
        The number of molecules of each kind. Give either this or ``density``.
    density : float64, optional
        The mass of the packed molecules over the free volume, in g/cm³. The
        free volume is the part of the region at least ``tolerance`` from every atom
        of ``into``.
    fractions : sequence of float64, optional
        With ``density``, the share of each kind in the number of molecules,
        normalized to sum to 1. Needed for more than one kind.
    region : Sphere, Cylinder or Block, optional
        Where all atoms of the molecules lie. Default the whole box.
    tolerance : float64, optional
        The smallest distance in Å between atoms of different molecules, and
        between molecules and the atoms of ``into``. Default 2.0.
    seed : int64 or numpy.random.Generator, optional
        Seed of the random places and orientations.
    progress : callable, optional
        ``progress(done, total)`` with the number of molecules without an overlap.
    cancel : CancelToken, optional
        Token that stops the packing from another thread.

    Returns
    -------
    System
        The atoms of ``into`` first, unchanged, then the molecules, kind after kind,
        wrapped into the box, with the ``molecule`` number of each atom, its
        ``image`` flags and the topology. The types of the bonds and the other terms
        are numbered on from kind to kind, and so are the types of the atoms where a
        kind has them.

    Raises
    ------
    InvalidParameter
        If the molecules do not fit, with the number that did; for a region outside the
        box or larger than a periodic one, a box thinner than the tolerance, and
        for values that do not belong together.
    """
    fixed = into if isinstance(into, System) else None
    box = into.box if fixed is not None else into
    if not isinstance(box, Box):
        box = Box(box)
    if region is not None and not isinstance(region, (Sphere, Cylinder, Block)):
        raise InvalidParameter("region must be a Sphere, a Cylinder or a Block")
    if not (np.ndim(tolerance) == 0 and 0 < tolerance < np.inf):
        raise InvalidParameter(f"tolerance must be positive, not {tolerance!r}")
    tolerance = float(tolerance)
    if (box.thickness[box.pbc] < tolerance).any():
        raise InvalidParameter("the periodic box is thinner than the tolerance")
    if isinstance(molecules, (str, System)):
        molecules = [molecules]
    kinds = [_prepared(molecule) for molecule in molecules]
    if not kinds:
        raise InvalidParameter("give at least one kind of molecule")
    held = np.zeros((0, 3)) if fixed is None else fixed["positions"]
    held = np.ascontiguousarray(held)
    room = _Room(box, region, held, tolerance)
    numbers = _numbers(kinds, counts, density, fractions, room)
    total = int(numbers.sum())
    # one atom of each molecule alone: balls of this size in the densest packing
    widths = room.length * box.thickness + tolerance
    most = int(np.prod(widths / box.thickness) * box.volume * np.sqrt(2) / tolerance**3)
    if total > most:
        raise InvalidParameter(
            f"{total} molecules cannot fit: at a tolerance of {tolerance:g} Å there is "
            f"room for {most} atoms at most"
        )
    rng = np.random.default_rng(seed)
    places = room.places(total, rng)
    centers = places[rng.permutation(len(places))[:total]]
    turns = rng.normal(size=(total, 4))
    turns /= np.linalg.norm(turns, axis=1, keepdims=True)
    sizes = np.repeat([len(kind) for kind in kinds], numbers)
    local = [np.tile(kind["positions"], (n, 1)) for kind, n in zip(kinds, numbers)]
    positions, fitted = _native.pack(
        np.concatenate([[0], np.cumsum(sizes)]),
        np.concatenate(local),
        centers,
        turns,
        held,
        room.places(max(2 * total, _PLACES), rng),
        room.space,
        tolerance,
        int(rng.integers(2**63)),
        progress,
        _native_token(cancel),
    )
    if fitted < total:
        raise InvalidParameter(
            f"room was found for only {fitted} of the {total} molecules: pack fewer of "
            f"them or at a lower density, in a larger region or with a tolerance "
            f"below {tolerance:g} Å"
        )
    packed = None
    for kind, n in zip(_numbered_on(kinds, fixed), numbers):
        copies = _copies(kind, int(n), box)
        packed = copies if packed is None else combine(packed, copies)
    wrapped, image = box.wrap(positions)
    packed = packed.with_columns(positions=wrapped, image=image)
    return packed if fixed is None else combine(fixed, packed)
