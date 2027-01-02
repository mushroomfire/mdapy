# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Perfect crystals, along any crystal directions."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import gcd, sqrt

import numpy as np
import polars as pl

from mdapy._core import build as _native
from mdapy.core.box import Box
from mdapy.core.system import VECTOR, System
from mdapy.elements import ELEMENT_DTYPE
from mdapy.errors import InvalidParameter


@dataclass(frozen=True)
class _Structure:
    """A crystal structure: its cell, the fractional positions of its atoms,
    the sublattice of each, and the numbers of elements it takes."""

    hexagonal: bool
    basis: tuple[tuple[float, float, float], ...]
    sublattice: tuple[int, ...]
    elements: tuple[int, ...]
    c_ratio: float | None = None  # default c / a where a structure has a c
    tetragonal: bool = False


_T = 1 / 3
_FCC = ((0, 0, 0), (0.5, 0.5, 0), (0, 0.5, 0.5), (0.5, 0, 0.5))
_TETRAHEDRAL = ((0.25, 0.25, 0.25), (0.75, 0.75, 0.25), (0.75, 0.25, 0.75), (0.25, 0.75, 0.75))  # fmt: skip
_IDEAL = sqrt(8 / 3)
_BODY = ((0, 0, 0), (0.5, 0.5, 0.5))


def _centered(*points: tuple[float, float, float]) -> tuple:
    """The points and their images by the face centering."""
    return tuple(
        tuple((x + y) % 1 for x, y in zip(point, shift))
        for point in points
        for shift in _FCC
    )


# The Wyckoff sites are those of the Strukturbericht types, as in the AFLOW
# Encyclopedia of Crystallographic Prototypes (Mehl et al., Comput. Mater. Sci.
# 136, S1 (2017)). Where a site has a free parameter, it takes the value that
# makes the nearest neighbors of a kind equally far, which the tests check by the neighbor distances.
# Laves phases AB2: A on a diamond lattice (8a) and B on 16d of C15.
_DIAMOND = _centered((0, 0, 0), (0.75, 0.75, 0.75))
_PYROCHLORE = _centered(
    (0.375, 0.375, 0.375),
    (0.375, 0.125, 0.125),
    (0.125, 0.375, 0.125),
    (0.125, 0.125, 0.375),
)
# the oxygen of spinel, 32e with u = 1/4 (origin choice 2), a cubic close packing
_SPINEL_O = _centered(
    *[
        (x / 8, y / 8, z / 8)
        for x, y, z in (
            (1, 1, 1),
            (1, 1, 5),
            (1, 3, 3),
            (1, 3, 7),
            (3, 1, 3),
            (3, 1, 7),
            (3, 3, 1),
            (3, 3, 5),
        )
    ]
)
# 6h of P6_3/mmc at x = 5/6, z = 1/4
_KAGOME = (
    (5 / 6, 2 / 3, 0.25),
    (_T, 1 / 6, 0.25),
    (5 / 6, 1 / 6, 0.25),
    (1 / 6, _T, 0.75),
    (2 * _T, 5 / 6, 0.75),
    (1 / 6, 5 / 6, 0.75),
)


def _f_sites(z: float) -> tuple:
    """4f of P6_3/mmc."""
    return (
        (_T, 2 * _T, z),
        (2 * _T, _T, z + 0.5),
        (2 * _T, _T, 1 - z),
        (_T, 2 * _T, (0.5 - z) % 1),
    )


def _kinds(*counts: tuple[int, int]) -> tuple[int, ...]:
    """The sublattices of runs of atoms, as (sublattice, number)."""
    return tuple(kind for kind, number in counts for _ in range(number))


STRUCTURES = {
    "sc": _Structure(False, ((0, 0, 0),), (0,), (1,)),
    "bcc": _Structure(False, ((0, 0, 0), (0.5, 0.5, 0.5)), (0, 1), (1, 2)),
    "fcc": _Structure(False, _FCC, (0, 0, 1, 1), (1, 2)),
    "diamond": _Structure(False, _FCC + _TETRAHEDRAL, (0,) * 4 + (1,) * 4, (1, 2)),
    "cscl": _Structure(False, ((0, 0, 0), (0.5, 0.5, 0.5)), (0, 1), (2,)),
    "rocksalt": _Structure(
        False,
        _FCC + ((0.5, 0, 0), (0, 0.5, 0), (0, 0, 0.5), (0.5, 0.5, 0.5)),
        (0,) * 4 + (1,) * 4,
        (2,),
    ),
    "zincblende": _Structure(False, _FCC + _TETRAHEDRAL, (0,) * 4 + (1,) * 4, (2,)),
    "fluorite": _Structure(
        False,
        _FCC
        + tuple(
            (x, y, z) for z in (0.25, 0.75) for y in (0.25, 0.75) for x in (0.25, 0.75)
        ),
        (0,) * 4 + (1,) * 8,
        (2,),
    ),  # fmt: skip
    "l1_2": _Structure(
        False,
        ((0.5, 0.5, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (0, 0, 0)),
        (0, 0, 0, 1),
        (2,),
    ),  # fmt: skip
    "perovskite": _Structure(
        False,
        ((0.5, 0.5, 0.5), (0, 0, 0), (0.5, 0, 0), (0, 0.5, 0), (0, 0, 0.5)),
        (0, 1, 2, 2, 2),
        (3,),
    ),
    "d0_3": _Structure(
        False,
        _centered((0.5, 0.5, 0.5), (0.25, 0.25, 0.25), (0.75, 0.75, 0.75)) + _FCC,
        _kinds((0, 12), (1, 4)),
        (2,),
    ),
    "l2_1": _Structure(
        False,
        _centered((0.25, 0.25, 0.25), (0.75, 0.75, 0.75), (0.5, 0.5, 0.5)) + _FCC,
        _kinds((0, 8), (1, 4), (2, 4)),
        (3,),
    ),
    "a15": _Structure(
        False,
        (
            (0.25, 0, 0.5),
            (0.75, 0, 0.5),
            (0.5, 0.25, 0),
            (0.5, 0.75, 0),
            (0, 0.5, 0.25),
            (0, 0.5, 0.75),
        )
        + _BODY,
        _kinds((0, 6), (1, 2)),
        (2,),
    ),
    "c15": _Structure(False, _DIAMOND + _PYROCHLORE, _kinds((0, 8), (1, 16)), (2,)),
    "spinel": _Structure(
        False,
        _DIAMOND + _PYROCHLORE + _SPINEL_O,
        _kinds((0, 8), (1, 16), (2, 32)),
        (3,),
    ),
    "l1_0": _Structure(False, _FCC, (0, 0, 1, 1), (2,), 1.0, tetragonal=True),
    "d0_22": _Structure(
        False,
        (
            (0, 0, 0.5),
            (0.5, 0.5, 0),
            (0, 0.5, 0.25),
            (0.5, 0, 0.25),
            (0, 0.5, 0.75),
            (0.5, 0, 0.75),
        )
        + _BODY,
        _kinds((0, 6), (1, 2)),
        (2,),
        2.0,
        tetragonal=True,
    ),
    "bct": _Structure(False, _BODY, (0, 1), (1, 2), tetragonal=True),
    "hcp": _Structure(True, ((0, 0, 0), (_T, 2 * _T, 0.5)), (0, 1), (1, 2), _IDEAL),
    "wurtzite": _Structure(
        True,
        ((_T, 2 * _T, 0), (2 * _T, _T, 0.5), (_T, 2 * _T, 3 / 8), (2 * _T, _T, 7 / 8)),
        (0, 0, 1, 1),
        (1, 2),
        _IDEAL,
    ),
    "lonsdaleite": _Structure(
        True,
        ((_T, 2 * _T, 0), (2 * _T, _T, 0.5), (_T, 2 * _T, 3 / 8), (2 * _T, _T, 7 / 8)),
        (0, 0, 0, 0),
        (1,),
        _IDEAL,
    ),
    "graphite": _Structure(
        True,
        ((0, 0, 0), (0, 0, 0.5), (_T, 2 * _T, 0), (2 * _T, _T, 0.5)),
        (0, 1, 1, 0),  # both in each layer, unlike atoms above each other
        (1, 2),
    ),  # fmt: skip
    "graphene": _Structure(True, ((0, 0, 0), (_T, 2 * _T, 0)), (0, 1), (1, 2)),
    "d0_19": _Structure(
        True,
        _KAGOME + ((_T, 2 * _T, 0.25), (2 * _T, _T, 0.75)),
        _kinds((0, 6), (1, 2)),
        (2,),
        _IDEAL / 2,
    ),
    "c14": _Structure(
        True,
        _f_sites(1 / 16) + ((0, 0, 0), (0, 0, 0.5)) + _KAGOME,
        _kinds((0, 4), (1, 8)),
        (2,),
        _IDEAL,
    ),
    "c36": _Structure(
        True,
        ((0, 0, 3 / 32), (0, 0, 19 / 32), (0, 0, 29 / 32), (0, 0, 13 / 32))
        + _f_sites(27 / 32)
        + _f_sites(1 / 8)
        + ((0.5, 0, 0), (0, 0.5, 0), (0.5, 0.5, 0))
        + ((0.5, 0, 0.5), (0, 0.5, 0.5), (0.5, 0.5, 0.5))
        + ((1 / 6, _T, 0.25), (2 * _T, 5 / 6, 0.25), (1 / 6, 5 / 6, 0.25))
        + ((5 / 6, 2 * _T, 0.75), (_T, 1 / 6, 0.75), (5 / 6, 1 / 6, 0.75)),
        _kinds((0, 8), (1, 16)),
        (2,),
        2 * _IDEAL,
    ),
    "nias": _Structure(
        True,
        ((0, 0, 0), (0, 0, 0.5), (_T, 2 * _T, 0.25), (2 * _T, _T, 0.75)),
        (0, 0, 1, 1),
        (2,),
        _IDEAL,
    ),
    "omega": _Structure(
        True,
        ((0, 0, 0), (_T, 2 * _T, 0.5), (2 * _T, _T, 0.5)),
        (0, 1, 1),
        (1, 2),
        sqrt(3 / 8),
    ),
}


def _cell(structure: _Structure, a: float, c: float) -> np.ndarray:
    """The lattice vectors of the conventional cell, as rows."""
    if structure.hexagonal:
        return np.array([[a, 0, 0], [-0.5 * a, 0.5 * sqrt(3) * a, 0], [0, 0, c]])
    if structure.tetragonal:
        return np.diag([a, a, c])
    return a * np.eye(3)


def _directions(orientation: Sequence[Sequence[int]], hexagonal: bool) -> np.ndarray:
    """(3, 3) integer directions in units of the cell vectors, each reduced
    to coprime integers; four-index hexagonal directions [hkil] become
    [2h + k, h + 2k, l]."""
    try:
        rows = [tuple(direction) for direction in orientation]
    except TypeError:
        rows = []
    if len(rows) != 3:
        raise InvalidParameter("orientation must be three directions")
    directions = []
    for row in rows:
        try:
            values = np.array(row, dtype=float)
        except (TypeError, ValueError):
            raise InvalidParameter(f"{row!r} is not a direction of integers") from None
        if values.ndim != 1 or not np.array_equal(values, np.round(values)):
            raise InvalidParameter(f"{row!r} is not a direction of integers")
        v = [int(x) for x in values]
        if hexagonal and len(v) == 4:
            h, k, i, w = v
            if h + k + i != 0:
                raise InvalidParameter(f"the direction {row!r} needs h + k + i = 0")
            v = [2 * h + k, h + 2 * k, w]
        elif len(v) != 3:
            kind = "three or four" if hexagonal else "three"
            raise InvalidParameter(f"a direction has {kind} indices, not {row!r}")
        divisor = gcd(*map(abs, v))
        if divisor == 0:
            raise InvalidParameter("a direction must not be zero")
        directions.append([x // divisor for x in v])
    return np.array(directions, dtype=float)


def _is_translation(
    shift: np.ndarray,
    basis: np.ndarray,
    sublattice: np.ndarray,
    tolerance: float = 1e-8,
) -> bool:
    """Whether a shift, in fractional coordinates of the cell, maps every
    atom onto an atom of the same sublattice."""
    moved = basis + shift
    difference = moved[:, None, :] - basis[None, :, :]
    same = (np.abs(difference - np.round(difference)) < tolerance).all(axis=2)
    return bool((same & (sublattice[:, None] == sublattice[None, :])).any(axis=1).all())


def _oriented(
    cell: np.ndarray,
    basis: np.ndarray,
    sublattice: np.ndarray,
    directions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cell spanned by the shortest translations along the directions:
    its vectors as rows, and the fractional positions and sublattices of the
    atoms inside it."""
    vectors = directions @ cell
    if abs(np.linalg.det(vectors)) < 1e-9 * np.linalg.norm(vectors) ** 3:
        raise InvalidParameter("the directions must be linearly independent")
    for k in range(3):
        # the shortest translation along the direction
        for parts in range(12, 1, -1):
            if _is_translation(directions[k] / parts, basis, sublattice):
                vectors[k] /= parts
                break
    # the lattice points of the cells around the new one, kept inside it
    inverse = np.linalg.inv(vectors)
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    span = corners @ vectors @ np.linalg.inv(cell)
    low = np.floor(span.min(axis=0)) - 1
    high = np.ceil(span.max(axis=0)) + 1
    cells = np.stack(
        np.meshgrid(
            *[np.arange(lo, hi + 1) for lo, hi in zip(low, high)], indexing="ij"
        ),
        -1,
    ).reshape(-1, 1, 3)
    fractional = ((cells + basis) @ cell @ inverse).reshape(-1, 3)
    kinds = np.broadcast_to(sublattice, cells.shape[:1] + sublattice.shape).reshape(-1)
    inside = ((fractional > -1e-9) & (fractional < 1 - 1e-9)).all(axis=1)
    fractional = np.clip(fractional[inside], 0.0, None)
    kinds = kinds[inside]
    expected = round(abs(np.linalg.det(vectors) / np.linalg.det(cell)) * len(basis))
    if len(fractional) != expected:  # pragma: no cover - a guard on the geometry
        raise RuntimeError(f"found {len(fractional)} atoms instead of {expected}")
    return vectors, fractional, kinds


def _upright(vectors: np.ndarray) -> np.ndarray:
    """Lattice vectors of the same lengths and angles with the first along x
    and the second in the xy plane, right-handed."""
    a, b, c = np.linalg.norm(vectors, axis=1)
    cos_gamma = vectors[0] @ vectors[1] / (a * b)
    cos_beta = vectors[0] @ vectors[2] / (a * c)
    cos_alpha = vectors[1] @ vectors[2] / (b * c)
    sin_gamma = sqrt(1 - cos_gamma**2)
    upright = np.zeros((3, 3))
    upright[0, 0] = a
    upright[1, :2] = b * cos_gamma, b * sin_gamma
    upright[2, 0] = c * cos_beta
    upright[2, 1] = c * (cos_alpha - cos_beta * cos_gamma) / sin_gamma
    upright[2, 2] = sqrt(max(c * c - upright[2, 0] ** 2 - upright[2, 1] ** 2, 0.0))
    upright[np.abs(upright) < 1e-12 * max(a, b, c)] = 0.0
    return upright


def _positive(x: object) -> bool:
    """Whether x is a positive number, not text or a bool."""
    return (
        isinstance(x, (int, float, np.integer, np.floating))
        and not isinstance(x, bool)
        and bool(x > 0)
    )


def build_crystal(
    structure: str,
    a: float,
    *,
    c: float | None = None,
    elements: str | Sequence[str] = "X",
    orientation: Sequence[Sequence[int]] | None = None,
    repeat: Sequence[int] = (1, 1, 1),
) -> System:
    """A perfect crystal in a periodic box, optionally along chosen crystal
    directions.

    Parameters
    ----------
    structure : str
        One of ``mdapy.build.STRUCTURES``: "sc", "bcc", "fcc", "diamond",
        "cscl", "rocksalt", "zincblende", "fluorite", "l1_2", "perovskite",
        "d0_3", "l2_1", "a15", "c15", "spinel", "l1_0", "d0_22", "bct",
        "hcp", "wurtzite", "lonsdaleite", "graphite", "graphene", "d0_19",
        "c14", "c36", "nias" or "omega".
    a : float64
        Lattice constant in Å.
    c : float64, optional
        Lattice constant c of a tetragonal or hexagonal structure in Å; by
        default the ideal value of the structure, and needed for bct,
        graphite and graphene.
    elements : str or sequence of str, optional
        The element of every atom, or of each sublattice of the structure.
        Default "X".
    orientation : sequence of three directions, optional
        The crystal directions along the three box vectors: [hkl] in the
        cubic cell, orthogonal; or [uvw] in the tetragonal cell and [uvw] or
        [hkil] in the hexagonal cell, linearly independent. Default the cell
        itself.
    repeat : int32 or sequence of 3 int32, optional
        Number of periods along each box vector, or along all three.
        Default (1, 1, 1).

    Returns
    -------
    System
        The crystal, ordered by z, then y, then x.
    """
    if structure not in STRUCTURES:
        raise InvalidParameter(
            f"structure must be one of {tuple(STRUCTURES)}, not {structure!r}"
        )
    kind = STRUCTURES[structure]
    if not _positive(a):
        raise InvalidParameter(f"a must be a positive number, not {a!r}")
    cubic = not (kind.hexagonal or kind.tetragonal)
    if not cubic:
        if c is None and kind.c_ratio is None:
            raise InvalidParameter(f"{structure} needs c")
        c = kind.c_ratio * a if c is None else c
        if not _positive(c):
            raise InvalidParameter(f"c must be a positive number, not {c!r}")
    elif c is not None:
        raise InvalidParameter("c is for tetragonal and hexagonal structures only")
    names = (elements,) if isinstance(elements, str) else tuple(elements)
    allowed = sorted({1, *kind.elements})
    if len(names) not in allowed:
        raise InvalidParameter(
            f"{structure} takes {' or '.join(map(str, allowed))} elements, "
            f"not {len(names)}"
        )
    counts = np.array(repeat)
    if counts.ndim == 0:  # the same along every vector, as replicate
        counts = np.full(3, counts)
    if (
        counts.shape != (3,)
        or not np.issubdtype(counts.dtype, np.integer)
        or (counts < 1).any()
    ):
        raise InvalidParameter(
            f"repeat must be a positive integer or three, not {repeat!r}"
        )

    cell = _cell(kind, a, c)
    basis = np.array(kind.basis, dtype=float)
    sublattice = (
        np.array(kind.sublattice) if len(names) > 1 else np.zeros(len(basis), int)
    )
    if orientation is None:
        vectors, fractional, kinds = cell, basis, sublattice
    else:
        directions = _directions(orientation, kind.hexagonal)
        if cubic:
            products = directions @ directions.T
            if np.abs(products - np.diag(np.diag(products))).max() > 0:
                raise InvalidParameter(
                    f"the directions of a cubic crystal must be orthogonal, not "
                    f"{directions.astype(int).tolist()}"
                )
        vectors, fractional, kinds = _oriented(cell, basis, sublattice, directions)
        vectors = _upright(vectors)
    try:
        symbols = pl.Series(names, dtype=pl.String).cast(ELEMENT_DTYPE)
    except pl.exceptions.InvalidOperationError:
        raise InvalidParameter(f"unknown element in {names}") from None
    plane_rows, row_atoms, order = _in_order(fractional)
    positions, kind = _native.fill_crystal(
        counts.astype(np.int64),
        vectors,
        plane_rows,
        row_atoms,
        fractional[order],
        kinds[order],
    )
    table = pl.DataFrame(
        {
            "positions": pl.Series(positions, dtype=VECTOR),
            "element": symbols.new_from_index(0, len(kind))
            if len(names) == 1
            else symbols.gather(kind),
        }
    )
    return System(table=table, box=Box(vectors * counts[:, None]))


def _in_order(fractional: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The atoms of a cell by plane along the third vector, then by row along
    the first vector, the rows of a plane by the second vector: the rows of
    each plane and the atoms of each row, both as offsets, and the atoms in
    that order. With the first vector along x and the second in the xy plane,
    a crystal is then by z, then y, then x."""
    planes = np.round(fractional, 9)  # the same plane within rounding
    plane_rows, row_atoms, order = [0], [0], []
    for c in np.unique(planes[:, 2]):
        on = planes[:, 2] == c
        for b in np.unique(planes[on, 1]):
            row = np.flatnonzero(on & (planes[:, 1] == b))
            order.extend(row[np.argsort(planes[row, 0], kind="stable")])
            row_atoms.append(len(order))
        plane_rows.append(len(row_atoms) - 1)
    return (
        np.array(plane_rows, dtype=np.int64),
        np.array(row_atoms, dtype=np.int64),
        np.array(order, dtype=np.int64),
    )
