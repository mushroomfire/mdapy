# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Force constants of a crystal in a supercell, and the FORCE_CONSTANTS files
of phonopy."""

import os
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from mdapy._core import neighbor as _search
from mdapy.analysis._symmetry import _different, _symmetry
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import FileFormatError, InvalidParameter
from mdapy.properties._clusters import (
    _cluster_design,
    _cluster_values,
    _clusters,
    _lookup,
    _operations,
    _orthogonal,
    _pair_images,
    _pair_table,
)
from mdapy.properties._fourth_order import _WHOLE, FourthOrder
from mdapy.properties._phonons import (
    Phonons,
    _cell_of,
    _kept,
    _kinds,
    _lattice_points,
    _masses,
    _moves,
    _sheet_supercell,
    _supercell,
    _supercell_matrix,
    _translated,
)
from mdapy.properties._sheets import _in_periodic_box, _is_sheet

# how far in Å an atom may be from the image of another under a translation
# of the crystal
_TOLERANCE = 1e-3
# the most memory in bytes that the basis of a fit may take
_MEMORY = 2e9
# singular values of a fit below this fraction of the largest are zero: far
# above rounding, far below those of displacements that determine the fit
_RANK = 1e-10
# the numbers of a block of a FORCE_CONSTANTS_3RD: its index, the places of two
# cells, three atoms, and 27 force constants with their three axes
_NUMBERS = 1 + 6 + 3 + 27 * 4
# the axes of the components of a flat third order tensor, counted from 1
_AXES = np.stack(np.unravel_index(np.arange(27), (3, 3, 3)), -1) + 1


@dataclass(frozen=True, eq=False, repr=False)
class ForceConstants:
    """Second order, and third and fourth order, force constants of a crystal
    in a supercell.

    Parameters
    ----------
    cell : System
        The cell of the crystal, periodic in every direction, or of a sheet,
        periodic along two vectors in the x-y plane and not along a third
        along z.
    supercell : int32 or array_like
        Repeats of the cell along its vectors, one or three, or a (3, 3)
        integer matrix whose rows times the vectors of the cell are the
        vectors of the supercell; a sheet repeats along its plane only.
    second : array_like of float64
        (n, n S, 3, 3) second derivatives of the energy in eV/Å² with respect
        to the positions of each atom of the cell and of each atom of the
        supercell, which holds S cells, each with the atoms of the cell in
        their order, the first cell that of the cell itself, as the
        ``force_constants`` of ``Phonons``.
    third : array_like of float64, optional
        (n, n S, n S, 3, 3, 3) third derivatives of the energy in eV/Å³ with
        respect to the positions of each atom of the cell and of two atoms
        of the supercell, the atoms as for second. Default None.
    fourth : FourthOrder, optional
        The fourth order force constants of the cell. Default None.
    supercell_second : int32 or array_like, optional
        The supercell of second alone, if it is not that of third. Default
        None, which means supercell.

    Attributes
    ----------
    cell : System
        The cell of the crystal.
    supercell : numpy.ndarray
        (3, 3) int64 matrix of the supercell; read-only.
    supercell_second : numpy.ndarray
        (3, 3) int64 matrix of the supercell of the second order force
        constants, supercell unless given; read-only.
    second : numpy.ndarray
        (n, n S, 3, 3) float64 second order force constants in eV/Å²;
        read-only.
    third : numpy.ndarray or None
        (n, n S, n S, 3, 3, 3) float64 third order force constants in eV/Å³,
        or None; read-only.
    fourth : FourthOrder or None
        The fourth order force constants in eV/Å⁴, or None.
    cutoff : float64 or None
        The cutoff in Å of a fit by ``force_constants`` beyond which the
        force constants are zero; None for every pair of the supercell, or
        not a fit.
    parameters : int64 or None
        The number of free force constants that symmetry and the sum rule
        leave, of a fit by ``force_constants``; None otherwise.
    cutoff_third : float64 or None
        The cutoff in Å of the third order force constants of a fit by
        ``force_constants``: those of three atoms each no farther from the
        others; None otherwise.
    parameters_third : int64 or None
        The number of free third order force constants of a fit; None
        otherwise.
    cutoff_fourth : float64 or None
        The cutoff in Å of the fourth order force constants of a fit by
        ``force_constants``, for four atoms; None otherwise.
    parameters_fourth : int64 or None
        The number of free fourth order force constants of a fit; None
        otherwise.
    error : float64 or None
        The relative error of the forces of a fit by ``force_constants``:
        the norm of the forces less those of the force constants over the
        norm of the forces; None otherwise.

    Raises
    ------
    InvalidParameter
        If the box is neither periodic nor that of a sheet, there are no
        atoms, a supercell is not positive integers or a matrix of them
        with a positive determinant, second or third is not of the shape of
        the cell and the supercell or not finite, third would take more
        than 2 GB, or fourth is not that of a cell of these vectors with so
        many atoms.
    """

    cell: System
    supercell: np.ndarray
    second: np.ndarray
    third: np.ndarray | None = None
    fourth: FourthOrder | None = field(default=None, kw_only=True)
    supercell_second: np.ndarray | None = field(default=None, kw_only=True)
    cutoff: float | None = field(default=None, init=False)
    parameters: int | None = field(default=None, init=False)
    cutoff_third: float | None = field(default=None, init=False)
    parameters_third: int | None = field(default=None, init=False)
    cutoff_fourth: float | None = field(default=None, init=False)
    parameters_fourth: int | None = field(default=None, init=False)
    error: float | None = field(default=None, init=False)

    def __post_init__(self):
        matrix = _matrix(self.cell, self.supercell)
        n, size = len(self.cell), round(np.linalg.det(matrix))
        larger = matrix
        if self.supercell_second is not None:
            larger = _matrix(self.cell, self.supercell_second)
            larger.flags.writeable = False
        cells = round(np.linalg.det(larger))
        second = np.array(self.second, dtype=float)
        if second.shape != (n, n * cells, 3, 3):
            raise InvalidParameter(
                f"second must be of shape {(n, n * cells, 3, 3)} for {n} atoms in "
                f"a supercell of {cells} cells, not {second.shape}"
            )
        if not np.isfinite(second).all():
            raise InvalidParameter("second must be finite")
        matrix.flags.writeable = False
        second.flags.writeable = False
        object.__setattr__(self, "supercell", matrix)
        object.__setattr__(self, "supercell_second", larger)
        object.__setattr__(self, "second", second)
        if self.third is not None:
            count = n * size
            shape = (n, count, count, 3, 3, 3)
            if n * count * count * 27 * 8 > _MEMORY:
                raise InvalidParameter(
                    f"third order force constants of {shape} take "
                    f"{n * count * count * 27 * 8 / 1e9:.0f} GB: too many"
                )
            third = np.array(self.third, dtype=float)
            if third.shape != shape:
                raise InvalidParameter(
                    f"third must be of shape {shape}, not {third.shape}"
                )
            if not np.isfinite(third).all():
                raise InvalidParameter("third must be finite")
            third.flags.writeable = False
            object.__setattr__(self, "third", third)
        if self.fourth is not None and not (
            isinstance(self.fourth, FourthOrder)
            and _same_cell(self.fourth.cell, self.cell)
        ):
            raise InvalidParameter("fourth must be a FourthOrder of the same cell")

    def __repr__(self) -> str:
        cells = round(np.linalg.det(self.supercell_second))
        atoms = f"{len(self.cell)} atom" + ("s" if len(self.cell) > 1 else "")
        return f"ForceConstants({atoms}, supercell of {cells} cells)"

    def phonons(self) -> Phonons:
        """The harmonic phonons of these force constants.

        Returns
        -------
        Phonons
            Frequencies, polarization vectors, band structures, densities of
            states and thermal properties, as ``phonons`` gives them.

        Raises
        ------
        InvalidParameter
            If an atom of the cell has neither element nor mass.
        """
        return Phonons(
            self.cell, self.supercell_second, self.second, _masses(self.cell)
        )

    def with_second(self, other: "ForceConstants | Phonons") -> "ForceConstants":
        """These force constants with the second order of others, such as
        those of a larger supercell.

        Parameters
        ----------
        other : ForceConstants or Phonons
            Second order force constants of the same cell in any supercell.

        Returns
        -------
        ForceConstants
            The second order force constants of other in its supercell,
            ``supercell_second``, with its ``cutoff`` and ``parameters``, and
            the third and fourth order of these, with the error of their fit.

        Raises
        ------
        InvalidParameter
            If other is neither, or not of the same cell.
        """
        if isinstance(other, Phonons):
            second, supercell = other.force_constants, other.supercell
        elif isinstance(other, ForceConstants):
            second, supercell = other.second, other.supercell_second
        else:
            raise InvalidParameter(
                f"with_second needs ForceConstants or Phonons, not {type(other).__name__}"
            )
        if not _same_cell(other.cell, self.cell):
            raise InvalidParameter(
                "the second order force constants must be those of the same cell, "
                "its atoms in the same order"
            )
        result = ForceConstants(
            self.cell,
            self.supercell,
            second,
            self.third,
            fourth=self.fourth,
            supercell_second=supercell,
        )
        for name in (
            "cutoff_third",
            "parameters_third",
            "cutoff_fourth",
            "parameters_fourth",
            "error",
        ):
            object.__setattr__(result, name, getattr(self, name))
        for name in ("cutoff", "parameters"):
            object.__setattr__(result, name, getattr(other, name, None))
        return result

    def write(self, path: str | os.PathLike, *, full: bool = False) -> None:
        """Writes the second order force constants in the format of phonopy's
        FORCE_CONSTANTS, in its order of the atoms of the supercell.

        Parameters
        ----------
        path : str or path-like
            The file.
        full : bool, optional
            Write the force constants of every atom of the supercell, which
            phonopy reads whatever its primitive cell; otherwise those of the
            atoms of the cell, which phonopy reads when its primitive cell is
            the cell. Default False.
        """
        n, matrix = len(self.cell), self.supercell_second
        size = round(np.linalg.det(matrix))
        ours = _phonopy_atoms(matrix, n)  # mdapy's atom of each of phonopy's
        if full:
            repeats = _lattice_points(matrix)
            # the cell of each atom of the supercell, seen from each cell
            apart = _cell_of(repeats[None, :, :] - repeats[:, None, :], matrix)
            columns = (apart[:, :, None] * n + np.arange(n)).reshape(size, -1)
            rows = ours // n, ours % n  # the cell and the atom of each row
            constants = self.second[rows[1][:, None], columns[rows[0]][:, ours]]
            labels = np.arange(n * size)
        else:
            constants = self.second[:, ours]
            labels = np.arange(n) * size
        lines = [f"{len(labels):4d} {n * size:4d}"]
        for label, block in zip(labels, constants):
            for j, tensor in enumerate(block):
                lines.append(f"{label + 1} {j + 1}")
                lines.extend(
                    f"{x:22.15f}{y:22.15f}{z:22.15f}" for x, y, z in tensor.tolist()
                )
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")

    def write_third(self, path: str | os.PathLike) -> None:
        """Writes the third order force constants in the format of the
        FORCE_CONSTANTS_3RD of ShengBTE, those of three atoms that are not all
        zero, the second and the third atom at their places nearest to the
        first.

        Parameters
        ----------
        path : str or path-like
            The file.

        Raises
        ------
        InvalidParameter
            If there are no third order force constants.
        """
        if self.third is None:
            raise InvalidParameter("there are no third order force constants to write")
        n, vectors = len(self.cell), self.cell.box.matrix
        (a, b, c), cell_b, cell_c = _third_places(self)
        axes = "\n".join(" ".join(map(str, row)) + " %23.16e" for row in _AXES.tolist())
        place = " ".join(["%.16e"] * 3)
        block = f"\n%d\n{place}\n{place}\n%d %d %d\n{axes}\n"
        places = np.hstack([cell_b @ vectors, cell_c @ vectors])
        atoms = np.column_stack([a, b % n, c % n]) + 1
        with open(path, "w") as f:
            f.write(f"{len(a)}\n")
            for i in range(len(a)):
                values = self.third[a[i], b[i], c[i]].ravel().tolist()
                f.write(
                    block % (i + 1, *places[i].tolist(), *atoms[i].tolist(), *values)
                )


def _third_places(
    constants: ForceConstants,
) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
    """The sets of three atoms whose third order force constants are not zero:
    the atom of the cell and the two of the supercell, and (T, 3) each the
    lattice vectors from the cell of the first to those of the other two, in
    units of the cell, at their places nearest to the first."""
    cell, n = constants.cell, len(constants.cell)
    big = _supercell(cell, constants.supercell)
    a, b, c = np.nonzero((constants.third != 0).any(axis=(3, 4, 5)))
    positions = big["positions"]
    to_cell = np.linalg.inv(cell.box.matrix)

    def cells(other: np.ndarray) -> np.ndarray:
        apart = big.box.minimum_image(positions[other] - positions[a])
        inside = positions[other % n] - positions[a]
        return np.round((apart - inside) @ to_cell).astype(np.int64)

    return (a, b, c), cells(b), cells(c)


def _same_cell(a: System, b: System) -> bool:
    """Whether two cells have the same vectors and atoms, to the digits of a
    file."""
    if len(a) != len(b) or not np.allclose(a.box.matrix, b.box.matrix, atol=1e-4):
        return False
    apart = b.box.minimum_image(
        (a["positions"] - a.box.origin) - (b["positions"] - b.box.origin)
    )
    if (np.linalg.norm(apart, axis=1) > _TOLERANCE).any():
        return False
    # numbers of kinds are those of one system: the names are compared
    return all(
        (a.table[column].to_numpy() == b.table[column].to_numpy()).all()
        for column in ("element", "type")
        if column in a.table.columns and column in b.table.columns
    )


def _matrix(cell: System, supercell: int | ArrayLike) -> np.ndarray:
    """The (3, 3) int64 matrix of a supercell of the cell."""
    if len(cell) == 0:
        raise InvalidParameter(
            "force constants need a box periodic in every direction with atoms"
        )
    if _is_sheet(cell.box, "force constants"):
        return _sheet_supercell(supercell).astype(np.int64)
    return _supercell_matrix(supercell).astype(np.int64)


def _phonopy_atoms(matrix: np.ndarray, n: int) -> np.ndarray:
    """(n S,) the atom of mdapy's supercell that is each atom of phonopy's:
    phonopy orders the atoms by the atom of the cell, and the cells by the
    lattice points of the smallest box of whole cells around the supercell,
    the first vector fastest, each copy of a cell in the supercell where it
    first comes."""
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    frame = np.ptp(corners @ matrix, axis=0)
    c, b, a = np.meshgrid(*(np.arange(f) for f in frame[::-1]), indexing="ij")
    cells = _cell_of(np.c_[a.ravel(), b.ravel(), c.ravel()], matrix)
    _, first = np.unique(cells, return_index=True)
    order = cells[np.sort(first)]
    return (order[None, :] * n + np.arange(n)[:, None]).reshape(-1)


def _shifted(big: System, shift: np.ndarray, kinds: np.ndarray) -> np.ndarray | None:
    """(N,) the atom of the supercell at each atom moved by shift, or None
    if the shift does not map the crystal onto itself."""
    box = big.box
    positions = np.ascontiguousarray(box.wrap(big["positions"])[0])
    tree = _search.KdTree(
        positions,
        np.ascontiguousarray(box.matrix),
        np.ascontiguousarray(box.origin),
        np.ascontiguousarray(box.pbc),
    )
    image, _, distance = tree.nearest(np.ascontiguousarray(positions + shift), 1)
    image = image[:, 0].astype(np.int64)
    if distance.max() > _TOLERANCE or (kinds[image] != kinds).any():
        return None
    return image


def read_force_constants(
    path: str | os.PathLike, cell: System, supercell: int | ArrayLike
) -> ForceConstants:
    """Force constants from a file in the format of phonopy's
    FORCE_CONSTANTS.

    Parameters
    ----------
    path : str or path-like
        The file, in eV/Å², such as one phonopy wrote from a calculation with
        VASP.
    cell : System
        The unit cell of phonopy's calculation, its atoms in its order.
    supercell : int32 or array_like
        Repeats of the cell along its vectors, one or three, or a (3, 3)
        integer matrix whose rows times the vectors of the cell are the
        vectors of the supercell: the transpose of phonopy's supercell
        matrix, the same for repeats.

    Returns
    -------
    ForceConstants
        The force constants of the atoms of the cell, those of atoms that the
        file leaves out found from atoms that a translation of the crystal
        takes to them.

    Raises
    ------
    FileFormatError
        If the file is not in that format.
    InvalidParameter
        If the file holds the force constants of another number of atoms
        than the supercell has, or neither those of an atom of the cell nor
        those of an atom that a translation of the crystal takes to it.
    """
    with open(path) as f:
        lines = [line for line in f.read().splitlines() if line.strip()]
    try:
        shape = [int(x) for x in lines[0].split()]
        if len(shape) == 1:
            shape *= 2
        rows, columns = shape
        if rows < 1 or columns < 1 or len(lines) < 1 + 4 * rows * columns:
            raise ValueError
        body = lines[1 : 1 + 4 * rows * columns]
        # the first number of the first line of each block is the atom of the
        # row, as phonopy reads it; the rest of that line is left alone
        labels = np.array(
            [line.split()[0] for line in body[::4]], dtype=np.int64
        ).reshape(rows, columns)
        values = np.array(
            " ".join(line for k, line in enumerate(body) if k % 4).split(), dtype=float
        ).reshape(rows, columns, 3, 3)
    except ValueError:
        raise FileFormatError("not a FORCE_CONSTANTS of phonopy", str(path)) from None
    if (labels != labels[:, :1]).any():
        raise FileFormatError("not a FORCE_CONSTANTS of phonopy", str(path))
    matrix = _matrix(cell, supercell)
    n, size = len(cell), round(np.linalg.det(matrix))
    if columns != n * size:
        raise InvalidParameter(
            f"the file holds force constants of {columns} atoms; the supercell "
            f"of {size} cells of {n} atoms has {n * size}"
        )
    ours = _phonopy_atoms(matrix, n)
    given = {}  # mdapy's atom of each row, and its force constants
    for label, block in zip(labels[:, 0], values):
        if not 1 <= label <= columns:
            raise FileFormatError(
                f"atom {label} of the file is not in the supercell", str(path)
            )
        row = np.empty_like(block)
        row[ours] = block
        given[int(ours[label - 1])] = row
    second = np.empty((n, n * size, 3, 3))
    big, kinds = None, None
    for a in range(n):
        if a in given:
            second[a] = given[a]
            continue
        if big is None:
            big = _supercell(cell, matrix)
            kinds = np.tile(_different(cell, _kinds(cell)), size)
        for p, row in given.items():
            if kinds[p] != kinds[a]:
                continue
            image = _shifted(big, big["positions"][a] - big["positions"][p], kinds)
            if image is not None:
                second[a, image] = row
                break
        else:
            raise InvalidParameter(
                f"the file holds no force constants of atom {a} of the cell, nor "
                f"of an atom that a translation of the crystal takes to it"
            )
    return ForceConstants(cell, matrix, second)


def read_third_order(
    path: str | os.PathLike, cell: System, supercell: int | ArrayLike
) -> np.ndarray:
    """Third order force constants from a file in the format of the
    FORCE_CONSTANTS_3RD of ShengBTE.

    Parameters
    ----------
    path : str or path-like
        The file, in Å and eV/Å³.
    cell : System
        The cell of the crystal of the file, its atoms in its order.
    supercell : int32 or array_like
        Repeats of the cell along its vectors, one or three, or a (3, 3)
        integer matrix whose rows times the vectors of the cell are the
        vectors of the supercell: one in which each atom of a set of three is
        nearer to the first than its periodic copies.

    Returns
    -------
    numpy.ndarray
        (n, n S, n S, 3, 3, 3) float64 force constants in eV/Å³ of the atoms
        of the cell with two atoms of the supercell, the third of
        ``ForceConstants``.

    Raises
    ------
    FileFormatError
        If the file is not in that format.
    InvalidParameter
        If the file names an atom that the cell does not have, or a cell that
        is not a whole number of cells away, if the supercell is too small for
        the sets of the file, or if the array would take more than 2 GB.
    """
    try:
        with open(path) as f:
            blocks = int(f.readline())
            numbers = np.fromfile(f, sep=" ", count=blocks * _NUMBERS)
        if blocks < 0 or len(numbers) != blocks * _NUMBERS:
            raise ValueError
    except ValueError:
        raise FileFormatError("not a FORCE_CONSTANTS_3RD", str(path)) from None
    numbers = numbers.reshape(blocks, _NUMBERS)
    lines, atoms = numbers[:, 10:].reshape(blocks, 27, 4), numbers[:, 7:10]
    if (lines[:, :, :3] != _AXES).any() or (atoms != np.round(atoms)).any():
        raise FileFormatError("not a FORCE_CONSTANTS_3RD", str(path))
    atoms = atoms.astype(np.int64) - 1
    n, matrix = len(cell), _matrix(cell, supercell)
    if blocks and not ((atoms >= 0) & (atoms < n)).all():
        raise InvalidParameter(
            f"the atoms of the file must be from 1 to {n}, those of the cell"
        )
    places = numbers[:, 1:7].reshape(blocks, 2, 3) @ np.linalg.inv(cell.box.matrix)
    cells = np.round(places).astype(np.int64)
    if np.abs(places - cells).max(initial=0.0) > _WHOLE:
        raise InvalidParameter(
            "the cells of the file are not whole numbers of cells away: it is of "
            "another cell"
        )
    count = n * round(np.linalg.det(matrix))
    if n * count * count * 27 * 8 > _MEMORY:
        raise InvalidParameter(
            f"third order force constants of a supercell of {count} atoms take "
            f"{n * count * count * 27 * 8 / 1e9:.0f} GB: too many"
        )
    positions = cell["positions"]
    apart = cells @ cell.box.matrix + positions[atoms[:, 1:]] - positions[atoms[:, :1]]
    box = Box(matrix @ cell.box.matrix, pbc=cell.box.pbc)
    nearest = box.minimum_image(apart.reshape(-1, 3)).reshape(apart.shape)
    if (
        np.linalg.norm(apart, axis=2) > np.linalg.norm(nearest, axis=2) + _TOLERANCE
    ).any():
        raise InvalidParameter(
            "an atom of the file is farther from the first than its copy in the "
            "next supercell: the supercell is too small"
        )
    others = _cell_of(cells, matrix) * n + atoms[:, 1:]
    third = np.zeros((n, count, count, 3, 3, 3))
    np.add.at(
        third,
        (atoms[:, 0], others[:, 0], others[:, 1]),
        lines[:, :, 3].reshape(blocks, 3, 3, 3),
    )
    return third


def displaced_supercells(
    cell: System,
    *,
    supercell: int | ArrayLike,
    method: str = "finite",
    displacement: float = 0.01,
    count: int = 1,
    seed: int | None = None,
    symmetry: bool | None = None,
) -> list[System]:
    """Supercells of a crystal with atoms displaced, whose forces, from any
    calculator, give its force constants by ``force_constants``.

    Parameters
    ----------
    cell : System
        The cell of the crystal, periodic in every direction, or of a sheet,
        periodic along two vectors in the x-y plane and not along a third
        along z, with atoms at rest.
    supercell : int32 or array_like
        Repeats of the cell along its vectors, one or three, or a (3, 3)
        integer matrix whose rows times the vectors of the cell are the
        vectors of the supercell; a sheet repeats along its plane only.
    method : str, optional
        "finite": one atom displaced in each supercell, the moves of
        ``phonons``; "random": every atom displaced along a random direction,
        each pattern by plus and minus. Default "finite".
    displacement : float64, optional
        Displacement of the atoms in Å. Default 0.01.
    count : int32, optional
        The number of random patterns, each giving two supercells. Default 1.
    seed : int64, optional
        Seed of the random directions. Default None, a new one each time.
    symmetry : bool, optional
        For "finite", move only the atoms and along the directions that the
        symmetry of the cell, found by spglib, does not relate to others.
        Default None, which means True.

    Returns
    -------
    list of System
        The supercells, with the columns of the cell, the atoms of each cell
        of the supercell in the order of the cell.

    Raises
    ------
    InvalidParameter
        If the box is neither periodic nor that of a sheet, there are no
        atoms, the supercell is not positive integers or a matrix of them
        with a positive determinant, the method is unknown, the displacement
        is not positive, or count is not a positive integer.
    """
    matrix = _matrix(cell, supercell)
    if not displacement > 0:
        raise InvalidParameter(f"displacement must be positive, not {displacement!r}")
    big = _supercell(cell, matrix)
    positions = big["positions"]

    def moved(shift: np.ndarray) -> System:
        return big.with_columns(positions=positions + shift)

    if method == "finite":
        sheet = _is_sheet(cell.box, "force constants")
        operations = _symmetry(_in_periodic_box(cell) if sheet else cell, symmetry)
        _, cartesian, atoms, _ = _kept(operations, matrix, len(cell))
        out = []
        for a, _, axes, flips in _moves(cartesian, atoms):
            for alpha, flip in zip(axes, flips):
                for sign in (1.0,) if flip >= 0 else (1.0, -1.0):
                    shift = np.zeros_like(positions)
                    shift[a, alpha] = sign * displacement
                    out.append(moved(shift))
        return out
    if method == "random":
        if (
            isinstance(count, bool)
            or not isinstance(count, (int, np.integer))
            or count < 1
        ):
            raise InvalidParameter(f"count must be a positive integer, not {count!r}")
        generator = np.random.default_rng(seed)
        out = []
        for _ in range(int(count)):
            directions = generator.normal(size=positions.shape)
            directions /= np.linalg.norm(directions, axis=1, keepdims=True)
            out += [moved(displacement * directions), moved(-displacement * directions)]
        return out
    raise InvalidParameter(f'method must be "finite" or "random", not {method!r}')


def _torus_pairs(
    cell: System, matrix: np.ndarray, symmetry: bool | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Every pair of an atom of the cell and an atom of the supercell, with
    its periodic boundaries: the first atom and the atom of the supercell of
    each pair, the Cartesian rotation of each operation that maps the
    supercell onto itself, and the pair it takes each pair to."""
    n = len(cell)
    repeats = _lattice_points(matrix)
    size = len(repeats)
    count = n * size
    rotations, cartesian, atoms, shifts = _kept(_operations(cell, symmetry), matrix, n)
    # atom a of the cell moved back into the first cell, as _displaced_forces
    # does
    images = np.empty((len(rotations), n * count), dtype=np.int64)
    for k in range(len(rotations)):
        for a in range(n):
            lattice = (repeats @ rotations[k].T)[:, None, :] + shifts[k] - shifts[k, a]
            j = _cell_of(lattice.reshape(-1, 3), matrix) * n + np.tile(atoms[k], size)
            images[k, a * count : (a + 1) * count] = atoms[k, a] * count + j
    first = np.repeat(np.arange(n), count)
    second = np.tile(np.arange(count), n)
    # the pair of b in cell L and a in cell 0 is that of a in cell -L and b
    opposite = _cell_of(-repeats, matrix)
    exchanged = second % n * count + opposite[second // n] * n + first
    return first, second, cartesian, np.concatenate([images, exchanged[images]])


def _cutoff_pairs(
    cell: System, matrix: np.ndarray, cutoff: float, symmetry: bool | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The pairs of atoms of the crystal no farther apart than the cutoff,
    the first in the cell, as ``_torus_pairs`` gives them: with every
    operation of the crystal, and each pair at its atom of the supercell."""
    n = len(cell)
    a, b, lattice = _pair_table(cell, matrix, cutoff)
    find = _lookup(a, b, lattice, n)
    operations = _kept(_operations(cell, symmetry), np.eye(3), n)
    images = _pair_images(a, b, lattice, find, operations)
    maps = np.concatenate([images, find(b, a, -lattice)[images]])
    return a, _cell_of(lattice, matrix) * n + b, operations[1], maps


def _basis(
    cell: System,
    matrix: np.ndarray,
    cutoff: float | None,
    symmetry: bool | None,
) -> tuple[np.ndarray, int]:
    """(n N 9, K) the force constants of the pairs of an atom of the cell and
    an atom of the supercell, components by rows, of each of the K free
    parameters that the symmetry of the crystal, the exchange of the two
    atoms and the sum rule leave, zero for pairs beyond the cutoff; and K."""
    n, count = len(cell), len(cell) * round(np.linalg.det(matrix))
    if cutoff is None:
        first, second, cartesian, maps = _torus_pairs(cell, matrix, symmetry)
    else:
        first, second, cartesian, maps = _cutoff_pairs(cell, matrix, cutoff, symmetry)
    pairs = len(first)
    cartesian = _orthogonal(cartesian)
    turns = np.einsum("kab,kcd->kacbd", cartesian, cartesian).reshape(-1, 9, 9)
    transpose = np.eye(9)[np.arange(9).reshape(3, 3).T.reshape(-1)]
    matrices = np.concatenate([turns, transpose @ turns])
    blocks, done = [], np.zeros(pairs, dtype=bool)
    for p in range(pairs):
        if done[p]:
            continue
        reached = maps[:, p]
        # the operations that keep the pair make a group; the mean of its
        # matrices projects onto the components they keep
        projector = matrices[reached == p].mean(axis=0)
        u, s, _ = np.linalg.svd(projector)
        free = u[:, s > 0.5]
        orbit, by = np.unique(reached, return_index=True)
        done[orbit] = True
        if free.shape[1]:
            blocks.append((orbit, matrices[by] @ free))
    total = sum(b.shape[2] for _, b in blocks)
    size = max(pairs, n * count) * 9 * total * 8
    if size > _MEMORY:
        raise InvalidParameter(
            f"a fit of {total} free force constants of {pairs} pairs of atoms "
            f"needs {size / 1e9:.0f} GB: too many for a crystal of so little "
            "symmetry in so large a supercell; phonons finds its force constants "
            "by finite differences, phonons_from_frames from frames of any "
            "dynamics"
        )
    basis = np.zeros((pairs, 9, total))
    column = 0
    for orbit, block in blocks:
        basis[orbit, :, column : column + block.shape[2]] = block
        column += block.shape[2]
    # the sum rule: the force constants of each atom of the cell sum to zero
    sums = np.zeros((n, 9, total))
    np.add.at(sums, first, basis)
    _, s, vt = np.linalg.svd(sums.reshape(9 * n, total))
    rank = int((s > 1e-9 * max(1.0, s[0] if len(s) else 0.0)).sum())
    null = vt[rank:].T
    dense = np.zeros((n * count, 9, null.shape[1]))
    dense[first * count + second] = basis @ null
    return dense.reshape(n * count * 9, -1), null.shape[1]


def _displacements(
    big: System, frame: System, k: int, tolerance: float
) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3) the displacement and the force of the atom of the frame at
    each atom of the supercell, the atoms matched by position."""
    if len(frame) != len(big) or "forces" not in frame.table.columns:
        raise InvalidParameter(
            f"frame {k} must hold the {len(big)} atoms of the supercell, with forces"
        )
    box = big.box
    if not np.allclose(frame.box.matrix, box.matrix, rtol=0, atol=tolerance):
        raise InvalidParameter(f"the box of frame {k} is not that of the supercell")
    sites = np.ascontiguousarray(box.wrap(big["positions"])[0])
    tree = _search.KdTree(
        sites,
        np.ascontiguousarray(box.matrix),
        np.ascontiguousarray(box.origin),
        np.ascontiguousarray(box.pbc),
    )
    # positions from the origin of the box, which a file such as an OUTCAR
    # may put elsewhere
    positions = frame["positions"] - frame.box.origin + box.origin
    found, _, _ = tree.nearest(np.ascontiguousarray(positions), 1)
    site = found[:, 0].astype(np.int64)
    if (np.bincount(site, minlength=len(big)) != 1).any():
        raise InvalidParameter(
            f"the atoms of frame {k} are not one at each atom of the supercell"
        )
    for column in ("element", "type"):
        if column in frame.table.columns and column in big.table.columns:
            if (
                frame.table[column].to_numpy() != big.table[column].to_numpy()[site]
            ).any():
                raise InvalidParameter(
                    f"an atom of frame {k} is not of the {column} of its atom of the "
                    "supercell"
                )
    displacements = np.empty((len(big), 3))
    forces = np.empty((len(big), 3))
    displacements[site] = box.minimum_image(positions - sites[site])
    forces[site] = frame["forces"]
    return displacements, forces


def _matched(
    cell: System, matrix: np.ndarray, frames: Sequence[System]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The displacement and the force of each atom of the supercell in each
    frame, its atoms matched by position."""
    big = _supercell(cell, matrix)
    return [_displacements(big, frame, k, 1e-4) for k, frame in enumerate(frames)]


def _design(
    cell: System,
    matrix: np.ndarray,
    basis: np.ndarray,
    matched: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """The forces of each of the K parameters of a basis, (n N 9, K) by the
    layout of ``_basis``, on the atoms of the matched frames, and the forces
    of the frames, both flat over the frames, atoms and axes."""
    n = len(cell)
    translated = _translated(cell, matrix)
    size, count = translated.shape
    parameters = basis.shape[1]
    # the forces of each parameter: F of atom b of cell c is minus the sum
    # over j of the force constants of b and j times the displacement of j
    # moved by c
    weights = (
        basis.reshape(n, count, 3, 3, parameters)
        .transpose(1, 3, 0, 2, 4)
        .reshape(count * 3, n * 3 * parameters)
    )
    rows, values = [], []
    for u, f in matched:
        rows.append(
            -(u[translated].reshape(size, count * 3) @ weights).reshape(-1, parameters)
        )
        values.append(f.reshape(-1))
    return np.concatenate(rows), np.concatenate(values)


def _supercell_of(cell: System, frames: Sequence[System]) -> np.ndarray:
    """The matrix of the supercell of the cell that the box of the first
    frame is."""
    repeats = np.asarray(frames[0].box.matrix) @ np.linalg.inv(cell.box.matrix)
    if np.abs(repeats - np.round(repeats)).max() > 1e-6:
        raise InvalidParameter("the box of frame 0 is not a supercell of the cell")
    return _matrix(cell, np.round(repeats).astype(np.int64))


def _fitted(
    designs: Callable[[slice], Iterator[np.ndarray]],
    matched: Sequence[tuple[np.ndarray, np.ndarray]],
    parameters: int,
    refused: Callable[[int], str],
) -> tuple[np.ndarray, float]:
    """The parameters that give the forces of the matched frames best, and
    the relative error of the forces. ``designs`` gives the forces of each
    parameter for a slice of the frames, by columns, a part for each order.
    Only the triangle of the frames so far is kept, which holds all that the
    fit needs."""
    rows = matched[0][0].size
    step = max(1, -(-parameters // rows))
    triangle = np.zeros((0, parameters + 1))
    for start in range(0, len(matched), step):
        part = slice(start, start + step)
        kept = len(triangle)
        stacked = np.empty((kept + rows * len(matched[part]), parameters + 1))
        stacked[:kept] = triangle
        column = 0
        for design in designs(part):
            stacked[kept:, column : column + design.shape[1]] = design
            column += design.shape[1]
        stacked[kept:, -1] = np.concatenate([f.reshape(-1) for _, f in matched[part]])
        triangle = np.linalg.qr(stacked, mode="r")
    design, forces = triangle[:, :-1], triangle[:, -1]
    # the columns of the orders differ as the displacements do
    scale = np.linalg.norm(design, axis=0)
    scale[scale == 0] = 1.0
    solution, _, rank, _ = np.linalg.lstsq(design / scale, forces, rcond=_RANK)
    if rank < parameters:
        raise InvalidParameter(refused(rank))
    solution /= scale
    norm = np.linalg.norm(forces)
    error = np.linalg.norm(forces - design @ solution) / norm if norm > 0 else 0.0
    return solution, float(error)


def force_constants(
    cell: System,
    frames: Sequence[System],
    *,
    cutoff: float | None = None,
    cutoff_third: float | None = None,
    cutoff_fourth: float | None = None,
    symmetry: bool | None = None,
) -> ForceConstants:
    """Second order force constants of a crystal, and third and fourth order
    ones, fitted to the forces on atoms displaced in a supercell.

    Parameters
    ----------
    cell : System
        The cell of the crystal, periodic in every direction, or of a sheet,
        periodic along two vectors in the x-y plane and not along a third
        along z, with atoms at rest (relax it first).
    frames : sequence of System
        Supercells of the cell with atoms displaced, such as those of
        ``displaced_supercells``, each with a ``forces`` column in eV/Å, its
        atoms in any order.
    cutoff : float64, optional
        Fit only the force constants of pairs no farther apart than this, in
        Å, at most half the shortest vector of the supercell less 1e-3 Å,
        with every symmetry operation of the crystal; by default those of
        every pair of the supercell, with its periodic boundaries and the
        operations that map it onto itself.
    cutoff_third : float64, optional
        Fit third order force constants too, of three atoms each no farther
        than this from the others, in Å, at most half the shortest vector of
        the supercell less 1e-3 Å, with every symmetry operation of the
        crystal; they need random displacements, by plus and minus. By
        default second order only.
    cutoff_fourth : float64, optional
        With cutoff_third, fit fourth order force constants too, of four
        atoms each no farther than this from the others, in Å, with the same
        limit and the same displacements, larger if the forces hold noise.
        By default none.
    symmetry : bool, optional
        Use the symmetry of the cell, found by spglib, in the fit. Default
        None, which means True.

    Returns
    -------
    ForceConstants
        The force constants that give the forces best, symmetric under the
        operations and in the atoms, and summing to zero over each atom of
        the supercell, with the cutoffs, the numbers of free parameters and
        the relative error of the forces.

    Raises
    ------
    InvalidParameter
        If the box is neither periodic nor that of a sheet, there are no
        atoms or no frames, a frame is not a supercell of the cell with
        forces, its atoms one at each atom of the supercell, a cutoff is not
        positive or too long for the supercell, cutoff_fourth is given
        without cutoff_third, the frames do not determine every free
        parameter, or the fit or its force constants are too large for
        memory.
    """
    frames = list(frames)
    if len(cell) == 0:
        raise InvalidParameter(
            "force constants need a box periodic in every direction with atoms"
        )
    if not frames:
        raise InvalidParameter("force constants need frames with forces")
    if cutoff_fourth is not None and cutoff_third is None:
        raise InvalidParameter(
            "cutoff_fourth needs cutoff_third: the forces that hold fourth order "
            "hold third order too"
        )
    matrix = _supercell_of(cell, frames)
    n, count = len(cell), len(cell) * round(np.linalg.det(matrix))
    if cutoff is not None:
        cutoff = float(cutoff)
    basis, parameters = _basis(cell, matrix, cutoff, symmetry)
    higher = []
    if cutoff_third is not None:
        cutoff_third = float(cutoff_third)
        if n * count * count * 27 * 8 > _MEMORY:
            raise InvalidParameter(
                f"third order force constants of {n} atoms in a supercell of "
                f"{count} take {n * count * count * 27 * 8 / 1e9:.0f} GB: too many"
            )
        higher.append(
            _clusters(cell, matrix, cutoff_third, symmetry, 3, "cutoff_third", _MEMORY)
        )
    if cutoff_fourth is not None:
        cutoff_fourth = float(cutoff_fourth)
        higher.append(
            _clusters(
                cell, matrix, cutoff_fourth, symmetry, 4, "cutoff_fourth", _MEMORY
            )
        )
    numbers = [parameters] + [c.null.shape[1] for c in higher]
    matched = _matched(cell, matrix, frames)

    def designs(part: slice) -> Iterator[np.ndarray]:
        yield _design(cell, matrix, basis, matched[part])[0]
        displacements = np.stack([u for u, _ in matched[part]])
        for clusters in higher:
            yield _cluster_design(cell, matrix, clusters, displacements)

    def refused(rank: int) -> str:
        what = ("free", "second and third order", "second, third and fourth order")
        more = (
            "",
            "; third order needs random displacements",
            "; third and fourth order need random displacements, in enough frames",
        )
        return (
            f"the frames determine {rank} of the {sum(numbers)} {what[len(higher)]} "
            "force constants: displace more atoms, along more directions"
            f"{more[len(higher)]}"
        )

    solution, error = _fitted(designs, matched, sum(numbers), refused)
    parts = np.split(solution, np.cumsum(numbers)[:-1])
    third = fourth = None
    if len(higher) > 0:
        clusters = higher[0]
        third = np.zeros((n, count, count, 3, 3, 3))
        third[clusters.first, clusters.sites[:, 0], clusters.sites[:, 1]] = (
            _cluster_values(clusters, parts[1])
        )
    if len(higher) > 1:
        clusters = higher[1]
        fourth = FourthOrder(
            cell,
            np.column_stack([clusters.first, clusters.atoms]),
            clusters.cells,
            _cluster_values(clusters, parts[2]),
        )
    result = ForceConstants(
        cell, matrix, (basis @ parts[0]).reshape(n, count, 3, 3), third, fourth=fourth
    )
    found = {"cutoff": cutoff, "parameters": int(parameters), "error": error}
    for name, clusters, reach in zip(
        ("third", "fourth"), higher, (cutoff_third, cutoff_fourth)
    ):
        found[f"cutoff_{name}"] = reach
        found[f"parameters_{name}"] = int(clusters.null.shape[1])
    for name, value in found.items():
        object.__setattr__(result, name, value)
    return result
