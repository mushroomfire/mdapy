# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Fourth order force constants of a crystal, and the FORCE_CONSTANTS_4TH
files of FourPhonon and ShengBTE."""

import os
from dataclasses import dataclass

import numpy as np

from mdapy.core.system import System
from mdapy.errors import FileFormatError, InvalidParameter

# how far, in units of the cell, the cells of a file may be from whole cells
_WHOLE = 1e-2
# the numbers of a block of the file: its index, the places of three cells,
# four atoms, and 81 force constants with their four axes
_NUMBERS = 1 + 9 + 4 + 81 * 5
# the blocks written at once
_BLOCKS = 1000
# the axes of the components of a flat tensor, counted from 1
_AXES = np.stack(np.unravel_index(np.arange(81), (3, 3, 3, 3)), -1) + 1


@dataclass(frozen=True, eq=False, repr=False)
class FourthOrder:
    """Fourth order force constants of a crystal: those of the sets of four
    atoms, in every order, whose force constants are not taken as zero.

    Parameters
    ----------
    cell : System
        The cell of the crystal.
    atoms : array_like of int64
        (Q, 4) the four atoms of each set, by their index in the cell. The
        first is in the cell itself.
    cells : array_like of int64
        (Q, 3, 3) the lattice vectors, in units of the vectors of the cell,
        from the cell to those of the second, third and fourth atom.
    values : array_like of float64
        (Q, 3, 3, 3, 3) the fourth derivatives of the energy in eV/Å⁴ with
        respect to the positions of the four atoms.

    Attributes
    ----------
    cell : System
        The cell of the crystal.
    atoms : numpy.ndarray
        (Q, 4) int64 the four atoms of each set; read-only.
    cells : numpy.ndarray
        (Q, 3, 3) int64 the cells of the last three; read-only.
    values : numpy.ndarray
        (Q, 3, 3, 3, 3) float64 force constants in eV/Å⁴; read-only.

    Raises
    ------
    InvalidParameter
        If the arrays are not of these shapes, the atoms are not in the cell,
        a set comes twice, or a value is not finite.
    """

    cell: System
    atoms: np.ndarray
    cells: np.ndarray
    values: np.ndarray

    def __post_init__(self):
        given = {"atoms": self.atoms, "cells": self.cells}
        for name, value in given.items():
            value = np.asarray(value)
            if not np.issubdtype(value.dtype, np.integer):
                raise InvalidParameter(f"{name} must be integers, not {value.dtype}")
            given[name] = np.array(value, dtype=np.int64)
        given["values"] = np.array(self.values, dtype=float)
        count = len(given["atoms"]) if given["atoms"].ndim else 0
        shapes = {
            "atoms": (count, 4),
            "cells": (count, 3, 3),
            "values": (count, 3, 3, 3, 3),
        }
        for name, shape in shapes.items():
            if given[name].shape != shape:
                raise InvalidParameter(
                    f"{name} must be of shape {shape}, not {given[name].shape}"
                )
        n = len(self.cell)
        if count and not ((given["atoms"] >= 0) & (given["atoms"] < n)).all():
            raise InvalidParameter(
                f"atoms must be from 0 to {n - 1}, those of the cell"
            )
        if not np.isfinite(given["values"]).all():
            raise InvalidParameter("values must be finite")
        sets = np.column_stack([given["atoms"], given["cells"].reshape(count, 9)])
        if len(np.unique(sets, axis=0)) < count:
            raise InvalidParameter("a set of four atoms comes twice")
        for name, value in given.items():
            value.flags.writeable = False
            object.__setattr__(self, name, value)

    def __len__(self) -> int:
        return len(self.atoms)

    def __repr__(self) -> str:
        atoms = f"{len(self.cell)} atom" + ("s" if len(self.cell) > 1 else "")
        return f"FourthOrder({atoms}, {len(self)} sets of four)"

    def write(self, path: str | os.PathLike) -> None:
        """Writes the force constants in the format of the
        FORCE_CONSTANTS_4TH of FourPhonon and ShengBTE.

        Parameters
        ----------
        path : str or path-like
            The file.
        """
        places = self.cells @ self.cell.box.matrix
        axes = "\n".join(" ".join(map(str, row)) + " %23.16e" for row in _AXES.tolist())
        cell = " ".join(["%.16e"] * 3)
        block = f"\n%d\n{cell}\n{cell}\n{cell}\n%d %d %d %d\n{axes}\n"
        with open(path, "w") as f:
            f.write(f"{len(self)}\n")
            for start in range(0, len(self), _BLOCKS):
                part = slice(start, start + _BLOCKS)
                f.writelines(
                    block % (start + k + 1, *place, *atoms, *values)
                    for k, (place, atoms, values) in enumerate(
                        zip(
                            places[part].reshape(-1, 9).tolist(),
                            (self.atoms[part] + 1).tolist(),
                            self.values[part].reshape(-1, 81).tolist(),
                        )
                    )
                )


def read_fourth_order(path: str | os.PathLike, cell: System) -> FourthOrder:
    """Fourth order force constants from a file in the format of the
    FORCE_CONSTANTS_4TH of FourPhonon and ShengBTE.

    Parameters
    ----------
    path : str or path-like
        The file, in Å and eV/Å⁴.
    cell : System
        The cell of the crystal of the file, its atoms in its order.

    Returns
    -------
    FourthOrder
        The force constants, the sets of atoms in the order of the file.

    Raises
    ------
    FileFormatError
        If the file is not in that format.
    InvalidParameter
        If the file names an atom that the cell does not have, or a cell that
        is not a whole number of cells away.
    """
    try:
        with open(path) as f:
            count = int(f.readline())
            numbers = np.fromfile(f, sep=" ", count=count * _NUMBERS)
        if count < 0 or len(numbers) != count * _NUMBERS:
            raise ValueError
    except ValueError:
        raise FileFormatError("not a FORCE_CONSTANTS_4TH", str(path)) from None
    numbers = numbers.reshape(count, _NUMBERS)
    lines = numbers[:, 14:].reshape(count, 81, 5)
    if (lines[:, :, :4] != _AXES).any() or (
        numbers[:, 10:14] != np.round(numbers[:, 10:14])
    ).any():
        raise FileFormatError("not a FORCE_CONSTANTS_4TH", str(path))
    places = numbers[:, 1:10].reshape(count, 3, 3) @ np.linalg.inv(cell.box.matrix)
    cells = np.round(places)
    if np.abs(places - cells).max(initial=0.0) > _WHOLE:
        raise InvalidParameter(
            "the cells of the file are not whole numbers of cells away: it is of "
            "another cell"
        )
    return FourthOrder(
        cell,
        numbers[:, 10:14].astype(np.int64) - 1,
        cells.astype(np.int64),
        lines[:, :, 4].reshape(count, 3, 3, 3, 3),
    )
