# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Writing PDB files of format version 3.3."""

import itertools
import warnings
from collections.abc import Iterable
from typing import BinaryIO

import numpy as np

from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.io._cif_write import _column, isotope_symbols
from mdapy.io._hybrid36 import encode

#: Residues written as ATOM; all others are HETATM.
_STANDARD = frozenset(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR "
    "VAL SEC PYL A C G U I DA DC DG DT DI".split()
)


def _words(table, column: str, default: str, width: int, count: int) -> list[str]:
    values = _column(table, column)
    if values is None:
        return [default] * count
    out = [str(v).strip() for v in values]
    longest = max(out, key=len, default="")
    if len(longest) > width or not longest.isascii():
        raise InvalidParameter(
            f"column {column!r}: {longest!r} does not fit the {width} columns of a PDB"
        )
    return out


def _fits(values: np.ndarray, width: int, decimals: int, what: str) -> None:
    unit = 10.0**-decimals / 2
    top = 10.0 ** (width - decimals - 1) - unit
    bottom = -(10.0 ** (width - decimals - 2) - unit)
    if not ((values < top) & (values > bottom)).all():
        raise InvalidParameter(
            f"{what} must lie between {bottom:.{decimals}f} and {top:.{decimals}f} "
            "to fit its columns in a PDB"
        )


def _cell_line(lattice: np.ndarray) -> str:
    lengths = np.linalg.norm(lattice, axis=1)
    angles = [
        np.degrees(np.arccos(lattice[i] @ lattice[j] / (lengths[i] * lengths[j])))
        for i, j in ((1, 2), (0, 2), (0, 1))
    ]
    _fits(lengths, 9, 3, "cell lengths")
    text = "".join(f"{v:9.3f}" for v in lengths) + "".join(f"{v:7.2f}" for v in angles)
    return f"CRYST1{text} P 1           1\n"


def _bonds(system: System) -> np.ndarray:
    if system.topology is None or len(system.topology.bonds) == 0:
        return np.empty((0, 2), dtype=np.int64)
    atoms = np.sort(system.topology.bonds["atoms"].to_numpy(), axis=1)
    return np.unique(atoms, axis=0)


def _serial(number: int, width: int = 5) -> str:
    text = encode(number, width)
    if text is None:
        raise InvalidParameter(f"{number} does not fit {width} columns of a PDB")
    return text


def _frame(system: System) -> tuple[str | None, str]:
    """The CRYST1 line of a system and its atom records."""
    table, box, n = system.table, system.box, len(system)
    if n == 0:
        raise InvalidParameter("a PDB needs at least one atom")
    elements = [e.upper() for e in isotope_symbols(table)]
    positions = system["positions"]
    tensors = _column(table, "u_aniso")
    cell = None
    if box.pbc.any():
        if not box.pbc.all():
            warnings.warn(
                "a PDB cannot tell which directions are periodic: the file reads "
                "back periodic in all of them",
                stacklevel=4,
            )
        # CRYST1 holds lengths and angles: a along x, b in the xy plane
        rotation = box.to_lammps().rotation
        axes = [0, 2, 1] if np.linalg.det(box.matrix) < 0 else [0, 1, 2]
        cell = _cell_line(box.matrix[axes] @ rotation)
        positions = (positions - box.origin) @ rotation
        if tensors is not None:
            tensors = (rotation.T @ tensors.reshape(-1, 3, 3) @ rotation).reshape(-1, 9)
    _fits(positions, 8, 3, "coordinates")

    occupancy = _column(table, "occupancy")
    occupancy = np.ones(n) if occupancy is None else occupancy
    factor = _column(table, "b_factor")
    if factor is None:
        iso = _column(table, "u_iso")
        factor = np.zeros(n) if iso is None else np.nan_to_num(iso) * 8 * np.pi**2
    _fits(occupancy, 6, 2, "occupancies")
    _fits(factor, 6, 2, "temperature factors")

    names = _words(table, "atom_name", "", 4, n)
    residues = _words(table, "residue", "MOL", 3, n)
    chains = _words(table, "chain", "", 1, n)
    numbers = _column(table, "residue_number")
    if numbers is None:
        numbers = _column(table, "molecule")
    if numbers is None:
        numbers = np.ones(n)
    if not (np.isfinite(numbers).all() and (numbers == np.round(numbers)).all()):
        raise InvalidParameter("residue numbers must be whole numbers")
    numbers = numbers.astype(np.int64)
    if numbers.min() < -999:
        raise InvalidParameter(f"{numbers.min()} does not fit 4 columns of a PDB")
    # most programs read digits only here, and start again from 0 after 9999
    numbers = np.where(numbers > 9999, numbers % 10000, numbers).tolist()
    charges = _column(table, "charge")
    charge_words = [""] * n
    if charges is not None:
        whole = (charges == np.round(charges)) & (np.abs(charges) <= 9)
        if not whole.all():
            warnings.warn(
                "a PDB holds whole charges up to 9 only: the other charges are "
                "not written",
                stacklevel=4,
            )
        charge_words = [
            f"{abs(int(q))}{'+' if q > 0 else '-'}" if ok and q else ""
            for q, ok in zip(charges, whole)
        ]

    lines = []
    for k in range(n):
        element, name = elements[k], names[k] or elements[k]
        # the first two columns of a name hold the element, right-justified
        if len(element) == 1 and len(name) < 4 and not name[0].isdigit():
            name = " " + name
        head = (
            f"{_serial(k + 1):>5} {name:<4} {residues[k]:>3} {chains[k]:1}"
            f"{numbers[k]:>4} "
        )
        x, y, z = positions[k]
        record = "ATOM  " if residues[k] in _STANDARD else "HETATM"
        tail = f"{element:>2}{charge_words[k]:2}\n"
        lines.append(
            f"{record}{head}   {x:8.3f}{y:8.3f}{z:8.3f}{occupancy[k]:6.2f}"
            f"{factor[k]:6.2f}          {tail}"
        )
        if tensors is not None and not np.isnan(tensors[k]).any():
            u = np.round(tensors[k][[0, 4, 8, 1, 2, 5]] * 1e4).astype(int)
            if np.abs(u).max() > 999999:
                raise InvalidParameter("u_aniso does not fit the columns of ANISOU")
            lines.append(
                f"ANISOU{head} " + "".join(f"{v:7d}" for v in u) + f"      {tail}"
            )
    return cell, "".join(lines)


def write_pdb(file: BinaryIO, systems: Iterable[System]) -> None:
    """Writes the systems as models, with the bonds of their topology."""
    systems = iter(systems)
    first = list(itertools.islice(systems, 2))
    if not first:
        return
    many = len(first) > 1
    bonds, count, header = _bonds(first[0]), len(first[0]), None
    for model, system in enumerate(itertools.chain(first, systems), 1):
        if not np.array_equal(_bonds(system), bonds) or (
            len(bonds) and len(system) != count
        ):
            raise InvalidParameter(
                "a PDB holds the bonds of all its models once, so every system "
                "needs the same atoms and bonds"
            )
        cell, atoms = _frame(system)
        if model == 1:
            header = cell
            file.write((cell or "").encode())
        if many:
            file.write(f"MODEL     {_serial(model, 4):>4}\n".encode())
            if cell is not None and cell != header:
                file.write(cell.encode())
            elif cell is None and header is not None:
                # a cell of 1 A stands for none
                file.write(_cell_line(np.eye(3)).encode())
        file.write(atoms.encode())
        if many:
            file.write(b"ENDMDL\n")
    partners: dict[int, list[int]] = {}
    for a, b in bonds.tolist():
        partners.setdefault(a, []).append(b)
        partners.setdefault(b, []).append(a)
    for atom in sorted(partners):
        others = partners[atom]
        for k in range(0, len(others), 4):
            serials = [atom, *others[k : k + 4]]
            file.write(
                (
                    "CONECT" + "".join(f"{_serial(s + 1):>5}" for s in serials) + "\n"
                ).encode()
            )
    file.write(b"END\n")
