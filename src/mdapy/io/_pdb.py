# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Protein Data Bank files: the atoms of each model, their bonds."""

import warnings
from collections import Counter
from collections.abc import Iterator

import numpy as np
import polars as pl

from mdapy._orbit import cell_matrix
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.core.topology import Topology
from mdapy.elements import ELEMENT_DTYPE, SYMBOLS
from mdapy.errors import FileFormatError
from mdapy.io._cif import _ISOTOPES, _hydrogen
from mdapy.io._files import Source
from mdapy.io._hybrid36 import decode
from mdapy.io._pdb_write import write_pdb
from mdapy.io._registry import Format, FramePosition, register

_SYMBOLS = frozenset(SYMBOLS)


def _lines(source: Source, offset: int, line: int) -> Iterator[tuple[int, int, str]]:
    """The offset, number and text of each line from an offset on."""
    buffer = source.buffer
    while offset < len(buffer):
        end = buffer.find(b"\n", offset)
        stop = len(buffer) if end < 0 else end
        line += 1
        yield offset, line, bytes(buffer[offset:stop]).decode("utf-8", "replace")
        offset = stop + 1


def _element(text: str, name: str) -> str | None:
    """The element of the element columns, D and T among them, or else of the
    atom name, whose first two columns hold the symbol right-justified; only
    names of hydrogen that fill all four columns begin a column earlier."""
    symbol = text.strip().rstrip("+-0123456789").capitalize()
    if symbol in _SYMBOLS or symbol in _ISOTOPES:
        return symbol
    if name[:1] in " 0123456789":
        second = name[1:2].upper()
        return second if second in _SYMBOLS or second == "D" else None
    if name[0].upper() in "HD" and len(name.split()[0]) == 4:
        return name[0].upper()
    pair = name[:2].strip().capitalize()
    if pair in _SYMBOLS:
        return pair
    return pair[:1] if pair[:1] in _SYMBOLS else None


def _number(text: str, what: str, name: str, line: int) -> float:
    try:
        return float(text)
    except ValueError:
        raise FileFormatError(f"{what} is not a number: {text!r}", name, line) from None


def _crystal(text: str, name: str, line: int) -> np.ndarray | None:
    """The lattice vectors of a CRYST1 record; none for a cell of 1 Å, as
    some programs write for molecules."""
    parameters = [
        _number(text[a:b], "a cell parameter", name, line)
        for a, b in ((6, 15), (15, 24), (24, 33), (33, 40), (40, 47), (47, 54))
    ]
    return None if parameters[:3] == [1.0, 1.0, 1.0] else cell_matrix(*parameters)


def _header(source: Source) -> np.ndarray | None:
    """The cell of the CRYST1 record before the first atom or model."""
    if "pdb cell" not in source.cache:
        source.cache["pdb cell"] = None
        for _, line, text in _lines(source, 0, 0):
            if text.startswith(("ATOM  ", "HETATM", "MODEL ")):
                break
            if text.startswith("CRYST1"):
                source.cache["pdb cell"] = _crystal(text, source.name, line)
    return source.cache["pdb cell"]


def _bonds(source: Source) -> list[tuple[int, int, int]]:
    """The bonds of the CONECT records of the file, by serial number, each
    once, with the line of its record."""
    if "pdb bonds" not in source.cache:
        found: dict[tuple[int, int], int] = {}
        for _, line, text in _lines(source, 0, 0):
            if not text.startswith("CONECT"):
                continue
            fields = [text[k : k + 5].strip() for k in range(6, 31, 5)]
            serials = [decode(f, 5) for f in fields if f]
            if not serials or None in serials:
                raise FileFormatError(
                    f"a CONECT record holds a word that is not a serial: {text!r}",
                    source.name,
                    line,
                )
            first, *others = serials
            for other in others:
                found.setdefault((min(first, other), max(first, other)), line)
        source.cache["pdb bonds"] = [(a, b, line) for (a, b), line in found.items()]
    return source.cache["pdb bonds"]


def _named(atoms: list[str]) -> str:
    """The first few of the names."""
    return ", ".join(atoms[:5]) + (", ..." if len(atoms) > 5 else "")


def _optional(text: str, missing: float, what: str, name: str, line: int) -> float:
    return _number(text, what, name, line) if text.strip() else missing


def _formal_charge(text: str) -> float:
    """The charge of columns 79-80, such as 2+ or 1-."""
    text = text.strip()
    if len(text) == 2 and text[0].isdigit() and text[1] in "+-":
        return float(text[0]) * (-1 if text[1] == "-" else 1)
    return 0.0


def _read(source: Source, position: FramePosition) -> System:
    name = source.name
    # atoms and residues with alternate locations, by chain and residue number;
    # the atoms and serials of the locations left out
    located: dict[tuple[str, str], str] = {}
    residue_of: dict[str, str] = {}
    others: list[str] = []
    left_out: set[int] = set()
    serials, names, residues, numbers, elements, positions = [], [], [], [], [], []
    chains, occupancies, factors, charges = [], [], [], []
    tensors: dict[int, list[float]] = {}  # of the atoms with ANISOU records
    kept = None  # the serial of the last atom record, if it was kept
    matrix = _header(source)
    for _, line, text in _lines(source, *position):
        record = text[:6]
        if record.startswith(("ENDMDL", "END")) and record.strip() in ("ENDMDL", "END"):
            break
        if record == "MODEL " and serials:
            break  # the next model of a file without ENDMDL
        if record == "CRYST1":
            matrix = _crystal(text, name, line)
        elif record == "ANISOU":
            if kept is not None and text[6:11].strip() == kept:
                u11, u22, u33, u12, u13, u23 = (
                    _number(text[k : k + 7], "a displacement", name, line) * 1e-4
                    for k in range(28, 70, 7)
                )
                tensors[len(serials) - 1] = [
                    u11, u12, u13, u12, u22, u23, u13, u23, u33
                ]  # fmt: skip
        elif record in ("ATOM  ", "HETATM"):
            if len(text) < 54:
                raise FileFormatError(
                    "an atom record ends before its coordinates", name, line
                )
            atom, place = text[12:16], text[21:27]
            serial = text[6:11].strip()
            kept = None
            location = text[16]
            if location != " " and (
                located.setdefault((place, atom), location) != location
                or residue_of.setdefault(place, text[17:20]) != text[17:20]
            ):
                others.append(
                    " ".join((atom + " " + text[17:27]).split()) + f" {location}"
                )
                if (number := decode(serial, 5)) is not None:
                    left_out.add(number)
                continue
            element = _element(text[76:78], atom)
            if element is None:
                raise FileFormatError(
                    f"no element in columns 77-78 or the atom name {atom!r}", name, line
                )
            kept = serial
            number = decode(serial, 5)
            serials.append(None if number is None or number < 0 else number)
            names.append(atom.strip())
            residues.append(text[17:20].strip())
            numbers.append(decode(text[22:26], 4) or 0)
            chains.append(text[21].strip())
            occupancies.append(_optional(text[54:60], 1.0, "an occupancy", name, line))
            factors.append(
                _optional(text[60:66], 0.0, "a temperature factor", name, line)
            )
            charges.append(_formal_charge(text[78:80]))
            elements.append(element)
            positions.append(
                [
                    _number(text[a:b], "a coordinate", name, line)
                    for a, b in ((30, 38), (38, 46), (46, 54))
                ]
            )
    if not serials:
        raise FileFormatError("no ATOM or HETATM records", name)
    if others:
        warnings.warn(
            f"{name}: {len(others)} alternate locations are left out, and the first of "
            f"each atom is kept: {_named(others)}",
            stacklevel=2,
        )
    ids = [k if s is None else s for k, s in enumerate(serials, start=1)]
    repeated = {s for s, count in Counter(ids).items() if count > 1}
    if repeated:
        warnings.warn(
            f"{name}: {len(repeated)} serials repeat, such as "
            f"{_named([str(s) for s in sorted(repeated)])}: the atoms are numbered from "
            "1 in their order",
            stacklevel=2,
        )
        ids = list(range(1, len(serials) + 1))
    elements, masses = _hydrogen(elements)
    # the columns that only some files fill
    more = []
    if any(chains):
        more.append(pl.Series("chain", chains, dtype=pl.String))
    if any(q != 1.0 for q in occupancies):
        more.append(pl.Series("occupancy", occupancies, dtype=pl.Float64))
    if any(factors):
        more.append(pl.Series("b_factor", factors, dtype=pl.Float64))
    if any(charges):
        more.append(pl.Series("charge", charges, dtype=pl.Float64))
    if tensors:
        u = np.full((len(serials), 9), np.nan)
        u[list(tensors)] = list(tensors.values())
        more.append(pl.Series("u_aniso", u, dtype=pl.Array(pl.Float64, 9)))
    table = pl.DataFrame(
        [
            pl.Series("id", ids, dtype=pl.Int64),
            pl.Series("element", elements, dtype=ELEMENT_DTYPE),
            pl.Series(
                "positions",
                np.array(positions).reshape(-1, 3),
                dtype=pl.Array(pl.Float64, 3),
            ),
            pl.Series("atom_name", names, dtype=pl.String),
            pl.Series("residue", residues, dtype=pl.String),
            pl.Series("residue_number", numbers, dtype=pl.Int64),
            *more,
            *masses,
        ]
    )
    row: dict[int | None, int] = {}
    twice = set()
    for k, s in enumerate(serials):
        if row.setdefault(s, k) != k and s is not None:
            twice.add(s)
    twice |= left_out & row.keys()
    pairs, unclear = [], []
    for a, b, line in _bonds(source):
        if a in left_out or b in left_out:
            continue
        if a in twice or b in twice:
            unclear.append(f"{a}-{b}")
            continue
        if a not in row or b not in row:
            raise FileFormatError(
                f"CONECT bonds atom {b if a in row else a}, which the model lacks",
                name,
                line,
            )
        pairs.append((row[a], row[b]))
    if unclear:
        warnings.warn(
            f"{name}: {len(unclear)} bonds of CONECT are left out, as more than one atom "
            f"has their serials: {_named(unclear)}",
            stacklevel=2,
        )
    topology = Topology(bonds=pairs) if pairs else None
    box = None if matrix is None else Box(matrix)
    return System(table=table, box=box, topology=topology)


def _scan(source: Source) -> Iterator[FramePosition]:
    """The start of each model, or of the file when it has none."""
    found = False
    for offset, line, text in _lines(source, 0, 0):
        if text.startswith("MODEL "):
            found = True
            yield offset, line - 1
    if not found:
        yield 0, 0


register(
    Format(
        name="pdb",
        description="Protein Data Bank",
        extensions=(".pdb", ".ent"),
        read=_read,
        scan=_scan,
        write=write_pdb,
    )
)
