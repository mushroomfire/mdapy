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
            try:
                first, *others = [int(f) for f in fields if f]
            except ValueError:
                raise FileFormatError(
                    f"a CONECT record holds a word that is not a serial: {text!r}",
                    source.name,
                    line,
                ) from None
            for other in others:
                found.setdefault((min(first, other), max(first, other)), line)
        source.cache["pdb bonds"] = [(a, b, line) for (a, b), line in found.items()]
    return source.cache["pdb bonds"]


def _named(atoms: list[str]) -> str:
    """The first few of the names."""
    return ", ".join(atoms[:5]) + (", ..." if len(atoms) > 5 else "")


def _read(source: Source, position: FramePosition) -> System:
    name = source.name
    # atoms and residues with alternate locations, by chain and residue number;
    # the atoms and serials of the locations left out
    located: dict[tuple[str, str], str] = {}
    residue_of: dict[str, str] = {}
    others: list[str] = []
    left_out: set[int] = set()
    serials, names, residues, numbers, elements, positions = [], [], [], [], [], []
    matrix = _header(source)
    for _, line, text in _lines(source, *position):
        record = text[:6]
        if record.startswith(("ENDMDL", "END")) and record.strip() in ("ENDMDL", "END"):
            break
        if record == "MODEL " and serials:
            break  # the next model of a file without ENDMDL
        if record == "CRYST1":
            matrix = _crystal(text, name, line)
        elif record in ("ATOM  ", "HETATM"):
            if len(text) < 54:
                raise FileFormatError(
                    "an atom record ends before its coordinates", name, line
                )
            atom, place = text[12:16], text[21:27]
            serial = text[6:11].strip()
            location = text[16]
            if location != " " and (
                located.setdefault((place, atom), location) != location
                or residue_of.setdefault(place, text[17:20]) != text[17:20]
            ):
                others.append(
                    " ".join((atom + " " + text[17:27]).split()) + f" {location}"
                )
                if serial.isdigit():
                    left_out.add(int(serial))
                continue
            element = _element(text[76:78], atom)
            if element is None:
                raise FileFormatError(
                    f"no element in columns 77-78 or the atom name {atom!r}", name, line
                )
            serials.append(int(serial) if serial.isdigit() else None)
            names.append(atom.strip())
            residues.append(text[17:20].strip())
            number = text[22:26].strip()
            numbers.append(int(number) if number.lstrip("-").isdigit() else 0)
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
        description="Protein Data Bank (read only)",
        extensions=(".pdb", ".ent"),
        read=_read,
        scan=_scan,
    )
)
