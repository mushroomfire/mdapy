# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Extended XYZ files, with the conventions of ASE and GPUMD."""

import functools
import json
import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any, BinaryIO, NamedTuple

import numpy as np
import polars as pl

from mdapy import units
from mdapy.core._frames import Frames
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.elements import ATOMIC_MASSES, ELEMENT_DTYPE, SYMBOLS
from mdapy.errors import (
    FileFormatError,
    InvalidParameter,
    MissingProperty,
    UnsupportedFormat,
)
from mdapy.io._files import Source
from mdapy.io._registry import Format, FramePosition, register
from mdapy.io._text import TextReader, categorize, strings, write_rows

# ASE's unit of time, Å·sqrt(amu/eV), in ps; ASE momenta are in amu·Å per
# this unit.
_ASE_TIME_IN_PS = math.sqrt(units.AMU_A2_PER_PS2_TO_EV)

# Comment-line keys that set the box or the columns; matched in any case.
_BOX_KEYS = ("lattice", "properties", "pbc", "origin")
# Comment-line keys with units, also matched in any case.
_VALUE_KEYS = ("energy", "virial", "stress")

_DEFAULT_PROPERTIES = "species:S:1:pos:R:3"
_KINDS = {"R": "f", "I": "i", "L": "b", "S": "s"}

# Property in the file -> (column, type, width or widths). velocities come from
# vel in Å/fs (GPUMD) or from momenta in ASE units; magnetic moments (Bohr
# magnetons) and the forces on them (eV per Bohr magneton) are numbers along z
# or vectors.
_READ_NAMES = {
    "species": ("element", "S", 1),
    "Z": ("element", "I", 1),
    "pos": ("positions", "R", 3),
    "vel": ("velocities", "R", 3),
    "momenta": ("velocities", "R", 3),
    "force": ("forces", "R", 3),
    "forces": ("forces", "R", 3),
    "mass": ("mass", "R", 1),
    "masses": ("mass", "R", 1),
    "charge": ("charge", "R", 1),
    "initial_charges": ("charge", "R", 1),
    "energies": ("atomic_energies", "R", 1),
    "energy_atom": ("atomic_energies", "R", 1),
    "atomic_virials": ("atomic_virials", "R", 9),
    "born_charges": ("born_charges", "R", 9),
    "magmoms": ("magmoms", "R", (1, 3)),
    "mforces": ("mforces", "R", (1, 3)),
    "sphere_moment": ("sphere_moment", "R", (1, 3)),
}
# Column -> property in the file, where the names differ.
_WRITE_NAMES = {
    "element": "species",
    "positions": "pos",
    "velocities": "vel",
    "atomic_energies": "energies",
}

_NUMBERS = {symbol: number for number, symbol in enumerate(SYMBOLS)}
_COUNT = re.compile(r"\s*([0-9]+)\s*\Z")
_INT = re.compile(r"[+-]?[0-9]+\Z")
_FLOAT = re.compile(
    r"[+-]?(?:(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|nan|inf|infinity)\Z",
    re.IGNORECASE,
)
_BOOLS = {
    "T": True,
    "F": False,
    "True": True,
    "False": False,
    "true": True,
    "false": False,
    "TRUE": True,
    "FALSE": False,
}
_DELIMITERS = {'"': '"', "'": "'", "{": "}", "[": "]"}
_NEEDS_QUOTES = frozenset("\"'{}[]=\\")
_BAD_PROPERTY_CHARS = frozenset("\"'{}[]=\\:")


# ------------------------------------------------------------------ reading


# An item of a comment line in its common form: a key, and a plain value or
# one quoted with "", '', {} or [] whole, without backslashes; "key=" with no
# value takes the next word as ASE does, so it is not common.
_ITEM = re.compile(
    r"""([^\s="'{}\[\]\\]+)"""
    r"""(?:=("[^"\\]*"|'[^'\\]*'|\{[^}\\]*\}|\[[^\]\\]*\]|[^\s="'{}\[\]\\]+))?"""
    r"""(?=\s|\Z)"""
)


def _split_items(line: str) -> list[tuple[str, str | None]]:
    """Splits a comment line into (key, value) pairs, as ASE does.

    Values may be quoted with "", '', {} or []; a backslash escapes the next
    character. A key without a value gets None.
    """
    # the common form at once; a line with anything else, character by character
    pairs, end = [], 0
    for match in _ITEM.finditer(line):
        if not line[end : match.start()].isspace() and match.start() > end:
            return _split_slowly(line)
        key, value = match.groups()
        if value and value[0] in _DELIMITERS:
            value = value[1:-1]
        pairs.append((key, value))
        end = match.end()
    if line[end:] and not line[end:].isspace():
        return _split_slowly(line)
    return pairs


def _split_slowly(line: str) -> list[tuple[str, str | None]]:
    """_split_items, character by character."""
    items = []
    item: list[list[str] | None] = [None]  # parts separated by '='
    closing = None
    escaped = False
    for char in line:
        if escaped:
            if item[-1] is None:
                item[-1] = []
            item[-1].append(char)
            escaped = False
        elif closing is not None:
            if char == closing:
                closing = None
            elif char == "\\":
                escaped = True
            else:
                item[-1].append(char)
        elif char == "\\":
            escaped = True
        elif char in _DELIMITERS:
            if item[-1] is None:
                item[-1] = []
            closing = _DELIMITERS[char]
        elif char.isspace():
            if item[-1] is not None:
                items.append(item)
                item = [None]
        elif char == "=":
            if item == [None] and items:  # "key = value"
                item = items.pop()
            item.append(None)
        else:
            if item[-1] is None:
                item[-1] = []
            item[-1].append(char)
    if item != [None]:
        items.append(item)
    pairs = []
    for parts in items:
        if parts[0] is None:
            raise ValueError("'=' without a key")
        key = "".join(parts[0])
        value = (
            None if len(parts) == 1 else "=".join("".join(p or []) for p in parts[1:])
        )
        pairs.append((key, value))
    return pairs


def _tokens(raw: str) -> list[str]:
    return re.findall(r"[^\s,]+", raw)


def _array(value: Any) -> np.ndarray | None:
    """The array of numbers or booleans that a list holds, None for any other."""
    try:
        array = np.asarray(value)
    except ValueError:  # lists of different lengths
        return None
    return array if array.dtype.kind in "biuf" else None


def _value(raw: str | None) -> Any:
    """Value of a comment-line entry: number, boolean, array, JSON or text."""
    if raw is None:
        return True
    if raw.startswith("_JSON "):
        value = json.loads(raw[len("_JSON ") :])
        array = _array(value) if isinstance(value, list) else None
        return value if array is None else array
    tokens = _tokens(raw)
    if not tokens:
        return raw
    if all(_INT.match(t) for t in tokens):
        try:
            values = np.array([int(t) for t in tokens], dtype=np.int64)
        except OverflowError:
            values = np.array([float(t) for t in tokens])
    elif all(_FLOAT.match(t) for t in tokens):
        values = np.array([float(t) for t in tokens])
    elif all(t in _BOOLS for t in tokens):
        values = np.array([_BOOLS[t] for t in tokens])
    else:
        return raw
    return values[0].item() if len(values) == 1 else values


def _numbers(key: str, raw: str | None, sizes: tuple[int, ...]) -> np.ndarray:
    tokens = _tokens(raw or "")
    if len(tokens) not in sizes or not all(map(_FLOAT.match, tokens)):
        expected = " or ".join(str(s) for s in sizes)
        raise ValueError(f"{key} must have {expected} numbers")
    return np.array(list(map(float, tokens)))


def _tensor(key: str, raw: str | None) -> np.ndarray:
    """A 3x3 tensor from 9 values in Fortran order or 6 in Voigt order."""
    values = _numbers(key, raw, (9, 6))
    if len(values) == 6:
        xx, yy, zz, yz, xz, xy = values
        return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    return values.reshape(3, 3, order="F")


def _special(key: str, raw: str | None) -> Any:
    if key == "properties":
        if raw is None:
            raise ValueError("Properties needs a value")
        return raw
    if key == "lattice":
        return _numbers("Lattice", raw, (9,)).reshape(3, 3)
    if key == "origin":
        return _numbers("Origin", raw, (3,))
    if key == "pbc":
        tokens = _tokens(raw) if raw is not None else ["T"]
        if len(tokens) not in (1, 3) or not all(t in _BOOLS for t in tokens):
            raise ValueError("pbc must have 1 or 3 booleans (T or F)")
        return np.array([_BOOLS[t] for t in tokens] * (3 // len(tokens)))
    if key == "energy":
        return float(_numbers("energy", raw, (1,))[0])
    if key == "virial":
        return _tensor("virial", raw)
    return _tensor("stress", raw) * units.EV_PER_A3_TO_GPA


def _parse_comment(reader: TextReader, line: str) -> dict[str, Any]:
    """The fields of a comment line.

    A line without '=' holds no key=value pair: it is the free comment of a
    plain XYZ file, kept whole as info["comment"], and its words are not keys.
    """
    text = line.strip()
    if "=" not in text:
        return {"comment": text} if text else {}
    fields: dict[str, Any] = {}
    try:
        for key, raw in _split_items(line):
            name = key.lower() if key.lower() in _BOX_KEYS + _VALUE_KEYS else key
            if name in fields:
                raise ValueError(f"the key {key!r} appears twice")
            if name in _BOX_KEYS + _VALUE_KEYS:
                fields[name] = _special(name, raw)
            else:
                fields[name] = _value(raw)
    except ValueError as e:
        raise reader.error(str(e)) from None
    return fields


class _Property(NamedTuple):
    """A property of the atoms: its name, type and width in the file, and the column
    that it gives."""

    name: str
    type: str
    width: int
    target: str


@functools.lru_cache(maxsize=256)
def _parse_properties(text: str) -> tuple[_Property, ...]:
    """The properties of a comment line: the same few in every frame of a file.
    ValueError says what is wrong."""
    fields = text.split(":")
    if len(fields) % 3 != 0:
        raise ValueError(f"Properties must be name:type:width triples, not {text!r}")
    properties = []
    for name, ptype, width in zip(fields[::3], fields[1::3], fields[2::3]):
        if ptype not in _KINDS or not width.isdigit() or int(width) < 1 or not name:
            raise ValueError(f"invalid property {name}:{ptype}:{width}")
        properties.append((name, ptype, int(width)))
    # The column of each property: a property named as its column, such as
    # forces, takes it; otherwise the first property that gives a known column
    # does; the others keep their own names.
    named = {
        name for name, _, _ in properties if _READ_NAMES.get(name, ("",))[0] == name
    }
    targets: list[str] = []
    for name, ptype, width in properties:
        target = name
        known = _READ_NAMES.get(name)
        taken = known is not None and known[0] != name and known[0] in named
        if known is not None and not taken and known[0] not in targets:
            widths = known[2] if isinstance(known[2], tuple) else (known[2],)
            if ptype != known[1] or width not in widths:
                forms = " or ".join(f"{name}:{known[1]}:{w}" for w in widths)
                raise ValueError(f"property {name!r} must be {forms}")
            target = known[0]
        if target in targets:
            raise ValueError(f"property {target!r} appears twice")
        targets.append(target)
    if "positions" not in targets:
        raise ValueError("Properties has no pos property")
    return tuple(_Property(*p, target) for p, target in zip(properties, targets))


def _atom_count(reader: TextReader, text: str) -> int:
    match = _COUNT.match(text)
    if match is None:
        raise reader.error(f"expected the number of atoms, found {text.strip()[:40]!r}")
    return int(match.group(1))


def _elements(
    reader: TextReader, codes: np.ndarray, categories: list[str], first_line: int
) -> pl.Series:
    symbols = tuple(c.capitalize() for c in categories)
    for code, symbol in enumerate(symbols):
        if symbol not in _NUMBERS:
            row = int(np.flatnonzero(codes == code)[0])
            raise reader.error(
                f"unknown element {categories[code]!r}", first_line + row
            )
    return _element_values(symbols).gather(codes)


@functools.lru_cache(maxsize=256)
def _element_values(symbols: tuple[str, ...]) -> pl.Series:
    """The element column of the symbols, to gather the atoms' from: the
    same few in every frame of a file."""
    return strings(np.arange(len(symbols)), list(symbols), "element", ELEMENT_DTYPE)


def _column(
    reader: TextReader,
    target: str,
    ptype: str,
    width: int,
    values: Any,
    first_line: int,
) -> pl.Series:
    """The column `target` from the values of one property."""
    if target == "element" and ptype == "S":
        return _elements(reader, *values, first_line)
    if target == "element":  # atomic numbers
        bad = np.flatnonzero((values < 0) | (values >= len(SYMBOLS)))
        if bad.size:
            raise reader.error(
                f"unknown atomic number {values[bad[0]]}", first_line + int(bad[0])
            )
        return _element_values(SYMBOLS).gather(values.astype(np.uint32))
    if ptype == "S":
        codes, categories = values
        series = strings(codes.ravel(), categories, target)
        return series.reshape((-1, width)) if width > 1 else series
    if target in ("atomic_virials", "born_charges"):
        values = values.reshape(-1, 3, 3)
    return pl.Series(target, values)


def _header(
    reader: TextReader,
) -> tuple[int, dict[str, Any], tuple[_Property, ...] | None]:
    """The number of atoms, the fields of the comment line, and the properties of
    the atoms, None for a plain XYZ file."""
    count = _atom_count(reader, reader.readline())
    fields = _parse_comment(reader, reader.readline())
    text = fields.pop("properties", None)
    try:
        return count, fields, None if text is None else _parse_properties(text)
    except ValueError as e:
        raise reader.error(str(e)) from None


def _table(
    reader: TextReader, count: int, properties: tuple[_Property, ...]
) -> list[Any]:
    """The values of each property, as TextReader.table gives them."""
    return reader.table(
        count,
        [
            # vel is in Å/fs; the shift converts it to Å/ps exactly.
            (
                _KINDS[p.type],
                p.width,
                3 if (p.name, p.target) == ("vel", "velocities") else 0,
            )
            for p in properties
        ],
    )


def _read(source: Source, position: FramePosition) -> System:
    reader = source.reader(*position)
    count, fields, properties = _header(reader)
    comment_line = reader.line
    plain = properties is None
    if properties is None:
        properties = _parse_properties(_DEFAULT_PROPERTIES)
    columns: dict[str, pl.Series | None] = {}
    momenta = None
    try:
        arrays = _table(reader, count, properties)
        for (name, ptype, width, target), values in zip(properties, arrays):
            if name == "momenta" and target == "velocities":
                columns[target] = None  # filled in below, once masses are known
                momenta = values
            else:
                columns[target] = _column(
                    reader, target, ptype, width, values, comment_line + 1
                )
    except FileFormatError as e:
        if not plain:
            raise
        # without Properties: say what a line of a plain XYZ file holds
        location = f"{e.path}:{e.line}: " if e.line is not None else f"{e.path}: "
        message = str(e).removeprefix(location)
        raise FileFormatError(
            f"{message}; without Properties on the comment line, each line holds an "
            "element symbol and x, y, z",
            e.path,
            e.line,
        ) from None
    if momenta is not None:
        if "mass" in columns:
            masses = columns["mass"].to_numpy()
        elif "element" in columns:
            masses = ATOMIC_MASSES[columns["element"].to_physical().to_numpy()]
        else:
            raise reader.error(
                "momenta need masses, but there are neither masses nor elements",
                comment_line,
            )
        if np.any(masses <= 0):
            raise reader.error(
                "momenta need masses, but an atom has none", comment_line
            )
        columns["velocities"] = pl.Series(
            "velocities", momenta / masses[:, None] / _ASE_TIME_IN_PS
        )

    lattice = fields.pop("lattice", None)
    pbc = fields.pop("pbc", None)
    origin = fields.pop("origin", None)
    if lattice is not None and not lattice.any() and (pbc is None or not pbc.any()):
        lattice = None  # some programs write a zero Lattice for molecules
        pbc = None
    try:
        if lattice is None:
            if (pbc is not None and pbc.any()) or origin is not None:
                raise InvalidParameter("pbc and Origin need a Lattice")
            box = None
        else:
            box = Box(
                lattice,
                origin=(0.0, 0.0, 0.0) if origin is None else origin,
                pbc=True if pbc is None else pbc,
            )
        return System(table=pl.DataFrame(list(columns.values())), box=box, info=fields)
    except InvalidParameter as e:
        raise reader.error(str(e), comment_line) from None


def _scan(source: Source) -> Iterator[FramePosition]:
    reader = source.reader()
    while not reader.at_end():
        position = (reader.offset, reader.line)
        text = reader.readline()
        if not text.strip():
            # Blank lines may end the file, but frames cannot follow them.
            while not reader.at_end():
                if reader.readline().strip():
                    raise reader.error("a frame follows a blank line")
            return
        count = _atom_count(reader, text)
        try:
            reader.skip(count + 1)
        except FileFormatError as e:
            atoms = max(e.line - reader.line - 2, 0)
            raise reader.error(
                f"the frame has {count} atoms, but the file ends after {atoms}",
                e.line,
            ) from None
        yield position


# The columns that _read_quickly keeps, and those that only _read checks.
_QUICK = ("element", "positions", "forces")
_CHECKED = frozenset(
    {"velocities", "type", "id", "molecule", "mass", "charge", "image", "movable"}
)


class PackedFrames(NamedTuple):
    """The frames of files as arrays: the atoms, the forces on them, zero in a frame
    without, whether each frame has them, and the values asked for of each comment
    line."""

    atoms: Frames
    forces: np.ndarray
    has_forces: np.ndarray
    info: list[dict[str, Any]]


def _read_quickly(source: Source, position: FramePosition) -> tuple | None:
    """The atomic numbers, positions, forces, lattice, origin, pbc and fields of a
    frame in the common form, or None: then _read has it, or says what is wrong."""
    reader = source.reader(*position)
    count, fields, properties = _header(reader)
    lattice = fields.pop("lattice", None)
    # a zero Lattice is that of a molecule, for _read
    if properties is None or lattice is None or not lattice.any() or not count:
        return None
    for p in properties:
        # a column under its own name may hold anything
        if p.target in _CHECKED or (p.target in _QUICK and p.name not in _READ_NAMES):
            return None
    found = dict.fromkeys(_QUICK)
    for p, values in zip(properties, _table(reader, count, properties)):
        if p.target in _QUICK:
            found[p.target] = values
    numbers = found["element"]
    if isinstance(numbers, tuple):
        codes, categories = numbers
        known = [_NUMBERS.get(c.capitalize(), -1) for c in categories]
        numbers = np.array(known, dtype=np.int64)[codes]
    if numbers is None or numbers.min() < 0 or numbers.max() >= len(SYMBOLS):
        return None
    origin, pbc = fields.pop("origin", None), fields.pop("pbc", None)
    return (
        numbers,
        found["positions"],
        found["forces"],
        lattice,
        np.zeros(3) if origin is None else origin,
        np.ones(3, dtype=bool) if pbc is None else pbc,
        fields,
    )


def _doubtful(starts: np.ndarray, atoms: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """The frames with a number that is not finite, or with a box that may be none."""
    fine = np.logical_and.reduceat(np.isfinite(atoms).all(axis=1), starts[:-1])
    fine &= np.isfinite(boxes).all(axis=(1, 2))
    with np.errstate(all="ignore"):
        lengths = np.linalg.norm(boxes[:, :3], axis=2)
        a, b, c = np.moveaxis(boxes[:, :3] / lengths[:, :, None], 1, 0)
        shape = np.abs((a * np.cross(b, c)).sum(axis=1))
        fine &= (shape > 1e-11) & (np.abs(np.log10(lengths)) < 50).all(axis=1)
    return np.flatnonzero(~fine)


def read_packed(paths: Sequence[str], names: Sequence[str]) -> PackedFrames:
    """The frames of files as arrays, the same as from read_trajectory but without a
    System for each, for sets of so many small frames that making them takes longer
    than reading.

    Parameters
    ----------
    paths : sequence of str
        The files, extended XYZ.
    names : sequence of str
        The values to keep of the comment lines, such as energy.
    """
    frames, info = [], []
    for path in paths:
        with Source(path) as source:
            positions = list(_scan(source))
            first = len(frames)
            for position in positions:
                found = _read_quickly(source, position)
                if found is None:
                    system = _read(source, position)
                    table, box = system.table, system.box
                    if "element" not in table.columns or not len(table):
                        raise source.reader(*position).error(
                            "the frame has no atoms or no elements", position[1] + 1
                        )
                    found = (
                        table["element"].to_physical().to_numpy(),
                        table["positions"].to_numpy(),
                        table["forces"].to_numpy()
                        if "forces" in table.columns
                        else None,
                        *(box.matrix, box.origin, box.pbc, system.info),
                    )
                *arrays, fields = found
                frames.append(arrays)
                info.append({name: fields[name] for name in names if name in fields})
            read = frames[first:]
            if not read:
                continue
            starts = np.cumsum([0] + [len(f[0]) for f in read])
            atoms = np.concatenate([f[1] for f in read])
            boxes = np.array([[*f[3], f[4]] for f in read])
            forces = [np.zeros((0, 3)) if f[2] is None else f[2] for f in read]
            odd = set(_doubtful(starts, atoms, boxes).tolist())
            if not np.isfinite(np.concatenate(forces)).all():
                odd |= {k for k, f in enumerate(forces) if not np.isfinite(f).all()}
            for k in sorted(odd):
                _read(source, positions[k])  # raises, or the frame is right after all
    numbers, atoms, forces, matrices, origins, pbc = (
        zip(*frames) if frames else [()] * 6
    )
    packed = Frames.from_arrays(
        [len(n) for n in numbers], atoms, matrices, origins, pbc, numbers
    )
    return PackedFrames(
        packed,
        np.concatenate(
            [np.zeros((0, 3))]
            + [
                np.zeros((len(n), 3)) if f is None else f
                for n, f in zip(numbers, forces)
            ]
        ),
        np.array([f is not None for f in forces], dtype=bool),
        info,
    )


# ------------------------------------------------------------------ writing


def _quote(text: str) -> str:
    if text and not any(c.isspace() or c in _NEEDS_QUOTES for c in text):
        return text
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _number(value: float) -> str:
    return repr(float(value))


def _plain(value: Any) -> Any:
    """value with NumPy and read-only containers replaced for JSON."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _breaks(text: str) -> bool:
    return "\n" in text or "\r" in text


def _text(key: str, value: Any) -> str:
    """Text of an info value; _value reads it back."""
    if key in ("virial", "stress"):
        tensor = np.asarray(value, dtype=float)
        if tensor.shape != (3, 3):
            raise InvalidParameter(
                f"info[{key!r}] must be a 3x3 array to be written to extxyz"
            )
        if key == "stress":
            tensor = tensor * units.GPA_TO_EV_PER_A3
        return " ".join(_number(v) for v in tensor.ravel(order="F"))
    if key == "energy":
        if not isinstance(value, (int, float, np.integer, np.floating)) or isinstance(
            value, (bool, np.bool_)
        ):
            raise InvalidParameter("info['energy'] must be a number")
        return _number(value)
    if isinstance(value, (bool, np.bool_)):
        return "T" if value else "F"
    if isinstance(value, (int, np.integer)):
        if -(2**63) <= value < 2**63:
            return str(int(value))
    if isinstance(value, (float, np.floating)):
        return _number(value)
    if isinstance(value, str):
        try:
            parsed = _value(value)
        except ValueError:  # text that starts with "_JSON " but is not JSON
            parsed = None
        # a line break would end the comment line; JSON escapes it
        if isinstance(parsed, str) and parsed == value and not _breaks(value):
            return value
    elif isinstance(value, (np.ndarray, list, tuple)):
        array = _array(value)
        if array is not None and array.ndim == 1 and array.size > 1:
            return " ".join(_text("", v) for v in array.tolist())
    try:
        return "_JSON " + json.dumps(_plain(value))
    except TypeError:
        raise InvalidParameter(
            f"info[{key!r}] of type {type(value).__name__} cannot be written to extxyz"
        ) from None


def _comment(system: System, properties: str) -> str:
    box = system.box
    parts = [
        "Lattice=" + _quote(" ".join(_number(v) for v in box.matrix.ravel())),
        f"Properties={properties}",
        "pbc=" + _quote(" ".join("T" if p else "F" for p in box.pbc)),
    ]
    if np.any(box.origin != 0):
        parts.append("Origin=" + _quote(" ".join(_number(v) for v in box.origin)))
    for key, value in system.info.items():
        if key.lower() in _BOX_KEYS:
            raise InvalidParameter(f"the info key {key!r} is reserved in extxyz")
        if key.lower() in _VALUE_KEYS and key != key.lower():
            raise InvalidParameter(
                f"the info key {key!r} would be read back as {key.lower()!r}"
            )
        if not key:
            raise InvalidParameter("info keys cannot be empty in extxyz")
        if _breaks(key):
            raise InvalidParameter(f"the info key {key!r} holds a line break")
        parts.append(f"{_quote(key)}={_quote(_text(key, value))}")
    return " ".join(parts)


def _property(name: str, series: pl.Series) -> tuple[str, int, str, Any]:
    """(type, width, kernel kind, values) of a column."""
    if series.null_count():
        raise InvalidParameter(f"column {name!r} has missing values")
    inner, shape = series.dtype, ()
    if isinstance(inner, pl.Array):
        shape = inner.shape
        while isinstance(inner, pl.Array):
            inner = inner.inner
    width = math.prod(shape) if shape else 1
    rows = len(series)
    if inner.is_float() or inner.is_integer() or inner == pl.Boolean:
        values = series.to_numpy().reshape(rows, width)
        if inner.is_float():
            return "R", width, "f", values
        if inner.is_integer():
            return "I", width, "i", values
        return "L", width, "b", values
    if inner in (pl.String, pl.Categorical) or isinstance(inner, pl.Enum):
        flat = series.reshape((-1,)) if shape else series
        codes, categories = categorize(flat)
        if any(not c or any(ch.isspace() for ch in c) for c in categories):
            raise InvalidParameter(
                f"column {name!r} has empty values or values with blanks"
            )
        return "S", width, "s", (codes.reshape(rows, width), categories)
    raise UnsupportedFormat(
        f"column {name!r} of type {series.dtype} cannot be written to extxyz"
    )


def _write(
    file: BinaryIO, systems: Iterable[System], *, columns: Sequence[str] | None = None
) -> None:
    for system in systems:
        table = system.table
        if "element" not in table.columns:
            raise MissingProperty(
                "extxyz needs element symbols, but the system has no element column"
            )
        names = list(table.columns if columns is None else columns)
        for name in names:
            if name not in table.columns:
                raise InvalidParameter(f"the system has no column named {name!r}")
        names = ["element", "positions"] + [
            n for n in names if n not in ("element", "positions")
        ]
        properties, data, seen = [], [], set()
        for name in names:
            ptype, width, kind, values = _property(name, table[name])
            # vel is in Å/fs; the shift converts from Å/ps exactly.
            shift = -3 if name == "velocities" and kind == "f" else 0
            written = _WRITE_NAMES.get(name, name)
            if any(c.isspace() or c in _BAD_PROPERTY_CHARS for c in written):
                raise InvalidParameter(
                    f"column name {name!r} cannot be an extxyz property name"
                )
            if written in seen:
                raise InvalidParameter(
                    f"columns {name!r} and another one are both written as {written!r}"
                )
            seen.add(written)
            properties.append(f"{written}:{ptype}:{width}")
            data.append((kind, values, shift))
        header = _comment(system, ":".join(properties))
        file.write(f"{len(system)}\n{header}\n".encode())
        write_rows(file, data)


register(
    Format(
        name="extxyz",
        description="Extended XYZ, as written by ASE and GPUMD",
        extensions=(".xyz", ".extxyz"),
        read=_read,
        scan=_scan,
        write=_write,
    )
)
