# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""LAMMPS binary dump files of the atom and custom styles, as LAMMPS
stable_30Sep2026 writes them, and as older versions did without the names of
the columns.

A frame is a header of 32-bit integers, 64-bit integers and doubles, then one
chunk of doubles for each process that wrote. The header begins with the
length of a magic string as a negative 64-bit integer, then the string, a
1 in the byte order of the machine and a revision; older files begin with the
time step."""

import struct
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import FileFormatError, InvalidParameter, UnsupportedFormat
from mdapy.io._files import Source
from mdapy.io._lammps_dump import (
    _UNITS,
    _kind,
    _plan_columns,
    _shaped_box,
    _table,
)
from mdapy.io._registry import Format, FramePosition, register

_MAGIC = (b"DUMPATOM", b"DUMPCUSTOM")
# the doubles of the box: orthogonal, triclinic, general
_BOX = {0: 6, 1: 9, 2: 12}


@dataclass
class _Frame:
    """The header of one frame, and where its chunks are."""

    order: str  # of the bytes, "<" or ">"
    timestep: int
    count: int
    shape: int
    boundary: tuple
    bounds: tuple
    width: int  # values per atom
    columns: list[str] | None
    units: str | None
    time: float | None
    chunks: list[tuple[int, int]]  # offset and number of doubles
    end: int = 0
    # for the shared code of the text dump
    box: Box | None = None
    atoms_line: int = 0


class _Cursor:
    def __init__(self, source: Source, offset: int):
        self.source, self.start, self.offset = source, offset, offset
        self.order = "<"

    def error(self, message: str) -> FileFormatError:
        return FileFormatError(
            f"{message}, in the frame at byte {self.start}", self.source.name
        )

    def bytes(self, size: int) -> bytes:
        if size < 0 or self.offset + size > len(self.source.buffer):
            raise self.error("the file ends before the frame does")
        out = bytes(self.source.buffer[self.offset : self.offset + size])
        self.offset += size
        return out

    def unpack(self, form: str) -> tuple:
        form = self.order + form
        return struct.unpack(form, self.bytes(struct.calcsize(form)))

    def text(self) -> str:
        """A string after its length."""
        (length,) = self.unpack("i")
        try:
            return self.bytes(length).decode("utf-8")
        except UnicodeDecodeError:
            raise self.error("a string of the header is not text") from None


def _plausible(cursor: _Cursor) -> bool:
    """Whether a header without a magic string makes sense in this byte order."""
    size = struct.calcsize("qqi6i")
    head = bytes(cursor.source.buffer[cursor.offset : cursor.offset + size])
    if len(head) < size:
        return False
    timestep, count, shape, *boundary = struct.unpack(cursor.order + "qqi6i", head)
    return (
        0 <= timestep < 1 << 50
        and 0 <= count < 1 << 40
        and shape in _BOX
        and all(0 <= b <= 3 for b in boundary)
    )


def _header(source: Source, offset: int) -> _Frame:
    cursor = _Cursor(source, offset)
    revision = 0
    marker = bytes(source.buffer[offset : offset + 8])
    magic = False
    for order in "<>":
        if (
            len(marker) == 8
            and -len(_MAGIC[1]) <= struct.unpack(order + "q", marker)[0] < 0
        ):
            cursor.order, magic = order, True
            break
    if magic:
        (length,) = cursor.unpack("q")
        word = cursor.bytes(-length)
        if word not in _MAGIC:
            raise cursor.error(f"the dump is of the {word!r} style, not atom or custom")
        endian, revision = cursor.unpack("ii")
        if endian != 1 or revision not in (1, 2):
            raise cursor.error(f"unknown revision {revision} of the binary format")
    elif not _plausible(cursor):
        cursor.order = ">"
        if not _plausible(cursor):
            raise cursor.error("this is not the header of a LAMMPS binary dump")
    timestep, count, shape, *boundary = cursor.unpack("qqi6i")
    if count < 0 or shape not in _BOX or not all(0 <= b <= 3 for b in boundary):
        raise cursor.error("the header holds impossible values")
    bounds = cursor.unpack(f"{_BOX[shape]}d")
    (width,) = cursor.unpack("i")
    columns = units = time = None
    if revision == 2:
        units = cursor.text() or None
        (flag,) = cursor.unpack("b")
        if flag:
            (time,) = cursor.unpack("d")
        columns = cursor.text().split()
    (processes,) = cursor.unpack("i")
    if width < 1 or processes < 0:
        raise cursor.error("the header holds impossible values")
    chunks, atoms = [], 0
    for _ in range(processes):
        (number,) = cursor.unpack("i")
        if number < 0 or number % width:
            raise cursor.error(f"a chunk of {number} values is not {width} per atom")
        chunks.append((cursor.offset, number))
        if cursor.offset + 8 * number > len(source.buffer):
            raise cursor.error("the file ends before the frame does")
        cursor.offset += 8 * number
        atoms += number // width
    if atoms != count:
        raise cursor.error(f"the chunks hold {atoms} atoms of {count}")
    return _Frame(
        cursor.order,
        timestep,
        count,
        shape,
        tuple(boundary),
        bounds,
        width,
        columns,
        units,
        time,
        chunks,
        cursor.offset,
    )


def _scan(source: Source) -> Iterator[FramePosition]:
    offset = 0
    while offset < len(source.buffer):
        end = _header(source, offset).end
        yield offset, 0
        offset = end


def _box(source: Source, frame: _Frame) -> Box:
    values = frame.bounds
    pbc = [frame.boundary[2 * k] == 0 for k in range(3)]
    if frame.shape == 2:
        a, b, c, origin = (values[k : k + 3] for k in range(0, 12, 3))
        rows = [[*v, o] for v, o in zip((a, b, c), origin)]
    else:
        rows = [list(values[2 * k : 2 * k + 2]) for k in range(3)]
        if frame.shape == 1:
            rows = [[*row, tilt] for row, tilt in zip(rows, values[6:])]
    shape = ("orthogonal", "triclinic", "general")[frame.shape]
    try:
        return _shaped_box(shape, rows, pbc)
    except InvalidParameter as e:
        raise FileFormatError(str(e), source.name) from None


def _read(
    source: Source,
    position: FramePosition,
    *,
    units: str | None = None,
    elements: Sequence[str] | None = None,
    columns: Sequence[str] | None = None,
) -> System:
    if units is not None and units not in _UNITS:
        raise InvalidParameter(f"units must be 'metal' or 'real', not {units!r}")
    frame = _header(source, position[0])
    # LAMMPS writes the units in the first frame only
    file_units = units or frame.units or _header(source, 0).units or "metal"
    if file_units not in _UNITS:
        raise UnsupportedFormat(
            f"the dump is in {file_units} units; MDAPY reads metal and real units "
            "(pass units='metal' to read the numbers unchanged)"
        )
    real = file_units == "real"
    names = list(columns) if columns is not None else frame.columns
    if names is None:
        raise InvalidParameter(
            f"{source.name} does not name its columns, as dumps of older LAMMPS "
            "versions: pass columns=, such as ['id', 'type', 'x', 'y', 'z']"
        )
    if len(names) != frame.width or len(set(names)) != len(names):
        raise InvalidParameter(
            f"columns must be {frame.width} different names, not {names}"
        )

    values = np.empty((frame.count, frame.width))
    row = 0
    for offset, number in frame.chunks:
        rows = number // frame.width
        values[row : row + rows] = np.frombuffer(
            source.buffer, frame.order + "f8", number, offset
        ).reshape(rows, frame.width)
        row += rows

    # element and typelabel are the numbers of the types, not their names
    kept = {name: k for k, name in enumerate(names)}
    for alias in ("element", "typelabel"):
        if alias in kept:
            k = kept.pop(alias)
            kept.setdefault("type", k)
    names = sorted(kept, key=kept.get)
    plan = _plan_columns(names)
    velocities = plan["vectors"].get("velocities", ())
    arrays = {}
    for name in names:
        column = values[:, kept[name]]
        if _kind(name) == "i":
            if not (np.abs(column) < 2.0**62).all():
                raise FileFormatError(
                    f"the column {name} holds no integers", source.name
                )
            arrays[name] = column.astype(np.int64)
        elif real and name in velocities:  # Å/fs to Å/ps
            arrays[name] = column * 1000.0
        else:
            arrays[name] = column.copy()
    frame.box = _box(source, frame)
    info: dict = {"timestep": frame.timestep}
    if frame.time is not None:
        info["time"] = frame.time / 1000.0 if real else frame.time
    frame.columns = names
    table = _table(None, frame, plan, arrays, real, elements)
    try:
        return System(table=table, box=frame.box, info=info)
    except InvalidParameter as e:
        raise FileFormatError(str(e), source.name) from None


register(
    Format(
        name="lammps-binary",
        description="LAMMPS binary dump (atom and custom styles, read only)",
        extensions=(".bin", ".lammpsbin"),
        read=_read,
        scan=_scan,
    )
)
