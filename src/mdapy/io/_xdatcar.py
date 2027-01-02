# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""VASP XDATCAR files: the positions of each configuration of a relaxation or
of molecular dynamics. The header, as that of a POSCAR, stands once, or before
every configuration when the cell changes."""

import bisect
import re
import warnings
from collections.abc import Iterator, Sequence

import polars as pl

from mdapy.core.system import System
from mdapy.errors import FileFormatError
from mdapy.io._files import Source
from mdapy.io._poscar import read_atoms
from mdapy.io._registry import Format, FramePosition, register
from mdapy.io._text import TextReader

# the line before the positions of a configuration
_CONFIGURATION = "direct configuration="
_WORD = re.compile(rb"\S")


def _is_configuration(text: str) -> bool:
    return text.strip().lower().startswith(_CONFIGURATION)


def _header(reader: TextReader) -> int:
    """Skips a header and the line of its first configuration, to the
    coordinates, and returns the number of atoms."""
    reader.skip(5)  # comment, scale, lattice vectors
    words = reader.readline().split()
    if words and not words[0].isdigit():  # element symbols
        words = reader.readline().split()
    counts = words[
        : next((i for i, w in enumerate(words) if w.startswith("!")), len(words))
    ]
    if not counts or not all(w.isdigit() for w in counts):
        raise reader.error(f"expected the atom counts, found {' '.join(words)!r}")
    text = reader.readline()
    if not _is_configuration(text):
        raise reader.error(f"expected 'Direct configuration=', found {text[:40]!r}")
    return sum(map(int, counts))


def _frames(
    source: Source, warn: bool = True
) -> Iterator[tuple[FramePosition, FramePosition]]:
    """The start of each complete configuration and of the header it belongs
    to: the start of the header itself where one stands before it."""
    reader = source.reader()
    header, count = (0, 0), None
    while not reader.at_end():
        start = (reader.offset, reader.line)
        try:
            text = reader.readline()
            if count is None or not _is_configuration(text):
                if not _WORD.search(source.buffer, start[0]):
                    return  # blank lines at the end
                reader.offset, reader.line = start
                count, header = _header(reader), start
            reader.skip(count)
        except FileFormatError as e:
            ends = ("unexpected end of file", "the text ends")
            if not (reader.at_end() or any(words in str(e) for words in ends)):
                raise
            break
        # a last line without its end may be a number cut short
        if reader.at_end() and source.buffer[-1:] != b"\n":
            break
        yield start, header
    else:
        return
    if warn:
        warnings.warn(
            f"{source.name}: the last configuration is incomplete and left out",
            stacklevel=2,
        )


def _headers(source: Source) -> list[tuple[FramePosition, FramePosition]]:
    if "xdatcar frames" not in source.cache:
        source.cache["xdatcar frames"] = list(_frames(source, warn=False))
    return source.cache["xdatcar frames"]


def _scan(source: Source) -> Iterator[FramePosition]:
    for position, _ in _frames(source):
        yield position


def _read(
    source: Source, position: FramePosition, *, elements: Sequence[str] | None = None
) -> System:
    frames = _headers(source)
    k = bisect.bisect_left(frames, (position,))
    if k == len(frames) or frames[k][0] != position:
        raise FileFormatError(
            "the configuration is not complete", source.name, position[1] + 1
        )
    header = frames[k][1]
    cache = source.cache.setdefault("xdatcar headers", {})
    if header not in cache:
        cache[header] = read_atoms(source.reader(*header), elements, velocities=False)
    first = cache[header]
    if header == position:
        return first
    reader = source.reader(*position)
    reader.skip(1)
    (fractions,) = reader.table(len(first), [("f", 3)])
    return first.with_columns(pl.Series("positions", first.box.to_cartesian(fractions)))


register(
    Format(
        name="xdatcar",
        description="VASP XDATCAR (read only)",
        extensions=(".xdatcar",),
        patterns=("XDATCAR*",),
        read=_read,
        scan=_scan,
    )
)
