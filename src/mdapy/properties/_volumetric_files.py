# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Fields on a grid from the files of other programs: Gaussian's cube, and
VASP's CHGCAR, CHG, LOCPOT and ELFCAR."""

import math
import os
import re
import warnings
from collections.abc import Sequence

import numpy as np
import polars as pl

from mdapy.calculators._dft.calculator import BOHR, HARTREE
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.elements import ELEMENT_DTYPE, SYMBOLS, atomic_numbers
from mdapy.errors import FileFormatError, InvalidParameter, MissingProperty
from mdapy.io._files import COMPRESSION_SUFFIXES, Source, open_output
from mdapy.io._poscar import read_atoms
from mdapy.io._text import TextReader
from mdapy.properties._electronic import VolumetricField

# The units of the values of a cube: that of the field, and its size in it.
_UNITS = {
    "e/bohr^3": ("e/Å^3", BOHR**-3),
    "e/Å^3": ("e/Å^3", 1.0),
    "muB/bohr^3": ("muB/Å^3", BOHR**-3),
    "Ha": ("eV", HARTREE),
    "Ry": ("eV", 0.5 * HARTREE),
    "eV": ("eV", 1.0),
    "Ha/bohr^3": ("eV/Å^3", HARTREE / BOHR**3),
    "": ("", 1.0),
}
# The unit a cube is written in, of each unit of a field.
_WRITTEN = {
    "e/Å^3": "e/bohr^3",
    "muB/Å^3": "muB/bohr^3",
    "eV": "Ha",
    "eV/Å^3": "Ha/bohr^3",
    "": "",
}
# The second line of a cube of write_cube, before the unit.
_TAG = "MDAPY: periodic grid without the repeated planes, values in "

# Of each kind of file of VASP, the names of its grids by their number, and
# the units of the first and of the others.
_VASP = {
    "chgcar": (
        {
            1: ("density",),
            2: ("density", "magnetization"),
            4: ("density", "magnetization_x", "magnetization_y", "magnetization_z"),
        },
        ("e/Å^3", "muB/Å^3"),
    ),
    "locpot": (
        {
            1: ("potential",),
            2: ("potential_up", "potential_down"),
            4: ("potential", "field_x", "field_y", "field_z"),
        },
        ("eV", "eV"),
    ),
    "elfcar": ({1: ("elf",), 2: ("elf_up", "elf_down")}, ("", "")),
}
_PREFIXES = {
    "CHG": "chgcar",
    "AECCAR": "chgcar",
    "PARCHG": "chgcar",
    "LOCPOT": "locpot",
    "ELFCAR": "elfcar",
}
_SUFFIXES = {
    ".cube": "cube",
    ".cub": "cube",
    ".chgcar": "chgcar",
    ".chg": "chgcar",
    ".locpot": "locpot",
    ".elfcar": "elfcar",
}

# Fortran leaves out the E of an exponent of three digits: 0.12-100
_EXPONENT = re.compile(r"(?<=[\d.])([+-]\d{3})(?!\d)")


def read_volumetric(
    path: str | os.PathLike,
    *,
    format: str | None = None,
    unit: str | None = None,
    repeated: bool | None = None,
    elements: Sequence[str] | None = None,
) -> tuple[System, dict[str, VolumetricField]]:
    """Reads the atoms and the fields on the grid of a cube file, or of
    VASP's CHGCAR, CHG, AECCAR, PARCHG, LOCPOT and ELFCAR.

    Parameters
    ----------
    path : str or os.PathLike
        The file; one compressed with gzip, bzip2, xz or zstd is decompressed.
    format : str, optional
        "cube", "chgcar", "locpot" or "elfcar". By default by the name of the
        file: ``.cube`` and ``.cub``, or a name that begins with, or whose
        extension is, that of the file of VASP.
    unit : str, optional
        Of a cube, the unit of its values, which the file does not hold:
        "e/bohr^3", "e/Å^3", "muB/bohr^3", "Ha", "Ry", "eV", "Ha/bohr^3" or ""
        for none. By default that of ``write_cube`` where it wrote the file,
        else "e/bohr^3", an electron density.
    repeated : bool, optional
        Of a cube, whether its last plane along each axis is the first one
        again, which is then left out. By default found from the planes and
        the atoms.
    elements : sequence of str, optional
        Of a file of VASP 4, which has no line of elements, the element of
        each of its atom counts.

    Returns
    -------
    tuple
        The System of the atoms, periodic along a, b and c, and a dict of
        ``VolumetricField``: "field" of a cube; "density" with
        "magnetization", or "magnetization_x", "magnetization_y" and
        "magnetization_z", of a CHGCAR; "potential", "potential_up" and
        "potential_down", or "potential", "field_x", "field_y" and "field_z",
        of a LOCPOT; "elf", or "elf_up" and "elf_down", of an ELFCAR.

    Raises
    ------
    FileFormatError
        For a file that is damaged or cut short, or of a form not read.
    InvalidParameter
        For a name that does not tell the format, a cube that does not tell
        whether its last planes are repeated, or an option of another format.
    """
    kind = _format(path) if format is None else format
    if kind != "cube" and kind not in _VASP:
        raise InvalidParameter(
            f"format must be 'cube', {', '.join(map(repr, _VASP))} or None, "
            f"not {format!r}"
        )
    if kind == "cube" and elements is not None:
        raise InvalidParameter("elements= is of files of VASP: a cube has its elements")
    if kind != "cube" and (unit is not None or repeated is not None):
        raise InvalidParameter(
            "unit= and repeated= are of cubes: the files of VASP have one form"
        )
    if unit is not None and unit not in _UNITS:
        raise InvalidParameter(
            f"unit must be one of {', '.join(map(repr, _UNITS))}, not {unit!r}"
        )
    with Source(path) as source:
        reader = source.reader()
        if kind == "cube":
            return _cube(reader, unit, repeated)
        return _vasp(reader, kind, elements)


def _format(path: str | os.PathLike) -> str:
    """The format of a file by its name."""
    name = os.path.basename(os.fspath(path))
    stem, suffix = os.path.splitext(name)
    if suffix.lower() in COMPRESSION_SUFFIXES:
        name = stem
    kind = _SUFFIXES.get(os.path.splitext(name)[1].lower())
    if kind is None:
        kind = next((k for p, k in _PREFIXES.items() if name.startswith(p)), None)
    if kind is None:
        raise InvalidParameter(
            f"the name {name!r} does not tell the format of the grid; pass format="
            "'cube', 'chgcar', 'locpot' or 'elfcar'"
        )
    return kind


def _by_line(reader: TextReader, count: int) -> np.ndarray:
    """The next count values, line by line: for numbers whose exponents have
    no E, and to name the line of what is no number."""
    out: list[float] = []
    while len(out) < count:
        words = _EXPONENT.sub(r"E\1", reader.readline()).split()
        try:
            out.extend(map(float, words))
        except ValueError:
            raise reader.error(f"expected numbers, found {' '.join(words)!r}") from None
    if len(out) > count:
        raise reader.error(f"more values than the {count} of the grid")
    return np.array(out)


def _finite(reader: TextReader, values: np.ndarray) -> np.ndarray:
    if not np.isfinite(values).all():
        raise reader.error("the grid has values that are not finite")
    return values


def _numbers(reader: TextReader, count: int, what: str) -> tuple[int, np.ndarray]:
    """The integer and the three numbers of a line of the head of a cube."""
    words = reader.readline().split()
    try:
        values = int(words[0]), np.array([float(w) for w in words[count - 3 : count]])
    except (IndexError, ValueError):
        values = 0, np.empty(0)
    if len(values[1]) != 3 or not np.isfinite(values[1]).all():
        raise reader.error(f"expected {what}, found {' '.join(words)!r}")
    return values


def _cube(
    reader: TextReader, unit: str | None, repeated: bool | None
) -> tuple[System, dict[str, VolumetricField]]:
    comment, second = reader.readline().strip(), reader.readline().strip()
    if second.startswith(_TAG.strip()):  # of write_cube
        repeated = False if repeated is None else repeated
        unit = second[len(_TAG) :] if unit is None else unit
        if unit not in _UNITS:
            raise reader.error(f"unknown unit {unit!r}")
    unit = "e/bohr^3" if unit is None else unit

    atoms, origin = _numbers(reader, 4, "the number of atoms and the origin")
    # a fifth number is that of the values at each point
    several = reader.buffer[: reader.offset].splitlines()[-1].split()[4:]
    if several and several != [b"1"]:
        raise reader.error("several values at each point; one is read")
    if atoms < 0:
        raise reader.error("a cube of molecular orbitals, which is not read")
    counts, steps = [], []
    for _ in range(3):
        n, step = _numbers(reader, 4, "a number of points and the step between them")
        if n < 0:
            raise reader.error(
                "a negative number of points: programs disagree on whether it means "
                "bohr or Å"
            )
        if n == 0:
            raise reader.error("a grid without points")
        counts.append(n)
        steps.append(step)
    rows = [
        _numbers(reader, 5, "an atomic number, a charge and a position")
        for _ in range(min(atoms, len(reader.buffer)))
    ]
    numbers = np.array([z for z, _ in rows], dtype=np.int64)
    if atoms and not (1 <= numbers.min() and numbers.max() < len(SYMBOLS)):
        raise reader.error("an atomic number of no element")
    positions = np.array([p for _, p in rows]).reshape(-1, 3) * BOHR

    size = math.prod(counts)
    offset, line = reader.offset, reader.line
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # text that is not all numbers
            values = np.fromstring(reader.buffer[offset:], dtype=float, sep=" ")
    except (DeprecationWarning, ValueError):
        values = np.empty(0)
    if len(values) != size:
        # a point takes two bytes: no array of a damaged count is filled
        if size > len(reader.buffer) - offset:
            raise reader.error("unexpected end of file")
        values = _by_line(reader, size)
        while not reader.at_end():
            if reader.readline().strip():
                raise reader.error(f"more values than the {size} of the grid")
        reader.line = line
    values = _finite(reader, values).reshape(counts)

    steps = np.array(steps) * BOHR
    if abs(np.linalg.det(steps)) == 0:
        raise reader.error("the steps of the grid are linearly dependent")
    if repeated is None:
        repeated = _repeats(values, steps, origin * BOHR, positions)
    if repeated:
        if min(counts) < 2:
            raise InvalidParameter("repeated: an axis has one plane, not two")
        values = values[:-1, :-1, :-1]
    box = Box(steps * np.array(values.shape)[:, None], origin=origin * BOHR, pbc=True)
    columns = [
        pl.Series("element", [SYMBOLS[z] for z in numbers], dtype=ELEMENT_DTYPE),
        pl.Series("positions", positions, dtype=pl.Array(pl.Float64, 3)),
    ]
    system = System(table=pl.DataFrame(columns), box=box, info={"comment": comment})
    name, factor = _UNITS[unit]
    values = np.ascontiguousarray(values * factor)
    return system, {"field": VolumetricField(values=values, box=box, unit=name)}


def _repeats(
    values: np.ndarray, steps: np.ndarray, origin: np.ndarray, positions: np.ndarray
) -> bool:
    """Whether the last plane of a cube along each axis is its first again."""
    found = set()
    for axis, n in enumerate(values.shape):
        if n < 2:
            continue
        first, second, before, last = (
            values.take(i, axis=axis) for i in (0, 1, n - 2, n - 1)
        )
        # equal to the digits of the file
        close = 2e-5 * max(np.abs(first).max(), np.abs(last).max())
        apart = np.abs(first - last).max()
        change = max(np.abs(second - first).max(), np.abs(before - last).max())
        if apart > close:
            found.add(False)
        elif change > 10 * close:
            # The planes on the two sides of a mirror half a step below the
            # first are equal too, without being one: the atoms tell.
            places = (positions - origin) @ np.linalg.inv(steps) / values.shape
            images = places.copy()
            images[:, axis] = -places[:, axis] - 1.0 / n
            for image in images:
                gaps = places - image
                gaps = np.abs(gaps - np.rint(gaps)) * values.shape  # in steps
                if gaps.max(axis=1).min() > 0.1:
                    found.add(True)
                    break
        # else the field does not change there, as in vacuum: it tells nothing
    if len(found) != 1:
        raise InvalidParameter(
            "the cube does not tell whether its last plane along each axis is the "
            "first one again; pass repeated=True if it is, else repeated=False"
        )
    return found.pop()


def _vasp(
    reader: TextReader, kind: str, elements: Sequence[str] | None
) -> tuple[System, dict[str, VolumetricField]]:
    system = read_atoms(reader, elements, velocities=False)
    line = ""
    while not line.strip():
        line = reader.readline()
    grid = line.split()
    if len(grid) != 3 or not all(w.isdigit() and int(w) for w in grid):
        raise reader.error(f"expected the points of the grid, found {line.strip()!r}")
    blocks = [_block(reader, grid)]
    while _next_block(reader, grid):
        blocks.append(_block(reader, grid))
    names, units = _VASP[kind]
    if len(blocks) not in names:
        raise reader.error(
            f"{len(blocks)} grids; {kind.upper()} has {' or '.join(map(str, names))}"
        )
    # CHGCAR holds the density times the volume of the cell
    scale = 1.0 / system.box.volume if kind == "chgcar" else 1.0
    return system, {
        name: VolumetricField(
            values=np.ascontiguousarray(values * scale),
            box=system.box,
            unit=units[min(i, 1)],
        )
        for i, (name, values) in enumerate(zip(names[len(blocks)], blocks))
    }


def _block(reader: TextReader, grid: list[str]) -> np.ndarray:
    """The values of a grid of VASP, the first axis the fastest, as many on
    each line as on the first."""
    shape = tuple(int(w) for w in grid)
    count = math.prod(shape)
    offset, line = reader.offset, reader.line
    width = min(max(len(reader.readline().split()), 1), count)
    reader.offset, reader.line = offset, line
    try:
        rows, rest = divmod(count, width)
        parts = [reader.table(rows, [("f", width)])[0].reshape(-1)]
        if rest:
            parts.append(reader.table(1, [("f", rest)])[0].reshape(-1))
        values = np.concatenate(parts)
    except FileFormatError:
        reader.offset, reader.line = offset, line
        values = _by_line(reader, count)
    return _finite(reader, values).reshape(shape, order="F")


def _next_block(reader: TextReader, grid: list[str]) -> bool:
    """Whether another grid follows: past the occupancies of the
    augmentation charges and the moments of the atoms, to its line."""
    owed = 0  # occupancies to come
    while not reader.at_end():
        words = reader.readline().split()
        if words == grid:
            return True
        if words[:1] == ["augmentation"]:
            if owed > 0 or not words[-1].isdigit():
                raise reader.error("occupancies of the augmentation are missing")
            owed = int(words[-1])
            continue
        try:
            for word in words:
                float(_EXPONENT.sub(r"E\1", word))
        except ValueError:
            raise reader.error(
                f"expected another grid of {' '.join(grid)} points, found "
                f"{' '.join(words)!r}; files of several structures are not read"
            ) from None
        owed -= len(words)
    if owed > 0:
        raise reader.error("unexpected end of file")
    return False


def write_cube(path: str | os.PathLike, system: System, field: VolumetricField) -> None:
    """Writes atoms and a field on the grid to a cube file.

    Parameters
    ----------
    path : str or os.PathLike
        The file, compressed if it ends in ``.gz``, ``.bz2``, ``.xz`` or
        ``.zst``, written whole or not at all.
    system : System
        The atoms, with elements, in the box of the field.
    field : VolumetricField
        The field, in "e/Å^3", "muB/Å^3", "eV", "eV/Å^3" or "", which goes to
        the file per bohr³ and in hartree, with six digits, its last planes
        not repeated.

    Raises
    ------
    InvalidParameter
        For a field of another box or unit, or with values that are not
        finite or as large as 1e99.
    MissingProperty
        For a system without elements.
    """
    if field.unit not in _WRITTEN:
        raise InvalidParameter(
            f"the unit of the field must be one of {', '.join(map(repr, _WRITTEN))}, "
            f"not {field.unit!r}"
        )
    box = field.box
    if not (
        np.allclose(system.box.matrix, box.matrix, rtol=0, atol=1e-6)
        and np.allclose(system.box.origin, box.origin, rtol=0, atol=1e-6)
    ):
        raise InvalidParameter("the box of the system is not that of the field")
    if "element" not in system.table.columns:
        raise MissingProperty("a cube needs elements, which the system does not have")
    if not np.isfinite(field.values).all():
        raise InvalidParameter("the field has values that are not finite")
    unit = _WRITTEN[field.unit]
    values = field.values / _UNITS[unit][1]
    # exponents of three digits would run into the value before
    if np.abs(values).max() >= 1e99:
        raise InvalidParameter("the field has values of 1e99 or more")
    values = np.where(np.abs(values) < 1e-99, 0.0, values)

    def row(first: int, *numbers: float) -> str:
        return f"{first:5d}" + "".join(f" {x:15.10f}" for x in numbers)

    lines = ["written by MDAPY", (_TAG + unit).strip()]
    lines.append(row(len(system), *(box.origin / BOHR)))
    for n, vector in zip(values.shape, box.matrix):
        lines.append(row(n, *(vector / n / BOHR)))
    numbers = atomic_numbers(system.table["element"].to_list())
    for z, position in zip(numbers.tolist(), system["positions"] / BOHR):
        lines.append(row(z, float(z), *position))
    # six values on a line, a new line after each run along the last axis
    n = values.shape[2]
    run = "\n".join("%13.5E" * min(6, n - i) for i in range(0, n, 6)) + "\n"
    with open_output(path) as file:
        file.write(("\n".join(lines) + "\n").encode())
        for plane in values:
            file.write((run * len(plane) % tuple(plane.reshape(-1).tolist())).encode())
