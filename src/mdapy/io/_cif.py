# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Crystallographic Information Files: the crystal of each data block."""

import re
import warnings
from collections.abc import Iterator

import numpy as np
import polars as pl

from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.elements import ATOMIC_MASSES, ELEMENT_DTYPE, SYMBOLS
from mdapy.errors import FileFormatError
from mdapy.io._cif_symbols import operations_of_symbol
from mdapy.io._cif_write import write_cif
from mdapy.io._files import Source
from mdapy.io._registry import Format, FramePosition, register

_SYMBOLS = frozenset(SYMBOLS)
# a number with an optional standard uncertainty, such as 5.4307(2)
_NUMBER = re.compile(r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)(?:\(\d+\))?")
# a term of a symmetry operation, such as -x, +1/2, 2*y or 0.5
_TERM = re.compile(r"([+-]?)(\d+(?:\.\d*)?(?:/\d+(?:\.\d*)?)?|\.\d+)?\*?([xyz]?)")
_OPERATIONS = ("_space_group_symop_operation_xyz", "_symmetry_equiv_pos_as_xyz")
_HALL = ("_space_group_name_hall", "_symmetry_space_group_name_hall")
_SYMBOL = ("_space_group_name_h-m_alt", "_symmetry_space_group_name_h-m")
_NUMBERS = ("_space_group_it_number", "_symmetry_int_tables_number")
_MAGNETIC = "_space_group_symop_magn_operation_xyz"
_CENTERING = "_space_group_symop_magn_centering_xyz"
_ANISOTROPIC = ("11", "22", "33", "12", "13", "23")
#: Moments of the images of one atom further apart than this, in Bohr
#: magnetons, are warned of.
_MOMENTS_APART = 0.05
#: Distance in Å below which images of a site made by symmetry are one atom, and
#: that up to which they are where the digits of its coordinates allow it. Atoms
#: that stay closer than the latter are warned of.
TOLERANCE = 0.01
CLOSE = 0.5
#: Error of a coordinate in units of its last digit: a half where it is rounded,
#: two thirds for 0.66.
_DIGIT = 0.7
#: Masses of the isotopes of hydrogen with symbols of their own, in amu.
_ISOTOPES = {"D": 2.01410178, "T": 3.01604928}
_COORDINATES = re.compile(rb"_atom_site[_.](fract|cartn)_")
# the charge of a type symbol, such as Fe2+ or O-
_CHARGE = re.compile(r"[A-Za-z]{1,2}(\d+(?:\.\d+)?)?([+-])")


def _lines(source: Source, position: FramePosition) -> Iterator[tuple[int, str]]:
    """The numbered lines of the data block at a position."""
    buffer = source.buffer
    offset, line = position
    while offset < len(buffer):
        end = buffer.find(b"\n", offset)
        stop = len(buffer) if end < 0 else end
        text = bytes(buffer[offset:stop]).decode("utf-8", "replace").rstrip("\r")
        line += 1
        if line > position[1] + 1 and text[:5].lower() == "data_":
            return
        yield line, text
        offset = stop + 1


def _tokens(lines, name: str) -> Iterator[tuple[str, bool, int]]:
    """The words of the lines, whether each was quoted, and its line."""
    field: list[str] | None = None
    start = 0
    for line, text in lines:
        if field is not None:  # inside a text field between lines of ;
            if text.startswith(";"):
                yield "\n".join(field), True, start
                field, text = None, text[1:]
            else:
                field.append(text)
                continue
        elif text.startswith(";"):
            field, start = [text[1:]], line
            continue
        i = 0
        while i < len(text):
            if text[i].isspace():
                i += 1
            elif text[i] == "#":
                break
            elif text[i] in "'\"":
                # a quote ends at the same quote followed by a space
                end = text.find(text[i], i + 1)
                while end >= 0 and end + 1 < len(text) and not text[end + 1].isspace():
                    end = text.find(text[i], end + 1)
                if end < 0:
                    raise FileFormatError("a quote is not closed", name, line)
                yield text[i + 1 : end], True, line
                i = end + 1
            else:
                end = i
                while end < len(text) and not text[end].isspace():
                    end += 1
                yield text[i:end], False, line
                i = end
    if field is not None:
        raise FileFormatError("a text field is not closed with ;", name, start)


def _reserved(word: str) -> bool:
    low = word.lower()
    return low.startswith(("_", "data_", "loop_", "save_", "global_", "stop_"))


def _tag(word: str) -> str:
    """A tag in lowercase, the dotted names of CIF 2 as those of CIF 1."""
    return word.lower().replace(".", "_", 1)


def _parse(source: Source, position: FramePosition):
    """The name of the data block, the values of each tag and the line of
    its first value."""
    tokens = list(_tokens(_lines(source, position), source.name))
    values: dict[str, list[str]] = {}
    lines: dict[str, int] = {}
    block, k = None, 0
    while k < len(tokens):
        word, quoted, line = tokens[k]
        low = word.lower()
        if not quoted and low.startswith("data_"):
            block = word[5:]
            k += 1
        elif not quoted and low == "loop_":
            tags = []
            k += 1
            while k < len(tokens) and not tokens[k][1] and tokens[k][0].startswith("_"):
                tags.append(_tag(tokens[k][0]))
                k += 1
            first = tokens[k][2] if k < len(tokens) else line
            row = []
            while k < len(tokens) and (tokens[k][1] or not _reserved(tokens[k][0])):
                row.append(tokens[k][0])
                k += 1
            if not tags or len(row) % len(tags):
                raise FileFormatError(
                    f"a loop of {len(tags)} tags has {len(row)} values",
                    source.name,
                    line,
                )
            for i, tag in enumerate(tags):
                values[tag], lines[tag] = row[i :: len(tags)], first
        elif not quoted and word.startswith("_"):
            if k + 1 == len(tokens) or (
                not tokens[k + 1][1] and _reserved(tokens[k + 1][0])
            ):
                raise FileFormatError(f"{word} has no value", source.name, line)
            values[_tag(word)], lines[_tag(word)] = [tokens[k + 1][0]], tokens[k + 1][2]
            k += 2
        elif not quoted and low.startswith(("save_", "global_", "stop_")):
            k += 1  # frames of dictionaries: their tags are read as the others
        else:
            raise FileFormatError(f"unexpected {word!r}", source.name, line)
    if block is None:
        raise FileFormatError("no data block (data_)", source.name, position[1] + 1)
    return block, values, lines


def _numbers(values, lines, tag: str, name: str) -> np.ndarray:
    if tag not in values:
        raise FileFormatError(f"{tag} is missing", name)
    out = []
    for word in values[tag]:
        match = _NUMBER.fullmatch(word)
        if match is None:
            raise FileFormatError(f"{tag} is not a number: {word!r}", name, lines[tag])
        out.append(float(match[1]))
    return np.array(out)


def _digits(words: list[str]) -> np.ndarray:
    """The unit of the last digit of each number, 0 for whole ones."""
    units = []
    for word in words:
        mantissa, _, exponent = _NUMBER.fullmatch(word)[1].lower().partition("e")
        decimals = len(mantissa.partition(".")[2])
        units.append(10.0 ** (int(exponent or 0) - decimals) if decimals else 0.0)
    return np.array(units)


def _cell(a, b, c, alpha, beta, gamma) -> np.ndarray:
    """Lattice vectors of cell parameters: a along x, b in the xy plane."""
    cosines = []
    for angle in (alpha, beta, gamma):
        # right angles exactly, so that orthogonal cells stay so
        cosines.append(0.0 if abs(angle - 90.0) < 1e-10 else np.cos(np.radians(angle)))
    ca, cb, cg = cosines
    sg = np.sin(np.radians(gamma))
    cy = (ca - cb * cg) / sg
    return np.array(
        [
            [a, 0.0, 0.0],
            [b * cg, b * sg, 0.0],
            [c * cb, c * cy, c * np.sqrt(1.0 - cb * cb - cy * cy)],
        ]
    )


def _operation(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and translation of a symmetry operation such as -x+1/2,y,z."""
    rows = text.replace(" ", "").lower().split(",")
    if len(rows) != 3:
        raise ValueError(f"{text!r} is not three expressions in x, y and z")
    rotation, translation = np.zeros((3, 3)), np.zeros(3)
    for i, row in enumerate(rows):
        at = 0
        while at < len(row) or at == 0:
            match = _TERM.match(row, at)
            sign, number, axis = match.groups()
            if (not number and not axis) or (at and not sign):
                raise ValueError(f"cannot read {text!r}")
            value = 1.0
            if number:
                top, _, bottom = number.partition("/")
                value = float(top) / (float(bottom) if bottom else 1.0)
            value = -value if sign == "-" else value
            if axis:
                rotation[i, "xyz".index(axis)] += value
            else:
                translation[i] += value
            at = match.end()
    return rotation, translation


def _element(word: str) -> str | None:
    """The element of a type symbol or label, such as Fe2+, OW1 or Ca2, or D."""
    letters = re.match(r"[A-Za-z]{1,2}", word)
    if letters is None:
        return None
    pair = letters[0].capitalize()
    if pair in _SYMBOLS:
        return pair
    return pair[0] if pair[0] in _SYMBOLS or pair[0] == "D" else None


def _hydrogen(symbols: list[str]) -> tuple[list[str], list[pl.Series]]:
    """The elements of symbols, D and T as hydrogen, and a column of masses
    where there are any of them."""
    if _ISOTOPES.keys().isdisjoint(symbols):
        return symbols, []
    elements = ["H" if s in _ISOTOPES else s for s in symbols]
    masses = [_ISOTOPES.get(s) or ATOMIC_MASSES[SYMBOLS.index(s)] for s in symbols]
    if min(masses) <= 0:  # of the unknown element X
        return elements, []
    return elements, [pl.Series("mass", masses, dtype=pl.Float64)]


def _images(
    fraction: np.ndarray, error: np.ndarray, operations: list, matrix: np.ndarray
) -> list[np.ndarray]:
    """The atoms of a site in the cell: its images by the operations, those that
    the errors of its coordinates may have parted as one atom at their mean."""
    first: list[np.ndarray] = []  # of each atom, the first image and its rotation,
    rotations: list[np.ndarray] = []
    offsets: list[list[np.ndarray]] = []  # and all its images relative to it
    for rotation, translation in operations:
        image = rotation @ fraction + translation
        image -= np.floor(image)
        if first:
            offset = image - np.array(first)
            offset -= np.round(offset)
            distance = np.linalg.norm(offset @ matrix, axis=1)
            allowed = np.abs(rotation - np.array(rotations)) @ error + 1e-9
            one = (distance < TOLERANCE) | (
                (distance < CLOSE) & (np.abs(offset) <= allowed).all(axis=1)
            )
            if one.any():
                k = int(np.flatnonzero(one)[distance[one].argmin()])
                offsets[k].append(offset[k])
                continue
        first.append(image)
        rotations.append(rotation)
        offsets.append([np.zeros(3)])
    sites = [a + np.mean(o, axis=0) for a, o in zip(first, offsets)]
    sites = [s - np.floor(s) for s in sites]
    return [np.where(s < 1.0, s, 0.0) for s in sites]  # a rounding error below 0


def _warn_of_close_atoms(
    system: System, site: np.ndarray, names: list[str], partial: np.ndarray, block: str
) -> None:
    """Warns of atoms closer than CLOSE, but between partly occupied sites."""
    from mdapy.neighbor._neighbor_list import NeighborList

    pairs = NeighborList.build(system, CLOSE)
    i = np.repeat(np.arange(len(system)), np.diff(pairs.offsets))
    a, b = site[i], site[pairs.j]
    count = (a <= b) & ~(partial[a] & partial[b])
    if count.any():
        found = dict.fromkeys(zip(a[count].tolist(), b[count].tolist()))
        some = ", ".join(
            f"of {names[p]}" if p == q else f"of {names[p]} and {names[q]}"
            for p, q in list(found)[:5]
        )
        warnings.warn(
            f"data_{block}: atoms lie closer than {CLOSE} Å, the nearest "
            f"{pairs.distances[count].min():.3f} Å: those {some}; the coordinates may "
            "have too few digits for the symmetry, or the file lists the atoms of "
            "the whole cell beside the operations",
            stacklevel=2,
        )


def _optional(
    values, lines, tag: str, name: str, count: int, missing: float
) -> np.ndarray | None:
    """(count,) the numbers of a tag, with ``missing`` for . and ?; None
    without the tag."""
    if tag not in values:
        return None
    words = values[tag]
    if len(words) != count:
        raise FileFormatError(
            f"{tag} has {len(words)} values for {count} rows", name, lines[tag]
        )
    out = np.full(count, missing)
    for k, word in enumerate(words):
        if word not in (".", "?"):
            match = _NUMBER.fullmatch(word)
            if match is None:
                raise FileFormatError(
                    f"{tag} is not a number: {word!r}", name, lines[tag]
                )
            out[k] = float(match[1])
    return out


def _leave_out_dummies(values: dict, block: str) -> None:
    """Removes the dummy sites (_atom_site_calc_flag dum) from the loop."""
    flags = values.get("_atom_site_calc_flag", [])
    keep = [flag.lower() != "dum" for flag in flags]
    if all(keep):
        return
    for tag, words in values.items():
        other = tag.startswith(("_atom_site_aniso", "_atom_site_moment"))
        if tag.startswith("_atom_site_") and not other and len(words) == len(keep):
            values[tag] = [w for w, k in zip(words, keep) if k]
    warnings.warn(
        f"data_{block}: {keep.count(False)} dummy sites are left out", stacklevel=3
    )


def _site_rows(values, lines, tag: str, name: str, labels: list[str]) -> list[int]:
    """The sites that the labels of another loop, such as that of the
    displacement parameters, name."""
    of = {label: k for k, label in enumerate(labels)}
    rows = []
    for word in values[tag]:
        if word not in of:
            raise FileFormatError(
                f"{tag} names {word!r}, which is no atom site", name, lines[tag]
            )
        rows.append(of[word])
    return rows


def _charges(values, lines, name: str, count: int) -> np.ndarray | None:
    """(count,) the oxidation numbers of the sites, from their types; None where
    the file gives none."""
    types = values.get("_atom_site_type_symbol")
    if types is None or len(types) != count:
        return None
    of = {}
    if "_atom_type_oxidation_number" in values:
        kinds = values.get("_atom_type_symbol", [])
        numbers = _optional(
            values, lines, "_atom_type_oxidation_number", name, len(kinds), 0.0
        )
        of = dict(zip(kinds, numbers))
    charges = np.zeros(count)
    for k, word in enumerate(types):
        if word in of:
            charges[k] = of[word]
        elif match := _CHARGE.fullmatch(word):
            charges[k] = float(match[1] or 1) * (-1 if match[2] == "-" else 1)
    return charges if charges.any() else None


def _displacements(
    values, lines, name: str, labels: list[str], matrix: np.ndarray
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The isotropic U (sites,) and the Cartesian tensors (sites, 3, 3) of the
    sites, in square Å; NaN where unknown."""
    count = len(labels)
    iso = _optional(values, lines, "_atom_site_u_iso_or_equiv", name, count, np.nan)
    if iso is None:
        iso = _optional(values, lines, "_atom_site_b_iso_or_equiv", name, count, np.nan)
        if iso is not None:
            iso = iso / (8 * np.pi**2)
    kind = next((k for k in "ub" if f"_atom_site_aniso_{k}_11" in values), None)
    if kind is None or "_atom_site_aniso_label" not in values:
        return iso, None
    rows = _site_rows(values, lines, "_atom_site_aniso_label", name, labels)
    parts = []
    for ij in _ANISOTROPIC:
        tag = f"_atom_site_aniso_{kind}_{ij}"
        part = _optional(values, lines, tag, name, len(rows), np.nan)
        if part is None:
            raise FileFormatError(f"{tag} is missing", name)
        parts.append(part)
    u = np.stack(parts, axis=1)[:, [0, 3, 4, 3, 1, 5, 4, 5, 2]].reshape(-1, 3, 3)
    if kind == "b":
        u = u / (8 * np.pi**2)
    # CIF refers U to the reciprocal vectors made unit long
    reciprocal = np.linalg.norm(np.linalg.inv(matrix), axis=0)
    tensors = np.full((count, 3, 3), np.nan)
    tensors[rows] = matrix.T @ (np.outer(reciprocal, reciprocal) * u) @ matrix
    equivalent = np.trace(tensors, axis1=1, axis2=2) / 3
    iso = equivalent if iso is None else np.where(np.isnan(iso), equivalent, iso)
    return iso, tensors


def _moments(
    values, lines, name: str, labels: list[str], matrix: np.ndarray
) -> np.ndarray | None:
    """(sites, 3) the Cartesian magnetic moments of the sites in Bohr magnetons."""
    if "_atom_site_moment_label" not in values:
        return None
    rows = _site_rows(values, lines, "_atom_site_moment_label", name, labels)
    for kind in ("crystalaxis", "cartn"):
        tags = [f"_atom_site_moment_{kind}_{k}" for k in "xyz"]
        parts = [_optional(values, lines, t, name, len(rows), 0.0) for t in tags]
        if all(p is not None for p in parts):
            break
    else:
        raise FileFormatError(
            "the moments need _atom_site_moment.crystalaxis_x, _y and _z, or "
            ".Cartn_x, _y and _z",
            name,
            lines["_atom_site_moment_label"],
        )
    found = np.stack(parts, axis=1)
    if kind == "crystalaxis":  # components along the unit lattice vectors
        found = (found / np.linalg.norm(matrix, axis=1)) @ matrix
    moments = np.zeros((len(labels), 3))
    moments[rows] = found
    return moments


def _magnetic_operation(text: str) -> tuple[np.ndarray, np.ndarray, int]:
    """Rotation, translation and time reversal of x,y,z,+1."""
    parts = text.replace(" ", "").split(",")
    if len(parts) != 4 or parts[3] not in ("1", "+1", "-1"):
        raise ValueError(f"{text!r} is not x, y, z expressions and +1 or -1")
    return (*_operation(",".join(parts[:3])), int(parts[3]))


def _symmetry(values, lines, name: str, block: str, cell: list[float]):
    """The operations of the block and their time reversals."""
    if _MAGNETIC in values:
        try:
            operations = [_magnetic_operation(t) for t in values[_MAGNETIC]]
            centering = [
                _magnetic_operation(t) for t in values.get(_CENTERING, ["x,y,z,+1"])
            ]
        except ValueError as e:
            raise FileFormatError(str(e), name, lines[_MAGNETIC]) from None
        every = [
            (rc @ r, rc @ t + tc, s * sc)
            for rc, tc, sc in centering
            for r, t, s in operations
        ]
        return [(r, t) for r, t, _ in every], np.array([s for *_, s in every])
    tag = next((t for t in _OPERATIONS if t in values), None)
    if tag is not None:
        try:
            operations = [_operation(text) for text in values[tag]]
        except ValueError as e:
            raise FileFormatError(str(e), name, lines[tag]) from None
    else:
        operations = _of_symbols(values, lines, name, block, cell)
    return operations, np.ones(len(operations), dtype=int)


def _of_symbols(values, lines, name: str, block: str, cell: list[float]):
    """The operations of a block that has none, from its space group."""

    def first(tags):
        return next(
            (t for t in tags if t in values and values[t][0] not in (".", "?")), None
        )

    hall, symbol, number = first(_HALL), first(_SYMBOL), first(_NUMBERS)
    given = next((t for t in (symbol, hall, number) if t is not None), None)
    plain = given is None or values[given][0].replace(" ", "") in ("1", "P1")
    if plain:
        return [(np.eye(3), np.zeros(3))]
    problem = "its number alone does not tell the setting"
    if hall is not None or symbol is not None:
        try:
            return operations_of_symbol(
                None if hall is None else values[hall][0],
                None if symbol is None else values[symbol][0],
                np.array(cell),
            )
        except ValueError as e:
            problem = str(e)
    raise FileFormatError(
        f"data_{block} gives the space group {values[given][0]} but not its symmetry "
        f"operations, and {problem}",
        name,
        lines[given],
    )


def _carried(
    sites: list, fractions: np.ndarray, operations: list, signs, per_site, transform
):
    """(atoms, ...) a quantity of each atom of the cell: that of its site turned
    by the operations that bring the site to it, and the largest difference of
    the turned values of one atom."""
    out, apart = [], 0.0
    for found, fraction, value in zip(sites, fractions, per_site):
        atoms = np.array(found).reshape(-1, 3)
        images = np.array([r @ fraction + t for r, t in operations])
        offset = images[:, None] - atoms[None]
        offset -= np.round(offset)
        nearest = np.linalg.norm(offset, axis=2).argmin(axis=1)
        turned = np.array(
            [transform(r, s, value) for (r, _), s in zip(operations, signs)]
        )
        for k in range(len(atoms)):
            same = turned[nearest == k]
            mean = same.mean(axis=0)
            apart = max(apart, float(np.nan_to_num(np.abs(same - mean)).max()))
            out.append(mean)
    return np.array(out), apart


def _read(source: Source, position: FramePosition) -> System:
    name = source.name
    block, values, lines = _parse(source, position)
    _leave_out_dummies(values, block)
    missing = [
        tag
        for tag in ("_cell_length_a", "_cell_length_b", "_cell_length_c")
        if tag not in values
    ]
    if missing:
        raise FileFormatError(
            f"data_{block} has no {missing[0]}", name, position[1] + 1
        )
    lengths = [_numbers(values, lines, f"_cell_length_{k}", name)[0] for k in "abc"]
    angles = [
        _numbers(values, lines, f"_cell_angle_{k}", name)[0]
        if f"_cell_angle_{k}" in values
        else 90.0
        for k in ("alpha", "beta", "gamma")
    ]
    matrix = _cell(*lengths, *angles)
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12:
        raise FileFormatError(
            f"data_{block} has no cell of volume", name, position[1] + 1
        )

    if "_atom_site_fract_x" in values:
        tags = [f"_atom_site_fract_{k}" for k in "xyz"]
        fractions = np.stack([_numbers(values, lines, t, name) for t in tags], 1)
        errors = _DIGIT * np.stack([_digits(values[t]) for t in tags], 1)
    elif "_atom_site_cartn_x" in values:
        tags = [f"_atom_site_cartn_{k}" for k in "xyz"]
        cartesian = np.stack([_numbers(values, lines, t, name) for t in tags], 1)
        inverse = np.linalg.inv(matrix)
        fractions = cartesian @ inverse
        errors = _DIGIT * np.stack([_digits(values[t]) for t in tags], 1)
        errors = errors @ np.abs(inverse)
    else:
        raise FileFormatError(
            f"data_{block} has no atom sites (_atom_site_fract_x)",
            name,
            position[1] + 1,
        )
    kind = "_atom_site_type_symbol"
    kind = kind if kind in values else "_atom_site_label"
    if kind not in values:
        raise FileFormatError(f"data_{block} names no elements", name, position[1] + 1)
    elements = []
    typed = kind == "_atom_site_type_symbol"
    for word in values[kind]:
        # T alone is tritium as a type; labels such as T1 are of other sites
        tritium = typed and re.fullmatch(r"T(\d?[+-])?", word)
        element = "T" if tritium else _element(word)
        if element is None:
            raise FileFormatError(f"unknown element {word!r}", name, lines[kind])
        elements.append(element)
    if len(elements) != len(fractions):
        raise FileFormatError(
            f"{kind} and the coordinates of the sites differ in number",
            name,
            lines[kind],
        )
    unclear = [
        word
        for word in dict.fromkeys(() if typed else values[kind])
        if word[1:2].isupper()
        and word[:2].capitalize() in _SYMBOLS
        and (word[0] in _SYMBOLS or word[0] == "D")
    ]
    if unclear:
        some = ", ".join(f"{w} as {_element(w)}, not {w[0]}" for w in unclear[:5])
        warnings.warn(
            f"data_{block}: the file gives no types (_atom_site_type_symbol), and "
            f"{len(unclear)} labels may name two elements; read {some}",
            stacklevel=2,
        )
    # unknown occupancies, such as ?, count as 1
    partial = np.zeros(len(elements), dtype=bool)
    for k, word in enumerate(values.get("_atom_site_occupancy", ())[: len(elements)]):
        match = _NUMBER.fullmatch(word)
        partial[k] = match is not None and float(match[1]) < 1 - 1e-6
    if partial.any():
        warnings.warn(
            f"data_{block}: {partial.sum()} of {len(elements)} sites are partly occupied; "
            "every atom of them is kept, so atoms may lie on top of each other",
            stacklevel=2,
        )

    count = len(elements)
    labels = values.get("_atom_site_label", [])
    if len(labels) != count:
        labels = []
    iso, tensors = _displacements(values, lines, name, labels or [""] * count, matrix)
    moments = _moments(values, lines, name, labels or [""] * count, matrix)
    operations, signs = _symmetry(values, lines, name, block, [*lengths, *angles])
    if moments is not None and _MAGNETIC not in values and len(operations) > 1:
        raise FileFormatError(
            f"data_{block} has moments and symmetry operations, but no magnetic ones "
            "(_space_group_symop_magn_operation.xyz)",
            name,
            lines["_atom_site_moment_label"],
        )

    found = [_images(f, e, operations, matrix) for f, e in zip(fractions, errors)]
    site = np.repeat(
        np.arange(len(found)), np.array([len(f) for f in found], dtype=int)
    )
    kinds, masses = _hydrogen([elements[k] for k in site])
    sites = np.array([s for f in found for s in f]).reshape(-1, 3)
    columns = [
        pl.Series("element", kinds, dtype=ELEMENT_DTYPE),
        pl.Series("positions", sites @ matrix, dtype=pl.Array(pl.Float64, 3)),
    ]
    if labels:
        columns.append(pl.Series("site_label", [labels[k] for k in site], pl.String))
    charges = _charges(values, lines, name, count)
    if charges is not None:
        columns.append(pl.Series("charge", charges[site], pl.Float64))
    if partial.any():
        occupancy = _optional(values, lines, "_atom_site_occupancy", name, count, 1.0)
        columns.append(pl.Series("occupancy", occupancy[site], pl.Float64))
    if iso is not None:
        columns.append(pl.Series("u_iso", iso[site], pl.Float64))
    turn = matrix.T
    back = np.linalg.inv(turn)
    if tensors is not None:
        turned, _ = _carried(
            found,
            fractions,
            operations,
            signs,
            tensors,
            lambda r, _, u: (turn @ r @ back) @ u @ (turn @ r @ back).T,
        )
        columns.append(
            pl.Series("u_aniso", turned.reshape(-1, 9), pl.Array(pl.Float64, 9))
        )
    groups = values.get("_atom_site_disorder_group", [])
    if len(groups) == count and not {".", "?"}.issuperset(groups):
        written = ["" if g in (".", "?") else g for g in groups]
        columns.append(
            pl.Series("disorder_group", [written[k] for k in site], pl.String)
        )
    if moments is not None:
        # an axial vector, which time reversal turns round
        turned, apart = _carried(
            found,
            fractions,
            operations,
            signs,
            moments,
            lambda r, s, m: s * np.linalg.det(r) * (turn @ r @ back) @ m,
        )
        if apart > _MOMENTS_APART:
            warnings.warn(
                f"data_{block}: the moments do not follow the symmetry: the images "
                f"of one atom differ by up to {apart:.2f} μB, and their mean is kept",
                stacklevel=2,
            )
        columns.append(
            pl.Series("magmoms", turned.reshape(-1, 3), pl.Array(pl.Float64, 3))
        )
    table = pl.DataFrame([*columns, *masses])
    system = System(table=table, box=Box(matrix), info={"name": block})
    names = values.get("_atom_site_label", [])
    if len(names) != len(elements):
        names = [f"site {k + 1} ({e})" for k, e in enumerate(elements)]
    _warn_of_close_atoms(system, site, names, partial, block)
    return system


def _scan(source: Source) -> Iterator[FramePosition]:
    """The start of each data block with atom sites, or of the first block of a
    file without any."""
    buffer, offset, line = source.buffer, 0, 0
    block, sites, found = None, False, False
    while offset < len(buffer):
        end = buffer.find(b"\n", offset)
        stop = len(buffer) if end < 0 else end
        text = bytes(buffer[offset:stop]).lstrip().lower()
        if text.startswith(b"data_"):
            if block is not None and sites:
                found = True
                yield block
            block, sites = (offset, line), False
        elif _COORDINATES.search(text):
            sites = True
        offset, line = stop + 1, line + 1
    if block is not None and sites:
        yield block
    elif not found:
        yield _first_block(source)


def _first_block(source: Source) -> FramePosition:
    """The first block of a file without atom sites, for its error."""
    buffer, offset, line = source.buffer, 0, 0
    while offset < len(buffer):
        if bytes(buffer[offset : offset + 5]).lower() == b"data_":
            return offset, line
        end = buffer.find(b"\n", offset)
        if end < 0:
            break
        offset, line = end + 1, line + 1
    return 0, 0  # reading it tells that it has no block


register(
    Format(
        name="cif",
        description="Crystallographic Information File",
        extensions=(".cif", ".mcif"),
        read=_read,
        scan=_scan,
        write=write_cif,
    )
)
