# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The ranges of the mass spectrum of an atom probe, which tell what an ion is, and
their RRNG and RNG files."""

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np

from mdapy.core.system import System
from mdapy.elements import SYMBOLS
from mdapy.errors import FileFormatError, InvalidParameter, UnsupportedFormat
from mdapy.io._files import COMPRESSION_SUFFIXES, Source, open_output

_ELEMENTS = frozenset(SYMBOLS[1:])
_GRAY = "808080"


def _formula(composition: Mapping[str, int]) -> str:
    return "".join(f"{e}{n if n > 1 else ''}" for e, n in composition.items())


def _numbers(values: object, name: str) -> np.ndarray:
    try:
        out = np.array(values, dtype=np.float64)
    except (TypeError, ValueError):
        out = np.array(np.nan)
    if out.ndim != 1 or not np.isfinite(out).all():
        raise InvalidParameter(f"{name} must be finite numbers, one for each range")
    out.flags.writeable = False
    return out


@dataclass(frozen=True, eq=False, repr=False)
class Ranges:
    """The ranges of the mass-to-charge ratio, and the atoms of the ions in each.

    An ion belongs to a range from ``low``, included, to ``high``, excluded.

    Parameters
    ----------
    low, high : numpy.ndarray
        (K,) float64 the limits of each range in Da. Ranges may touch but not
        overlap.
    composition : sequence of dict
        The number of atoms of each element in an ion of each range, such as
        ``{"Al": 1, "O": 2}``. Empty for a range that is no element, such as
        noise.
    name : sequence of str, optional
        The name of each range. Default the formula of its ion.
    volume : numpy.ndarray, optional
        (K,) float64 the volume of an ion in Å³, 0 where it is not known, the
        default.
    color : sequence of str, optional
        The color of each range as six hexadecimal digits, None for a range
        without. Default None for all.

    Raises
    ------
    InvalidParameter
        For different numbers of entries, ranges that are empty or overlap,
        unknown elements, and numbers of atoms, volumes or colors that are none.
    """

    low: np.ndarray
    high: np.ndarray
    composition: Sequence[Mapping[str, int]]
    name: Sequence[str] | None = None
    volume: np.ndarray | None = None
    color: Sequence[str | None] | None = None

    def __post_init__(self) -> None:
        low, high = _numbers(self.low, "low"), _numbers(self.high, "high")
        composition = tuple(dict(c) for c in self.composition)
        for ion in composition:
            for element, count in ion.items():
                if element not in _ELEMENTS:
                    raise InvalidParameter(
                        f"{element!r} is not an element: a composition is like "
                        "{'Al': 1, 'O': 2}"
                    )
                if (
                    isinstance(count, bool)
                    or not isinstance(count, (int, np.integer))
                    or count < 1
                ):
                    raise InvalidParameter(
                        f"the number of atoms of {element} must be a positive "
                        f"integer, not {count!r}"
                    )
        n = len(low)
        name = [_formula(c) or "none" for c in composition]
        if self.name is not None:
            name = [str(own) for own in self.name]
        volume = np.zeros(n) if self.volume is None else self.volume
        volume = _numbers(volume, "volume")
        color = (None,) * n if self.color is None else tuple(self.color)
        if {len(high), len(composition), len(name), len(volume), len(color)} != {n}:
            raise InvalidParameter("each range needs one entry in every argument")
        if (volume < 0).any():
            raise InvalidParameter("volumes must not be negative")
        for own in color:
            if own is not None and not re.fullmatch("[0-9A-Fa-f]{6}", str(own)):
                raise InvalidParameter(
                    f"a color is six hexadecimal digits, such as '33FFFF', not {own!r}"
                )
        if not (low < high).all():
            k = int(np.argmin(low < high))
            raise InvalidParameter(f"range {k} from {low[k]:g} to {high[k]:g} is empty")
        order = np.argsort(low)
        over = np.flatnonzero(low[order][1:] < high[order][:-1])
        if len(over):
            a, b = order[over[0]], order[over[0] + 1]
            raise InvalidParameter(
                f"the ranges {a} ({name[a]}, {low[a]:g} to {high[a]:g}) and {b} "
                f"({name[b]}, {low[b]:g} to {high[b]:g}) overlap"
            )
        for field, value in (
            ("low", low),
            ("high", high),
            ("composition", composition),
            ("name", tuple(name)),
            ("volume", volume),
            ("color", color),
        ):
            object.__setattr__(self, field, value)

    def __len__(self) -> int:
        """The number of ranges."""
        return len(self.low)

    def __repr__(self) -> str:
        return f"Ranges({len(self)}: {', '.join(dict.fromkeys(self.name))})"

    def find(self, mass_to_charge: np.ndarray) -> np.ndarray:
        """The range that each ion belongs to.

        Parameters
        ----------
        mass_to_charge : numpy.ndarray
            (M,) float64 the mass of each ion over its charge in Da.

        Returns
        -------
        numpy.ndarray
            (M,) int64 the index of the range, -1 for an ion in none.
        """
        value = np.asarray(mass_to_charge, dtype=np.float64)
        if not len(self):
            return np.full(value.shape, -1, dtype=np.int64)
        order = np.argsort(self.low)
        below = np.searchsorted(self.low[order], value, side="right") - 1
        found = order[below]
        inside = (below >= 0) & (value < self.high[found])
        return np.where(inside, found, -1).astype(np.int64)

    def atoms(self, ions: System) -> System:
        """The atoms of the ions that are in a range with elements.

        Parameters
        ----------
        ions : System
            The ions, with the column ``mass_to_charge`` in Da, such as from a
            POS or ePOS file.

        Returns
        -------
        System
            The atoms in the order of the ions, those of a molecular ion at the
            same place, with the columns of their ion, ``element``, and ``ion``,
            int64 the index of the ion in ``ions``.

        Raises
        ------
        InvalidParameter
            Without the column ``mass_to_charge``.
        """
        if "mass_to_charge" not in ions.table.columns:
            raise InvalidParameter("the ions need the column mass_to_charge in Da")
        found = self.find(ions["mass_to_charge"])
        # the atoms of all ranges behind each other, and where each range starts
        inside = [
            [e for e, n in ion.items() for _ in range(n)] for ion in self.composition
        ]
        size = np.array([len(own) for own in inside] + [0], dtype=np.int64)
        start = np.cumsum(size) - size
        every = np.array([e for own in inside for e in own], dtype=str)
        ion = np.repeat(np.arange(len(found)), size[found])
        first = np.cumsum(size[found]) - size[found]
        which = start[found][ion] + np.arange(len(ion)) - first[ion]
        atoms = System(table=ions.table[ion], box=ions.box, info=ions.info)
        return atoms.with_columns(element=every[which], ion=ion)


def _kind(path: str | os.PathLike) -> str:
    name = Path(path).name.lower()
    for suffix in COMPRESSION_SUFFIXES:
        name = name.removesuffix(suffix)
    for kind in ("rrng", "rng"):
        if name.endswith(f".{kind}"):
            return kind
    raise UnsupportedFormat(
        f"{os.fspath(path)!r} is not a file of ranges: its name ends in .rrng or .rng"
    )


def read_ranges(path: str | os.PathLike) -> Ranges:
    """Reads the ranges of an RRNG or RNG file.

    Parameters
    ----------
    path : str or os.PathLike
        The file. Its extension, .rrng or .rng, tells the format.

    Returns
    -------
    Ranges
        The ranges in the order of the file. Those of an RNG file have no
        volumes, and the color of their element if they have only one.

    Raises
    ------
    UnsupportedFormat
        For another extension.
    FileFormatError
        If the file does not follow its format, and for ranges that overlap.
    """
    kind = _kind(path)
    with Source(path) as source:
        text = bytes(source.buffer).decode("utf-8", "replace")
        lines = [
            (number, line.strip())
            for number, line in enumerate(text.splitlines(), 1)
            if line.strip() and not line.lstrip().startswith("#")
        ]
        try:
            return (_rrng if kind == "rrng" else _rng)(lines, source.name)
        except InvalidParameter as error:
            raise FileFormatError(str(error), source.name) from None


def _limits(low: str, high: str, name: str, line: int) -> tuple[float, float]:
    try:
        return float(low), float(high)
    except ValueError:
        raise FileFormatError(
            f"the limits of a range are not numbers: {low!r}, {high!r}", name, line
        ) from None


# key:value, where a space may follow the colon and the value may be missing
_ENTRY = re.compile(r"(\w+):\s*([^\s:]*)(?=\s|$)")


def _rrng(lines: list[tuple[int, str]], name: str) -> Ranges:
    ranges: dict[int, tuple] = {}
    stated = None
    for number, line in lines:
        key, equals, value = (part.strip() for part in line.partition("="))
        if key.lower() == "number":
            stated = value  # the last is that of the ranges
        found = re.fullmatch(r"range(\d+)", key, re.IGNORECASE)
        if not found or not equals:
            continue
        words = value.split(None, 2)
        if len(words) < 2:
            raise FileFormatError("a range needs two limits", name, number)
        limits = _limits(words[0], words[1], name, number)
        rest = words[2] if len(words) > 2 else ""
        composition: dict[str, int] = {}
        own, volume, color = None, 0.0, None
        if _ENTRY.sub("", rest).strip():
            raise FileFormatError(
                f"cannot read {rest!r}: words like Al:1 are expected", name, number
            )
        for word, content in _ENTRY.findall(rest):
            try:
                if word.lower() == "vol":
                    volume = float(Decimal(content or "0").scaleb(3))  # nm³ to Å³
                elif word.lower() == "color":
                    color = content or None
                elif word.lower() == "name":
                    own = content or None
                elif word in _ELEMENTS:
                    composition[word] = int(content)
                else:
                    raise FileFormatError(
                        f"{word!r} is not an element", name, number
                    ) from None
            except (ArithmeticError, ValueError) as error:
                if isinstance(error, FileFormatError):
                    raise
                raise FileFormatError(
                    f"{word} needs a number, not {content!r}", name, number
                ) from None
        index = int(found[1])
        if index in ranges:
            raise FileFormatError(f"Range{index} appears twice", name, number)
        own = own or _formula(composition) or "none"
        ranges[index] = (*limits, composition, own, volume, color)
    if not ranges:
        raise FileFormatError("the file has no line such as Range1=...", name)
    if stated is not None and stated != str(len(ranges)):
        raise FileFormatError(
            f"the file states {stated} ranges but has {len(ranges)}", name
        )
    return Ranges(*zip(*ranges.values()))


def _rng(lines: list[tuple[int, str]], name: str) -> Ranges:
    rows = iter(lines)

    def following(what: str) -> tuple[int, list[str]]:
        for number, line in rows:
            return number, line.split()
        raise FileFormatError(f"the file ends before {what}", name)

    number, words = following("the numbers of elements and ranges")
    try:
        kinds, count = (int(word) for word in words)
    except ValueError:
        raise FileFormatError(
            "the first line must be the numbers of elements and ranges", name, number
        ) from None
    elements, colors = [], []
    for _ in range(kinds):
        following("all elements")  # the long name
        number, words = following("all elements")
        try:
            shades = [round(255 * float(word)) for word in words[1:4]]
        except ValueError:
            shades = []
        if len(shades) != 3 or not all(0 <= shade <= 255 for shade in shades):
            raise FileFormatError(
                "an element is followed by three numbers from 0 to 1, its color",
                name,
                number,
            )
        if words[0] not in _ELEMENTS:
            raise FileFormatError(f"{words[0]!r} is not an element", name, number)
        elements.append(words[0])
        colors.append("".join(f"{shade:02X}" for shade in shades))
    number, words = following("the table of ranges")
    if not words[0].startswith("-") or words[1:] != elements:
        raise FileFormatError(
            f"the table of ranges must start with dashes and {' '.join(elements)}",
            name,
            number,
        )
    ranges = []
    for _ in range(count):
        number, words = following(f"all {count} ranges")
        if words[0] == ".":
            words = words[1:]
        if len(words) != 2 + kinds or not all(w.isdecimal() for w in words[2:]):
            raise FileFormatError(
                f"a range has two limits and {kinds} numbers of atoms", name, number
            )
        composition = {e: int(w) for e, w in zip(elements, words[2:]) if int(w)}
        single = len(composition) == 1
        color = colors[elements.index(next(iter(composition)))] if single else None
        limits = _limits(words[0], words[1], name, number)
        own = _formula(composition) or "none"
        ranges.append((*limits, composition, own, 0.0, color))
    if not ranges:
        raise FileFormatError("the file has no ranges", name)
    return Ranges(*zip(*ranges))


def write_ranges(path: str | os.PathLike, ranges: Ranges) -> None:
    """Writes ranges to an RRNG or RNG file.

    Parameters
    ----------
    path : str or os.PathLike
        The file; it is replaced if it exists. Its extension, .rrng or .rng,
        tells the format. An RNG file keeps the limits, the elements and a color
        for each element, not the names and volumes.
    ranges : Ranges
        The ranges.

    Raises
    ------
    UnsupportedFormat
        For another extension.
    InvalidParameter
        Without ranges, and for a name with a space or a colon in an RRNG file.
    """
    kind = _kind(path)
    if not len(ranges):
        raise InvalidParameter("there are no ranges to write")
    elements = list(dict.fromkeys(e for ion in ranges.composition for e in ion))
    lines = _rrng_lines(ranges) if kind == "rrng" else _rng_lines(ranges, elements)
    with open_output(path) as file:
        file.write(("\n".join(lines) + "\n").encode())


def _rrng_lines(ranges: Ranges) -> list[str]:
    ions = list(dict.fromkeys(_formula(c) for c in ranges.composition if c))
    lines = ["[Ions]", f"Number={len(ions)}"]
    lines += [f"Ion{k}={ion}" for k, ion in enumerate(ions, 1)]
    lines += ["[Ranges]", f"Number={len(ranges)}"]
    for k, composition in enumerate(ranges.composition):
        volume = Decimal(repr(float(ranges.volume[k]))).scaleb(-3)
        words = [f"Range{k + 1}={ranges.low[k]!s}", f"{ranges.high[k]!s}"]
        words.append(f"Vol:{volume:f}")
        words += [f"{element}:{count}" for element, count in composition.items()]
        own = ranges.name[k]
        if own != (_formula(composition) or "none"):
            if not own or re.search(r"[\s:]", own):
                raise InvalidParameter(
                    f"the name {own!r} cannot be written: no spaces and colons"
                )
            words.append(f"Name:{own}")
        if ranges.color[k] is not None:
            words.append(f"Color:{ranges.color[k]}")
        lines.append(" ".join(words))
    return lines


def _rng_lines(ranges: Ranges, elements: list[str]) -> list[str]:
    lines = [f"{len(elements)} {len(ranges)}"]
    for element in elements:
        color = _GRAY
        for ion, own in zip(ranges.composition, ranges.color):
            if own is not None and set(ion) == {element}:
                color = own
                break
        shades = (int(color[k : k + 2], 16) / 255 for k in (0, 2, 4))
        lines += [element, " ".join([element, *(f"{s:.4f}" for s in shades)])]
    lines.append(" ".join(["-" * 19, *elements]))
    for low, high, ion in zip(ranges.low, ranges.high, ranges.composition):
        lines.append(
            " ".join([f". {low!s} {high!s}", *(str(ion.get(e, 0)) for e in elements)])
        )
    return lines
