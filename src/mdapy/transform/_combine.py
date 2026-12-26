# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The atoms of two systems in one."""

import numpy as np
import polars as pl

from mdapy.core.system import System
from mdapy.core.topology import KINDS, Topology
from mdapy.elements import atomic_masses
from mdapy.errors import InvalidParameter
from mdapy.transform._periodic import _EXTENSIVE_INFO


def _zeros(name: str, dtype: pl.DataType, count: int) -> pl.Series:
    """A column of count zeros of a type: the first name of an enumeration,
    such as the element X, an empty text, false; missing values of other
    types, such as lists."""
    if isinstance(dtype, pl.Enum):
        return pl.Series(name, [dtype.categories[0]] * count, dtype=dtype)
    if isinstance(dtype, pl.Array):
        return pl.Series(name, np.zeros((count, *dtype.shape))).cast(dtype)
    if dtype == pl.String:
        return pl.Series(name, [""] * count)
    if dtype == pl.Boolean:
        return pl.Series(name, np.zeros(count, dtype=bool))
    if dtype.is_numeric():
        return pl.Series(name, np.zeros(count)).cast(dtype)
    return pl.Series(name, [None] * count, dtype=dtype)


def _stack(first: pl.DataFrame, second: pl.DataFrame, what: str) -> pl.DataFrame:
    """The rows of second after those of first, with the columns of either,
    zeros where one has no column."""
    names = first.columns + [c for c in second.columns if c not in first.columns]
    for c in names:
        a, b = first.schema.get(c), second.schema.get(c)
        if a is not None and b is not None and a != b:
            if not (a.is_numeric() and b.is_numeric()):
                raise InvalidParameter(
                    f"{what} column {c!r} is {a} in one and {b} in the other"
                )
    parts = []
    for table, other in ((first, second), (second, first)):
        parts.append(
            table.with_columns(
                _zeros(c, other.schema[c], len(table))
                for c in names
                if c not in table.columns
            ).select(names)
        )
    return pl.concat(parts, how="vertical_relaxed")


def _masses_of(table: pl.DataFrame) -> pl.Series:
    """The masses of the elements of a table that has none."""
    if "element" not in table.columns or (table["element"] == "X").any():
        raise InvalidParameter(
            "the atoms of one system have masses and those of the other neither "
            "masses nor elements to take them from"
        )
    return pl.Series("mass", atomic_masses(table["element"].to_list()))


def _free(table: pl.DataFrame) -> pl.Series:
    """A movable column of atoms that move along every direction."""
    return pl.Series("movable", np.ones((len(table), 3), dtype=bool))


def _types_for(table: pl.DataFrame, typed: pl.DataFrame) -> pl.Series:
    """Types for the atoms of a table that has none: that of an element in the
    other where it has one, new ones numbered on otherwise."""
    known: dict = {}
    if "element" in typed.columns:
        for element, kind in zip(typed["element"].to_list(), typed["type"].to_list()):
            known.setdefault(element, set()).add(int(kind))
    elements = (
        table["element"].to_list() if "element" in table.columns else ["X"] * len(table)
    )
    largest = int(typed["type"].max()) if len(typed) else 0
    given: dict = {}
    types = []
    for element in elements:
        if element not in given:
            kinds = known.get(element, set())
            if len(kinds) == 1:
                given[element] = next(iter(kinds))
            else:
                largest += 1
                given[element] = largest
        types.append(given[element])
    return pl.Series("type", types).cast(typed.schema["type"])


def _elements_of_types(table: pl.DataFrame) -> dict[int, set]:
    """The elements that each type of a table means, X left out."""
    found: dict[int, set] = {}
    for kind, element in table.select("type", "element").unique().iter_rows():
        found.setdefault(int(kind), set()).update({element} - {"X"})
    return found


def _apart(first: pl.DataFrame, second: pl.DataFrame) -> pl.DataFrame:
    """The second table, its types renumbered where a number means one element
    in the first and another in the second: the type of the element in the
    first where each has one, or a new one numbered on."""
    if "element" not in first.columns or "element" not in second.columns:
        return second
    mine, theirs = _elements_of_types(first), _elements_of_types(second)
    largest = max((*mine, *theirs), default=0)
    given = {}
    for kind in sorted(theirs):
        for element in sorted(theirs[kind]):
            if mine.get(kind, set()) <= {element}:
                continue
            here = [k for k, found in mine.items() if element in found]
            there = [k for k, found in theirs.items() if element in found]
            if len(here) == len(there) == 1:
                given[kind, element] = here[0]
            else:
                largest += 1
                given[kind, element] = largest
    if not given:
        return second
    pairs = zip(second["type"].to_list(), second["element"].to_list())
    types = [given.get(pair, pair[0]) for pair in pairs]
    return second.with_columns(pl.Series("type", types, dtype=second.schema["type"]))


def combine(system: System, other: System) -> System:
    """The atoms of other added after those of system, as OVITO's combine
    datasets.

    Parameters
    ----------
    system : System
        The atoms and the box that are kept.
    other : System
        The atoms added, at their positions; its box is not used.

    Returns
    -------
    System
        The atoms of both in the box of system, with the columns of either:
        zeros where one has no column (the element X for ``element``), but
        masses of the elements for ``mass``, True for ``movable``, and for
        ``type`` the type of an element in the other or new types numbered
        on, as the atoms of other get where a type means one element in
        system and another in other. The ``image`` flags of other stay along
        the vectors that both boxes share and are 0 along the others. Where
        either has an
        ``id`` column, the atoms of system keep theirs (or are numbered from
        1) and the added atoms are numbered on in their order; molecules of
        other above 0 are offset by the largest molecule of system. The topology terms of both, those
        of other moved to its atoms. The info of system, without ``energy``
        and ``virial``.

    Raises
    ------
    InvalidParameter
        If a column has types in the two that cannot be joined, such as
        text in one and numbers in the other, or the atoms of one have
        masses and the others neither masses nor elements.
    """
    n, m = len(system), len(other)
    first, second = system.table, other.table
    # where only one has them, masses and types, so that every atom has one,
    # and movable, so that the atoms of the other are not held
    for name, fill in (("mass", _masses_of), ("type", None), ("movable", _free)):
        if (name in first.columns) == (name in second.columns):
            continue
        if name in first.columns:
            column = fill(second) if fill else _types_for(second, first)
            second = second.with_columns(column)
        else:
            column = fill(first) if fill else _types_for(first, second)
            first = first.with_columns(column)
    if "type" in first.columns:
        second = _apart(first, second)
    if "image" in second.columns:
        # the flags count vectors of the box of other
        shared = np.isclose(system.box.matrix, other.box.matrix).all(axis=1)
        image = np.where(shared, second["image"].to_numpy(), 0)
        second = second.with_columns(
            pl.Series("image", image, dtype=second.schema["image"])
        )
    if "id" in second.columns and "id" not in first.columns:
        first = first.with_columns(pl.Series("id", np.arange(1, n + 1), dtype=pl.Int64))
    if "id" in first.columns:
        start = int(first["id"].max()) if n else 0
        second = second.with_columns(
            pl.Series("id", np.arange(start + 1, start + m + 1), dtype=pl.Int64)
        )
    if "molecule" in first.columns and "molecule" in second.columns and n:
        largest = int(first["molecule"].max())
        second = second.with_columns(
            pl.when(pl.col("molecule") > 0)
            .then(pl.col("molecule") + largest)
            .otherwise(pl.col("molecule"))
        )
    table = _stack(first, second, "the")
    topology = None
    if system.topology is not None or other.topology is not None:
        tables = {}
        for kind in KINDS:
            mine = system.topology.tables()[kind] if system.topology else None
            theirs = other.topology.tables()[kind] if other.topology else None
            if theirs is not None:
                atoms = theirs["atoms"].to_numpy() + n
                theirs = theirs.with_columns(
                    pl.Series("atoms", atoms, dtype=pl.Array(pl.Int64, KINDS[kind]))
                )
            parts = [t for t in (mine, theirs) if t is not None]
            tables[kind] = parts[0] if len(parts) == 1 else _stack(*parts, kind)
        topology = Topology(**tables)
    info = {k: v for k, v in system.info.items() if k not in _EXTENSIVE_INFO}
    return System(table=table, box=system.box, info=info, topology=topology)
