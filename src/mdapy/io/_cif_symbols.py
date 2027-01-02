# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The symmetry operations of a space group named by its symbol, from the
database of spglib."""

import functools

import numpy as np


def _key(symbol: str) -> str:
    return symbol.replace(" ", "").replace("_", "").lower()


@functools.cache
def _database() -> list:
    """The space group settings of spglib, from Hall number 1 to 530."""
    import spglib  # loaded when used, so importing MDAPY stays quick

    return [spglib.get_spacegroup_type(hall) for hall in range(1, 531)]


def _without_ones(full: str) -> str:
    """The short symbol of a monoclinic full symbol: P 1 21/n 1 as P21/n."""
    words = full.split(" ")
    return _key(words[0] + "".join(w for w in words[1:] if w != "1"))


def _settings(symbol: str) -> list[int]:
    """The Hall numbers of the settings a Hermann-Mauguin symbol may mean."""
    database = _database()
    wanted = _key(symbol)
    exact = [k for k, t in enumerate(database) if _key(t.international_full) == wanted]
    if not exact:
        exact = [
            k
            for k, t in enumerate(database)
            if wanted
            in (
                _key(t.international_short),
                _key(t.international.split("=")[0]),
            )
            or (3 <= t.number <= 15 and wanted == _without_ones(t.international_full))
        ]
        # the short names of the monoclinic groups are those of the b axis
        unique_b = [
            k
            for k in exact
            if 3 <= database[k].number <= 15
            and database[k].choice.lstrip("-").startswith("b")
        ]
        if unique_b:
            shortened = [
                k
                for k in unique_b
                if wanted == _without_ones(database[k].international_full)
            ]
            exact = (shortened or unique_b)[:1]
    return [k + 1 for k in exact]


def operations_of_symbol(
    hall: str | None, symbol: str | None, cell: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Rotations and translations of the space group of a Hall symbol, or else
    of a Hermann-Mauguin symbol, which may end in :1, :2, :H or :R.

    Parameters
    ----------
    hall, symbol : str or None
        The Hall symbol and the Hermann-Mauguin symbol.
    cell : numpy.ndarray
        (6,) lengths and angles, which tell rhombohedral from hexagonal axes.

    Raises
    ------
    ValueError
        If the symbols name no setting, or several.
    """
    import spglib

    database = _database()
    found: list[int] = []
    if hall is not None:
        found = [
            k + 1
            for k, t in enumerate(database)
            if _key(t.hall_symbol) == _key(hall).replace("=", '"')
        ][:1]
    if not found and symbol is not None:
        name, _, choice = symbol.partition(":")
        found = _settings(name.strip())
        choice = choice.strip().upper()
        if not choice and {database[h - 1].choice for h in found} == {"H", "R"}:
            choice = "H" if abs(cell[5] - 120.0) < 0.1 else "R"
        if choice:
            found = [h for h in found if database[h - 1].choice.upper() == choice]
        elif len(found) > 1:
            choices = ", ".join(
                f"{symbol}:{database[h - 1].choice}"
                for h in found
                if database[h - 1].choice
            )
            raise ValueError(f"the symbol {symbol!r} may mean {choices}")
    if not found:
        raise ValueError("MDAPY knows no space group of this symbol")
    data = spglib.get_symmetry_from_database(found[0])
    return [
        (np.asarray(r, dtype=float), np.asarray(t, dtype=float))
        for r, t in zip(data["rotations"], data["translations"])
    ]
