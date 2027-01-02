# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Any crystal from its space group and inequivalent atoms."""

import warnings
from collections.abc import Sequence
from contextlib import contextmanager
from functools import cache

import numpy as np
import polars as pl

from mdapy._orbit import cell_matrix, site_images
from mdapy.build._crystal import _in_order, _positive
from mdapy.core.box import Box
from mdapy.core.system import VECTOR, System
from mdapy.elements import ELEMENT_DTYPE
from mdapy.errors import InvalidParameter

_PARAMETERS = ("a", "b", "c", "alpha", "beta", "gamma")
_RIGHT = {"alpha": 90.0, "beta": 90.0, "gamma": 90.0}
# the parameters that a lattice system fixes: a number, or equal to another one
_FIXED = {
    "triclinic": {},
    "orthorhombic": _RIGHT,
    "tetragonal": {"b": "a", **_RIGHT},
    "hexagonal": {"b": "a", "alpha": 90.0, "beta": 90.0, "gamma": 120.0},
    "rhombohedral": {"b": "a", "c": "a", "beta": "alpha", "gamma": "alpha"},
    "cubic": {"b": "a", "c": "a", **_RIGHT},
}


@contextmanager
def _spglib():
    """spglib, without its warning that it will report errors differently: the
    calls here do not fail."""
    import spglib  # loaded when used, so importing MDAPY stays quick

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Set OLD_ERROR_HANDLING", DeprecationWarning)
        yield spglib


def _key(symbol: str) -> str:
    return symbol.replace(" ", "").replace("_", "").lower()


@cache
def _settings() -> tuple[dict, dict]:
    """The (Hall number, choice) of the settings in spglib's database, by space
    group number, and their numbers and settings by symbol."""
    numbers: dict[int, list] = {}
    symbols: dict[str, list] = {}
    with _spglib() as spglib:
        groups = [spglib.get_spacegroup_type(hall) for hall in range(1, 531)]
    for hall, group in enumerate(groups, 1):
        setting = (hall, group.choice)
        numbers.setdefault(group.number, []).append(setting)
        names = [group.international_short, group.international_full]
        if 3 <= group.number <= 15:  # P 1 21/n 1 is written P21/n
            names.append(
                " ".join(p for p in group.international_full.split() if p != "1")
            )
        for name in {_key(n) for n in names}:
            symbols.setdefault(name, []).append((group.number, setting))
    return numbers, symbols


def _setting(space_group: int | str, setting: str | None) -> tuple[int, int, str]:
    """The number of the space group, and the Hall number and choice of the
    setting asked for, or else the standard one."""
    numbers, symbols = _settings()
    if isinstance(space_group, str):
        found = symbols.get(_key(space_group))
        if found is None:
            raise InvalidParameter(
                f"{space_group!r} is not a space group symbol; give the number, "
                "or a Hermann-Mauguin symbol such as 'Fm-3m' or 'P6_3/mmc'"
            )
        number = found[0][0]
        candidates = [s for _, s in found]
    elif isinstance(space_group, (int, np.integer)) and space_group in numbers:
        number = int(space_group)
        candidates = numbers[number]
    else:
        raise InvalidParameter(
            f"space_group must be a number from 1 to 230 or a symbol, not {space_group!r}"
        )
    if setting is None:
        # origin choice 2 and hexagonal axes, where there is a choice
        hall, choice = next(
            (s for s in candidates if s[1].startswith("2") or s[1] == "H"),
            candidates[0],
        )
    else:
        chosen = [s for s in candidates if s[1] == setting]
        if not chosen:
            choices = [c for _, c in candidates if c]
            among = f"one of {choices}" if choices else "left out, as it has only one"
            raise InvalidParameter(
                f"the setting of space group {space_group!r} must be {among}, "
                f"not {setting!r}"
            )
        hall, choice = chosen[0]
    return number, hall, choice


def _lattice_system(number: int, choice: str) -> str:
    if number <= 2:
        return "triclinic"
    if number <= 15:
        return "monoclinic"
    if number <= 74:
        return "orthorhombic"
    if number <= 142:
        return "tetragonal"
    if number <= 194:
        return "rhombohedral" if choice == "R" else "hexagonal"
    return "cubic"


def _parameters(number: int, choice: str, given: dict) -> list[float]:
    """a, b, c, alpha, beta and gamma: those given, completed by those that the
    lattice system fixes, which must not contradict them."""
    system = _lattice_system(number, choice)
    if system == "monoclinic":
        # the unique axis, such as b of the choice b1
        unique = {"a": "alpha", "b": "beta", "c": "gamma"}[choice.lstrip("-")[0]]
        fixed = {name: 90.0 for name in _RIGHT if name != unique}
    else:
        fixed = _FIXED[system]
    for name, value in given.items():
        if value is not None and not (_positive(value) and np.isfinite(value)):
            raise InvalidParameter(f"{name} must be a positive number, not {value!r}")
    what = f"space group {number} is {system}"
    values = {}
    for name in ("a", "alpha", "b", "c", "beta", "gamma"):  # those referred to first
        rule = fixed.get(name)
        if rule is None:
            if given[name] is None:
                raise InvalidParameter(f"{what} and needs {name}")
            values[name] = float(given[name])
            continue
        expected = values[rule] if isinstance(rule, str) else rule
        if given[name] is not None and not np.isclose(given[name], expected, 1e-6, 0):
            needs = (
                f"{name} = {rule}" if isinstance(rule, str) else f"{name} = {rule:g}"
            )
            raise InvalidParameter(f"{what} and needs {needs}, not {given[name]!r}")
        values[name] = expected
    cosines = np.cos(np.radians([values[n] for n in _RIGHT]))
    volume = 1 - (cosines**2).sum() + 2 * cosines.prod()
    if max(values[n] for n in _RIGHT) >= 180 or volume < 1e-8:
        raise InvalidParameter("no cell has the angles alpha, beta and gamma")
    return [values[n] for n in _PARAMETERS]


def build_from_space_group(
    space_group: int | str,
    elements: str | Sequence[str],
    positions: Sequence[Sequence[float]],
    *,
    a: float,
    b: float | None = None,
    c: float | None = None,
    alpha: float | None = None,
    beta: float | None = None,
    gamma: float | None = None,
    setting: str | None = None,
    tolerance: float = 0.01,
) -> System:
    """The conventional cell of a crystal from its space group and its
    inequivalent atoms.

    Parameters
    ----------
    space_group : int32 or str
        The number of the space group, 1 to 230, or its Hermann-Mauguin symbol,
        short or full, such as "Fm-3m", "P6_3/mmc" or "P 1 21/n 1". A symbol
        of another setting, such as "Pbnm", selects that setting.
    elements : str or sequence of str
        The element of each inequivalent atom, or of all of them.
    positions : (3,) or (N, 3) float64
        The fractional coordinates of the inequivalent atoms.
    a, b, c : float64
        Lattice constants in Å. Those that the lattice system fixes may be
        left out.
    alpha, beta, gamma : float64
        Angles of the cell in degrees. Those that the lattice system fixes may
        be left out.
    setting : str, optional
        The choice of the setting, as spglib names it, such as "1" or "2" for
        the origin, "H" or "R" for the axes of a rhombohedral group, or "c1"
        for a monoclinic one. By default origin choice 2, hexagonal axes, and
        the unique axis b.
    tolerance : float64, optional
        Distance in Å within which images of an atom are one atom, and two
        inequivalent atoms are on the same place. Default 0.01.

    Returns
    -------
    System
        The conventional cell, periodic, with a along x and b in the xy plane,
        ordered by z, then y, then x.
    """
    number, hall, choice = _setting(space_group, setting)
    given = dict(zip(_PARAMETERS, (a, b, c, alpha, beta, gamma)))
    matrix = cell_matrix(*_parameters(number, choice, given))
    if not _positive(tolerance):
        raise InvalidParameter(
            f"tolerance must be a positive number, not {tolerance!r}"
        )
    try:
        sites = np.array(positions, dtype=float)
    except (TypeError, ValueError):
        raise InvalidParameter("positions must be (N, 3) numbers") from None
    if sites.ndim == 1:
        sites = sites[None]
    if sites.ndim != 2 or sites.shape[1:] != (3,) or not len(sites):
        raise InvalidParameter("positions must be (N, 3) numbers")
    if not np.isfinite(sites).all():
        raise InvalidParameter("positions must be finite")
    names = [elements] * len(sites) if isinstance(elements, str) else list(elements)
    if len(names) != len(sites):
        raise InvalidParameter(
            f"{len(names)} elements for {len(sites)} positions: give one of each"
        )
    try:
        symbols = pl.Series(names, dtype=pl.String).cast(ELEMENT_DTYPE)
    except (pl.exceptions.InvalidOperationError, TypeError):
        raise InvalidParameter(f"unknown element in {names}") from None

    with _spglib() as spglib:
        found = spglib.get_symmetry_from_database(hall)
    operations = list(zip(found["rotations"], found["translations"]))
    orbits = []
    for k, site in enumerate(sites):
        exact = np.zeros(3)  # no rounding of digits is allowed for
        orbit = np.array(
            site_images(site, exact, operations, matrix, tolerance, tolerance)
        )
        for j, other in enumerate(orbits):
            offset = other - orbit[0]
            offset -= np.round(offset)
            if np.linalg.norm(offset @ matrix, axis=1).min() < tolerance:
                raise InvalidParameter(
                    f"atoms {j} and {k} of positions are on the same place, or "
                    "equivalent by symmetry"
                )
        orbits.append(orbit)
    fractional = np.concatenate(orbits)
    fractional[fractional > 1 - 1e-8] = 0.0  # a rounding error below 0
    kind = np.repeat(np.arange(len(orbits)), [len(o) for o in orbits])
    order = _in_order(fractional)[2]
    table = pl.DataFrame(
        {
            "positions": pl.Series(fractional[order] @ matrix, dtype=VECTOR),
            "element": symbols.gather(kind[order]),
        }
    )
    system = System(table=table, box=Box(matrix))
    _warn_of_close_atoms(system)
    return system


def _warn_of_close_atoms(system: System) -> None:
    """A coordinate of a special position with too few digits leaves atoms
    next to each other."""
    from mdapy.neighbor._neighbor_list import NeighborList

    pairs = NeighborList.build(system, 0.5)
    if len(pairs.j):
        warnings.warn(
            f"atoms lie {pairs.distances.min():.3f} Å apart: a coordinate of a "
            "special position may be given with too few digits, such as 0.33 "
            "instead of 1/3",
            stacklevel=3,
        )
