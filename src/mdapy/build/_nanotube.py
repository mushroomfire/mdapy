# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Single-walled nanotubes of a honeycomb layer."""

from collections.abc import Sequence
from math import gcd

import numpy as np
import polars as pl

from mdapy.build._crystal import _positive
from mdapy.core.box import Box
from mdapy.core.system import VECTOR, System
from mdapy.elements import ELEMENT_DTYPE
from mdapy.errors import InvalidParameter


def build_nanotube(
    n: int,
    m: int,
    *,
    bond: float = 1.42,
    elements: str | Sequence[str] = "C",
    repeat: int = 1,
    vacuum: float = 10.0,
) -> System:
    """A single-walled nanotube of chiral indices (n, m), rolled from a
    honeycomb layer without relaxation, its axis along z.

    Parameters
    ----------
    n : int32
        First chiral index, not negative.
    m : int32
        Second chiral index, not negative, and not 0 together with n. (m, n)
        is the mirror image of (n, m).
    bond : float64, optional
        Bond length of the flat layer in Å. Default 1.42, of carbon.
    elements : str or sequence of str, optional
        The element of every atom, or of each of the two sublattices, such as
        ("B", "N"). Default "C".
    repeat : int32, optional
        Number of translation periods along z. Default 1.
    vacuum : float64, optional
        The box is this much wider than the tube along x and y, in Å.
        Default 10.

    Returns
    -------
    System
        The tube, its axis the z axis through x = y = 0, periodic along z
        only, ordered by z.

    Raises
    ------
    InvalidParameter
        If the indices are not integers of at least 0 with one above 0, the
        bond is not positive, the vacuum is negative, repeat is below 1, or
        elements is not one or two known elements.
    """
    for name, value in (("n", n), ("m", m)):
        if not isinstance(value, (int, np.integer)) or value < 0:
            raise InvalidParameter(
                f"{name} must be an integer of at least 0, not {value!r}"
            )
    n, m = int(n), int(m)
    if n == m == 0:
        raise InvalidParameter("n and m must not both be 0")
    if not _positive(bond):
        raise InvalidParameter(f"bond must be a positive number, not {bond!r}")
    if not (vacuum >= 0 and np.isfinite(vacuum)):
        raise InvalidParameter(f"vacuum must not be negative, not {vacuum!r}")
    if not isinstance(repeat, (int, np.integer)) or repeat < 1:
        raise InvalidParameter(f"repeat must be a positive integer, not {repeat!r}")
    names = (elements,) if isinstance(elements, str) else tuple(elements)
    if len(names) not in (1, 2):
        raise InvalidParameter(f"elements must be one or two, not {len(names)}")
    try:
        symbols = pl.Series(names, dtype=pl.String).cast(ELEMENT_DTYPE)
    except pl.exceptions.InvalidOperationError:
        raise InvalidParameter(f"unknown element in {names}") from None

    # The layer has the lattice vectors a1, a2 at -60 degrees from a1, and
    # atoms at 0 and (a1 + a2) / 3. The tube's circumference is C = n a1 + m a2
    # and its period T = t1 a1 + t2 a2, normal to C, of 2 hexagons = cells.
    norm2 = n * n + n * m + m * m
    divisor = gcd(2 * n + m, 2 * m + n)
    t1, t2 = (2 * m + n) // divisor, -(2 * n + m) // divisor
    cells = 2 * norm2 // divisor
    i = np.arange(min(0, n, t1, n + t1) - 1, max(0, n, t1, n + t1) + 2)
    j = np.arange(min(0, m, t2, m + t2) - 1, max(0, m, t2, m + t2) + 2)
    i, j = (grid.ravel() for grid in np.meshgrid(i, j))
    around, along, sublattice = [], [], []
    for s in (0, 1):
        u, v = 3 * i + s, 3 * j + s
        # fractions of C and of T, exact integers in units of 1 / (3 cells)
        x, y = t1 * v - t2 * u, m * u - n * v
        inside = (x >= 0) & (x < 3 * cells) & (y >= 0) & (y < 3 * cells)
        around.append(x[inside])
        along.append(y[inside])
        sublattice.append(np.full(inside.sum(), s))
    around, along = np.concatenate(around), np.concatenate(along)
    sublattice = np.concatenate(sublattice)
    order = np.lexsort((around, along))
    around, along, sublattice = around[order], along[order], sublattice[order]

    circumference = np.sqrt(3 * norm2) * bond
    period = 3 * np.sqrt(norm2) * bond / divisor
    radius = circumference / (2 * np.pi)
    angle = 2 * np.pi * around / (3 * cells)
    ring = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
    height = along / (3 * cells) * period
    positions = np.concatenate(
        [np.column_stack([ring, height + k * period]) for k in range(repeat)]
    )
    kind = np.tile(sublattice, repeat)
    width = 2 * radius + vacuum
    table = pl.DataFrame(
        {
            "positions": pl.Series(positions, dtype=VECTOR),
            "element": symbols.new_from_index(0, len(kind))
            if len(names) == 1
            else symbols.gather(kind),
        }
    )
    box = Box(
        np.diag([width, width, repeat * period]),
        origin=(-width / 2, -width / 2, 0.0),
        pbc=(False, False, True),
    )
    return System(table=table, box=box)
