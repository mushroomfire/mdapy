# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Checks of the numbers that atom probe functions take."""

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from mdapy.errors import InvalidParameter


def number(
    value: Any,
    name: str,
    *,
    above: float | None = None,
    least: float | None = None,
    below: float | None = None,
    most: float | None = None,
) -> float:
    """A finite number within its limits."""
    ok = isinstance(value, (int, float, np.integer, np.floating))
    if ok and not isinstance(value, bool) and math.isfinite(value):
        if (
            (above is None or value > above)
            and (least is None or value >= least)
            and (below is None or value < below)
            and (most is None or value <= most)
        ):
            return float(value)
    limits = [
        f"{word} {limit:g}"
        for word, limit in (
            ("above", above),
            ("at least", least),
            ("below", below),
            ("at most", most),
        )
        if limit is not None
    ]
    raise InvalidParameter(
        f"{name} must be a finite number {' and '.join(limits)}, not {value!r}"
    )


def per_atom(
    values: Any, elements: np.ndarray | None, count: int, name: str
) -> np.ndarray:
    """(count,) float64 a positive value of each atom from one number, a value for
    each element, or an array."""
    if isinstance(values, Mapping):
        if elements is None:
            raise InvalidParameter(f"{name} by element needs the elements of the atoms")
        kinds, which = np.unique(np.asarray(elements, dtype=str), return_inverse=True)
        missing = [str(k) for k in kinds if k not in values]
        if missing:
            raise InvalidParameter(f"{name} has no value for {', '.join(missing)}")
        table = np.array([number(values[str(k)], name, above=0) for k in kinds])
        return table[which] if len(table) else np.zeros(0)
    try:
        out = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        out = np.zeros(0)
    if out.ndim == 0:
        out = np.full(count, float(out))
    if out.shape != (count,) or not (np.isfinite(out) & (out > 0)).all():
        raise InvalidParameter(
            f"{name} must be positive: a number, one for each element, or one for "
            f"each of the {count} atoms"
        )
    return out
