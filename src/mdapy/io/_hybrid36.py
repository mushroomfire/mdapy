# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The hybrid-36 numbers of PDB files, which go past the digits of a column:
decimal numbers while they fit, then numbers of base 36 that begin with a
capital letter, then with a small one."""

import numpy as np

_DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def encode(number: int, width: int) -> str | None:
    """The text of a number in a column of this width; None if it does not fit."""
    if -(10 ** (width - 1)) < number < 10**width:
        return str(number)
    value = number - 10**width
    block = 26 * 36 ** (width - 1)  # numbers that begin with a letter
    if not 0 <= value < 2 * block:
        return None
    small = value >= block
    value = value - small * block + 10 * 36 ** (width - 1)
    text = np.base_repr(value, 36)
    return text.lower() if small else text


def decode(text: str, width: int) -> int | None:
    """The number of a column; None if it holds none."""
    text = text.strip()
    if text.lstrip("-").isdigit():
        return int(text) if text.count("-") <= 1 else None
    if len(text) != width or not text[0].isalpha():
        return None
    small = text[0].islower()
    if not all(c in (_DIGITS.lower() if small else _DIGITS) for c in text):
        return None
    block = 26 * 36 ** (width - 1)
    return int(text, 36) - 10 * 36 ** (width - 1) + 10**width + small * block
