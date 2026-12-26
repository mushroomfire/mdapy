# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The ZBL takeover of a training: the windows of the pairs of elements, those that
mirap derives from the training frames for "auto", and the pairs of the frames
inside them."""

from collections.abc import Iterator
from typing import Any

import numpy as np

from mdapy.calculators._nep import COVALENT_RADII
from mdapy.elements import SYMBOLS
from mdapy.errors import InvalidParameter
from mdapy.mlip._mirap_data import FrameSet
from mdapy.mlip._mirap_settings import pair_windows

AUTO = "auto"
# the keys of [model]
KEYS = ("zbl_takeover", "zbl_takeover_pairs", "zbl_takeover_cap")
# the window of "auto" in units of the sum of the covalent radii, for the pairs of
# elements not listed; the width of those listed, and the least outer end
DEFAULT, _WIDTH, _LEAST = (0.5, 0.6), 0.1, 0.3
# a window of "auto" ends where the frames have so many pairs
ENOUGH = 10
# the bins of the distances in these units, and their number
_PER_UNIT, _BINS = 100, 400
# the windows end at the sum of the radii with up to so many elements, or at 0.6 of it
_FEW_ELEMENTS, _CAPS = 20, (1.0, 0.6)
# the pairs of the frames that are counted at a time
_PAIRS = 1 << 22


def _radii(elements: list[str]) -> np.ndarray:
    """The sums of the covalent radii of the pairs of elements in Å."""
    z = np.array([SYMBOLS.index(e) for e in elements])
    if z.max() >= len(COVALENT_RADII):
        raise InvalidParameter("zbl_takeover has the radii of H to Pu")
    return COVALENT_RADII[z][:, None] + COVALENT_RADII[z]


def cap_of(model: dict[str, Any]) -> float:
    """The largest outer end of a window of "auto" below the bonds of a pair."""
    given = model["zbl_takeover_cap"]
    few = len(model["type_names"]) <= _FEW_ELEMENTS
    return float(given) if given is not None else _CAPS[0 if few else 1]


def table(model: dict[str, Any]) -> np.ndarray | None:
    """The inner and the outer end in Å of the window of each pair of elements, as
    ``_trainer.architecture`` takes them; None without a takeover."""
    if model["zbl_takeover"] is None:
        return None
    elements = model["type_names"]
    windows = _radii(elements)[..., None] * np.array(model["zbl_takeover"])
    given = pair_windows("zbl_takeover_pairs", model["zbl_takeover_pairs"], elements)
    for (a, b), window in given.items():
        windows[a, b] = windows[b, a] = window
    return windows


def _pairs(frames: FrameSet) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """The pairs of elements a <= b, as a * types + b, and the distances of the
    pairs of frames whose neighbors were found, some at a time, each from both ends."""
    offsets, total = frames.offsets, int(frames.offsets[-1])
    begins = np.repeat(frames.frames[:-1], frames.sizes)
    cuts = np.searchsorted(offsets, np.arange(0, total + _PAIRS, _PAIRS))
    cuts = np.unique(np.minimum(cuts, len(begins)))
    for first, last in zip(cuts[:-1], cuts[1:]):
        some = slice(offsets[first], offsets[last])
        count = np.diff(offsets[first : last + 1])
        a = np.repeat(frames.species[first:last], count)
        b = frames.species[
            frames.neighbors[some] + np.repeat(begins[first:last], count)
        ]
        r = np.linalg.norm(frames.vectors[some].astype(np.float64), axis=1)
        yield np.minimum(a, b) * np.int64(frames.types) + np.maximum(a, b), r


def resolve(model: dict[str, Any], frames: FrameSet) -> dict[str, Any]:
    """The keys of the takeover with the windows that mirap derives for "auto" from
    training frames whose neighbors were found."""
    elements, rc = model["type_names"], model["cutoff_radial"]
    types, cap, sums = len(elements), cap_of(model), _radii(elements)
    counts = np.zeros(types * types * _BINS, dtype=np.int64)
    for kind, r in _pairs(frames):
        x = r / sums.ravel()[kind]
        near = x < _BINS / _PER_UNIT
        bins = np.minimum((x[near] * _PER_UNIT).astype(np.int64), _BINS - 1)
        counts += np.bincount(kind[near] * _BINS + bins, minlength=len(counts))
    # each pair was counted from both ends
    counts = np.cumsum(counts.reshape(types, types, _BINS) // 2, axis=2)
    given = pair_windows("zbl_takeover_pairs", model["zbl_takeover_pairs"], elements)
    windows = {}
    for a in range(types if counts.any() else 0):
        for b in range(a, types):
            if (a, b) in given:
                continue
            s, of = float(sums[a, b]), counts[a, b]
            edge = int(np.argmax(of >= ENOUGH)) / _PER_UNIT
            if of[-1] < ENOUGH or edge >= 1.0:
                # no bonds in the frames: up to their contacts, or the network does
                # not see the pair at all
                outer = rc if of[-1] < ENOUGH else min(edge * s, rc)
                window = [round(outer - _WIDTH * s, 4), round(outer, 4)]
            else:
                x = round(max(min(edge, cap), _LEAST), 4)
                ends = round(x - _WIDTH, 4), x
                if ends == DEFAULT:
                    continue
                window = [round(end * s, 4) for end in ends]
            windows[f"{elements[a]}-{elements[b]}"] = window
    windows.update(model["zbl_takeover_pairs"] or {})
    return dict(zip(KEYS, (list(DEFAULT), windows or None, cap)))


def inside(model: dict[str, Any], frames: FrameSet) -> dict[tuple[int, int], int]:
    """How many pairs of the frames are closer than the outer end of their window,
    for each pair of elements a <= b."""
    windows = table(model)
    types = len(model["type_names"])
    counts = np.zeros(types * types, dtype=np.int64)
    for kind, r in _pairs(frames):
        below = r < windows[..., 1].ravel()[kind]
        counts += np.bincount(kind[below], minlength=len(counts))
    counts = counts.reshape(types, types) // 2
    return {(a, b): int(counts[a, b]) for a in range(types) for b in range(a, types)}
