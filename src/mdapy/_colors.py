# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The default colors of structures, faults, dislocation lines, atom types,
labels and faces.

Nine colors, one for each structure, make the others: what belongs to a
structure takes its color or a tint of it, and the families of lines take the
colors that stand apart from those of the faults they border. Any two of the
nine differ for normal vision and under protanopia and deuteranopia."""

import numpy as np


def _rgb(code: str) -> tuple[float, float, float]:
    """(r, g, b) from 0 to 1 of a color written ``#rrggbb``."""
    return tuple(int(code[k : k + 2], 16) / 255 for k in (1, 3, 5))  # type: ignore[return-value]


OTHER = _rgb("#f1ede4")
FCC = _rgb("#7bb4f5")
HCP = _rgb("#d32b48")
BCC = _rgb("#f3aa02")
ICO = _rgb("#50c697")
SC = _rgb("#9a7cf0")
CUBIC_DIAMOND = _rgb("#1b9db1")
HEXAGONAL_DIAMOND = _rgb("#ed733f")
GRAPHENE = _rgb("#5c6b82")

#: cubic and hexagonal diamond, each followed by its first and second neighbors
DIAMOND = (
    OTHER,
    CUBIC_DIAMOND,
    _rgb("#7cbecb"),
    _rgb("#b1d8e0"),
    HEXAGONAL_DIAMOND,
    _rgb("#f8a584"),
    _rgb("#fdc9b5"),
)
#: hexagonal, cubic and interfacial ice, hydrate and interfacial hydrate
ICE = (
    OTHER,
    _rgb("#8bbdf7"),
    _rgb("#1067b5"),
    SC,
    ICO,
    _rgb("#a2dfc2"),
)
#: other, pure, L10, L12 (A), L12 (B), B2, zincblende and boron nitride
ORDERING = (
    OTHER,
    _rgb("#c4defc"),
    CUBIC_DIAMOND,
    _rgb("#f8c574"),
    HCP,
    SC,
    ICO,
    GRAPHENE,
)
#: non-hcp, other hcp, intrinsic, twin boundary, multilayer and extrinsic
FAULTS = (
    OTHER,
    _rgb("#9ca3ad"),
    HCP,
    _rgb("#2273c3"),
    SC,
    HEXAGONAL_DIAMOND,
)

# the lines: the perfect dislocations, which every crystal has, in deep blue
_PERFECT = _rgb("#015ba6")
_STAIR_ROD = _rgb("#d650a5")
_LINE = _rgb("#75716a")
FCC_LINES = {
    "1/2<110>": _PERFECT,
    "1/6<112>": BCC,
    "1/6<110>": _STAIR_ROD,
    "1/3<100>": ICO,
    "1/3<111>": FCC,
    "1/6<310>": HEXAGONAL_DIAMOND,
    "1/3<110>": SC,
    "other": _LINE,
}
BCC_LINES = {"1/2<111>": _PERFECT, "<100>": HCP, "<110>": FCC, "other": _LINE}
HCP_LINES = {
    "1/3<11-20>": _PERFECT,
    "<0001>": FCC,
    "<1-100>": SC,
    "1/3<1-100>": BCC,
    "1/3<11-23>": HCP,
    "other": _LINE,
}

#: atom types without elements
TYPES = (
    FCC,
    HCP,
    BCC,
    ICO,
    SC,
    HEXAGONAL_DIAMOND,
    CUBIC_DIAMOND,
    GRAPHENE,
    OTHER,
)
#: labels, such as clusters and grains
LABELS = tuple(
    _rgb(code)
    for code in (
        "#85afda",
        "#fec326",
        "#60ae74",
        "#cc4853",
        "#9e77e9",
        "#e8b2ac",
        "#00a1bc",
        "#ed733f",
        "#afdffe",
        "#a7eaba",
        "#cdb7ff",
        "#7d8590",
    )
)
#: faces of Voronoi cells of 3, 4, 5, 6, 7, 8 and 9 or more edges
FACES = (HEXAGONAL_DIAMOND, FCC, BCC, ICO, SC, HCP, GRAPHENE)


def distinct(count: int) -> np.ndarray:
    """(count, 3) float64 sRGB colors, all different: those of the labels,
    then hues spaced by the golden ratio at their lightness and strength."""
    k = np.arange(max(count - len(LABELS), 0))
    hue = 2 * np.pi * ((0.07 + 0.6180339887498949 * k) % 1.0)
    lightness = 0.68 + 0.16 * (k * 3 % 4) / 3
    chroma = 0.09 + 0.045 * (k * 7 % 5) / 4
    a, b = chroma * np.cos(hue), chroma * np.sin(hue)
    # OKLab to sRGB (Ottosson, A perceptual color space for image processing)
    cone = np.stack(
        [
            lightness + 0.3963377774 * a + 0.2158037573 * b,
            lightness - 0.1055613458 * a - 0.0638541728 * b,
            lightness - 0.0894841775 * a - 1.2914855480 * b,
        ]
    )
    linear = np.clip(
        np.array(
            [
                [4.0767416621, -3.3077115913, 0.2309699292],
                [-1.2684380046, 2.6097574011, -0.3413193965],
                [-0.0041960863, -0.7034186147, 1.7076147010],
            ]
        )
        @ cone**3,
        0.0,
        1.0,
    )
    srgb = np.where(
        linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055
    )
    return np.concatenate([np.array(LABELS), srgb.T])[:count]
