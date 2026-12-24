# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal
from mdapy.elements import SYMBOLS
from mdapy.errors import InvalidParameter
from mdapy.visualization import (
    COLORMAPS,
    LABEL_COLORS,
    TYPE_COLORS,
    assign_color,
    atom_colors,
    atom_names,
    atom_radii,
    color_by_type,
    color_coding,
    colormap,
    element_colors,
    element_radii,
    render,
)


def alloy():
    system = build_crystal("fcc", 3.6, elements="Cu", repeat=(3, 3, 3))
    rng = np.random.default_rng(9)
    return system.with_columns(
        element=rng.choice(["Cu", "Ni", "Al"], size=len(system)),
        value=rng.normal(size=len(system)),
        kind=rng.integers(0, 15, size=len(system)),
    )


@pytest.mark.parametrize("name", [name for name in COLORMAPS if name != "labels"])
def test_colormaps_end_to_end(name):
    """Values beyond the range take the colors of its ends; colors stay in
    0 to 1."""
    colors = colormap([-1.0, 0.0, 0.5, 1.0, 2.0], name, (0, 1))
    np.testing.assert_allclose(colors[0], colors[1])
    np.testing.assert_allclose(colors[4], colors[3])
    assert colors.shape == (5, 3) and colors.min() >= 0 and colors.max() <= 1


def test_labels_give_each_value_one_color():
    colors = colormap([7, 3, 7, 12, 3], "labels")
    np.testing.assert_array_equal(colors, LABEL_COLORS[[1, 0, 1, 2, 0]])
    # thirteen values: the colors start again
    np.testing.assert_array_equal(
        colormap(np.arange(13.0), "labels")[12], LABEL_COLORS[0]
    )
    # text too
    np.testing.assert_array_equal(
        colormap(["Ni", "Cu"], "labels"), LABEL_COLORS[[1, 0]]
    )
    with pytest.raises(InvalidParameter, match="takes no value_range"):
        colormap([1, 2], "labels", (0, 1))


def test_known_colors_of_the_maps():
    t = [0.0, 0.25, 0.5, 0.75, 1.0]
    np.testing.assert_allclose(
        colormap(t, "rainbow", (0, 1))[[0, -1]], [[0.2, 0, 1], [1, 0, 0]], atol=1e-12
    )
    np.testing.assert_allclose(colormap(t, "blue_white_red", (0, 1))[2], [1, 1, 1])
    np.testing.assert_allclose(
        colormap(t, "hot", (0, 1))[[0, -1]], [[0, 0, 0], [1, 1, 1]]
    )
    np.testing.assert_allclose(colormap(t, "jet", (0, 1))[2], [0.5, 1, 0.5])
    np.testing.assert_allclose(colormap(t, "gray", (0, 1))[1], [0.25] * 3)
    np.testing.assert_allclose(
        colormap([0.0], "magma", (0, 1))[0], [0.001462, 0.000466, 0.013866]
    )


def test_color_by_type():
    system = alloy()
    colored = color_by_type(system, "kind")
    kinds = np.asarray(system["kind"])
    order = np.unique(kinds)
    for rank, value in enumerate(order):
        np.testing.assert_allclose(
            colored["color"][kinds == value],
            LABEL_COLORS[rank % 12][None].repeat((kinds == value).sum(), 0),
        )
    by_element = color_by_type(system, "element")
    # Al, Cu, Ni in alphabetical order
    np.testing.assert_allclose(
        by_element["color"][np.asarray(system["element"]) == "Ni"][0], LABEL_COLORS[2]
    )
    some = color_by_type(system, "kind", atoms=[0, 1])
    np.testing.assert_allclose(
        some["color"][2:], element_colors(np.asarray(system["element"]))[2:]
    )
    with pytest.raises(InvalidParameter, match="components"):
        color_by_type(system, "positions")


def test_color_coding():
    system = alloy()
    values = np.asarray(system["value"])
    colored = color_coding(system, "value", colormap="viridis")
    np.testing.assert_allclose(colored["color"], colormap(values, "viridis"))
    ranged = color_coding(system, "value * 2", value_range=(-1, 1))
    np.testing.assert_allclose(
        ranged["color"], colormap(2 * values, "rainbow", (-1, 1))
    )
    chosen = values > 0
    some = color_coding(system, "value", atoms=chosen)
    low, high = values[chosen].min(), values[chosen].max()
    np.testing.assert_allclose(
        some["color"][chosen], colormap(values[chosen], "rainbow", (low, high))
    )
    np.testing.assert_allclose(some["color"][~chosen], atom_colors(system)[~chosen])
    with pytest.raises(InvalidParameter, match="not numbers"):
        color_coding(system, "element")
    with pytest.raises(InvalidParameter, match="components"):
        color_coding(system, "positions")


def test_assign_color_and_the_color_column():
    system = alloy()
    red = assign_color(system, (1.0, 0.0, 0.0), atoms=system.where(element="Ni"))
    nickel = np.asarray(system["element"]) == "Ni"
    np.testing.assert_allclose(red["color"][nickel], [[1, 0, 0]] * nickel.sum())
    # the color column is what the atoms look like from now on
    np.testing.assert_allclose(atom_colors(red), red["color"])
    blue = assign_color(red, "#0000ff", atoms=~nickel)
    np.testing.assert_allclose(blue["color"][nickel], [[1, 0, 0]] * nickel.sum())
    np.testing.assert_allclose(blue["color"][~nickel], [[0, 0, 1]] * (~nickel).sum())
    np.testing.assert_allclose(
        render(blue, width=40, height=40),
        render(system, color=blue["color"], width=40, height=40),
    )


def test_atom_types_without_elements():
    """Each type in a color of its own, the tenth as the first, all of one
    radius; chosen by their names; elements come first."""
    system = mdapy.System(np.zeros((11, 3)), mdapy.Box(5.0)).with_columns(
        type=np.arange(1, 12)
    )
    colors = atom_colors(system)
    np.testing.assert_allclose(colors[:9], TYPE_COLORS)
    np.testing.assert_allclose(colors[9:], TYPE_COLORS[:2])
    np.testing.assert_allclose(atom_radii(system), element_radii(["X"])[0])
    chosen = atom_colors(system, elements={"Type 2": "#000000"})
    np.testing.assert_allclose(chosen[1], [0, 0, 0])
    np.testing.assert_allclose(chosen[0], TYPE_COLORS[0])
    sizes = atom_radii(system, elements={"Type 3": 2.0}, scale=0.5)
    assert sizes[2] == 1.0 and sizes[0] == 0.5 * element_radii(["X"])[0]
    np.testing.assert_allclose(
        element_colors(["Type 1", "Type 10", "Type x"]),
        [TYPE_COLORS[0], TYPE_COLORS[0], element_colors(["X"])[0]],
    )
    named = system.with_columns(element=["Cu"] * 11)
    np.testing.assert_allclose(atom_colors(named), element_colors(["Cu"] * 11))
    assert atom_names(named).tolist() == ["Cu"] * 11
    assert atom_names(system).tolist()[:2] == ["Type 1", "Type 2"]
    # some types named: the others keep their colors and radii
    some = system.with_columns(element=["Cu"] + ["X"] * 10)
    assert atom_names(some).tolist()[:3] == ["Cu", "Type 2", "Type 3"]
    np.testing.assert_allclose(atom_colors(some)[1], TYPE_COLORS[1])
    np.testing.assert_allclose(atom_colors(some)[0], element_colors(["Cu"])[0])
    np.testing.assert_allclose(atom_radii(some)[0], element_radii(["Cu"])[0])
    # no types: the element X
    plain = mdapy.System(np.zeros((2, 3)), mdapy.Box(5.0), elements="X")
    assert atom_names(plain).tolist() == ["X", "X"]
    assert atom_names(mdapy.System(np.zeros((2, 3)), mdapy.Box(5.0))).tolist() == [
        "X",
        "X",
    ]
    assert len(np.unique(render(system, width=40, height=40), axis=0)) > 1


def test_colors_and_radii_of_elements_given():
    system = alloy()
    names = np.asarray(system["element"])
    colors = atom_colors(system, elements={"Cu": "#000000", "Ni": (0.0, 1.0, 0.0)})
    np.testing.assert_allclose(colors[names == "Cu"][0], [0, 0, 0])
    np.testing.assert_allclose(colors[names == "Ni"][0], [0, 1, 0])
    np.testing.assert_allclose(colors[names == "Al"][0], element_colors(["Al"])[0])
    radii = atom_radii(system, elements={"Al": 2.0}, scale=0.5)
    np.testing.assert_allclose(radii[names == "Al"], 1.0)
    np.testing.assert_allclose(radii[names == "Cu"], 0.5 * element_radii(["Cu"])[0])
    np.testing.assert_allclose(atom_radii(system, "vdw"), element_radii(names, "vdw"))
    sized = system.with_columns(radius=np.full(len(system), 0.7))
    np.testing.assert_allclose(atom_radii(sized, scale=2), 1.4)
    np.testing.assert_allclose(
        render(sized, width=40, height=40),
        render(system, radius=0.7, width=40, height=40),
    )
    plain = mdapy.System(np.zeros((2, 3)), mdapy.Box(5.0))
    np.testing.assert_allclose(atom_radii(plain), element_radii(["X", "X"]))


def _oklab(srgb, seen_by):
    """OKLab coordinates of sRGB colors as seen by an eye: normal, or
    without red or green cones (Machado, Oliveira and Fernandes, 2009)."""
    eyes = {
        "normal": np.eye(3),
        "protanopia": [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ],
        "deuteranopia": [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ],
    }
    c = np.asarray(srgb, dtype=float)
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    linear = np.clip(linear @ np.array(eyes[seen_by]).T, 0, 1)
    cones = linear @ np.transpose(
        [
            [0.4122214708, 0.5363325363, 0.0514459929],
            [0.2119034982, 0.6806995451, 0.1073969566],
            [0.0883024619, 0.2817188376, 0.6299787005],
        ]
    )
    return np.cbrt(cones) @ np.transpose(
        [
            [0.2104542553, 0.7936177850, -0.0040720468],
            [1.9779984951, -2.4285922050, 0.4505937099],
            [0.0259040371, 0.7827717662, -0.8086757660],
        ]
    )


@pytest.mark.parametrize(
    "seen_by, apart, at_least",
    [("normal", 0.13, 0.07), ("protanopia", 0.09, 0.05), ("deuteranopia", 0.09, 0.05)],
)
def test_the_default_colors_tell_structures_apart(seen_by, apart, at_least):
    """Any two structures by a clear distance, also for color-blind eyes; the
    tints of the other sets by at least a visible one."""
    from mdapy.analysis import DislocationAnalysis
    from mdapy.identify import (
        ChillPlus,
        DiamondStructure,
        PlanarFaults,
        PolyhedralTemplateMatching,
    )

    def closest(colors):
        x = _oklab(colors, seen_by)
        distance = np.linalg.norm(x[:, None] - x[None], axis=2)
        return distance[np.triu_indices(len(x), 1)].min()

    assert closest(PolyhedralTemplateMatching.COLORS) > apart
    assert closest(TYPE_COLORS) > apart
    for colors in (
        DiamondStructure.COLORS,
        ChillPlus.COLORS,
        PolyhedralTemplateMatching.ORDERING_COLORS,
        PlanarFaults.COLORS,
        LABEL_COLORS,
        *(list(c.values()) for c in DislocationAnalysis.FAMILY_COLORS.values()),
    ):
        assert closest(colors) > at_least


ALLOYS = "Al Zr Cu,Cr Co Ni,Fe Ni,Ti Al,Cu Ni,W Mo Ta Nb V,Si C,Ga As,Ga N,Fe Ge".split(
    ","
)
COMPOUNDS = (
    "Al Cu Mg Zn Si,Cr Mn Fe Co Ni,Fe Cr Ni C,Ti Al V,Ti Zr Hf Nb Ta,Zr Cu Ni Al Ti,"
    "Au Ag Cu,Ni Al Cr Co Re W,Mg Al Ca,Nd Fe B,Sm Co,Fe Si,Cu Ta,Cu Nb,Cu Sn,Pb Sn,"
    "H C N O S,C O F Cl,Na Cl,Mg O,Al O,Si O,Fe O,Ti O,Ba Ti O,Sr Ti O,Hf O,U O,Zr O,"
    "Li Co O,Li Fe P O,Li Mn Ni Co O,Y Ba Cu O,Mo S,W Se S,Cd Te,Zn S,Zn O,In Ga As,"
    "B N,Al N,In P,Si Ge,Bi Te Sb Se,Ge Sb Te,Pb Te,Cs Pb I,Cs Pb Br,Ti C,W C,Fe Pt"
).split(",")


@pytest.mark.parametrize(
    ("seen_by", "alloys", "compounds", "yellow"),
    [
        ("normal", 0.15, 0.11, 0.16),
        ("protanopia", 0.115, 0.075, 0.14),
        ("deuteranopia", 0.115, 0.075, 0.14),
    ],
)
def test_elements_that_meet_are_told_apart(seen_by, alloys, compounds, yellow):
    """Also for color-blind eyes, and every element from the pure yellow that
    is left to mark atoms with."""
    for groups, apart in ((ALLOYS, alloys), (COMPOUNDS, compounds)):
        for group in groups:
            x = _oklab(element_colors(group.split()), seen_by)
            distance = np.linalg.norm(x[:, None] - x[None], axis=2)
            assert distance[np.triu_indices(len(x), 1)].min() > apart, group
    mark = _oklab([[1.0, 1.0, 0.0]], seen_by)
    every = _oklab(element_colors(SYMBOLS[1:]), seen_by)
    assert np.linalg.norm(every - mark, axis=1).min() > yellow


def test_the_colors_of_elements_are_quiet():
    """No primaries: of the lightness and strength of the other colors; the
    elements up to Lr all different."""
    lightness, *hue = _oklab(element_colors(SYMBOLS[1:]), "normal").T
    assert 0.34 < lightness.min() and lightness.max() < 0.97
    assert np.hypot(*hue).max() < 0.16
    assert len(np.unique(element_colors(SYMBOLS[1:104]), axis=0)) == 103


def test_one_structure_has_one_color():
    """The same color for a structure in every analysis that finds it."""
    from mdapy.analysis import DislocationAnalysis, ElasticStrain
    from mdapy.identify import (
        AcklandJonesAnalysis,
        CommonNeighborAnalysis,
        DiamondStructure,
        PolyhedralTemplateMatching,
    )

    ptm = PolyhedralTemplateMatching
    colors = dict(zip(ptm.NAMES, ptm.COLORS, strict=True))
    for analysis in (
        CommonNeighborAnalysis,
        AcklandJonesAnalysis,
        DiamondStructure,
        DislocationAnalysis,
        ElasticStrain,
    ):
        for name, color in zip(analysis.NAMES, analysis.COLORS, strict=True):
            assert color == colors.get(name, color)


def test_colors_of_many_grains():
    """The colors of the labels first, then others, all different."""
    from mdapy._colors import distinct

    colors = distinct(60)
    assert colors.shape == (60, 3) and colors.min() >= 0 and colors.max() <= 1
    np.testing.assert_array_equal(colors[:12], LABEL_COLORS)
    np.testing.assert_array_equal(distinct(5), LABEL_COLORS[:5])
    assert distinct(0).shape == (0, 3)
    assert len(np.unique((255 * colors).round(), axis=0)) == 60
