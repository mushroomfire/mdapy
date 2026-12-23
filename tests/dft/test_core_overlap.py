# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""How deep the cores of pseudopotentials overlap, on the processor; the
warning of the calculator, with a GPU, in test_hot_electrons.py."""

from types import SimpleNamespace

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators._dft.calculator import _core_overlap
from mdapy.calculators._dft.upf import Projector, Pseudopotential


def test_overlap_of_crystals():
    """Of the nearest neighbors, images of the one atom of a cell among
    them; none where the spheres do not touch, or have no radius."""
    a = 3.0
    one = mdapy.System(
        np.zeros((1, 3)),
        mdapy.Box(a / 2 * (1 - np.eye(3))),
        elements=["Al"],
    )
    near = a / 2**0.5
    depth, (i, j, d) = _core_overlap(one, [0], [1.4])
    assert (i, j) == (0, 0) and d == pytest.approx(near)
    assert depth == pytest.approx(1 - near / 2.8)
    assert _core_overlap(one, [0], [near / 2 - 1e-6]) == (0.0, None)
    assert _core_overlap(one, [0], [0.0]) == (0.0, None)


def test_overlap_takes_the_radii_of_each_kind():
    """The deepest pair is not the closest one when its spheres are small."""
    box = mdapy.Box([20.0, 20.0, 20.0])
    x = np.array([[1.0, 0, 0], [1.9, 0, 0], [8.0, 0, 0], [9.2, 0, 0]])
    s = mdapy.System(x, box, elements=["H", "H", "C", "C"])
    depth, (i, j, d) = _core_overlap(s, [0, 0, 1, 1], [0.5, 1.0])
    assert sorted((i, j)) == [2, 3] and d == pytest.approx(1.2)
    assert depth == pytest.approx(0.4)
    # within the reach of the largest radius, but not of their own
    apart = s.filter(np.array([True, True, False, False]))
    assert _core_overlap(apart, [0, 0], [0.4, 1.0]) == (0.0, None)
    assert _core_overlap(apart, [0, 0], [0.0, 1.0]) == (0.0, None)


def test_radius_is_where_the_longest_projector_ends():
    r = np.arange(200) * 0.01
    beta = np.zeros(200)
    pp = SimpleNamespace(
        r=r, projectors=(Projector(0, beta, 121), Projector(1, beta, 132))
    )
    assert Pseudopotential.core_radius.fget(pp) == pytest.approx(1.31)
    beyond = SimpleNamespace(r=r, projectors=(Projector(0, beta, 500),))
    assert Pseudopotential.core_radius.fget(beyond) == pytest.approx(1.99)
    assert Pseudopotential.core_radius.fget(SimpleNamespace(r=r, projectors=())) == 0.0


def test_diamond_overlaps_from_five_grams():
    """Carbon of 1.31 Bohr: apart at its own density, together from 4.9
    g/cm³."""
    radius = 1.31 * 0.529177
    assert _core_overlap(build_crystal("diamond", 3.567, elements="C"), [0] * 8, [radius])[0] == 0.0  # fmt: skip
    a = (8 * 12.011 / 0.602214 / 6.458) ** (1 / 3)
    depth, _ = _core_overlap(
        build_crystal("diamond", a, elements="C"), [0] * 8, [radius]
    )
    assert depth == pytest.approx(1 - a * 3**0.5 / 4 / (2 * radius))
