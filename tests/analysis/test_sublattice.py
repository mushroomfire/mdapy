# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest

import mdapy
from mdapy.analysis import LATTICES, SublatticeOrder
from mdapy.build import build_crystal
from mdapy.errors import InvalidParameter, MissingProperty

A = 3.2


def alloy(repeat=(4, 5, 6), seed=0, elements=("Mo", "Nb", "Ta", "W")):
    """A bcc crystal with its elements at random."""
    system = build_crystal("bcc", A, repeat=repeat)
    rng = np.random.default_rng(seed)
    return system.with_columns(element=rng.choice(elements, len(system)).tolist())


def brute_force(system, plus, minus, radius=None):
    """The order by hand: the nearest site of each sublattice by the
    minimum image, and the local order by the sum over every pair of
    atoms whose sites lie in the cube around a site."""
    lengths = np.diag(system.box.matrix)
    cells = np.rint(lengths / A).astype(int)
    h = lengths / (2 * cells)
    x = np.asarray(system["positions"]) - system.box.origin
    corners = np.rint(x / (2 * h)) * 2 * h
    centers = (np.rint(x / (2 * h) - 0.5) + 0.5) * 2 * h
    d_corner = np.abs(x - corners).max(axis=1)
    d_center = np.abs(x - centers).max(axis=1)
    on_corner = d_corner < d_center
    nearest = np.where(on_corner[:, None], corners, centers)
    p = np.where(on_corner, 1, -1)
    element = np.array(system.table["element"].to_list())
    sign = np.isin(element, plus).astype(int) - np.isin(element, minus).astype(int)
    s = sign * p
    order = s.sum() / np.abs(s).sum()
    excess = {e: p[element == e].mean() for e in set(element)}
    if radius is None:
        return order, excess, None
    # the periodic images of each site in the cube, along each axis
    reach = (np.rint(radius / h) + 0.5) * h
    delta = nearest[:, None, :] - nearest[None, :, :]
    images = np.floor((reach - delta) / lengths) - np.ceil((-reach - delta) / lengths)
    inside = np.maximum(images + 1, 0).prod(axis=2)
    spins = inside @ s
    weights = inside @ np.abs(s)
    local = np.where(weights > 0, spins / np.maximum(weights, 1), 0.0)
    return order, excess, local


def test_a_perfect_b2_is_fully_ordered():
    system = build_crystal("cscl", A, elements=("Mo", "Ta"), repeat=(3, 4, 5))
    result = SublatticeOrder("Mo", "Ta", A, radius=5.0).compute(system)
    assert result.elements == ("Mo", "Ta")
    assert result.cells.tolist() == [3, 4, 5]
    assert result.order == 1.0
    assert result.excess.tolist() == [1.0, -1.0]
    element = np.array(system.table["element"].to_list())
    assert (result.sublattice == np.where(element == "Mo", 1, -1)).all()
    assert (result.spin == 1).all()
    assert (result.local_order == 1).all() and (result.domain == 1).all()
    assert result.fractions.tolist() == [1.0, 0.0, 0.0]
    assert result.compositions.tolist() == [[0.5, 0.5], [0.0, 0.0], [0.0, 0.0]]
    # the elements the other way round, or the other sublattice first
    assert SublatticeOrder("Ta", "Mo", A).compute(system).order == -1.0
    shifted = SublatticeOrder("Mo", "Ta", A, origin=[A / 2] * 3).compute(system)
    assert shifted.order == -1.0
    assert (shifted.sublattice == -result.sublattice).all()
    again = SublatticeOrder("Mo", "Ta", A, origin=[A, -2 * A, 0.0]).compute(system)
    assert again.order == 1.0 and (again.sublattice == result.sublattice).all()


@pytest.mark.parametrize("radius", [None, 3.5, 5.0, 6.5])
def test_random_alloys_match_numpy(radius):
    system = alloy()
    plus, minus = ("Mo", "W"), ("Nb", "Ta")
    result = SublatticeOrder(plus, minus, A, radius=radius).compute(system)
    order, excess, local = brute_force(system, plus, minus, radius)
    assert result.order == pytest.approx(order, abs=1e-15)
    for element, value in zip(result.elements, result.excess):
        assert value == pytest.approx(excess[element], abs=1e-15)
    if radius is None:
        assert result.local_order is None and result.domain is None
        assert result.fractions is None and result.compositions is None
        return
    np.testing.assert_allclose(result.local_order, local, rtol=0, atol=1e-15)
    domain = np.where(local > 0.5, 1, np.where(local < -0.5, -1, 0))
    assert (result.domain == domain).all()
    element = np.array(system.table["element"].to_list())
    for k, value in enumerate((1, -1, 0)):
        members = domain == value
        assert result.fractions[k] == pytest.approx(members.mean())
        for i, e in enumerate(result.elements):
            expected = (element[members] == e).mean() if members.any() else 0.0
            assert result.compositions[k, i] == pytest.approx(expected)


def test_order_is_the_same_wherever_the_crystal_is():
    """Moving the box and the atoms together, or wrapping atoms by whole
    periods, changes nothing; reordering the atoms reorders the values."""
    system = alloy(seed=1)
    order = SublatticeOrder(("Mo", "W"), ("Nb", "Ta"), A, radius=4.0)
    result = order.compute(system)
    shift = np.array([7.3, -2.1, 40.4])
    box = system.box
    moved = mdapy.System(
        np.asarray(system["positions"]) + shift,
        mdapy.Box(box.matrix, origin=box.origin + shift),
    ).with_columns(element=system.table["element"].to_list())
    periods = np.random.default_rng(2).integers(-2, 3, size=(len(system), 3))
    wrapped = system.with_columns(
        positions=np.asarray(system["positions"]) + periods @ box.matrix
    )
    perm = np.random.default_rng(3).permutation(len(system))
    for other, index in ((moved, slice(None)), (wrapped, slice(None))):
        found = order.compute(other)
        assert found.order == result.order
        for name in ("sublattice", "spin", "local_order", "domain"):
            assert (getattr(found, name) == getattr(result, name)[index]).all()
    found = order.compute(system.gather(perm))
    assert found.order == pytest.approx(result.order, abs=1e-15)
    for name in ("sublattice", "spin", "local_order", "domain"):
        assert (getattr(found, name) == getattr(result, name)[perm]).all()
    np.testing.assert_allclose(found.fractions, result.fractions)


def test_displaced_atoms_keep_their_sites():
    """Atoms moved by less than the tolerance, in a box a little strained,
    give the same sites as the perfect lattice."""
    system = alloy(seed=4)
    order = SublatticeOrder(("Mo", "W"), ("Nb", "Ta"), A * 1.03, radius=5.0)
    result = order.compute(system)
    rng = np.random.default_rng(5)
    h = A / 2
    scale = np.array([1.01, 0.99, 1.02])
    shaken = mdapy.System(
        (
            np.asarray(system["positions"])
            + rng.uniform(-0.44, 0.44, (len(system), 3)) * h
        )
        * scale,
        mdapy.Box(system.box.matrix * scale),
    ).with_columns(element=system.table["element"].to_list())
    found = order.compute(shaken)
    assert found.order == result.order
    assert (found.sublattice == result.sublattice).all()
    assert (found.local_order == result.local_order).all()


def test_antiphase_domains():
    """Two B2 domains of opposite phase, the plus elements on the corners
    for x below half the box and on the centers above, cancel globally and
    are found locally away from their boundaries."""
    system = build_crystal("cscl", A, elements=("Mo", "Ta"), repeat=(12, 3, 3))
    x = np.asarray(system["positions"])[:, 0]
    element = np.array(system.table["element"].to_list())
    upper = x >= 6 * A
    element[upper] = np.where(element[upper] == "Mo", "Ta", "Mo")
    system = system.with_columns(element=element.tolist())
    result = SublatticeOrder("Mo", "Ta", A, radius=A).compute(system)
    assert result.order == 0.0
    assert result.excess.tolist() == [0.0, 0.0]
    assert (result.spin == np.where(upper, -1, 1)).all()
    # a cube of half edge a reaches 2 points of the grid on each side
    distance = np.minimum(np.abs(x - 6 * A + A / 4), np.abs(x - 12 * A + A / 4))
    distance = np.minimum(distance, np.abs(x + A / 4))
    far = distance > 2.2 * A / 2
    assert (result.domain[far & ~upper] == 1).all()
    assert (result.domain[far & upper] == -1).all()
    assert (result.domain[~far] == 0).any()
    assert result.fractions[0] == pytest.approx(result.fractions[1])
    assert result.fractions.sum() == pytest.approx(1.0)


def test_other_elements_and_vacancies():
    """Elements outside plus and minus carry no spin but have an excess;
    empty sites change nothing for the atoms left."""
    system = alloy(elements=("Mo", "Nb", "W"), seed=6)
    result = SublatticeOrder("Mo", ("Nb", "Ta"), A, radius=4.0).compute(system)
    element = np.array(system.table["element"].to_list())
    assert result.elements == ("Nb", "Mo", "W")
    assert (result.spin[element == "W"] == 0).all()
    order, excess, local = brute_force(system, ("Mo",), ("Nb",), 4.0)
    assert result.order == pytest.approx(order, abs=1e-15)
    assert result.excess[2] == pytest.approx(excess["W"], abs=1e-15)
    np.testing.assert_allclose(result.local_order, local, rtol=0, atol=1e-15)
    keep = np.random.default_rng(7).random(len(system)) > 0.2
    holes = system.filter(keep)
    found = SublatticeOrder("Mo", ("Nb", "Ta"), A, radius=4.0).compute(holes)
    order, _, local = brute_force(holes, ("Mo",), ("Nb",), 4.0)
    assert found.order == pytest.approx(order, abs=1e-15)
    assert (found.sublattice == result.sublattice[keep]).all()
    np.testing.assert_allclose(found.local_order, local, rtol=0, atol=1e-15)


def test_a_cube_with_no_spin_has_no_local_order():
    system = build_crystal("bcc", A, repeat=(8, 2, 2))
    x = np.asarray(system["positions"])[:, 0]
    element = np.where(x < A, "Mo", "W")
    element[(x < A) & (np.asarray(system["positions"])[:, 1] > A / 4)] = "Ta"
    system = system.with_columns(element=element.tolist())
    result = SublatticeOrder("Mo", "Ta", A, radius=A / 2).compute(system)
    far = (x > 3 * A) & (x < 6 * A)
    assert (result.local_order[far] == 0).all() and (result.domain[far] == 0).all()


def test_columns_of_the_result():
    system = alloy(seed=8)
    result = SublatticeOrder(("Mo", "W"), ("Nb", "Ta"), A).compute(system)
    assert set(result.columns()) == {"sublattice", "sublattice_spin"}
    local = SublatticeOrder(("Mo", "W"), ("Nb", "Ta"), A, radius=4.0).compute(system)
    marked = system.with_columns(local)
    for column, name in (
        ("sublattice", "sublattice"),
        ("sublattice_spin", "spin"),
        ("sublattice_order", "local_order"),
        ("sublattice_domain", "domain"),
    ):
        assert (np.asarray(marked[column]) == getattr(local, name)).all()
    weights = np.asarray(marked["abs(sublattice_spin)"])
    assert weights.sum() == np.abs(local.spin).sum()
    assert result.sublattice.dtype == np.int8 and result.spin.dtype == np.int8
    with pytest.raises(ValueError):
        result.spin[0] = 0
    assert LATTICES == ("bcc",)
    assert repr(SublatticeOrder("Mo", ["Ta"], 3.0)) == (
        "SublatticeOrder(('Mo',), ('Ta',), 3.0)"
    )


@pytest.mark.parametrize(
    "arguments, message",
    [
        (("Mo", "Mo", A), "in both plus and minus"),
        (((), "Ta", A), "must each name an element"),
        (("Mo", (), A), "must each name an element"),
        (("Xx", "Ta", A), "unknown element 'Xx' in plus"),
        (("Mo", "Ta", 0.0), "a must be a positive finite number"),
        (("Mo", "Ta", "3"), "a must be a positive finite number"),
        (("Mo", "Ta", np.inf), "a must be a positive finite number"),
        (("Mo", "Ta", True), "a must be a positive finite number"),
        (("Mo", "Ta", A, {"lattice": "fcc"}), "lattice must be one of"),
        (("Mo", "Ta", A, {"origin": [0, 0]}), "origin must be three"),
        (("Mo", "Ta", A, {"origin": [0, np.nan, 0]}), "origin must be three"),
        (("Mo", "Ta", A, {"radius": 0.0}), "radius must be a positive"),
        (("Mo", "Ta", A, {"radius": np.inf}), "radius must be a positive finite"),
        (("Mo", "Ta", A, {"threshold": np.nan}), "threshold must be"),
        (("Mo", "Ta", A, {"threshold": 1.0}), "threshold must be"),
        (("Mo", "Ta", A, {"threshold": -0.1}), "threshold must be"),
    ],
)
def test_invalid_parameters(arguments, message):
    options = arguments[3] if len(arguments) > 3 else {}
    with pytest.raises(InvalidParameter, match=message):
        SublatticeOrder(*arguments[:3], **options)


def test_systems_it_cannot_order():
    order = SublatticeOrder("Mo", "Ta", A)
    b2 = build_crystal("cscl", A, elements=("Mo", "Ta"), repeat=3)
    with pytest.raises(InvalidParameter, match="no atoms"):
        order.compute(b2.filter(np.zeros(len(b2), dtype=bool)))
    with pytest.raises(MissingProperty, match="element column"):
        order.compute(b2.drop("element"))
    with pytest.raises(InvalidParameter, match="no atom is of the plus or minus"):
        SublatticeOrder("W", "Nb", A).compute(b2)
    tilted = b2.with_box(mdapy.Box([[3 * A, 0, 0], [A, 3 * A, 0], [0, 0, 3 * A]]))
    with pytest.raises(InvalidParameter, match="along x, y and z"):
        order.compute(tilted)
    with pytest.raises(InvalidParameter, match="periodic"):
        order.compute(b2.with_box(mdapy.Box(b2.box.matrix, pbc=(True, True, False))))
    with pytest.raises(InvalidParameter, match="holds no cubic cell"):
        SublatticeOrder("Mo", "Ta", 10 * A).compute(b2)
    with pytest.raises(InvalidParameter, match="0.50 times half the lattice"):
        order.compute(b2.with_columns(positions=np.asarray(b2["positions"]) + A / 4))
    fcc = build_crystal("fcc", A, elements="Mo", repeat=3)
    with pytest.raises(InvalidParameter, match="not on a site of the bcc"):
        order.compute(fcc.with_columns(element=["Mo", "Ta"] * (len(fcc) // 2)))
    positions = np.asarray(b2["positions"]).copy()
    positions[1] = positions[0] + [3 * A, 0, 0]
    with pytest.raises(InvalidParameter, match="two atoms are on the same site"):
        order.compute(b2.with_columns(positions=positions))
