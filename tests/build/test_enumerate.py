# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Enumeration of ordered structures and magnetic orders, against published
counts and a brute force in Cartesian space."""

import itertools

import numpy as np
import polars as pl
import pytest
import spglib

import mdapy
from mdapy import Box, System
from mdapy.analysis import SpaceGroup
from mdapy.build import (
    Enumeration,
    _enumerate,
    build_crystal,
    magnetic_orders,
    ordered_structures,
)
from mdapy.errors import InvalidParameter

FCC = System(
    [[0, 0, 0]], Box((1 - np.eye(3)) * 1.8), elements="Cu"
)  # the primitive cell
HCP = build_crystal("hcp", 2.5, elements="Mg")
SC = build_crystal("sc", 3.0, elements="Mn")


def present(table, species):
    """The count of the structures that hold every species."""
    return table.filter(pl.all_horizontal(pl.col(s) > 0 for s in species))


def per_cells(table):
    return (
        table.group_by("cells")
        .agg(pl.col("count").sum())
        .sort("cells")["count"]
        .to_list()
    )


# published counts


def merged(k, cells):
    """The enumeration with the exchange of the species as an equivalence,
    which the published tables of Hart and Forcade use and the public
    functions do not."""
    names = ("Cu", "Au", "Ag", "Pd")[:k]
    parent = _enumerate._Parent(FCC, [tuple(range(k))])
    return Enumeration(
        parent,
        names,
        [list(e) for e in itertools.permutations(range(k))],
        cells=cells,
        supercell=None,
        bounds={},
        balanced=[],
        moments=None,
    )


@pytest.mark.parametrize(
    "k, cells, published",
    [
        # Hart and Forcade, PRB 77, 224115 (2008), Tables V and VII
        (2, (2, 12), [2, 3, 12, 14, 50, 52, 229, 252, 685, 682, 3875]),
        (3, (3, 8), [3, 13, 23, 130, 197, 1267]),
        (4, (4, 7), [7, 9, 110, 211]),
    ],
)
def test_published_counts_of_fcc(k, cells, published):
    e = merged(k, cells)
    assert per_cells(present(e.table(), e.species)) == published


def test_published_counts_made():
    e = merged(2, (2, 10))
    made = [s.info["cells"] for s in e if len(set(s["element"].tolist())) == 2]
    assert np.bincount(made)[2:].tolist() == [2, 3, 12, 14, 50, 52, 229, 252, 685]
    # Table VI: simple cubic
    e = Enumeration(
        _enumerate._Parent(SC, [(0, 1)]),
        ("Cu", "Au"),
        [[0, 1], [1, 0]],
        cells=(2, 4),
        supercell=None,
        bounds={},
        balanced=[],
        moments=None,
    )
    assert per_cells(present(e.table(), e.species)) == [3, 3, 15]


def test_counts_with_distinct_species():
    # the README of enumlib and Taylor and Curtarolo (arXiv:2612.07413), Table I
    e = ordered_structures(FCC, ["Cu", "Au"], cells=16)
    assert len(e) == 163373
    assert per_cells(e.table())[-1] == 95837
    assert sum(len(labels) for _, labels, _ in e.labels()) == 163373
    assert len(ordered_structures(HCP, ["Mg", "Al", "Zn"], cells=6)) == 584531


def test_named_prototypes():
    found = list(ordered_structures(FCC, ["Cu", "Au"], cells=4))
    groups = {}
    for s in found:
        count = s["element"].tolist().count("Au")
        number = SpaceGroup().compute(s).number
        groups.setdefault((s.info["cells"], count), []).append(number)
    assert 221 in groups[(4, 1)]  # L1_2
    assert 123 in groups[(2, 1)]  # L1_0
    assert 166 in groups[(2, 1)]  # L1_1
    b2 = ordered_structures(
        build_crystal("bcc", 3.0, elements="Cu"), ["Cu", "Zn"], cells=2
    )
    groups = [SpaceGroup().compute(s).number for s in b2]
    assert 221 in groups  # B2


# brute force in Cartesian space


def hermite(m):
    m = np.array(m, dtype=int)
    for i in range(3):
        for j in range(i + 1, m.shape[1]):
            while m[i, j]:
                m[:, i] -= (m[i, i] // m[i, j]) * m[:, j]
                m[:, [i, j]] = m[:, [j, i]]
        if m[i, i] < 0:
            m[:, i] *= -1
        for j in range(i):
            m[:, j] -= (m[i, j] // m[i, i]) * m[:, i]
    return m[:, :3]


class Brute:
    """Structures on the sites of a primitive cell (rows), with a key that is
    the same for two that a symmetry operation of the sites maps onto each
    other."""

    def __init__(self, vectors, frac, allowed, reversal=None):
        self.vectors, self.frac = np.array(vectors), np.array(frac)
        self.allowed, self.reversal = allowed, reversal or {}
        kinds = [sorted(set(map(tuple, allowed))).index(tuple(a)) for a in allowed]
        sym = spglib.get_symmetry((self.vectors, self.frac, kinds), symprec=1e-5)
        self.ops = list(zip(sym["rotations"], sym["translations"]))

    def translations(self, h):
        ranges = (range(h[i, i]) for i in range(3))
        return np.array(list(itertools.product(*ranges)))

    def sites(self, h):
        t = self.translations(h)
        return (t[:, None] + self.frac[None]).reshape(-1, 3)

    def find(self, h, x):
        """The site of the superlattice h at each parent coordinate x."""
        d = np.linalg.solve(h, (x[:, None] - self.sites(h)[None]).reshape(-1, 3).T).T
        d -= np.round(d)
        hit = (np.abs(d).max(axis=1) < 1e-5).reshape(len(x), -1)
        assert (hit.sum(axis=1) == 1).all()
        return hit.argmax(axis=1)

    def images(self, h):
        """(lattice, new order of the sites) of all operations and parent
        translations."""
        if not hasattr(self, "cache"):
            self.cache = {}
        if h.tobytes() not in self.cache:
            found = {}
            x = self.sites(h)
            for w, tau in self.ops:
                other = hermite(w @ h)
                for shift in self.translations(other):
                    order = np.argsort(self.find(other, x @ w.T + tau + shift))
                    found[(tuple(other.ravel()), tuple(order))] = None
            self.cache[h.tobytes()] = list(found)
        return self.cache[h.tobytes()]

    def key(self, h, labels):
        best = []
        for lattice, order in self.images(h):
            moved = tuple(labels[i] for i in order)
            best.append((lattice, moved))
            if self.reversal:
                best.append((lattice, tuple(self.reversal.get(x, x) for x in moved)))
        return min(best)

    def primitive(self, h, labels):
        x = self.sites(h)
        for t in self.translations(h)[1:]:
            if all(labels[i] == j for i, j in zip(self.find(h, x + t), labels)):
                return False
        return True

    def crystal(self, h, labels):
        """The key of the crystal of labels in the cell h, whatever the cell:
        that of its primitive lattice."""
        x = self.sites(h)
        keeping = [
            t
            for t in self.translations(h)
            if all(labels[i] == j for i, j in zip(self.find(h, x + t), labels))
        ]
        small = hermite(np.column_stack([h, np.array(keeping).T]) if keeping else h)
        return self.key(
            small, tuple(labels[i] for i in self.find(h, self.sites(small)))
        )

    def lattices(self, n):
        for a, c in itertools.product(range(1, n + 1), repeat=2):
            if n % (a * c):
                continue
            f = n // (a * c)
            for b, d, e in itertools.product(range(c), range(f), range(f)):
                yield np.array([[a, 0, 0], [b, c, 0], [d, e, f]])

    def labelings(self, h):
        choices = self.allowed * (len(self.sites(h)) // len(self.frac))
        return itertools.product(*choices)

    def all_primitive(self, cells):
        """{key: number of labelings} of the primitive ones of all superlattices."""
        found = {}
        for n in range(1, cells + 1):
            for h in self.lattices(n):
                for labels in self.labelings(h):
                    if set(labels) != {"Va"} and self.primitive(h, labels):
                        key = self.key(h, labels)
                        found[key] = found.get(key, 0) + 1
        return found

    def read(self, system):
        """(h, labels) of a system made on these sites."""
        columns = np.linalg.solve(self.vectors.T, system.box.matrix.T)
        assert np.abs(columns - np.round(columns)).max() < 1e-8
        h = hermite(np.round(columns).astype(int))
        x = (system["positions"] - system.box.origin) @ np.linalg.inv(self.vectors)
        labels = ["Va"] * len(self.sites(h))
        names = system["element"].tolist()
        if "magmoms" in system.table.columns:
            names = [
                f"{e} up" if m > 0 else f"{e} down" if m < 0 else e
                for e, m in zip(names, system["magmoms"])
            ]
        for site, name in zip(self.find(h, x), names):
            assert labels[site] == "Va"
            labels[site] = name
        return h, tuple(labels)

    def check(self, enumeration, cells):
        """The enumeration holds one structure of each class, and its
        degeneracy."""
        expected = self.all_primitive(cells)
        made = {}
        for s in enumeration:
            key = self.key(*self.read(s))
            assert key not in made
            made[key] = s.info["degeneracy"]
        assert made == expected
        assert len(enumeration) == len(expected)


def rows(system):
    return system.box.matrix, system.box.to_fractional(system["positions"])


def test_brute_fcc_and_hcp():
    ab = [["Cu", "Au"]]
    Brute(*rows(FCC), ab).check(ordered_structures(FCC, ["Cu", "Au"], cells=5), 5)
    e = ordered_structures(HCP, ["Mg", "Al"], cells=3)
    Brute(*rows(HCP), ab * 0 + [["Mg", "Al"]] * 2).check(e, 3)
    assert len(e) == 3 + 10 + 50


def test_brute_ternary_with_vacancies():
    e = ordered_structures(FCC, ["Cu", "Au", "Va"], cells=3)
    Brute(*rows(FCC), [["Cu", "Au", "Va"]]).check(e, 3)
    # the crystal without atoms is not one of them
    assert e.table().filter(pl.col("cells") == 1)["count"].sum() == 2
    assert all(len(s) > 0 for s in e)
    only = ordered_structures(FCC, ["Cu", "Va"], cells=1)
    assert len(only) == 1 and len(list(only)) == 1


def test_brute_restricted_sites():
    parent = build_crystal("cscl", 3.0, elements=["Ni", "Al"])
    e = ordered_structures(parent, {"Al": ["Al", "Ti"]}, cells=4)
    Brute(*rows(parent), [["Ni"], ["Al", "Ti"]]).check(e, 4)
    e = ordered_structures(
        parent, [["Ni", "Cu"], ["Al", "Ti"]], cells=2, concentrations={}
    )
    Brute(*rows(parent), [["Ni", "Cu"], ["Al", "Ti"]]).check(e, 2)


def test_brute_triclinic_left_handed():
    # inversion is the only operation
    vectors = np.array([[3.0, 0.1, 0.2], [0.7, 3.3, 0.1], [0.4, 0.9, 3.7]])
    for matrix in (vectors, vectors[[1, 0, 2]]):
        parent = System([[0.5, 0.2, 0.1]], Box(matrix, origin=(1, 2, 3)))
        e = ordered_structures(parent, ["Cu", "Au"], cells=4)
        frac = parent.box.to_fractional(parent["positions"])
        Brute(matrix, frac, [["Cu", "Au"]]).check(e, 4)
        assert all(np.linalg.det(s.box.matrix) > 0 for s in e)


def test_brute_magnetic():
    brute = Brute(
        *rows(SC),
        [["Mn up", "Mn down"]],
        reversal={"Mn up": "Mn down", "Mn down": "Mn up"},
    )
    e = magnetic_orders(SC, {"Mn": 3.0}, cells=4)
    brute.check(e, 4)
    assert per_cells(e.table()) == [1, 3, 3, 15]
    for s in e:
        assert set(np.abs(s["magmoms"])) == {3.0}
        assert s["magmoms"].sum() >= 0  # of each pair, the one with more up


def test_brute_one_cell():
    # every order that repeats in the cell, each once: the cell 4 x 2 x 1 is
    # not kept by the quarter turn, and stripes along x and y both fit in it
    matrix = np.diag([4, 2, 1])
    e = ordered_structures(SC, ["Cu", "Au"], supercell=matrix)
    brute = Brute(*rows(SC), [["Cu", "Au"]])
    h = hermite(matrix.T)
    labelings = list(brute.labelings(h))
    expected = {}
    for labels in labelings:
        key = brute.crystal(h, labels)
        expected[key] = expected.get(key, 0) + 1
    made = {}
    for s in e:
        np.testing.assert_allclose(s.box.matrix, matrix @ SC.box.matrix)
        columns = np.round(np.linalg.solve(SC.box.matrix.T, s.box.matrix.T))
        x = s["positions"] @ np.linalg.inv(SC.box.matrix)
        labels = [None] * len(s)
        for site, name in zip(brute.find(hermite(columns), x), s["element"]):
            labels[site] = name
        key = brute.crystal(h, tuple(labels))
        assert key not in made
        made[key] = s.info["degeneracy"]
    assert len(made) == len(expected) == len(e)
    assert sum(made.values()) == len(labelings) == 256
    assert made == expected


def test_perovskite_orders():
    parent = build_crystal("perovskite", 3.9, elements=["La", "Mn", "O"])
    kwargs = {"supercell": np.diag([2, 2, 2])}
    e = magnetic_orders(parent, {"Mn": 3.0}, **kwargs)
    assert len(e) == 14
    assert sum(s.info["degeneracy"] for s in e) == 2**8
    zero = magnetic_orders(parent, {"Mn": 3.0}, zero_moment=True, **kwargs)
    assert len(zero) == 6
    for s in zero:
        assert s["magmoms"].sum() == 0 and len(s) == 40
    # zero moment needs an even number of magnetic atoms
    assert len(magnetic_orders(parent, {"Mn": 3}, cells=(3, 3), zero_moment=True)) == 0
    assert (
        len(
            magnetic_orders(
                parent, {"Mn": 3}, supercell=np.eye(3, dtype=int) * 1, zero_moment=True
            )
        )
        == 0
    )


def test_two_magnetic_elements():
    parent = build_crystal("cscl", 3.0, elements=["Fe", "Co"])
    e = magnetic_orders(parent, {"Fe": 2.5, "Co": 1.5}, cells=2)
    brute = Brute(
        *rows(parent),
        [["Fe up", "Fe down"], ["Co up", "Co down"]],
        reversal={
            f"{a} {x}": f"{a} {y}"
            for a in ("Fe", "Co")
            for x, y in (("up", "down"), ("down", "up"))
        },
    )
    brute.check(e, 2)
    assert e.species == ("Fe up", "Fe down", "Co up", "Co down")
    zero = magnetic_orders(parent, {"Fe": 2.5, "Co": 1.5}, cells=2, zero_moment=True)
    for s in zero:
        assert s.info["cells"] == 2
        for name in ("Fe", "Co"):
            assert s["magmoms"][s["element"] == name].sum() == 0


# the parent


def test_any_cell_of_the_parent():
    reference = ordered_structures(FCC, ["Cu", "Au"], cells=5).table()
    cube = build_crystal("fcc", 3.6, elements="Cu")
    assert len(cube) == 4
    shifted = System(
        cube["positions"][::-1] + [0.3, 0.1, 0.7], cube.box, elements=["Cu"] * 4
    )
    sheared = System(
        FCC["positions"],
        Box(np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]]) @ FCC.box.matrix),
        elements="Cu",
    )
    for parent in (cube, shifted, sheared):
        assert (
            ordered_structures(parent, ["Cu", "Au"], cells=5).table().equals(reference)
        )


def test_species_per_atom_lowers_the_symmetry():
    cube = build_crystal("fcc", 3.6, elements="Cu")
    frac = cube.box.to_fractional(cube["positions"])
    corner = int(np.argmin(np.abs(frac).sum(axis=1)))
    species = [["Cu", "Au"] if i == corner else ["Cu"] for i in range(4)]
    e = ordered_structures(cube, species, cells=2)
    brute = Brute(cube.box.matrix, frac, species)
    brute.check(e, 2)
    # the sites form a simple cubic lattice with four sites in each cell
    assert len(e) == len(ordered_structures(SC, ["Cu", "Au"], cells=2))


# bounds and numbers


def test_concentrations():
    full = ordered_structures(FCC, ["Cu", "Au"], cells=9).table()
    third = ordered_structures(
        FCC, ["Cu", "Au"], cells=9, concentrations={"Au": (1 / 3, 1 / 3)}
    )
    share = pl.col("Au") * 3 == pl.col("cells")
    assert third.table().equals(full.filter(share))
    assert len(list(third)) == full.filter(share)["count"].sum()
    # 0.1 of 30 sites is three, as 0.1 * 30 is not in floating point
    matrix = np.diag([2, 3, 5])
    e = ordered_structures(
        SC, ["Cu", "Au"], supercell=matrix, concentrations={"Au": (0.1, 0.1)}
    )
    assert e.table()["Au"].unique().to_list() == [3]
    assert sum(s.info["degeneracy"] for s in e) == 4060  # 30 over 3
    none = ordered_structures(
        FCC, ["Cu", "Au"], cells=1, concentrations={"Au": (0.4, 0.6)}
    )
    assert len(none) == 0 and list(none) == [] and none.table().height == 0


def test_numbers_beyond_int64():
    e = ordered_structures(SC, ["Cu", "Au", "Ag"], supercell=np.diag([4, 4, 4]))
    assert e.count > 3**64 // (64 * 48)
    assert e.table()["count"].dtype == pl.Int128
    with pytest.raises(OverflowError):
        len(e)


def test_limit_of_one_superlattice(monkeypatch):
    monkeypatch.setattr(_enumerate, "_LIMIT", 10)
    e = ordered_structures(FCC, ["Cu", "Au"], cells=8)
    with pytest.raises(InvalidParameter, match="structures, more than the 10"):
        list(e)


def test_threads_and_batches_do_not_change_the_result(monkeypatch):
    e = ordered_structures(HCP, ["Mg", "Al"], cells=4)

    def arrays():
        return [(labels.copy(), d.copy()) for _, labels, d in e.labels()]

    with mdapy.num_threads(1):
        first = arrays()
    monkeypatch.setattr(_enumerate, "_BATCH", 10)
    with mdapy.num_threads(4):
        second = arrays()
    assert len(first) == len(second)
    for (a, b), (c, d) in zip(first, second):
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)


def test_index_slice_and_info():
    e = ordered_structures(FCC, ["Cu", "Au"], cells=5)
    made = list(e)
    names = [s.info["name"] for s in made]
    assert len(set(names)) == len(e) == len(made)
    assert names == [s.info["name"] for s in e]
    assert e[17].info["name"] == names[17]
    assert e[-1].info["name"] == names[-1]
    assert [s.info["name"] for s in e[50:3:-7]] == names[50:3:-7]
    assert e[len(e) :] == []
    with pytest.raises(IndexError):
        e[len(e)]
    with pytest.raises(InvalidParameter):
        e[1.0]
    s = made[-1]
    assert round(np.linalg.det(s.info["supercell"])) == s.info["cells"] == 5
    sites, labels, degeneracy = next(iter(e.labels()))
    assert labels.shape == (2, len(sites)) and degeneracy.shape == (2,)
    assert "cells=(1, 5)" in repr(e)
    assert "supercell=" in repr(
        ordered_structures(SC, ["Cu", "Au"], supercell=np.eye(3, dtype=int))
    )
    for name in ("species", "other"):
        with pytest.raises(AttributeError):
            setattr(e, name, None)


# errors


@pytest.mark.parametrize(
    "species, kwargs, message",
    [
        (["Cu", "Au"], {}, "either cells or supercell"),
        (["Cu", "Au"], {"cells": 2, "supercell": np.eye(3, dtype=int)}, "either"),
        (["Cu", "Au"], {"cells": 0}, "cells must"),
        (["Cu", "Au"], {"cells": True}, "cells must"),
        (["Cu", "Au"], {"cells": 2.0}, "cells must"),
        (["Cu", "Au"], {"cells": (3, 2)}, "cells must"),
        (["Cu", "Au"], {"supercell": np.eye(3)}, "integers"),
        (["Cu", "Au"], {"supercell": np.eye(3, dtype=bool)}, "integers"),
        (["Cu", "Au"], {"supercell": np.diag([1, 1, -1])}, "determinant"),
        ("Cu", {"cells": 2}, "list of element symbols"),
        ([], {"cells": 2}, "list of element symbols"),
        (["Cu", "Q"], {"cells": 2}, "unknown element"),
        (["Cu", "Cu"], {"cells": 2}, "repeats"),
        (["Cu"], {"cells": 2}, "no site may hold more than one"),
        ({"Zn": ["Cu", "Au"]}, {"cells": 2}, "no element 'Zn'"),
        ([["Cu", "Au"], ["Cu"]], {"cells": 2}, "2 lists for 1 atoms"),
        (["Cu", "Au"], {"cells": 2, "concentrations": {"Ag": (0, 1)}}, "not a species"),
        (["Cu", "Au"], {"cells": 2, "concentrations": {"Au": (0.6, 0.4)}}, "min, max"),
        (["Cu", "Au"], {"cells": 2, "concentrations": {"Au": 0.5}}, "min, max"),
        (list(mdapy.elements.SYMBOLS[1:38]), {"cells": 2}, "at most 36"),
    ],
)
def test_wrong_arguments(species, kwargs, message):
    with pytest.raises(InvalidParameter, match=message):
        ordered_structures(FCC, species, **kwargs)


def test_wrong_parents_and_moments():
    for parent in (
        "fcc",
        System([[0, 0, 0]], Box(3.0, pbc=[True, True, False]), elements="Cu"),
        System(np.empty((0, 3)), Box(3.0)),
    ):
        with pytest.raises(InvalidParameter):
            ordered_structures(parent, ["Cu", "Au"], cells=2)
    bare = System([[0, 0, 0]], Box(3.0))
    assert len(ordered_structures(bare, ["Cu", "Au"], cells=1)) == 2
    with pytest.raises(InvalidParameter, match="element of each atom"):
        ordered_structures(bare, {"Cu": ["Cu", "Au"]}, cells=1)
    with pytest.raises(InvalidParameter, match="element of each atom"):
        magnetic_orders(bare, {"Fe": 2}, cells=1)
    for moments, message in (
        ({}, "at least one"),
        ([2.0], "at least one"),
        ({"Fe": 2}, "no element"),
        ({"Mn": 0}, "positive"),
        ({"Mn": True}, "positive"),
        ({"Mn": np.nan}, "positive"),
    ):
        with pytest.raises(InvalidParameter, match=message):
            magnetic_orders(SC, moments, cells=2)
    with pytest.raises(InvalidParameter, match="zero_moment"):
        magnetic_orders(SC, {"Mn": 1}, cells=2, zero_moment=1)
    many = System(
        np.arange(37)[:, None] * [3.0, 0, 0],
        Box([111, 3, 3]),
        elements=list(mdapy.elements.SYMBOLS[1:38]),
    )
    with pytest.raises(InvalidParameter, match="at most 36"):
        magnetic_orders(many, {"H": 1}, cells=1)
