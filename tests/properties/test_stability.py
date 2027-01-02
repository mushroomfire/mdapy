# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Phase stability against hand calculations, brute force over all simplices
and all corners, and pymatgen where installed."""

import itertools

import numpy as np
import pytest

from mdapy import System
from mdapy.errors import InvalidParameter, MissingProperty
from mdapy.properties.thermodynamics import phase_stability

SYMBOLS = ("Al", "Cu", "Ni", "Zr")


def entry(counts, formation, shift=None):
    """An entry from a formation energy per atom and energies of the elements."""
    atoms = sum(counts.values())
    extra = 0.0 if shift is None else sum(counts[e] * shift[e] for e in counts)
    return (counts, formation * atoms + extra)


def entries_of(table, shift=None):
    return {name: entry(c, f, shift) for name, (c, f) in table.items()}


def random_table(seed, n, extra, levels=None):
    """The elements and compounds of small integer compositions: energies at
    random, or from a few levels, so that many points are coplanar."""
    rng = np.random.default_rng(seed)
    table = {e: ({e: 1}, 0.0) for e in SYMBOLS[:n]}
    for i in range(extra):
        counts = rng.integers(0, 3, n)
        if not counts.any():
            counts[rng.integers(n)] = 1
        value = rng.uniform(-1, 0.3) if levels is None else rng.choice(levels)
        composition = {e: int(k) for e, k in zip(SYMBOLS, counts) if k}
        if len(composition) == 1:
            value = abs(value)  # the reference stays the element
        table[f"p{i:02d}"] = (composition, float(value))
    return table


def brute_hull(x, f, b):
    """The lowest energy over all sets of n entries that can make up b."""
    best = np.inf
    n = x.shape[1]
    for chosen in itertools.combinations(range(len(x)), n):
        matrix = x[list(chosen)].T
        if abs(np.linalg.det(matrix)) < 1e-10:
            continue
        w = np.linalg.solve(matrix, b)
        if (w >= -1e-10).all():
            best = min(best, float(w @ f[list(chosen)]))
    return best


def brute_corners(x, f, p, lowest):
    """All points where n independent planes meet within the region of p."""
    n = x.shape[1]
    absent = np.flatnonzero(x[p] == 0)
    planes = np.vstack([x, np.eye(n)[absent]])
    values = np.concatenate([f, np.full(len(absent), lowest)])
    sets = [c for c in itertools.combinations(range(len(planes)), n - 1) if p not in c]
    corners = []
    for chosen in sets:
        rows = [p, *chosen]
        if abs(np.linalg.det(planes[rows])) < 1e-10:
            continue
        mu = np.linalg.solve(planes[rows], values[rows])
        if (x @ mu <= f + 1e-9).all() and (mu[absent] >= lowest - 1e-9).all():
            corners.append(mu)
    return distinct(corners, n)


def distinct(points, n):
    kept = []
    for point in points:
        if not any(np.abs(point - other).max() < 1e-6 for other in kept):
            kept.append(point)
    return np.array(kept).reshape(-1, n)


def same_points(a, b, tolerance=1e-7):
    assert len(a) == len(b), (a, b)
    gaps = np.abs(a[:, None] - b[None]).max(axis=2)
    assert gaps.min(axis=0).max() < tolerance
    assert gaps.min(axis=1).max() < tolerance


def lowest_of_each_composition(result):
    found = {}
    for i, x in enumerate(result.fractions):
        key = tuple(np.round(x, 9))
        if key not in found or (
            result.formation_energy[i] < result.formation_energy[found[key]]
        ):
            found[key] = i
    return sorted(found.values())


def check_brute_force(result):
    x, f = result.fractions, result.formation_energy
    for i in range(len(result.names)):
        hull = brute_hull(x, f, x[i])
        assert result.above_hull[i] == pytest.approx(f[i] - hull, abs=2e-8)
        parts = result.decomposition(result.names[i])
        rows = [result.names.index(name) for name in parts]
        share = np.array(list(parts.values()))
        assert share.sum() == pytest.approx(1)
        np.testing.assert_allclose(share @ x[rows], x[i], atol=1e-9)
        if not result.stable[i]:
            assert share @ f[rows] == pytest.approx(hull, abs=1e-8)
        others = (x != x[i]).any(axis=1)
        pure = (x[i] == 1).any()
        if pure or not result.stable[~others].any():
            assert result.without_composition[i] == result.above_hull[i]
        else:
            expected = f[i] - brute_hull(x[others], f[others], x[i])
            assert result.without_composition[i] == pytest.approx(expected, abs=1e-8)
        assert result.hull_energy(dict(zip(result.elements, x[i]))) == pytest.approx(
            hull, abs=1e-8
        )


def check_regions(result, lowest=-10.0):
    kept = [i for i in lowest_of_each_composition(result) if result.stable[i]]
    x = result.fractions[kept]
    # the planes of a region are those of the hull itself
    f = np.array(
        [brute_hull(result.fractions, result.formation_energy, row) for row in x]
    )
    regions = {
        result.names[i]: result.stability_region(result.names[i], lowest=lowest)
        for i in kept
    }
    for p, i in enumerate(kept):
        region = regions[result.names[i]]
        same_points(region.relative, brute_corners(x, f, p, lowest))
        absent = region.fractions == 0
        at_limit = (np.abs(region.relative[:, absent] - lowest) < 1e-7).any(axis=1)
        np.testing.assert_array_equal(region.bounded, ~at_limit)
        for mu, names, bounded in zip(
            region.relative, region.coexisting, region.bounded
        ):
            assert set(region.phases) <= set(names)
            touching = {result.names[k] for k, on in zip(kept, x @ mu - f) if abs(on) < 1e-10}  # fmt: skip
            assert touching <= set(names)
            # a corner of two phases is the same numbers from both
            for name in set(names) & set(regions):
                if bounded:
                    other = regions[name].relative
                    assert (other == mu).all(axis=1).any(), (name, mu, other)
    return regions


BINARY = {
    "Al": ({"Al": 1}, 0.0),
    "Cu": ({"Cu": 1}, 0.0),
    "AlCu": ({"Al": 1, "Cu": 1}, -0.3),
    "Al3Cu": ({"Al": 3, "Cu": 1}, -0.1),
}


def test_a_binary_by_hand():
    result = phase_stability(entries_of(BINARY))
    assert result.elements == ("Al", "Cu")
    assert result.names == ("Al", "Cu", "AlCu", "Al3Cu")
    np.testing.assert_array_equal(result.stable, [True, True, True, False])
    # halfway between Al and AlCu
    np.testing.assert_allclose(result.above_hull, [0, 0, 0, 0.05], atol=1e-12)
    np.testing.assert_allclose(result.without_composition, [0, 0, -0.3 + 0.2 / 3, 0.05])
    assert result.decomposition("Al3Cu") == pytest.approx({"Al": 0.5, "AlCu": 0.5})
    assert result.decomposition({"Al": 1, "Cu": 3}) == pytest.approx(
        {"AlCu": 0.5, "Cu": 0.5}
    )
    assert result.hull_energy({"Al": 1, "Cu": 1}) == pytest.approx(-0.3)
    region = result.stability_region("AlCu")
    np.testing.assert_allclose(region.relative, [[-0.6, 0], [0, -0.6]], atol=1e-12)
    assert region.coexisting == (("AlCu", "Cu"), ("Al", "AlCu"))
    assert region.rich("Al") == pytest.approx({"Al": 0.0, "Cu": -0.6})
    assert region.rich("Cu") == pytest.approx({"Al": -0.6, "Cu": 0.0})
    # a pure element: the other one has no lower limit
    pure = result.stability_region("Al", lowest=-5)
    np.testing.assert_allclose(pure.relative, [[0, -5], [0, -0.6]], atol=1e-12)
    np.testing.assert_array_equal(pure.bounded, [False, True])
    assert pure.chemical_potentials[0] == {"Al": 0.0, "Cu": -5.0}
    table = result.table()
    assert table.columns[:3] == ["name", "Al", "Cu"]
    assert table["decomposition"][3] == "0.5 Al + 0.5 AlCu"
    check_brute_force(result)


def test_systems_and_their_energies():
    al = System(np.zeros((1, 3)), elements="Al", info={"energy": -3.0})
    cu = System(np.zeros((2, 3)) + [[0.0], [1.0]], elements="Cu", info={"energy": -8.0})
    both = System(
        np.array([[0.0, 0, 0], [1, 0, 0]]),
        elements=["Cu", "Al"],
        info={"energy": -8.0},
    )
    result = phase_stability({"Al": al, "Cu": cu, "AlCu": both})
    np.testing.assert_allclose(result.references, [-3, -4])
    np.testing.assert_allclose(result.energy, [-3, -4, -4])
    np.testing.assert_allclose(result.formation_energy, [0, 0, -0.5])
    region = result.stability_region("AlCu")
    assert region.rich("Al") == pytest.approx({"Al": -3.0, "Cu": -5.0})


def test_entries_on_edges_and_lines_and_one_plane():
    # X lies on the line from AlCu to Zr, Y in the plane of AlCu, CuZr and AlZr
    table = {
        "Al": ({"Al": 1}, 0.0),
        "Cu": ({"Cu": 1}, 0.0),
        "Zr": ({"Zr": 1}, 0.0),
        "AlCu": ({"Al": 1, "Cu": 1}, -0.3),
        "CuZr": ({"Cu": 1, "Zr": 1}, -0.3),
        "AlZr": ({"Al": 1, "Zr": 1}, -0.3),
        "X": ({"Al": 1, "Cu": 1, "Zr": 2}, -0.15),
        "Y": ({"Al": 1, "Cu": 1, "Zr": 1}, -0.3),
        "Cu2Zr2": ({"Cu": 2, "Zr": 2}, -0.3),
        "worse": ({"Al": 2, "Cu": 2}, -0.1),
    }
    result = phase_stability(entries_of(table))
    assert result.stable[result.names.index("Y")]
    assert result.stable[result.names.index("Cu2Zr2")]
    assert result.above_hull[result.names.index("worse")] == pytest.approx(0.2)
    assert result.decomposition("worse") == {"AlCu": 1.0}
    # a polymorph of equal energy stands beside the other
    region = result.stability_region("CuZr")
    assert region.phases == ("Cu2Zr2", "CuZr")
    assert result.without_composition[result.names.index("CuZr")] < 0
    check_brute_force(result)
    check_regions(result)


@pytest.mark.parametrize(("seed", "n"), [(1, 3), (2, 4)])
def test_random_sets_against_brute_force(seed, n):
    result = phase_stability(entries_of(random_table(seed, n, 20 - n)))
    check_brute_force(result)
    check_regions(result)


@pytest.mark.parametrize("seed", range(12))
def test_degenerate_sets_against_brute_force(seed):
    levels = [-0.6, -0.4, -0.3, -0.2, 0.0]
    n = 3 if seed < 10 else 4
    result = phase_stability(entries_of(random_table(seed, n, 10, levels)))
    check_brute_force(result)
    check_regions(result)


def test_many_degenerate_pivots():
    """Every compound of a grid of compositions on one plane: the simplex meets
    ties at each step and still ends."""
    table = {e: ({e: 1}, 0.0) for e in SYMBOLS}
    for i, counts in enumerate(itertools.product(range(3), repeat=4)):
        composition = {e: k for e, k in zip(SYMBOLS, counts) if k}
        if len(composition) > 1:
            x = np.array(counts) / sum(counts)
            table[f"p{i}"] = (composition, float(x @ x) - 1)
    result = phase_stability(entries_of(table))
    assert result.above_hull.min() == 0
    assert result.stable.sum() > 4
    region = result.stability_region("Al")
    assert region.bounded.any()


@pytest.mark.parametrize("noise", [1e-10, 5e-9, 2e-8, 1e-6])
def test_nearly_degenerate_sets(noise):
    """Points off a plane by about the tolerance of the hull: each stable phase
    still has a region, and its corners are those found by brute force."""
    for seed in range(6):
        n = 3 if seed % 2 else 4
        table = random_table(seed, n, 10, [-0.6, -0.4, -0.3, -0.2, 0.0])
        rng = np.random.default_rng(seed)
        table = {
            name: (c, f + (rng.uniform(-noise, noise) if len(c) > 1 else 0))
            for name, (c, f) in table.items()
        }
        result = phase_stability(entries_of(table))
        kept = [i for i in lowest_of_each_composition(result) if result.stable[i]]
        x = result.fractions[kept]
        f = np.array(
            [brute_hull(result.fractions, result.formation_energy, row) for row in x]
        )
        for p, i in enumerate(kept):
            found = result.stability_region(result.names[i]).relative
            assert (x @ found.T - f[:, None]).max() < 1e-7
            expected = brute_corners(x, f, p, -10.0)
            gaps = np.abs(expected[:, None] - found[None]).max(axis=2)
            assert gaps.min(axis=1).max() < 1e-5
            assert gaps.min(axis=0).max() < 1e-5


def test_the_smallest_index_rule(monkeypatch):
    """The simplex with Bland's rule from the first step, which it otherwise takes
    only after many degenerate ones."""
    monkeypatch.setattr("mdapy.properties._stability._STALLS", 0)
    result = phase_stability(entries_of(random_table(3, 4, 14, [-0.4, -0.2, 0.0])))
    check_brute_force(result)


def test_one_element():
    result = phase_stability(
        {"fcc": ({"Al": 4}, -12.0), "bcc": ({"Al": 2}, -5.8), "sc": ({"Al": 1}, -3)}
    )
    np.testing.assert_allclose(result.above_hull, [0, 0.1, 0], atol=1e-12)
    np.testing.assert_allclose(result.without_composition, result.above_hull)
    region = result.stability_region("fcc")
    assert region.phases == ("fcc", "sc")
    np.testing.assert_array_equal(region.vertices, [[-3.0]])
    assert region.coexisting == (("fcc", "sc"),)
    assert region.rich("Al") == {"Al": -3.0}


def test_total_energies_of_thousands_of_eV():
    table = random_table(5, 3, 14)
    table |= {"twin": table["p01"], "near": ({"Al": 1, "Cu": 1}, -2.0)}
    small = phase_stability(entries_of(table))
    shift = {"Al": -6123.456789, "Cu": -48765.4321, "Ni": 0.0, "Zr": 31415.9265}
    shift = {"Al": shift["Al"], "Cu": shift["Cu"], "Ni": shift["Zr"]}
    large = phase_stability(entries_of(table, shift))
    np.testing.assert_allclose(large.formation_energy, small.formation_energy, atol=1e-9)  # fmt: skip
    np.testing.assert_allclose(large.above_hull, small.above_hull, atol=1e-9)
    np.testing.assert_array_equal(large.stable, small.stable)
    for name, stable in zip(small.names, small.stable):
        assert small.decomposition(name) == pytest.approx(large.decomposition(name))
        if stable:
            a = small.stability_region(name)
            b = large.stability_region(name)
            np.testing.assert_allclose(b.relative, a.relative, atol=1e-8)
            np.testing.assert_allclose(b.vertices - a.vertices, np.tile(list(shift.values()), (len(a.vertices), 1)), atol=1e-8)  # fmt: skip
            assert a.coexisting == b.coexisting


@pytest.mark.parametrize("levels", [None, [-0.4, -0.2, 0.0]])
def test_the_order_of_entries_and_elements_does_not_matter(levels):
    table = random_table(7, 3, 12, levels)
    table["copy"] = table["p02"]
    one = phase_stability(entries_of(table))
    names = list(table)
    np.random.default_rng(0).shuffle(names)
    rename = {"Al": "Zr", "Cu": "Al", "Ni": "Cu"}
    turned = {
        name: ({rename[e]: 3 * k for e, k in table[name][0].items()}, table[name][1])
        for name in names
    }
    two = phase_stability(entries_of(turned))
    assert two.elements == ("Al", "Cu", "Zr")
    at = [two.names.index(name) for name in one.names]
    np.testing.assert_allclose(two.above_hull[at], one.above_hull, atol=1e-12)
    np.testing.assert_allclose(
        two.without_composition[at], one.without_composition, atol=1e-12
    )
    columns = [two.elements.index(rename[e]) for e in one.elements]
    for name, stable in zip(one.names, one.stable):
        if levels is None:
            assert two.decomposition(name) == pytest.approx(one.decomposition(name))
        if stable:
            a, b = one.stability_region(name), two.stability_region(name)
            same_points(a.relative, b.relative[:, columns])
            assert set(a.coexisting) == set(b.coexisting)
            for element in one.elements:
                # of several highest vertices the choice follows the alphabet,
                # the highest value itself does not
                high = a.rich(element)[element]
                assert b.rich(rename[element])[rename[element]] == pytest.approx(high)
    # the same elements in another order of the entries: the same vertex
    again = phase_stability(entries_of({name: table[name] for name in names}))
    for name, stable in zip(one.names, one.stable):
        assert one.decomposition(name) == pytest.approx(again.decomposition(name))
        if stable:
            a, b = one.stability_region(name), again.stability_region(name)
            np.testing.assert_array_equal(a.relative, b.relative)
            assert a.coexisting == b.coexisting
            for element in one.elements:
                assert a.rich(element) == b.rich(element)


def test_the_limit_of_absent_elements():
    result = phase_stability(
        entries_of(
            {
                "Al": ({"Al": 1}, 0.0),
                "Cu": ({"Cu": 1}, 0.0),
                "CuAl": ({"Al": 1, "Cu": 1}, -2.0),
            }
        )
    )
    # Cu has an upper limit of -4 eV where Al is rich in CuAl, and none below
    region = result.stability_region("Al", lowest=-20)
    np.testing.assert_allclose(region.relative, [[0, -20], [0, -4]])
    with pytest.raises(InvalidParameter, match="above the region"):
        result.stability_region("Al", lowest=-1)
    for lowest in (0.0, 1.0, np.nan):
        with pytest.raises(InvalidParameter, match="lowest"):
            result.stability_region("Al", lowest=lowest)


@pytest.mark.parametrize(("seed", "levels"), [(3, None), (4, [-0.5, -0.3, 0.0])])
def test_against_pymatgen(seed, levels):
    pytest.importorskip("pymatgen.core")
    from pymatgen.analysis.chempot_diagram import ChemicalPotentialDiagram
    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    from pymatgen.core import Composition

    table = random_table(seed, 3, 25, levels)
    entries = entries_of(table, {"Al": -3.0, "Cu": -4.0, "Ni": -5.0})
    result = phase_stability(entries)
    theirs = {
        name: PDEntry(Composition(counts), energy, name=name)
        for name, (counts, energy) in entries.items()
    }
    diagram = PhaseDiagram(list(theirs.values()))
    for i, name in enumerate(result.names):
        above = diagram.get_decomp_and_e_above_hull(theirs[name], check_stable=False)[1]
        assert result.above_hull[i] == pytest.approx(above, abs=1e-8)
        separation = diagram.get_phase_separation_energy(theirs[name])
        assert result.without_composition[i] == pytest.approx(separation, abs=1e-6)
    chempot = ChemicalPotentialDiagram(list(theirs.values()), default_min_limit=-10)
    columns = [[str(e) for e in chempot.elements].index(e) for e in result.elements]
    domains = {
        tuple(Composition(formula).get_atomic_fraction(e) for e in result.elements): v
        for formula, v in chempot.domains.items()
    }
    compared = 0
    for i in lowest_of_each_composition(result):
        # pymatgen leaves out compounds of formation energy 0
        element = (result.fractions[i] == 1).any()
        if not result.stable[i] or not (element or result.formation_energy[i] < -1e-8):
            continue
        key = min(
            domains, key=lambda k: np.abs(np.array(k) - result.fractions[i]).max()
        )
        corners = result.stability_region(result.names[i]).relative
        # nor a domain to a phase within a facet of the hull, whose region is no
        # larger than a line
        if np.abs(np.array(key) - result.fractions[i]).max() > 1e-6:
            assert np.linalg.matrix_rank(corners - corners[0], tol=1e-6) < 2
            continue
        same_points(corners, distinct(domains[key][:, columns], 3), 1e-6)
        compared += 1
    assert compared >= 3


def test_errors():
    good = {"Al": ({"Al": 1}, 0.0)}
    for entries, message in (
        ({}, "needs entries"),
        ({"a": 1.0}, "a System or a pair"),
        ({"a": ("Al", 0.0)}, "mapping"),
        ({"a": ({}, 0.0)}, "no atoms"),
        ({"a": ({"Al": 0}, 0.0)}, "no atoms"),
        ({"a": ({"Al": -1}, 0.0)}, "none negative"),
        ({"a": ({"Al": np.inf}, 0.0)}, "finite"),
        ({"a": ({"Xx": 1}, 0.0)}, "Xx"),
        ({"a": ({"Al": 1}, np.nan)}, "finite"),
        ({"a": ({"Al": 1}, "low")}, "numbers"),
        ({"a": ({"Al": None}, 0.0)}, "numbers"),
        (good | {"b": ({"Al": 1, "Cu": 1}, -1)}, "no entry of pure Cu"),
    ):
        with pytest.raises(InvalidParameter, match=message):
            phase_stability(entries)
    atom = np.zeros((1, 3))
    for system in (System(atom, elements="Al"), System(atom, info={"energy": 1.0})):
        with pytest.raises(MissingProperty, match="energy"):
            phase_stability({"a": system})
    result = phase_stability(good | {"high": ({"Al": 2}, 1.0)})
    with pytest.raises(InvalidParameter, match="no entry 'x'"):
        result.decomposition("x")
    with pytest.raises(InvalidParameter, match="no entry 'x'"):
        result.stability_region("x")
    with pytest.raises(InvalidParameter, match="above the hull"):
        result.stability_region("high")
    with pytest.raises(InvalidParameter, match="no entry contains Cu"):
        result.hull_energy({"Cu": 1})
    with pytest.raises(InvalidParameter, match="element must be one of Al"):
        result.stability_region("Al").rich("Cu")


def test_the_plots():
    import matplotlib.pyplot as plt

    from mdapy.visualization import plot

    binary = phase_stability(entries_of(BINARY))
    ax = plot.convex_hull(binary)
    assert sorted(t.get_text() for t in ax.texts) == ["Al", "AlCu", "Cu"]
    np.testing.assert_allclose(ax.lines[0].get_xydata(), [[0, 0], [0.5, -0.3], [1, 0]])
    assert len(plot.convex_hull(binary, labels=False, above=0.01).collections) == 0

    # four compounds on one facet, one of them in its middle, and a polymorph
    table = {
        "Al": ({"Al": 1}, 0.0),
        "Cu": ({"Cu": 1}, 0.0),
        "Zr": ({"Zr": 1}, 0.0),
        "AlCu": ({"Al": 1, "Cu": 1}, -0.3),
        "CuZr": ({"Cu": 1, "Zr": 1}, -0.3),
        "high": ({"Al": 1, "Zr": 1}, 0.5),
        "AlCuZr": ({"Al": 1, "Cu": 2, "Zr": 1}, -0.3),
    }
    result = phase_stability(entries_of(table))
    figure, ax = plt.subplots()
    assert plot.convex_hull(result, ax=ax) is ax
    assert "AlCuZr" in [t.get_text() for t in ax.texts]
    assert len(ax.collections) == 1

    region = result.stability_region("AlCu")
    ax = plot.stability_region(region)
    assert "AlCu" in [t.get_text() for t in ax.texts]
    assert ax.get_xlabel().endswith("(Cu) (eV)")
    ax = plot.stability_region(result.stability_region("Al"), axes=("Cu", "Zr"))
    assert "--" in [line.get_linestyle() for line in ax.lines]
    plot.stability_region(result.stability_region("AlCuZr"))

    with pytest.raises(InvalidParameter, match="must be one of the axes"):
        plot.stability_region(region, axes=("Al", "Cu"))
    for axes in (("Al",), ("Al", "Al"), ("Al", "Ni")):
        with pytest.raises(InvalidParameter, match="axes are two of"):
            plot.stability_region(region, axes=axes)
    with pytest.raises(InvalidParameter, match="chemical_potentials"):
        plot.stability_region(binary.stability_region("Al"))
    four = phase_stability(entries_of({e: ({e: 1}, 0.0) for e in SYMBOLS}))
    with pytest.raises(InvalidParameter, match="table"):
        plot.convex_hull(four)
    plt.close("all")
