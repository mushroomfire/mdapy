# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The walk of a vacancy against what is known without it: the energies of pairs
summed in space, the exact solution of the Markov chain of one atom and the vacancy,
correlation factors of the literature, Metropolis sampling."""

import io
import itertools
import math
from fractions import Fraction

import numpy as np
import polars as pl
import pytest

import mdapy.simulation.monte_carlo._vacancy_model as vacancy_model
from mdapy import Box, System
from mdapy.build import add_vacancies, build_crystal, random_alloy
from mdapy.calculators import EAM
from mdapy.core.threads import CancelToken
from mdapy.errors import (
    CalculationFailed,
    Cancelled,
    InvalidParameter,
    MissingProperty,
)
from mdapy.simulation.monte_carlo import (
    VacancyJumpModel,
    VacancyMonteCarloResult,
    fit_vacancy_jumps,
    vacancy_monte_carlo,
)
from mdapy.simulation.monte_carlo._lattice_sites import (
    Sites,
    sites_of,
    surroundings,
    triangular,
)
from mdapy.units import BOLTZMANN

A, C = 4.0, 6.8
RADII = {
    "fcc": np.sqrt([0.5, 1.0, 1.5, 2.0, 2.5]),
    "bcc": np.sqrt([0.75, 1.0, 2.0, 2.75, 3.0]),
    # at this c / a every kind of neighbor has a distance of its own
    "hcp": np.sqrt(
        [1, 1 / 3 + 1.7**2 / 4, 4 / 3 + 1.7**2 / 4, 1.7**2, 3, 7 / 3 + 1.7**2 / 4]
    ),
}
REPEAT = {"fcc": 4, "bcc": 5, "hcp": (6, 6, 4)}
JUMPS = {"fcc": 12, "bcc": 8, "hcp": 12}


def some_model(lattice="fcc", shells=3, saddles=True, seed=0, size=0.03, step=0.1):
    names = ("Cu", "Ni", "Au")
    rng = np.random.default_rng(seed)
    pairs = {
        (a, b): rng.normal(0, size, shells)
        for a, b in itertools.combinations_with_replacement(names, 2)
    }
    vacancy = {a: rng.normal(0, size, shells) for a in names}
    top = {a: 0.8 + step * k for k, a in enumerate(names)}
    return VacancyJumpModel(
        lattice,
        names,
        pairs=pairs,
        vacancy_pairs=vacancy,
        prefactors={a: 5.0 + k for k, a in enumerate(names)},
        **({"saddles": top} if saddles else {"barriers": top}),
    )


def flat_model(lattice="fcc", names=("Cu", "Ni"), **options):
    """Without energies of pairs."""
    zero = [0.0]
    return VacancyJumpModel(
        lattice,
        names,
        pairs={p: zero for p in itertools.combinations_with_replacement(names, 2)},
        vacancy_pairs={a: zero for a in names},
        barriers=options.pop("barriers", {a: 0.6 for a in names}),
        **options,
    )


def alloy(lattice="fcc", shares=None, repeat=None, seed=1, vacancy=7):
    n = repeat or REPEAT[lattice]
    crystal = build_crystal(
        lattice,
        A,
        c=C if lattice == "hcp" else None,
        elements="Cu",
        repeat=n if isinstance(n, tuple) else (n, n, n),
    )
    shares = shares or {"Cu": 0.5, "Ni": 0.3, "Au": 0.2}
    return add_vacancies(random_alloy(crystal, shares, seed=seed), atoms=[vacancy])


def site_of_vacancy(system, lattice):
    """Where the vacancy is, from the atoms alone."""
    sites = sites_of(system, lattice)
    return sites.positions(sites.place(sites.vacancy())[None])[0]


def summed(model, system, lattice):
    """The energy of all pairs and that of the vacancy, by distances in space."""
    hole = site_of_vacancy(system, lattice)
    places = np.vstack([system["positions"], hole])
    names = [*np.asarray(system["element"]).astype(str), "V"]
    table = dict(model.pairs)
    table |= {(b, a): v for (a, b), v in table.items()}
    table |= {("V", a): v for a, v in model.vacancy_pairs.items()}
    table |= {(a, "V"): v for a, v in model.vacancy_pairs.items()}
    energy = 0.0
    for i in range(len(names)):
        r = np.linalg.norm(
            system.box.minimum_image(places[i + 1 :] - places[i]), axis=1
        )
        for s, radius in enumerate(RADII[lattice][: model.shells] * A):
            for j in np.flatnonzero(np.abs(r - radius) < 0.01):
                energy += table[names[i], names[i + 1 + j]][s]
    return energy


def bonds_cut(model, system, lattice, atom):
    """Minus the pairs of an atom and of the vacancy, their own counted once."""
    hole = site_of_vacancy(system, lattice)
    names = np.asarray(system["element"]).astype(str)
    table = dict(model.pairs)
    table |= {(b, a): v for (a, b), v in table.items()}
    energy = 0.0
    for place, of in ((system["positions"][atom], "atom"), (hole, "vacancy")):
        r = np.linalg.norm(
            system.box.minimum_image(system["positions"] - place), axis=1
        )
        for s, radius in enumerate(RADII[lattice][: model.shells] * A):
            for j in np.flatnonzero(np.abs(r - radius) < 0.01):
                if of == "atom":
                    energy -= table[names[atom], names[j]][s]
                else:
                    energy -= model.vacancy_pairs[names[j]][s]
    return energy


def jumped(system, lattice, atom):
    positions = system["positions"].copy()
    positions[atom] = site_of_vacancy(system, lattice)
    return system.with_columns(positions=positions)


def turned(system):
    """In another box of the same crystal, turned and moved, its atoms mixed."""
    rng = np.random.default_rng(5)
    q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    m = np.asarray(system.box.matrix)
    oblique = np.array([m[0] + m[1], m[1], m[2] - m[0]])
    order = rng.permutation(len(system))
    moved = system["positions"] @ q + [0.3, 9.0, -4.0]
    return system.with_columns(positions=moved).with_box(Box(oblique @ q)).gather(order)


@pytest.mark.parametrize(
    ("lattice", "numbers"),
    [
        ("fcc", [12, 6, 24, 12, 24]),
        ("bcc", [8, 6, 12, 24, 8]),
        ("hcp", [6, 6, 6, 2, 6, 12]),
    ],
)
def test_sites_near_a_jump(lattice, numbers):
    jumps = JUMPS[lattice]
    for shells in range(1 + (lattice == "hcp"), len(numbers) + 1):
        near = surroundings(lattice, shells)
        assert near.jumps == jumps
        assert len(near.offsets) < 256
        assert np.bincount(near.shells)[1:].tolist() == numbers[:shells]
        if lattice == "hcp":  # seen from the other end everything is inverted
            check_hcp_orbits(near)
            continue
        # the surroundings are the same seen from the other end of the jump
        for d in range(jumps):
            own = [*map(tuple, near.offsets - near.offsets[d])]
            back = [*map(tuple, near.offsets)]
            e = back.index(tuple(-near.offsets[d]))
            for s, x in enumerate(own):
                if s != d and x in back:
                    t = back.index(x)
                    assert near.orbits[d, s] == near.orbits[e, t]
                    assert near.shells[s] == near.others[e, t]
                elif s != d:
                    assert near.orbits[d, s] == -1


@pytest.mark.parametrize("lattice", ["fcc", "bcc", "hcp"])
def test_sites_reach_all_that_depend_on_them(lattice):
    """The walk forgets the kept rates of the sites near one that changed: these must
    be all the sites near whose jumps it lies, found here from distances alone."""
    sites = box_of(lattice, 12)
    every = np.array([sites.place(k) for k in range(sites.count)])
    where = sites.positions(every)
    size = sites.box @ sites.cell

    def lengths(x):
        f = x @ np.linalg.inv(size)
        return np.linalg.norm((f - np.rint(f)) @ size, axis=1)

    close = RADII[lattice] * A
    for shells in range(1 + (lattice == "hcp"), len(close) + 1):
        near = surroundings(lattice, shells)
        for changed in (0, 1):  # in hcp one in each kind of layer
            r = lengths(where - where[changed])
            # a site depends on those in its shells and in those of its neighbors
            inside = (np.abs(r[:, None] - close[:shells]) < 0.01).any(1)
            depends = set(np.flatnonzero(inside))
            for k in np.flatnonzero(inside):
                beside = lengths(where - where[k])
                first = close[:2] if lattice == "hcp" else close[:1]
                depends |= set(
                    np.flatnonzero((np.abs(beside[:, None] - first) < 0.01).any(1))
                )
            found = sites.index(near.places(every[changed], sites.alternate))
            assert depends - {changed} <= set(found)


def check_hcp_orbits(near):
    assert near.kinds.tolist() == [0] * 6 + [1] * 6
    for d in range(12):
        end = near.places(np.zeros(3, int), True)[d]
        here = [*map(tuple, near.places(np.zeros(3, int), True))]
        there = [*map(tuple, near.places(end, True))]
        e = there.index((0, 0, 0))
        assert near.kinds[e] == near.kinds[d]
        for s, x in enumerate(here):
            if s != d and x in there:
                t = there.index(x)
                assert near.orbits[d, s] == near.orbits[e, t]
                assert near.shells[s] == near.others[e, t]
                assert near.shells[t] == near.others[d, s]
            elif s != d:
                assert near.orbits[d, s] == -1


def test_triangular_box():
    rng = np.random.default_rng(0)
    for _ in range(50):
        box = rng.integers(-6, 7, (3, 3))
        volume = round(abs(np.linalg.det(box)))
        if volume == 0:
            continue
        h = triangular(box)
        assert np.array_equal(h, np.triu(h))
        assert (np.diag(h) > 0).all()
        assert np.prod(np.diag(h)) == volume
        inside = box @ np.linalg.inv(h)
        np.testing.assert_allclose(inside, np.rint(inside), atol=1e-9)


@pytest.mark.parametrize("lattice", ["fcc", "bcc", "hcp"])
@pytest.mark.parametrize("saddles", [True, False])
@pytest.mark.parametrize("turn", [False, True])
def test_barriers_against_sums_in_space(lattice, saddles, turn):
    size = {"shells": 6, "size": 0.02} if lattice == "hcp" else {}
    model = some_model(lattice, saddles=saddles, **size)
    system = alloy(lattice)
    if turn:
        system = turned(system)
    table = model.barrier(system)
    assert len(table) == JUMPS[lattice]
    before = summed(model, system, lattice)
    top = {"Cu": 0.8, "Ni": 0.9, "Au": 1.0}
    for row in table.gather([0, 1, 2, 7]).iter_rows(named=True):
        after = jumped(system, lattice, row["atom"])
        change = summed(model, after, lattice) - before
        assert row["barrier"] - row["reverse"] == pytest.approx(change, abs=1e-12)
        if saddles:
            expected = top[row["element"]] + bonds_cut(
                model, system, lattice, row["atom"]
            )
        else:
            expected = top[row["element"]] + 0.5 * change
        assert row["barrier"] == pytest.approx(expected, abs=1e-12)
        back = model.barrier(after).filter(pl.col("atom") == row["atom"])
        assert back["barrier"][0] == pytest.approx(row["reverse"], abs=1e-12)
        assert back["reverse"][0] == pytest.approx(row["barrier"], abs=1e-12)


def walk_of(model, system, temperature, **options):
    sites, occupants, vacancy = model._placed(system)
    host = options.pop("host", 0)
    return model._walk(
        sites, occupants, vacancy, temperature=temperature, host=host, **options
    )


def box_of(lattice, n):
    """Sites of n^3 cells."""
    if lattice == "hcp":
        cell = np.array([[A, 0, 0], [-0.5 * A, 0.75**0.5 * A, 0], [0, 0, 0.5 * C]])
        return Sites(cell, np.diag([n, n, 2 * n]), None, np.zeros(3), True)
    cell = A * 0.5 * np.array(vacancy_model._CELLS[lattice][0], dtype=float)
    return Sites(cell, np.diag([n, n, n]), None, np.zeros(3))


class Chain:
    """One atom of the second element of a model and the vacancy in the first
    element, in a box of n^3 cells: the Markov chain of their separation, solved."""

    def __init__(self, model, temperature, n):
        near = surroundings(model.lattice, model.shells)
        sites = box_of(model.lattice, n)
        size, two = sites.count, 1 + sites.alternate
        nu = np.array([np.broadcast_to(v, two) for v in model.prefactors.values()])
        nu = 1e12 * nu[:, near.kinds]
        rates = np.zeros((two * size, two * size))
        drift, square = np.zeros((two * size, 3)), np.zeros((two * size, 3))
        every = np.array([sites.place(k) for k in range(size)])
        shell = np.zeros((two, size), dtype=int)
        real = np.ones(two * size, dtype=bool)
        for state in range(two * size):  # the vacancy at the origin, or above it
            layer, i = divmod(state, size)
            hole = np.array([0, 0, layer])
            places = near.places(hole, sites.alternate)
            around = sites.index(places)
            shell[layer, around] = near.shells
            if i == layer:
                real[state] = False
                continue
            occupants = np.zeros(size, dtype=np.uint8)
            occupants[i] = 1
            walk = model._walk(sites, occupants, layer, temperature=temperature, host=0)
            forward, _ = walk.barriers()
            for d in range(near.jumps):
                element = int(around[d] == i)
                k = nu[element, d] * math.exp(-forward[d] / (BOLTZMANN * temperature))
                to = places[d]
                above = to[2] % 2 if sites.alternate else 0
                atom = hole if element else every[i]
                j = above * size + sites.index((atom - to + [0, 0, above])[None])[0]
                if element:
                    x = sites.positions(hole[None])[0] - sites.positions(to[None])[0]
                    drift[state] += k * x
                    square[state] += k * x**2
                rates[state, j] += k
        k, v, square = rates[real][:, real], drift[real], square[real]
        self.total = k.sum(1)
        m = k - np.diag(self.total)
        a = m.T.copy()
        a[0] = 1.0
        self.share = np.linalg.solve(a, np.eye(len(a))[0])
        flux = self.share[:, None] * k
        self.violation = np.abs(flux - flux.T).max() / flux.max()
        g = m.copy()
        g[0] = self.share
        r = -v
        r[0] = 0.0
        each = 2 * (self.share[:, None] * v * np.linalg.solve(g, r)).sum(0)
        self.along = 1 - each / (self.share @ square)  # x, y and z
        self.each = (self.share @ square - each) / 2  # Å²/s, along each
        correlation, direct = each.sum(), (self.share @ square).sum()
        self.correlation = 1 - correlation / direct
        self.diffusion = (direct - correlation) / 6  # Å²/s, with the vacancy there
        self.solute_jumps = direct / (near_distance(model.lattice) ** 2)  # 1/s
        # the vacancy with the atom in none of its shells
        self.alone = shell.ravel()[real] == 0
        self.matrix_share = self.share[self.alone].sum()


def near_distance(lattice):
    return RADII[lattice][0] * A


def binding_model(**changes):
    """A solute that the vacancy likes, and that jumps fast next to it."""
    pairs = {("Cu", "Cu"): [0, 0], ("Cu", "Ni"): [0.03, 0.01], ("Ni", "Ni"): [0, 0]}
    return VacancyJumpModel(
        "fcc",
        ["Cu", "Ni"],
        pairs=changes.pop("pairs", pairs),
        vacancy_pairs=changes.pop("vacancy_pairs", {"Cu": [0, 0], "Ni": [-0.05, 0.02]}),
        barriers=changes.pop("barriers", {"Cu": 0.65, "Ni": 0.55}),
        prefactors={"Cu": 10.0, "Ni": 7.0},
    )


def test_detailed_balance_of_the_exact_chain():
    chain = Chain(binding_model(), 600.0, 6)
    assert chain.violation < 1e-12
    assert chain.share.sum() == pytest.approx(1.0)


@pytest.mark.parametrize(("lattice", "factor"), [("fcc", 0.78146), ("bcc", 0.72719)])
def test_correlation_of_an_atom_among_its_own(lattice, factor):
    """The tracer correlation factors of the infinite crystals, from the chain and
    from the displacements of all atoms."""
    chain = Chain(flat_model(lattice), 700.0, 8)
    assert chain.correlation == pytest.approx(factor, abs=3e-3)
    n = {"fcc": 7, "bcc": 9}[lattice]
    system = alloy(lattice, {"Cu": 1.0}, repeat=n)
    jumps, found = 40_000, []
    for seed in range(30):
        walk = walk_of(flat_model(lattice), system, 700.0, seed=seed)
        walk.run(jumps)
        cell = sites_of(system, lattice).cell
        moved = walk.displacements.reshape(-1, 3) @ cell
        moved[walk.origins[walk.vacancy]] = 0.0
        found.append((moved**2).sum() / (jumps * near_distance(lattice) ** 2))
    error = np.std(found, ddof=1) / len(found) ** 0.5
    assert error < 0.02
    assert abs(np.mean(found) - factor) < 4 * error


def test_correlation_in_hcp():
    """Along a and along c, with equal rates against the values of Trinkle (2017),
    arXiv 1608.01252, which do not depend on c / a, and with rare jumps in the plane
    against the limits quoted there; then the walk, for rates that differ."""
    zero = {("Mg", "Mg"): [0, 0], ("Mg", "Al"): [0, 0], ("Al", "Al"): [0, 0]}

    def model(plane):
        return VacancyJumpModel(
            "hcp",
            ["Mg", "Al"],
            pairs=zero,
            vacancy_pairs={"Mg": [0, 0], "Al": [0, 0]},
            barriers={"Mg": (plane, 0.5), "Al": (plane, 0.5)},
        )

    for plane, expected in ((0.5, (0.781205, 0.781451)), (1.5, (0.644545, 0.653109))):
        small, large = (Chain(model(plane), 600.0, n).along for n in (5, 7))
        assert large[0] == pytest.approx(large[1])
        limit = large + (large - small) * 5**3 / (7**3 - 5**3)
        np.testing.assert_allclose(limit[[0, 2]], expected, atol=5e-4)
    barriers = model(0.53)
    chain = Chain(barriers, 600.0, 6)
    system = alloy("hcp", {"Cu": 1.0}, repeat=(6, 6, 6))
    system = system.with_columns(element=["Mg"] * len(system))
    jumps, found = 40_000, []
    for seed in range(30):
        walk = walk_of(barriers, system, 600.0, seed=seed)
        walk.run(jumps)
        sites = sites_of(system, "hcp")
        steps = walk.displacements.reshape(-1, 3)[sites.index(sites.places)]
        moved = sites.positions(sites.places + steps) - sites.positions(sites.places)
        found.append((moved**2).mean(0) / walk.time)
    found = np.array(found) * len(system) / 2  # one atom beside the vacancy
    found = np.stack([found[:, :2].mean(1), found[:, 2]], 1)
    expected = np.array([chain.each[:2].mean(), chain.each[2]]) * len(system)
    error = found.std(0, ddof=1) / len(found) ** 0.5
    assert (error < 0.03 * expected).all()
    assert (np.abs(found.mean(0) - expected) < 4 * error).all()


def test_five_frequencies():
    """A solute that changes only the jumps next to it, against the closed form of
    Manning for the correlation factor of the five-frequency model."""
    temperature = 600.0
    model = VacancyJumpModel(
        "fcc",
        ["Cu", "Ni"],
        pairs={("Cu", "Cu"): [0.0], ("Cu", "Ni"): [0.02], ("Ni", "Ni"): [0.0]},
        vacancy_pairs={"Cu": [0.0], "Ni": [-0.03]},
        barriers={"Cu": 0.65, "Ni": 0.55},
    )
    # the walks around the periodic box fall as its volume grows
    small, large = (Chain(model, temperature, n).correlation for n in (8, 12))
    correlation = large + (large - small) * 8**3 / (12**3 - 8**3)

    def rate(solute, atom):
        """Of the atom at a place, in lattice parameters from the vacancy."""
        crystal = build_crystal("fcc", A, elements="Cu", repeat=(4, 4, 4))
        origin = crystal["positions"][0]
        where = crystal.box.minimum_image(crystal["positions"] - origin) / A
        names = np.full(len(crystal), "Cu", dtype=object)
        names[np.argmin(np.linalg.norm(where - solute, axis=1))] = "Ni"
        table = model.barrier(
            add_vacancies(crystal.with_columns(element=list(names)), atoms=[0])
        )
        k = np.argmin(np.linalg.norm(where - atom, axis=1)) - 1
        barrier = table.filter(pl.col("atom") == k)["barrier"][0]
        return math.exp(-barrier / (BOLTZMANN * temperature))

    near = (0, 0.5, 0.5)
    w0 = rate((2, 0, 0), near)
    w1, w2 = rate(near, (0.5, 0, 0.5)), rate(near, near)
    w3, w4 = rate(near, (0, -0.5, -0.5)), rate((1, 0, 0), (0.5, 0.5, 0))
    x = w4 / w0
    f = 7 - (10 * x**4 + 180.5 * x**3 + 927 * x**2 + 1341 * x) / (
        2 * x**4 + 40.2 * x**3 + 254 * x**2 + 597 * x + 436
    )
    expected = (2 * w1 + f * w3) / (2 * w1 + 2 * w2 + f * w3)
    assert expected < 0.3
    assert correlation == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("basins", [False, True])
def test_walk_against_the_exact_chain(basins):
    """Times, jumps, the part next to the matrix and the diffusion of one solute, with
    basins of one that changes places with the vacancy again and again."""
    temperature, n = 600.0, 6
    model = binding_model(**({"barriers": {"Cu": 0.65, "Ni": 0.4}} if basins else {}))
    chain = Chain(model, temperature, n)
    sites = box_of("fcc", n)
    cell = sites.cell
    occupants = np.zeros(n**3, dtype=np.uint8)
    occupants[40] = 1
    found = []
    for seed in range(16):
        walk = model._walk(
            sites,
            occupants,
            0,
            temperature=temperature,
            host=0,
            seed=seed,
            basins=basins,
        )
        last, square = np.zeros(3), 0.0
        for _ in range(100):
            walk.run(3000)
            place = walk.displacements.reshape(-1, 3)[40] @ cell
            square += ((place - last) ** 2).sum()
            last = place
        found.append(
            (
                walk.time / walk.jumps.sum(),
                walk.jumps[1] / walk.time,
                walk.matrix_time / walk.time,
                walk.time_per_site / walk.time,
                square / 6 / walk.time,
            )
        )
        assert walk.matrix_sites == chain.alone.sum()
        assert (walk.jumps.sum() > 400_000) == basins
    found = np.array(found)
    expected = np.array(
        [
            1 / (chain.share @ chain.total),
            chain.solute_jumps,
            chain.matrix_share,
            chain.matrix_share / chain.alone.sum(),
            chain.diffusion,
        ]
    )
    error = found.std(0, ddof=1) / len(found) ** 0.5
    assert (error < [5e-3 * expected[0], *(0.05 * expected[1:])]).all()
    assert (np.abs(found.mean(0) - expected) < 4 * error).all()


def test_time_does_not_depend_on_the_box():
    """How often one solute jumps in the time that follows from the vacancies of the
    matrix, in boxes where the vacancy is next to it for very different parts."""
    small, large = (Chain(binding_model(), 600.0, n) for n in (5, 8))
    assert large.matrix_share - small.matrix_share > 0.2
    rates = [c.solute_jumps * c.alone.sum() / c.matrix_share for c in (small, large)]
    assert rates[0] == pytest.approx(rates[1], rel=1e-9)


def test_averages_against_metropolis():
    """A ternary: the energy in the time of the walk against exchanges of any two
    sites with the same energies, its loops of pairs of three elements included."""
    model = some_model(shells=2, seed=3, size=0.02, step=0.0)
    temperature = 1200.0  # above the temperature of its order
    beta = 1 / (BOLTZMANN * temperature)
    system = alloy(shares={"Cu": 0.4, "Ni": 0.35, "Au": 0.25})
    sites, occupants, vacancy = model._placed(system)
    near = surroundings("fcc", 2)
    x = np.array([sites.place(k) for k in range(sites.count)])
    close = near.shells > 0
    around = np.stack([sites.index(x + o) for o in near.offsets[close]], 1)
    shell = near.shells[close] - 1
    pairs, bound = (
        v.reshape(2, *(3,) * (2 - k)) for k, v in enumerate(model._energies())
    )
    table = np.zeros((2, 4, 4))
    table[:, :3, :3] = pairs
    table[:, 3, :3] = table[:, :3, 3] = bound
    rng = np.random.default_rng(1)
    o = occupants.astype(int)
    o[vacancy] = 3
    energies = []
    draws = rng.integers(sites.count, size=(60_000, 2))
    chances = rng.random(len(draws))
    for k, (i, j) in enumerate(draws):
        if o[i] != o[j]:
            before = (
                table[shell, o[i], o[around[i]]].sum()
                + table[shell, o[j], o[around[j]]].sum()
            )
            o[i], o[j] = o[j], o[i]
            after = (
                table[shell, o[i], o[around[i]]].sum()
                + table[shell, o[j], o[around[j]]].sum()
            )
            if chances[k] >= math.exp(min(0.0, -beta * (after - before))):
                o[i], o[j] = o[j], o[i]
        if k >= 10_000 and k % 50 == 0:
            each = table[shell, o[:, None], o[around]].sum()
            energies.append(0.5 * each)
    blocks = np.array(energies).reshape(10, -1).mean(1)
    walk = walk_of(model, system, temperature, seed=2)
    walk.run(1_000_000)
    nu = 1e12 * np.array(list(model.prefactors.values()))
    found = []
    for _ in range(10):
        weights, values = [], []
        for _ in range(300):
            walk.run(2000)
            weights.append(1 / rate_sum(walk, model, nu, beta))
            values.append(walk.energy(*model._energies()))
        found.append(np.average(values, weights=weights))
    error = math.hypot(np.std(found, ddof=1), np.std(blocks, ddof=1)) / 10**0.5
    assert error < 0.05 * abs(np.mean(found))
    assert abs(np.mean(found) - blocks.mean()) < 4 * error


def rate_sum(walk, model, nu, beta):
    """From the jumps of a copy: the sum of the rates of the state now."""
    forward, _ = walk.barriers()
    return (nu[walk.neighbors] * np.exp(-beta * forward)).sum()


@pytest.mark.parametrize(
    ("lattice", "shells"), [("fcc", 3), ("bcc", 3), *(("hcp", s) for s in range(2, 7))]
)
def test_kept_rates_change_nothing(lattice, shells):
    """Bit by bit, in a dilute alloy, where they are kept, and in one where the walk
    stops keeping them."""
    for shares, jumps in (({"Cu": 0.98, "Ni": 0.02}, 200_000), (None, 200_000)):
        system = alloy(lattice, shares=shares, repeat=8)
        model = some_model(lattice, shells=shells)
        walks = [
            walk_of(model, system, 900.0, seed=4, keep=keep) for keep in (True, False)
        ]
        for walk in walks:
            walk.run(jumps)
        kept, plain = walks
        assert plain.computed == jumps + 1
        assert kept.computed < jumps
        for name in ("time", "matrix_time", "time_per_site", "raised", "vacancy"):
            assert getattr(kept, name) == getattr(plain, name)
        for name in ("jumps", "origins", "displacements"):
            np.testing.assert_array_equal(getattr(kept, name), getattr(plain, name))


def solved_tree(parents, jumps, backs, rates):
    """The mean time in each state before the set is left, from each: in fractions."""
    n = len(parents)
    m = [
        [Fraction(0)] * n + [Fraction(int(i == j)) for j in range(n)] for i in range(n)
    ]
    for i, row in enumerate(rates):
        m[i][i] = sum(map(Fraction, row))
        if i:
            m[i][parents[i]] -= Fraction(row[backs[i]])
            m[parents[i]][i] -= Fraction(rates[parents[i]][jumps[i]])
    for i in range(n):
        m[i] = [x / m[i][i] for x in m[i]]
        for k in range(n):
            if k != i:
                m[k] = [x - m[k][i] * y for x, y in zip(m[k], m[i])]
    return [row[n:] for row in m]


@pytest.mark.parametrize("decades", [3, 15, 30])
def test_exits_of_a_tree_of_states(decades):
    """Shares, times and numbers of jumps, however far the rates are apart."""
    from mdapy._core import calculators as native

    rng = np.random.default_rng(decades)
    for size in (1, 2, 3, 5, 8):
        parents, jumps, backs = [-1], [-1], [-1]
        free = [[*range(6)]]
        for i in range(1, size):
            parents.append(int(rng.integers(0, i)))
            jumps.append(free[parents[i]].pop(rng.integers(len(free[parents[i]]))))
            backs.append(int(rng.integers(6)))
            free.append([d for d in range(6) if d != backs[i]])
        rates = 10.0 ** rng.uniform(-decades, 0, (size, 6))
        n = solved_tree(parents, jumps, backs, rates.tolist())
        whole = 0.0
        for node, exits in enumerate(free):
            for d in exits:
                share, times, given, down, up = native.leave_tree(
                    parents=np.array(parents, np.int32),
                    jumps=np.array(jumps, np.int32),
                    backs=np.array(backs, np.int32),
                    rates=rates.ravel(),
                    node=node,
                    jump=d,
                )
                whole += share
                near = dict(rel=1e-13, abs=0.0)
                assert share == pytest.approx(
                    float(n[0][node] * Fraction(rates[node, d])), **near
                )
                # the walk that leaves from this node: weighted by the chance of it
                expected = [n[0][i] * n[i][node] / n[0][node] for i in range(size)]
                assert list(times) == pytest.approx([*map(float, n[0])], **near)
                assert list(given) == pytest.approx([*map(float, expected)], **near)
                assert down[0] == up[0] == 0.0
                for i in range(1, size):
                    p = parents[i]
                    k = Fraction(rates[p, jumps[i]]) * n[i][node] / n[0][node]
                    assert down[i] == pytest.approx(float(n[0][p] * k), **near)
                    k = Fraction(rates[i, backs[i]]) * n[p][node] / n[0][node]
                    assert up[i] == pytest.approx(float(n[0][i] * k), **near)
        assert whole == pytest.approx(1.0, rel=1e-12)
    good = dict(
        parents=np.array([-1], np.int32),
        jumps=np.array([-1], np.int32),
        backs=np.array([-1], np.int32),
        rates=np.ones(6),
        node=0,
        jump=0,
    )
    for change in ({"node": 1}, {"jump": 6}, {"rates": np.ones(13)}):
        with pytest.raises(ValueError, match="do not fit together"):
            native.leave_tree(**(good | change))


def trapping_model(lattice="fcc"):
    """Solutes that jump fast and bind the vacancy, which goes back and forth with
    them, and into and out of their neighborhood."""
    names = ("Cu", "Ni", "Au")
    return VacancyJumpModel(
        lattice,
        names,
        pairs={p: [0.0, 0.0] for p in itertools.combinations_with_replacement(names, 2)}
        | {("Ni", "Ni"): [-0.02, 0.0]},
        vacancy_pairs={"Cu": [0.0, 0.0], "Ni": [-0.25, 0.0], "Au": [0.05, 0.01]},
        barriers={"Cu": 0.503, "Ni": 0.204, "Au": 0.451},
        prefactors={"Cu": 10.0, "Ni": 7.0, "Au": 5.0},
    )


class Stay:
    """The set that a walk leaves in one step, made again from the barriers of each
    arrangement and solved as a matrix."""

    def __init__(self, model, sites, occupants, vacancy, temperature):
        self.near = surroundings(model.lattice, model.shells)
        self.sites, self.model, self.temperature = sites, model, temperature
        nu = np.array([np.broadcast_to(v, 2) for v in model.prefactors.values()])
        self.nu = 1e12 * nu[:, self.near.kinds]
        self.nodes, self.parents, self.ways = [], [], []
        start = (np.arange(sites.count), np.zeros((sites.count, 3)))
        self.add(occupants, vacancy, *start, None, None)
        while True:
            self.solve()
            node, d = np.unravel_index(self.shares.argmax(), self.shares.shape)
            if self.shares[node, d] < 0.5 or len(self.nodes) == 8:
                break
            self.add(*self.after(node, d), node, d)

    def add(self, occupants, vacancy, who, moved, parent, way):
        walk = self.model._walk(
            self.sites, occupants, vacancy, temperature=self.temperature, host=0
        )
        forward, backward = walk.barriers()
        rates = self.nu[walk.neighbors, range(self.near.jumps)] * np.exp(
            -forward / (BOLTZMANN * self.temperature)
        )
        hole = self.sites.place(vacancy)
        around = self.sites.index(self.near.places(hole, self.sites.alternate))
        counted = self.near.shells > 0
        self.nodes.append(
            dict(
                occupants=occupants,
                vacancy=vacancy,
                who=who,
                moved=moved,
                rates=rates,
                elements=walk.neighbors,
                raised=np.minimum(forward, backward) < 0.02 + 1e-12,
                matrix=not occupants[around[counted]].any(),
                sites=walk.matrix_sites,
                around=around,
            )
        )
        self.parents.append(parent)
        self.ways.append(way)

    def after(self, node, d):
        """The elements at the sites, the vacancy, which atom is at each site, by the
        site where it began, and how far each went."""
        n = self.nodes[node]
        to = int(n["around"][d])
        occupants, who, moved = (n[k].copy() for k in ("occupants", "who", "moved"))
        for at in (occupants, who):
            at[[n["vacancy"], to]] = at[[to, n["vacancy"]]]
        hole = self.sites.place(n["vacancy"])
        atom = who[n["vacancy"]]
        moved[atom] += hole - self.near.places(hole, self.sites.alternate)[d]
        return occupants, to, who, moved

    def solve(self):
        n = len(self.nodes)
        inner = np.zeros((n, n))  # the rates between the states
        rates = np.array([x["rates"] for x in self.nodes])
        self.shares, self.links = rates.copy(), []
        for i in range(1, n):
            p, d = self.parents[i], self.ways[i]
            back = int(
                np.flatnonzero(self.nodes[i]["around"] == self.nodes[p]["vacancy"])[0]
            )
            inner[p, i], inner[i, p] = rates[p, d], rates[i, back]
            self.shares[p, d] = self.shares[i, back] = 0.0
            self.links += [(p, i, d), (i, p, back)]
        self.inner = inner
        self.times = np.linalg.inv(np.diag(rates.sum(1)) - inner)
        self.shares *= self.times[0][:, None]

    def means(self, node, d):
        """Given the exit: the times in all, at matrix sites and for each of them,
        the jumps of each element and those with a raised barrier."""
        t = self.times[0] * self.times[:, node] / self.times[0, node]
        matrix = np.array([x["matrix"] for x in self.nodes])
        each = np.array([x["sites"] for x in self.nodes])
        made, raised = np.zeros(len(self.model.elements)), 0.0
        links = [(node, d, 1.0)]
        for a, b, way in self.links:
            mean = self.times[0, a] * self.inner[a, b]
            links.append((a, way, mean * self.times[b, node] / self.times[0, node]))
        for a, way, mean in links:
            made[self.nodes[a]["elements"][way]] += mean
            raised += mean * self.nodes[a]["raised"][way]
        return t.sum(), t[matrix].sum(), (t[matrix] / each[matrix]).sum(), made, raised


def step_out(model, walk, sites, occupants, temperature, rng):
    """One step of a walk with basins, compared with the set solved as a matrix: the
    set, the exit, the time over its mean and the shares of the times."""
    stay = Stay(model, sites, occupants[walk.origins], walk.vacancy, temperature)
    went, before = walk.displacements.reshape(-1, 3), walk.origins
    then = [walk.time, walk.matrix_time, walk.time_per_site]
    made, raised = walk.jumps, walk.raised
    walk.run(1)
    # the atoms told apart by the site where each was before the step
    step = (walk.displacements.reshape(-1, 3) - went)[before]
    found = [
        (node, d)
        for node, d in zip(*np.nonzero(stay.shares))
        if (after := stay.after(node, d))[1] == walk.vacancy
        and (before[after[2]] == walk.origins).all()
        and (after[3] == step).all()
    ]
    passed = np.array([walk.time, walk.matrix_time, walk.time_per_site]) - then
    counted = [*passed[1:] / passed[0], *walk.jumps - made, walk.raised - raised]
    alike = []
    for exit in found:
        time, matrix, each, jumps, above = stay.means(*exit)
        expected = [matrix / time, each / time, *jumps, above]
        if np.allclose(counted, expected, rtol=1e-7, atol=1e-7):
            alike.append((exit, passed[0] / time, matrix / time, above))
    assert alike, f"{counted}, not {expected}"
    # around a loop of jumps two exits may move the atoms alike: by their chances
    shares = np.array([stay.shares[exit] for exit, *_ in alike])
    return stay, *alike[rng.choice(len(alike), p=shares / shares.sum())]


@pytest.mark.parametrize("lattice", ["fcc", "bcc", "hcp"])
def test_step_out_of_a_basin_against_a_dense_solution(lattice):
    """Where a walk goes, how long it takes and what it counts, in single steps."""
    count, model = 300, trapping_model(lattice)
    system = alloy(lattice, {"Cu": 0.9, "Ni": 0.06, "Au": 0.04}, 6)
    sites, occupants, vacancy = model._placed(system)
    options = dict(temperature=400.0, host=0, basins=True)
    walk = model._walk(sites, occupants, vacancy, **options)
    rng = np.random.default_rng(0)
    steps = [step_out(model, walk, sites, occupants, 400.0, rng) for _ in range(count)]
    assert sum(len(stay.nodes) > 1 for stay, *_ in steps) > 0.4 * count
    # the sum of the shares up to the exit that was taken is uniform in 0 to 1
    chances = []
    for stay, (node, d), *_ in steps:
        shares, at = stay.shares.ravel(), node * stay.near.jumps + d
        chances.append(shares[:at].sum() + 0.5 * shares[at])
        assert stay.shares.sum() == pytest.approx(1.0, rel=1e-9)
    assert abs(np.mean(chances) - 0.5) < 4 * (12 * count) ** -0.5
    assert abs(np.mean([s[2] for s in steps]) - 1.0) < 4 * count**-0.5


def test_basins_of_sites_in_and_out_of_the_matrix():
    """From many starts, among solutes that pull the vacancy in from the matrix, over
    barriers that are raised in part."""
    model = VacancyJumpModel(
        "fcc",
        ["Cu", "Ni"],
        pairs={p: [0.0] for p in (("Cu", "Cu"), ("Cu", "Ni"), ("Ni", "Ni"))},
        vacancy_pairs={"Cu": [0.0], "Ni": [-0.2]},
        barriers={"Cu": 0.21, "Ni": 0.5},
    )
    mixed = raised = 0
    rng = np.random.default_rng(0)
    for k in range(200):
        system = alloy("fcc", {"Cu": 0.94, "Ni": 0.06}, 4, seed=k, vacancy=k)
        sites, occupants, vacancy = model._placed(system)
        walk = model._walk(
            sites, occupants, vacancy, temperature=500.0, host=0, seed=k, basins=True
        )
        *_, matrix, above = step_out(model, walk, sites, occupants, 500.0, rng)
        mixed += 0 < matrix < 1
        raised += 0 < above
    assert mixed > 15 and raised > 30


@pytest.mark.parametrize("lattice", ["fcc", "hcp"])
def test_basins_change_nothing_where_there_are_none(lattice):
    """Bit by bit at a temperature where no jump has half of the rate."""
    system = alloy(lattice, {"Cu": 0.97, "Ni": 0.03}, 6)
    model = some_model(lattice, size=0.01)
    for keep in (True, False):
        walks = [
            walk_of(model, system, 2000.0, seed=4, keep=keep, basins=b)
            for b in (False, True)
        ]
        for walk in walks:
            walk.run(50_000)
        for name in ("time", "matrix_time", "time_per_site", "computed", "vacancy"):
            assert getattr(walks[0], name) == getattr(walks[1], name)
        for name in ("jumps", "origins", "displacements"):
            np.testing.assert_array_equal(*(getattr(w, name) for w in walks))


@pytest.mark.parametrize("lattice", ["fcc", "bcc", "hcp"])
def test_kept_rates_change_nothing_with_basins(lattice):
    """Also those left behind in the states of the sets: with and without keeping them,
    and in parts of any length."""
    model = trapping_model(lattice)
    system = alloy(lattice, {"Cu": 0.996, "Ni": 0.002, "Au": 0.002}, 7)
    walks = [
        walk_of(model, system, 800.0, seed=2, keep=k, basins=True)
        for k in (True, False, True)
    ]
    for walk in walks[:2]:
        walk.run(20_000)
    for part in (1, 999, 7_000, 12_000):
        walks[2].run(part)
    kept, plain, parts = walks
    assert kept.jumps.sum() > 40_000
    assert kept.computed < 0.9 * plain.computed  # some were kept
    for other in (plain, parts):
        for name in ("time", "matrix_time", "time_per_site", "raised", "vacancy"):
            assert getattr(kept, name) == pytest.approx(getattr(other, name), rel=1e-12)
        for name in ("origins", "displacements"):
            np.testing.assert_array_equal(getattr(kept, name), getattr(other, name))
        np.testing.assert_allclose(kept.jumps, other.jumps, rtol=1e-12)


def test_jumps_up_to_a_time_with_basins():
    """From a random alloy, far from equilibrium: at the same time both walks have made
    as many jumps of each element, the stay under way counted in proportion. At the
    same number of jumps they need not agree, as basins count the expected number."""
    model = trapping_model()
    system = alloy("fcc", {"Cu": 0.9, "Ni": 0.06, "Au": 0.04}, 4)
    found = []
    for basins in (False, True):
        each, steps = [], 0
        for seed in range(150):
            walk = walk_of(
                model, system, 600.0, seed=seed + 1000 * basins, basins=basins
            )
            while walk.time < 1e-8:
                time, jumps = walk.time, walk.jumps
                walk.run(1)
                steps += 1
            part = (1e-8 - time) / (walk.time - time)
            each.append(jumps + part * (walk.jumps - jumps))
        found.append((np.mean(each, 0), np.std(each, 0, ddof=1) / 150**0.5, steps))
    (one, error, many), (two, other, few) = found
    assert few < 0.3 * many
    assert (np.hypot(error, other)[:2] < 0.06 * one[:2]).all()
    assert (np.abs(one - two) < 4 * np.hypot(error, other)).all()


def test_walk_that_finds_nothing_kept_stops_keeping():
    # without energies the vacancy of a concentrated alloy hardly comes back
    system = alloy(shares={"Cu": 0.5, "Ni": 0.5}, repeat=24)
    walk = walk_of(flat_model(barriers={"Cu": 0.9, "Ni": 0.5}), system, 1e4, seed=1)
    other = walk_of(
        flat_model(barriers={"Cu": 0.9, "Ni": 0.5}), system, 1e4, seed=1, keep=False
    )
    for w in (walk, other):
        w.run(400_000)
    assert walk.time == other.time
    assert walk.computed <= other.computed
    assert walk.computed > 300_000  # of 400 000: hardly any rate was kept


def test_same_jumps_wherever_the_crystal_lies():
    """The atoms moved as one and in another order make the same jumps."""
    model = some_model()
    system = alloy(repeat=5)
    order = np.random.default_rng(0).permutation(len(system))
    moved = system.gather(order)
    moved = moved.with_columns(
        positions=moved.box.wrap(moved["positions"] + [1.3, -0.4, 7.0])[0]
    )
    options = dict(temperature=800.0, jumps=20_000, vacancy_concentration=1e-6, seed=3)
    one = vacancy_monte_carlo(system, model, **options)
    two = vacancy_monte_carlo(moved, model, **options)
    assert two.time == one.time
    drop = [c for c in one.records.columns if c != "energy"]
    assert two.records[drop].equals(one.records[drop])
    np.testing.assert_allclose(two.records["energy"], one.records["energy"], atol=1e-9)
    np.testing.assert_allclose(
        two.system["displacements"], one.system["displacements"][order], atol=1e-9
    )


@pytest.mark.parametrize("basins", [False, True])
@pytest.mark.parametrize("lattice", ["bcc", "hcp"])
def test_atoms_go_where_they_moved(lattice, basins):
    model = some_model(lattice, shells=6 if lattice == "hcp" else 3)
    if basins:
        model = trapping_model(lattice)
    system = turned(alloy(lattice, repeat=6))
    rng = np.random.default_rng(0)
    shaken = system.with_columns(
        positions=system["positions"] + rng.uniform(-0.2, 0.2, (len(system), 3)),
        velocities=np.ones((len(system), 3)),
        tag=np.arange(len(system)),
    ).with_info({"energy": 1.0, "kept": 2})
    result = vacancy_monte_carlo(
        shaken,
        model,
        temperature=900.0,
        jumps=30_000,
        vacancy_concentration=1e-5,
        basins=basins,
    )
    out = result.system
    assert "velocities" not in out.table.columns
    assert dict(out.info) == {"kept": 2}
    np.testing.assert_array_equal(out["tag"], shaken["tag"])
    assert (out["element"] == shaken["element"]).all()
    away = out["positions"] - system["positions"] - out["displacements"]
    away = out.box.minimum_image(away)
    # the sites found among the shaken atoms lie a little beside the first ones
    np.testing.assert_allclose(away, np.tile(away[0], (len(away), 1)), atol=1e-9)
    assert np.abs(away[0]).max() < 0.05
    sites = sites_of(out, lattice)
    assert sites.vacancy() >= 0
    assert np.abs(out["displacements"]).max() > 5.0
    row = result.records.row(-1, named=True)
    made = row["jumps_Cu"] + row["jumps_Ni"] + row["jumps_Au"]
    assert made > 35_000 if basins else made == 30_000
    energy = summed(model, out, lattice) - summed(model, system, lattice)
    assert row["energy"] == pytest.approx(energy, abs=1e-8)


@pytest.mark.parametrize(
    "ratio", [1.5 - 1e-9, 1.5, 1.55, 1.8, 1.856, 1.886, 1.95 + 1e-9]
)
def test_hcp_far_from_ideal(ratio):
    """As zinc and cadmium: turned, in an oblique box and shaken."""
    crystal = build_crystal("hcp", 3.0, c=3.0 * ratio, elements="Zn", repeat=(6, 6, 4))
    system = turned(add_vacancies(crystal, atoms=[11]))
    rng = np.random.default_rng(1)
    shaken = system.with_columns(
        positions=system["positions"] + rng.uniform(-0.2, 0.2, (len(system), 3))
    )
    sites = sites_of(shaken, "hcp")
    away = sites.positions(sites.places) - system["positions"]
    assert np.linalg.norm(away, axis=1).max() < 0.1
    near = surroundings("hcp", 2).places(sites.place(sites.vacancy()), True)[:12]
    hole = sites.positions(sites.place(sites.vacancy())[None])
    lengths = np.linalg.norm(sites.positions(near) - hole, axis=1)
    beside = 3.0 * (1 / 3 + ratio**2 / 4) ** 0.5
    np.testing.assert_allclose(lengths, [3.0] * 6 + [beside] * 6, atol=0.05)


def test_what_is_no_hcp():
    def refused(match, system):
        with pytest.raises(InvalidParameter, match=match):
            sites_of(system, "hcp")

    for lattice in ("fcc", "bcc"):
        refused("no atom has the neighbors", alloy(lattice))
        with pytest.raises(InvalidParameter, match=f"whole {lattice} crystal"):
            sites_of(alloy("hcp"), lattice)
    for ratio in (1.4, 2.0):
        crystal = build_crystal(
            "hcp", 3.0, c=3 * ratio, elements="Zn", repeat=(6, 6, 4)
        )
        refused(f"c / a is {ratio:.3f}, beyond 1.5 to 1.95", crystal)
    system = alloy("hcp")
    strain = np.diag([1.2, 1.0, 1.0])
    refused(
        "strained",
        system.with_columns(positions=system["positions"] @ strain).with_box(
            np.asarray(system.box.matrix) @ strain
        ),
    )
    box = np.asarray(system.box.matrix).copy()
    box[2] *= 1.125
    refused("whole number of cells", system.with_box(box))


@pytest.mark.parametrize("basins", [False, True])
def test_run_goes_on(tmp_path, basins):
    model = trapping_model() if basins else some_model()
    system = alloy(shares={"Cu": 0.99, "Ni": 0.005, "Au": 0.005}, repeat=6)
    options = dict(temperature=900.0, vacancy_concentration=1e-6, matrix="Cu", seed=8)
    options["basins"] = basins
    path = tmp_path / "run.restart"
    whole = vacancy_monte_carlo(
        system, model, jumps=40_000, record_every=5_000, save_every=20_000, **options
    )
    first = vacancy_monte_carlo(
        system, model, jumps=20_000, record_every=5_000, restart=path, **options
    )
    for start in (first, VacancyMonteCarloResult.read(path)):
        rest = vacancy_monte_carlo(
            start, model, jumps=20_000, record_every=5_000, **options
        )
        assert rest.jumps == whole.jumps == 40_000
        assert rest.time == pytest.approx(whole.time, rel=1e-12)
        assert rest.raised == pytest.approx(whole.raised, rel=1e-12)
        np.testing.assert_allclose(
            rest.system["displacements"], whole.system["displacements"], atol=1e-9
        )
        tail = whole.records.tail(4)
        assert rest.records["jumps"].to_list() == [20_000, *tail["jumps"]]
        for name in rest.records.columns:
            np.testing.assert_allclose(rest.records[name][1:], tail[name], rtol=1e-9)
    made = sum(whole.records.row(-1)[-3:])
    assert made > 50_000 if basins else made == 40_000
    assert len(whole.states) == 2
    np.testing.assert_allclose(
        whole.states[0]["displacements"], first.system["displacements"]
    )
    np.testing.assert_array_equal(
        whole.states[1]["positions"], whole.system["positions"]
    )
    from mdapy.simulation import _restart

    _restart.write(path, {"something": 1})
    with pytest.raises(InvalidParameter, match="another kind"):
        VacancyMonteCarloResult.read(path)


def test_time_of_the_alloy_and_of_the_matrix():
    model = binding_model()
    system = alloy(shares={"Cu": 0.995, "Ni": 0.005}, repeat=6)
    options = dict(temperature=700.0, jumps=50_000, seed=1)
    half = [
        vacancy_monte_carlo(system, model, vacancy_concentration=c, **options)
        for c in (1e-6, 2e-6)
    ]
    assert half[0].time == pytest.approx(2 * half[1].time, rel=1e-12)
    walk = walk_of(model, system, 700.0, seed=1)
    walk.run(50_000)
    assert half[0].time == pytest.approx(walk.time / (864 * 1e-6), rel=1e-12)
    matrix = vacancy_monte_carlo(
        system,
        model,
        vacancy_concentration=1e-6,
        matrix="Cu",
        record_every=50_000,
        **options,
    )
    assert matrix.time == pytest.approx(walk.time_per_site / 1e-6, rel=1e-12)
    shares = matrix.records["matrix_share"]
    assert math.isnan(shares[0])
    assert shares[1] == pytest.approx(walk.matrix_time / walk.time)


def test_low_barriers_are_raised_from_both_ends():
    """Strong pairs over a low saddle: no barrier below the least, and the change of
    energy stays what the pairs give."""
    model = some_model(saddles=False, seed=1)
    low = VacancyJumpModel(
        "fcc",
        model.elements,
        pairs={k: 5 * v for k, v in model.pairs.items()},
        vacancy_pairs=model.vacancy_pairs,
        barriers={"Cu": 0.1, "Ni": 0.1, "Au": 0.1},
    )
    system = alloy()
    table = low.barrier(system)
    least = np.minimum(table["barrier"], table["reverse"])
    assert least.min() == pytest.approx(0.02, abs=1e-12)
    atom = int(table["atom"][int(least.arg_min())])
    row = table.filter(pl.col("atom") == atom).row(0, named=True)
    after = jumped(system, "fcc", atom)
    change = summed(low, after, "fcc") - summed(low, system, "fcc")
    assert row["barrier"] - row["reverse"] == pytest.approx(change, abs=1e-12)
    back = low.barrier(after).filter(pl.col("atom") == atom)
    assert back["barrier"][0] == pytest.approx(row["reverse"], abs=1e-12)
    result = vacancy_monte_carlo(
        system, low, temperature=900.0, jumps=10_000, vacancy_concentration=1e-6
    )
    assert 0.05 < result.raised < 1.0
    assert (
        vacancy_monte_carlo(
            system, model, temperature=900.0, jumps=100, vacancy_concentration=1e-6
        ).raised
        == 0.0
    )


def test_log_progress_and_cancel(tmp_path):
    system = alloy(shares={"Cu": 0.995, "Ni": 0.005}, repeat=5)
    path, seen = tmp_path / "log", []
    options = dict(temperature=900.0, vacancy_concentration=1e-6)
    result = vacancy_monte_carlo(
        system,
        binding_model(),
        jumps=100_000,
        record_every=30_000,
        matrix="Cu",
        log=path,
        progress=lambda done, total: seen.append((done, total)),
        **options,
    )
    rows = np.loadtxt(path)
    assert rows.shape == (5, 5)
    np.testing.assert_array_equal(rows[:, 0], result.records["jumps"])
    np.testing.assert_allclose(rows[:, 1], result.records["time_s"], rtol=1e-6)
    text = path.read_text()
    assert "500 sites of fcc" in text and "of pure Cu" in text
    assert seen[-1] == (100_000, 100_000)
    assert [*seen] == sorted(seen)
    stream = io.StringIO()
    vacancy_monte_carlo(system, binding_model(), jumps=10, log=stream, **options)
    assert "of the alloy" in stream.getvalue()
    result = vacancy_monte_carlo(
        system,
        trapping_model(),
        jumps=1000,
        record_every=500,
        log=path,
        basins=True,
        **options,
    )
    rows = np.loadtxt(path)
    assert "basins: jumps counts steps" in path.read_text()
    made = result.records.select(pl.sum_horizontal("^jumps_.*$")).to_series()
    np.testing.assert_allclose(rows[:, -2], made, rtol=1e-6)
    np.testing.assert_array_equal(rows[:, 0], [0, 500, 1000])
    token = CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        vacancy_monte_carlo(
            system, binding_model(), jumps=100_000, cancel=token, **options
        )

    def stop(done, total):
        if done == total:
            raise RuntimeError("enough")

    with pytest.raises(RuntimeError, match="enough"):
        vacancy_monte_carlo(
            system, binding_model(), jumps=1000, progress=stop, **options
        )


def test_refused_runs():
    model = binding_model()
    system = alloy(shares={"Cu": 0.9, "Ni": 0.1}, repeat=4)
    options = dict(temperature=900.0, vacancy_concentration=1e-6, jumps=10)

    def refused(match, given=system, error=InvalidParameter, **changes):
        arguments = options | {"model": model} | changes
        with pytest.raises(error, match=match):
            vacancy_monte_carlo(given, arguments.pop("model"), **arguments)

    refused("must be a VacancyJumpModel", model=3)
    refused("temperature must be", temperature=-1)
    refused("jumps must be", jumps=0)
    refused("below 1", vacancy_concentration=1.0)
    refused("vacancy_concentration must be", vacancy_concentration=0)
    refused("below 2", seed=2**64)
    refused("matrix must be one", matrix="Al")
    refused("leave matrix out", matrix="Ni")
    refused("time is not finite", temperature=1.0, error=CalculationFailed)
    full = build_crystal("fcc", A, elements="Cu", repeat=(4, 4, 4))
    refused("exactly one site must be vacant", given=full)
    refused("exactly one site", given=add_vacancies(full, atoms=[1, 70]))
    refused("no element", given=system.drop("element"), error=MissingProperty)
    refused("not \\['Al'\\]", given=full.with_columns(element=["Al"] * len(full)))
    refused("too small", given=build_crystal("fcc", A, elements="Cu"))
    small = build_crystal("fcc", A, elements="Cu", repeat=(2, 2, 6))
    refused("box is too small", given=add_vacancies(small, atoms=[3]))
    box = Box(np.asarray(system.box.matrix), pbc=(True, True, False))
    refused("periodic", given=system.with_box(box))
    bcc = add_vacancies(
        build_crystal("bcc", A, elements="Cu", repeat=(5, 5, 5)), atoms=[3]
    )
    refused("no atom has the neighbors", given=bcc)
    shifted = system["positions"].copy()
    shifted[9] += 1.0
    refused("atom 9 is", given=system.with_columns(positions=shifted))
    double = system["positions"].copy()
    double[9] = double[20] + 0.01
    refused("two atoms are at one site", given=system.with_columns(positions=double))
    slab = system.with_box(np.diag([16.0, 16.0, 40.0]))
    refused("not a whole fcc crystal", given=slab)
    gas = System(
        np.random.default_rng(0).uniform(0, 50, (30, 3)), box=np.diag([50.0] * 3)
    ).with_columns(element=["Cu"] * 30)
    refused("not a whole fcc", given=gas)


def test_model_of_given_energies(tmp_path):
    model = some_model()
    assert model.lattice == "fcc" and model.shells == 3 and model.fit is None
    assert model.elements == ("Cu", "Ni", "Au")
    assert model.prefactors == {"Cu": 5.0, "Ni": 6.0, "Au": 7.0}
    assert set(model.pairs) == set(
        itertools.combinations_with_replacement(model.elements, 2)
    )
    assert "3 shells" in repr(model)
    with pytest.raises(AttributeError):
        model.shells = 2
    with pytest.raises(AttributeError):
        del model.shells
    import copy
    import pickle

    assert copy.copy(model) is model and copy.deepcopy(model) is model
    path = tmp_path / "model.json"
    model.write(path)
    system = alloy()
    for other in (VacancyJumpModel.read(path), pickle.loads(pickle.dumps(model))):
        assert other.barrier(system).equals(model.barrier(system))
    path.write_text("{}")
    with pytest.raises(InvalidParameter, match="no model"):
        VacancyJumpModel.read(path)
    with pytest.raises(InvalidParameter, match="cannot read"):
        VacancyJumpModel.read(tmp_path / "none")


def test_refused_models():
    good = dict(
        pairs={("Cu", "Cu"): [0.1], ("Ni", "Cu"): [0.1], ("Ni", "Ni"): [0.1]},
        vacancy_pairs={"Cu": [0.0], "Ni": [0.1]},
        barriers={"Cu": 0.6, "Ni": 0.5},
    )
    VacancyJumpModel("fcc", ["Cu", "Ni"], **good)

    def refused(match, lattice="fcc", elements=("Cu", "Ni"), **changes):
        with pytest.raises(InvalidParameter, match=match):
            VacancyJumpModel(lattice, elements, **(good | changes))

    refused("fcc, bcc or hcp", lattice="sc")
    refused("2 to 6 shells", lattice="hcp")
    refused("a number for each element$", barriers={"Cu": (0.6, 0.5), "Ni": 0.5})
    refused("different symbols", elements=("Cu", "Cu"))
    refused("different symbols", elements=5)
    refused("pairs must give", elements="Cu")
    refused("either saddles or barriers", saddles={"Cu": 1.0, "Ni": 1.0})
    refused("either saddles or barriers", barriers=None)
    refused("pairs must give", pairs={("Cu", "Cu"): [0.1]})
    refused("vacancy_pairs must give", vacancy_pairs={"Cu": [0.1]})
    refused("number of shells", vacancy_pairs={"Cu": [0.1, 0.0], "Ni": [0.1]})
    refused("1 to 5 shells", vacancy_pairs={"Cu": [0.1] * 6, "Ni": [0.1]})
    refused("barriers must give", barriers={"Cu": 1.0})
    refused("finite", barriers={"Cu": 1.0, "Ni": math.nan})
    refused("prefactors must be a positive", prefactors=0.0)
    refused("positive, in THz", prefactors={"Cu": 1.0, "Ni": -1.0})


def test_two_kinds_of_jumps_in_hcp(tmp_path):
    zero = {("Ti", "Ti"): [0, 0], ("Ti", "Al"): [0, 0], ("Al", "Al"): [0, 0]}
    options = dict(pairs=zero, vacancy_pairs={"Ti": [0, 0], "Al": [0.1, 0.2]})
    model = VacancyJumpModel(
        "hcp",
        ["Ti", "Al"],
        barriers={"Ti": (0.7, 0.8), "Al": 0.5},
        prefactors={"Ti": 10.0, "Al": (5.0, 6.0)},
        **options,
    )
    np.testing.assert_array_equal(model.barriers["Ti"], [0.7, 0.8])
    np.testing.assert_array_equal(model.barriers["Al"], [0.5, 0.5])
    np.testing.assert_array_equal(model.prefactors["Al"], [5.0, 6.0])
    system = alloy("hcp", {"Cu": 1.0})
    system = system.with_columns(element=["Ti"] * len(system))
    table = model.barrier(system)
    away = system.box.minimum_image(
        system["positions"][table["atom"].to_numpy()] - site_of_vacancy(system, "hcp")
    )
    flat = np.abs(away[:, 2]) < 0.1
    assert flat.sum() == 6
    np.testing.assert_allclose(table["barrier"], np.where(flat, 0.7, 0.8))
    path = tmp_path / "model.json"
    model.write(path)
    assert VacancyJumpModel.read(path).barrier(system).equals(table)
    with pytest.raises(InvalidParameter, match="or two, in the plane"):
        VacancyJumpModel(
            "hcp", ["Ti", "Al"], barriers={"Ti": (1, 2, 3), "Al": 0.5}, **options
        )


@pytest.mark.parametrize("lattice", ["fcc", "bcc", "hcp"])
def test_fit_finds_the_model_its_jumps_came_from(lattice):
    """Broken bonds, a case of what is fitted: barriers of a ternary and not of the
    energies, which the jumps leave open in part."""
    model = some_model(lattice, size=0.01)
    counts = vacancy_model._Counts(lattice, 3, 3)
    near, rng = counts.near, np.random.default_rng(0)
    kinds = 2 if lattice == "hcp" else 1
    system, jumps = alloy(lattice), []
    sites, occupants, vacancy = model._placed(system)
    for _ in range(800):
        mixed = rng.choice(3, size=sites.count, p=rng.dirichlet([1, 1, 1])).astype(
            np.uint8
        )
        walk = model._walk(sites, mixed, vacancy, temperature=300.0, host=0)
        d = int(rng.integers(near.jumps))
        places = near.places(sites.place(vacancy), sites.alternate)
        around = mixed[sites.index(places)]
        forward, back = walk.barriers()
        jumps.append((int(around[d]), d, around, forward[d], back[d]))
    found = vacancy_model._fitted(
        lattice, model.elements, 3, jumps, np.full((3, kinds), 10.0), 2, 1
    )
    assert found.fit.error < 2e-3
    assert found.fit.spread > 0.1
    assert (found.fit.unconverged, found.fit.moved) == (2, 1)
    assert "error" in repr(found)
    table, expected = found.barrier(system), model.barrier(system)
    for name in ("barrier", "reverse"):
        np.testing.assert_allclose(table[name], expected[name], atol=4e-3)


@pytest.mark.parametrize("lattice", ["fcc", "bcc", "hcp"])
def test_fit_to_a_potential(lattice, tmp_path):
    names = {"fcc": ("Cu", "Ni"), "bcc": ("Fe", "Cr"), "hcp": ("Ti", "Al")}[lattice]
    length = {"fcc": 3.6, "bcc": 2.87, "hcp": 2.93}[lattice]
    shells = 2 if lattice == "hcp" else 1
    crystal = build_crystal(lattice, length, elements=names[0], repeat=(6, 6, 6))
    system = random_alloy(crystal, {names[0]: 0.8, names[1]: 0.2}, seed=1)
    potential = EAM.zhou(list(names))
    log = tmp_path / "fit.log"
    model = fit_vacancy_jumps(
        system, potential, temperature=800.0, shells=shells, jumps=12, seed=1, log=log
    )
    assert model.elements == names and model.lattice == lattice
    bands = model.fit.bands
    assert len(bands) + model.fit.unconverged + model.fit.moved == 12
    assert set(bands["element"]) == set(names)
    assert (bands["barrier"] > 0.1).all() and (bands["barrier"] < 2.0).all()
    residual = np.std((bands["fitted"] - bands["barrier"]).to_numpy())
    assert residual < model.fit.spread
    rows = np.loadtxt(log)
    assert rows.shape == (12, 6)
    assert "4 %" not in log.read_text()
    again = fit_vacancy_jumps(
        system,
        potential,
        temperature=800.0,
        shells=shells,
        jumps=12,
        seed=1,
        parallel=2,
    )
    np.testing.assert_allclose(again.fit.bands["barrier"], bands["barrier"], atol=1e-6)
    path = tmp_path / "model.json"
    model.write(path)
    read = VacancyJumpModel.read(path)
    assert read.fit.bands.equals(bands)
    hole = add_vacancies(system, atoms=[0])
    assert read.barrier(hole).equals(model.barrier(hole))


def test_one_band_gives_the_barrier_of_the_fit():
    """The first jump of a fit, done again by hand from its crystal."""
    from mdapy.simulation import minimize, neb

    crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(4, 4, 4))
    potential = EAM.zhou(["Cu", "Ni"])
    bands = vacancy_model._Bands(
        potential,
        "fcc",
        {"a": 3.615},
        ("Cu", "Ni"),
        np.array([0.999, 0.001]),
        1,
        500.0,
        3,
    )
    found = bands(0)
    assert found[0] in (0, 1)
    pure = add_vacancies(crystal, atoms=[0])
    after = jumped_near(pure, crystal)
    ends = [minimize(s, potential, max_force=5e-3).system for s in (pure, after)]
    barrier = neb(*ends, potential, images=5, max_force=0.02).barrier
    assert 0.5 < barrier < 1.0
    assert abs(found[3] - barrier) < 0.35


def jumped_near(hole, crystal):
    r = np.linalg.norm(
        crystal.box.minimum_image(hole["positions"] - crystal["positions"][0]), axis=1
    )
    positions = hole["positions"].copy()
    positions[np.argmin(r)] = crystal["positions"][0]
    return hole.with_columns(positions=positions)


def test_jumps_left_out(monkeypatch):
    system = random_alloy(
        build_crystal("fcc", 3.6, elements="Cu", repeat=(4, 4, 4)),
        {"Cu": 0.9, "Ni": 0.1},
        seed=1,
    )
    potential = EAM.zhou(["Cu", "Ni"])
    options = dict(temperature=800.0, jumps=10, shells=1)
    monkeypatch.setattr(vacancy_model, "_STEPS", (1, 1))
    log = io.StringIO()
    with pytest.raises(CalculationFailed, match="10 of 10 bands did not converge"):
        fit_vacancy_jumps(system, potential, log=log, **options)
    assert "nan" in log.getvalue()
    real = vacancy_model.minimize

    def wandering(state, *args, **kwargs):
        relaxed = real(state, *args, **kwargs)
        positions = relaxed.system["positions"].copy()
        positions[3] += 2.0
        moved = relaxed.system.with_columns(positions=positions)
        return type(relaxed)(**(vars(relaxed) | {"system": moved}))

    monkeypatch.setattr(vacancy_model, "minimize", wandering)
    with pytest.raises(CalculationFailed, match="in 10 an atom left"):
        fit_vacancy_jumps(system, potential, **options)
    monkeypatch.setattr(
        vacancy_model, "minimize", lambda s, c, **k: real(s, c, max_steps=1)
    )
    monkeypatch.setattr("warnings.warn", lambda *args, **kwargs: None)
    with pytest.raises(CalculationFailed, match="10 of 10"):
        fit_vacancy_jumps(system, potential, **options)


def test_refused_fits():
    potential = EAM.zhou(["Cu", "Ni"])
    crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(4, 4, 4))
    system = random_alloy(crystal, {"Cu": 0.9, "Ni": 0.1}, seed=1)

    def refused(match, given=system, error=InvalidParameter, **changes):
        with pytest.raises(error, match=match):
            fit_vacancy_jumps(given, potential, **({"temperature": 500.0} | changes))

    refused("temperature", temperature=0)
    refused("shells must be from 1 to 5", shells=6)
    refused("shells must be", shells=0)
    refused("jumps must be", jumps=3)
    refused("seed", seed=-1)
    refused("parallel", parallel=0)
    refused("two elements", given=crystal)
    refused("no element", given=crystal.drop("element"), error=MissingProperty)
    other = build_crystal("diamond", 3.6, elements="Cu", repeat=(4, 4, 4))
    other = random_alloy(other, {"Cu": 0.9, "Ni": 0.1}, seed=1)
    refused("fcc, bcc or hcp crystal", given=other)


def test_kernel_refuses_numbers_that_do_not_fit():
    from mdapy._core import calculators as native

    good = dict(
        box=np.diag([6, 6, 6]).ravel().astype(np.int64),
        offsets=np.array([1, 0, 0, -1, 0, 0], np.int32),
        shells=np.array([1, 1], np.int32),
        saddle=np.zeros(4),
        half=np.zeros(4),
        barriers=np.ones(2),
        prefactors=np.ones(2),
        alternate=False,
        beta=1.0,
        occupants=np.zeros(216, np.uint8),
        vacancy=0,
        host=0,
        keep=True,
        basins=False,
        seed=0,
        first=0,
    )
    walk = native.VacancyWalk(**good)
    with pytest.raises(ValueError, match="fit the shells"):
        walk.energy(np.zeros(3), np.zeros(1))
    for change, match in (
        ({"vacancy": 216}, "fit together"),
        ({"box": np.zeros(4, np.int64)}, "9 numbers"),
        ({"box": np.zeros(9, np.int64)}, "triangle"),
        ({"occupants": np.ones(216, np.uint8)}, "fit together"),
        ({"offsets": np.array([1, 0, 0, 1, 0, 0], np.int32)}, "own image"),
        ({"barriers": np.ones(3)}, "fit together"),
        ({"offsets": np.array([1, 0, 0, 0, 1, 0], np.int32)}, "none that undoes it"),
        (
            {
                "alternate": True,
                "box": np.diag([6, 12, 3]).ravel(),
            },
            "whole cells of two",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            native.VacancyWalk(**(good | change))
    line = np.array([[k, 0, 0] for k in range(1, 15)], np.int32).ravel()
    with pytest.raises(ValueError, match="too many"):
        native.VacancyWalk(
            **(
                good
                | {
                    "offsets": line,
                    "shells": np.ones(14, np.int32),
                    "barriers": np.ones(14),
                    "prefactors": np.ones(14),
                    "saddle": np.zeros(14 * 14),
                    "half": np.zeros(14 * 14),
                }
            )
        )
