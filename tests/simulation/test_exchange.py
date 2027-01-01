# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The rounds of grand canonical Monte Carlo: the rule by enumeration, with rules
that break it to show that the tests see it, and the kernel, which decides many
points at once, against decisions one after the other with whole energies."""

import functools
import itertools
import math

import numpy as np
import pytest
from mdapy._core import calculators as _native

from mdapy.build import build_crystal
from mdapy.calculators import _gpu
from mdapy.calculators._base import _exchange_chain, _insertions
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.core.threads import num_threads
from mdapy.neighbor import NeighborList
from mdapy.simulation.monte_carlo import grand_canonical_monte_carlo
from mdapy.simulation.monte_carlo._exchange import _Exchanges
from simulation.test_semi_grand import _MIRAPS, _MODELS, models, system_of
from simulation.test_swap import excess, ring

# -- the rule --------------------------------------------------------------------

_ZETA = 0.8  # of the gas in a cell of the ring, kT = 1
_RHO = (0.07, 0.024, 0.05, 0.036)  # trial points of each cell, their mean number


def ring_energy(n):
    """Atoms in four cells on a ring, with a term of several atoms."""
    u = float(np.dot((-0.9, 0.3, -0.2, 0.7), n)) + 1.1 * sum(k * (k - 1) / 2 for k in n)
    for c in range(4):
        pair = n[c] + n[(c + 1) % 4]
        u += -0.6 * n[c] * n[(c + 1) % 4] + 0.45 * pair**1.5
    return u


@functools.lru_cache(maxsize=None)
def sweep(cells, rule, near=()):
    """The states of points in cells, there or not; the chances of a round from
    each to each, over every order; and the weights it must keep. near: pairs of
    cells closer than min_distance. Rules that break it: "atoms first", the points
    that are there before the others; "start", energies of before the round; "own",
    points passed over only when they are not there."""
    k = len(cells)
    states = list(itertools.product((0, 1), repeat=k))
    index = {s: i for i, s in enumerate(states)}

    def energy(marks):
        n = [0] * 4
        for c, m in zip(cells, marks):
            n[c] += m
        return ring_energy(n)

    def flipped(marks, p):
        return (*marks[:p], 1 - marks[p], *marks[p + 1 :])

    matrix = np.zeros((len(states),) * 2)
    orders = list(itertools.permutations(range(k)))
    for start in states:
        for order in orders:
            if rule == "atoms first":
                order = sorted(order, key=lambda p: -start[p])
            now = {start: 1.0 / len(orders)}
            for p in order:
                after = {}
                for marks, chance in now.items():
                    felt = start if rule == "start" else marks
                    crowded = any(
                        marks[q] and {cells[p], cells[q]} in near
                        for q in range(k)
                        if q != p
                    )
                    if rule == "own" and marks[p]:
                        crowded = False
                    ratio = _ZETA / _RHO[cells[p]]
                    if marks[p]:
                        ratio = 1.0 / ratio
                    rise = energy(flipped(felt, p)) - energy(felt)
                    go = 0.0 if crowded else min(1.0, ratio * math.exp(-rise))
                    for state, part in ((flipped(marks, p), go), (marks, 1.0 - go)):
                        after[state] = after.get(state, 0.0) + chance * part
                now = after
            for marks, chance in now.items():
                matrix[index[start], index[marks]] += chance
    weights = np.array(
        [
            math.exp(-energy(s))
            * math.prod(_ZETA if m else _RHO[c] for c, m in zip(cells, s))
            for s in states
        ]
    )
    return states, matrix, weights / weights.sum()


def drift(rule, near=(), most=4):
    """How far a round takes the weights of some points from themselves, at most."""
    worst = 0.0
    for k in range(1, most + 1):
        for cells in itertools.combinations_with_replacement(range(4), k):
            _, matrix, exact = sweep(cells, rule, near)
            worst = max(worst, 0.5 * np.abs(exact @ matrix - exact).sum())
    return worst


@pytest.mark.parametrize("near", [(), (frozenset({0, 1}), frozenset({0}))])
def test_a_round_keeps_the_weights_of_its_points(near):
    """near: atoms of the first cell exclude each other and those of the second."""
    assert drift("right", near) < 1e-14
    assert drift("atoms first", near, 3) > 1e-2
    assert drift("start", near, 3) > 1e-2
    if near:
        assert drift("own", near, 3) > 1e-2


def test_fresh_points_keep_the_gas():
    """The numbers in the cells, with a Poisson number of trial points in each: a
    round takes the grand canonical weights to themselves, but for the points and
    atoms beyond the most enumerated, whose weight is known."""
    most, atoms = 2, 2
    numbers = [n for n in itertools.product(range(5), repeat=4) if sum(n) <= 4]
    index = {n: i for i, n in enumerate(numbers)}

    def weight(n, mean):
        return math.prod(m**k / math.factorial(k) for m, k in zip(mean, n))

    whole = np.array(
        [math.exp(-ring_energy(n)) * weight(n, (_ZETA,) * 4) for n in numbers]
    )
    for rule, close in (("right", True), ("atoms first", False)):
        after = np.zeros(len(numbers))
        for n in numbers:
            if sum(n) > atoms:
                continue
            for g in itertools.product(range(most + 1), repeat=4):
                if sum(g) > most:
                    continue
                chance = math.exp(-sum(_RHO)) * weight(g, _RHO)
                # first the atoms of a cell, then its points: points of a cell are alike
                both = [(c, 1) for c in range(4) for _ in range(n[c])]
                both += [(c, 0) for c in range(4) for _ in range(g[c])]
                cells, there = zip(*sorted(both)) if both else ((), ())
                marks, matrix, _ = sweep(cells, rule)
                start = marks.index(there)
                for s, p in zip(marks, matrix[start]):
                    m = [0] * 4
                    for c, there in zip(cells, s):
                        m[c] += there
                    after[index[tuple(m)]] += whole[index[n]] * chance * p
        # the states with at most one atom come from those with three or more
        # only through as many trial points: what is missing is that much
        few = [i for n, i in index.items() if sum(n) <= 1]
        off = np.abs(after[few] / whole[few] - 1.0).max()
        assert (off < 0.02) == close, off


def test_trial_points():
    """A Poisson number, by its distribution, mean and variance; places uniform."""
    for mean in (0.3, 10.0, 40.0):
        counts = np.array([_native.trial_number(mean, 1, k) for k in range(20_000)])
        top = int(mean + 8 * math.sqrt(mean) + 5)
        k = np.arange(top)
        chances = np.exp(
            k * math.log(mean) - mean - np.array([math.lgamma(i + 1) for i in k])
        )
        assert abs(excess(np.bincount(counts, minlength=top)[None], [chances])) < 4.5
    counts = np.array([_native.trial_number(1e6, 2, k) for k in range(60)])
    assert abs(counts.mean() - 1e6) < 4.5 * 1e3 / math.sqrt(60)
    assert 0.5 < counts.std() / 1e3 < 1.5
    places = _native.trial_places(1_000_000, 2, 0)
    assert places.min() > 0.0 and places.max() < 1.0
    assert not (places[:10] == _native.trial_places(10, 2, 1)).any()
    n = len(places)
    assert np.abs(places.mean(axis=0) - 0.5).max() < 4.5 / math.sqrt(12 * n)
    cells = np.bincount((places * 8).astype(int) @ (64, 8, 1), minlength=512)
    assert abs(excess(cells[None], [np.full(512, 1 / 512)])) < 4.5
    assert _native.trial_number(0.0, 0, 0) == 0
    for mean in (-1.0, math.nan, 1e10):
        with pytest.raises(ValueError, match="mean number"):
            _native.trial_number(mean, 0, 0)


# -- the kernel --------------------------------------------------------------------


@pytest.fixture(scope="module")
def potentials(tmp_path_factory):
    return models(tmp_path_factory.mktemp("models"))


class Cloud:
    """Atoms of a system, those of the gas element free to go, and points where
    more may come."""

    def __init__(self, system, potential, element, points, seed=0):
        self.system, self.potential, self.element = system, potential, element
        elements = system["element"].tolist()
        self.positions = np.vstack([system["positions"], points])
        self.box = system.box
        self.elements = np.array([*elements, *[element] * len(points)])
        self.movable = self.elements == element
        self.start = np.arange(len(self.positions)) < len(system)
        self.all = System(box=self.box, positions=self.positions)
        self.neighbors = NeighborList.build(self.all, potential.cutoff)
        self.gas = potential._gas(system, element)
        self.seed = seed

    def chain(self):
        return _exchange_chain(
            self.gas,
            self.box,
            self.positions,
            self.neighbors,
            self.movable,
            self.seed,
        )

    def energy(self, there):
        if not there.any():
            return 0.0
        return self.potential.compute(
            System(
                box=self.box,
                positions=self.positions[there],
                elements=self.elements[there],
            )
        ).energy

    def one_by_one(self, there, number, kt, log_ratio, min_distance):
        """A round, one point after the other, with whole energies."""
        there = there.copy()
        points = _native.ExchangePoints(
            self.positions, np.ascontiguousarray(self.box.matrix),
            self.box.origin.tolist(), self.box.pbc.tolist(), self.potential.cutoff,
            self.movable,
        )  # fmt: skip
        order, uniforms = points.order(self.seed, number)
        assert sorted(order) == np.flatnonzero(self.movable).tolist()
        rows, now = self.neighbors, self.energy(there)
        for p, u in zip(order, uniforms):
            row = slice(rows.offsets[p], rows.offsets[p + 1])
            near = rows.distances[row] < min_distance
            if (there[rows.j[row]] & near & (rows.j[row] != p)).any():
                continue
            there[p] = not there[p]
            new = self.energy(there)
            rise = new - now + (-kt if there[p] else kt) * log_ratio
            if rise < -kt * math.log(u):
                now = new
            else:
                there[p] = not there[p]
        return there, now


# the boxes of a case: cells of fcc, a shear, periodic directions
_BOXES = {
    "small": ((1, 1, 1), None, (True, True, True)),  # images of one atom in reach
    "thin": ((2, 3, 1), None, (True, True, True)),
    "slab": ((3, 3, 3), None, (True, True, False)),
    "triclinic": ((2, 3, 3), [[1, 0, 0], [0.3, 1, 0], [-0.2, 0.25, 1]], (True,) * 3),
}


@pytest.mark.parametrize("name", _MODELS)
@pytest.mark.parametrize("box", _BOXES)
def test_rounds_are_those_of_one_point_after_the_other(potentials, name, box):
    cells, matrix, pbc = _BOXES[box]
    matrix = None if matrix is None else np.array(matrix, dtype=float)
    system, _ = system_of(name, cells, seed=3, shake=0.1, matrix=matrix, pbc=pbc)
    gas = "Ni"
    # a third of the places free, and points between, also on the faces
    rng = np.random.default_rng(1)
    system = system.gather(np.flatnonzero(rng.random(len(system)) < 0.7))
    fractions = rng.random((25, 3))
    fractions[:3] = [[0.0, 0.5, 0.5], [1.0, 0.25, 0.0], [0.5, 1.0 - 1e-16, 1.0]]
    cloud = Cloud(system, potentials[name], gas, fractions @ system.box.matrix, seed=4)
    chain, there = cloud.chain(), cloud.start
    energy = chain.energy()
    assert energy == pytest.approx(cloud.energy(there), abs=1e-8)
    points = int(cloud.movable.sum())
    came = went = 0
    for number, log_ratio in enumerate((1.0, -4.0, 1.0, -4.0)):
        counts = chain.round(number, 2.0, log_ratio, 0.8)
        before = there
        there, now = cloud.one_by_one(there, number, 2.0, log_ratio, 0.8)
        assert ((chain.species != cloud.gas.nothing) == there).all()
        trials, inserted, present, removed, change = counts[:5]
        assert trials + present == points and present == before[cloud.movable].sum()
        assert inserted - removed == int(there.sum()) - int(before.sum())
        assert energy + change == pytest.approx(now, abs=1e-7)
        energy = now
        came, went = came + inserted, went + removed
    assert came > 0 and went > 0
    assert chain.energy() == pytest.approx(energy, abs=1e-7)


@pytest.mark.parametrize("name", ["fs", "nep cutoffs", "uneven"])
@pytest.mark.parametrize("host", [True, False])
def test_many_points_at_once(potentials, name, host):
    """A box of several cells of the order, with a host and, from no atom at all,
    a dense cloud of points that only see each other: the same for any number of
    threads, and with whole energies one after the other."""
    potential = potentials[name]
    if host:
        system, _ = system_of(name, (6, 6, 6), seed=2)
        system = system.gather(np.flatnonzero(system["element"] != "Ni"))
        points = 400
    else:
        system = System(
            box=Box(np.diag([21.0, 20.5, 22.0])),
            positions=np.zeros((0, 3)),
            elements=[],
        )
        points = 600
    spots = np.random.default_rng(5).random((points, 3)) @ system.box.matrix
    cloud = Cloud(system, potential, "Ni", spots, seed=9)
    seen = []
    for threads in (1, 4):
        with num_threads(threads):
            chain = cloud.chain()
            seen.append(
                [(chain.round(k, 1.0, 2.0, 1.0), chain.species) for k in (0, 1)]
            )
    for (a, one), (b, four) in zip(*seen):
        assert a == b and (one == four).all()
    (_, inserted, *_, energies, steps), species = seen[0][0]
    assert inserted > 20
    assert steps > 8 and energies > points // 2  # some waited for others
    there, _ = cloud.one_by_one(cloud.start, 0, 1.0, 2.0, 1.0)
    assert ((species != cloud.gas.nothing) == there).all()


def test_the_distribution_of_given_points(potentials):
    """Rounds over and over with the same points on a ring: every transition
    counted, against the matrix of all orders."""
    potential, kt = potentials["fs"], 0.3
    line = ring((1, 5))
    k = len(line) - 1
    cloud = Cloud(line.gather(np.flatnonzero(line["element"] == "Cu")), potential, "Ni",
                  line["positions"][1:], seed=3)  # fmt: skip
    states = list(itertools.product((False, True), repeat=k))
    energies = np.array([cloud.energy(np.array([True, *s])) for s in states])
    gain = (energies[-1] - energies[0]) / (k * kt)  # so that all are seen
    matrix = np.zeros((len(states),) * 2)
    bits = 2 ** np.arange(k)[::-1]
    orders = list(itertools.permutations(bits))
    for order in orders:
        product = np.eye(len(states))
        for bit in order:
            to = np.arange(len(states)) ^ bit
            sign = np.where(np.arange(len(states)) & bit, 1.0, -1.0)
            rise = (energies[to] - energies) / kt + sign * gain
            go = np.minimum(1.0, np.exp(-rise))
            step = np.diag(1.0 - go)
            step[np.arange(len(states)), to] = go
            product = product @ step
        matrix += product / len(orders)
    weights = np.exp(gain * np.array([sum(s) for s in states]) - energies / kt)
    weights /= weights.sum()
    assert np.abs(weights @ matrix - weights).sum() < 1e-13 and weights.max() < 0.3
    chain = cloud.chain()
    counts, now = np.zeros_like(matrix), 0
    for number in range(50_000):
        chain.round(number, kt, gain, 1.0)
        new = int((chain.species[1:] != cloud.gas.nothing) @ bits)
        counts[now, new] += 1
        now = new
    away = excess(counts, matrix)
    print("excess of chi squared, in its standard deviations:", away)
    assert away < 4.5


@pytest.mark.parametrize("name", _MODELS)
def test_insertions(potentials, name):
    """Atoms of the gas alone at each point, against whole energies."""
    system, _ = system_of(name, (3, 3, 3), seed=6)
    points = np.random.default_rng(2).random((12, 3)) @ system.box.matrix
    cloud = Cloud(system, potentials[name], "Ni", points)
    those = len(system) + np.arange(12)
    changes = _insertions(cloud.gas, cloud.box, cloud.positions, cloud.neighbors, those)
    before = cloud.energy(cloud.start)
    for p, change in zip(those, changes):
        there = cloud.start.copy()
        there[p] = True
        assert change == pytest.approx(
            cloud.energy(there) - before, abs=1e-8, rel=1e-10
        )


@pytest.mark.parametrize("name", ["fs", "nep", *_MIRAPS])
def test_a_point_on_an_atom(potentials, name):
    """An energy change that is not finite, or beyond any table, is refused, and
    leaves nothing behind."""
    crystal = build_crystal("fcc", 3.6, elements="Ni", repeat=(3, 3, 3))
    spots = crystal["positions"][:2] + [[0, 0, 0], [1e-6, 0, 0]]
    cloud = Cloud(crystal.gather(np.flatnonzero(np.arange(len(crystal)) != 5)), potentials[name], "Ni",
                  np.vstack([spots, crystal["positions"][5]]))  # fmt: skip
    chain = cloud.chain()
    before = chain.energy()
    for number in range(3):
        chain.round(number, 1e-3, 0.0, 1e-3)
    there = chain.species != cloud.gas.nothing
    assert not there[-3:-1].any()
    assert math.isfinite(before)
    assert chain.energy() == pytest.approx(cloud.energy(there), abs=1e-8)


def test_the_kernel_checks_what_it_is_given(potentials):
    system, _ = system_of("fs", (2, 2, 2))
    cloud = Cloud(system, potentials["fs"], "Ni", np.zeros((1, 3)))
    with pytest.raises(ValueError, match="positive temperature"):
        cloud.chain().round(0, 0.0, 0.0, 1.0)
    cloud.movable[:] = True
    with pytest.raises(ValueError, match="of the gas or nothing"):
        cloud.chain()
    cloud.gas = cloud.gas._replace(gas=7)
    with pytest.raises(ValueError, match="species of the potential"):
        cloud.chain()
    with pytest.raises(ValueError, match="does not fit"):
        _native.ExchangePoints(
            np.zeros((2, 3)), np.eye(3), [0.0] * 3, [True] * 3, 1.0, np.ones(3, bool)
        )


def test_what_the_gpu_part_is_given(potentials, tmp_path, monkeypatch):
    """Through a stand-in that computes on the processor: the chain is made once for
    the elements of its model, and the rounds and insertions are the same."""
    from calculators.gpu_stand_in import stand_in

    part = stand_in()
    made = []

    class Counted(part.ExchangeChain):
        def __init__(self, *given):
            made.append(given)
            super().__init__(*given)

    part.ExchangeChain = Counted
    monkeypatch.setattr(_gpu, "cuda", lambda: part)
    others = models(tmp_path, device="cuda")
    for name in ("fs", "nep", "tier_s"):
        system, _ = system_of(name, (3, 3, 3), seed=6)
        points = np.random.default_rng(2).random((9, 3)) @ system.box.matrix
        clouds = [Cloud(system, p[name], "Ni", points) for p in (potentials, others)]
        one, two = (
            _insertions(
                c.gas, c.box, c.positions, c.neighbors, len(system) + np.arange(9)
            )
            for c in clouds
        )
        np.testing.assert_array_equal(one, two)
        made.clear()
        one, two = (
            grand_canonical_monte_carlo(
                system, p[name], element="Ni", chemical_potential=0.0, rounds=4,
                temperature=2000.0, min_distance=1.5, seed=3,
            )
            for p in (potentials, others)
        )  # fmt: skip
        assert one.records.equals(two.records) and len(made) == 1
        moves = _Exchanges(others[name], system, "Ni", 0.0, None, 1.0, 1)
        moves.round(system, 2000.0)
        assert moves.__getstate__()["_Exchanges__held"] == {}
