# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Kinetic Monte Carlo that leaves basins in one step: the elimination of the
states against exact fractions, the draws against the distribution of the
time and the last state from the eigenvalues, walks over a ladder of states
and over a surface of double wells against the same distributions and against
plain walks, and the conditions on which states are joined."""

import io
import math
from fractions import Fraction
from functools import cache
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from mdapy.calculators._base import Calculator, CalculatorResult
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.simulation.monte_carlo import _kmc_basins, find_events, kinetic_monte_carlo
from mdapy.simulation.monte_carlo._kmc import _choose
from mdapy.simulation.monte_carlo._kmc_basins import _Basins, _Escape
from mdapy.units import BOLTZMANN
from simulation.test_kmc import _B, MullerBrown, on_surface, which
from simulation.test_kmc_reuse import _RADII, Umbrellas, closed_form, umbrellas

# sqrt(n) times the largest distance of two distributions, at a probability
# of 1e-4 for n draws of the right one
_KS = 2.23


def distance(times: np.ndarray, below) -> float:
    """sqrt(n) times the distance of Kolmogorov and Smirnov between draws and
    a distribution function."""
    n = len(times)
    f = below(np.sort(times))
    steps = np.arange(n + 1) / n
    return math.sqrt(n) * max((steps[1:] - f).max(), (f - steps[:-1]).max())


def law(rates: np.ndarray, out: np.ndarray, start: int):
    """The probability of each last state, and the distribution function of
    the time given it, from the eigenvalues of the generator: for rates that
    are not far apart."""
    w, v = np.linalg.eig(np.diag(rates.sum(axis=1) + out) - rates)
    part = (v[start] * np.linalg.inv(v).T * out[:, None] / w).real
    shares = part.sum(axis=1)

    def below(state: int):
        return lambda t: (
            1.0 - (np.exp(-np.outer(t, w)).real @ part[state]) / (shares[state])
        )

    return shares, below


def chain(seed: int, n: int, decades: float) -> tuple[np.ndarray, np.ndarray]:
    """Random rates among n states in a row with more links, and out of a
    third of them, spread over so many powers of ten, without detailed
    balance."""
    rng = np.random.default_rng(seed)
    rates = 10.0 ** rng.uniform(-0.5 * decades, 0.5 * decades, (n, n))
    near = np.abs(np.subtract.outer(np.arange(n), np.arange(n))) == 1
    rates *= near | (rng.random((n, n)) < 2.0 / n)
    np.fill_diagonal(rates, 0.0)
    out = np.zeros(n)
    out[::3] = 10.0 ** rng.uniform(-0.5 * decades, -0.4 * decades, len(out[::3]))
    return rates, out


@pytest.mark.parametrize("decades", [5.0, 30.0])
def test_the_elimination_against_fractions(decades):
    for seed, n in enumerate((2, 3, 8, 20)):
        rates, out = chain(seed, n, decades)
        escape = _Escape(rates, out, n // 2)
        order = escape.order
        assert order[-1] == n // 2 and sorted(order) == list(range(n))
        # Gauss on the generator, whose subtractions are exact here
        a = [[-Fraction(rates[i, j]) for j in order] for i in order]
        for k, i in enumerate(order):
            a[k][k] = sum(map(Fraction, rates[i]), Fraction(out[i]))
            a[k].append(-Fraction(out[i]))
        for k, i in enumerate(order):
            assert abs(Fraction(escape.leaving[k]) / a[k][k] - 1) < 1e-14
            # the excursions are what is missing to all the rates of the state
            whole = sum(map(Fraction, rates[i]), Fraction(out[i]))
            back = whole - a[k][k]
            assert abs(Fraction(escape.returning[k]) - back) <= 1e-14 * back
            for row in range(k + 1, n):
                for column in range(k + 1, n + 1):
                    via = a[row][k] * a[k][column] / a[k][k]
                    if row == column:
                        # the walk back to the state itself: all of its rates
                        # but those that are left
                        whole = sum(map(Fraction, rates[order[row]]), Fraction(0))
                        whole += Fraction(out[order[row]])
                        rest = whole - (a[row][column] - via)
                    else:
                        rest = via - a[row][column]
                    share = via / rest if rest else Fraction(0)
                    found = Fraction(escape.through[k][row - k - 1, column - k - 1])
                    assert abs(found - share) <= 1e-14 * share
                    a[row][column] -= via


def mean_rates(rates, out, start, rng, n):
    """The approximation that the exact draw stands in for: the last state by
    the mean times, an exponential time of the mean, apart from each other."""
    times = np.linalg.solve(
        (np.diag(rates.sum(axis=1) + out) - rates).T, np.eye(len(out))[start]
    )
    return rng.choice(len(out), n, p=times * out), rng.exponential(times.sum(), n)


def misfit(last, times, rates, out, start) -> float:
    """The largest distance of the times given the last state, and of its
    shares in units that _KS bounds too."""
    shares, below = law(rates, out, start)
    worst = 0.0
    for state in np.flatnonzero(out):
        mine = times[last == state]
        p, n = shares[state], len(times)
        worst = max(worst, abs(len(mine) - n * p) / math.sqrt(n * p * (1 - p)) / 1.8)
        worst = max(worst, distance(mine, below(state)))
    return worst


def test_the_draws_of_the_last_state_and_the_time():
    rng = np.random.default_rng(3)
    for rates, out, start in (
        # the closed form of two states, and three with two time scales
        (np.array([[0.0, 2.0], [1.0, 0.0]]), np.array([0.3, 0.5]), 0),
        (
            np.array([[0, 5.0, 0], [4, 0, 0.1], [0, 0.02, 0]]),
            np.array([0.2, 0, 0.3]),
            0,
        ),
        (*chain(5, 7, 3.0), 3),
    ):
        escape = _Escape(rates, out, start)
        draws = [escape.draw(rng) for _ in range(20_000)]
        last = np.array([d[0] for d in draws])
        each, visits = (np.array([d[k] for d in draws]) for k in (1, 2))
        times = each.sum(axis=1)
        assert misfit(last, times, rates, out, start) < _KS
        # an exponential time of the right mean is told from it
        wrong = mean_rates(rates, out, start, rng, len(draws))
        assert misfit(*wrong, rates, out, start) > 1.5 * _KS
        # the mean time in each state, and between two jumps there
        generator = np.diag(rates.sum(axis=1) + out) - rates
        exact = np.linalg.solve(generator.T, np.eye(len(out))[start])
        error = each.std(axis=0) / math.sqrt(len(draws))
        assert (np.abs(each.mean(axis=0) - exact) < 4.5 * error).all()
        jumps = exact * (rates.sum(axis=1) + out)
        error = visits.std(axis=0) / math.sqrt(len(draws))
        assert (np.abs(visits.mean(axis=0) - jumps) < 4.5 * error).all()
        assert (visits == np.rint(visits)).all() and (visits[:, start] > 0).all()


def test_more_jumps_than_integers_can_count():
    # two states 52 powers of ten apart: inside, equilibrium
    rates = np.array([[0.0, 3e25, 0.0], [1e25, 0.0, 1e3], [0.0, 1e12, 0.0]])
    out = np.array([1e-26, 0.0, 2e-26])
    escape = _Escape(rates, out, 2)
    rng = np.random.default_rng(1)
    draws = [escape.draw(rng) for _ in range(4000)]
    times = np.array([d[1] for d in draws])
    whole = times.sum(axis=1)
    # the weights in equilibrium are as 1 : 3 : 3e-9, the rate out their mean
    weights = np.array([1.0, 3.0, 3e-9])
    rate = (weights * out).sum() / weights.sum()
    assert distance(whole, lambda t: 1.0 - np.exp(-rate * t)) < _KS
    assert (times / whole[:, None]).mean(axis=0) == pytest.approx(
        weights / weights.sum(), rel=1e-6
    )
    visits = np.array([d[2] for d in draws])
    assert visits.max() > 2.0**63
    assert {d[0] for d in draws} == {0}


# ---- the rule, over states that are given


class Nowhere(Calculator):
    """One atom where it is."""

    cutoff = 0.0
    implemented = frozenset({"energy", "forces"})
    _translation_invariant = False

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        raise NotImplementedError


def finder_of(places, barriers, box, confidence=1.0):
    """What _Basins asks of a finder: states at these places, with events of
    these {(from, to): barrier}, complete without another search; at 1/k_B K
    the rates are the exponentials of minus the barriers."""
    systems = [System(np.array([p]), box, elements="Cu") for p in places]
    states = []
    for i, system in enumerate(systems):
        ways = sorted((b, j) for (a, j), b in barriers.items() if a == i)
        events = pl.DataFrame(
            {
                "barrier": [float(b) for b, _ in ways],
                "reverse_barrier": [float(b) for b, _ in ways],
                "rate": [math.exp(-b) for b, _ in ways],
            },
            schema=dict.fromkeys(("barrier", "reverse_barrier", "rate"), pl.Float64),
        )
        catalog = SimpleNamespace(
            system=system,
            energy=0.0,
            confidence=confidence,
            events=events,
            products=[systems[j] for _, j in ways],
        )
        states.append(SimpleNamespace(catalog=catalog))
    return SimpleNamespace(states=states, extend=lambda index, inside: (True, 0))


_OPTIONS = {
    "confidence": 0.99,
    "window": 20.0,
    "temperature": 1.0 / BOLTZMANN,
    "distance": 0.1,
    "barrier_difference": 0.01,
}


def grouped(finder, crossings=1):
    return _Basins(finder, Nowhere(), _OPTIONS, crossings)


@pytest.mark.parametrize("crossings", [1, 3])
def test_walks_whose_basins_grow_as_they_go(crossings):
    # a ladder of four rungs, its rungs low, and two places far from it: the
    # time until one is reached and which one, whatever was joined on the way
    places = [(3.0 * (k // 2), 3.0 * (k % 2), 0.0) for k in range(8)]
    places += [(30.0, 0.0, 0.0), (-30.0, 0.0, 0.0)]
    barriers = {}
    for k in range(0, 8, 2):
        barriers[k, k + 1], barriers[k + 1, k] = 1.0, 0.6 + 0.1 * k
    for k in range(6):
        barriers[k, k + 2] = barriers[k + 2, k] = 3.0 + 0.2 * k
    barriers[6, 8], barriers[1, 9] = 4.0, 4.5
    finder = finder_of(places, barriers, Box(np.eye(3) * 100.0, pbc=False))
    rates = np.zeros((8, 10))
    for (i, j), b in barriers.items():
        rates[i, j] = math.exp(-b)
    shares, below = law(rates[:, :8], rates[:, 8:].sum(axis=1), 0)
    rng = np.random.default_rng(crossings)
    times, ends, steps = [], [], 0
    for _ in range(3000):
        basins = grouped(finder, crossings)
        here, time = 0, 0.0
        while here < 8:
            steps += 1
            if basins.of(here) is None:
                last = here
                ways = finder.states[here].catalog.events["rate"].to_numpy()
                row, dt = _choose(ways, *rng.random(2))
            else:
                last, row, spent, _ = basins.leave(here, rng, _choose)
                dt = spent.sum()
            product = finder.states[last].catalog.products[row]
            new = places.index(tuple(product["positions"][0].tolist()))
            time += dt
            if new < 8:
                basins.crossed(last, new)
            here = new
        times.append(time)
        ends.append(last)
    assert misfit(np.array(ends), np.array(times), rates[:, :8],
                  rates[:, 8:].sum(axis=1), 0) < _KS  # fmt: skip
    # a pair of states costs as many steps as crossings at most: nine pairs
    # and the last step
    assert steps / 3000 < 10 * crossings + 1


def test_when_states_are_not_joined(monkeypatch):
    # a ring of five places around a periodic box
    places = [(3.0 * k, 5.0, 5.0) for k in range(5)]
    hops = {(k, (k + d) % 5): 1.0 + 0.01 * k for k in range(5) for d in (1, -1)}
    ring = Box(np.diag([15.0, 50.0, 50.0]), pbc=True)
    basins = grouped(finder_of(places, hops, ring), 2)
    assert not basins.crossed(0, 1)
    assert basins.crossed(1, 0) is True
    # one hop apart, and a hop on either side: 9 Å, more than half the box
    assert basins.of(0) is None
    assert not basins.crossed(0, 1)  # refused once
    # the same places in a box that is not periodic, or is longer
    for box in (Box(np.eye(3) * 50.0, pbc=False), Box(np.eye(3) * 50.0, pbc=True)):
        basins = grouped(finder_of(places, hops, box))
        assert basins.crossed(0, 1)
        basin = basins.of(1)
        assert basin is basins.of(0) and basin.states == (0, 1)
        np.testing.assert_allclose(basin.rates[0, 1], math.exp(-1.0))
        assert [len(r) for r in basin.rows] == [1, 1]
        # two basins that meet
        assert basins.crossed(2, 3) and basins.crossed(3, 2) is False
        assert basins.crossed(1, 2)
        assert basins.of(0).states == (0, 1, 2, 3)
        assert basins.of(0) is basins.of(3)
        # all five: no way out
        assert basins.crossed(3, 4) and basins.of(4) is None
    # no more states than the most
    monkeypatch.setattr(_kmc_basins, "_LARGEST", 2)
    basins = grouped(finder_of(places, hops, Box(np.eye(3) * 50.0, pbc=False)))
    assert basins.crossed(0, 1) and basins.of(0) is not None
    assert basins.crossed(1, 2) and basins.of(2) is None
    # searches that ended too early, here or on joining
    wide = Box(np.eye(3) * 50.0, pbc=False)
    basins = grouped(finder_of(places, hops, wide, confidence=0.98))
    assert basins.crossed(0, 1) and basins.of(0) is None
    finder = finder_of(places, hops, wide)
    finder.extend = lambda index, inside: (False, 7)
    basins = grouped(finder)
    assert basins.crossed(0, 1) and basins.of(0) is None
    assert basins.made() == 7 and basins.made() == 0
    # a state that leads nowhere: its way back was missed
    del hops[1, 0], hops[1, 2]
    basins = grouped(finder_of(places, hops, wide))
    assert basins.crossed(0, 1) and basins.of(0) is None


# ---- walks over surfaces

_LOW, _HIGH, _TILT, _SIDE, _CELL = 0.05, 0.35, 0.02, -0.15, 3.0
_MARK = 4.0  # x of the markers, in Å


class Wells(Calculator):
    """One atom over cells in a row along y, a double well along x in each:
    a low way from one well to the other, and from each a higher one to the
    next cells, lower at positive x. Five atoms held still mark the cells."""

    cutoff = 0.0
    implemented = frozenset({"energy", "forces"})

    def __init__(self, high: float = _HIGH):
        self.high = high

    def surface(self, x, y):
        wave, slope = math.sin(math.pi * y / _CELL), math.cos(math.pi * y / _CELL)
        height = self.high * (1.0 + _SIDE * x)
        energy = _LOW * (x * x - 1.0) ** 2 + _TILT * x + height * wave**2
        dx = 4.0 * _LOW * x * (x * x - 1.0) + _TILT + _SIDE * self.high * wave**2
        dy = 2.0 * height * wave * slope * math.pi / _CELL
        return energy, dx, dy

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        positions = np.asarray(system["positions"])
        x, y, z = (positions[0] - positions[1] + [_MARK, 0.0, 0.0]).tolist()
        energy, dx, dy = self.surface(x, y)
        forces = np.zeros_like(positions)
        forces[0] = -dx, -dy, -2.0 * z
        return CalculatorResult(energy=energy + z * z, forces=forces)

    def rates(self, temperature: float):
        """The rates between the wells and out of each, in 1/ps at 10 THz:
        the energies at the roots of the derivative along x."""

        def stationary(wave):
            tilt = _TILT + _SIDE * self.high * wave
            return np.sort(np.roots([4.0 * _LOW, 0.0, -4.0 * _LOW, tilt]).real)

        low, middle, high = (self.surface(x, 0.0)[0] for x in stationary(0.0))
        side = stationary(1.0)
        ends = [self.surface(x, 0.5 * _CELL)[0] for x in (side[0], side[2])]

        def rate(barrier):
            return 10.0 * math.exp(-barrier / (BOLTZMANN * temperature))

        return (
            np.array([[0.0, rate(middle - low)], [rate(middle - high), 0.0]]),
            2.0 * np.array([rate(ends[0] - low), rate(ends[1] - high)]),
        )


def over_wells(calculator, temperature, steps, confidence=0.9999, **options):
    # five cells: a basin of two wells reaches over less than half the box
    # with the cells beside it, a larger one does not
    system = System(
        np.array([[-1.0, 0.0, 0.0], *([_MARK, k * _CELL, 0.0] for k in range(5))]),
        Box(np.diag([20.0, 5 * _CELL, 20.0]), pbc=(False, True, False)),
        elements=["Cu", *["W"] * 5],
    )
    movable = np.zeros((6, 3), dtype=bool)
    movable[0, :2] = True
    return kinetic_monte_carlo(
        system.with_columns(movable=movable),
        calculator,
        temperature=temperature,
        steps=steps,
        confidence=confidence,
        max_force=1e-4,
        max_steps=300,
        radius=1.0,
        reuse_radius=7.0,
        **options,
    )


def cells(walk):
    """Of each state the well, 0 or 1, and the cell."""
    places = np.array([c.system["positions"][0] for c in walk.catalogs])
    return (places[:, 0] > 0.0).astype(int), np.rint(places[:, 1] / _CELL) % 5


def check_events(walk):
    """Each step is the event of its row, from the state it left, to the
    next state."""
    for k in range(len(walk.barriers)):
        catalog = walk.catalogs[walk.left[k]]
        row = int(walk.events[k])
        assert catalog.events["barrier"][row] == walk.barriers[k]
        product = catalog.products[row]
        state = walk.catalogs[walk.states[k + 1]].system
        d = state.box.minimum_image(product["positions"] - state["positions"])
        assert np.abs(d).max() < 0.05
    assert walk.occupation.shape == (len(walk.catalogs),)
    assert walk.occupation.sum() == pytest.approx(walk.times[-1], rel=1e-12)


def stays(walk):
    """The well in which each stay in a cell began, the one in which it ended
    and how long it was."""
    well, cell = cells(walk)
    change = np.flatnonzero(cell[walk.states[1:]] != cell[walk.left])
    begin = np.concatenate([[0], change[:-1] + 1])
    return (
        well[walk.states[begin]],
        well[walk.left[change]],
        np.diff(walk.times[np.concatenate([[0], change + 1])]),
    )


@cache
def warm():
    # searched in the two wells of one cell alone: the others are the same
    return over_wells(Wells(), 1000.0, 1500, basins=2)


def test_a_walk_over_double_wells():
    walk = warm()
    rates, out = Wells().rates(1000.0)
    plain = over_wells(Wells(), 1000.0, 8000)
    assert len(walk.catalogs) == len(plain.catalogs) == 10
    check_events(walk)
    joined = walk.jumps > 1.0
    assert joined.mean() > 0.9 and (plain.jumps == 1.0).all()
    np.testing.assert_array_equal(plain.left, plain.states[:-1])
    for one in (walk, plain):
        begin, end, times = stays(one)
        for well in (0, 1):
            mine = begin == well
            assert mine.sum() > 50
            assert misfit(end[mine], times[mine], rates, out, well) < _KS
        # the time in the wells is that of equilibrium, as are the cells
        well, _ = cells(one)
        share = one.occupation[well == 1].sum() / one.times[-1]
        assert share == pytest.approx(
            rates[0, 1] / (rates[0, 1] + rates[1, 0]), rel=0.05
        )
    # as many events, in fewer steps
    done = len(stays(walk)[0]), len(stays(plain)[0])
    assert walk.jumps.sum() / done[0] == pytest.approx(8000 / done[1], rel=0.1)
    assert 8000 / done[1] > 5.0 * 1500 / done[0]


def test_ways_out_beyond_the_window_of_a_state():
    # at 150 K the ways out are 27 kT above the one inside
    calculator = Wells(high=0.6)
    walk = over_wells(calculator, 150.0, 600, basins=2)
    check_events(walk)
    relevant = [c.events["relevant"].to_numpy() for c in walk.catalogs]
    beyond = [not relevant[i][k] for i, k in zip(walk.left, walk.events)]
    assert np.mean(beyond) > 0.9
    begin, end, times = stays(walk)
    rates, out = calculator.rates(150.0)
    for well in (0, 1):
        mine = begin == well
        # from the lower well nearly every stay, and nearly all end there
        if mine.sum() > 100:
            assert (
                distance(
                    times[mine], lambda t: 1.0 - np.exp(-t / mean(rates, out, well))
                )
                < _KS
            )
    assert walk.jumps.max() > 1e6
    # the plain walk never leaves the first cell
    plain = over_wells(calculator, 150.0, 300)
    assert len(plain.catalogs) == 2


def mean(rates, out, start):
    generator = np.diag(rates.sum(axis=1) + out) - rates
    return np.linalg.solve(generator.T, np.eye(len(out))[start]).sum()


def test_a_state_without_a_way_out_and_a_basin_without():
    options = dict(temperature=1000.0, max_force=1e-4, steps=60)
    plain = kinetic_monte_carlo(on_surface(_B), MullerBrown(), **options)
    walk = kinetic_monte_carlo(on_surface(_B), MullerBrown(), basins=3, **options)
    # from B the walk comes to C alone, from C to A: B and C are joined, and A
    # is not joined to them, as the three have no way out
    names = [which(c.system) for c in walk.catalogs]
    assert names == [which(c.system) for c in plain.catalogs] == ["B", "C", "A"]
    check_events(walk)
    first = int(np.flatnonzero(walk.jumps > 1.0)[0])
    after = walk.states[first:]
    assert set(after[1:][walk.left[first:] == 2].tolist()) == {1}
    assert set(after[1:][walk.left[first:] == 1].tolist()) == {2}
    # no way out of B: five more searches there, 4.65 for its event inside
    more = [a.searches - b.searches for a, b in zip(walk.catalogs, plain.catalogs)]
    assert more[0] == 5
    assert walk.computations == sum(c.computations for c in walk.catalogs)
    assert sum(walk.catalogs[0].outcomes.values()) == walk.catalogs[0].searches


def test_until_states_are_joined_the_walk_is_the_plain_one():
    options = dict(temperature=1000.0, max_force=1e-4, steps=40, seed=4)
    plain = kinetic_monte_carlo(on_surface(_B), MullerBrown(), **options)
    out = io.StringIO()
    walk = kinetic_monte_carlo(
        on_surface(_B), MullerBrown(), basins=1000, log=out, **options
    )
    for name in ("times", "energies", "barriers", "events", "states", "left", "jumps",
                 "occupation"):  # fmt: skip
        np.testing.assert_array_equal(getattr(plain, name), getattr(walk, name))
    assert plain.computations == walk.computations
    lines = out.getvalue().splitlines()
    table = np.loadtxt(io.StringIO("\n".join(x for x in lines if x[0] != "#")))
    assert table.shape[0] == 41
    header = next(x for x in lines if "basin" in x).replace("#", "").split()
    np.testing.assert_array_equal(table[:, header.index("basin")], 1)
    np.testing.assert_array_equal(table[1:, header.index("jumps")], 1)


def test_moved_states_and_prefactors():
    # two molecules, each up or down: the states are the first one mirrored.
    # At 150 K the second is beyond the window, its prefactor not computed
    options = dict(
        temperature=150.0, max_force=1e-4, max_steps=200, confidence=0.9999,
        prefactor="vineyard", seed=2,
    )  # fmt: skip
    expected = sorted(closed_form(r) for r in _RADII)
    plain = kinetic_monte_carlo(umbrellas(), Umbrellas(), steps=6, **options)
    assert math.isnan(plain.catalogs[0].events["prefactor"][1])
    walk = kinetic_monte_carlo(umbrellas(), Umbrellas(), steps=40, basins=2, **options)
    check_events(walk)
    assert len(walk.catalogs) == 4
    # only the first state is searched; the others take over what it knows, also
    # beyond their windows. To join all four they are searched for a way out,
    # of which there is none: 9.21 times
    assert plain.catalogs[1].searches == 0
    assert [c.searches for c in walk.catalogs[1:]] == [10, 10, 10]
    for catalog in walk.catalogs:
        events = catalog.events
        np.testing.assert_allclose(events["barrier"], [e[0] for e in expected])
        np.testing.assert_allclose(
            events["prefactor"], [e[1] for e in expected], rtol=1e-4
        )
        assert events["relevant"].to_list() == [True, False]
    joined = walk.jumps > 1.0
    assert joined.sum() > 30
    rate = expected[1][1] * math.exp(-expected[1][0] / (BOLTZMANN * 150.0))
    dt = np.diff(walk.times)[joined]
    assert distance(dt, lambda t: 1.0 - np.exp(-rate * t)) < _KS


def test_an_event_beyond_the_window_that_does_not_come_back():
    # with the first molecule below, a hill changes the way of the second:
    # what the first state knows of it does not hold, and it is searched for
    hill = Umbrellas(bump=1.0)
    options = dict(temperature=150.0, max_force=1e-4, max_steps=200, seed=2)
    walk = kinetic_monte_carlo(umbrellas(), hill, steps=3, basins=2, **options)
    check_events(walk)
    assert walk.jumps[-1] > 1.0
    above, below = walk.catalogs[:2]
    assert above.searches > 0 and below.searches > 0
    afresh = find_events(below.system, hill, **options)
    ways = [np.sort(c.events["barrier"])[1] for c in (above, below, afresh)]
    assert ways[1] == pytest.approx(ways[2], abs=1e-6)
    assert ways[1] > ways[0] + 0.1


def test_events_found_later_follow_the_others():
    # few searches at first, more on joining: a catalog that grew keeps its
    # first rows, and the steps recorded before their events
    found = []
    for seed in range(8):
        options = dict(temperature=1000.0, steps=30, confidence=0.7, seed=seed)
        plain = over_wells(Wells(), **options)
        walk = over_wells(Wells(), basins=2, **options)
        check_events(walk)
        first = plain.catalogs[0].events["barrier"].to_numpy()
        later = walk.catalogs[0].events["barrier"].to_numpy()
        np.testing.assert_array_equal(later[: len(first)], first)
        found.append(len(later) > len(first) and (np.diff(later) < 0.0).any())
    assert any(found)


@pytest.mark.parametrize("basins", [0, 1.5, True, "yes"])
def test_invalid_basins(basins):
    with pytest.raises(InvalidParameter, match="basins"):
        kinetic_monte_carlo(
            on_surface(_B), MullerBrown(), temperature=300.0, steps=1, basins=basins
        )
