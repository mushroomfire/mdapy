# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Adaptive kinetic Monte Carlo: the events of the three minima of the
surface of Müller and Brown against its saddle points by Newton's method, the
twelve equal hops of a vacancy in fcc copper against the nudged elastic band,
the stopping rule against its closed form, and the draws of events and
residence times against their distributions."""

import io
import math
from functools import cache

import numpy as np
import polars as pl
import pytest

from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators import EAM
from mdapy.calculators._base import Calculator, CalculatorResult
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import CalculationFailed, InvalidParameter, MissingProperty
from mdapy.simulation import minimize, neb
from mdapy.simulation.monte_carlo import (
    EventCatalog,
    KineticMonteCarloResult,
    find_events,
    kinetic_monte_carlo,
)
from mdapy.simulation.monte_carlo._kmc import _choose
from mdapy.simulation.monte_carlo._kmc_events import _confidence
from mdapy.units import BOLTZMANN
from simulation.test_neb import Energies, MullerBrown, atom, muller_brown, newton

# the plane of the surface: z held
_PLANE = np.array([[True, True, False]])

# the minima and saddle points of the surface, near
_A, _B, _C = (-0.558, 1.442), (0.623, 0.028), (-0.050, 0.467)
_MINIMA = {"A": _A, "B": _B, "C": _C}
_SADDLES = {"AC": (-0.822, 0.624), "BC": (0.212, 0.293)}


def on_surface(point) -> System:
    return atom(*point).with_columns(movable=_PLANE)


def exact(point) -> tuple[np.ndarray, float]:
    p = newton(np.array(point, dtype=float))[0]
    return p, muller_brown(*p)[0]


@cache
def walk() -> KineticMonteCarloResult:
    return kinetic_monte_carlo(
        on_surface(_B), MullerBrown(), temperature=1000.0, steps=2000, max_force=1e-4
    )


def which(system: System) -> str:
    # the minimum of the surface a state is
    x = np.asarray(system["positions"])[0, :2]
    return min(_MINIMA, key=lambda k: np.linalg.norm(x - exact(_MINIMA[k])[0]))


def test_the_events_of_the_minima_of_the_surface():
    walked = walk()
    assert len(walked.catalogs) == 3
    saddle = {k: exact(p)[1] for k, p in _SADDLES.items()}
    ways = {"A": ["AC"], "B": ["BC"], "C": ["BC", "AC"]}
    kt = BOLTZMANN * 1000.0
    for catalog in walked.catalogs:
        name = which(catalog.system)
        assert isinstance(catalog, EventCatalog)
        point, energy = exact(_MINIMA[name])
        np.testing.assert_allclose(catalog.system["positions"][0, :2], point, atol=1e-4)
        assert catalog.energy == pytest.approx(energy, abs=1e-8)
        events = catalog.events
        assert events.schema == {
            "barrier": pl.Float64,
            "reverse_barrier": pl.Float64,
            "prefactor": pl.Float64,
            "rate": pl.Float64,
            "count": pl.Int32,
            "relevant": pl.Boolean,
        }
        # by rising barrier: from C over the lower saddle point first
        expected = [saddle[w] - catalog.energy for w in ways[name]]
        np.testing.assert_allclose(events["barrier"], expected, atol=1e-6)
        np.testing.assert_allclose(
            events["rate"], 10.0 * np.exp(-events["barrier"].to_numpy() / kt)
        )
        assert events["relevant"].all()
        assert catalog.confidence >= 0.99
        assert sum(catalog.outcomes.values()) == catalog.searches
        assert catalog.outcomes["new event"] == len(events)
        for row in range(len(events)):
            product = catalog.products[row]
            assert events["reverse_barrier"][row] == pytest.approx(
                catalog.saddles[row].info["energy"] - product.info["energy"]
            )
            assert catalog.saddles[row].info["energy"] == pytest.approx(
                catalog.energy + events["barrier"][row]
            )
            other = ways[name][row].replace(name, "")
            assert which(product) == other


def test_a_walk_over_the_surface():
    walked = walk()
    names = [which(c.system) for c in walked.catalogs]
    assert names == ["B", "C", "A"]
    states = walked.states
    # each step leaves a state for a neighbor over the barrier of its event
    step = np.stack([states[:-1], states[1:]], axis=1)
    allowed = {(0, 1), (1, 0), (1, 2), (2, 1)}
    assert {tuple(s) for s in step.tolist()} <= allowed
    for k in range(len(walked.barriers)):
        catalog = walked.catalogs[states[k]]
        assert walked.barriers[k] == catalog.events["barrier"][int(walked.events[k])]
    np.testing.assert_array_equal(
        walked.energies, [walked.catalogs[s].energy for s in states]
    )
    assert walked.system is walked.catalogs[states[-1]].system
    assert walked.times[0] == 0.0 and (np.diff(walked.times) > 0).all()
    # the searches of the three states only: each later visit reuses them
    assert walked.computations == sum(c.computations for c in walked.catalogs)
    # from C, the share of the steps to A and the mean time before leaving
    rates = walked.catalogs[1].events["rate"].to_numpy()
    leaving = states[:-1] == 1
    n = int(leaving.sum())
    to_a = int((states[1:][leaving] == 2).sum())
    p = rates[1] / rates.sum()
    assert abs(to_a - n * p) < 4.0 * math.sqrt(n * p * (1.0 - p))
    dwell = np.diff(walked.times)[leaving]
    assert dwell.mean() == pytest.approx(1.0 / rates.sum(), rel=4.0 / math.sqrt(n))
    # from B, one way out
    leaving = states[:-1] == 0
    dwell = np.diff(walked.times)[leaving]
    rate = walked.catalogs[0].events["rate"][0]
    assert dwell.mean() == pytest.approx(1.0 / rate, rel=4.0 / math.sqrt(leaving.sum()))


def test_the_draws_of_events_and_times():
    rates = np.array([1.0, 2.0, 3.0, 4.0, 0.5])
    rng = np.random.default_rng(7)
    n = 100_000
    rows, times = np.empty(n, dtype=int), np.empty(n)
    for i, (u1, u2) in enumerate(rng.random((n, 2))):
        rows[i], times[i] = _choose(rates, u1, u2)
    expected = n * rates / rates.sum()
    chi2 = (
        ((np.bincount(rows, minlength=len(rates)) - expected) ** 2) / expected
    ).sum()
    assert chi2 < 23.0  # 4 degrees of freedom, p = 1e-4
    assert times.mean() == pytest.approx(1.0 / rates.sum(), rel=0.015)
    assert times.var() == pytest.approx(times.mean() ** 2, rel=0.03)
    # the ends of [0, 1)
    assert _choose(rates, 0.0, 0.0) == (0, 0.0)
    assert _choose(rates, 1.0 - 1e-16, 0.5)[0] == len(rates) - 1


def test_the_confidence_and_its_stopping_rule():
    assert _confidence(0, 0) == 0.0
    assert _confidence(12, 12) == 0.0
    for events, hits in ((1, 5), (12, 56), (3, 40)):
        c = _confidence(events, hits)
        assert c == pytest.approx(1.0 - math.exp(-c * hits / events), abs=1e-12)
    # the searches stop at Ns >= Nf (-ln(1 - c)) / c: 4.652 Nf at 0.99
    assert _confidence(12, 56) >= 0.99 > _confidence(12, 55)
    assert _confidence(1, 5) >= 0.99 > _confidence(1, 4)


@cache
def vacancy():
    copper = EAM.zhou(["Cu"])
    a = 3.615
    crystal = build_crystal("fcc", a, elements="Cu", repeat=(3, 3, 3))
    system = add_vacancies(crystal, atoms=[0])
    site = crystal["positions"][0]
    near = (
        np.linalg.norm(system.box.minimum_image(system["positions"] - site), axis=1)
        < 0.8 * a
    )
    catalog = find_events(system, copper, temperature=500.0, centers=near)
    return copper, site, near, catalog


def test_the_twelve_hops_of_a_vacancy():
    copper, site, near, catalog = vacancy()
    events = catalog.events
    relevant = events.filter(pl.col("relevant"))
    assert len(relevant) == 12
    barriers = relevant["barrier"].to_numpy()
    assert np.ptp(barriers) < 2e-3
    np.testing.assert_allclose(relevant["reverse_barrier"], barriers, atol=1e-3)
    assert catalog.confidence >= 0.99
    hits = int(relevant["count"].sum())
    assert hits >= 12 * -math.log(0.01) / 0.99
    # each hop moves one neighbor of the empty site into it
    start = catalog.system
    moved = []
    for row in np.flatnonzero(events["relevant"].to_numpy()):
        product = catalog.products[row]["positions"]
        d = start.box.minimum_image(product - start["positions"])
        far = np.flatnonzero(np.linalg.norm(d - d.mean(axis=0), axis=1) > 0.5)
        assert len(far) == 1
        assert np.linalg.norm(start.box.minimum_image(product[far] - site)) < 0.2
        moved.append(int(far[0]))
    assert sorted(moved) == np.flatnonzero(near).tolist()
    # the barrier of the climbing image of a band to the first product
    band = neb(start, catalog.products[0], copper, images=5, max_force=0.01)
    assert band.barrier == pytest.approx(events["barrier"][0], abs=2e-3)


def test_the_same_seed_gives_the_same_events():
    one = find_events(on_surface(_C), MullerBrown(), temperature=1000.0, max_searches=6)
    two = find_events(on_surface(_C), MullerBrown(), temperature=1000.0, max_searches=6)
    assert one.events.equals(two.events)
    assert one.outcomes == two.outcomes and one.searches == two.searches == 6
    assert one.computations == two.computations


def test_a_window_and_a_largest_barrier():
    # at 50 K the window of 20 kT holds the way to B alone
    cold = find_events(
        on_surface(_C), MullerBrown(), temperature=50.0, max_force=1e-4, seed=3
    )
    assert cold.events["relevant"].to_list()[0] is True
    assert not cold.events["relevant"][1:].any()
    # saddle points above max_barrier are dropped
    low = find_events(
        on_surface(_B),
        MullerBrown(),
        temperature=1000.0,
        max_barrier=0.1,
        max_searches=4,
    )
    assert len(low.events) == 0 and low.confidence == 0.0
    assert low.outcomes["barrier out of range"] + low.outcomes["not converged"] == 4
    with pytest.raises(CalculationFailed, match="no event"):
        kinetic_monte_carlo(
            on_surface(_B),
            MullerBrown(),
            temperature=1000.0,
            steps=1,
            max_barrier=0.1,
            max_searches=4,
        )


class Pass(Calculator):
    """One atom in a double well along x, a low and flat way between the
    wells; with a split, a hill on the middle of it, and a way on either side
    of the hill, so far apart."""

    cutoff = 0.0
    implemented = frozenset({"energy", "forces"})
    _translation_invariant = False

    def __init__(self, split: float = 0.0):
        # the hill is round, of this width, and presses the valley, of a
        # curvature of 2 eV/Å², to both sides by half the split
        self.low, self.width = (0.1, 0.2) if split else (0.025, 1.0)
        at = math.exp(0.5 * (0.5 * split / self.width) ** 2)
        self.hill = 2.0 * self.width**2 * at if split else 0.0

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        x, y, z = (np.asarray(system["positions"])[0] - 10.0).tolist()
        hill = self.hill * math.exp(-0.5 * (x * x + y * y) / self.width**2)
        energy = self.low * (x * x - 1.0) ** 2 + y * y + z * z + hill
        pull = hill / self.width**2
        force = [
            -4.0 * self.low * x * (x * x - 1.0) + pull * x,
            -2.0 * y + pull * y,
            -2.0 * z,
        ]
        return CalculatorResult(energy=energy, forces=np.array([force]))


def ways(calculator, seed):
    # from either side of the middle: pushed up to beyond it
    start = atom(9.0, 10.0).with_columns(positions=np.array([[9.0, 10.0, 10.0]]))
    return find_events(
        start.with_columns(movable=_PLANE),
        calculator,
        temperature=300.0,
        confidence=0.9999,
        magnitude=0.8,
        seed=seed,
    )


def test_a_flat_saddle_point_is_one_event():
    # the curvature of the way is 0.1 eV/Å² at the top: a force of 0.01 eV/Å
    # is left 0.1 Å before it and 0.1 Å behind it
    for seed in (1, 2, 5):  # the searches end on both sides
        catalog = ways(Pass(), seed)
        assert len(catalog.events) == 1
        assert catalog.events["count"][0] >= 10
        assert sum(catalog.outcomes.values()) == catalog.searches
        assert catalog.events["barrier"][0] == pytest.approx(0.025, abs=1e-3)


@pytest.mark.parametrize(("split", "seeds"), [(0.3, (1, 2)), (0.15, (1, 4))])
def test_two_saddle_points_to_the_same_state_are_two_events(split, seeds):
    # of the same height, beside each other: two ways, and twice the rate. With
    # the last seed one search ends within 0.14 Å of the other saddle point
    for seed in seeds:
        catalog = ways(Pass(split), seed)
        assert len(catalog.events) == 2
        places = np.array([s["positions"][0] for s in catalog.saddles]) - 10.0
        assert np.sign(np.sort(places[:, 1])).tolist() == [-1.0, 1.0]
        ends = np.array([p["positions"][0] for p in catalog.products]) - 10.0
        np.testing.assert_allclose(ends[:, 0], 1.0, atol=0.05)
        b = catalog.events["barrier"].to_numpy()
        assert b[1] - b[0] < 1e-3


class Bowl(Calculator):
    """One atom in a harmonic well: no saddle point."""

    cutoff = 0.0
    implemented = frozenset({"energy", "forces"})

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        x = np.asarray(system["positions"]) - 10.0
        return CalculatorResult(energy=float((x * x).sum()), forces=-2.0 * x)


def test_no_saddle_point():
    bowl = atom(10.0, 10.0).with_columns(positions=np.full((1, 3), 10.0))
    catalog = find_events(
        bowl,
        Bowl(),
        temperature=300.0,
        max_searches=3,
        max_steps=5,
        centers=lambda s: np.array([True]),
    )
    assert catalog.outcomes["not converged"] == 3 and len(catalog.events) == 0
    with pytest.raises(CalculationFailed, match="no event out of state 0 within 3"):
        kinetic_monte_carlo(
            bowl, Bowl(), temperature=300.0, steps=2, max_searches=3, max_steps=5
        )
    # a state that does not relax
    with pytest.raises(CalculationFailed, match="did not relax"):
        find_events(
            bowl.with_columns(positions=np.array([[11.0, 10.0, 10.0]])),
            Bowl(),
            temperature=300.0,
            max_steps=1,
        )


def test_the_logs():
    out = io.StringIO()
    catalog = find_events(
        on_surface(_C), MullerBrown(), temperature=1000.0, max_searches=6, log=out
    )
    lines = out.getvalue().splitlines()
    assert lines[0].startswith("# MDAPY") and "events of a state" in lines[0]
    rows = [line for line in lines if not line.startswith("#")]
    assert len(rows) == catalog.searches == 6
    table = np.loadtxt(io.StringIO("\n".join(rows)))
    np.testing.assert_array_equal(table[:, 0], np.arange(1, 7))
    assert table[-1, 6] == catalog.computations
    assert "new event:" in lines[-2]
    out = io.StringIO()
    walked = kinetic_monte_carlo(
        on_surface(_B), MullerBrown(), temperature=1000.0, steps=4, log=out
    )
    lines = out.getvalue().splitlines()
    assert "adaptive kinetic Monte Carlo" in lines[0]
    table = np.loadtxt(
        io.StringIO("\n".join(x for x in lines if not x.startswith("#")))
    )
    np.testing.assert_array_equal(table[:, 0], np.arange(5))
    np.testing.assert_allclose(table[:, 1], walked.times, rtol=1e-6)
    np.testing.assert_allclose(table[:, 2], walked.energies, atol=1e-6)
    np.testing.assert_allclose(table[1:, 3], walked.barriers, atol=1e-6)
    np.testing.assert_array_equal(table[:, 4], walked.states)


def test_no_steps():
    walked = kinetic_monte_carlo(
        on_surface(_B), MullerBrown(), temperature=1000.0, steps=0
    )
    assert walked.times.tolist() == [0.0] and walked.barriers.shape == (0,)
    assert walked.events.dtype == np.int32 and walked.states.dtype == np.int32
    assert len(walked.catalogs) == 1


@pytest.mark.parametrize(
    "options",
    [
        {"temperature": 0.0},
        {"temperature": float("nan")},
        {"temperature": True},
        {"confidence": 1.0},
        {"confidence": 0.0},
        {"radius": -1.0},
        {"magnitude": 0.0},
        {"window": 0.0},
        {"max_barrier": 0.0},
        {"max_searches": 0},
        {"max_searches": 2.0},
        {"prefactor": 0.0},
        {"distance": 0.0},
        {"barrier_difference": 0.0},
        {"max_force": 0.0},
        {"max_steps": 0},
        {"max_step": 0.0},
        {"seed": -1},
        {"seed": True},
        {"centers": np.array([1])},
        {"centers": np.array([False])},
        {"centers": lambda s: np.array([True, True])},
    ],
)
def test_invalid_options(options):
    options = {"temperature": 300.0, "max_searches": 1, **options}
    with pytest.raises(InvalidParameter):
        find_events(on_surface(_B), MullerBrown(), **options)
    if "centers" not in options:
        with pytest.raises(InvalidParameter):
            kinetic_monte_carlo(on_surface(_B), MullerBrown(), steps=1, **options)


def test_invalid_steps_and_calculators():
    for steps in (-1, 1.5, True):
        with pytest.raises(InvalidParameter, match="steps"):
            kinetic_monte_carlo(
                on_surface(_B), MullerBrown(), temperature=300.0, steps=steps
            )
    for calculator in (Energies(), "EAM"):
        with pytest.raises(InvalidParameter, match="energies and forces"):
            find_events(on_surface(_B), calculator, temperature=300.0)
        with pytest.raises(InvalidParameter, match="energies and forces"):
            kinetic_monte_carlo(on_surface(_B), calculator, temperature=300.0, steps=1)
    bare = System(
        table=pl.DataFrame(
            {"positions": [[0.6, 0.03, 0.0]]},
            schema={"positions": pl.Array(pl.Float64, 3)},
        ),
        box=Box(np.eye(3) * 20.0, pbc=False),
    )
    with pytest.raises(MissingProperty):
        find_events(bare, MullerBrown(), temperature=300.0)


def test_held_atoms_are_never_centers():
    copper = EAM.zhou(["Cu"])
    crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(2, 2, 2))
    held = minimize(add_vacancies(crystal, atoms=[0]), copper).system.with_columns(
        movable=np.zeros((31, 3), dtype=bool)
    )
    with pytest.raises(InvalidParameter, match="no atom free"):
        find_events(held, copper, temperature=300.0)
