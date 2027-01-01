# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Free energies of an alloy against its composition, the equilibrium of two of
its phases and the boundary along the temperature: the integrals and the errors with
the runs replaced by solutions in closed form and by the counting of every state
of a lattice, the runs themselves with one element under two names and masses,
crystals that are lost, and refusals."""

import itertools
import math
from dataclasses import replace as changed
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.polynomial import Polynomial

from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM, LennardJones
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.core.threads import CancelToken
from mdapy.elements import atomic_masses
from mdapy.errors import (
    CalculationFailed,
    Cancelled,
    InvalidParameter,
    MissingProperty,
)
from mdapy.properties import _alloy_phases as module
from mdapy.properties.thermodynamics import (
    alloy_free_energy,
    follow_phase_boundary,
)
from mdapy.simulation import minimize

from calculators.eam_files import write_setfl

KB = units.BOLTZMANN
PAIR = ("Cu", "Zn")


# -- the runs replaced by solutions in closed form ------------------------------


class Solution:
    """g(x) = h(x) - T s(x) + kT (x ln x + (1 - x) ln(1 - x)), h and s
    polynomials; m and f at b = 1/kT as in the module."""

    def __init__(self, h, s, noise=(0.0, 0.0, 0.0), seed=0):
        self.h, self.s = Polynomial(h), Polynomial(s)
        self.noise = noise  # of the means of h (eV), x and m
        self.random = np.random.default_rng(seed)
        self.lost = None  # a function of T and x
        self.start = None  # the fraction of the crystal

    def g(self, x, t):
        mixing = sum(y * math.log(y) for y in (x, 1.0 - x) if y > 0.0)
        return float(self.h(x) - t * self.s(x)) + KB * t * mixing

    def m(self, x, t):
        slope = self.h.deriv()(x) - t * self.s.deriv()(x)
        return slope / (KB * t) + np.log(x / (1.0 - x))

    def stiff(self, x, t):
        slope = self.h.deriv(2)(x) - t * self.s.deriv(2)(x)
        return float(slope / (KB * t) + 1.0 / (x * (1.0 - x)))

    def x(self, m, t):
        """Of the stable solutions, m rises with x."""
        low, high = 1e-12, 1.0 - 1e-12
        for _ in range(200):
            middle = 0.5 * (low + high)
            low, high = (middle, high) if self.m(middle, t) < m else (low, middle)
        return 0.5 * (low + high)

    def f(self, x, t):
        return self.g(x, t) / (KB * t) - self.m(x, t) * x

    def perfect(self, t):
        slope = self.h.deriv()(self.start) - t * self.s.deriv()(self.start)
        return SimpleNamespace(excess=float(slope), forward=None, backward=None)

    def sample(self, t, mu, target):
        eh, ex, em = self.noise * self.random.normal(size=3)
        m = mu / (KB * t) if target is None else self.m(target, t) + em
        x = self.x(m, t) if target is None else target
        if self.lost and self.lost(t, x):
            raise module._Lost("its atoms have left their places")
        stiff = self.stiff(x, t)
        if target is None:
            x += ex
        return dict(
            m=m,
            x=x,
            h=float(self.h(x)) + eh,
            noise=np.diag([self.noise[0] ** 2, self.noise[1] ** 2]),
            m_error=self.noise[1] * stiff if target is None else self.noise[2],
            chi=1.0 / stiff,
            unlike=abs(x - self.start) if self.start is not None else 0.0,
            unlike_error=self.noise[1],
        )


CU = build_crystal("fcc", 3.6, elements="Cu", repeat=5)
ZN = build_crystal("bcc", 2.9, elements="Zn", repeat=6)
POTENTIAL = EAM.zhou(["Cu", "Ag"])  # not used with the runs replaced
# an fcc solution with attraction, and a bcc one that is higher in pure copper and
# lower at the middle
ALPHA = ([0.0, -0.40, 0.42], [0.0, 0.0, 0.0])
BETA = ([0.035, -0.62, 0.72], [1.0e-5, 1.0e-5, 0.0])


def replace(monkeypatch, one, two):
    """Every run of the phase with as many atoms as CU is one, the others two."""

    def phase(atoms):
        return one if len(atoms) == len(CU) else two

    def sample(self, atoms, temperature, mu, target=None, perfect=None, places=None):
        values = phase(atoms).sample(temperature, mu, target)
        self.counter.add(self.equilibration + self.duration)
        return module._Point(system=atoms, **values), places

    def perfect(self, crystal, temperature):
        self.counter.add(2 * self.equilibration)
        return phase(crystal).perfect(temperature), crystal

    monkeypatch.setattr(module._Runs, "sample", sample)
    monkeypatch.setattr(module._Runs, "perfect", perfect)


def equilibrium(one, two, t, x1, x2):
    """The fractions and mu of two solutions, by Newton."""
    for _ in range(100):
        r = [two.m(x2, t) - one.m(x1, t), two.f(x2, t) - one.f(x1, t)]
        a, b = one.stiff(x1, t), two.stiff(x2, t)
        step = np.linalg.solve([[-a, b], [x1 * a, -x2 * b]], r)
        x1, x2 = x1 - 0.7 * step[0], x2 - 0.7 * step[1]
    return x1, x2, one.m(x1, t) * KB * t


def solutions(noise=(0.0, 0.0, 0.0), seed=0):
    one, two = Solution(*ALPHA, noise, seed), Solution(*BETA, noise, seed + 1)
    one.start, two.start = 0.0, 1.0
    return one, two


def two_phases(one, two, t=600.0, first=(0.05, 0.1, 0.15, 0.2), **options):
    a = alloy_free_energy(
        CU, POTENTIAL, t, first, elements=PAIR, free_energy=one.g(0.0, t), **options
    )
    b = alloy_free_energy(
        ZN,
        POTENTIAL,
        t,
        (0.9, 0.7, 0.5, 0.3, 0.2, 0.15),
        elements=PAIR,
        free_energy=two.g(1.0, t),
        **options,
    )
    return a, b


@pytest.fixture
def any_elements(monkeypatch):
    """The potential is not asked for its elements where the runs are replaced."""
    monkeypatch.setattr(module, "_check_potential", lambda potential: None)


def test_solutions_in_closed_form(monkeypatch, any_elements):
    """The free energies, whose slope without the ideal part is a line, are exact
    but for the square of the few atoms of the start, and so is the equilibrium."""
    one, two = solutions()
    replace(monkeypatch, one, two)
    seen = []
    a, b = two_phases(one, two, progress=lambda *s: seen.append(s))
    for phase, solution in ((a, one), (b, two)):
        exact = [solution.g(x, 600.0) for x in phase.fractions]
        assert np.allclose(phase.free_energy, exact, atol=1e-5, rtol=0)
        slopes = [solution.m(x, 600.0) * KB * 600 for x in phase.fractions]
        assert np.allclose(phase.chemical_potentials, slopes, atol=1e-9, rtol=0)
        assert np.allclose(phase.enthalpy, solution.h(phase.fractions))
        assert (phase.free_energy_errors == 0).all()
        assert phase.unlike == pytest.approx(0.004, rel=0.1)
        assert len(phase.systems) == len(phase.fractions)
    assert a.elements == PAIR and a.temperature == 600.0 and a.pressure == 0.0
    assert a.crystal is CU
    assert seen[-1][0] == seen[-1][1]

    x1, x2, mu = equilibrium(one, two, 600.0, 0.12, 0.2)
    found = a.crossing(b)
    assert found.chemical_potential == pytest.approx(mu, abs=5e-5)
    assert found.fractions == pytest.approx([x1, x2], abs=1e-4)
    assert found.crystals == (CU, ZN)
    swapped = b.crossing(a)
    assert swapped.chemical_potential == pytest.approx(found.chemical_potential)
    assert swapped.fractions == pytest.approx(found.fractions[::-1])


def test_a_miscibility_gap(monkeypatch, any_elements):
    """The two sides of a regular solution, h = w x (1 - x) + u x: equal at the
    slope u, where ln(x / (1 - x)) = -w (1 - 2 x) / kT."""
    w, u, t = 0.2, 0.3, 700.0
    one, two = (Solution([0.0, w + u, -w], [0.0]) for _ in range(2))
    one.start, two.start = 0.0, 1.0
    # of the three solutions of x at one m, that of each side
    for s, side in ((one, (1e-12, 0.1464)), (two, (0.8536, 1 - 1e-12))):

        def x(m, t, s=s, side=side):
            low, high = side
            for _ in range(100):
                middle = 0.5 * (low + high)
                low, high = (middle, high) if s.m(middle, t) < m else (low, middle)
            return 0.5 * (low + high)

        s.x = x
    replace(monkeypatch, one, two)
    options = dict(elements=PAIR)
    a = alloy_free_energy(CU, POTENTIAL, t, (0.05, 0.1), free_energy=0.0, **options)
    b = alloy_free_energy(ZN, POTENTIAL, t, (0.95, 0.9), free_energy=u, **options)
    found = a.crossing(b)
    low = 0.01
    for _ in range(200):
        low = 1.0 / (1.0 + math.exp(w * (1 - 2 * low) / (KB * t)))
    assert found.chemical_potential == pytest.approx(u, abs=2e-5)
    assert found.fractions == pytest.approx([low, 1 - low], abs=2e-4)

    # below the first point the dilute gas goes on to the pure element
    near = alloy_free_energy(CU, POTENTIAL, 350.0, (0.05,), free_energy=0.0, **options)
    far = alloy_free_energy(ZN, POTENTIAL, 350.0, (0.95,), free_energy=u, **options)
    low = 0.01
    for _ in range(200):
        low = 1.0 / (1.0 + math.exp(w * (1 - 2 * low) / (KB * 350.0)))
    assert low < near.fractions[0]
    assert near.crossing(far).fractions == pytest.approx([low, 1 - low], rel=0.05)


@pytest.mark.parametrize("down", [False, True])
def test_a_boundary_in_closed_form(monkeypatch, any_elements, down):
    """Steps of 50 K, over which the fractions change by a tenth."""
    one, two = solutions()
    replace(monkeypatch, one, two)
    temperatures = np.arange(400.0, 901.0, 50.0)[:: -1 if down else 1]
    exact = np.array([equilibrium(one, two, t, 0.12, 0.2) for t in temperatures])
    found = follow_phase_boundary(
        (CU, ZN, exact[0, 2]), POTENTIAL, temperatures, elements=PAIR
    )
    assert np.array_equal(found.temperatures, temperatures)
    assert np.abs(found.fractions - exact[:, :2]).max() < 3e-4
    assert np.abs(found.chemical_potentials - exact[:, 2]).max() < 2e-4
    assert np.abs(found.corrections[1:]).max() > 1e-6
    assert found.corrections[0] == 0.0
    assert (found.chemical_potential_errors == 0.0).all()


def scatter(found, errors):
    """The spread of repeated results over the mean error each gives."""
    return np.std(found, axis=0, ddof=1) / np.mean(errors, axis=0)


def test_the_errors_are_the_scatter(monkeypatch, any_elements):
    """150 repeats with noise of known size in each run."""
    noise = (2e-4, 3e-4, 0.02)
    temperatures = np.arange(600.0, 801.0, 50.0)
    free, starts, paths = [], [], []
    for k in range(150):
        one, two = solutions(noise, 10 * k)
        replace(monkeypatch, one, two)
        a, b = two_phases(one, two)
        exact = [one.g(x, 600.0) for x in a.fractions]
        free.append((a.free_energy - exact, a.free_energy_errors))
        found = a.crossing(b)
        starts.append(
            (
                [found.chemical_potential, *found.fractions],
                [found.chemical_potential_error, *found.fraction_errors],
            )
        )
        path = follow_phase_boundary(found, POTENTIAL, temperatures)
        paths.append(
            (
                np.column_stack([path.chemical_potentials, path.fractions]),
                np.column_stack([path.chemical_potential_errors, path.fraction_errors]),
            )
        )
    for got in (free, starts, paths):
        ratio = scatter(*zip(*got))
        assert ((0.8 < ratio) & (ratio < 1.2)).all(), ratio


class Lattice:
    """Every state of a 4 x 4 square lattice with the energy w of each pair of
    neighbors that are both B, of those with the order of one checkerboard: a
    crystal ordered at one half."""

    def __init__(self, w, t):
        self.kt = KB * t
        states = np.array(list(itertools.product((0, 1), repeat=16)))
        grid = states.reshape(-1, 4, 4)
        near = sum(grid * np.roll(grid, 1, axis=k) for k in (1, 2))
        board = np.add.outer(range(4), range(4)).ravel() % 2
        self.unlike = (states != board).mean(axis=1)
        kept = self.unlike < 0.5
        self.unlike = self.unlike[kept]
        self.h = w * near.sum(axis=(1, 2))[kept] / 16
        self.x = states.mean(axis=1)[kept]
        self.w = w

    def averages(self, m):
        """f, x, h and the share of wrong atoms."""
        weight = np.exp(-16 * (self.h / self.kt - m * self.x))
        total = weight.sum()
        means = [float(weight @ v / total) for v in (self.x, self.h, self.unlike)]
        return -math.log(total) / 16, *means

    def perfect(self, t):
        return SimpleNamespace(excess=None, forward=4 * self.w, backward=0.0)

    def sample(self, t, mu, target):
        m = mu / self.kt
        if target is not None:
            low, high = -50.0, 50.0
            for _ in range(60):
                m = 0.5 * (low + high)
                low, high = (m, high) if self.averages(m)[1] < target else (low, m)
        _, x, h, unlike = self.averages(m)
        return dict(
            m=m,
            x=x,
            h=h,
            noise=np.zeros((2, 2)),
            m_error=0.0,
            chi=1.0,
            unlike=unlike,
            unlike_error=0.0,
        )


@pytest.mark.parametrize("w, few, error", [(0.14, 6.2e-3, 6e-5), (0.3, 9.2e-6, 2e-6)])
def test_an_ordered_crystal_against_every_state(
    monkeypatch, any_elements, w, few, error
):
    """The chemical potential jumps at one half, the more sharply the fewer atoms are
    in wrong places; what is left is the square of their number."""
    crystal = build_crystal("cscl", 2.9, elements=list(PAIR), repeat=4)
    lattice = Lattice(w=w, t=600.0)
    replace(monkeypatch, lattice, lattice)
    for side in (-1.0, 1.0):
        fractions = 0.5 + side * np.array([0.01, 0.02, 0.04, 0.07, 0.1])
        found = alloy_free_energy(
            crystal, POTENTIAL, 600.0, fractions, elements=PAIR, free_energy=0.0
        )
        assert found.unlike == pytest.approx(few, rel=0.02)
        assert found.exchange_energy == pytest.approx(4 * w)
        exact = []
        for x, mu in zip(found.fractions, found.chemical_potentials):
            m = mu / lattice.kt
            exact.append(lattice.kt * (lattice.averages(m)[0] + m * x))
        assert np.allclose(found.free_energy, exact, atol=error, rtol=0)


@pytest.mark.parametrize("x0, gap", [(0.0, 0.0), (1.0, 0.0), (0.25, 5.0), (0.5, 40.0)])
def test_atoms_that_do_not_feel_each_other(x0, gap):
    """slope and stiff are the derivatives of energy, and the ideal solution is the
    limit of a crystal of one element."""
    ideal = module._Ideal(x0, gap)
    x = np.array([0.05, 0.2, 0.249, 0.251, 0.45, 0.6, 0.95])
    step = 1e-6
    for function, derivative in (("energy", "slope"), ("slope", "stiff")):
        up, down = (getattr(ideal, function)(x + s * step) for s in (1.0, -1.0))
        got = getattr(ideal, derivative)(x)
        assert np.allclose((up - down) / (2 * step), got, rtol=1e-5, atol=1e-6)
    if gap == 0.0:
        assert np.allclose(ideal.slope(x), np.log(x / (1 - x)), rtol=1e-13)
        mixing = x * np.log(x) + (1 - x) * np.log(1 - x)
        assert np.allclose(ideal.energy(x), mixing, rtol=1e-13)


# -- the runs themselves ---------------------------------------------------------


@pytest.fixture(scope="module")
def alike(tmp_path_factory):
    """Copper and gold, both with the functions of copper."""
    folder = tmp_path_factory.mktemp("alike")
    write_setfl(folder / "one", elements=("Cu",))
    lines = (folder / "one").read_text().split("\n")
    head, element, rest = lines[:5], lines[5], [x for x in lines[6:] if x]
    counts = np.cumsum([len(x.split()) for x in rest])
    end = int(np.searchsorted(counts, 2000)) + 1  # of the embedding and the density
    own, pairs = rest[:end], rest[end:]
    head[3] = "2 Cu Au"
    text = [*head, element, *own, element, *own, *pairs, *pairs, *pairs]
    (folder / "two").write_text("\n".join(text) + "\n")
    return EAM(folder / "two")


SHORT = dict(timestep=0.002, equilibration=1.0, duration=4.0, changes_every=5)


def crystal_of(element, potential):
    atoms = build_crystal("fcc", 3.3, elements=element, repeat=4)
    return minimize(atoms, potential, cell="full", max_stress=1e-3).system


def test_one_element_under_two_names(alike):
    """The mixture is ideal, with the slope of the masses, at any fraction; and the
    two sides are one phase, which has no boundary."""
    t, pair = 300.0, ("Cu", "Au")
    kt = KB * t
    copper, gold = atomic_masses(pair)
    mass = 1.5 * kt * math.log(copper / gold)
    ends = [crystal_of(e, alike) for e in pair]
    options = dict(elements=pair, pressure=1.0, **SHORT)
    sides = [
        alloy_free_energy(ends[0], alike, t, (0.1, 0.3), free_energy=-1.0, **options),
        alloy_free_energy(
            ends[1], alike, t, (0.9, 0.7), free_energy=-1.0 + mass, **options
        ),
    ]
    for side in sides:
        x = side.fractions
        slope = kt * np.log(x / (1 - x)) + mass
        off = np.abs(side.chemical_potentials - slope)
        assert (off < 4 * side.chemical_potential_errors + 1e-6).all()
        ideal = -1.0 + mass * x + kt * (x * np.log(x) + (1 - x) * np.log(1 - x))
        off = np.abs(side.free_energy - ideal)
        assert (off < 4 * side.free_energy_errors + 2e-5).all()
        assert (side.free_energy_errors < 1e-3).all()
        # the energy of a pure crystal, as the forces do not know the element
        assert np.ptp(side.enthalpy) < 2e-3
        assert all("velocities" in s.table.columns for s in side.systems)
    both = (sides[0].systems[-1], sides[1].systems[-1], 0.0)
    with pytest.raises(
        CalculationFailed, match="at 300 K the two phases have the same"
    ):
        follow_phase_boundary(both, alike, [t], elements=pair, pressure=1.0, **SHORT)


def test_a_fraction_with_few_atoms(alike):
    atoms = crystal_of("Cu", alike)
    with pytest.warns(UserWarning, match="only 3 atoms of an element"):
        found = alloy_free_energy(
            atoms, alike, 300.0, 0.012, elements=("Cu", "Au"), free_energy=0.0, **SHORT
        )
    assert found.fractions[-1] == pytest.approx(0.012, abs=3e-3)


def test_a_lost_crystal():
    """Body-centered copper turns into the face-centered one."""
    potential = EAM.zhou(["Cu", "Ag"])
    atoms = build_crystal("bcc", 2.87, elements="Cu", repeat=5)
    atoms = minimize(atoms, potential, cell="full", max_stress=1e-3).system
    with pytest.raises(CalculationFailed, match="does not stay at 300 K: its atoms"):
        alloy_free_energy(
            atoms, potential, 300.0, 0.02, elements=("Cu", "Ag"), free_energy=0, **SHORT
        )


def test_what_is_lost():
    """Against the perfect places: atoms that move about them, a drift, atoms that
    cross the box and a box that grows are the same crystal; a box that changes its
    shape and atoms in other places are not."""
    places = module._Places.of(CU)
    assert places.nearest == pytest.approx(3.6 / math.sqrt(2))
    random = np.random.default_rng(1)
    still, cell = places.fractional, places.cell
    frames = [
        ((still + 0.01 * random.normal(size=still.shape) + 0.3 * k) % 1.0, 1.1 * cell)
        for k in range(40)
    ]
    places.check(frames)
    again = module._Places.mean(frames[:1] + [(frames[0][0], cell)])
    again.check(frames[:1])
    longer = cell * np.array([1.1, 1.0, 1.0])
    with pytest.raises(module._Lost, match="changed its shape by 7 %"):
        places.check([(still, longer)])
    with pytest.raises(module._Lost, match="left their places, by 0.1"):
        places.check([(still + 0.015 * random.normal(size=still.shape), cell)])


# -- what ends early ------------------------------------------------------------


def test_a_phase_lost_on_the_way(monkeypatch, any_elements):
    one, two = solutions()
    replace(monkeypatch, one, two)
    options = dict(elements=PAIR, free_energy=0.0)
    one.lost = lambda t, x: x > 0.15
    with pytest.warns(UserWarning, match="does not stay at the fraction 0.2"):
        found = alloy_free_energy(CU, POTENTIAL, 600.0, (0.1, 0.2, 0.3), **options)
    assert found.fractions == pytest.approx([found.unlike, 0.1])
    x1, x2, mu = equilibrium(one, two, 600.0, 0.12, 0.2)
    start = (CU, ZN, mu)
    one.lost = None
    two.lost = lambda t, x: t > 650.0
    with pytest.warns(UserWarning, match="at 700 K the second phase .* at 600 K"):
        path = follow_phase_boundary(start, POTENTIAL, (600, 700, 800), elements=PAIR)
    assert path.temperatures.tolist() == [600.0]
    two.lost = lambda t, x: True
    with pytest.raises(CalculationFailed, match="at 600 K the second phase"):
        follow_phase_boundary(start, POTENTIAL, (600, 700), elements=PAIR)
    # two solutions that become one
    replace(monkeypatch, one, one)
    with pytest.raises(CalculationFailed, match="the same composition"):
        follow_phase_boundary(start, POTENTIAL, (600, 700), elements=PAIR)


def test_no_equilibrium(monkeypatch, any_elements):
    """The message names the phase that ends too early."""
    one, two = solutions()
    replace(monkeypatch, one, two)
    a, b = two_phases(one, two, first=(0.05,))
    with pytest.raises(
        InvalidParameter, match="the first phase does not reach it, give"
    ):
        a.crossing(b)
    with pytest.raises(
        InvalidParameter, match="the second phase does not reach it, give"
    ):
        b.crossing(a)
    low, high = two_phases(one, two, first=(0.05, 0.1, 0.15, 0.2))
    with pytest.raises(InvalidParameter, match="must be an AlloyFreeEnergy"):
        low.crossing("beta")
    for name, other in (("temperature", 601.0), ("pressure", 1.0)):
        with pytest.raises(InvalidParameter, match=f"have the same {name}"):
            low.crossing(changed(high, **{name: other}))
    # one that demixes, whose curve ends at the top of its slope
    x = np.array([0.004, 0.1, 0.5])
    gap = Solution([0.0, 0.5, -0.5], [0.0])
    gap.start = 0.0
    values = dict(
        fractions=x,
        chemical_potentials=np.array([gap.m(v, 600.0) * KB * 600 for v in x]),
        free_energy=np.array([gap.g(v, 600.0) for v in x]),
        chemical_potential_errors=np.zeros(3),
        free_energy_errors=np.zeros(3),
        systems=(CU,) * 3,
    )
    curve = module._Curve.of(changed(low, **values))
    assert curve.unstable
    top = 0.5 - math.sqrt(0.25 - KB * 600 / (2 * 0.5))
    assert curve.x[-1] == pytest.approx(top, abs=2e-3)
    far = changed(high, chemical_potentials=high.chemical_potentials + 1.0)
    with pytest.raises(
        InvalidParameter, match="the first phase does not reach it and demixes"
    ):
        changed(low, **values).crossing(far)


def test_cancelled(monkeypatch, any_elements, alike):
    token = CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        alloy_free_energy(
            CU, alike, 300.0, 0.1, elements=("Cu", "Au"), free_energy=0.0, cancel=token
        )


# -- the free energy given and the start ------------------------------------------


def known(**changes):
    values = dict(
        temperatures=np.array([700.0, 500.0]),
        free_energy=np.array([-1.0, -0.8]),
        pressure=0.0,
        error=0.01,
    )
    return SimpleNamespace(**{**values, **changes})


def test_the_free_energy_given(monkeypatch, any_elements):
    one, _ = solutions()
    replace(monkeypatch, one, one)
    monkeypatch.setattr(module, "FreeEnergyResult", SimpleNamespace)
    options = dict(elements=PAIR)
    got = alloy_free_energy(CU, POTENTIAL, 600.0, 0.1, free_energy=known(), **options)
    plain = alloy_free_energy(CU, POTENTIAL, 600.0, 0.1, free_energy=-0.9, **options)
    assert got.free_energy == pytest.approx(plain.free_energy, abs=1e-12)
    assert got.free_energy_errors == pytest.approx(np.full(2, 0.01))
    for given, message in (
        (known(pressure=1.0), "is at the pressure 1.0, the alloy at 0.0"),
        (known(temperatures=np.array([300.0, 500.0])), "known from 300 to 500 K"),
        ("low", "free_energy must be a number"),
        (math.nan, "free_energy must be a number"),
    ):
        with pytest.raises(InvalidParameter, match=message):
            alloy_free_energy(CU, POTENTIAL, 600.0, 0.1, free_energy=given, **options)


def test_too_many_wrong_atoms(monkeypatch, any_elements):
    """In an ordered crystal before any run at a chemical potential, from the
    virtual changes; in a pure one after fewer and fewer were aimed at."""
    options = dict(elements=PAIR, free_energy=0.0)
    ordered = build_crystal("cscl", 2.9, elements=list(PAIR), repeat=4)
    lattice = Lattice(w=0.07, t=600.0)
    replace(monkeypatch, lattice, lattice)
    with pytest.raises(InvalidParameter, match="about 6.7 % of the atoms"):
        alloy_free_energy(ordered, POTENTIAL, 600.0, 0.45, **options)

    one, _ = solutions()
    replace(monkeypatch, one, one)
    aims = []
    usual = one.sample

    def many(t, mu, target):
        aims.append(mu)
        return usual(t, mu, target) | dict(unlike=many.share)

    one.sample = many
    many.share = 0.05
    with pytest.raises(InvalidParameter, match="5 % of the atoms next to the perfect"):
        alloy_free_energy(CU, POTENTIAL, 600.0, 0.1, **options)
    assert len(aims) == 3 and aims == sorted(aims, reverse=True)


# -- refusals --------------------------------------------------------------------

_OPEN = System(
    CU["positions"], Box(CU.box.matrix, pbc=(True, True, False)), elements="Cu"
)


@pytest.mark.parametrize(
    "changes, message",
    [
        (dict(elements="CuAg"), "elements must be two"),
        (dict(elements=("Cu",)), "elements must be two"),
        (dict(elements=("Cu", "Cu")), "elements must be two"),
        (dict(elements=("Cu", "Q")), "elements must be two"),
        (dict(crystal="fcc"), "crystal must be a System"),
        (dict(crystal=_OPEN), "periodic in every direction"),
        (dict(crystal=build_crystal("fcc", 3.6, elements="Cu", repeat=2)), "at least"),
        (dict(crystal=build_crystal("fcc", 3.6, elements="Al", repeat=5)), "a third"),
        (dict(potential=LennardJones({"Cu": (0.1, 2.3)}, cutoff=5.0)), "an EAM"),
        (dict(temperature=0.0), "temperature"),
        (dict(pressure="high"), "pressure must be one number"),
        (dict(pressure=math.inf), "pressure must be one number"),
        (dict(barostat="cubic"), "barostat must be one of"),
        (dict(timestep=0.0), "timestep"),
        (dict(equilibration=0.1), "equilibration must be at least 200 steps"),
        (dict(duration=0.1), "duration must be at least 200 steps"),
        (dict(changes_every=0), "changes_every"),
        (dict(changes_every=20000), "less than the equilibration"),
        (dict(stiffness=-1.0), "stiffness"),
        (dict(seed=0), "seed"),
        (dict(fractions=[]), "between 0 and 1"),
        (dict(fractions=[0.5, 1.0]), "between 0 and 1"),
        (dict(fractions=[0.5, 0.4]), "in order and to one side"),
        (dict(fractions=[0.005, 0.1]), "at least 0.01 away"),
    ],
)
def test_refusals(changes, message):
    options = dict(
        crystal=CU,
        potential=POTENTIAL,
        temperature=600.0,
        fractions=[0.1],
        elements=("Cu", "Ag"),
        free_energy=-3.5,
    )
    with pytest.raises(InvalidParameter, match=message):
        alloy_free_energy(**{**options, **changes})


def test_a_phase_without_elements():
    with pytest.raises(MissingProperty, match="crystal needs the element column"):
        alloy_free_energy(
            CU.drop("element"),
            POTENTIAL,
            600.0,
            0.1,
            elements=("Cu", "Ag"),
            free_energy=0.0,
        )


def test_refusals_of_a_boundary(monkeypatch, any_elements):
    one, two = solutions()
    replace(monkeypatch, one, two)
    a, b = two_phases(one, two)
    found = a.crossing(b)
    start = (CU, ZN, found.chemical_potential)
    for begin, temperatures, options, message in (
        (found, [], {}, "temperatures must be positive"),
        (found, [600.0, -1.0], {}, "temperatures must be positive"),
        (found, [600.0, 700.0, 650.0], {}, "must rise or fall"),
        (found, [500.0], {}, "first temperature must be that of the equilibrium"),
        (found, [600.0], dict(elements=("Zn", "Cu")), "the equilibrium is of"),
        (found, [600.0], dict(pressure=1.0), "the equilibrium is at 0 GPa"),
        ((CU, ZN), [600.0], dict(elements=PAIR), "coexistence must be"),
        ((CU, ZN, "0"), [600.0], dict(elements=PAIR), "coexistence must be"),
        (start, [600.0], {}, "elements must be given"),
        ((CU, "b", 0.0), [600.0], dict(elements=PAIR), "the second phase must be a"),
    ):
        with pytest.raises(InvalidParameter, match=message):
            follow_phase_boundary(begin, POTENTIAL, temperatures, **options)
    same = follow_phase_boundary(found, POTENTIAL, [600.0], elements=PAIR, pressure=0.0)
    assert same.chemical_potentials == pytest.approx(found.chemical_potential)
    assert same.pressure == 0.0
