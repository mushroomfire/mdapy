# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Monte Carlo of changes of element: the energy change of one against whole
energies, the transition matrix of a batch enumerated for small rings of atoms
with and without constraints, against the exact distribution and against what the
kernel does, with rules that break it to show that the tests see it, ideal
solutions in closed form, and the chemical potential against that of virtual
changes at fixed composition."""

import io
import itertools
import math

import numpy as np
import polars as pl
import pytest

from mdapy.build import build_crystal
from mdapy.calculators import EAM, MIRAP, NEP, LennardJones
from mdapy.core.system import System
from mdapy.core.threads import CancelToken, num_threads
from mdapy.elements import atomic_masses
from mdapy.errors import (
    CalculationFailed,
    Cancelled,
    InvalidParameter,
    MissingProperty,
)
from mdapy.neighbor import NeighborList
from mdapy.properties.thermodynamics import chemical_potential_difference
from mdapy.simulation.monte_carlo import semi_grand_monte_carlo, swap_monte_carlo
from mdapy.simulation.monte_carlo._semi_grand import _Changes, _Ensemble, _turned
from mdapy.units import BOLTZMANN
from simulation.test_swap import alloy, excess, ring
from simulation.test_swap_mirap import FILES, edited, ring_of
from simulation.test_swap_mirap import alloy as three_elements

from calculators.eam_files import write_setfl
from calculators.nep_files import write_nep

_KT = 0.12  # eV, of the rings
_EAMS = ("alloy", "fs", "zhou")
_NEPS = {
    "nep": {"zbl": "typewise"},
    # the reach of a pair depends on its elements
    "nep cutoffs": {"cutoffs": ((3.5, 3.0), (5.0, 4.5)), "zbl": "universal"},
}
_MIRAPS = ("plain", "per_type_cutoffs", "zbl_takeover", "tier_s", "uneven")
_MODELS = (*_EAMS, *_NEPS, *_MIRAPS)


def models(folder, **options):
    """The potentials, by name, and the elements each changes between."""
    out = {"zhou": EAM.zhou(["Cu", "Ni"], **options)}
    for name in ("alloy", "fs"):
        write_setfl(folder / name, fs=name == "fs")
        out[name] = EAM(folder / name, **options)
    for name, form in _NEPS.items():
        out[name] = NEP(write_nep(folder / name.replace(" ", "_"), **form), **options)
    for name in _MIRAPS[:-1]:
        out[name] = MIRAP(FILES / f"{name}.txt", **options)
    out["uneven"] = MIRAP(
        edited(
            "per_type_cutoffs",
            folder / "uneven.txt",
            {"cutoff_per_type": lambda v: [v[0], 5.0, 2.8, 5.2, 4.6, 4.1, 3.9]},
        ),
        **options,
    )
    return out


@pytest.fixture(scope="module")
def potentials(tmp_path_factory):
    return models(tmp_path_factory.mktemp("models"))


def system_of(name, cells, **options):
    if name in _MIRAPS:
        return three_elements(cells, **options), ("Cr", "Co", "Ni")
    return alloy(cells, **options), ("Cu", "Ni")


def chain_of(system, potential, names, *, seed=0, size=None, mask=None):
    neighbors = NeighborList.build(system, potential.cutoff)
    chain = potential._change_chain(system, neighbors, names, mask, seed)
    if size is not None:
        chain.size = size
    return chain


def free(names):
    """Weights without any preference."""
    return [[0.0] * len(names)] * 3


def energy_of(potential, system, chain, names):
    elements = np.array(names, dtype=object)[chain.members]
    return potential.compute(system.with_columns(element=elements)).energy


# -- the energy change ---------------------------------------------------------


@pytest.mark.parametrize("name", _MODELS)
@pytest.mark.parametrize(
    "cells, matrix, pbc",
    [
        ((1, 1, 1), None, (True, True, True)),  # several images of an atom in reach
        ((2, 2, 1), None, (True, True, True)),
        ((3, 3, 3), None, (True, False, False)),
        ((2, 3, 3), [[1, 0, 0], [0.3, 1, 0], [-0.2, 0.25, 1]], (True, True, True)),
    ],
)
def test_one_change_changes_the_whole_energy_by_as_much(
    potentials, name, cells, matrix, pbc
):
    potential = potentials[name]
    matrix = None if matrix is None else np.array(matrix, dtype=float)
    system, names = system_of(name, cells, seed=3, shake=0.2, matrix=matrix, pbc=pbc)
    before = potential.compute(system).energy
    seen = 0
    for seed in range(12):
        chain = chain_of(system, potential, names, seed=seed, size=1)
        assert chain.energy() == pytest.approx(before, abs=1e-9)
        # so hot that all go; a second starts from what the first left
        assert chain.run(1, 0, 1e9, *free(names))[:3] == (1, 1, 1)
        one = energy_of(potential, system, chain, names) - before
        counts = chain.run(1, 1, 1e9, *free(names))
        both = energy_of(potential, system, chain, names) - before
        assert counts[3] == pytest.approx(both - one, abs=1e-9)
        seen += abs(one) > 1e-3
    assert seen >= 6


@pytest.mark.parametrize("name", ["fs", "nep cutoffs", "uneven"])
def test_the_changes_of_a_batch_add_up(potentials, name):
    system, names = system_of(name, (10, 10, 10), seed=1)
    potential = potentials[name]
    chain = chain_of(system, potential, names, size=60)
    energy = chain.energy()
    for batch in range(5):
        _, attempted, accepted, change = chain.run(1, batch, 0.3, *free(names))
        assert 5 < attempted < 60 and accepted > 0
        # what is kept follows the changes: computed again it is the same
        now = energy_of(potential, system, chain, names)
        assert energy + change == pytest.approx(now, abs=1e-8)
        assert chain.energy() == pytest.approx(now, abs=1e-8)
        members = chain.members
        assert (chain.numbers == np.bincount(members, minlength=len(names))).all()
        energy = now


# -- the distribution ----------------------------------------------------------


class ExactChanges:
    """Every choice of the elements of a small system, its exact weight, and the
    transition matrix of a batch drawn as the kernel draws it, from every draw and
    every outcome of its decisions.

    Rules that break it: claims "atoms", only the atom itself, which forgets the
    density at an atom between two; numbers "stale", those before the batch for
    all of its decisions."""

    def __init__(self, system, potential, names, gains, stiffness, targets, kt=_KT):
        self.n, self.q, self.kt, self.names = len(system), len(names), kt, names
        self.weights = [list(map(float, w)) for w in (gains, stiffness, targets)]
        self.states = list(itertools.product(range(self.q), repeat=self.n))
        self.index = {s: k for k, s in enumerate(self.states)}
        self.energies = np.array(
            [
                potential.compute(
                    system.with_columns(element=[names[t] for t in s])
                ).energy
                for s in self.states
            ]
        )
        self.numbers = np.array([np.bincount(s, minlength=self.q) for s in self.states])
        gains, stiffness, targets = map(np.array, self.weights)
        whole = (
            self.energies
            - self.numbers @ gains
            + (self.numbers - targets) ** 2 @ stiffness
        )
        weights = np.exp(-(whole - whole.min()) / kt)
        self.exact = weights / weights.sum()
        rows = NeighborList.build(system, potential.cutoff)
        self.around = [
            {i, *rows.j[rows.offsets[i] : rows.offsets[i + 1]].tolist()}
            for i in range(self.n)
        ]

    def matrix(self, size, *, claims="around", numbers="now"):
        gains, k, t = self.weights
        out = np.zeros((len(self.states),) * 2)
        claimed = self.around if claims == "around" else [{i} for i in range(self.n)]
        steps = list(itertools.product(range(1, self.q), repeat=size))
        chance = 1.0 / (self.n**size * len(steps))
        for places in itertools.product(range(self.n), repeat=size):
            kept = [
                i
                for i, x in enumerate(places)
                if not any(claimed[x] & claimed[y] for y in places[:i])
            ]
            for step, (row, state) in itertools.product(steps, enumerate(self.states)):
                outcomes = [(chance, state)]
                for i in kept:
                    x, a = places[i], state[places[i]]
                    b = (a + step[i]) % self.q
                    # from the state before the batch, as the kernel has it
                    alone = self.index[(*state[:x], b, *state[x + 1 :])]
                    rise = self.energies[alone] - self.energies[row]
                    rise -= gains[b] - gains[a]
                    new = []
                    for weight, s in outcomes:
                        n = state if numbers == "stale" else s
                        held = k[b] * (2.0 * (n.count(b) - t[b]) + 1.0)
                        held -= k[a] * (2.0 * (n.count(a) - t[a]) - 1.0)
                        go = min(1.0, math.exp(-(rise + held) / self.kt))
                        new.append((weight * go, (*s[:x], b, *s[x + 1 :])))
                        new.append((weight * (1.0 - go), s))
                    outcomes = new
                for weight, s in outcomes:
                    out[row, self.index[s]] += weight
        return out

    def drift(self, matrix):
        """How far a step takes the exact distribution from itself: half the sum
        of the differences."""
        return 0.5 * np.abs(self.exact @ matrix - self.exact).sum()

    def transitions(self, chain, batches):
        powers = self.q ** np.arange(self.n)[::-1]
        counts = np.zeros((len(self.states),) * 2)
        now = int(chain.members @ powers)
        for batch in range(batches):
            chain.run(1, batch, self.kt, *self.weights)
            new = int(chain.members @ powers)
            counts[now, new] += 1
            now = new
        return counts


def exact_two(potential, held):
    """Copper and nickel: gains that leave both, and nickel held or not."""
    system = ring((5, 2))
    names = ("Cu", "Ni")
    apart = potential.compute(system.with_columns(element="Ni")).energy
    apart -= potential.compute(system.with_columns(element="Cu")).energy
    gains = [0.0, apart / len(system) + 0.03]
    return system, ExactChanges(
        system, potential, names, gains, [0.0, 0.05 if held else 0.0], [0.0, 2.4]
    )


@pytest.mark.parametrize("held", [False, True])
def test_the_rule_keeps_the_distribution(potentials, held):
    """Three changes a batch, so that one that is dropped can stand between two
    others."""
    _, exact = exact_two(potentials["fs"], held)
    for size in (1, 2, 3):
        matrix = exact.matrix(size)
        np.testing.assert_allclose(matrix.sum(axis=1), 1.0, rtol=1e-11)
        assert exact.drift(matrix) < 1e-13
    assert exact.drift(exact.matrix(2, claims="atoms")) > 1e-5
    if held:
        assert exact.drift(exact.matrix(2, numbers="stale")) > 1e-4


def three_held(system, potential):
    """Three elements, two of them held."""
    names = ("Cu", "Ni", "Co")
    alone = [
        potential.compute(system.with_columns(element=e)).energy / len(system)
        for e in names
    ]
    return ExactChanges(
        system, potential, names, np.subtract(alone, alone[0]),
        [0.0, 0.04, 0.07], [0.0, 1.5, 2.0],
    )  # fmt: skip


def test_the_rule_with_two_constraints():
    system = ring((4, 2))
    zhou = EAM.zhou(["Cu", "Ni", "Co"])
    exact = three_held(system, zhou)
    assert exact.exact.max() < 0.2
    assert exact.drift(exact.matrix(2)) < 1e-13


@pytest.mark.parametrize("held", [False, True])
def test_the_kernel_makes_the_transitions_of_the_rule(potentials, held):
    """100000 batches of three changes, each transition counted, against the
    enumerated matrix."""
    system, exact = exact_two(potentials["fs"], held)
    chain = chain_of(system, potentials["fs"], exact.names, seed=11, size=3)
    away = excess(exact.transitions(chain, 100_000), exact.matrix(3))
    print("excess of chi squared, in its standard deviations:", away)
    assert away < 4.5
    if held:  # the same count of a rule that breaks it
        steps = np.cumsum(exact.matrix(3, numbers="stale"), axis=1)
        counts, now = np.zeros_like(steps), 0
        for u in np.random.default_rng(1).random(100_000):
            new = min(int(np.searchsorted(steps[now], u)), len(steps) - 1)
            counts[now, new] += 1
            now = new
        assert excess(counts, exact.matrix(3)) > 9.0


def test_the_kernel_with_two_constraints():
    system = ring((3, 2))
    zhou = EAM.zhou(["Cu", "Ni", "Co"])
    exact = three_held(system, zhou)
    chain = chain_of(system, zhou, exact.names, seed=5, size=2)
    away = excess(exact.transitions(chain, 100_000), exact.matrix(2))
    print("excess of chi squared, in its standard deviations:", away)
    assert away < 4.5


def test_the_kernel_with_mirap(tmp_path):
    potential = MIRAP(ring_of(tmp_path)[1])
    system = ring((5, 2)).with_columns(element="Cr")
    names = ("Cr", "Co")
    alone = [potential.compute(system.with_columns(element=e)).energy for e in names]
    exact = ExactChanges(
        system, potential, names, [0.0, (alone[1] - alone[0]) / len(system)],
        [0.0, 0.8], [0.0, 3.0], kt=4.0,  # the energies of the model spread by 40 eV
    )  # fmt: skip
    assert exact.exact.max() < 0.2
    chain = chain_of(system, potential, names, seed=5, size=3)
    away = excess(exact.transitions(chain, 50_000), exact.matrix(3))
    print("excess of chi squared, in its standard deviations:", away)
    assert away < 4.5


# -- ideal solutions -------------------------------------------------------------


def equal_elements(path, names):
    """An EAM file of elements alike in all but the name, without energy."""
    zeros = "\n".join(["0.0"] * 400)
    numbers = {"Cu": 29, "Ni": 28, "Au": 79}
    text = f"equal\n\n\n{len(names)} {' '.join(names)}\n400 0.1 400 0.01 3.5\n"
    for e in names:
        text += f"{numbers[e]} {atomic_masses([e])[0]} 3.6 fcc\n{zeros}\n{zeros}\n"
    pairs = len(names) * (len(names) + 1) // 2
    path.write_text(text + f"{zeros}\n" * pairs)
    return EAM(path)


def in_errors(value, exact, error):
    print(f"{value:.6g}, exact {exact:.6g}, error {error:.2g}")
    return abs(value - exact) / error


def test_an_ideal_solution(tmp_path):
    """The fractions of three elements of different masses are in proportion to
    m^(3/2) exp(mu / kT), and the numbers scatter as a multinomial; atoms of the
    mask alone change, the others stay."""
    potential = equal_elements(tmp_path / "equal", ("Cu", "Ni", "Au"))
    crystal = build_crystal("fcc", 3.7, elements="Cu", repeat=(6, 6, 6))
    mask = np.arange(len(crystal)) % 4 != 0
    potentials = {"Au": -0.2, "Cu": 0.0, "Ni": 0.05}
    result = semi_grand_monte_carlo(
        crystal, potential, temperature=1000.0, changes=2_000_000,
        chemical_potentials=potentials, mask=mask, equilibration=20_000,
        record_every=4_000, seed=3,
    )  # fmt: skip
    kt = BOLTZMANN * 1000.0
    weights = atomic_masses(list(potentials)) ** 1.5
    weights = weights * np.exp(np.array(list(potentials.values())) / kt)
    exact = dict(zip(potentials, weights / weights.sum()))
    places = int(mask.sum())
    for e, x in exact.items():
        assert in_errors(result.fractions[e], x, result.fraction_errors[e]) < 5
        n = result.records.filter(pl.col("drawn") > 20_000)[f"n_{e}"].to_numpy()
        assert n.var() == pytest.approx(places * x * (1 - x), rel=0.25)
        assert result.fraction_errors[e] < 0.004
    assert result.measured_chemical_potentials is None
    assert result.chemical_potential_errors is None
    after = result.system["element"]
    assert (after[~mask] == "Cu").all() and set(after[mask]) == {"Cu", "Ni", "Au"}


def test_an_ideal_solution_held(tmp_path):
    """The distribution of the number with a constraint, summed exactly; the
    chemical potential measured is that of the fraction found, however wrong the
    one given."""
    potential = equal_elements(tmp_path / "equal", ("Cu", "Au"))
    crystal = build_crystal("fcc", 3.7, elements="Cu", repeat=(6, 6, 6))
    size, kt = len(crystal), BOLTZMANN * 1000.0
    given, stiffness, target = 0.1, 0.5, 0.3
    result = semi_grand_monte_carlo(
        crystal, potential, temperature=1000.0, changes=1_500_000,
        chemical_potentials={"Cu": 0.0, "Au": given}, fractions={"Au": target},
        stiffness=stiffness, equilibration=20_000, record_every=3_000, seed=4,
    )  # fmt: skip
    copper, gold = atomic_masses(["Cu", "Au"])
    n = np.arange(size + 1)
    states = np.array([-math.lgamma(k + 1) - math.lgamma(size - k + 1) for k in n])
    states += n * (given / kt + 1.5 * math.log(gold / copper))
    states -= size * stiffness * (n / size - target) ** 2 / kt
    chances = np.exp(states - states.max())
    chances /= chances.sum()
    mean = float(chances @ n)
    assert in_errors(result.fractions["Au"], mean / size, result.fraction_errors["Au"]) < 5  # fmt: skip
    late = result.records.filter(pl.col("drawn") > 20_000)["n_Au"].to_numpy()
    assert late.var() == pytest.approx(chances @ (n - mean) ** 2, rel=0.25)
    x = mean / size
    assert abs(x - target) > 0.05
    exact = kt * (math.log(x / (1 - x)) - 1.5 * math.log(gold / copper))
    measured = result.measured_chemical_potentials
    error = result.chemical_potential_errors
    assert measured["Cu"] == 0.0 and error["Cu"] == 0.0
    assert in_errors(measured["Au"], exact, error["Au"]) < 5 and error["Au"] < 2e-3
    acting = given - 2 * stiffness * (result.records["n_Au"] / size - target)
    np.testing.assert_allclose(result.records["mu_Au"], acting, rtol=1e-12)


# -- the chemical potential ------------------------------------------------------


@pytest.mark.long_dynamics
def test_the_chemical_potential_of_virtual_changes(potentials):
    """On a rigid lattice: a run at the chemical potential measured with a
    constraint finds the same fraction without one, and virtual changes at this
    fraction, with swaps, the same chemical potential."""
    potential = potentials["alloy"]
    temperature, kt = 1200.0, BOLTZMANN * 1200.0
    system = alloy((6, 6, 6), seed=1, shake=0.05)
    size = len(system)
    options = {
        "temperature": temperature, "record_every": 2_000, "equilibration": 100_000
    }  # fmt: skip
    held = semi_grand_monte_carlo(
        system, potential, changes=3_000_000, stiffness=2.0, seed=1,
        chemical_potentials={"Cu": 0.0, "Ni": 0.0}, fractions={"Ni": 0.4}, **options,
    )  # fmt: skip
    mu = held.measured_chemical_potentials["Ni"]
    open_ = semi_grand_monte_carlo(
        held.system, potential, changes=6_000_000, seed=2,
        chemical_potentials={"Cu": 0.0, "Ni": mu}, **options,
    )  # fmt: skip
    # the slope of the chemical potential, from the fluctuations of the number
    n = open_.records.filter(pl.col("drawn") > 100_000)["n_Ni"].to_numpy()
    slope = kt * size / n.var()
    x = open_.fractions["Ni"]
    open_error = slope * open_.fraction_errors["Ni"]
    found = mu + slope * (x - held.fractions["Ni"])
    error = math.hypot(open_error, held.chemical_potential_errors["Ni"])
    assert in_errors(found, mu, error) < 5
    assert error < 2e-3
    kinds = np.zeros(size, dtype=bool)
    kinds[np.random.default_rng(0).permutation(size)[: round(x * size)]] = True
    state = system.with_columns(element=np.where(kinds, "Ni", "Cu"))
    frames = []
    for k in range(60):
        state = swap_monte_carlo(
            state, potential, temperature=temperature, swaps=8_000, seed=k
        ).system
        frames.append(state)
    virtual = chemical_potential_difference(
        frames[10:], potential, ("Cu", "Ni"), temperature
    )
    y = virtual.fraction
    whole = virtual.excess + kt * math.log(y / (1 - y)) + slope * (x - y)
    error = math.hypot(virtual.error, open_error)
    assert in_errors(whole, mu, error) < 5
    assert error < 3e-3
    assert abs(mu) > 0.1


# -- the function ----------------------------------------------------------------


def test_what_the_result_holds(potentials):
    potential = potentials["alloy"]
    system = alloy((12, 12, 12), seed=2)
    size = len(system)
    nickel = system["element"] == "Ni"
    system = system.with_columns(
        type=np.where(nickel, 5, 3), mass=np.where(nickel, 60.0, 20.0),
        charge=np.arange(size) * 0.1,
        velocities=np.random.default_rng(0).normal(size=(size, 3)),
        forces=np.ones((size, 3)),
    ).with_info(note="kept", stress=np.eye(3))  # fmt: skip
    m, v = system["mass"], system["velocities"]
    v = v - (m @ v) / m.sum()
    system = system.with_columns(velocities=v)
    shown = []
    result = semi_grand_monte_carlo(
        system, potential, temperature=900.0, changes=60_000,
        chemical_potentials={"Ni": -1.0, "Cu": 0.0}, record_every=20_000,
        progress=lambda done, total: shown.append((done, total)),
    )  # fmt: skip
    records = result.records
    assert records.columns == [
        "drawn", "attempted", "accepted", "energy", "n_Ni", "n_Cu"
    ]  # fmt: skip
    assert records["drawn"][0] == 0 and records["energy"][0] == pytest.approx(
        potential.compute(system).energy, abs=1e-8
    )
    assert (records["n_Ni"] + records["n_Cu"] == size).all()
    assert result.drawn == records["drawn"][-1] >= 60_000
    assert result.attempted == records["attempted"][-1]
    assert 0.4 < result.attempted / result.drawn < 0.65
    assert result.acceptance == result.accepted / result.attempted
    assert shown[-1] == (result.drawn, result.drawn)
    assert result.chemical_potentials == {"Ni": -1.0, "Cu": 0.0}
    assert result.temperature == 900.0
    assert all(math.isnan(e) for e in result.fraction_errors.values())
    late = records["n_Ni"][1:].to_numpy() / size
    assert result.fractions["Ni"] == pytest.approx(late.mean(), rel=1e-12)
    end = result.system
    assert end.info == {"note": "kept", "energy": records["energy"][-1]}
    assert potential.compute(end).energy == pytest.approx(end.info["energy"], abs=1e-8)
    assert "forces" not in end.table.columns
    now = end["element"] == "Ni"
    assert now.sum() == records["n_Ni"][-1] and (now != nickel).sum() > 100
    np.testing.assert_array_equal(end["type"], np.where(now, 5, 3))
    np.testing.assert_array_equal(end["mass"], np.where(now, 60.0, 20.0))
    np.testing.assert_array_equal(end["positions"], system["positions"])
    np.testing.assert_array_equal(end["charge"], system["charge"])
    new, w = end["mass"], end["velocities"]
    assert np.abs(new @ w).max() < 1e-9
    assert new @ (w**2) == pytest.approx(m @ (v**2), rel=1e-12) or (
        (new[:, None] * w**2).sum() == pytest.approx((m[:, None] * v**2).sum())
    )


def test_elements_without_atoms(potentials):
    """An element that the system does not have yet takes the lowest type that is
    free and its standard mass; atoms of an element left out stay."""
    potential = potentials["plain"]
    system = three_elements((4, 4, 4), seed=2)
    kinds = np.where(system["element"] == "Cr", "Cr", "Co")
    system = system.with_columns(
        element=kinds, type=np.where(kinds == "Cr", 2, 1),
        mass=np.where(kinds == "Cr", 52.0, 59.0),
    )  # fmt: skip
    result = semi_grand_monte_carlo(
        system, potential, temperature=3000.0, changes=3_000,
        chemical_potentials={"Co": 0.0, "Ni": 0.0},
    )  # fmt: skip
    end = result.system
    chromium, nickel = end["element"] == "Cr", end["element"] == "Ni"
    np.testing.assert_array_equal(chromium, kinds == "Cr")
    assert nickel.sum() > 10
    assert set(end["type"][nickel]) == {3}
    np.testing.assert_allclose(end["mass"][nickel], atomic_masses(["Ni"])[0])
    assert result.records["n_Co"][0] == (~chromium).sum()
    assert potential.compute(end).energy == pytest.approx(end.info["energy"], abs=1e-8)


def test_velocities_of_new_masses():
    """The kinetic energy and a momentum of zero stay, the way back leads back,
    and a drift keeps its share of the kinetic energy; of held atoms each keeps
    its own."""
    rng = np.random.default_rng(1)
    m, new = rng.choice([1.0, 9.0, 30.0], (2, 50))
    v = rng.normal(size=(50, 3)) + [0.3, 0.0, -0.1]
    w = _turned(v, m, new)
    twice = m @ (v**2)
    assert (new[:, None] * w**2).sum() == pytest.approx(twice.sum(), rel=1e-13)
    np.testing.assert_allclose(_turned(w, new, m), v, atol=1e-13)
    drift, after = (m @ v) / m.sum(), (new @ w) / new.sum()
    np.testing.assert_allclose(m.sum() * drift**2, new.sum() * after**2, rtol=1e-12)
    still = v - drift
    assert np.abs(new @ _turned(still, m, new)).max() < 1e-12
    np.testing.assert_allclose(_turned(v, m, m), v, atol=1e-13)
    np.testing.assert_allclose(
        new[:, None] * _turned(v, m, new, free=False) ** 2, m[:, None] * v**2
    )


@pytest.mark.parametrize("name", ["fs", "nep", "tier_s"])
def test_the_same_for_any_number_of_threads(potentials, name):
    system, names = system_of(name, (10, 10, 10), seed=4)
    results = []
    for threads, seed in ((1, 9), (2, 9), (4, 9), (4, 10)):
        with num_threads(threads):
            results.append(
                semi_grand_monte_carlo(
                    system, potentials[name], temperature=1500.0, changes=2_000,
                    chemical_potentials=dict.fromkeys(names, 0.0), seed=seed,
                    fractions={names[0]: 0.3}, stiffness=2.0, record_every=500,
                )
            )  # fmt: skip
    for other in results[1:3]:
        assert other.records.equals(results[0].records)
        assert other.system.table.equals(results[0].system.table)
    assert not results[3].system.table.equals(results[0].system.table)


def test_log(potentials):
    stream = io.StringIO()
    result = semi_grand_monte_carlo(
        alloy((3, 3, 3)), potentials["alloy"], temperature=500.0, changes=300,
        chemical_potentials={"Cu": 0.0, "Ni": 0.1}, fractions={"Ni": 0.5},
        stiffness=1.0, log=stream,
    )  # fmt: skip
    text = stream.getvalue()
    assert "Monte Carlo of changes of element" in text
    assert "Ni 0.5 held with 1.0 eV per atom" in text
    table = np.loadtxt(io.StringIO(text))
    np.testing.assert_array_equal(table[:, 0], result.records["drawn"])
    np.testing.assert_array_equal(table[:, 5], result.records["n_Ni"])
    np.testing.assert_allclose(table[:, 6], result.records["mu_Ni"], atol=1e-6)


def test_cancel(potentials):
    system = alloy((12, 12, 12))
    options = {"temperature": 500.0, "chemical_potentials": {"Cu": 0.0, "Ni": 0.0}}
    token = CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        semi_grand_monte_carlo(
            system, potentials["alloy"], changes=10_000, cancel=token, **options
        )


_GIVEN = {
    "temperature": 300.0,
    "changes": 10,
    "chemical_potentials": {"Cu": 0.0, "Ni": 0.0},
}


class OnGpu:
    """The chain of the GPU as Python sees it, computed on the processor: no
    progress and no cancelling within a run."""

    def __init__(self, chain=None):
        self.chain, self.runs = chain, []

    def run(self, batches, first, *rest):
        self.runs.append((batches, first))
        return self.chain.run(batches, first, *rest)

    def place_atoms(self, *given):
        self.given = given


def test_the_batches_given_to_the_gpu(potentials, monkeypatch):
    """Split so that a run can be stopped, they are those of the processor."""
    potential, (system, names) = potentials["fs"], system_of("fs", (4, 4, 4), seed=1)
    ensemble = _Ensemble.of({"Cu": 0.0, "Ni": 0.1}, {"Cu": 0.5}, 2.0)
    chain = chain_of(system, potential, names, seed=3, size=2)
    expected = _Changes(potential, system, ensemble, None, 3).advance(
        chain, 12_000, 900.0
    )
    monkeypatch.setattr(potential, "device", "cuda", raising=False)
    changes = _Changes(potential, system, ensemble, None, 3)
    gpu = OnGpu(chain_of(system, potential, names, seed=3, size=2))
    seen = []
    counts = changes.advance(gpu, 12_000, 900.0, lambda *done: seen.append(done))
    assert gpu.runs == [(5000, 0), (5000, 5000), (2000, 10_000)]
    assert seen == [(5000, 12_000), (10_000, 12_000), (12_000, 12_000)]
    assert counts[:3] == expected[:3]
    assert counts[3] == pytest.approx(expected[3], abs=1e-9)
    assert (gpu.chain.members == chain.members).all()
    token = CancelToken()
    with pytest.raises(Cancelled):
        changes.advance(gpu, 20_000, 900.0, lambda *_: token.cancel(), token)

    # in the dynamics one chain is used again while its model keeps the same
    # elements, and a restart leaves it out
    kept = [()]
    monkeypatch.setattr(
        type(potential), "_change_chain_on_device", lambda self, *_: OnGpu()
    )
    monkeypatch.setattr(
        type(potential), "_change_species", lambda self, *_: ("species", kept[0])
    )
    box = ("h", "lo", "pbc")
    placed = changes.chain_on_device("atoms", "list", box, system)
    assert placed.given == ("atoms", "list", box, "species", None)
    assert changes.chain_on_device("atoms", "list", box, system) is placed
    kept[0] = (1, 2)
    assert changes.chain_on_device("atoms", "list", box, system) is not placed
    assert changes.__getstate__()["_Changes__placed"] is None


@pytest.mark.parametrize(
    "options, message",
    [
        ({"temperature": 0.0}, "temperature"),
        ({"changes": 0}, "changes"),
        ({"record_every": 0}, "record_every"),
        ({"equilibration": -1}, "equilibration"),
        ({"equilibration": 10}, "less than changes"),
        ({"seed": -1}, "seed"),
        ({"seed": 2**64}, "seed"),
        ({"mask": np.ones(3, dtype=bool)}, "mask"),
        ({"mask": np.zeros(108, dtype=bool)}, "may change its element"),
        ({"chemical_potentials": [("Cu", 0.0)]}, "number for each element"),
        ({"chemical_potentials": {"Cu": 0.0}}, "at least two"),
        ({"chemical_potentials": {"Cu": 0.0, "Xx": 0.0}}, "not an element"),
        ({"chemical_potentials": {"Cu": 0.0, "Ni": "a"}}, "finite number for Ni"),
        ({"chemical_potentials": {"Cu": 0.0, "Ni": math.nan}}, "finite number"),
        ({"chemical_potentials": {"Cu": 0.0, "Co": 0.0}}, "no parameters for"),
        ({"stiffness": 1.0}, "needs the fractions"),
        ({"fractions": {"Ni": 0.5}}, "need a stiffness"),
        ({"fractions": {"Ni": 0.5}, "stiffness": 0.0}, "stiffness"),
        ({"fractions": {}, "stiffness": 1.0}, "fractions must be of"),
        ({"fractions": {"Co": 0.5}, "stiffness": 1.0}, "fractions must be of"),
        ({"fractions": {"Cu": 0.5, "Ni": 0.5}, "stiffness": 1.0}, "one element"),
        ({"fractions": {"Ni": 1.5}, "stiffness": 1.0}, "from 0 to 1"),
    ],
)
def test_invalid_options(potentials, options, message):
    with pytest.raises(InvalidParameter, match=message):
        semi_grand_monte_carlo(
            alloy((3, 3, 3)), potentials["alloy"], **_GIVEN | options
        )


def test_potentials_and_systems_refused(potentials):
    system = alloy((3, 3, 3))
    potential = potentials["alloy"]
    for refused, message in (
        (LennardJones([0.1, 2.5], 5.0), "an EAM, a NEP or a MIRAP .*, not Lennard"),
        (potential.average([0.5, 0.5]), "average"),
        (MIRAP(FILES / "experts.txt"), "experts"),
        (MIRAP(FILES / "one_message.txt"), "message"),
    ):
        with pytest.raises(InvalidParameter, match=message):
            semi_grand_monte_carlo(system, refused, **_GIVEN)
    with pytest.raises(MissingProperty, match="element"):
        semi_grand_monte_carlo(
            System(box=system.box, positions=system["positions"]), potential, **_GIVEN
        )
    for column in ("mass", "type"):
        values = np.arange(len(system)) + 1
        with pytest.raises(InvalidParameter, match=f"more than one {column}"):
            semi_grand_monte_carlo(
                system.with_columns(**{column: values}), potential, **_GIVEN
            )
    x = system["positions"].copy()
    x[1] = x[0]
    with pytest.raises(CalculationFailed, match="not finite"):
        semi_grand_monte_carlo(system.with_columns(positions=x), potential, **_GIVEN)


def test_the_kernel_checks_what_it_is_given(potentials):
    system, potential = alloy((3, 3, 3)), potentials["alloy"]
    chain = chain_of(system, potential, ("Cu", "Ni"))
    with pytest.raises(ValueError, match="batch"):
        chain.size = 0
    with pytest.raises(ValueError, match="temperature"):
        chain.run(1, 0, 0.0, *free(("Cu", "Ni")))
    with pytest.raises(ValueError, match="weight"):
        chain.run(1, 0, 1.0, [0.0], [0.0, 0.0], [0.0, 0.0])
    for names in (("Cu",), ("Cu", "Cu")):
        with pytest.raises(ValueError, match="species"):
            chain_of(system, potential, names)
    with pytest.raises(ValueError, match="may change"):
        chain_of(system, potential, ("Cu", "Ni"), mask=np.zeros(108, dtype=bool))


def test_tables_of_names_that_are_no_elements(tmp_path):
    """A file whose first name is no element: the others are still found where they
    are in its tables."""
    whole = EAM.zhou(["Al", "Cu", "Ni"])
    whole.write(tmp_path / "three")
    lines = (tmp_path / "three").read_text().split("\n")
    lines[3] = lines[3].replace("Al", "Qq")
    (tmp_path / "named").write_text("\n".join(lines))
    named = EAM(tmp_path / "named")
    assert named.elements == ("Cu", "Ni")
    system, names = system_of("zhou", (3, 3, 3), seed=1)
    chains = [chain_of(system, p, names, seed=2) for p in (whole, named)]
    one, two = (c.run(20, 0, 0.1, *free(names)) for c in chains)
    assert one[2] > 0 and one == pytest.approx(two, abs=1e-9)
    neighbors = NeighborList.build(system, whole.cutoff)
    those = np.arange(5)
    a, b = (p._element_changes(system, neighbors, names, those) for p in (whole, named))
    np.testing.assert_allclose(a, b, atol=1e-9)
