# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Monte Carlo of swaps: the energy change of a swap against whole energies,
the transition matrix of a batch enumerated for small rings of atoms against
Boltzmann's distribution and against what the kernel does, with rules that
break the balance to show that the tests see it, and the order of a square
lattice against Onsager's energy."""

import io
import itertools
import math

import numpy as np
import polars as pl
import pytest

import mdapy
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM, LennardJones
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.core.threads import CancelToken, num_threads
from mdapy.errors import (
    CalculationFailed,
    Cancelled,
    InvalidParameter,
    MissingProperty,
)
from mdapy.neighbor import NeighborList
from mdapy.simulation.monte_carlo import swap_monte_carlo
from mdapy.simulation.monte_carlo._swap import _Swaps
from mdapy.units import BOLTZMANN

from calculators.eam_files import write_setfl

_KT = 0.12  # eV, of the rings


@pytest.fixture(scope="module")
def potentials(tmp_path_factory):
    """Copper and nickel, eam/alloy and eam/fs, of smooth functions."""
    folder = tmp_path_factory.mktemp("eam")
    out = {}
    for name, fs in (("alloy", False), ("fs", True)):
        write_setfl(folder / name, fs=fs)
        out[name] = EAM(folder / name)
    return out


def alloy(cells, seed=0, shake=0.1, matrix=None, pbc=(True, True, True)):
    system = random_alloy(
        build_crystal("fcc", 3.6, repeat=cells), {"Cu": 0.6, "Ni": 0.4}, seed=seed
    )
    x = system["positions"] + np.random.default_rng(seed).normal(
        scale=shake, size=(len(system), 3)
    )
    box = system.box.matrix if matrix is None else system.box.matrix @ matrix
    if matrix is not None:
        x = x @ matrix
    return System(box=Box(box, pbc=pbc), positions=x, elements=system["element"])


def chain_of(
    system, potential, *, seed=0, size=None, pairs=None, mask=None, max_distance=None
):
    chain = _Swaps(potential, system, pairs, mask, seed, max_distance).chain(
        system, NeighborList.build(system, potential.cutoff)
    )
    if size is not None:
        chain.size = size
    return chain


# -- the energy change ---------------------------------------------------------


@pytest.mark.parametrize("form", ["alloy", "fs", "zhou"])
@pytest.mark.parametrize(
    "cells, matrix, pbc",
    [
        ((1, 1, 1), None, (True, True, True)),  # several images of an atom in reach
        ((2, 2, 1), None, (True, True, True)),
        ((3, 3, 3), None, (True, True, True)),
        ((3, 3, 3), None, (True, False, False)),
        ((2, 3, 3), [[1, 0, 0], [0.3, 1, 0], [-0.2, 0.25, 1]], (True, True, True)),
    ],
)
def test_one_swap_changes_the_whole_energy_by_as_much(
    potentials, form, cells, matrix, pbc
):
    potential = EAM.zhou(["Cu", "Ni"]) if form == "zhou" else potentials[form]
    matrix = None if matrix is None else np.array(matrix, dtype=float)
    system = alloy(cells, seed=3, matrix=matrix, pbc=pbc)
    before = potential.compute(system).energy
    seen = 0
    for seed in range(12):
        chain = chain_of(system, potential, seed=seed, size=1)
        assert chain.energy() == pytest.approx(before, abs=1e-10)
        # so hot that all go
        drawn, attempted, accepted, change, kept = chain.run(1, 0, 1e6)
        assert (drawn, kept, attempted, accepted) == (1, 1, 1, 1)
        origin = chain.origin
        assert np.count_nonzero(origin != np.arange(len(system))) == 2
        after = potential.compute(
            system.with_columns(element=system["element"][origin])
        ).energy
        assert change == pytest.approx(after - before, abs=1e-10)
        seen += abs(change) > 1e-3
    assert seen >= 6


@pytest.mark.parametrize("form", ["alloy", "fs"])
def test_the_changes_of_a_batch_add_up(potentials, form):
    system = alloy((12, 12, 12), seed=1)
    potential = potentials[form]
    chain = chain_of(system, potential, size=60)
    energy = chain.energy()
    for batch in range(20):
        _, attempted, accepted, change, kept = chain.run(1, batch, 0.3)
        assert kept == attempted > 2 and accepted > 0
        # the kept densities follow the swaps: computed again they are the same
        now = potential.compute(
            system.with_columns(element=system["element"][chain.origin])
        ).energy
        assert energy + change == pytest.approx(now, abs=2e-9)
        assert chain.energy() == pytest.approx(now, abs=2e-9)
        energy = now


# -- detailed balance ----------------------------------------------------------


def ring(counts, seed=5):
    """Atoms on a line that closes on itself, at uneven distances of which
    only the nearest are within the cutoff of 5 Å."""
    n = sum(counts)
    gaps = np.random.default_rng(seed).uniform(2.55, 3.0, n)
    x = np.zeros((n, 3))
    x[:, 2] = np.cumsum(gaps) - gaps[0]
    elements = [e for e, c in zip(("Cu", "Ni", "Co"), counts) for _ in range(c)]
    return System(
        box=Box(np.diag([30.0, 30.0, gaps.sum()]), pbc=(False, False, True)),
        positions=x + [15.0, 15.0, 0.0],
        elements=elements,
    )


class Exact:
    """Every arrangement of a small system, and the transition matrix of a
    batch of swaps drawn as the kernel draws them, from every draw and every
    outcome of its decisions.

    overlap says which swaps exclude each other: "claims", an atom that is of,
    or a neighbor of, both; or, breaking the balance, "cutoff", only atoms of
    one within the cutoff of the other, which forgets the density at an atom
    between them, and "atoms", only an atom of both; and for the swaps of
    neighbors "unlike", where a pair of equal elements claims nothing."""

    def __init__(self, system, potential):
        self.n = len(system)
        names = system.table["element"].cast(pl.String).to_list()
        self.names = sorted(set(names), key=names.index)
        start = tuple(self.names.index(e) for e in names)
        self.states = sorted(set(itertools.permutations(start)))
        self.index = {s: k for k, s in enumerate(self.states)}
        self.energies = np.array(
            [
                potential.compute(
                    system.with_columns(element=[self.names[t] for t in s])
                ).energy
                for s in self.states
            ]
        )
        weights = np.exp(-(self.energies - self.energies.min()) / _KT)
        self.boltzmann = weights / weights.sum()
        rows = NeighborList.build(system, potential.cutoff)
        self.around = [
            {i, *rows.j[rows.offsets[i] : rows.offsets[i + 1]].tolist()}
            for i in range(self.n)
        ]

    def neighbors(self, state, pairs):
        """The pairs of places next to each other, drawn alike: the chance of
        each and that it is accepted, 1 for equal elements, which change
        nothing, and 0 for elements left out."""
        near = [(a, b) for a in range(self.n) for b in self.around[a] if a < b]
        draws = dict.fromkeys(near, 1.0 / len(near))
        chance = {}
        for a, b in near:
            names = {self.names[state[a]], self.names[state[b]]}
            if pairs is not None and len(names) == 2 and names not in map(set, pairs):
                chance[a, b] = 0.0
                continue
            rise = (
                self.energies[self.index[swapped(state, (a, b))]]
                - self.energies[self.index[state]]
            )
            chance[a, b] = min(1.0, math.exp(-rise / _KT))
        return draws, chance

    def matrix(self, size, overlap="claims", *, near=False, pairs=None):
        """near: of swaps of neighbors, of the pairs of elements given."""
        out = np.zeros((len(self.states),) * 2)
        for k, state in enumerate(self.states):
            draws, chance, energy = {}, {}, self.energies[k]
            kinds = list(itertools.combinations(range(len(self.names)), 2))
            for one, other in kinds:
                first = [i for i in range(self.n) if state[i] == one]
                second = [i for i in range(self.n) if state[i] == other]
                for a, b in itertools.product(first, second):
                    draws[a, b] = 1.0 / (len(kinds) * len(first) * len(second))
                    rise = self.energies[self.index[swapped(state, (a, b))]] - energy
                    chance[a, b] = min(1.0, math.exp(-rise / _KT))
            if near:
                draws, chance = self.neighbors(state, pairs)
            clash = {
                (p, q): self.clash(p, q, overlap, state)
                and not (
                    overlap == "unlike"
                    and (state[p[0]] == state[p[1]] or state[q[0]] == state[q[1]])
                )
                for p, q in itertools.product(draws, repeat=2)
            }
            for batch in itertools.product(draws, repeat=size):
                weight = math.prod(draws[p] for p in batch)
                kept = [
                    q
                    for i, q in enumerate(batch)
                    if not any(clash[p, q] for p in batch[:i])
                ]
                outcomes = [(weight, state)]
                for p in kept:
                    outcomes = [
                        new
                        for w, s in outcomes
                        for new in (
                            (w * chance[p], swapped(s, p)),
                            (w * (1.0 - chance[p]), s),
                        )
                    ]
                for w, s in outcomes:
                    out[k, self.index[s]] += w
        return out

    def clash(self, p, q, overlap, state):
        if overlap == "atoms":
            return bool({*p} & {*q})
        near = self.around[p[0]] | self.around[p[1]]
        if overlap == "cutoff":
            return bool(near & {*q})
        return bool(near & (self.around[q[0]] | self.around[q[1]]))

    def violation(self, matrix):
        """The largest difference of the flows there and back, over the
        largest flow."""
        flow = self.boltzmann[:, None] * matrix
        away = flow - np.diag(np.diag(flow))
        return np.abs(flow - flow.T).max() / away.max()


def swapped(state, pair):
    out = list(state)
    out[pair[0]], out[pair[1]] = out[pair[1]], out[pair[0]]
    return tuple(out)


def excess(counts, matrix):
    """How far transitions counted lie from a transition matrix: the chi
    squared of the rows, less its degrees of freedom, in its standard
    deviations. Targets expected fewer than 5 times are taken together."""
    total = freedom = 0.0
    for row, chances in zip(counts, matrix):
        expected = row.sum() * chances
        often = expected >= 5.0
        seen = [*row[often], row[~often].sum()]
        hoped = [*expected[often], expected[~often].sum()]
        if hoped[-1] < 5.0:
            seen, hoped = seen[:-1], hoped[:-1]
        if len(hoped) > 1:
            total += sum((s - h) ** 2 / h for s, h in zip(seen, hoped))
            freedom += len(hoped) - 1
    return (total - freedom) / math.sqrt(2.0 * freedom)


@pytest.fixture(scope="module")
def two(potentials):
    return Exact(ring((8, 2)), potentials["fs"])


def test_the_rule_keeps_detailed_balance(two):
    """Three swaps a batch, so that one that is dropped can stand between
    two others."""
    matrix = two.matrix(3)
    np.testing.assert_allclose(matrix.sum(axis=1), 1.0, rtol=1e-11)
    assert two.violation(matrix) < 1e-12
    np.testing.assert_allclose(two.boltzmann @ matrix, two.boltzmann, atol=1e-13)


def test_the_rule_keeps_detailed_balance_with_three_elements():
    system = ring((4, 2, 1))
    zhou = EAM.zhou(["Cu", "Ni", "Co"])
    three = Exact(
        system.with_columns(positions=system["positions"] * [1, 1, 1.35])
        .with_box(Box(system.box.matrix * [[1], [1], [1.35]], pbc=system.box.pbc)),
        zhou,
    )  # fmt: skip
    assert len(three.states) == 105
    assert three.violation(three.matrix(2)) < 1e-12


def test_rules_that_break_the_balance_are_seen(two):
    """The same enumeration finds a wrong distance between the swaps."""
    assert two.violation(two.matrix(2, "cutoff")) > 1e-4
    assert two.violation(two.matrix(2, "atoms")) > 1e-2


def transitions(exact, chain, batches):
    powers = len(exact.names) ** np.arange(exact.n)
    code = {int(np.dot(s, powers)): k for k, s in enumerate(exact.states)}
    counts = np.zeros((len(exact.states),) * 2)
    now = code[int(np.dot(chain.species, powers))]
    for batch in range(batches):
        chain.run(1, batch, _KT)
        new = code[int(np.dot(chain.species, powers))]
        counts[now, new] += 1
        now = new
    return counts


def test_the_kernel_makes_the_transitions_of_the_rule(two, potentials):
    """100000 batches of three swaps, each transition counted, against the
    enumerated matrix; a chain of the same length by a rule that breaks the
    balance is far outside the same limit."""
    batches, limit = 100_000, 4.5
    right = two.matrix(3)
    chain = chain_of(ring((8, 2)), potentials["fs"], seed=11, size=3)
    assert excess(transitions(two, chain, batches), right) < limit
    rng = np.random.default_rng(1)
    for overlap in ("cutoff", "atoms"):
        steps = np.cumsum(two.matrix(3, overlap), axis=1)
        counts = np.zeros_like(right)
        now = 0
        for u in rng.random(batches):
            new = min(int(np.searchsorted(steps[now], u)), len(steps) - 1)
            counts[now, new] += 1
            now = new
        assert excess(counts, right) > 2 * limit


# -- swaps of neighbors ----------------------------------------------------------

_NEAR = 3.1  # Å, of the ring: beyond the first neighbors, short of the second


def test_swaps_of_neighbors_keep_detailed_balance(two):
    for size in (1, 3):
        matrix = two.matrix(size, near=True)
        np.testing.assert_allclose(matrix.sum(axis=1), 1.0, rtol=1e-11)
        assert two.violation(matrix) < 1e-12
        np.testing.assert_allclose(two.boltzmann @ matrix, two.boltzmann, atol=1e-13)
    # rules that break it: of the distance, and equal elements that claim nothing
    for overlap in ("cutoff", "atoms", "unlike"):
        assert two.violation(two.matrix(2, overlap, near=True)) > 1e-4


def test_the_kernel_swaps_neighbors_as_the_rule(two, potentials):
    """As for atoms at any distance: transitions counted against the
    enumerated matrix, and those of rules that break the balance."""
    batches, limit = 100_000, 4.5
    right = two.matrix(3, near=True)
    chain = chain_of(
        ring((8, 2)), potentials["fs"], seed=11, size=3, max_distance=_NEAR
    )
    assert chain.near == 10
    away = excess(transitions(two, chain, batches), right)
    print("excess of chi squared, in its standard deviations:", away)
    assert away < limit
    rng = np.random.default_rng(1)
    for overlap in ("atoms", "unlike"):
        steps = np.cumsum(two.matrix(3, overlap, near=True), axis=1)
        counts = np.zeros_like(right)
        now = 0
        for u in rng.random(batches):
            new = min(int(np.searchsorted(steps[now], u)), len(steps) - 1)
            counts[now, new] += 1
            now = new
        away = excess(counts, right)
        print(overlap, away)
        assert away > 2 * limit


def test_neighbors_of_elements_left_out(potentials):
    """Three elements of which one pair does not trade: its draws claim too."""
    system = ring((4, 2, 1))
    system = system.with_columns(positions=system["positions"] * [1, 1, 1.35]).with_box(
        Box(system.box.matrix * [[1], [1], [1.35]], pbc=system.box.pbc)
    )
    zhou = EAM.zhou(["Cu", "Ni", "Co"])
    pairs = [("Cu", "Ni"), ("Co", "Cu")]
    three = Exact(system, zhou)
    right = three.matrix(2, near=True, pairs=pairs)
    assert three.violation(right) < 1e-12
    chain = chain_of(system, zhou, seed=2, size=2, pairs=pairs, max_distance=4.3)
    assert chain.near == 7
    assert excess(transitions(three, chain, 50_000), right) < 4.5
    drawn, attempted, _, _, kept = chain.run(20_000, 50_000, _KT)
    assert attempted < kept < drawn


@pytest.mark.long_dynamics
def test_neighbors_reach_the_same_equilibrium(potentials):
    """The mean energy and the number of unlike neighbors of an alloy with
    swaps of neighbors, one at a time and many, against swaps over any
    distance."""
    crystal = build_crystal("fcc", 3.3, repeat=(4, 4, 4))
    potential = potentials["alloy"]
    kt = 0.1
    rows = NeighborList.build(crystal, 2.8)
    first = np.repeat(np.arange(len(crystal)), np.diff(rows.offsets))
    out = {}
    # batches of 12 keep one to two swaps in so small a box
    for name, distance, size, count in (
        ("any", None, 1, 256),
        ("one", 2.8, 1, 256),
        ("many", 2.8, 12, 160),
    ):
        runs = []
        for seed in range(16):
            system = random_alloy(crystal, {"Cu": 0.5, "Ni": 0.5}, seed=seed)
            chain = chain_of(
                system, potential, seed=seed, size=size, max_distance=distance
            )
            chain.run(100 * count, 0, kt)
            seen = []
            for k in range(100, 400):
                chain.run(count, k * count, kt)
                s = chain.species
                seen.append((chain.energy(), (s[first] != s[rows.j]).mean()))
            runs.append(np.mean(seen, axis=0))
        out[name] = np.mean(runs, axis=0), np.std(runs, axis=0, ddof=1) / 4.0
        print(name, *out[name])
    start = potential.compute(system).energy
    mean, error = out["any"]
    assert abs(mean[0] - start) > 20 * error[0]  # far from the random alloy
    for name in ("one", "many"):
        off = (out[name][0] - mean) / np.hypot(out[name][1], error)
        print(name, "off by", off, "standard errors")
        assert abs(off).max() < 4.0


def walk(potential, crystal, distance, size, chunks):
    """The mean squared displacement of one atom of a second element after
    about a sweep, over that of a random walk, z d² for each sweep."""
    elements = np.full(len(crystal), "Cu")
    elements[0] = "Ni"
    system = crystal.with_columns(element=list(elements))
    chain = chain_of(system, potential, seed=4, size=size, max_distance=distance)
    x, box = crystal["positions"], crystal.box
    each = max(1, round(0.05 * chain.near / size))  # batches: some 0.6 hops
    places, kept = [0], 0
    for k in range(chunks):
        kept += chain.run(each, k * each, 0.05)[4]
        places.append(int(np.flatnonzero(chain.origin == 0)[0]))
    path = np.cumsum(box.minimum_image(np.diff(x[places], axis=0)), axis=0)[19::20]
    squared = (np.diff(path, axis=0) ** 2).sum(axis=1)
    sweeps = 20 * kept / chain.near / chunks
    z = 2 * chain.near / len(crystal)
    d = np.linalg.norm(box.minimum_image(x[1:] - x[0]), axis=1).min()
    ratio = squared / (z * d * d * sweeps)
    return z, ratio.mean(), ratio.std(ddof=1) / math.sqrt(len(ratio))


@pytest.mark.parametrize("size", [1, 8])
def test_a_tracer_walks_at_random(tmp_path, size):
    """Two elements alike in all but the name: every swap is accepted, and an
    atom of the second walks at random, one hop for each of its pairs a sweep."""
    zeros = "\n".join(["0.0"] * 400)
    head = "equal\n\n\n2 Cu Ni\n400 0.1 400 0.01 3.5\n"
    element = f"3 fcc\n{zeros}\n{zeros}\n"
    path = tmp_path / "equal"
    path.write_text(
        f"{head}29 63.5 {element}28 58.7 {element}{zeros}\n{zeros}\n{zeros}\n"
    )
    crystal = build_crystal("fcc", 3.6, repeat=(6, 6, 6))
    z, ratio, error = walk(EAM(path), crystal, 3.0, size, 60_000)
    print("mean squared displacement over the exact:", ratio, "+-", error)
    assert z == 12
    assert error < 0.02
    assert abs(ratio - 1.0) < 4.0 * error


def test_what_neighbors_add_to_the_result(potentials, large):
    potential = potentials["alloy"]
    mask = large["positions"][:, 0] < 20.0
    stream = io.StringIO()
    options = {
        "temperature": 900.0,
        "swaps": 20_000,
        "seed": 3,
        "mask": mask,
        "max_distance": 3.1,
    }
    results = []
    for threads in (1, 3):
        with num_threads(threads):
            results.append(swap_monte_carlo(large, potential, log=stream, **options))
    result, other = results
    assert other.records.equals(result.records)
    records = result.records
    assert records.columns == ["drawn", "attempted", "accepted", "energy", "sweeps"]
    assert records["sweeps"][0] == 0.0
    assert (records["sweeps"].diff().drop_nulls() > 0).all()
    assert records["sweeps"][-1] == result.sweeps
    x, box = large["positions"], large.box
    places = np.flatnonzero(mask)
    near = sum(
        (
            np.linalg.norm(box.minimum_image(x[places[k + 1 :]] - x[i]), axis=1) < 3.1
        ).sum()
        for k, i in enumerate(places)
    )
    # the draws kept, some with nothing to swap
    kept = result.sweeps * near
    assert kept == pytest.approx(round(kept), abs=1e-6)
    assert result.attempted < 0.7 * kept < 0.7 * result.drawn
    changed = result.system["element"] != large["element"]
    assert changed.any() and not changed[~mask].any()
    assert "max_distance 3.1 Å" in stream.getvalue()
    assert "sweeps" in stream.getvalue()
    free = swap_monte_carlo(large, potential, temperature=900.0, swaps=10)
    assert free.sweeps is None and "sweeps" not in free.records.columns


def test_neighbors_with_nothing_to_swap(potentials):
    """No attempt, no acceptance."""
    system = build_crystal("fcc", 3.6, repeat=(4, 4, 4))
    elements = np.full(len(system), "Cu")
    elements[0] = "Ni"
    result = swap_monte_carlo(
        system.with_columns(element=list(elements)), potentials["alloy"],
        temperature=300.0, swaps=1, max_distance=3.0,
    )  # fmt: skip
    assert result.attempted == 0 and math.isnan(result.acceptance)
    assert result.sweeps == 1 / 1536


# -- order and disorder --------------------------------------------------------


def onsager(k):
    """The energy per place of the infinite square lattice at K = J / kT
    (Onsager 1944), in J."""
    q = 2.0 * math.sinh(2.0 * k) / math.cosh(2.0 * k) ** 2
    a, b = 1.0, math.sqrt(1.0 - q * q)
    while a - b > 1e-14:
        a, b = 0.5 * (a + b), math.sqrt(a * b)
    integral = math.pi / (2.0 * a)
    tanh = math.tanh(2.0 * k)
    return -(1.0 + 2.0 / math.pi * (2.0 * tanh**2 - 1.0) * integral) / tanh


def fixed_composition(k, places):
    """What holding the composition adds to the energy per place, in J."""
    mean = 0.5 * places * math.exp(-8.0 * k)
    angles = (np.arange(2000) + 0.5) * math.pi / 2000
    weights = np.exp(2.0 * mean * np.cos(angles))
    ratio = float((np.cos(angles) * weights).sum() / weights.sum())  # I1 / I0
    return -16.0 * mean * (1.0 - ratio) / places


def test_order_of_a_square_lattice(tmp_path):
    """Atoms on a square lattice, J between equal and -J between unlike
    neighbors, half of each: below the critical temperature (J / kT = 0.4407)
    they order like a chessboard, with the energy of Onsager's solution.

    That is of the infinite lattice at any composition. Below the critical
    temperature the atoms on a wrong place of each of the two sublattices are
    few, independent and so Poisson distributed, of mean m = N/2 exp(-8 J/kT)
    each; the fixed composition asks for as many on both, of probability
    P = exp(-2m) I0(2m), and so adds -d ln P / d(J/kT) to the energy. At 0.6
    and N = 256 this is -0.0188 J per place on Onsager's -1.9091 J; without
    it the energy below is off by some seven standard errors.
    """
    side, k, bond = 16, 0.6, 0.1
    n, step = side * side, 0.01
    r = np.arange(400) * step
    cu, ni = (
        "\n".join(repr(float(v)) for v in sign * bond * r) for sign in (1.0, -1.0)
    )
    zero = "\n".join(["0.0"] * 400)
    path = tmp_path / "square"
    path.write_text(
        f"equal and unlike neighbors\n\n\n2 Cu Ni\n400 0.1 400 {step} 3.5\n"
        f"29 63.5 3 sc\n{zero}\n{zero}\n28 58.7 3 sc\n{zero}\n{zero}\n{cu}\n{ni}\n{cu}\n"
    )
    x, y = np.divmod(np.arange(n), side)
    system = System(
        box=Box(np.diag([3.0 * side, 3.0 * side, 20.0]), pbc=(True, True, False)),
        positions=np.stack([3.0 * x, 3.0 * y, np.full(n, 10.0)], axis=1),
        elements=np.where((x + y) % 2 == 0, "Cu", "Ni"),
    )
    potential = EAM(path)
    assert potential.compute(system).energy == pytest.approx(-2.0 * n * bond)
    runs = []
    for seed in range(16):
        result = swap_monte_carlo(
            system, potential, temperature=bond / (k * BOLTZMANN), swaps=800_000,
            seed=seed,
        )  # fmt: skip
        energies = result.records["energy"].to_numpy()
        runs.append(energies[len(energies) // 8 :].mean() / (n * bond))
    mean, error = np.mean(runs), np.std(runs, ddof=1) / 4.0
    expected = onsager(k) + fixed_composition(k, n)
    assert onsager(k) == pytest.approx(-1.909086, abs=1e-6)
    assert expected == pytest.approx(-1.927879, abs=1e-6)
    assert error < 0.0035
    assert abs(mean - expected) < 4.0 * error
    assert abs(mean - onsager(k)) > 5.0 * error


# -- the function --------------------------------------------------------------


@pytest.fixture(scope="module")
def large():
    return alloy((9, 9, 9), seed=2)


def test_what_the_result_holds(potentials, large):
    potential = potentials["alloy"]
    n = len(large)
    rng = np.random.default_rng(0)
    system = large.with_columns(
        mass=rng.uniform(50.0, 70.0, n),
        type=np.where(large["element"] == "Cu", 1, 2).astype(np.int32),
        velocities=rng.normal(size=(n, 3)),
        charge=np.arange(n, dtype=float),
        forces=np.zeros((n, 3)),
    )
    seen = []
    result = swap_monte_carlo(
        system,
        potential,
        temperature=900.0,
        swaps=20_000,
        record_every=7_000,
        progress=lambda done, total: seen.append((done, total)),
    )
    records = result.records
    assert records.columns == ["drawn", "attempted", "accepted", "energy"]
    assert records["drawn"][0] == 0 and records.height == 4
    assert records["drawn"][-1] == result.drawn >= 20_000
    assert records["attempted"][-1] == result.attempted < result.drawn
    assert records["accepted"][-1] == result.accepted < result.attempted
    assert result.acceptance == result.accepted / result.attempted
    assert seen[-1] == (result.drawn, result.drawn)
    end = result.system
    assert end.info["energy"] == records["energy"][-1]
    assert potential.compute(end).energy == pytest.approx(end.info["energy"], abs=1e-8)
    assert records["energy"][-1] < records["energy"][0]  # the alloy orders
    assert "forces" not in end.table.columns
    # the places stay, the atoms move with all that is theirs
    np.testing.assert_array_equal(end["positions"], system["positions"])
    np.testing.assert_array_equal(end["charge"], system["charge"])
    order_before, order = np.argsort(system["mass"]), np.argsort(end["mass"])
    assert (order != order_before).any()
    for name in ("element", "type", "mass", "velocities"):
        np.testing.assert_array_equal(end[name][order], system[name][order_before])


def test_the_same_for_any_number_of_threads(potentials):
    system = alloy((14, 14, 14), seed=4)
    results = []
    for threads in (1, 2, 4):
        with num_threads(threads):
            results.append(
                swap_monte_carlo(
                    system, potentials["fs"], temperature=600.0, swaps=20_000, seed=9
                )
            )
    for other in results[1:]:
        assert other.records.equals(results[0].records)
        assert other.system.table.equals(results[0].system.table)
    again = swap_monte_carlo(
        system, potentials["fs"], temperature=600.0, swaps=20_000, seed=10
    )
    assert not again.system.table.equals(results[0].system.table)


class OnGpu:
    """The chain of the GPU as Python sees it, computed on the processor: no
    progress and no cancelling within a run."""

    def __init__(self, chain):
        self.chain = chain
        self.runs = []

    def run(self, batches, first, kt):
        self.runs.append((batches, first))
        return self.chain.run(batches, first, kt)

    def place_atoms(self, *given):
        self.given = given


def test_the_batches_given_to_the_gpu(potentials, large, monkeypatch):
    """Split so that a run can be stopped, they are those of the processor."""
    potential = potentials["alloy"]
    expected = _Swaps(potential, large, None, None, 3)
    chain = chain_of(large, potential, seed=3, size=2)
    whole = [expected.advance(chain, n, 900.0) for n in (12_000, 100)]
    monkeypatch.setattr(potential, "device", "cuda")
    swaps = _Swaps(potential, large, None, None, 3)
    gpu = OnGpu(chain_of(large, potential, seed=3, size=2))
    seen = []
    counts = swaps.advance(gpu, 12_000, 900.0, lambda *done: seen.append(done))
    assert gpu.runs == [(5000, 0), (5000, 5000), (2000, 10_000)]
    assert seen == [(5000, 12_000), (10_000, 12_000), (12_000, 12_000)]
    assert counts[:3] == whole[0][:3]
    assert counts[3] == pytest.approx(whole[0][3], abs=1e-9)
    assert swaps.advance(gpu, 100, 900.0)[:3] == whole[1][:3]
    assert (gpu.chain.origin == chain.origin).all()
    token = CancelToken()
    with pytest.raises(Cancelled):
        swaps.advance(gpu, 20_000, 900.0, lambda *_: token.cancel(), token)

    # in the dynamics one chain is used again, and a restart leaves it out
    monkeypatch.setattr(
        type(potential), "_swap_chain_on_device", lambda self, *_: OnGpu(None)
    )
    box = ("h", "lo", "pbc")
    placed = swaps.chain_on_device("atoms", "list", box, "species")
    assert placed.given == ("atoms", "list", *box, "species", None)
    assert swaps.chain_on_device("atoms", "list", box, "species") is placed
    assert placed not in swaps.__getstate__().values()


def test_mask_and_pairs(potentials, large):
    mask = large["positions"][:, 0] < 12.0
    result = swap_monte_carlo(
        large, potentials["alloy"], temperature=3000.0, swaps=5_000, mask=mask
    )
    changed = result.system["element"] != large["element"]
    assert changed.any() and not changed[~mask].any()
    zhou = EAM.zhou(["Cu", "Ni", "Co"])
    three = random_alloy(large, {"Cu": 0.4, "Ni": 0.3, "Co": 0.3}, seed=0)
    result = swap_monte_carlo(
        three, zhou, temperature=3000.0, swaps=5_000, pairs=[("Ni", "Cu")]
    )
    now, before = result.system["element"], three["element"]
    assert (now != before).any()
    np.testing.assert_array_equal(now == "Co", before == "Co")
    result = swap_monte_carlo(three, zhou, temperature=3000.0, swaps=5_000)
    now = result.system["element"]
    for e in ("Cu", "Ni", "Co"):
        assert (now == e).sum() == (before == e).sum()
        assert ((now == e) & (before != e)).any()


def test_pairs_are_drawn_alike():
    """A pair of a rare element as often as one of common ones."""
    system = random_alloy(
        build_crystal("fcc", 3.58, repeat=(3, 3, 3)),
        {"Cu": 0.49, "Ni": 0.49, "Co": 0.02},
        seed=0,
    )
    chain = chain_of(system, EAM.zhou(["Cu", "Ni", "Co"]), size=1)
    counts = {}
    before = chain.species
    for batch in range(3000):
        assert chain.run(1, batch, 1e6)[2] == 1
        now = chain.species
        pair = tuple(sorted(before[now != before]))
        counts[pair] = counts.get(pair, 0) + 1
        before = now
    assert len(counts) == 3
    for count in counts.values():
        assert abs(count - 1000) < 5 * math.sqrt(3000 * 2 / 9)


def test_log(potentials):
    stream = io.StringIO()
    result = swap_monte_carlo(
        alloy((3, 3, 3)), potentials["alloy"], temperature=500.0, swaps=300, log=stream
    )
    text = stream.getvalue()
    assert "Monte Carlo of swaps" in text and "Ni-Cu" in text
    table = np.loadtxt(io.StringIO(text))
    np.testing.assert_array_equal(table[:, 0], result.records["drawn"])
    np.testing.assert_array_equal(table[:, 2], result.records["accepted"])


def test_cancel(potentials, large):
    token = CancelToken()
    token.cancel()
    options = {"temperature": 500.0, "swaps": 10_000}
    with pytest.raises(Cancelled):
        swap_monte_carlo(large, potentials["alloy"], cancel=token, **options)

    def stop(done, total):
        raise RuntimeError("enough")

    with pytest.raises(RuntimeError, match="enough"):
        swap_monte_carlo(large, potentials["alloy"], progress=stop, **options)
    later = CancelToken()

    def soon(done, total):
        later.cancel()

    with pytest.raises(Cancelled):
        swap_monte_carlo(
            large, potentials["alloy"], temperature=500.0, swaps=50_000_000,
            progress=soon, cancel=later,
        )  # fmt: skip


@pytest.mark.parametrize(
    "options, message",
    [
        ({"temperature": 0.0}, "temperature"),
        ({"swaps": 0}, "swaps"),
        ({"swaps": 2.5}, "swaps"),
        ({"record_every": 0}, "record_every"),
        ({"seed": -1}, "seed"),
        ({"seed": 2**64}, "seed"),
        ({"mask": np.ones(3, dtype=bool)}, "mask"),
        ({"mask": np.arange(108)}, "mask"),
        ({"mask": np.zeros(108, dtype=bool)}, "two elements"),
        ({"pairs": "CuNi"}, "pairs"),
        ({"pairs": []}, "pairs"),
        ({"pairs": ["CuNi"]}, "different elements"),
        ({"pairs": [("Cu", "Cu")]}, "different elements"),
        ({"pairs": [("Cu", "Xx")]}, "different elements"),
        ({"pairs": [("Cu", "Ni"), ("Ni", "Cu")]}, "twice"),
        ({"pairs": [("Cu", "Co")]}, "no atom of"),
        ({"max_distance": 0.0}, "max_distance"),
        ({"max_distance": 9.0}, "beyond the cutoff"),
        ({"max_distance": 1.0}, "no two atoms"),
    ],
)
def test_invalid_options(potentials, options, message):
    with pytest.raises(InvalidParameter, match=message):
        swap_monte_carlo(
            alloy((3, 3, 3)),
            potentials["alloy"],
            **{"temperature": 300.0, "swaps": 10} | options,
        )


def test_potentials_and_systems_refused(potentials):
    system = alloy((3, 3, 3))
    options = {"temperature": 300.0, "swaps": 10}
    potential = potentials["alloy"]
    with pytest.raises(
        InvalidParameter, match="an EAM, a NEP or a MIRAP potential, not Lennard"
    ):
        swap_monte_carlo(system, LennardJones([0.1, 2.5], 5.0), **options)
    with pytest.raises(InvalidParameter, match="average"):
        swap_monte_carlo(system, potential.average([0.5, 0.5]), **options)
    with pytest.raises(MissingProperty, match="element"):
        swap_monte_carlo(
            System(box=system.box, positions=system["positions"]), potential, **options
        )
    with pytest.raises(InvalidParameter, match="two elements"):
        swap_monte_carlo(system.with_columns(element="Cu"), potential, **options)
    x = system["positions"].copy()
    x[1] = x[0]
    with pytest.raises(CalculationFailed, match="not finite"):
        swap_monte_carlo(system.with_columns(positions=x), potential, **options)


def test_the_kernel_checks_what_it_is_given(potentials):
    system = alloy((3, 3, 3))
    chain = chain_of(system, potentials["alloy"])
    with pytest.raises(ValueError, match="batch"):
        chain.size = 0
    with pytest.raises(ValueError, match="temperature"):
        chain.run(1, 0, 0.0)
    native = mdapy._core.calculators
    rows = NeighborList.build(system, 5.0)
    make = native.make_eam(
        np.zeros((2, 9)), np.zeros((2, 9)), np.zeros((3, 9)), 1.0, 1.0, 5.0
    )
    species = np.zeros(len(system), dtype=np.int32)
    species[::2] = 1
    given = [make, species, system["positions"], system.box.matrix, rows.offsets, rows.j,
             rows.shifts, [(0, 1)], None, 0]  # fmt: skip
    native.SwapChain(*given)
    for at, bad in (
        (1, species + 5),
        (1, species[:-1]),
        (7, []),
        (7, [(0, 0)]),
        (7, [(0, 2)]),
        (8, np.zeros(3, dtype=bool)),
        (8, species.astype(bool)),
    ):
        with pytest.raises(ValueError):
            native.SwapChain(*given[:at], bad, *given[at + 1 :])
    for distance in (-1.0, 5.1, math.nan):
        with pytest.raises(ValueError, match="cutoff"):
            native.SwapChain(*given, distance)
    with pytest.raises(ValueError, match="near enough"):
        native.SwapChain(*given, 0.5).run(1, 0, 0.1)
