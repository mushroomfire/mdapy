# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Force-bias Monte Carlo: the moves against the published density and its
moments, a constant force against Boltzmann's distribution, oscillators against the
density their moves keep, found on a grid, and copper against molecular
dynamics and the error derived for a harmonic crystal."""

import io

import numpy as np
import polars as pl
import pytest

import mdapy
from mdapy import _core
from mdapy.build import build_crystal
from mdapy.calculators import EAM, LennardJones, SpinHamiltonian
from mdapy.core.threads import CancelToken, num_threads
from mdapy.errors import (
    CalculationFailed,
    Cancelled,
    InvalidParameter,
    MissingProperty,
)
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.monte_carlo import force_bias_monte_carlo
from mdapy.units import BOLTZMANN
from simulation.force_bias_cases import density, oscillator, sampled, springs

_T = 600.0
_KT = BOLTZMANN * _T


def moved(
    forces, reach, kt=1.0, seed=3, draw=0, rotation=None, indices=None, free=None
):
    """What one move of the kernel adds to atoms at 0; reach: the largest move of
    each atom."""
    n = len(forces)
    x = np.zeros((n, 3))
    _core.core.force_bias(
        x,
        np.ascontiguousarray(forces, dtype=float),
        np.broadcast_to(reach, n).astype(float) ** -4.0,  # masses, so that it is
        np.ones((n, 3), dtype=bool) if free is None else free,
        np.arange(n) if indices is None else indices,
        np.eye(3) if rotation is None else rotation,
        1.0,
        1.0,
        kt,
        seed,
        draw,
    )
    return x


@pytest.mark.parametrize("g", [1e-9, 1e-3, 0.3, -0.7, 3.0, -40.0, 900.0])
def test_density(g):
    """A million moves against the density of eq. 1, its mean and its variance,
    in 50 intervals of equal probability."""
    xi = moved(np.full((340_000, 3), 2 * g), 1.0).ravel()
    assert np.abs(xi).max() <= 1
    grid = np.linspace(-1, 1, 400_001)
    middle = (grid[1:] + grid[:-1]) / 2
    weight = density(g, middle)
    total = weight.sum() * (grid[1] - grid[0])
    assert total == pytest.approx(1, abs=1e-4)  # as published it is normalized
    below = np.append(0, np.cumsum(weight)) / weight.sum()
    edges = np.interp(np.arange(1, 50) / 50, below, grid)
    counts = np.histogram(xi, np.concatenate([[-1], edges, [1]]))[0]
    expected = len(xi) / 50
    # chi-squared of 49 degrees of freedom, beyond 105 once in a hundred thousand
    assert ((counts - expected) ** 2 / expected).sum() < 105
    a = abs(g)
    mean = a / 6 if a < 1e-2 else (1 / np.tanh(a) - 1 / a) / 2
    drawn = 1 / 3 if a < 1e-2 else 1 / a**2 - 1 / np.sinh(min(a, 300.0)) ** 2
    variance = drawn / 4 + 1 / 12
    assert xi.mean() == pytest.approx(
        np.sign(g) * mean, abs=5 * (variance / 1e6) ** 0.5
    )
    assert xi.var() == pytest.approx(variance, rel=1e-2)


def test_constant_force_keeps_the_balance():
    """Under a constant force a move there is exp(F d / kT) times as likely as the
    move back, however long: of the published density, and of the moves."""
    xi = np.linspace(0.02, 0.98, 49)
    for g in (0.2, 1.5, 6.0):
        ratio = np.log(density(g, xi) / density(g, -xi))
        np.testing.assert_allclose(ratio, 2 * g * xi, rtol=1e-9)
    d = moved(np.full((600_000, 3), 1.2), 2.0).ravel()  # F D / kT = 2.4
    down = np.histogram(-d, np.linspace(0, 1.6, 9))[0]
    # the moves of an interval times exp(-F d), which the moves back are
    back = [np.exp(-1.2 * d[(d >= a) & (d < a + 0.2)]).sum() for a in np.arange(8) / 5]
    assert np.abs((down - back) / np.sqrt(down + back)).max() < 4.5


def test_forces_without_bound():
    """Forces of any size give moves within the longest, and no force one that is
    finite: nothing overflows."""
    for f in (0.0, 5e-324, 1e-300, 1e17, 1e300, np.finfo(float).max):
        d = moved(np.full((1000, 3), f), 0.5, kt=1e-3)
        assert np.isfinite(d).all() and np.abs(d).max() <= 0.5
        if f > 1:
            assert (d >= 0).all()


def test_no_jump_at_no_force():
    """Forces of rounding alone, of either sign, move an atom as no force does, and
    a stronger force moves each atom farther along it."""
    still = moved(np.zeros((1000, 3)), 1.0)
    for f in (-1e-14, 1e-14):
        np.testing.assert_allclose(moved(np.full((1000, 3), f), 1.0), still, atol=1e-13)
    last = -np.ones((1000, 3))
    for f in (-50.0, -2.0, -0.1, 0.0, 0.3, 4.0, 80.0):
        d = moved(np.full((1000, 3), f), 1.0)
        assert (d > last).all()
        last = d


def test_draws_by_atom_move_and_threads():
    """An atom draws by its index and the number of the move, whatever the others
    and the threads; held axes do not move, and the axes are the system's."""
    rng = np.random.default_rng(0)
    forces = rng.normal(size=(5000, 3))
    reach, free = rng.uniform(0.1, 0.4, 5000), rng.random((5000, 3)) > 0.3
    with num_threads(1):
        one = moved(forces, reach, free=free)
    with num_threads(4):
        np.testing.assert_array_equal(moved(forces, reach, free=free), one)
    some = rng.permutation(5000)[:700]
    np.testing.assert_array_equal(
        moved(forces[some], reach[some], indices=some, free=free[some]), one[some]
    )
    assert (one[~free] == 0).all() and (one[free] != 0).all()
    others = (
        moved(forces, reach, draw=1, free=free),
        moved(forces, reach, seed=4, free=free),
    )
    assert (
        abs(
            np.corrcoef(others[0].ravel(), moved(0 * forces, reach, free=free).ravel())[
                0, 1
            ]
        )
        < 0.3
    )
    assert all((o[free] != one[free]).all() for o in others)
    turn, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    np.testing.assert_allclose(
        moved(forces @ turn, reach, rotation=turn, free=free), one @ turn, atol=1e-14
    )


def test_lighter_atoms_move_further():
    """The moves of two masses, 16 apart, without forces: 2 apart."""
    d = moved(np.zeros((40_000, 3)), np.repeat([1.0, 0.5], 20_000))
    assert d[:20_000].std() == pytest.approx(6**-0.5, rel=0.02)
    np.testing.assert_allclose(np.abs(d).max(axis=1)[20_000:].max(), 0.5, rtol=0.02)


def test_arrays_of_one_length():
    with pytest.raises(ValueError, match="differ in length"):
        moved(np.zeros((4, 3)), 0.1, indices=np.arange(3))


@pytest.mark.parametrize("ratio", [1.0, 2.0, 4.0])
def test_oscillators(ratio):
    """Atoms on springs: the energy and the sampled temperature of moves of 1, 2
    and 4 thermal widths are those of the density that such moves keep, far
    from Boltzmann's at the last; the heavy atoms move half as far."""
    n, k = 3000, 2.0
    width = (_KT / k) ** 0.5
    masses = np.tile([10.0, 160.0], n // 2)
    system, calculator = springs(k, masses)
    shake = np.random.default_rng(1).normal(scale=width, size=(n, 3))
    system = system.with_columns(positions=system["positions"] + shake)
    result = force_bias_monte_carlo(
        system, calculator, temperature=_T, moves=3000, max_move=ratio * width,
        record_every=1,
    )  # fmt: skip
    light, heavy = oscillator(ratio), oscillator(ratio / 2)
    records = result.records[600:]
    energy = records["energy"].mean() / (1.5 * n * _KT)
    assert energy == pytest.approx((light + heavy) / 2, rel=4e-3)
    strength = (light * ratio**2 + heavy * ratio**2 / 4) / 2
    assert records["sampled_temperature"].mean() == pytest.approx(
        sampled(_T, strength), rel=4e-3
    )
    assert light > 1 + ratio**2 / 15  # what Boltzmann's distribution does not have
    d = result.system["positions"] - calculator.sites
    for which, wanted in ((masses < 20, light), (masses > 20, heavy)):
        assert d[which].var() / width**2 == pytest.approx(wanted, rel=0.1)


def test_error_of_an_oscillator():
    """The leading error derived, (D / σ)² / 15 of the variance, and what the
    sampled temperature makes of it."""
    for ratio, within in ((0.5, 0.01), (1.0, 0.02), (2.0, 0.05)):
        excess = oscillator(ratio) - 1
        assert excess == pytest.approx(ratio**2 / 15, rel=within)
        of_forces = sampled(1.0, (1 + excess) * ratio**2)
        assert of_forces == pytest.approx(1 + excess, rel=0.015)


def test_free_atoms():
    """Atoms without forces walk at random, D² / 6 along each axis in a move,
    through the periodic faces, which their images count."""
    n = 4000
    system = mdapy.System(
        np.random.default_rng(2).uniform(0, 30, (n, 3)), 30.0 * np.eye(3), elements="Ar"
    )
    gas = LennardJones({("Ar", "Ar"): (0.0, 3.0)}, cutoff=3.0)
    result = force_bias_monte_carlo(
        system, gas, temperature=300, moves=50, max_move=0.6, record_every=20
    )
    out = result.system
    d = out["positions"] + out["image"] @ out.box.matrix - system["positions"]
    assert d.var() == pytest.approx(50 * 0.36 / 6, rel=0.05)
    assert result.records["moves"].to_list() == [0, 20, 40, 50]
    assert result.records["sampled_temperature"].to_list() == [300.0] * 4


@pytest.fixture(scope="module")
def copper():
    """A crystal at 300 K, the mean energy of its dynamics above that of the crystal
    at rest, its potential, and the stiffness that holds an atom moved alone."""
    crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(4, 4, 4))
    potential = EAM.zhou(["Cu"])
    rest = potential.compute(crystal).energy
    with MolecularDynamics(crystal, potential, timestep=0.004) as md:
        md.velocities(600, seed=1)
        md.run(2000, ensemble="nvt", temperature=300, thermostat="langevin", seed=2)
        start = md.system
        md.run(
            30000, ensemble="nvt", temperature=300, thermostat="langevin", seed=2,
            thermo=20, save_every=1000,
        )  # fmt: skip
        energies = md.thermo.filter(pl.col("step") > 2000)["potential_energy"]
        frames = md.frames
    x = crystal["positions"].copy()
    x[0, 0] += 0.01
    pulled = potential.compute(crystal.with_columns(positions=x)).forces[0, 0]
    return start, potential, rest, energies.mean() - rest, -pulled / 0.01, frames


def neighbor_distances(systems, reach=3.05):
    """The mean and the standard deviation of the distances of the nearest
    neighbors."""
    d = np.concatenate([
        mdapy.NeighborList.build(s, reach).distances for s in systems
    ])  # fmt: skip
    return d.mean(), d.std()


def test_copper_against_dynamics(copper):
    """Moves of 0.05 Å, 0.9 of the thermal width: the energy above that of
    molecular dynamics by the part derived for a harmonic crystal, sum D² k / 30,
    and the neighbors spread as at the temperature sampled."""
    start, potential, rest, dynamics, stiffness, frames = copper
    step, kt = 0.05, 300 * BOLTZMANN
    runs, system = [], start
    for seed in range(12):
        result = force_bias_monte_carlo(
            system, potential, temperature=300, moves=2500, max_move=step,
            record_every=20, seed=seed,
        )  # fmt: skip
        system = result.system
        runs.append((result, system))
    records = pl.concat([r.records[1:] for r, _ in runs[1:]])
    excess = (records["energy"].mean() - rest) / dynamics - 1
    derived = step**2 * stiffness / (15 * kt)
    assert derived == pytest.approx(0.0507, abs=1e-3)
    assert excess == pytest.approx(derived, abs=0.015)
    told = records["sampled_temperature"].mean() / 300 - 1
    assert told == pytest.approx(derived, abs=0.01)
    mean, spread = neighbor_distances(frames[1:])
    mean_here, spread_here = neighbor_distances([s for _, s in runs[1:]])
    assert mean_here == pytest.approx(mean, rel=1e-3)
    assert spread_here / spread == pytest.approx((1 + derived) ** 0.5, rel=0.02)


def test_held_atoms_and_turned_boxes():
    """The mask and the movable column keep atoms and axes still; the axes are those
    of the system: one crystal, its box given by other vectors of its lattice,
    left-handed or not along the axes, makes the same moves."""
    crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3))
    potential, n, side = EAM.zhou(["Cu"]), len(crystal), 3 * 3.615
    mask = np.arange(n) % 3 > 0
    movable = np.random.default_rng(5).random((n, 3)) > 0.2
    out = []
    for vectors in (
        np.eye(3),
        [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
        [[0, 1, 0], [-1, 0, 1], [1, 0, 0]],
    ):
        system = crystal.with_box(mdapy.Box(side * np.asarray(vectors))).with_columns(
            movable=movable, velocities=np.ones((n, 3)), mass=np.linspace(10, 200, n)
        )
        s = force_bias_monte_carlo(
            system, potential, temperature=_T, moves=20, max_move=0.1, mask=mask, seed=9
        ).system
        d = s["positions"] - crystal["positions"]
        out.append(d - side * np.round(d / side))
        still = ~(mask[:, None] & movable)
        assert np.abs(out[-1][still]).max() < 1e-11
        assert (np.abs(out[-1][~still]) > 1e-9).all()
        np.testing.assert_array_equal(s["velocities"], np.ones((n, 3)))
    np.testing.assert_allclose(out[1], out[0], atol=1e-10)
    np.testing.assert_allclose(out[2], out[0], atol=1e-10)


def small(n=40, **options):
    system, calculator = springs(1.0, np.full(n, 30.0))
    options = {"temperature": 300, "moves": 30, "max_move": 0.1} | options
    return force_bias_monte_carlo(system, calculator, **options)


def test_seeds_log_and_progress(tmp_path):
    """One seed, one run, another another; the records in the log, the information
    of the system kept but for what was computed, and the calls of progress."""
    seen = []
    first = small(seed=7, record_every=12, log=tmp_path / "log",
                  progress=lambda *a: seen.append(a))  # fmt: skip
    again = small(seed=7, record_every=30)
    np.testing.assert_array_equal(first.system["positions"], again.system["positions"])
    assert not np.allclose(small(seed=8).system["positions"], first.system["positions"])
    assert seen == [(12, 30), (24, 30), (30, 30)]
    assert first.system.info["energy"] == first.records["energy"][-1]
    assert "velocities" not in first.system.table.columns
    rows = np.loadtxt(tmp_path / "log")
    np.testing.assert_allclose(rows[:, :2], first.records.to_numpy()[:, :2], atol=1e-6)
    stream = io.StringIO()
    small(log=stream, mask=np.arange(40) < 10)
    assert "40 atoms, 10 of them may move" in stream.getvalue()


def test_cancel():
    token = CancelToken()
    with pytest.raises(Cancelled):
        small(record_every=5, cancel=token, progress=lambda *_: token.cancel())


def test_refusals():
    for options, words in (
        ({"temperature": 0}, "temperature"),
        ({"moves": 0}, "moves"),
        ({"max_move": -0.1}, "max_move"),
        ({"record_every": 0}, "record_every"),
        ({"seed": 2**64}, "below 2"),
        ({"mask": [True]}, "mask"),
        ({"mask": np.zeros(40, dtype=bool)}, "atoms that move"),
    ):
        with pytest.raises(InvalidParameter, match=words):
            small(**options)
    bare = mdapy.System(np.zeros((1, 3)), 9 * np.eye(3))
    with pytest.raises(MissingProperty):
        force_bias_monte_carlo(
            bare, springs(1.0, [1.0])[1], temperature=1, moves=1, max_move=1
        )
    near = mdapy.System([[0, 0, 0], [0, 0, 0.0]], 9 * np.eye(3), elements="Ar")
    with pytest.raises(CalculationFailed):
        force_bias_monte_carlo(
            near, LennardJones({("Ar", "Ar"): (0.01, 3.0)}, cutoff=4.0),
            temperature=1, moves=1, max_move=1,
        )  # fmt: skip


def test_moments_are_refused():
    iron = build_crystal("bcc", 2.87, elements="Fe", repeat=(3, 3, 3))
    iron = iron.with_columns(magmoms=np.tile([0.0, 0.0, 2.2], (len(iron), 1)))
    with pytest.raises(InvalidParameter, match="magnetic moments"):
        force_bias_monte_carlo(
            iron, SpinHamiltonian((0.01, 0.5, 2.5), 4.0),
            temperature=300, moves=1, max_move=0.1,
        )  # fmt: skip
