# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The Hugoniot from equilibrium runs: closed forms of the ideal gas and of a
solid with hot electrons, errors of correlated noise, and copper against the
Hugoniostat."""

import warnings

import numpy as np
import polars as pl
import pytest

from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.errors import InvalidParameter, MissingProperty
from mdapy.properties._shock import _error
from mdapy.properties.thermodynamics import shock_hugoniot
from mdapy.simulation import MolecularDynamics

K = units.BOLTZMANN
GPA = units.EV_PER_A3_TO_GPA
CELL = build_crystal("fcc", 4.0, elements="Al", repeat=2)  # 32 atoms
N, MASS = 32, 32 * 26.9815385


def thermo(volume, t, energy, pressure, *, still=True, rows=50, seed=None, hot=0.0):
    """A run at a volume and temperature: energy (eV) and pressure (GPa) of
    its atoms without their motion, the kinetic energy of 3 N - 3 directions
    at a temperature that swings about t; hot, an entropy term of energy."""
    dof = 3 * N - 3 if still else 3 * N
    swing = 0.05 * np.sin(2 * np.pi * np.arange(rows) / rows * 5)
    now = t * (1.0 + swing)
    kinetic = 0.5 * dof * K * now
    total = energy + kinetic
    columns = {
        "temperature": 2 * kinetic / (dof * K),
        "kinetic_energy": kinetic,
        "total_energy": total + hot,
        "pressure": pressure + 2 * kinetic / (3 * volume) * GPA,
        "volume": np.full(rows, volume),
    }
    if hot:
        columns["internal_energy"] = total
    return pl.DataFrame(columns)


@pytest.mark.parametrize("still", [True, False])
def test_ideal_gas(still):
    """P / P0 = (4 V0 - V) / (4 V - V0) of a monatomic gas, which no shock
    compresses four times; whether or not the centre of the atoms moves."""
    v0, t0 = 32 * 40.0, 300.0
    e0, p0 = 1.5 * N * K * t0, N * K * t0 / v0 * GPA
    volumes = v0 * np.array([0.8, 0.5, 0.3])
    p = p0 * (4 * v0 - volumes) / (4 * volumes - v0)
    t = p / GPA * volumes / (N * K)
    runs, at = [], []
    for v, exact in zip(volumes, t):
        for factor in (0.8, 1.3):
            runs.append(thermo(v, factor * exact, 0.0, 0.0, still=still))
            at.append(factor * exact)
    shock = shock_hugoniot(CELL, (e0, v0, p0), at, runs)
    np.testing.assert_allclose(shock.volume, volumes, rtol=1e-12)
    np.testing.assert_allclose(shock.temperature, t, rtol=1e-10)
    np.testing.assert_allclose(shock.pressure, p, rtol=1e-10)
    np.testing.assert_allclose(shock.energy, 1.5 * N * K * t, rtol=1e-10)
    # conservation of mass and momentum: P - P0 = rho0 Us up, V / V0 = 1 - up / Us
    np.testing.assert_allclose(
        shock.particle_velocity / shock.shock_velocity, 1 - volumes / v0, rtol=1e-12
    )
    rho0 = MASS * units.AMU_A2_PER_PS2_TO_EV / v0
    np.testing.assert_allclose(
        rho0 * shock.shock_velocity * shock.particle_velocity * GPA, p - p0, rtol=1e-10
    )
    density = MASS / (units.AVOGADRO * 1e-24) / volumes
    np.testing.assert_allclose(shock.density, density, rtol=1e-12)
    assert np.isnan(shock.curvature).all()
    missing = shock.states["kinetic_missing"].to_numpy() / (1.5 * K * np.array(at))
    np.testing.assert_allclose(missing, 1.0 if still else 0.0, atol=1e-6)
    assert shock.phases == (None,) * 3


V0 = 32 * 16.0
B, GAMMA, G0 = 80.0 / GPA, 2.0, 3e-8


def solid(volume, t):
    """The energy and pressure (GPa) without the motion of the atoms of a
    solid: a cold curve of constant modulus in V, the potential energy and
    the pressure of 3 N classical oscillators of Grueneisen parameter 2 V / V0
    less those of their motion, and electrons of heat capacity g N T V / V0."""
    cold = 0.5 * B * (volume - V0) ** 2 / V0
    push = B * (V0 - volume) / V0
    vibrating = GAMMA * 3 * N * K * t / V0
    moving = N * K * t / volume
    electrons = 0.5 * G0 * N * t * t * volume / V0
    return (
        cold + 1.5 * N * K * t + electrons,
        (push + vibrating - moving + electrons / volume) * GPA,
        2 * -electrons,  # -TS
    )


def exact(volume):
    """a and b of the energy a T^2 + b T of the solid less that of the
    Hugoniot from no energy and pressure: the cold curve does its own work."""
    half = 0.5 * (V0 - volume)
    a = 0.5 * G0 * N * (volume - half) / V0
    return a, 3 * N * K * (1.0 - GAMMA * half / V0)


@pytest.mark.parametrize("compression", [0.9, 0.8, 0.7])
def test_solid_with_hot_electrons(compression):
    """The energy less that of the Hugoniot is a parabola in T, which three
    temperatures give exactly; the internal energy is taken where a run has
    one."""
    v, t, p0 = compression * V0, 6000.0, 1.0
    a, b = exact(v)
    # the energy before the shock that puts the state at t
    e0 = a * t**2 + b * t - 0.5 * p0 / GPA * (V0 - v)
    at = [0.7 * t, 0.9 * t, 1.4 * t]
    runs = []
    for one in at:
        energy, pressure, term = solid(v, one)
        runs.append(thermo(v, one, energy, pressure, hot=term))
    shock = shock_hugoniot(CELL, (e0, V0, p0), at, runs)
    p = solid(v, t)[1] + N * K * t / v * GPA
    assert shock.temperature[0] == pytest.approx(t, rel=1e-9)
    assert shock.pressure[0] == pytest.approx(p, rel=1e-6)
    assert 0.0 < shock.curvature[0] < 0.1 * t


def noisy(rng, tau, rows=4000):
    """Noise of unit variance and correlation exp(-1 / tau)."""
    c = np.exp(-1.0 / tau)
    x = rng.normal(size=rows)
    x[1:] *= np.sqrt(1 - c * c)
    for i in range(1, rows):
        x[i] += c * x[i - 1]
    return x


def test_error_of_correlated_noise():
    """The autocorrelation time of a chain of known one, and no error of a
    constant."""
    rng = np.random.default_rng(3)
    tau = 10.0
    c = np.exp(-1.0 / tau)
    found = [_error(noisy(rng, tau, 20000))[1] for _ in range(8)]
    assert np.mean(found) == pytest.approx(0.5 * (1 + c) / (1 - c), rel=0.1)
    assert _error(np.full(100, 7.3)) == (0.0, 0.5)


def test_errors_cover_the_truth():
    """Energies and pressures with noise that moves both, in repeated sets of
    runs: the temperature and the pressure lie about the exact ones by the
    errors given, which the distance alone would not have right."""
    rng = np.random.default_rng(11)
    v = 0.75 * V0
    a, b = exact(v)
    truth = 5000.0
    e0 = a * truth**2 + b * truth
    p = solid(v, truth)[1] + N * K * truth / v * GPA
    pulls = []
    for _ in range(150):
        runs, at = [], (4000.0, 5500.0, 7000.0)
        for t in at:
            energy, pressure, _ = solid(v, t)
            shared, own = noisy(rng, 5.0, 1500), noisy(rng, 5.0, 1500)
            run = thermo(v, t, energy, pressure, rows=1500)
            runs.append(
                run.with_columns(
                    total_energy=run["total_energy"] + 0.5 * shared,
                    pressure=run["pressure"] - 1.5 * shared + 0.5 * own,
                )
            )
        shock = shock_hugoniot(CELL, (e0, V0, 0.0), at, runs)
        pulls.append(
            (
                (shock.temperature[0] - truth) / shock.temperature_error[0],
                (shock.pressure[0] - p) / shock.pressure_error[0],
            )
        )
        relative = shock.shock_velocity_error / shock.shock_velocity
        assert relative == pytest.approx(0.5 * shock.pressure_error / shock.pressure)
    pulls = np.array(pulls)
    print("\npulls:", pulls.mean(axis=0), pulls.std(axis=0))
    assert (np.abs(pulls.mean(axis=0)) < 0.3).all()
    assert ((pulls.std(axis=0) > 0.8) & (pulls.std(axis=0) < 1.2)).all()


def lines(volume, points):
    """Runs at a volume whose energies less those of the Hugoniot from
    (0, V0, 0) are the values of points at their temperatures."""
    at, runs = zip(*points.items())
    out = []
    for t, h in zip(at, runs):
        energy = h - 1.5 * N * K * t + 0.5 * N * K * t / volume * (V0 - volume)
        out.append(thermo(volume, t, energy, 0.0))
    return list(at), out


def test_several_states_at_a_volume():
    """Of three crossings where a phase changes, the one of the neighbors is
    taken with a warning that names all; without neighbors, or in the middle
    between two, none; phases given apart need no choice."""
    folded = {1000.0: -2.0, 2000.0: 1.0, 3000.0: -1.0, 4000.0: 2.0}
    at, runs = [], []
    for v, points in (
        (0.80 * V0, {1000.0: -0.6, 2000.0: 2.4}),  # 1200 K
        (0.75 * V0, {1000.0: -1.2, 2000.0: 1.8}),  # 1400 K
        (0.70 * V0, folded),
    ):
        t, r = lines(v, points)
        at, runs = at + t, runs + r
    with pytest.warns(UserWarning, match="have 3 states .* goes on from the neighb"):
        shock = shock_hugoniot(CELL, (0.0, V0, 0.0), at, runs)
    np.testing.assert_allclose(shock.temperature[:2], (1200, 1400), rtol=1e-6)
    # of the parabola -2.5 x^2 + 10.5 x - 10 through three of its runs
    assert shock.temperature[2] == pytest.approx(200 * (10.5 - 10.25**0.5), rel=1e-6)
    with pytest.warns(UserWarning, match="do not tell which"):
        alone = shock_hugoniot(CELL, (0.0, V0, 0.0), at[4:], runs[4:])
    assert np.isnan(alone.temperature).all() and np.isnan(alone.pressure).all()
    # one neighbor alone, halfway between two of the states
    t, r = lines(0.75 * V0, {1360.0: -1.0, 2360.0: 1.0})
    with pytest.warns(UserWarning, match="do not tell which"):
        shock_hugoniot(CELL, (0.0, V0, 0.0), t + at[4:], r + runs[4:])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        apart = shock_hugoniot(
            CELL, (0.0, V0, 0.0), at, runs, phases=["solid"] * 6 + ["liquid"] * 2
        )
    assert apart.phases == ("solid", "solid", "solid", "liquid")
    assert apart.temperature[3] == pytest.approx(3000 + 1000 / 3, rel=1e-6)
    assert apart.states["phase"].to_list() == ["solid"] * 6 + ["liquid"] * 2


def test_a_run_on_the_hugoniot_counts_once():
    """The distance zero at the first, a middle and the last temperature."""
    for points, root in (
        ({1000.0: 0.0, 2000.0: 1.0, 3000.0: 2.0}, 1000.0),
        ({1000.0: -1.0, 2000.0: 0.0, 3000.0: 1.0}, 2000.0),
        ({1000.0: -2.0, 2000.0: -1.0, 3000.0: 0.0}, 3000.0),
    ):
        from mdapy.properties._shock import _roots

        class Run:
            def __init__(self, t, h):
                self.temperature, self.means = t, (h, 0.0)

        found = _roots([Run(t, h) for t, h in points.items()])
        assert [r[0] for r in found] == pytest.approx([root])


def test_no_state_between_the_runs():
    for sign, word in ((1.0, "lower"), (-1.0, "higher")):
        at, runs = lines(0.8 * V0, {1000.0: sign, 2000.0: 2 * sign})
        with pytest.warns(UserWarning, match=f"no state on .* give {word}"):
            shock = shock_hugoniot(CELL, (0.0, V0, 0.0), at, runs)
        assert np.isnan(shock.temperature[0])
        assert shock.volume[0] == pytest.approx(0.8 * V0)


def test_an_expansion_has_no_shock():
    """A state at a larger volume than the reference has no velocity."""
    at, runs = lines(1.1 * V0, {1000.0: -1.0, 2000.0: 1.0})
    shock = shock_hugoniot(CELL, (0.0, V0, 0.0), at, runs)
    assert shock.temperature[0] == pytest.approx(1500.0)
    assert np.isnan(shock.shock_velocity[0])


def test_warnings_of_the_runs():
    at, runs = lines(0.8 * V0, {1000.0: -1.0, 2000.0: 1.0})
    with pytest.warns(UserWarning, match="not in equilibrium"):
        shock_hugoniot(CELL, (0.0, V0, 0.0), [1000.0, 2300.0], runs)
    slow = np.linspace(-1.0, 1.0, 50) * 0.2
    runs[0] = runs[0].with_columns(total_energy=runs[0]["total_energy"] + slow)
    with pytest.warns(UserWarning, match="correlation times long"):
        shock_hugoniot(CELL, (0.0, V0, 0.0), at, runs)


def test_beads_keep_their_kinetic_energy():
    """The kinetic energy of path integrals is an estimator of the quantum
    one: nothing is added to it."""
    at, runs = lines(0.8 * V0, {1000.0: -1.0, 2000.0: 1.0})
    quantum = [r.with_columns(ring_polymer_energy=pl.lit(1.0)) for r in runs]
    shock = shock_hugoniot(CELL, (0.0, V0, 0.0), at, quantum)
    assert (shock.states["kinetic_missing"] == 0.0).all()
    assert shock.states["energy"][0] == pytest.approx(runs[0]["total_energy"].mean())


def test_errors():
    at, runs = lines(0.8 * V0, {1000.0: -1.0, 2000.0: 1.0})
    reference = (0.0, V0, 0.0)
    for bad in (3.0, (0.0, V0), (0.0, -1.0, 0.0), (np.nan, V0, 0.0)):
        with pytest.raises(InvalidParameter, match="hugoniot"):
            shock_hugoniot(CELL, bad, at, runs)
    with pytest.raises(InvalidParameter, match="temperatures must be"):
        shock_hugoniot(CELL, reference, [1000.0, -1.0], runs)
    with pytest.raises(InvalidParameter, match="as many temperatures"):
        shock_hugoniot(CELL, reference, at[:1], runs)
    with pytest.raises(InvalidParameter, match="as many temperatures"):
        shock_hugoniot(CELL, reference, at, runs, phases=["solid"])
    with pytest.raises(InvalidParameter, match="as many temperatures"):
        shock_hugoniot(CELL, reference, [], [])
    with pytest.raises(MissingProperty, match="lacks the columns"):
        shock_hugoniot(CELL, reference, at, [runs[0], runs[1].drop("pressure")])
    with pytest.raises(InvalidParameter, match="two rows or more"):
        shock_hugoniot(CELL, reference, at, [runs[0], runs[1][:1]])
    drifting = runs[1].with_columns(volume=runs[1]["volume"] + np.arange(50) * 0.01)
    with pytest.raises(InvalidParameter, match="volume of run 1 changes"):
        shock_hugoniot(CELL, reference, at, [runs[0], drifting])
    with pytest.raises(InvalidParameter, match="93 directions"):
        shock_hugoniot(CELL.filter(np.arange(N) < 16), reference, at, runs)
    with pytest.raises(InvalidParameter, match="the same temperature"):
        shock_hugoniot(CELL, reference, [1000.0, 1000.0], [runs[0], runs[0]])
    bare = CELL.drop("element")
    with pytest.raises(MissingProperty, match="mass or an element"):
        shock_hugoniot(bare, reference, at, runs)
    heavy = bare.with_columns(mass=np.full(N, 26.9815385))
    a = shock_hugoniot(heavy, reference, at, runs)
    b = shock_hugoniot(CELL, reference, at, runs)
    assert a.density[0] == pytest.approx(b.density[0], rel=1e-9)


def test_copper_against_the_hugoniostat():
    """The Hugoniot of an EAM copper from runs at two volumes, and nphug at
    the pressures it finds: the same volume, temperature and velocities."""
    copper = EAM.zhou(["Cu"])
    crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=4)

    def nvt(system, t, seed):
        with MolecularDynamics(system, copper, timestep=0.002) as md:
            md.velocities(2 * t, seed=seed)
            md.run(1500, ensemble="nvt", temperature=t)
            kept = len(md.thermo)
            md.run(6000, ensemble="nvt", temperature=t, thermo=10)
            return md.system, md.thermo[kept:]

    start, cold = nvt(crystal, 300.0, 1)
    missing = 1.5 * K * 300.0
    e0 = cold["total_energy"].mean() + missing
    v0 = crystal.box.volume
    p0 = cold["pressure"].mean() + 2 * missing / (3 * v0) * GPA
    runs, at = [], []
    for k, (scale, temps) in enumerate(((0.95, (500, 900)), (0.92, (900, 1500)))):
        a = 3.615 * scale
        cell = build_crystal("fcc", a, elements="Cu", repeat=4)
        for t in temps:
            at.append(float(t))
            runs.append(nvt(cell, float(t), 5 + k)[1])
    shock = shock_hugoniot(crystal, (e0, v0, p0), at, runs)
    print("\n", shock.temperature, shock.temperature_error, shock.pressure)
    for k in range(2):
        with MolecularDynamics(start, copper, timestep=0.002) as md:
            md.run(
                9000, ensemble="nphug", pressure=float(shock.pressure[k]), thermo=10,
                thermostat_damping=0.1, barostat_damping=0.5,
                hugoniot=(e0 - missing, v0, cold["pressure"].mean()),
            )  # fmt: skip
            late = md.thermo[-600:]
        print(late["temperature"].mean(), late["volume"].mean() / shock.volume[k])
        assert late["volume"].mean() == pytest.approx(shock.volume[k], rel=2e-3)
        assert late["temperature"].mean() == pytest.approx(
            shock.temperature[k], rel=0.03
        )
        assert late["shock_velocity"].mean() == pytest.approx(
            shock.shock_velocity[k], rel=5e-3
        )
