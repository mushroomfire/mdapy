# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The two-temperature model, controls.TwoTemperature: the heat equation of
the electrons against its exact discrete solution, the energy of tables kept,
the energy of the atoms and the electrons kept together, the mean exchange of
a gas against its exact recursion, a coupling that changes with the
temperature of the electrons (a flat table bit for bit the number, the energy
kept, one cell against the two coupled equations), the grid against LAMMPS's fix ttm step by
step and the exchange against it in the mean, on the GPU stood in, the
energy of the electronic stopping into the cell of each atom, restarts, and
the errors."""

import math

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM, LAMMPS, LennardJones, _gpu
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.simulation import MolecularDynamics, _electrons, _integrator
from mdapy.simulation.controls import (
    Deform,
    ElectronicStopping,
    Langevin,
    Move,
    TwoTemperature,
)

from calculators.gpu_stand_in import stand_in

KB = 8.617333262e-5  # eV/K


def grid_of(control, lengths, n=None, start=None):
    """The electrons of n atoms spread evenly over the cells, all coupled."""
    h = np.diag(np.asarray(lengths, dtype=float))
    cells = int(np.prod(control.cells))
    counts = np.full(cells, 100.0 if n is None else n / cells)
    return _electrons.Electrons(control, h, np.zeros(3), counts, counts, start)


def gas(count, length, temperature, seed=0, device="cpu"):
    """Argon atoms that do not interact, in a cubic box, at a temperature."""
    rng = np.random.default_rng(seed)
    side = math.ceil(count ** (1 / 3))
    sites = np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), -1).reshape(
        -1, 3
    )
    positions = (sites[:count] + 0.5) * (length / side)
    mass = mdapy.elements.atomic_masses(["Ar"])[0]
    sigma = math.sqrt(KB * temperature / (mass * _integrator._MVV2E))
    v = rng.normal(size=(count, 3)) * sigma
    v -= v.mean(axis=0)
    system = mdapy.System(positions, mdapy.Box([length] * 3), elements="Ar")
    system = system.with_columns(velocities=v)
    return system, LennardJones({"Ar": (0.0, 3.405)}, 2.0, device=device)


def copper(repeat=(4, 4, 4), device="cpu"):
    system = build_crystal("fcc", 3.615, elements="Cu", repeat=repeat)
    return system, EAM.zhou(["Cu"], device=device)


# -- the heat equation of the electrons ---------------------------------------


def test_a_mode_of_the_grid_decays_as_its_exact_discrete_solution():
    """A product of cosines on the grid is an eigenvector of the explicit
    steps of fix ttm: each step multiplies it by 1 - 4 D h sum sin²(π m / N)
    / dx², with as many steps h in a time step as keep them stable."""
    cells, lengths = (12, 5, 4), (60.0, 30.0, 18.0)
    control = TwoTemperature(cells, 3e4, 50.0, 1e17, temperature=1000.0)
    e = grid_of(control, lengths)
    modes = (1, 2, 1)
    i = np.indices(cells)
    shape = np.prod(
        [np.cos(2 * np.pi * m * i[a] / cells[a]) for a, m in enumerate(modes)], axis=0
    )
    e.u = e.capacity.energy(1000.0 + 300.0 * shape)
    dt = 0.001
    count = e.inner_steps(dt)
    assert count > 1
    d = (50.0 * _electrons.CONDUCTIVITY) / (3e4 * _electrons.HEAT_CAPACITY)
    dx = np.array(lengths) / np.array(cells)
    h = dt / count
    factor = 1 - 4 * d * h * sum(math.sin(math.pi * m / n) ** 2 / x**2
                                 for m, n, x in zip(modes, cells, dx))  # fmt: skip
    assert 1.0 - 2.0 * d * (dt / count) * float((1 / dx**2).sum()) >= 0.0
    for _ in range(5):
        e.diffuse(dt)
    expected = 1000.0 + 300.0 * factor ** (5 * count) * shape
    np.testing.assert_allclose(e.temperatures, expected, rtol=1e-12)
    # a step short enough for one explicit step
    assert e.inner_steps(1e-7) == 1


def test_tables_keep_the_energy_of_the_electrons():
    """With the heat capacity and the conductivity tables of the
    temperature, the diffusion moves energy between the cells and keeps
    their sum; u(T) is the integral of the capacity and T(u) its inverse."""
    rng = np.random.default_rng(2)
    temperatures = np.array([300.0, 1000.0, 3000.0, 10000.0])
    capacity = (temperatures, [2e4, 6e4, 2e5, 2.5e5])
    conductivity = (temperatures, [400.0, 300.0, 150.0, 100.0])
    start = rng.uniform(200.0, 12000.0, (5, 4, 3))
    control = TwoTemperature((5, 4, 3), capacity, conductivity, 1e17, temperature=start)
    e = grid_of(control, (25.0, 20.0, 15.0))
    np.testing.assert_allclose(e.temperatures, start, rtol=1e-13)
    before = e.energy()
    for _ in range(20):
        e.diffuse(0.0005)
    assert e.energy() == pytest.approx(before, rel=1e-13)
    t = e.temperatures
    assert start.min() < t.min() and t.max() < start.max()
    # the energy of a temperature, by quadrature of the table
    grid = np.linspace(0.0, 12000.0, 1_200_001)
    c = np.interp(grid, *capacity) * _electrons.HEAT_CAPACITY
    integral = float(np.sum(0.5 * (c[1:] + c[:-1]) * np.diff(grid)))
    assert e.capacity.energy(12000.0) == pytest.approx(integral, rel=1e-10)
    assert e.capacity.energy(150.0) == pytest.approx(150.0 * c[0], rel=1e-14)


def test_the_steps_of_the_fastest_diffusivity_between_the_cells():
    """A conductivity that peaks at 1000 K between cells at 500 K and
    1500 K: the steps are those of the peak, not of the cells."""
    conductivity = ([100.0, 1000.0, 2000.0], [10.0, 1000.0, 10.0])
    start = np.array([500.0, 1500.0]).reshape(2, 1, 1)
    control = TwoTemperature((2, 1, 1), 3e4, conductivity, 1e17, temperature=start)
    e = grid_of(control, (10.0, 10.0, 10.0))
    peak = 1000.0 * _electrons.CONDUCTIVITY / (3e4 * _electrons.HEAT_CAPACITY)
    reach = 1 / 5.0**2 + 2 / 10.0**2
    assert e.inner_steps(0.01) == int(0.01 / (0.5 / (peak * reach))) + 1
    e.diffuse(0.01)
    assert 500.0 < e.temperatures.min() < e.temperatures.max() < 1500.0


def test_the_electrons_that_lose_too_much_stop_the_run(monkeypatch):
    control = TwoTemperature((2, 1, 1), 3e4, 1e5, 1e17, temperature=500.0)
    e = grid_of(control, (10.0, 10.0, 10.0))
    with pytest.raises(CalculationFailed, match="fell to zero"):
        e.take(np.array([1.0, 0.0]))
    with pytest.raises(CalculationFailed, match="steps in a time step"):
        e.diffuse(1.0)
    # an explicit step too long, were it taken, leaves cells below zero
    hot = TwoTemperature((2, 1, 1), 3e4, 1e5, 1e17, temperature=[[[100.0]], [[900.0]]])
    e = grid_of(hot, (10.0, 10.0, 10.0))
    monkeypatch.setattr(e, "inner_steps", lambda dt: 1)
    with pytest.raises(CalculationFailed, match="fell to zero"):
        e.diffuse(1e-3)


# -- with the atoms -------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_atoms_and_electrons_keep_their_energy(monkeypatch, device):
    """A gas of atoms that do not interact, whose energy changes only by
    the heat the electrons give: the two together keep their energy to the
    rounding (on the GPU, of its sums in fixed point)."""
    monkeypatch.setattr(_gpu, "cuda", stand_in)
    system, argon = gas(64, 40.0, 300.0, device=device)
    control = TwoTemperature((2, 2, 2), 3e4, 100.0, 3e17, temperature=5000.0, seed=4)
    with MolecularDynamics(system, argon, timestep=0.002) as md:
        md.run(200, controls=[control], thermo=10)
        t = md.thermo
    total = t["total_energy"].to_numpy() + t["electron_energy"].to_numpy()
    assert t["temperature"][-1] > 2 * t["temperature"][0]  # the atoms took heat
    np.testing.assert_allclose(total, total[0], rtol=0, atol=1e-11)
    mean = t["electron_temperature"].to_numpy()
    assert mean[0] == pytest.approx(5000.0) and mean[-1] < 4000.0


def test_the_mean_exchange_of_a_gas_is_its_recursion():
    """For a gas in one cell the mean kinetic energy E and the energy of
    the electrons U follow, half a step after another, E' = c² E + (1 - c²)
    3/2 N k U / (C V) and U' = U - (E' - E), c = exp(-Γ dt / 2), Γ = G /
    (3 n k): the mean of eight runs follows it to its noise."""
    count, length = 1000, 100.0
    g, c_e = 1e17, 2e4  # W/(m³ K), J/(m³ K): the electrons hold as much heat as the gas
    runs = []
    for seed in range(1, 9):
        system, argon = gas(count, length, 300.0, seed=seed)
        control = TwoTemperature((1, 1, 1), c_e, 0.0, g, temperature=3000.0, seed=seed)
        with MolecularDynamics(system, argon, timestep=0.002) as md:
            md.run(500, controls=[control], thermo=50)
            runs.append(md.thermo)
    kinetic = np.mean([t["kinetic_energy"].to_numpy() for t in runs], axis=0)
    electrons = np.mean([t["electron_energy"].to_numpy() for t in runs], axis=0)
    volume = length**3
    capacity = c_e * _electrons.HEAT_CAPACITY * volume  # eV/K
    rate = g * _electrons.COUPLING / (3 * count / volume * _integrator._KB)
    c2 = math.exp(-rate * 0.002)  # c² of half a step
    e, u = kinetic[0], 3000.0 * capacity
    expected = [(e, u)]
    for _ in range(500):
        for _ in range(2):
            new = c2 * e + (1 - c2) * 1.5 * count * _integrator._KB * u / capacity
            e, u = new, u - (new - e)
        expected.append((e, u))
    expected = np.array(expected)[::50]
    # the noise of the mean of eight runs: under 1 % of either
    np.testing.assert_allclose(kinetic, expected[:, 0], rtol=0.03)
    np.testing.assert_allclose(electrons, expected[:, 1], rtol=0.03)
    # and it reaches the temperature both share
    shared = (3000.0 * capacity + 1.5 * count * _integrator._KB * 300.0) / (
        capacity + 1.5 * count * _integrator._KB
    )
    assert electrons[-1] / capacity == pytest.approx(shared, rel=0.03)


def test_the_gpu_steps_as_the_processor(monkeypatch):
    """Copper with the same seeds on the processor and on the GPU stood in:
    the same noise, the same steps, the grid to the fixed point of the
    device's sums."""
    monkeypatch.setattr(_gpu, "cuda", stand_in)
    out = []
    for device in ("cpu", "cuda"):
        system, potential = copper(device=device)
        control = TwoTemperature(
            (2, 3, 2), 3e4, 100.0, 1e17, temperature=2000.0, seed=7
        )
        with MolecularDynamics(system, potential, timestep=0.001) as md:
            md.velocities(300.0, seed=1)
            md.run(30, controls=[control], thermo=10)
            out.append((md.system, md.electron_temperatures, md.thermo))
    (a, ga, ta), (b, gb, tb) = out
    np.testing.assert_allclose(b["positions"], a["positions"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(b["velocities"], a["velocities"], rtol=0, atol=1e-7)
    np.testing.assert_allclose(gb, ga, rtol=1e-9)
    np.testing.assert_allclose(
        tb["electron_energy"].to_numpy(), ta["electron_energy"].to_numpy(), rtol=1e-9
    )


# -- a coupling that changes with the temperature of the electrons ---------------

STEEP = ([300.0, 3000.0], [2e16, 2e17])  # W/(m³ K), ten times from 300 to 3000 K


def test_the_rate_of_each_cell_is_that_of_its_temperature():
    """Γ = G(T_e) / (3 n k) of each cell, G linear between the temperatures of
    its table and its end values beyond them; c1 and c2 of half a step."""
    start = np.array([[[100.0, 300.0, 1650.0, 3000.0, 9000.0]]])
    control = TwoTemperature((1, 1, 5), 3e4, 0.0, STEEP, temperature=start)
    e = grid_of(control, (10.0, 10.0, 50.0), n=40)
    g = np.array([2e16, 2e16, 1.1e17, 2e17, 2e17]) * _electrons.COUPLING
    expected = g / (3 * 40 / 5000.0 * _integrator._KB)
    np.testing.assert_allclose(e.rates(), expected, rtol=1e-13)
    c1, c2 = _electrons.mean_rate(expected, 0.002)
    np.testing.assert_allclose(c1, np.exp(-0.001 * expected), rtol=1e-15)
    np.testing.assert_allclose(c1**2 + c2**2, 1.0, rtol=1e-15)
    one = TwoTemperature((1, 1, 5), 3e4, 0.0, 1.1e17, temperature=start)
    np.testing.assert_array_equal(
        grid_of(one, (10.0, 10.0, 50.0), n=40).rates(), np.full(5, e.rates()[2])
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_a_flat_table_of_the_coupling_is_the_number(monkeypatch, device):
    """A table whose values are all G steps as G itself, bit for bit: what
    is established for a number, as against fix ttm, holds for the tables."""
    monkeypatch.setattr(_gpu, "cuda", stand_in)
    start = np.linspace(500.0, 4000.0, 12).reshape(2, 3, 2)
    out = []
    for coupling in (1e17, ([200.0, 900.0, 6000.0], [1e17, 1e17, 1e17])):
        system, potential = copper(device=device)
        control = TwoTemperature(
            (2, 3, 2), 3e4, 0.0, coupling, temperature=start, seed=7
        )
        with MolecularDynamics(system, potential, timestep=0.001) as md:
            md.velocities(300.0, seed=1)
            md.run(40, controls=[control], thermo=10)
            out.append((md.system, md.electron_temperatures, md.thermo))
    (a, ga, ta), (b, gb, tb) = out
    assert np.ptp(ga) > 100.0 and ga.mean() < start.mean() - 100.0
    np.testing.assert_array_equal(b["positions"], a["positions"])
    np.testing.assert_array_equal(b["velocities"], a["velocities"])
    np.testing.assert_array_equal(gb, ga)
    for name in ("electron_energy", "total_energy"):
        np.testing.assert_array_equal(tb[name].to_numpy(), ta[name].to_numpy())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_a_steep_coupling_keeps_the_energy(monkeypatch, device):
    """Cells from 400 to 6000 K whose coupling differs ten times, without
    conduction, so that the cells stay apart: the atoms and the electrons
    keep their energy together to the rounding, and the hot cells, which
    couple more strongly, lose more of their difference to the atoms."""
    monkeypatch.setattr(_gpu, "cuda", stand_in)
    system, argon = gas(512, 80.0, 300.0, device=device)
    start = np.array([400.0, 6000.0])[:, None, None] * np.ones((2, 2, 2))
    control = TwoTemperature((2, 2, 2), 3e4, 0.0, STEEP, temperature=start, seed=4)
    with MolecularDynamics(system, argon, timestep=0.002) as md:
        md.run(200, controls=[control], thermo=10)
        t, grid = md.thermo, md.electron_temperatures
    total = t["total_energy"].to_numpy() + t["electron_energy"].to_numpy()
    assert t["temperature"][-1] > 2 * t["temperature"][0]  # the atoms took heat
    np.testing.assert_allclose(total, total[0], rtol=0, atol=1e-10)
    assert grid[1].mean() < 5000.0 and abs(grid[0].mean() - 400.0) < 100.0


def relaxed(g, t_e, t_a, capacity, atoms, volume, times):
    """T_e and T of the atoms of a gas at times (ps) by Runge-Kutta steps of
    C dT_e/dt = -G(T_e) V (T_e - T), 3/2 N k dT/dt = +G(T_e) V (T_e - T)."""

    def slope(y):
        flow = g(y[0]) * volume * (y[0] - y[1])
        return np.array([-flow / capacity, flow / atoms])

    y, now, h, out = np.array([t_e, t_a]), 0.0, 1e-4, []
    for at in times:
        for _ in range(round((at - now) / h)):
            k1 = slope(y)
            k2 = slope(y + 0.5 * h * k1)
            k3 = slope(y + 0.5 * h * k2)
            k4 = slope(y + h * k3)
            y = y + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        now = at
        out.append(y)
    return np.array(out)


def test_one_cell_with_a_table_follows_the_two_equations():
    """A gas in one cell, G = a + b T_e ten times larger at 3000 K than at
    300 K: the temperatures of the electrons and of the atoms, the mean of
    sixteen runs, follow the two coupled equations, integrated here by
    Runge-Kutta steps, within the noise of the mean; with G constant at
    either end of the path they would not. At the end both are at the
    temperature that energy alone gives, whatever G."""
    count, length, c_e, dt, steps = 1000, 100.0, 2e4, 0.002, 1000
    runs = []
    for seed in range(1, 17):
        system, argon = gas(count, length, 300.0, seed=seed)
        control = TwoTemperature((1, 1, 1), c_e, 0.0, STEEP, temperature=3000.0, seed=seed)  # fmt: skip
        with MolecularDynamics(system, argon, timestep=dt) as md:
            md.run(steps, controls=[control], thermo=25)
            t = md.thermo
            runs.append((t["electron_temperature"].to_numpy(), t["temperature"].to_numpy(), t["kinetic_energy"].to_numpy()))  # fmt: skip
    runs = np.array(runs)
    volume = length**3
    capacity = c_e * _electrons.HEAT_CAPACITY * volume  # eV/K
    # the temperature of thermo counts 3 N - 3 directions; the equations take
    # the heat the atoms hold per kelvin of it
    atoms = float((runs[:, 2, 1:] / runs[:, 1, 1:]).mean())
    assert atoms == pytest.approx(1.5 * (count - 1) * KB, rel=1e-8)
    times = np.arange(0, steps + 1, 25) * dt
    start = runs[:, 1, 0].mean()

    def table(t_e):
        return np.interp(t_e, *STEEP) * _electrons.COUPLING

    mean = runs[:, :2].mean(axis=0)
    error = runs[:, :2].std(axis=0, ddof=1) / np.sqrt(len(runs))
    expected = relaxed(table, 3000.0, start, capacity, atoms, volume, times[1:]).T
    # four standard errors of the mean, and 0.2 % for the step of the dynamics,
    # which holds the rate of a step at its start
    off = np.abs(mean[:, 1:] - expected)
    bound = 4.0 * error[:, 1:] + 2e-3 * expected
    assert (off < bound).all(), f"off by up to {(off / bound).max():.2f} of the bound"
    for g in (2e17, 2e16):  # G of 3000 K and of 300 K all the way
        other = relaxed(lambda t: g * _electrons.COUPLING + 0 * t, 3000.0, start,
                        capacity, atoms, volume, times[1:]).T  # fmt: skip
        assert (np.abs(mean[:, 1:] - other) > 3 * bound).any()
    shared = (3000.0 * capacity + start * atoms) / (capacity + atoms)
    assert expected[0, -1] == pytest.approx(shared, rel=2e-3)
    for k in range(2):
        assert abs(mean[k, -1] - shared) < 4.0 * error[k, -1] + 2e-3 * shared


def test_a_table_of_the_coupling_on_the_gpu_as_on_the_processor(monkeypatch):
    """Copper whose cells start from 500 to 4000 K with the steep coupling,
    on the processor and on the GPU stood in: the same steps, the grid to
    the fixed point of the device's sums."""
    monkeypatch.setattr(_gpu, "cuda", stand_in)
    start = np.linspace(500.0, 4000.0, 12).reshape(2, 3, 2)
    out = []
    for device in ("cpu", "cuda"):
        system, potential = copper(device=device)
        control = TwoTemperature((2, 3, 2), 3e4, 0.0, STEEP, temperature=start, seed=7)  # fmt: skip
        with MolecularDynamics(system, potential, timestep=0.001) as md:
            md.velocities(300.0, seed=1)
            md.run(30, controls=[control], thermo=10)
            out.append((md.system, md.electron_temperatures))
    (a, ga), (b, gb) = out
    np.testing.assert_allclose(b["positions"], a["positions"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(b["velocities"], a["velocities"], rtol=0, atol=1e-7)
    np.testing.assert_allclose(gb, ga, rtol=1e-9)
    assert np.ptp(ga) > 1000.0  # the cells stayed apart


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_the_stopping_heats_the_electrons_of_the_cell_of_the_atom(monkeypatch, device):
    """A fast atom slowed by an ElectronicStopping gives the electrons of its
    cell what it loses, S |v| dt a step, which thermo records too; the
    electrons do not conduct, and their coupling is too weak to count."""
    monkeypatch.setattr(_gpu, "cuda", stand_in)
    system, argon = gas(8, 20.0, 10.0, device=device)
    v = system["velocities"].copy()
    v[5] = [80.0, 30.0, -20.0]
    system = system.with_columns(velocities=v)
    energies = np.array([1.0, 100.0, 1000.0, 10000.0])
    stopping = ElectronicStopping({"Ar": (energies, [0.5, 2.0, 5.0, 9.0])},
                                  min_energy=5.0, min_neighbors=0)  # fmt: skip
    control = TwoTemperature((2, 2, 2), 3e4, 0.0, 1e-3, temperature=300.0, seed=2)
    with MolecularDynamics(system, argon, timestep=0.001) as md:
        md.run(1, controls=[stopping, control])
        grid = md.electron_temperatures
        lost = md.thermo["electronic_loss"][-1]
    assert lost > 0.0
    volume = (10.0**3) * 3e4 * _electrons.HEAT_CAPACITY  # eV/K of a cell
    heat = (grid - 300.0) * volume
    cell = tuple(np.floor(system["positions"][5] / 10.0).astype(int))
    assert heat[cell] == pytest.approx(lost, rel=1e-9)
    heat[cell] = 0.0
    np.testing.assert_allclose(heat, 0.0, atol=1e-12)


def test_runs_go_on_from_the_grid_the_last_left():
    """A TwoTemperature without a temperature takes the grid of the last
    run, its own shape only; the first needs one."""
    system, argon = gas(27, 30.0, 300.0)
    first = TwoTemperature((3, 1, 1), 3e4, 10.0, 1e17, temperature=[[[900.0]], [[1200.0]], [[600.0]]], seed=1)  # fmt: skip
    with MolecularDynamics(system, argon, timestep=0.002) as md:
        assert md.electron_temperatures is None
        with pytest.raises(InvalidParameter, match="needs the temperature"):
            md.run(1, controls=[TwoTemperature((3, 1, 1), 3e4, 10.0, 1e17)])
        md.run(10, controls=[first])
        grid = md.electron_temperatures
        assert grid.shape == (3, 1, 1)
        md.run(5)  # the grid waits
        np.testing.assert_array_equal(md.electron_temperatures, grid)
        # coupled too weakly to count, the grid only conducts, from where it was
        then = TwoTemperature((3, 1, 1), 3e4, 10.0, 1e-3, seed=2)
        md.run(10, controls=[then])
        e = grid_of(then, (30.0, 30.0, 30.0), len(system), start=grid)
        for _ in range(10):
            e.diffuse(0.002)
        np.testing.assert_allclose(md.electron_temperatures, e.temperatures, rtol=1e-12)
        with pytest.raises(InvalidParameter, match="on \\(3, 1, 1\\) cells"):
            md.run(1, controls=[TwoTemperature((2, 1, 1), 3e4, 10.0, 1e17)])
        t = md.thermo
    # steps 0, 10, 15, 25: null at the end of the run without one
    assert t["electron_temperature"].is_null().to_list() == [False, False, True, False]


def test_a_run_finished_from_its_restart_is_the_run(tmp_path):
    system, potential = copper((3, 3, 3))
    control = TwoTemperature((3, 3, 3), 3e4, 100.0, 1e17, temperature=1500.0, seed=5)
    with MolecularDynamics(system, potential, timestep=0.002) as md:
        md.velocities(300, seed=1)
        md.run(40, controls=[control], thermo=10)
        whole = (md.system, md.thermo, md.electron_temperatures)
    path = tmp_path / "md.restart"
    with MolecularDynamics(system, potential, timestep=0.002) as md:
        md.velocities(300, seed=1)
        frames = md.iterate(40, controls=[control], thermo=10, save_every=20,
                            restart=path, restart_every=20)  # fmt: skip
        for frame in frames:
            if frame.info["timestep"] >= 40:
                break
        frames.close()
    again = MolecularDynamics.load(path, potential)
    assert again.step == 20
    again.resume()
    a, ta, ga = whole
    np.testing.assert_allclose(
        again.system["positions"], a["positions"], rtol=0, atol=1e-11
    )
    np.testing.assert_allclose(again.electron_temperatures, ga, rtol=1e-12)
    for name in ("electron_temperature", "electron_energy", "total_energy"):
        np.testing.assert_allclose(
            again.thermo[name].to_numpy(), ta[name].to_numpy(), rtol=1e-11
        )


# -- against LAMMPS ------------------------------------------------------------


@pytest.fixture(scope="module")
def lammps_copper(tmp_path_factory):
    pytest.importorskip("lammps")
    path = tmp_path_factory.mktemp("eam") / "Cu.eam.alloy"
    EAM.zhou(["Cu"]).write(path)
    return LAMMPS(f"pair_style eam/alloy\npair_coeff * * {path} Cu", ["Cu"])


def test_the_grid_steps_as_fix_ttm(lammps_copper):
    """The same random grid through fix ttm (MolecularDynamics with a LAMMPS
    calculator) and through MDAPY's electrons, the coupling too weak to
    count: the grid of each step to the rounding."""
    rng = np.random.default_rng(3)
    start = rng.uniform(500.0, 3000.0, (4, 3, 5))
    control = TwoTemperature((4, 3, 5), 3e4, 200.0, 1e-3, temperature=start, seed=9)
    system, _ = copper()
    with MolecularDynamics(system, lammps_copper, timestep=0.001) as md:
        md.run(25, controls=[control], thermo=5)
        grid, t = md.electron_temperatures, md.thermo
    e = grid_of(control, np.diag(system.box.matrix), len(system))
    means = [e.temperatures.mean()]
    for step in range(25):
        e.diffuse(0.001)
        if (step + 1) % 5 == 0:
            means.append(e.temperatures.mean())
    np.testing.assert_allclose(grid, e.temperatures, rtol=1e-11)
    np.testing.assert_allclose(t["electron_temperature"].to_numpy(), means, rtol=1e-11)
    np.testing.assert_allclose(t["electron_energy"].to_numpy(),
                               np.array(means) * e.capacity(1.0) * e.volume * e.u.size, rtol=1e-11)  # fmt: skip


def test_the_exchange_as_fix_ttm_in_the_mean():
    """A gas heated by its electrons in LAMMPS (fix ttm, pair_style zero)
    and in MDAPY: the mean temperatures of the atoms and of the electrons
    of sixteen runs each agree to their noise, a few tenths of a percent."""
    pytest.importorskip("lammps")
    zero = LAMMPS("pair_style zero 2.0\npair_coeff * *", ["Ar"])
    count, length = 1000, 100.0
    curves = {}
    for name in ("lammps", "mdapy"):
        runs = []
        for seed in range(1, 17):
            system, argon = gas(count, length, 300.0, seed=seed)
            control = TwoTemperature((2, 1, 1), 2e4, 50.0, 1e17, temperature=3000.0, seed=seed)  # fmt: skip
            with MolecularDynamics(system, zero if name == "lammps" else argon, timestep=0.002) as md:  # fmt: skip
                md.run(300, controls=[control], thermo=30)
                runs.append(md.thermo)
        curves[name] = [
            np.mean([t[c].to_numpy() for t in runs], axis=0)
            for c in ("temperature", "electron_temperature")
        ]
    for a, b in zip(curves["lammps"], curves["mdapy"]):
        np.testing.assert_allclose(b, a, rtol=0.03)
    assert curves["mdapy"][1][-1] < 0.6 * 3000.0


# -- the errors -----------------------------------------------------------------


def test_what_it_refuses(lammps_copper, tmp_path):
    system, potential = copper((2, 2, 2))
    n = len(system)
    good = dict(temperature=1000.0)
    for bad, match in (
        (dict(cells=(2, 2)), "three positive integers"),
        (dict(cells=(2, 0, 2)), "three positive integers"),
        (dict(cells=(2.0, 2.0, 2.0)), "three positive integers"),
        (dict(heat_capacity=0.0), "heat_capacity must be positive"),
        (dict(heat_capacity=([1.0], [1.0])), "two or more positive ascending"),
        (dict(heat_capacity="x"), "a number in J/"),
        (dict(conductivity=-1.0), "conductivity must be not negative"),
        (
            dict(conductivity=([10.0, 5.0], [1.0, 2.0])),
            "two or more positive ascending",
        ),
        (dict(coupling=0.0), "coupling must be positive"),
        (dict(coupling=([300.0, 3000.0], [1e17, 0.0])), "values that are positive"),
        (dict(coupling=([300.0, 300.0], [1e17, 2e17])), "table of coupling"),
        (dict(coupling="x"), "a number in W/"),
        (dict(temperature=-5.0), "temperature must be positive"),
        (dict(temperature=np.ones((2, 2, 1))), "one for each of the"),
        (dict(seed=0), "seed must be a positive integer"),
        (dict(mask=np.ones(n)), "bool mask"),
    ):
        args = dict(
            cells=(2, 2, 2), heat_capacity=3e4, conductivity=100.0, coupling=1e17
        )
        args.update(good)
        args.update(bad)
        with pytest.raises(InvalidParameter, match=match):
            TwoTemperature(**args)
    control = TwoTemperature((2, 2, 2), 3e4, 100.0, 1e17, temperature=1000.0)
    assert "every atom" in repr(control) and not control.tables
    table = TwoTemperature((2, 2, 2), ([1.0, 2.0], [3e4, 4e4]), 100.0, 1e17)
    assert "table of 2" in repr(table) and table.tables
    half = np.arange(n) < n // 2
    with MolecularDynamics(system, potential, timestep=0.001) as md:
        for controls, match in (
            ([control, control], "one TwoTemperature"),
            (
                [TwoTemperature((2, 2, 2), 3e4, 1.0, 1e17, mask=half[:3])],
                "one value for each",
            ),
            ([control, Langevin(half, 300.0)], "in a Langevin bath"),
            ([control, Move(half, [1.0, 0.0, 0.0])], "moved by a control is coupled"),
            ([control, Deform(xx=0.01)], "with a Deform"),
            (
                [
                    TwoTemperature(
                        (2, 2, 2),
                        3e4,
                        1.0,
                        1e17,
                        temperature=10.0,
                        mask=np.zeros(n, bool),
                    )
                ],
                "atoms coupled",
            ),  # fmt: skip
        ):
            with pytest.raises(InvalidParameter, match=match):
                md.run(1, controls=controls)
        with pytest.raises(InvalidParameter, match='use it with "nve"'):
            md.run(1, ensemble="nvt", temperature=300.0, controls=[control])
    tilted = system.with_box(
        system.box.matrix + np.array([[0, 0, 0], [1.0, 0, 0], [0, 0, 0]])
    )
    open_box = system.with_box(mdapy.Box(system.box.matrix, pbc=(True, True, False)))
    for other, match in ((tilted, "orthogonal box"), (open_box, "periodic in every")):
        for calculator in (potential, lammps_copper):
            with MolecularDynamics(other, calculator, timestep=0.001) as md:
                with pytest.raises(InvalidParameter, match=match):
                    md.run(1, controls=[control])
    stopping = ElectronicStopping({"Cu": ([1.0, 10.0], [1.0, 2.0])})
    with MolecularDynamics(system, lammps_copper, timestep=0.001) as md:
        for controls, match in (
            ([table], "MDAPY's own dynamics"),
            ([control, stopping], "MDAPY's own dynamics"),
        ):
            with pytest.raises(InvalidParameter, match=match):
                md.run(1, controls=controls)
        with pytest.raises(InvalidParameter, match="needs the temperature"):
            md.run(1, controls=[TwoTemperature((2, 2, 2), 3e4, 100.0, 1e17)])
    # fix ttm couples with one friction for all: one mass only
    path = tmp_path / "CuNi.eam.alloy"
    EAM.zhou(["Cu", "Ni"]).write(path)
    alloy = system.with_columns(element=np.where(half, "Cu", "Ni"))
    both = LAMMPS(f"pair_style eam/alloy\npair_coeff * * {path} Cu Ni", ["Cu", "Ni"])
    with MolecularDynamics(alloy, both, timestep=0.001) as md:
        with pytest.raises(InvalidParameter, match="one mass"):
            md.run(1, controls=[control])
