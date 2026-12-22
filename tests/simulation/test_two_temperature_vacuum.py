# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The two-temperature model in a box that the atoms fill only in part: a
box they fill steps as before, bit for bit, against the arithmetic of 2.4.0a1
kept here; the energy of the atoms and the electrons kept to the rounding
while cells gain and lose their electrons; the changes of the cells one by
one; no heat across vacuum, and a film whose modes decay as their exact
discrete solution; the rate of a film that of its own density, by the exact
recursion of the mean; the density of the material; the GPU stood in as the
processor; restarts; LAMMPS's fix ttm/mod, live, for the conduction beside
vacuum and for the mean exchange of a film; and the errors."""

import math

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM, LAMMPS, LennardJones, Springs, _gpu
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.simulation import MolecularDynamics, _dynamics, _electrons, _integrator
from mdapy.simulation.controls import ElectronicStopping, TwoTemperature
from simulation.two_temperature_cases import (
    FILLED,
    KB,
    MASS,
    Before,
    counts_of,
    filled_run,
    flying,
    in_parts,
    slab,
)

from calculators.gpu_stand_in import stand_in


def grid_of(control, lengths, counts, coupled=None, start=None, last=None):
    h = np.diag(np.asarray(lengths, dtype=float))
    counts = np.asarray(counts, dtype=float).ravel()
    coupled = counts if coupled is None else np.asarray(coupled, dtype=float).ravel()
    return _electrons.Electrons(control, h, np.zeros(3), counts, coupled, start, last)


# -- a box the atoms fill: the steps of 2.4.0a1 ---------------------------------


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("kind", list(FILLED))
def test_a_filled_box_steps_as_before_bit_for_bit(monkeypatch, kind, device):
    """Copper in every cell, with numbers, tables, a mask and an electronic
    stopping, two runs each: the positions, the velocities, the grid and the
    records equal those of the electrons of 2.4.0a1, bit for bit."""
    monkeypatch.setattr(_gpu, "cuda", stand_in)
    a, ga, ta = filled_run(kind, device)
    monkeypatch.setattr(_electrons, "Electrons", Before)
    b, gb, tb = filled_run(kind, device)
    np.testing.assert_array_equal(a["positions"], b["positions"])
    np.testing.assert_array_equal(a["velocities"], b["velocities"])
    np.testing.assert_array_equal(ga, gb)
    assert np.isfinite(ga).all() and abs(ga.mean() - 2250.0) > 100.0
    for name in ("electron_temperature", "electron_energy", "total_energy"):
        np.testing.assert_array_equal(ta[name].to_numpy(), tb[name].to_numpy())


# -- the energy through the changes of the cells --------------------------------


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_the_energy_is_kept_while_cells_gain_and_lose_electrons(monkeypatch, device):
    """The slabs spread into the vacuum and pass through each other: cells
    gain their electrons and lose them many times, every cell is vacuum at
    some time, and the atoms and the electrons together keep their energy
    to the rounding."""
    monkeypatch.setattr(_gpu, "cuda", stand_in)
    held, counts, _, t = flying(device, 1e16)
    gained = (held[1:] & ~held[:-1]).sum()
    emptied = (~held[1:] & held[:-1]).sum()
    assert gained >= 10 and emptied >= 10
    assert not held.all(axis=0).any()
    # a cell holds electrons from 10 atoms, a tenth of the 100 of the slabs
    np.testing.assert_array_equal(held, counts >= 10)
    electrons = t["electron_energy"].to_numpy()
    total = t["total_energy"].to_numpy() + electrons
    assert abs(electrons[-1] - electrons[0]) > 1.0 and abs(total).max() > 100.0
    np.testing.assert_allclose(total, total[0], rtol=1e-12)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_the_energy_of_a_stopping_is_kept_through_the_changes(monkeypatch, device):
    """The same slabs slowed by an electronic stopping, their coupling too
    weak to count: the electrons gain what the stopping takes, to the
    rounding, through the changes of the cells and with atoms that lose
    energy in cells without electrons, which goes to the nearest cells."""
    monkeypatch.setattr(_gpu, "cuda", stand_in)
    energies = np.array([0.01, 1.0, 100.0])
    stopping = ElectronicStopping(
        {"Ar": (energies, [2e-4, 2e-3, 2e-2])}, min_energy=0.05
    )
    held, counts, lost, t = flying(device, 1e-3, [stopping])
    assert (held[1:] != held[:-1]).sum() >= 20
    assert ((counts > 0) & ~held).any(axis=(1, 2, 3)).sum() >= 10  # atoms in vacuum
    electrons = t["electron_energy"].to_numpy()
    assert min(lost) > 0.01
    assert electrons[-1] - electrons[0] == pytest.approx(sum(lost), rel=1e-11)


def test_a_cell_gains_and_loses_its_electrons_with_their_energy():
    """The changes one by one on a row of cells 5 Å long, ten atoms in a
    cell of the material: a cell that gains its electrons takes half of
    those of its one neighbor, a third of each of two; one that loses them
    gives them to its neighbors in equal parts, or all to the nearest cell
    however far; a uniform temperature stays uniform; the energy stays."""
    control = TwoTemperature((1, 1, 8), 3e4, 10.0, 1e17, temperature=1000.0)
    counts = np.array([0, 10, 10, 10, 0, 0, 10, 0.0])
    e = grid_of(control, (10.0, 10.0, 40.0), counts)
    assert e.least == pytest.approx(1.0)
    assert e.active.ravel().tolist() == [False, True, True, True, False, False, True, False]  # fmt: skip
    assert not e.full
    t = e.temperatures.ravel()
    assert np.isnan(t[[0, 4, 5, 7]]).all()
    np.testing.assert_allclose(t[[1, 2, 3, 6]], 1000.0, rtol=1e-15)
    assert e.mean() == pytest.approx(1000.0, rel=1e-15)
    np.testing.assert_allclose(e.felt()[[0, 1]], [0.0, 1000.0], rtol=1e-15)
    assert e.rates()[0] == 0.0 and e.rates()[1] > 0.0
    energy = e.energy()
    one = e.u[0, 0, 1]
    assert energy == pytest.approx(4 * one * e.volume)
    # nothing changes: the same arrays
    u = e.u
    e.switch(counts)
    assert e.u is u
    # cell 4 gains its electrons from cell 3 alone: half of them each
    counts[4] = 1.0
    e.switch(counts)
    np.testing.assert_allclose(e.u.ravel()[[3, 4]], [0.5 * one, 0.5 * one], rtol=1e-15)
    assert e.energy() == pytest.approx(energy, rel=1e-15)
    # cell 5, between 4 and 6, a third of each: uniform, were they equal
    counts[5] = 3.0
    e.switch(counts)
    np.testing.assert_allclose(
        e.u.ravel()[[4, 5, 6]], [one / 3, one / 3 + one / 6, 2 * one / 3], rtol=1e-15
    )
    assert e.energy() == pytest.approx(energy, rel=1e-15)
    # cell 5 loses them again, to 4 and 6 in halves
    before = e.u.ravel().copy()
    counts[5] = 0.0
    e.switch(counts)
    np.testing.assert_allclose(
        e.u.ravel()[[4, 5, 6]],
        [before[4] + 0.5 * before[5], 0.0, before[6] + 0.5 * before[5]],
        rtol=1e-15,
    )
    # cell 6, alone, gives all to the nearest across the periodic box: cell 4
    # is two cells away, cell 1 three
    before = e.u.ravel().copy()
    counts[6] = 0.0
    e.switch(counts)
    assert e.u.ravel()[4] == pytest.approx(before[4] + before[6], rel=1e-15)
    assert e.energy() == pytest.approx(energy, rel=1e-15)
    # a uniform film stays uniform when its surface moves by a cell
    even = grid_of(control, (10.0, 10.0, 40.0), [0, 10, 10, 10, 0, 0, 0, 0.0])
    even.switch(np.array([0, 10, 10, 10, 10, 0, 0, 0.0]))
    assert even.temperatures[0, 0, 3] == even.temperatures[0, 0, 4]
    assert even.temperatures[0, 0, 3] == pytest.approx(500.0, rel=1e-15)
    assert even.mean() == pytest.approx(750.0)
    # a cell that gains its electrons while its neighbor loses them takes them
    # along: a layer that flies through the grid carries its electrons
    fly = grid_of(control, (10.0, 10.0, 40.0), [0, 0, 10, 0, 0, 0, 0, 0.0])
    fly.switch(np.array([0, 0, 0, 10, 0, 0, 0, 0.0]))
    assert fly.active.ravel().tolist() == [False] * 3 + [True] + [False] * 4
    assert fly.temperatures[0, 0, 3] == pytest.approx(1000.0, rel=1e-15)
    # the last cell emptied: nothing holds the electrons
    with pytest.raises(CalculationFailed, match="holds electrons any more"):
        fly.switch(np.zeros(8))


def test_a_layer_of_cells_changes_at_once_and_stays_even():
    """All the cells of a layer that change in one step do so together: the
    film grows by a layer of 2 x 3 cells and loses it, and flies on by a
    layer, with a temperature even in the plane of the layers each time,
    whatever the order of the cells; two cells that gain their electrons
    beside one take a third of its energy each."""
    cells, lengths = (2, 3, 8), (10.0, 15.0, 40.0)
    control = TwoTemperature(cells, 3e4, 10.0, 1e17, temperature=900.0)

    def layers(*filled):
        counts = np.zeros(cells)
        counts[:, :, list(filled)] = 10.0
        return counts

    e = grid_of(control, lengths, layers(2, 3))
    one, energy = e.u[0, 0, 2], e.energy()
    for filled, expected in (
        ((2, 3, 4), {2: 1.0, 3: 0.5, 4: 0.5}),  # it grows
        ((2, 3), {2: 1.0, 3: 1.0}),  # and loses the layer again
        ((3, 4), {3: 1.5, 4: 0.5}),  # flies on: 4 takes half of 3, which gets 2
        ((2, 3, 4, 5), {2: 0.75, 3: 0.75, 4: 0.25, 5: 0.25}),
    ):
        e.switch(layers(*filled))
        wanted = np.zeros(cells)
        for k, value in expected.items():
            wanted[:, :, k] = value * one
        np.testing.assert_allclose(e.u, wanted, rtol=1e-14, atol=0)
        assert e.energy() == pytest.approx(energy, rel=1e-14)
    row = TwoTemperature((1, 1, 8), 3e4, 10.0, 1e17, temperature=900.0)
    e = grid_of(row, (10.0, 10.0, 40.0), [0, 0, 10, 0, 0, 0, 0, 0.0])
    e.switch(np.array([0, 10, 10, 10, 0, 0, 0, 0.0]))
    np.testing.assert_allclose(e.u.ravel()[1:4], one / 3, rtol=1e-15)


def test_the_neighbors_across_the_faces_share_alike():
    """On a grid of cubes a cell in a layer takes a fifth of each of its
    four neighbors in the layer, and on a grid of bricks only of the two
    nearer ones; it gives them back in equal parts."""
    counts = np.zeros((3, 3, 2))
    counts[:, :, 0] = 10.0
    counts[1, 1, 0] = 0.0
    for lengths, near in (
        ((15.0, 15.0, 30.0), [(0, 1), (2, 1), (1, 0), (1, 2)]),
        ((15.0, 30.0, 30.0), [(0, 1), (2, 1)]),
    ):
        control = TwoTemperature((3, 3, 2), 3e4, 10.0, 1e17, temperature=800.0)
        e = grid_of(control, lengths, counts)
        one, energy = e.u[0, 0, 0], e.energy()
        full = counts.copy()
        full[1, 1, 0] = 10.0
        e.switch(full)
        m = len(near)
        assert e.u[1, 1, 0] == pytest.approx(one * m / (m + 1), rel=1e-15)
        for i, j in near:
            assert e.u[i, j, 0] == pytest.approx(one * m / (m + 1), rel=1e-15)
        assert e.energy() == pytest.approx(energy, rel=1e-15)
        assert (e.u > 0).sum() == 9
        e.switch(counts)
        for i, j in near:
            assert e.u[i, j, 0] == pytest.approx(one, rel=1e-15)
        assert e.energy() == pytest.approx(energy, rel=1e-15)


def test_the_energy_lost_in_a_cell_without_electrons_goes_to_the_nearest():
    control = TwoTemperature((1, 1, 4), 3e4, 10.0, 1e17, temperature=1000.0)
    e = grid_of(control, (10.0, 10.0, 20.0), [10, 10, 0, 0.0])
    before = e.u.ravel().copy()
    # an atom in cell 3 loses 0.004 eV, one in cell 1 gains 0.002 eV
    e.take(np.array([0.0, 0.002, 0.0, -0.004]))
    after = e.u.ravel()
    assert after[0] == pytest.approx(before[0] + 0.004 / e.volume, rel=1e-15)
    assert after[1] == pytest.approx(before[1] - 0.002 / e.volume, rel=1e-15)
    assert (after[2:] == 0.0).all()
    # between two cells: half to each
    e = grid_of(control, (10.0, 10.0, 20.0), [10, 0, 10, 0.0])
    e.take(np.array([0.0, -0.004, 0.0, 0.0]))
    np.testing.assert_allclose(
        e.u.ravel()[[0, 2]], before[0] + 0.002 / e.volume, rtol=1e-15
    )
    with pytest.raises(CalculationFailed, match="fell to zero"):
        e.take(np.array([1.0, 0.0, 0.0, 0.0]))


# -- conduction beside vacuum ----------------------------------------------------


def test_no_heat_crosses_vacuum():
    """Two films with one cell of vacuum between them and more around, hot
    and cold electrons that conduct: each film keeps its energy to the
    rounding, the cold one its grid bit for bit, and the hot one evens out;
    with tables too."""
    counts = np.array([0, 10, 10, 10, 10, 0, 10, 10, 10, 0, 0, 0.0])
    start = np.full((1, 1, 12), 300.0)
    start[0, 0, 1:5] = [3000.0, 2500.0, 1500.0, 800.0]
    temperatures = np.array([10.0, 30000.0])
    for capacity, conductivity in (
        (3e4, 100.0),
        ((temperatures, 1065.0 * temperatures), (temperatures, 0.3 * temperatures)),
    ):
        control = TwoTemperature((1, 1, 12), capacity, conductivity, 1e17, temperature=start)  # fmt: skip
        e = grid_of(control, (10.0, 10.0, 60.0), counts)
        hot, cold = e.u[0, 0, 1:5].sum(), e.u[0, 0, 6:9].copy()
        for _ in range(200):
            e.diffuse(0.001)
        assert e.u[0, 0, 1:5].sum() == pytest.approx(hot, rel=1e-13)
        np.testing.assert_array_equal(e.u[0, 0, 6:9], cold)
        assert (e.u.ravel()[[0, 5, 9, 10, 11]] == 0.0).all()
        t = e.temperatures[0, 0, 1:5]
        assert np.ptp(t) < 1.0  # even, at the temperature of its energy


def test_no_heat_crosses_vacuum_in_a_run():
    """The same in a run, a cold gas in two slabs coupled too weakly to
    count: the electrons of each slab keep their energy."""
    system, argon = slab(200, (10.0, 10.0, 60.0), [(6.0, 24.0), (31.0, 44.0)], 1.0)
    start = np.full((1, 1, 12), 300.0)
    start[0, 0, 1:5] = [3000.0, 2500.0, 1500.0, 800.0]
    control = TwoTemperature((1, 1, 12), 3e4, 100.0, 1e-3, temperature=start, seed=1)
    with MolecularDynamics(system, argon, timestep=0.001) as md:
        md.run(200, controls=[control])
        grid = md.electron_temperatures[0, 0]
    assert np.isnan(grid[[0, 5, 9, 10, 11]]).all()
    np.testing.assert_allclose(grid[6:9], 300.0, rtol=1e-13)
    np.testing.assert_allclose(grid[1:5], 1950.0, rtol=1e-6)


def test_a_mode_of_a_film_decays_as_its_exact_discrete_solution():
    """Between two faces that let no heat through, cos(π m (i + 1/2) / N)
    over the N cells of a film is an eigenvector of the explicit steps:
    each multiplies it by 1 - 4 D h sin²(π m / 2N) / dx². A film across a
    grid of two directions, vacuum on both sides."""
    cells, lengths = (4, 1, 16), (20.0, 10.0, 80.0)
    counts = np.zeros(cells)
    counts[:, :, 3:12] = 10.0  # N = 9 cells along z
    control = TwoTemperature(cells, 3e4, 50.0, 1e17, temperature=1000.0)
    e = grid_of(control, lengths, counts)
    n, m, mx = 9, 2, 1
    i = np.indices(cells)
    shape = np.cos(np.pi * m * (i[2] - 3 + 0.5) / n) * np.cos(2 * np.pi * mx * i[0] / 4)
    e.u = np.where(e.active, e.capacity.energy(1000.0 + 300.0 * shape), 0.0)
    dt = 1e-4
    count = e.inner_steps(dt)
    assert count > 1
    d = (50.0 * _electrons.CONDUCTIVITY) / (3e4 * _electrons.HEAT_CAPACITY)
    h = dt / count
    factor = 1 - 4 * d * h * (
        math.sin(math.pi * m / (2 * n)) ** 2 / 5.0**2
        + math.sin(math.pi * mx / 4) ** 2 / 5.0**2
    )
    e.diffuse(dt)
    expected = 1000.0 + 300.0 * factor**count * shape
    t = e.temperatures
    np.testing.assert_allclose(t[e.active], expected[e.active], rtol=1e-12)
    assert np.isnan(t[~e.active]).all()
    assert 0.01 < factor**count < 0.9


# -- the rate of a film -----------------------------------------------------------


def recursion(kinetic, u, capacity, count, rate, dt, steps, every):
    """The mean kinetic energy of count coupled atoms and the energy of
    their electrons, of heat capacity `capacity`, half a step after
    another."""
    c2 = math.exp(-rate * dt)
    out = [(kinetic, u)]
    for _ in range(steps):
        for _ in range(2):
            new = c2 * kinetic + (1 - c2) * 1.5 * count * KB * u / capacity
            kinetic, u = new, u - (new - kinetic)
        out.append((kinetic, u))
    return np.array(out)[::every]


def film_run(kind, seed):
    """One run of a gas in half of the box without conduction, and what the
    exact recursion of the mean needs: the kinetic energy of the coupled
    atoms and the energy of the electrons of their cells at the records, the
    number of these atoms, the heat capacity of these cells, the rate, and
    the rate of the model it must not be."""
    count, lengths, g, c_e = 1000, (100.0, 100.0, 100.0), 4e17, 4e4
    layered = kind in ("layers", "region")
    cells = (1, 1, 10) if layered else (1, 1, 2)
    system, argon = slab(count, lengths, [(8.0, 42.0)], 300.0, seed=seed)
    layer = np.arange(count) % 5
    if layered:  # the same atoms in every layer
        x = system["positions"].copy()
        x[:, 2] = (layer + 0.2 + 0.6 * (x[:, 2] - 8.0) / 34.0) * 10.0
        system = system.with_columns(positions=x)
    mask = {"every other": np.arange(count) % 2 == 0, "region": layer < 2}.get(kind)
    density = 2 * count / 5e5 if kind == "density" else None
    control = TwoTemperature(cells, c_e, 0.0, g, temperature=3000.0,
                             density=density, mask=mask, seed=seed)  # fmt: skip
    with MolecularDynamics(system, argon, timestep=0.002) as md:
        md.run(100, controls=[control], thermo=10)
        t, grid = md.thermo, md.electron_temperatures
    assert np.isnan(grid[0, 0, cells[2] // 2 :]).all()
    kinetic, electrons = t["kinetic_energy"].to_numpy(), t["electron_energy"].to_numpy()
    if mask is not None:  # of the coupled atoms: the others keep theirs
        v = system["velocities"][~mask]
        kinetic = kinetic - 0.5 * MASS * _integrator._MVV2E * float((v * v).sum())
    film = 5e5  # Å³, half the box
    coupled = count if mask is None else int(mask.sum())
    # n in Γ = G / (3 n k): of the coupled atoms where they are
    n = {"density": 2 * count, "every other": coupled}.get(kind, count) / film
    part = 0.4 if kind == "region" else 1.0
    cold = electrons[0] * (1.0 - part)  # the electrons of the other layers
    rate = g * _electrons.COUPLING / (3 * n * KB)
    # the atoms over the whole box, or over the whole film for a region
    wrong = rate / part if kind == "region" else 2 * rate
    capacity = c_e * _electrons.HEAT_CAPACITY * film * part
    return kinetic, electrons - cold, coupled, capacity, rate, wrong


@pytest.mark.parametrize("kind", ["film", "layers", "density", "every other", "region"])
def test_the_atoms_of_a_film_relax_at_the_rate_of_its_density(kind):
    """The mean of eight runs follows the exact recursion with Γ =
    G / (3 n k), n the atoms per volume of the film, and not that of the
    atoms over the whole box, twice as fast, the rate of 2.4.0a1: in one cell
    or in five layers of cells; with twice the density given, half as fast;
    with every other atom coupled, twice as fast, the electrons giving G as a
    whole; with the atoms of two of the five layers coupled, as fast as the
    whole film, and not 2.5 times as fast."""
    runs = [film_run(kind, seed) for seed in range(1, 9)]
    kinetic = np.mean([r[0] for r in runs], axis=0)
    electrons = np.mean([r[1] for r in runs], axis=0)
    coupled, capacity, rate, wrong = runs[0][2:]
    args = (kinetic[0], 3000.0 * capacity, capacity, coupled)
    expected = recursion(*args, rate, 0.002, 100, 10)
    old = recursion(*args, wrong, 0.002, 100, 10)
    # five standard deviations and more of the mean of eight runs, at most
    # 0.0142 and 0.0098 over 32 seeds; the wrong rates are 0.29 to 0.36 off
    np.testing.assert_allclose(kinetic, expected[:, 0], rtol=0.08)
    np.testing.assert_allclose(electrons, expected[:, 1], rtol=0.05)
    assert abs(kinetic / old[:, 0] - 1).max() > 0.2


def spring_film(seed):
    """Atoms on springs in the lower part of a box, cold, heated by their
    electrons until both have one temperature: the temperature of the atoms
    and of the electrons over the second half of the run, and the one of the
    heat of the electrons of the film shared by both."""
    count, cells, lengths = 500, (1, 1, 10), (30.0, 30.0, 100.0)
    system, _ = slab(count, lengths, [(3.0, 47.0)], 1.0, seed=seed)
    springs = Springs(system["positions"], np.full(count, 2.0))
    c_e, start = 2e5, 1000.0
    control = TwoTemperature(cells, c_e, 20.0, 2e17, temperature=start, seed=seed)
    with MolecularDynamics(system, springs, timestep=0.004) as md:
        md.run(2000, controls=[control], thermo=10)
        t = md.thermo
        assert np.isfinite(md.electron_temperatures).sum() == 5
    kinetic = t["kinetic_energy"].to_numpy()[100:]
    atoms = kinetic.mean() / (1.5 * count * KB)
    electrons = t["electron_temperature"].to_numpy()[100:].mean()
    capacity = c_e * _electrons.HEAT_CAPACITY * 0.5 * float(np.prod(lengths))
    begin = t["total_energy"].to_numpy()[0]  # of the atoms, at 1 K
    shared = (capacity * start + begin) / (capacity + 3 * count * KB)
    return atoms, electrons, shared


def test_a_film_and_its_electrons_come_to_one_temperature():
    """Atoms on springs and the electrons of their cells share the heat: the
    temperature of both is that of C_e of the film alone and 3 N k of the
    atoms, not of electrons in the vacuum too."""
    runs = np.array([spring_film(seed) for seed in range(1, 9)])
    atoms, electrons, shared = runs.mean(axis=0)
    # five standard deviations of the mean of eight runs, 0.0032 and 0.0073
    # over 32 seeds; with electrons in the vacuum too it is 465 K, not 303 K
    np.testing.assert_allclose(atoms, shared, rtol=0.02)
    np.testing.assert_allclose(electrons, shared, rtol=0.04)


# -- the density of the material ---------------------------------------------------


def test_the_density_of_the_material():
    """Without a density it is that of the atoms in the cells they fill at
    the start, exact for surfaces on the faces of cells and with a few atoms
    in the vacuum; a density given replaces it; a run that goes on keeps the
    one of the first, wherever the atoms went; atoms in every cell give the
    density of the box, by the same division as before."""
    lengths, cells = (10.0, 10.0, 40.0), (1, 1, 8)
    control = TwoTemperature(cells, 3e4, 10.0, 1e17, temperature=1000.0)
    counts = np.array([0, 25, 25, 25, 25, 0, 0, 0.0])
    e = grid_of(control, lengths, counts)
    assert e.extent == 2000.0 and e.density == 100 / 2000.0
    assert e.least == pytest.approx(2.5)
    # a surface inside a cell: the cell counts whole, the density lower
    part = grid_of(control, lengths, [0, 25, 25, 25, 25, 12, 0, 0.0])
    assert part.extent == 2500.0 and part.active.sum() == 5
    # a cell under a tenth of the material holds none: 2 atoms of 25
    thin = grid_of(control, lengths, [0, 25, 25, 25, 25, 2, 0, 0.0])
    assert thin.density == pytest.approx(100 / 2000.0, rel=1e-15)
    assert thin.active.sum() == 4 and thin.least == pytest.approx(2.5)
    # nor do more of them, in every cell of the vacuum, change the density
    vapour = grid_of(control, lengths, [1, 25, 25, 25, 25, 2, 1, 2.0])
    assert vapour.density == pytest.approx(100 / 2000.0, rel=1e-15)
    assert vapour.active.sum() == 4 and vapour.least == pytest.approx(2.5)
    given = TwoTemperature(cells, 3e4, 10.0, 1e17, temperature=1000.0, density=0.05)
    assert "density=0.05" in repr(given)
    e2 = grid_of(given, lengths, [0, 25, 25, 25, 25, 2, 0, 0.0])
    assert e2.extent == pytest.approx(102 / 0.05)
    assert e2.density == pytest.approx(0.05)
    assert e2.least == pytest.approx(2.5) and e2.active.sum() == 4
    # the next run: the atoms spread over six cells, the density stays
    then = TwoTemperature(cells, 3e4, 10.0, 1e17)
    spread = np.array([5, 15, 20, 20, 20, 15, 5, 0.0])
    e3 = grid_of(then, lengths, spread, start=e.temperatures, last=e)
    assert e3.extent == 2000.0 and e3.least == pytest.approx(2.5)
    assert e3.active.sum() == 7
    assert e3.energy() == pytest.approx(e.energy(), rel=1e-15)
    # with a temperature it starts again, from the atoms now
    again = grid_of(control, lengths, spread, last=e)
    assert again.extent == 3500.0
    # a given density in the next run moves the least atoms of a cell
    dense = TwoTemperature(cells, 3e4, 10.0, 1e17, density=0.2)
    e4 = grid_of(dense, lengths, spread, start=e3.temperatures, last=e3)
    assert e4.least == pytest.approx(10.0) and e4.active.sum() == 5
    assert e4.energy() == pytest.approx(e.energy(), rel=1e-15)
    # atoms in every cell: the box, the division of 2.4.0a1
    box = (11.3, 9.7, 40.1)
    filled = grid_of(control, box, np.full(8, 7.0))
    assert filled.full and filled.density == 56 / float(np.prod(np.array(box)))


def test_the_density_of_the_coupled_atoms():
    """That of the coupled atoms where they are: every other atom gives half
    the density of the material, the atoms of a part of the film the density
    of the material, a few that left their part not counted; with surfaces
    inside their cells or a density given it is that of the material still;
    the next run with the same mask keeps it, wherever the atoms went, and
    another mask gives another."""
    lengths, cells = (10.0, 10.0, 40.0), (1, 1, 8)
    masks = [None, np.arange(100) < 50, np.arange(100) >= 50]

    def control(mask, **options):
        return TwoTemperature(cells, 3e4, 10.0, 1e17, mask=mask, **options)

    film = np.array([0, 20, 20, 20, 20, 0, 0, 0.0])
    fresh = control(masks[1], temperature=1000.0)
    half = grid_of(fresh, lengths, film, 0.5 * film)
    assert half.density == pytest.approx(0.02, rel=1e-15)
    part = np.array([0, 20, 20, 1, 0, 0, 0, 0.0])
    one = grid_of(fresh, lengths, film, part)
    assert one.density == pytest.approx(0.04, rel=1e-15)
    given = grid_of(control(masks[1], temperature=1000.0, density=0.08), lengths, film, part)  # fmt: skip
    assert given.density == pytest.approx(0.08, rel=1e-15)
    after = np.array([0, 15, 20, 10, 10, 0, 0, 0.0])
    then = grid_of(control(masks[1].copy()), lengths, film, after, one.temperatures, one)  # fmt: skip
    assert then.density == one.density
    other = grid_of(control(masks[2]), lengths, film, after, one.temperatures, one)
    assert other.density == pytest.approx(55 / 2000.0, rel=1e-15)
    every = grid_of(control(None), lengths, film, None, one.temperatures, one)
    assert every.density == pytest.approx(0.04, rel=1e-15)
    # a mask in every cell of a filled box: the division of 2.4.0a1
    box = (11.3, 9.7, 40.1)
    filled = grid_of(fresh, box, np.full(8, 7.0), np.full(8, 3.0))
    assert filled.density == 24 / float(np.prod(np.array(box)))


@pytest.mark.parametrize("atoms", [20, 50])
@pytest.mark.parametrize("part", [0.01, 0.05, 0.3])
def test_the_density_of_a_dilute_element(atoms, part):
    """Coupled atoms spread by chance over a filled box, most cells without
    one: their number over the volume of the box."""
    cells, lengths = (6, 6, 6), (60.0, 60.0, 60.0)
    coupled = np.random.default_rng(5).binomial(atoms, part, 216).astype(float)
    assert part > 0.05 or (coupled == 0).any()
    control = TwoTemperature(cells, 3e4, 10.0, 1e17, temperature=1000.0)
    e = grid_of(control, lengths, np.full(216, float(atoms)), coupled)
    # chance empties a cell in 150 at the most where it counts
    assert e.density == pytest.approx(coupled.sum() / 60.0**3, rel=0.01)


def test_the_density_in_another_box():
    """A run that goes on in a box that has changed since, as by a barostat,
    takes the density of the atoms in it."""
    cells, counts = (2, 2, 2), np.full(8, 30.0)
    control = TwoTemperature(cells, 3e4, 10.0, 1e17, temperature=1000.0)
    e = grid_of(control, (20.0, 20.0, 20.0), counts)
    then = TwoTemperature(cells, 3e4, 10.0, 1e17)
    wider = grid_of(then, (20.5, 20.5, 20.5), counts, start=e.temperatures, last=e)
    assert wider.density == 240 / float(np.prod(np.full(3, 20.5)))


def test_the_nearest_cells_are_those_of_all_the_cells():
    """The search among the cells around one, then among all, against the
    distances to every cell, for grids of one to six cells along each side
    and cells of any shape."""
    rng = np.random.default_rng(1)
    for _ in range(300):
        cells = tuple(int(c) for c in rng.integers(1, 7, 3))
        count = np.array(cells)
        step = rng.choice([5.0, 7.0, 10.0, 23.0], 3)
        control = TwoTemperature(cells, 3e4, 10.0, 1e17, temperature=300.0)
        e = grid_of(control, step * count, np.full(count.prod(), 50.0))
        held = rng.random(cells) < rng.choice([0.05, 0.3, 0.8])
        cell = tuple(int(rng.integers(0, c)) for c in cells)
        held[cell] = False
        if not held.any():
            continue
        at = np.argwhere(held)
        d = np.abs(at - cell)
        r = ((np.minimum(d, count - d) * e.step) ** 2).sum(axis=1)
        near = np.array(e._Electrons__nearest(cell, held)).T
        np.testing.assert_array_equal(near, at[r <= r.min() * (1 + 1e-9)])


def test_a_run_goes_on_with_the_density_and_the_cells_of_the_last():
    """A hot slab of gas spreads into the vacuum in the first run; the
    second takes its grid, the cells without electrons too, and its
    density, which are not those of the atoms as the first left them."""
    cells = (1, 1, 10)

    def control(temperature, seed):
        return TwoTemperature(cells, 3e4, 20.0, 2e17, temperature=temperature, seed=seed)  # fmt: skip

    system, argon = slab(600, (20.0, 20.0, 50.0), [(10.0, 20.0)], 30000.0)
    with MolecularDynamics(system, argon, timestep=0.002) as md:
        md.run(150, controls=[control(1000.0, 3)])
        middle, grid = md.system, md.electron_temperatures
        md.run(150, controls=[control(None, 4)])
        last, t = md.electron_temperatures, md.thermo
    first = np.isfinite(grid).sum()
    assert 2 < first < np.isfinite(last).sum() < 10  # it spread, and went on
    # from the atoms as they are, the density would be that of the cells now:
    # the rate, and the electrons, differ
    assert np.count_nonzero(counts_of(middle, cells)) > 2
    with MolecularDynamics(middle, argon, timestep=0.002) as md:
        md.run(150, controls=[control(np.where(np.isfinite(grid), grid, 1.0), 4)])
        other = md.thermo
    assert abs(other["electron_energy"][-1] / t["electron_energy"][-1] - 1) > 1e-3
    total = t["total_energy"].to_numpy() + t["electron_energy"].to_numpy()
    np.testing.assert_allclose(total, total[0], rtol=1e-12)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("masked", [False, True])
def test_a_film_run_in_parts_with_one_seed_is_the_run(monkeypatch, device, masked):
    """A slab that spreads into the vacuum, cells gaining and losing their
    electrons, with one seed in one run and in three: the same atoms and
    electrons to the rounding, so that the noise goes on through the runs,
    and the cells, the density of the material and that of the coupled atoms,
    those of half of the slab with a mask, too."""
    monkeypatch.setattr(_gpu, "cuda", stand_in)
    a, ga, _ = in_parts(device, masked, [200])
    b, gb, held = in_parts(device, masked, [70, 30, 100])
    changed = np.diff(np.array(held).astype(int), axis=0)
    assert (changed == 1).any() and (changed == -1).any()
    np.testing.assert_allclose(b["velocities"], a["velocities"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(gb, ga, rtol=1e-9)


def test_a_film_finished_from_its_restart_is_the_run(tmp_path):
    cells = (1, 1, 10)
    system, argon = slab(600, (20.0, 20.0, 50.0), [(10.0, 20.0)], 30000.0)
    control = TwoTemperature(cells, 3e4, 20.0, 2e17, temperature=1000.0, seed=5)
    with MolecularDynamics(system, argon, timestep=0.002) as md:
        md.run(200, controls=[control], thermo=10)
        whole = (md.system, md.thermo, md.electron_temperatures)
    path = tmp_path / "md.restart"
    with MolecularDynamics(system, argon, timestep=0.002) as md:
        frames = md.iterate(200, controls=[control], thermo=10, save_every=100,
                            restart=path, restart_every=100)  # fmt: skip
        for frame in frames:
            if frame.info["timestep"] >= 200:
                break
        frames.close()
    again = MolecularDynamics.load(path, argon)
    assert again.step == 100
    middle = np.isfinite(again.electron_temperatures)
    again.resume()
    a, ta, ga = whole
    assert middle.sum() < np.isfinite(ga).sum() < 10
    np.testing.assert_allclose(
        again.system["positions"], a["positions"], rtol=0, atol=1e-11
    )
    np.testing.assert_array_equal(np.isfinite(again.electron_temperatures), np.isfinite(ga))  # fmt: skip
    np.testing.assert_allclose(again.electron_temperatures, ga, rtol=1e-12)
    for name in ("electron_temperature", "electron_energy", "total_energy"):
        np.testing.assert_allclose(
            again.thermo[name].to_numpy(), ta[name].to_numpy(), rtol=1e-11
        )


def test_the_records_are_of_the_cells_with_electrons():
    system, argon = slab(300, (10.0, 10.0, 40.0), [(10.0, 20.0)], 1.0)
    start = np.full((1, 1, 8), 7000.0)
    start[0, 0, 2:4] = [1000.0, 2000.0]
    control = TwoTemperature((1, 1, 8), 3e4, 0.0, 1e-3, temperature=start, seed=1)
    with MolecularDynamics(system, argon, timestep=0.001) as md:
        md.run(2, controls=[control], thermo=1)
        t, grid = md.thermo, md.electron_temperatures
    assert grid.dtype == np.float64 and np.isnan(grid).sum() == 6
    assert t["electron_temperature"][-1] == pytest.approx(1500.0, rel=1e-12)
    cell = 500.0 * 3e4 * _electrons.HEAT_CAPACITY  # eV/K
    assert t["electron_energy"][-1] == pytest.approx(3000.0 * cell, rel=1e-12)


# -- the GPU stood in ------------------------------------------------------------


def test_the_gpu_changes_the_cells_as_the_processor(monkeypatch):
    """The slabs that fly through each other, with the same seeds on the
    processor and on the GPU stood in: the same cells with electrons at
    every stage, the grid to the fixed point of the device's sums."""
    monkeypatch.setattr(_gpu, "cuda", stand_in)
    out = []
    for device in ("cpu", "cuda"):
        system, argon = slab(
            300, (12.0, 12.0, 60.0), [(0.0, 10.0), (30.0, 40.0)], 300.0,
            drifts=(20.0, -20.0), device=device,
        )  # fmt: skip
        grids = []
        with MolecularDynamics(system, argon, timestep=0.002) as md:
            for k in range(6):
                control = TwoTemperature(
                    (1, 1, 12), 1e5, 50.0, 1e16, temperature=2000.0 if k == 0 else None,
                    seed=k + 1,
                )  # fmt: skip
                md.run(250, controls=[control])
                grids.append(md.electron_temperatures)
            out.append((md.system, np.array(grids)))
    (a, ga), (b, gb) = out
    held = np.isfinite(ga)
    assert (held[1:] != held[:-1]).sum() > 10
    np.testing.assert_array_equal(np.isfinite(gb), held)
    np.testing.assert_allclose(gb[held], ga[held], rtol=1e-8)
    np.testing.assert_allclose(b["velocities"], a["velocities"], rtol=0, atol=1e-7)


# -- against LAMMPS -----------------------------------------------------------------


def ttm_mod(folder, system, cells, start, steps, *, capacity, diffusivity,
            friction, seed=1, timestep=0.001):  # fmt: skip
    """LAMMPS's fix ttm/mod on the atoms of a system, which do not
    interact: a heat capacity (eV/(Å³ K)) and a diffusivity (Å²/ps) that do
    not change, the friction gamma_p, no laser, no pressure of the
    electrons, surfaces that do not move, and vacuum in the cells whose
    temperature is zero in start. The grid at the last step, (nx, ny, nz)
    in K, and the kinetic energy of the atoms and the energy of the
    electrons the fix reports, at every fifth of the steps."""
    lammps = pytest.importorskip("lammps")
    nx, ny, nz = cells
    values = (
        capacity, 0.0, 0.0, 0.0, 0.0,  # the heat capacity of an electron, a_0 to a_4
        0.0, 0.0,  # C_limit, and no damping of the polynomial
        1.0,  # electrons per Å³: the capacity is per volume
        diffusivity,
        friction, 0.0, 1e10,  # gamma_p, gamma_s, and v_0 that no atom reaches
        0.0, 0, nx, 1, 1.0,  # no laser; every cell along x may couple
        0.0, 1.0, 1.0,  # no pressure of the electrons
        0, 1e-9,  # the surfaces do not move; the least temperature
    )  # fmt: skip
    parameters = folder / "parameters.txt"
    parameters.write_text(
        "".join(
            f"# a value\n{v if isinstance(v, int) else float(v)!r}\n" for v in values
        )
    )
    with open(folder / "start.txt", "w") as out:
        for (i, j, k), t in np.ndenumerate(start):
            out.write(f"{i + 1} {j + 1} {k + 1} {float(t)!r}\n")
    lengths = [float(v) for v in np.diag(system.box.matrix)]
    n = len(system)
    every = steps // 5
    lmp = lammps.lammps(cmdargs=["-log", "none", "-screen", "none"])
    try:
        lmp.commands_list([
            "units metal", "atom_style atomic", "atom_modify map yes",
            f"region box block 0 {lengths[0]!r} 0 {lengths[1]!r} 0 {lengths[2]!r}",
            "create_box 1 box", f"mass 1 {float(MASS)!r}",
        ])  # fmt: skip
        lmp.create_atoms(n, list(range(1, n + 1)), [1] * n,
                         np.ravel(system["positions"]).tolist(),
                         np.ravel(system["velocities"]).tolist())  # fmt: skip
        lmp.commands_list([
            "pair_style zero 2.0", "pair_coeff * *", f"timestep {timestep!r}",
            f"fix electrons all ttm/mod {seed} {parameters} {nx} {ny} {nz} "
            f"infile {folder / 'start.txt'} outfile {steps} {folder / 'grid'}",
            "fix move all nve", "thermo_style custom step ke f_electrons[1]",
        ])  # fmt: skip
        records = []
        lmp.command("run 0")
        for _ in range(5):
            records.append(
                (lmp.get_thermo("ke"), lmp.extract_fix("electrons", 0, 1, 0))
            )
            lmp.command(f"run {every}")
        records.append((lmp.get_thermo("ke"), lmp.extract_fix("electrons", 0, 1, 0)))
    finally:
        lmp.close()
    rows = np.loadtxt(folder / f"grid.{steps}", comments="#", ndmin=2)
    index = rows[:, :3].astype(int) - 1
    grid = np.zeros(cells)
    grid[index[:, 0], index[:, 1], index[:, 2]] = rows[:, 3]
    return grid, np.array(records)


def test_the_grid_beside_vacuum_steps_as_fix_ttm_mod(tmp_path):
    """Random temperatures on a grid whose cells without atoms are vacuum,
    a film with a hole through it and a cell apart: atoms at rest in the
    other cells, the coupling off. Fix ttm/mod, which holds vacuum as cells
    at zero and lets no heat into them, takes two explicit steps in a time
    step that one would keep stable, and MDAPY one: 25 steps of 1 fs there
    and 50 of 0.5 fs here are the same explicit steps, and give the same
    grid to the rounding."""
    cells, lengths = (6, 3, 4), np.array([30.0, 15.0, 20.0])
    rng = np.random.default_rng(4)
    filled = np.zeros(cells, dtype=bool)
    filled[1:4] = True
    filled[2, 1, 1:3] = False  # a hole
    filled[5, 0, 0] = True  # a cell apart
    at = np.argwhere(filled)
    positions = (at[:, None, :] + rng.uniform(0.1, 0.9, (len(at), 4, 3))) * 5.0
    system = mdapy.System(positions.reshape(-1, 3), mdapy.Box(lengths), elements="Ar")
    system = system.with_columns(velocities=np.zeros((4 * len(at), 3)))
    start = rng.uniform(500.0, 3000.0, cells)
    capacity, kappa = 3e4, 1.0
    d = kappa * _electrons.CONDUCTIVITY / (capacity * _electrons.HEAT_CAPACITY)
    assert 0.5 < 2 * 0.001 * d * 3 / 25.0 < 1.0  # stable in 1 fs, near the limit
    control = TwoTemperature(cells, capacity, kappa, 1e-3, temperature=start, seed=1)
    argon = LennardJones({"Ar": (0.0, 3.405)}, 2.0)
    with MolecularDynamics(system, argon, timestep=0.0005) as md:
        md.run(50, controls=[control])
        grid = md.electron_temperatures
    np.testing.assert_array_equal(np.isfinite(grid), filled)
    theirs, _ = ttm_mod(
        tmp_path, system, cells, np.where(filled, start, 0.0), 25,
        capacity=capacity * _electrons.HEAT_CAPACITY, diffusivity=d, friction=0.0,
    )  # fmt: skip
    np.testing.assert_array_equal(theirs > 0.0, filled)
    np.testing.assert_allclose(grid[filled], theirs[filled], rtol=1e-13)
    assert abs(grid[filled] - start[filled]).max() > 300.0
    assert grid[5, 0, 0] == pytest.approx(start[5, 0, 0], rel=1e-14)  # alone


def test_the_exchange_of_a_film_as_fix_ttm_mod_in_the_mean(tmp_path):
    """A gas in half of the box, the other half vacuum, heated by its
    electrons in LAMMPS, fix ttm/mod with the friction of the density of
    the film, m G / (3 n k), and in MDAPY, which finds that density itself:
    the mean kinetic energy of the atoms and the energy of the electrons of
    sixteen runs each agree to their noise. Fix ttm/mod draws uniform
    random forces, so that only the means agree."""
    count, lengths, cells = 1000, (100.0, 100.0, 100.0), (2, 1, 1)
    g, c_e, dt, steps = 2e17, 4e4, 0.002, 200
    start = np.array([3000.0, 0.0]).reshape(cells)
    n = count / 5e5
    rate = g * _electrons.COUPLING / (3 * n * KB)
    ours, theirs = [], []
    for seed in range(1, 17):
        system, argon = slab(count, lengths, [(8.0, 42.0)], 300.0, seed=seed)
        x = system["positions"][:, ::-1].copy()  # the film across x
        system = system.with_columns(positions=x)
        control = TwoTemperature(cells, c_e, 0.0, g, temperature=3000.0, seed=seed)
        with MolecularDynamics(system, argon, timestep=dt) as md:
            md.run(steps, controls=[control], thermo=40)
            t = md.thermo
        ours.append((t["kinetic_energy"].to_numpy(), t["electron_energy"].to_numpy()))
        folder = tmp_path / str(seed)
        folder.mkdir()
        grid, records = ttm_mod(
            folder, system, cells, start, steps, capacity=c_e * _electrons.HEAT_CAPACITY,
            diffusivity=0.0, friction=MASS * rate, seed=seed, timestep=dt,
        )  # fmt: skip
        assert grid[1, 0, 0] == 0.0
        theirs.append(records.T)
    ours, theirs = np.mean(ours, axis=0), np.mean(theirs, axis=0)
    # five standard deviations of the difference of two such means, 0.0084
    # and 0.0071 over 32 seeds; the rate of the atoms over the whole box
    # would put them 0.3 and 0.16 off
    np.testing.assert_allclose(ours[0], theirs[0], rtol=0.045)
    np.testing.assert_allclose(ours[1], theirs[1], rtol=0.04)
    assert ours[0][-1] > 2.0 * ours[0][0]  # the atoms took heat


# -- the errors ------------------------------------------------------------------


@pytest.fixture(scope="module")
def lammps_copper(tmp_path_factory):
    pytest.importorskip("lammps")
    path = tmp_path_factory.mktemp("eam") / "Cu.eam.alloy"
    EAM.zhou(["Cu"]).write(path)
    return LAMMPS(f"pair_style eam/alloy\npair_coeff * * {path} Cu", ["Cu"])


def copper_film():
    """Copper in the lower half of its box along z."""
    system = build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 4))
    matrix = system.box.matrix.copy()
    matrix[2, 2] *= 2.0
    return system.with_box(mdapy.Box(matrix))


def test_in_lammps_only_with_atoms_in_every_cell(lammps_copper, monkeypatch):
    """Fix ttm gives every cell electrons: a film is refused in LAMMPS, with
    the way to run it, and runs in MDAPY's dynamics with the same
    calculator; copper that fills its box runs as before, bit for bit."""
    film = copper_film()
    control = TwoTemperature((1, 1, 4), 3e4, 100.0, 1e17, temperature=1000.0, seed=3)
    with MolecularDynamics(film, lammps_copper, timestep=0.001) as md:
        with pytest.raises(InvalidParameter, match=r"too few atoms.*engine=\"mdapy\""):
            md.run(1, controls=[control])
        md.run(1)  # and the run without it goes on
    with MolecularDynamics(film, lammps_copper, timestep=0.001, engine="mdapy") as md:
        md.run(2, controls=[control])
        assert np.isnan(md.electron_temperatures[0, 0]).tolist() == [False, False, True, True]  # fmt: skip
    out = []
    for before in (False, True):
        if before:  # the volume of the box, as 2.4.0a1 took it
            monkeypatch.setattr(_electrons, "material", lambda c, box, *a: (box, 0.0))
        system = build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 4))
        with MolecularDynamics(system, lammps_copper, timestep=0.001) as md:
            md.velocities(300.0, seed=1)
            md.run(20, controls=[control], thermo=5)
            out.append((md.system["velocities"], md.electron_temperatures, md.thermo))
    (va, ga, ta), (vb, gb, tb) = out
    np.testing.assert_array_equal(va, vb)
    np.testing.assert_array_equal(ga, gb)
    np.testing.assert_array_equal(ta["electron_energy"].to_numpy(), tb["electron_energy"].to_numpy())  # fmt: skip
    assert ga.mean() < 999.0


def test_the_friction_of_a_group_in_lammps(lammps_copper, monkeypatch):
    """The friction fix ttm is given is m G / (3 n k), n the coupled atoms
    where they are: that of the copper for all the atoms and for those of a
    region, and twice as much for half of the atoms of each cell."""
    system = build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 4))
    system = system.with_columns(positions=system["positions"] + 0.4)  # off the faces
    frictions = []
    command = _dynamics._Lammps.command

    def heard(self, line):
        if " ttm " in line:
            frictions.append(float(line.split(" ttm ")[1].split()[4]))
        return command(self, line)

    monkeypatch.setattr(_dynamics._Lammps, "command", heard)
    lower = system["positions"][:, 2] < 0.5 * system.box.matrix[2, 2]
    planes = np.rint((system["positions"][:, 2] - 0.4) / (3.615 / 2)).astype(int)
    for mask in (None, lower, planes % 2 == 0):
        control = TwoTemperature((1, 1, 4), 3e4, 0.0, 1e17, temperature=1000.0,
                                 mask=mask, seed=3)  # fmt: skip
        with MolecularDynamics(system, lammps_copper, timestep=0.001) as md:
            md.run(1, controls=[control])
    mass = mdapy.elements.atomic_masses(["Cu"])[0]
    expected = mass * 1e17 * _electrons.COUPLING / (3 * 4 / 3.615**3 * KB)
    np.testing.assert_allclose(frictions, [expected, expected, 2 * expected], rtol=1e-6)


def test_what_it_refuses():
    for bad in (0.0, -0.1, math.inf, math.nan, "0.1", True, [0.1, 0.1]):
        with pytest.raises(InvalidParameter, match="density must be positive"):
            TwoTemperature((1, 1, 2), 3e4, 1.0, 1e17, temperature=300.0, density=bad)
    assert TwoTemperature((1, 1, 2), 3e4, 1.0, 1e17, density=1).density == 1.0
    # a density a hundred times that of the atoms: no cell holds a tenth of it
    system, argon = slab(400, (10.0, 10.0, 120.0), [(0.0, 5.0)], 30000.0)
    dense = TwoTemperature((1, 1, 24), 3e4, 0.0, 1e-3, temperature=300.0, density=80.0)
    control = TwoTemperature((1, 1, 24), 3e4, 0.0, 1e-3, temperature=300.0, seed=1)
    with MolecularDynamics(system, argon, timestep=0.002) as md:
        with pytest.raises(InvalidParameter, match="no cell of the TwoTemperature"):
            md.run(1, controls=[dense])
        # the gas of one cell spreads over twenty-four: none keeps a tenth of it
        with pytest.raises(CalculationFailed, match="holds electrons any more"):
            md.run(3000, controls=[control])
        assert 100 < md.step < 3000
