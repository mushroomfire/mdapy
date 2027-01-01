# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The Monte Carlo of magnetic moments: single moments against quadrature, the open
chain against its closed form, a lattice with anisotropy and a DMI against Metropolis
written here, the critical point of the simple cubic magnet, a helix, the dynamics of
the moments at the same temperature; its colors, threads, records and refusals."""

import io

import numpy as np
import polars as pl
import pytest

import mdapy
from mdapy import _core
from mdapy.build import build_crystal
from mdapy.calculators import EAM, SpinHamiltonian
from mdapy.core import threads
from mdapy.core.threads import CancelToken
from mdapy.errors import CalculationFailed, Cancelled, InvalidParameter
from mdapy.properties.magnetism import binder_crossing
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Hold, SpinLangevin
from mdapy.simulation.monte_carlo import _spins, spin_monte_carlo
from mdapy.units import BOHR_MAGNETON, BOLTZMANN

A = 3.0  # Å
J = 0.01  # eV
SHELL = ([A], [J])


def cubic(cells, direction=(0, 0, 1), size=2.0, pbc=(True, True, True)):
    repeat = (cells,) * 3 if np.ndim(cells) == 0 else cells
    crystal = build_crystal("sc", A, elements="Fe", repeat=repeat)
    crystal = crystal.with_box(mdapy.Box(crystal.box.matrix, pbc=pbc))
    e = np.asarray(direction, dtype=float)
    return crystal.with_columns(
        magmoms=np.tile(size * e / np.linalg.norm(e), (len(crystal), 1))
    )


def directions(system):
    m = system["magmoms"]
    return m / np.linalg.norm(m, axis=1)[:, None]


def near(value, error, expected, sigmas=4.5):
    assert abs(value - expected) < sigmas * error, (value, error, expected)


def langevin(x):
    return 1.0 / np.tanh(x) - 1.0 / x


# --- single moments


def sphere(h, k):
    """Points of the sphere (P, 3) and their weights for exp(h . e + k e_z^2)."""
    c, w = np.polynomial.legendre.leggauss(200)
    f = (np.arange(400) + 0.5) * 2 * np.pi / 400
    s = np.sqrt(1 - c * c)
    e = np.stack(
        np.broadcast_arrays(s[:, None] * np.cos(f), s[:, None] * np.sin(f), c[:, None]),
        -1,
    )
    power = e @ h + k * e[..., 2] ** 2
    weight = w[:, None] * np.exp(power - power.max())
    return e.reshape(-1, 3), (weight / weight.sum()).ravel()


def alone(h, k, temperature=100.0, size=2.0):
    """The Hamiltonian of moments without exchange with these h and k over kT."""
    kt = BOLTZMANN * temperature
    return SpinHamiltonian(
        ([A], [0.0]),
        3.1,
        anisotropy=k * kt,
        field=np.asarray(h) * kt / (BOHR_MAGNETON * size),
    )


CASES = [
    ((0.0, 0.0, 2.0), 0.0),
    ((1.0, 0.0, 1.0), 1.5),
    ((2.0, 0.0, 0.5), -3.0),
    ((0.0, 0.0, 0.0), 2.0),
    ((0.0, 0.0, 0.0), 0.0),
    # the field across a strong axis: heat bath and turns alone stay where they are
    ((10.0, 0.0, 0.5), 10.0),
]


@pytest.mark.parametrize("h, k", CASES)
def test_a_moment_in_a_field_and_an_axis(h, k):
    h = np.array(h)
    e, w = sphere(h, k)
    system = cubic(16)
    run = spin_monte_carlo(
        system, alone(h, k), temperatures=100.0, sweeps=160, equilibration=200
    )
    moments = run.magnetization[0]
    error = moments.reshape(8, 20, 3).mean(axis=1).std(axis=0, ddof=1) / np.sqrt(8)
    for a in range(3):
        near(moments[:, a].mean(), max(error[a], 2e-3), 2.0 * (w @ e[:, a]))
    got = directions(run.systems[0])[:, 2] ** 2
    near(got.mean(), got.std() / np.sqrt(len(got)), w @ e[:, 2] ** 2)
    row = run.averages.row(0, named=True)
    kt = BOLTZMANN * 100.0
    power = e @ h + k * e[:, 2] ** 2
    near(row["energy"], row["energy_error"] + 1e-15, -kt * (w @ power))
    spread = w @ power**2 - (w @ power) ** 2
    near(row["heat_capacity"], row["heat_capacity_error"] + 1e-9, spread, 6.0)
    assert (row["acceptance"] == 1.0) == (k == 0.0)
    if k == 0.0 and h.any():
        assert 2.0 * (w @ e[:, 2]) == pytest.approx(2.0 * langevin(2.0), rel=1e-9)


@pytest.mark.parametrize("turns", [0, 3])
@pytest.mark.parametrize("h, k", CASES[1:])
def test_a_sweep_keeps_the_distribution(h, k, turns):
    # moments drawn from it, one sweep, and how many then lie in each part of the
    # sphere: chi-square of 32 parts
    h = np.array(h)
    e, w = sphere(h, k)
    rng = np.random.default_rng(4)
    system = cubic(40)
    start = e[rng.choice(len(e), len(system), p=w)]
    run = spin_monte_carlo(
        system.with_columns(magmoms=2.0 * start),
        alone(h, k),
        temperatures=100.0,
        sweeps=2,
        equilibration=0,
        over_relaxation=turns,
        blocks=2,
    )

    def part(e):
        up = np.minimum((4 * (e[:, 2] + 1) / 2).astype(int), 3)
        around = np.floor(4 * (np.arctan2(e[:, 1], e[:, 0]) / np.pi + 1)).astype(int)
        return 8 * up + np.minimum(around, 7)

    expected = len(system) * np.bincount(part(e), weights=w, minlength=32)
    found = np.bincount(part(directions(run.systems[0])), minlength=32)
    full = expected > 10
    chi2 = ((found - expected)[full] ** 2 / expected[full]).sum()
    freedom = full.sum() - 1
    assert chi2 < freedom + 5 * np.sqrt(2 * freedom)


# --- many moments


def test_the_open_chain():
    # one moment after the other integrated out: the energy of a bond of 2 J is
    # -2 J L(2 J / kT), and moments r apart have the product L^r
    temperature = 150.0
    x = 2 * J / (BOLTZMANN * temperature)
    chains = build_crystal("sc", A, elements="Fe", repeat=(32, 20, 20))
    h = np.diag([32 * A, 20 * 4.0, 20 * 4.0])
    chains = mdapy.System(
        chains["positions"] * [1.0, 4.0 / A, 4.0 / A],
        mdapy.Box(h, pbc=(False, True, True)),
        elements=["Fe"] * len(chains),
    ).with_columns(magmoms=np.tile([0.0, 0.0, 2.0], (len(chains), 1)))
    run = spin_monte_carlo(
        chains,
        SpinHamiltonian(SHELL, 3.5, offset=False),
        temperatures=temperature,
        sweeps=400,
        equilibration=400,
    )
    row = run.averages.row(0, named=True)
    assert row["energy_error"] < 1e-4 * J * 20
    near(row["energy"], row["energy_error"], -2 * J * langevin(x) * 31 / 32)
    column = np.rint(chains["positions"][:, 0] / A).astype(int)
    lines = np.rint(chains["positions"][:, 1:] / 4.0).astype(int) @ [20, 1]
    e = directions(run.systems[0])[np.lexsort([column, lines])].reshape(400, 32, 3)
    for r in (1, 2, 4):
        each = np.einsum("nci,nci->nc", e[:, r:], e[:, :-r]).mean(axis=1)
        near(each.mean(), each.std() / np.sqrt(400), langevin(x) ** r)


def metropolis(cells, k, d, kt, copies=300, sweeps=500, skip=150, seed=1):
    """<E> and <M^2> of a simple cubic box with J, the axis z and D along each bond, by
    Metropolis of NumPy, many copies at once, with their errors."""
    rng = np.random.default_rng(seed)
    g = np.stack(np.meshgrid(*[np.arange(cells)] * 3, indexing="ij"), -1).reshape(-1, 3)
    steps = np.concatenate([np.eye(3, dtype=int), -np.eye(3, dtype=int)])
    near_by = np.stack(
        [((g + s) % cells) @ [cells * cells, cells, 1] for s in steps], axis=1
    )
    halves = [np.flatnonzero(g.sum(axis=1) % 2 == c) for c in (0, 1)]
    e = np.tile([0.0, 0.0, 1.0], (copies, len(g), 1))

    def field(at):
        around = e[:, near_by[at]]
        return 2 * (J * around.sum(axis=2) + d * np.cross(around, steps).sum(axis=2))

    out = []
    for sweep in range(sweeps):
        for half in halves:
            old = e[:, half]
            new = old + 0.7 * rng.normal(size=old.shape)
            new /= np.sqrt((new * new).sum(axis=-1, keepdims=True))
            gain = ((new - old) * field(half)).sum(axis=-1)
            gain += k * (new[..., 2] ** 2 - old[..., 2] ** 2)
            ok = np.log(rng.random(gain.shape)) < gain / kt
            e[:, half] = np.where(ok[..., None], new, old)
        if sweep >= skip and sweep % 5 == 0:
            energy = -0.5 * (e * field(np.arange(len(g)))).sum(axis=(1, 2))
            energy -= k * (e[..., 2] ** 2).sum(axis=1)
            m = e.mean(axis=1)
            out.append([energy / len(g), (m * m).sum(axis=1)])
    each = np.mean(out, axis=0)
    return each.mean(axis=1), each.std(axis=1) / np.sqrt(copies)


def test_against_metropolis_with_an_axis_and_a_dmi():
    k, d, temperature = 0.004, 0.006, 300.0
    values, errors = metropolis(4, k, d, BOLTZMANN * temperature)
    spins = SpinHamiltonian(
        SHELL,
        3.1,
        offset=False,
        dmi=(A * np.eye(3), d * np.eye(3)),
        anisotropy=k,
    )
    run = spin_monte_carlo(
        cubic(4), spins, temperatures=temperature, sweeps=40000, blocks=20
    )
    row = run.averages.row(0, named=True)
    near(row["energy"], np.hypot(row["energy_error"], errors[0]), values[0])
    square = (run.magnetization[0] ** 2).sum(axis=1) / 4.0
    parts = square.reshape(20, -1).mean(axis=1)
    near(square.mean(), np.hypot(parts.std() / np.sqrt(19), errors[1]), values[1])


def test_the_critical_point_of_the_simple_cubic_magnet():
    # Holm and Janke, Phys. Rev. B 48, 936 (1993): with J once for a bond, J / kT =
    # 0.6930(1) and the cumulant 0.6217(8) there; J of MDAPY counts twice
    spins = SpinHamiltonian(SHELL, 3.1)
    critical = 2 * J / 0.6930 / BOLTZMANN
    samples = {}
    for cells in (6, 10):
        run = spin_monte_carlo(
            cubic(cells),
            spins,
            temperatures=critical * np.array([0.97, 1.0, 1.03]),
            sweeps=6000,
            seed=cells,
        )
        row = run.averages.row(1, named=True)
        # 0.004 for what boxes so small still miss
        assert abs(row["binder"] - 0.6217) < 4 * row["binder_error"] + 0.004
        for t, m in zip(run.averages["temperature"], run.magnetization):
            samples[cells, t] = m
    atoms = {6: 216, 10: 1000}
    result = binder_crossing(samples, atoms=atoms, skip=0.0, seed=1)
    assert abs(result.crossing[0] / critical - 1) < 0.015
    # the same numbers from both
    row = run.averages.row(0, named=True)
    assert result.binder[1, 0] == pytest.approx(row["binder"], rel=1e-12)
    assert result.magnetization[1, 0] == pytest.approx(row["magnetization"], rel=1e-12)
    assert result.susceptibility[1, 0] == pytest.approx(
        row["susceptibility"], rel=1e-10
    )


def test_a_helix_grows_from_a_dmi():
    # test_spin_bonds has its energy; one turn in the 12 cells of the box along [111],
    # right-handed, and two directions that each take kT / 2
    cells, temperature = 12, 5.0
    d = np.sqrt(3.0) * J * np.tan(2 * np.pi / cells)
    bond = A * np.eye(3)
    spins = SpinHamiltonian(SHELL, 3.1, offset=False, dmi=(bond, d * np.eye(3)))
    system = cubic(cells)
    run = spin_monte_carlo(
        system,
        spins,
        temperatures=[300.0, 250.0, 200.0, 150.0, 120.0, 60.0, 20.0, temperature],
        sweeps=400,
        equilibration=1500,
    )
    best = -6.0 * np.hypot(J, d / np.sqrt(3.0))
    row = run.averages.row(-1, named=True)
    kt = BOLTZMANN * temperature
    assert row["energy"] == pytest.approx(best + kt, abs=0.01 * kt)
    # the wave that holds the order, and its hand about each axis of the cube
    e = directions(run.systems[-1])
    g = np.rint(system["positions"] / A).astype(int)
    order = g @ [cells * cells, cells, 1]
    grid = np.empty((cells**3, 3))
    grid[order] = e
    grid = grid.reshape(cells, cells, cells, 3)
    share = (np.abs(np.fft.fftn(grid, axes=(0, 1, 2))) ** 2).sum(axis=-1) / cells**6
    top = np.unravel_index(np.argmax(share), share.shape)
    assert sorted(min(t, cells - t) for t in top) == [1, 1, 1]
    for axis in range(3):
        hand = np.cross(grid, np.roll(grid, -1, axis=axis))[..., axis].mean()
        assert hand > 0.2


def test_an_antiferromagnet_by_its_sublattices():
    # without a field it is the ferromagnet with every other moment turned over
    system = cubic(6)
    label = np.rint(system["positions"] / A).astype(int).sum(axis=1) % 2
    sign = np.where(label == 0, 1.0, -1.0)
    options = {"temperatures": [200.0, 600.0], "sweeps": 4000}
    plus = spin_monte_carlo(
        system, SpinHamiltonian(SHELL, 3.1, offset=False), **options
    )
    minus = spin_monte_carlo(
        system.with_columns(magmoms=sign[:, None] * system["magmoms"]),
        SpinHamiltonian(([A], [-J]), 3.1, offset=False),
        sublattices=3 * label - 1,
        **options,
    )
    for a, b in zip(plus.averages.to_dicts(), minus.averages.to_dicts()):
        near(a["energy"], np.hypot(a["energy_error"], b["energy_error"]), b["energy"])
    cold, hot = minus.averages.to_dicts()
    assert cold["magnetization"] < 0.1 * cold["magnetization_2"]
    assert cold["magnetization_2"] > 1.3 > 0.6 > hot["magnetization_2"]
    assert cold["binder_-1"] > 0.66 > hot["binder_-1"]
    near(
        cold["magnetization_2"],
        np.hypot(cold["magnetization_2_error"], cold["magnetization_-1_error"]),
        cold["magnetization_-1"],
    )
    r = minus.records
    whole = np.stack(
        [r["magnetization_-1"].to_numpy(), r["magnetization_2"].to_numpy()]
    )
    np.testing.assert_allclose(
        whole.mean(axis=0), r["magnetization"].to_numpy(), atol=1e-14
    )


def test_against_the_dynamics():
    temperature, k = 300.0, 0.002
    spins = SpinHamiltonian(SHELL, 3.1, anisotropy=k)
    system = cubic(5)
    run = spin_monte_carlo(system, spins, temperatures=temperature, sweeps=20000)
    with MolecularDynamics(system, spins, timestep=0.002) as md:
        controls = [
            SpinLangevin(temperature, 0.5, seed=1),
            Hold(np.ones(len(system), dtype=bool)),
        ]
        md.run(12000, ensemble="nve", thermo=10, controls=controls)
        thermo = md.thermo
    energy = thermo["magnetic_energy"].to_numpy()[120:] / len(system)
    parts = np.array([p.mean() for p in np.array_split(energy, 10)])
    row = run.averages.row(0, named=True)
    near(
        row["energy"],
        np.hypot(row["energy_error"], parts.std(ddof=1) / np.sqrt(10)),
        energy.mean(),
    )
    m = np.linalg.norm(np.array(thermo["magnetization"].to_list())[120:], axis=1)
    parts = np.array([p.mean() for p in np.array_split(m, 10)])
    near(
        row["magnetization"],
        np.hypot(row["magnetization_error"], parts.std(ddof=1) / np.sqrt(10)),
        m.mean(),
    )


# --- the total moment held


def ferrimagnet(cells, small=0.6):
    system = cubic(cells)
    odd = np.rint(system["positions"] / A).astype(int).sum(axis=1) % 2
    return system.with_columns(
        magmoms=system["magmoms"] * np.where(odd, 1.0, -small)[:, None]
    ), odd


@pytest.mark.parametrize("kind", ["ferromagnet", "ferrimagnet"])
def test_holding_an_isotropic_magnet_changes_nothing(kind):
    # all directions are alike: what does not depend on them has the averages of the
    # free magnet
    temperature, j = 300.0, 0.5 * BOLTZMANN * 300.0
    if kind == "ferromagnet":
        system, labels = cubic(4), None
    else:
        (system, labels), j = ferrimagnet(4), -j
    spins = SpinHamiltonian(([A], [j]), 3.1, offset=False)
    options = {"temperatures": temperature, "blocks": 20, "sublattices": labels}
    free = spin_monte_carlo(system, spins, sweeps=100_000, **options)
    direction = np.array([1.0, 2.0, -1.0]) / np.sqrt(6.0)
    held = spin_monte_carlo(
        system, spins, sweeps=100_000, direction=3 * direction, **options
    )
    a, b = free.averages.row(0, named=True), held.averages.row(0, named=True)
    for name in ("energy", "magnetization"):
        near(b[name], np.hypot(a[f"{name}_error"], b[f"{name}_error"]), a[name])
    assert 0.9 < b["effective_share"] < 1.0
    assert 0.3 < b["acceptance"] < 0.7
    moments = held.magnetization[0]
    along = moments @ direction
    assert np.abs(moments - along[:, None] * direction).max() < 1e-12
    assert np.abs(held.records["torque"].to_numpy()).max() < 1e-15
    if labels is not None:
        whole = (b["magnetization_0"] + b["magnetization_1"]) / 2
        assert whole == pytest.approx(b["magnetization"], rel=1e-12)
        assert b["magnetization_0"] < 0 < b["magnetization_1"]


def test_the_torque_gives_how_often_a_free_magnet_points_each_way():
    # the free energy of a direction is minus the integral of the torque over the angle
    temperature = 300.0
    kt = BOLTZMANN * temperature
    spins = SpinHamiltonian(([A], [0.5 * kt]), 3.1, anisotropy=0.05 * kt)
    system = cubic(4)
    angles = np.linspace(0, np.pi / 2, 7)[1:-1]
    torques, errors = [], []
    for angle in angles:
        run = spin_monte_carlo(
            system,
            spins,
            temperatures=temperature,
            sweeps=30_000,
            direction=(np.sin(angle), 0.0, np.cos(angle)),
        )
        row = run.averages.row(0, named=True)
        torques.append(64 * np.array(row["torque"]) / kt)
        errors.append(64 * np.array(row["torque_error"]) / kt)
    torques, errors = np.array(torques), np.array(errors)
    assert (np.abs(torques[:, [0, 2]]) < 5 * errors[:, [0, 2]]).all()
    shapes = np.stack([-np.sin(2 * angles), -np.sin(4 * angles)], axis=1)
    one, two = np.linalg.lstsq(shapes, torques[:, 1], rcond=None)[0]
    c = (np.arange(5000) + 0.5) / 5000
    weight = np.exp(-one * (1 - c * c) - two * np.sin(2 * np.arccos(c)) ** 2 / 2)
    expected = weight.reshape(5, -1).sum(axis=1) / weight.sum()
    free = spin_monte_carlo(system, spins, temperatures=temperature, sweeps=150_000)
    m = free.magnetization[0]
    cosine = np.abs(m[:, 2]) / np.linalg.norm(m, axis=1)
    fifth = np.minimum((5 * cosine).astype(int), 4)
    parts = np.stack([(fifth == k).reshape(15, -1).mean(axis=1) for k in range(5)])
    for part, share in zip(parts, expected):
        near(part.mean(), np.hypot(part.std() / np.sqrt(14), 0.002 * share), share)
    assert expected[-1] > 2.5 * expected[0]


def test_an_anisotropy_falls_as_the_cube_of_the_moment():
    # Callen and Callen: at low temperature; torque at 45 degrees -K(T) a moment
    k = 1e-4
    spins = SpinHamiltonian(SHELL, 3.1, anisotropy=k)
    run = spin_monte_carlo(
        cubic(10),
        spins,
        temperatures=[50.0, 110.0],
        sweeps=3000,
        direction=(1.0, 0.0, 1.0),
    )
    for row, about in zip(run.averages.to_dicts(), (0.95, 0.89)):
        m = row["magnetization"] / 2.0
        assert abs(m - about) < 0.02
        # u, the axis of the turn from z to x, is y
        assert row["torque_error"][1] < 0.01 * k
        assert -row["torque"][1] == pytest.approx(k * m**3, rel=0.015)


@pytest.mark.filterwarnings("ignore:at .* K the samples")
@pytest.mark.parametrize("direction", [(0, 0, 1), (1, 0, 0), (-1, 2, 0.5)])
def test_what_is_held_is_in_the_frame_of_the_atoms(direction):
    from calculators.test_spin_bonds import everything, two_kinds

    system, spins = two_kinds(3), everything()
    system = system.with_columns(magmoms=system["magmoms"] + np.array([0.0, 0.0, -3.0]))
    run = spin_monte_carlo(
        system, spins, temperatures=[300.0, 50.0], sweeps=20, direction=direction
    )
    c = np.array(direction) / np.linalg.norm(direction)
    for k, end in enumerate(run.systems):
        result = spins.compute(end, ("energy", "mforces"))
        assert end.info["energy"] == pytest.approx(result.energy, rel=1e-11)
        torque = np.cross(end["magmoms"], result.mforces).sum(axis=0) / len(end)
        row = run.records.row(20 * k + 19, named=True)
        np.testing.assert_allclose(row["torque"], torque, rtol=1e-9)
        total = end["magmoms"].sum(axis=0)
        np.testing.assert_allclose(total, (total @ c) * c, atol=1e-11)
        np.testing.assert_allclose(
            np.linalg.norm(end["magmoms"], axis=1),
            np.linalg.norm(system["magmoms"], axis=1),
            rtol=1e-13,
        )


def test_rotations_of_the_start():
    rng = np.random.default_rng(0)
    for a in (*np.eye(3), *rng.normal(size=(5, 3))):
        a = a / np.linalg.norm(a)
        for b in (a, -a, np.array([0.0, 0.6, -0.8])):
            turn = _spins._turn(a, b)
            np.testing.assert_allclose(turn @ a, b, atol=1e-14)
            np.testing.assert_allclose(turn @ turn.T, np.eye(3), atol=1e-14)
            assert np.linalg.det(turn) == pytest.approx(1.0)


@pytest.mark.parametrize("field, share", [(0.0, 1 / 3), (1e-9, 1 / 6)])
def test_a_magnet_without_a_moment_to_hold_warns(field, share):
    # without exchange M_z is normal about 0, and the weights M_z^2 are worth 1 / 3 of
    # the samples; half of that where in a field M_z < 0 counts for nothing
    with pytest.warns(UserWarning, match="hardly any sum to hold"):
        run = spin_monte_carlo(
            cubic(6),
            SpinHamiltonian(([A], [0.0]), 3.1, field=(0, 0, field)),
            temperatures=300.0,
            sweeps=20_000,
            direction=(0, 0, 1),
        )
    assert run.averages["effective_share"][0] == pytest.approx(share, rel=0.1)
    # the mean of a weighted by M_z^2 over the half line: 2 sqrt(2 / pi) sigma
    row = run.averages.row(0, named=True)
    sigma = 2.0 / np.sqrt(3 * 216)
    expected = 2 * np.sqrt(2 / np.pi) * sigma
    near(row["magnetization"], row["magnetization_error"], expected)


def test_what_cannot_be_held():
    system, _ = ferrimagnet(4, small=0.999)
    with pytest.warns(UserWarning, match="antiferromagnet"):
        spin_monte_carlo(
            system,
            SpinHamiltonian(([A], [-J]), 3.1),
            temperatures=300.0,
            sweeps=1000,
            direction=(0, 0, 1),
        )
    # no sample at all
    field = SpinHamiltonian(SHELL, 3.1, field=(0, 0, 1.0))
    spins = _spins._Spins(cubic(2), field, None, 0)
    with pytest.warns(UserWarning, match="worth only 0 %"):
        row = _spins._held_averages(
            300.0, np.ones(8), -np.ones((8, 1)), np.zeros((8, 3)), 4, spins, []
        )
    assert np.isnan(row["energy"]) and row["effective_share"] == 0.0


# --- colors, boxes, threads


def random_moments(system, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=(len(system), 3))
    size = 1.0 + rng.random(len(system))
    return system.with_columns(magmoms=e * (size / np.linalg.norm(e, axis=1))[:, None])


@pytest.mark.parametrize("cells", [1, 2, 3, (1, 2, 5), 6])
@pytest.mark.parametrize("structure, cutoff", [("sc", 1.5), ("bcc", 1.7), ("fcc", 1.3)])
def test_no_two_moments_of_a_color_have_a_bond(structure, cutoff, cells):
    # also where a moment is its own neighbor, or has another by several images: the
    # energy of the chain is that of the Hamiltonian
    repeat = (cells,) * 3 if np.ndim(cells) == 0 else cells
    crystal = build_crystal(structure, A, elements="Fe", repeat=repeat)
    system = random_moments(crystal)
    spins = SpinHamiltonian((0.01, 0.1, 2.5), cutoff * A, field=(0, 0, 50.0))
    terms = spins._spin_terms(system, None)
    parts = _spins._colored(system, terms, terms.sizes > 0)
    color = np.repeat(np.arange(len(parts["colors"]) - 1), np.diff(parts["colors"]))
    i = np.repeat(np.arange(len(system)), np.diff(parts["offsets"]))
    assert not (color[i] == color[parts["neighbors"]]).any()
    most = np.diff(parts["offsets"]).max()
    assert len(parts["colors"]) - 1 <= most + 1
    run = spin_monte_carlo(system, spins, temperatures=400.0, sweeps=5, blocks=2)
    end = run.systems[0]
    assert end.info["energy"] == pytest.approx(spins.compute(end).energy, rel=1e-11)
    np.testing.assert_allclose(
        np.linalg.norm(end["magmoms"], axis=1),
        np.linalg.norm(system["magmoms"], axis=1),
        rtol=1e-14,
    )


@pytest.mark.parametrize("cells", [1, 2])
def test_tensors_in_thin_boxes(cells):
    from calculators.test_spin_bonds import AXES, FIELD, KS, bonds, two_kinds

    system = two_kinds(cells)
    vectors, types, tensors, ds = bonds()
    options = {"anisotropy": KS, "axis": AXES, "field": FIELD}
    whole = SpinHamiltonian(
        (vectors, tensors, types), 3.2, dmi=(vectors, ds, types), **options
    )
    if cells == 1:
        with pytest.raises(InvalidParameter, match="its own neighbor by a tensor"):
            spin_monte_carlo(system, whole, temperatures=10.0, sweeps=8)
        # numbers and D make no more than a constant there
        whole = SpinHamiltonian(
            (vectors, np.trace(tensors, axis1=1, axis2=2), types),
            3.2,
            dmi=(vectors, ds, types),
            landau=(-0.1, 0.01),
            **options,
        )
    run = spin_monte_carlo(system, whole, temperatures=[300.0, 20.0], sweeps=8)
    for end in run.systems:
        assert end.info["energy"] == pytest.approx(whole.compute(end).energy, rel=1e-11)


def test_colors_of_what_fits_and_what_does_not():
    def colors(cells, cutoff=3.1):
        system = cubic(cells)
        terms = SpinHamiltonian(([A], [J]), cutoff)._spin_terms(system, None)
        return len(_spins._colored(system, terms, terms.sizes > 0)["colors"]) - 1

    assert colors(8) == 2
    assert 3 <= colors(7) <= 7
    # all neighbors of all: one after the other
    assert colors(2, 5.3) == 8
    with pytest.raises(ValueError, match="do not fit"):
        _core.calculators.color_spins(
            np.array([0, 1]), np.array([0], dtype=mdapy.index_dtype), np.array([0])
        )
    with pytest.raises(ValueError, match="order"):
        _core.calculators.color_spins(
            np.array([0, 0]), np.zeros(0, dtype=mdapy.index_dtype), np.array([1])
        )


@pytest.mark.parametrize("direction", [None, (1, 1, 1)])
def test_the_same_bits_for_any_number_of_threads(direction):
    options = {"temperatures": [500.0, 300.0]}
    system = random_moments(build_crystal("bcc", A, elements="Fe", repeat=(8, 8, 8)))
    spins = SpinHamiltonian(
        (0.01, 0.1, 2.5),
        3.2,
        anisotropy=0.01,
        axis=(1, 1, 0),
        dmi=(A * np.eye(3), 0.002 * np.eye(3)),
    )
    before = threads.get_num_threads()
    found = []
    try:
        for count in (1, 2, 4):
            threads.set_num_threads(count)
            run = spin_monte_carlo(
                system, spins, sweeps=30, seed=9, **(options | {"direction": direction})
            )
            found.append(run)
    finally:
        threads.set_num_threads(before)
    for run in found[1:]:
        assert run.records.equals(found[0].records)
        assert run.averages.equals(found[0].averages)
        np.testing.assert_array_equal(
            run.systems[1]["magmoms"], found[0].systems[1]["magmoms"]
        )
    other = spin_monte_carlo(system, spins, temperatures=500.0, sweeps=30, seed=10)
    assert not np.array_equal(other.records["energy"], found[0].records["energy"][:30])


# --- what goes in and comes out


def test_records_log_progress_and_what_stays():
    system = cubic(4)
    m = system["magmoms"].copy()
    m[::5] = 0.0
    system = system.with_columns(magmoms=m, mforces=np.zeros_like(m))
    spins = SpinHamiltonian(SHELL, 3.1, anisotropy=1e-3)
    stream, calls = io.StringIO(), []
    run = spin_monte_carlo(
        system,
        spins,
        temperatures=[300, 100],
        sweeps=19,
        equilibration=12,
        record_every=2,
        blocks=3,
        log=stream,
        progress=lambda done, total: calls.append((done, total)),
    )
    assert run.records["sweep"].to_list() == 2 * list(range(2, 21, 2))
    assert run.records.schema["magnetization"] == pl.Array(pl.Float64, 3)
    assert run.averages["temperature"].to_list() == [300.0, 100.0]
    assert calls[-1] == (64, 64) and calls[0] == (10, 64) and calls[1] == (12, 64)
    for k, moments in enumerate(run.magnetization):
        rows = run.records[10 * k : 10 * k + 10]
        np.testing.assert_array_equal(rows["magnetization"].to_numpy(), moments)
        assert not moments.flags.writeable
    end = run.systems[1]
    assert not end["magmoms"][::5].any()
    assert "mforces" not in end.table.columns
    assert end.info["energy"] == run.records["energy"][-1]
    has = np.linalg.norm(m, axis=1) > 0
    np.testing.assert_allclose(
        end["magmoms"][has].mean(axis=0), run.magnetization[1][-1], atol=1e-14
    )
    text = stream.getvalue()
    assert "51 moments" in text and "colors" in text and "over_relaxation 2" in text
    table = np.loadtxt(io.StringIO(text))
    assert table.shape == (20, 11)
    np.testing.assert_allclose(table[:, 2], run.records["energy"], atol=1e-6)
    shares = table[:, 6:10]
    # at 100 K a few records may take no move to a direction of its own
    assert (shares[:, :3] > 0).all() and ((shares >= 0) & (shares <= 1)).all()
    # without an axis nothing is rejected, and no shares are written
    stream = io.StringIO()
    spin_monte_carlo(
        system, SpinHamiltonian(SHELL, 3.1), temperatures=300, sweeps=8, log=stream
    )
    assert np.loadtxt(io.StringIO(stream.getvalue())).shape == (8, 7)


def test_the_error_of_the_blocks():
    # independent numbers: the error of a mean is its spread over the root of their
    # number, and that of a variance known too
    rng = np.random.default_rng(0)
    x = rng.normal(size=100000)
    parts = _spins._blocks(np.stack([np.ones_like(x), x, x * x], axis=1), 100)
    values, errors = _spins._jackknife(
        parts,
        lambda s: np.stack(
            [
                s[..., 1] / s[..., 0],
                s[..., 2] / s[..., 0] - (s[..., 1] / s[..., 0]) ** 2,
            ],
            axis=-1,
        ),
    )
    np.testing.assert_allclose(values, [x.mean(), x.var()], rtol=1e-9)
    np.testing.assert_allclose(errors, [1e5**-0.5, (2 / 1e5) ** 0.5], rtol=0.25)


def test_what_is_refused():
    system, spins = cubic(2), SpinHamiltonian(SHELL, 3.1)
    good = {"temperatures": 300.0, "sweeps": 10}

    def refused(match, **options):
        with pytest.raises(InvalidParameter, match=match):
            spin_monte_carlo(system, spins, **(good | options))

    for bad in (0.0, -1.0, np.nan, np.inf, [], [[1.0]], "hot", [300.0, 0.0]):
        refused("temperatures must be", temperatures=bad)
    refused("sweeps", sweeps=0)
    refused("record_every", record_every=0)
    refused("equilibration", equilibration=-1)
    refused("over_relaxation", over_relaxation=-1)
    refused("blocks", blocks=1)
    refused("seed must be below", seed=2**64)
    refused("fewer than the 8 blocks", sweeps=7)
    refused("fewer than the 8 blocks", record_every=2)
    for bad in (1.0, [1, 0], [0, 0, 0], [1, np.nan, 0], "up"):
        refused("direction must be three numbers", direction=bad)
    refused("no part in runs with a direction", direction=[1, 0, 0], over_relaxation=1)
    turned = system.with_columns(
        magmoms=system["magmoms"] * np.where(np.arange(8) % 2, 1.0, -1.0)[:, None]
    )
    with pytest.raises(InvalidParameter, match="add up to zero"):
        spin_monte_carlo(turned, spins, **good, direction=[0, 0, 1])
    single = SpinHamiltonian(([A], [0.0]), 3.1)
    with pytest.raises(InvalidParameter, match="two moments or more"):
        spin_monte_carlo(cubic(1), single, **good, direction=[0, 0, 1])
    for bad in ([1, 2], np.ones(8), np.ones((8, 1), dtype=int)):
        refused("sublattices", sublattices=bad)
    with pytest.raises(InvalidParameter, match="needs a SpinHamiltonian, not EAM"):
        spin_monte_carlo(system, EAM.zhou(["Fe"]), **good)
    nothing = system.with_columns(magmoms=np.zeros((8, 3)))
    with pytest.raises(InvalidParameter, match="no atom has a magnetic moment"):
        spin_monte_carlo(nothing, spins, **good)
    huge = SpinHamiltonian(([A], [1e308]), 3.1)
    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.raises(CalculationFailed, match="not finite"),
    ):
        spin_monte_carlo(system, huge, **good)
    token = CancelToken()

    def stop(done, total):
        token.cancel()

    with pytest.raises(Cancelled):
        spin_monte_carlo(system, spins, **good, cancel=token, progress=stop)


def test_the_kernel_checks_its_terms():
    system, spins = cubic(2), SpinHamiltonian(SHELL, 3.1)
    terms = spins._spin_terms(system, None)
    parts = _spins._colored(system, terms, terms.sizes > 0)
    parts.pop("atoms")
    zeros = np.zeros(8, dtype=np.int32)
    good = parts | {"groups": zeros, "group_count": 1, "seed": 0}
    _core.calculators.SpinChain(**good)
    for bad in (
        {"colors": good["colors"][:-1]},
        {"groups": zeros + 1},
        {"sizes": good["sizes"][:-1]},
        {"couplings": good["couplings"][:-1]},
        {"kinds": np.ones(len(good["neighbors"]), dtype=np.int32)},
        {"neighbors": good["neighbors"] + mdapy.index_dtype.type(8)},
        {"offsets": good["offsets"][::-1].copy()},
    ):
        with pytest.raises(ValueError, match="do not fit the spins"):
            _core.calculators.SpinChain(**(good | bad))
