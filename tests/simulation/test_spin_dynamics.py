# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The dynamics of magnetic moments against what is known of it: the
precession of a moment in a field and its damping, the energy and the total
moment that the exchange keeps, the frequency of a spin wave, the moments of
a bath (the Langevin function, the distribution about an easy axis, their
temperature), the total energy with atoms that move, and the runs it
refuses."""

import math

import numpy as np
import pytest

import mdapy
import mdapy.simulation._spins as spins_module
from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import Morse, Overlay, SpinHamiltonian
from mdapy.errors import InvalidParameter, MissingProperty
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Deform, Hold, Langevin, SpinLangevin, Switch

A, B, D, CUTOFF = 0.01363, 0.2171, 1.841, 3.5
MORSE = Morse({"Fe": (0.4174, 1.3885, 2.845)}, 4.5)
HBAR = units.PLANCK / (2.0 * math.pi)
KB = units.BOLTZMANN
MU_B = units.BOHR_MAGNETON


def iron(seed=0, repeat=4, moment=2.2, tilt=0.6, spread=0.0, speed=0.0):
    rng = np.random.default_rng(seed)
    crystal = build_crystal("bcc", 2.8665, elements="Fe", repeat=(repeat,) * 3)
    n = len(crystal)
    e = np.tile([0.0, 0.0, 1.0], (n, 1)) + tilt * rng.normal(size=(n, 3))
    e /= np.linalg.norm(e, axis=1)[:, None]
    columns = {"magmoms": moment * e}
    if spread:
        columns["positions"] = crystal["positions"] + spread * rng.normal(size=(n, 3))
    if speed:
        columns["velocities"] = speed * rng.normal(size=(n, 3))
    return crystal.with_columns(**columns)


def apart(count, moment, direction=(1.0, 0.0, 0.0)):
    """Atoms too far from each other to interact, with the same moment."""
    side = math.ceil(count ** (1 / 3))
    crystal = build_crystal("sc", 5.0, elements="Fe", repeat=(side,) * 3)
    crystal = crystal.filter(np.arange(len(crystal)) < count)
    e = np.asarray(direction, dtype=float)
    return crystal.with_columns(
        magmoms=np.tile(moment * e / np.linalg.norm(e), (count, 1))
    )


def held(system):
    return Hold(np.ones(len(system), dtype=bool))


def directions(system):
    m = system["magmoms"]
    return m / np.linalg.norm(m, axis=1)[:, None]


@pytest.mark.parametrize("moment", [0.7, 2.2])
def test_a_moment_precesses_at_the_larmor_frequency(moment):
    # g mu_B B / hbar whatever its size, exactly at any time step
    system = apart(1, moment, (1.0, 0.0, 1.0))
    field = 50.0
    spin = SpinHamiltonian((0.0, 0.0, 1.0), 3.0, field=(0.0, 0.0, field))
    md = MolecularDynamics(system, spin, timestep=5e-3)
    md.run(337, controls=[held(system)])
    e = directions(md.system)[0]
    angle = 2.0 * MU_B * field / HBAR * 337 * 5e-3
    assert angle > 10.0  # more than a turn
    expected = [math.cos(angle) / math.sqrt(2), math.sin(angle) / math.sqrt(2),
                1 / math.sqrt(2)]  # fmt: skip
    np.testing.assert_allclose(e, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(md.system["magmoms"]), moment, rtol=1e-12)
    # 27.99 GHz a tesla for g = 2
    assert 2.0 * MU_B / HBAR / (2 * math.pi) * 1e3 == pytest.approx(27.99249, rel=1e-6)


def test_the_cayley_turn_is_short_of_the_angle(monkeypatch):
    monkeypatch.setattr(spins_module, "CAYLEY", True)
    system = apart(1, 2.0)
    spin = SpinHamiltonian((0.0, 0.0, 1.0), 3.0, field=(0.0, 0.0, 400.0))
    dt = 2e-3
    md = MolecularDynamics(system, spin, timestep=dt)
    md.run(1, controls=[held(system)])
    e = directions(md.system)[0]
    w = 2.0 * MU_B * 400.0 / HBAR
    # four turns of a quarter of the step each
    assert math.atan2(e[1], e[0]) == pytest.approx(
        4 * 2 * math.atan(w * dt / 8), rel=1e-12
    )
    assert math.atan2(e[1], e[0]) < w * dt * (1 - 1e-5)


@pytest.mark.parametrize("moment", [1.0, 2.2])
def test_damping_turns_a_moment_to_the_field(moment):
    # the equation of Landau, Lifshitz and Gilbert for one moment:
    # tan(theta / 2) falls as exp(-alpha w t / (1 + alpha²)) while it turns
    # about the field at w / (1 + alpha²)
    alpha, field, theta = 0.2, 80.0, 2.0
    system = apart(1, moment, (math.sin(theta), 0.0, math.cos(theta)))
    spin = SpinHamiltonian((0.0, 0.0, 1.0), 3.0, field=(0.0, 0.0, field))
    errors = []
    for dt in (2e-3, 1e-3):
        md = MolecularDynamics(system, spin, timestep=dt)
        steps = round(0.4 / dt)
        md.run(steps, controls=[held(system), SpinLangevin(0.0, alpha)])
        e = directions(md.system)[0]
        w = 2.0 * MU_B * field / HBAR
        t = steps * dt
        polar = 2 * math.atan(
            math.tan(theta / 2) * math.exp(-alpha * w * t / (1 + alpha**2))
        )
        phase = w * t / (1 + alpha**2)
        expected = np.array([math.sin(polar) * math.cos(phase),
                             math.sin(polar) * math.sin(phase), math.cos(polar)])  # fmt: skip
        assert polar < 0.5 * theta
        errors.append(np.abs(e - expected).max())
    assert errors[1] < 2e-5
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.1)  # second order


def test_exchange_and_field_keep_the_energy_of_held_atoms():
    system = iron(seed=1)
    spin = SpinHamiltonian((A, B, D), CUTOFF, field=(10.0, 0.0, 30.0))
    md = MolecularDynamics(system, spin, timestep=2e-3)
    md.run(300, thermo=10, controls=[held(system)])
    energy = md.thermo["potential_energy"].to_numpy()
    assert np.abs(energy - energy[0]).max() < 1e-11 * abs(energy[0])
    np.testing.assert_allclose(
        md.thermo["magnetic_energy"].to_numpy(), energy, rtol=1e-13
    )
    final = md.system
    np.testing.assert_allclose(
        np.linalg.norm(final["magmoms"], axis=1), 2.2, rtol=0, atol=1e-13
    )
    assert np.abs(directions(final) - directions(system)).max() > 0.5
    np.testing.assert_array_equal(final["positions"], system["positions"])
    assert energy[-1] == pytest.approx(spin.compute(final).energy, rel=1e-13)


def test_the_total_moment_wobbles_as_the_square_of_the_time_step():
    # each moment turns about the others in its turn, which keeps their sum
    # to second order, without a drift
    system = iron(seed=2)
    spin = SpinHamiltonian((A, B, D), CUTOFF)
    worst = []
    for dt in (2e-3, 1e-3):
        md = MolecularDynamics(system, spin, timestep=dt)
        md.run(round(0.3 / dt), thermo=1, controls=[held(system)])
        m = np.array(md.thermo["magnetization"].to_list())
        worst.append(np.abs(m - m[0]).max())
    assert worst[1] < 2e-3
    assert worst[0] / worst[1] == pytest.approx(4.0, rel=0.15)


@pytest.mark.parametrize("cayley", [False, True])
def test_an_easy_axis_keeps_the_energy_of_held_atoms(monkeypatch, cayley):
    # a turn about the pull at its middle keeps an energy of second degree
    # in the moment, at any time step
    monkeypatch.setattr(spins_module, "CAYLEY", cayley)
    system = iron(seed=3)
    spin = SpinHamiltonian(
        (A, B, D), CUTOFF, anisotropy=0.02, axis=(1, 1, 0), field=(0, 0, 20.0)
    )
    md = MolecularDynamics(system, spin, timestep=2e-3)
    md.run(100, thermo=1, controls=[held(system)])
    energy = md.thermo["potential_energy"].to_numpy()
    assert np.abs(energy - energy[0]).max() < 1e-11 * abs(energy[0])
    assert np.abs(directions(md.system) - directions(system)).max() > 0.5


def test_the_pull_of_an_axis_at_the_start_of_a_turn_loses_energy(monkeypatch):
    # as LAMMPS takes it: a loss in proportion to the time step
    monkeypatch.setattr(spins_module, "PASSES", 0)
    system = iron(seed=3)
    spin = SpinHamiltonian((A, B, D), CUTOFF, anisotropy=0.02, axis=(1, 1, 0))
    lost = []
    for dt in (1e-3, 5e-4):
        md = MolecularDynamics(system, spin, timestep=dt)
        md.run(round(0.1 / dt), thermo=1, controls=[held(system)])
        energy = md.thermo["potential_energy"].to_numpy()
        assert (np.diff(energy) < 0).all()
        lost.append(energy[0] - energy[-1])
    assert lost[1] > 0.1
    assert lost[0] / lost[1] == pytest.approx(2.0, rel=0.1)


def test_a_spin_wave_turns_at_the_magnon_frequency():
    # 4 (J(0) - J(q)) / (m hbar), from the exchange of two shells
    moment, repeat, a = 2.2, 4, 2.8665
    crystal = build_crystal("bcc", a, elements="Fe", repeat=(repeat,) * 3)
    x = crystal["positions"]
    q = 2 * math.pi / (repeat * a) * np.array([1.0, 0.0, 1.0])
    phase = x @ q
    small = 1e-4
    e = np.stack([small * np.cos(phase), small * np.sin(phase), np.ones(len(x))], 1)
    e /= np.linalg.norm(e, axis=1)[:, None]
    system = crystal.with_columns(magmoms=moment * e)
    first, second = a * math.sqrt(3) / 2, a
    j1, j2 = 0.012, 0.005
    spin = SpinHamiltonian(([first, second], [j1, j2]), 3.0)
    near = (
        a / 2 * np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
    )
    far = a * np.concatenate([np.eye(3), -np.eye(3)])
    lost = j1 * (1 - np.cos(near @ q)).sum() + j2 * (1 - np.cos(far @ q)).sum()
    w = 4.0 * lost / (moment * HBAR)
    dt = 2e-4
    steps = round(2 * math.pi / w / dt)  # about a period
    md = MolecularDynamics(system, spin, timestep=dt)
    frames = list(md.iterate(steps, save_every=1, controls=[held(system)]))
    turned = np.unwrap(
        [math.atan2(f["magmoms"][0, 1], f["magmoms"][0, 0]) for f in frames]
    )
    rate = np.polyfit(np.arange(len(frames)) * dt, turned, 1)[0]
    assert rate == pytest.approx(w, rel=2e-4)
    assert abs(turned[-1] - turned[0]) > 6.0


def test_atoms_and_moments_keep_the_total_energy_to_second_order():
    system = iron(seed=4, spread=0.03, speed=1.5)
    spin = SpinHamiltonian((A, B, D), CUTOFF, field=(0.0, 0.0, 20.0))
    worst = []
    for dt in (2e-3, 1e-3):
        md = MolecularDynamics(system, Overlay([MORSE, spin]), timestep=dt)
        md.run(round(0.2 / dt), thermo=1)
        total = md.thermo["total_energy"].to_numpy()
        worst.append(np.abs(total - total[0]).max())
        exchanged = md.thermo["magnetic_energy"].to_numpy()
        assert np.ptp(exchanged) > 10 * worst[-1]  # the moments and atoms trade energy
    assert worst[1] < 2e-3
    assert worst[0] / worst[1] == pytest.approx(4.0, rel=0.2)
    final = md.system
    assert md.thermo["magnetic_energy"][-1] == pytest.approx(
        spin.compute(final).energy, rel=1e-10
    )
    assert md.thermo["potential_energy"][-1] == pytest.approx(
        Overlay([MORSE, spin]).compute(final).energy, rel=1e-10
    )


@pytest.mark.parametrize("moment", [1.0, 3.0])
def test_moments_of_a_bath_follow_the_langevin_function(moment):
    # coth(x) - 1 / x with x = m mu_B B / (k T), whatever the size of the
    # moments: the random field of a small moment is the stronger
    count, field, temperature = 512, 100.0, 60.0
    system = apart(count, moment)
    spin = SpinHamiltonian((0.0, 0.0, 1.0), 3.0, field=(0.0, 0.0, field))
    md = MolecularDynamics(system, spin, timestep=2e-3)
    bath = SpinLangevin(temperature, 0.5, seed=7)
    md.run(300, controls=[held(system), bath])
    md.run(3000, thermo=5, controls=[held(system), bath])
    rows = md.thermo.filter(md.thermo["step"] > 300)
    along = np.array(rows["magnetization"].to_list())[:, 2].mean() / moment
    x = moment * MU_B * field / (KB * temperature)
    assert along == pytest.approx(1 / math.tanh(x) - 1 / x, abs=0.015)
    # a random field without the 1 + alpha² of its width is a quarter colder
    assert rows["spin_temperature"].mean() == pytest.approx(temperature, rel=0.055)
    assert rows["magnetic_energy"].mean() / count == pytest.approx(
        -moment * MU_B * field * (1 / math.tanh(x) - 1 / x), rel=0.05
    )


def test_moments_of_a_bath_about_an_easy_axis():
    # the mean of (e . n)² of exp(K (e . n)² / k T), and the temperature of
    # the moments with the curvature of the axis
    count, anisotropy, temperature = 512, 0.012, 80.0
    system = apart(count, 2.0)
    spin = SpinHamiltonian((0.0, 0.0, 1.0), 3.0, anisotropy=anisotropy, axis=(0, 1, 1))
    md = MolecularDynamics(system, spin, timestep=1e-3)
    bath = SpinLangevin(temperature, 0.5, seed=11)
    md.run(400, controls=[held(system), bath])
    md.run(4000, thermo=5, controls=[held(system), bath])
    rows = md.thermo.filter(md.thermo["step"] > 400)
    u = np.linspace(-1.0, 1.0, 20001)
    weight = np.exp(anisotropy * u * u / (KB * temperature))
    expected = (u * u * weight).sum() / weight.sum()
    assert expected > 0.45  # not the third of free moments
    measured = -rows["magnetic_energy"].mean() / (count * anisotropy)
    assert measured == pytest.approx(expected, abs=0.015)
    # a random field without the 1 + alpha² of its width is a quarter colder
    assert rows["spin_temperature"].mean() == pytest.approx(temperature, rel=0.065)


def test_coupled_moments_and_atoms_reach_the_temperature_of_their_baths():
    system = iron(seed=5, repeat=3, tilt=0.3)
    spin = SpinHamiltonian((A, B, D), CUTOFF)
    md = MolecularDynamics(system, Overlay([MORSE, spin]), timestep=1e-3)
    everyone = np.ones(len(system), dtype=bool)
    controls = [
        SpinLangevin(300.0, 0.3, seed=3),
        Langevin(everyone, 300.0, damping=0.05, seed=4),
    ]
    md.run(400, controls=controls)
    md.run(1200, thermo=5, controls=controls)
    rows = md.thermo.filter(md.thermo["step"] > 400)
    assert rows["spin_temperature"].mean() == pytest.approx(300.0, rel=0.1)
    assert rows["temperature"].mean() == pytest.approx(300.0, rel=0.15)
    m = np.linalg.norm(np.array(rows["magnetization"].to_list()), axis=1)
    assert m.mean() > 1.2  # ordered,
    assert m.mean() < 2.15  # not aligned


def test_a_bath_is_its_seed_and_warms_with_its_run():
    system = iron(seed=6, repeat=3, tilt=0.0)
    spin = SpinHamiltonian((A, B, D), CUTOFF)

    def final(seed, temperature=(0.0, 600.0)):
        md = MolecularDynamics(system, spin, timestep=1e-3)
        bath = SpinLangevin(temperature, 0.2, seed=seed)
        md.run(300, thermo=50, controls=[held(system), bath])
        return md.system["magmoms"], md.thermo["spin_temperature"].to_numpy()

    (a, ta), (b, _), (c, _) = final(1), final(1), final(2)
    np.testing.assert_array_equal(a, b)
    assert np.abs(a - c).max() > 0.1
    assert ta[0] == 0.0 and ta[-1] > 2 * ta[2] > 0.0
    # with no seed, another each time
    unseeded = [final(None)[0] for _ in range(2)]
    assert np.abs(unseeded[0] - unseeded[1]).max() > 0.01
    # at 0 K the moments settle
    md = MolecularDynamics(iron(seed=6, repeat=3), spin, timestep=1e-3)
    md.run(600, thermo=100, controls=[held(system), SpinLangevin(0.0, 0.5)])
    energy = md.thermo["magnetic_energy"].to_numpy()
    assert (np.diff(energy) < 1e-12).all() and 0.0 < energy[1] < 1e-3 * energy[0]


@pytest.mark.parametrize(
    "options",
    [
        {"ensemble": "nvt", "temperature": 300.0},
        {"ensemble": "npt", "temperature": 300.0, "pressure": 0.0},
        {"ensemble": "nph", "pressure": 1.0, "barostat": "aniso"},
        {"controls": [Deform(xx=0.5)]},
    ],
    ids=["nvt", "npt", "nph", "deform"],
)
def test_the_moments_follow_the_atoms_in_every_ensemble(options):
    # the terms of the moments are those of the places of the atoms and of
    # the box as they change
    system = iron(seed=7, repeat=3, spread=0.02)
    spin = SpinHamiltonian((A, B, D), CUTOFF, offset=False)
    potential = Overlay([MORSE, spin])
    md = MolecularDynamics(system, potential, timestep=1e-3)
    md.velocities(300.0, seed=2)
    md.run(60, thermo=20, **options)
    final = md.system
    assert not np.array_equal(final.box.matrix, system.box.matrix) or (
        options.get("ensemble") == "nvt"
    )
    if "controls" in options:
        # the box is deformed at the end of a step, after its energies: a
        # step without it gives those of the atoms as they are
        md.run(1, thermo=1)
        final = md.system
    row = md.thermo[-1]
    assert row["magnetic_energy"][0] == pytest.approx(
        spin.compute(final).energy, rel=1e-9
    )
    assert row["potential_energy"][0] == pytest.approx(
        potential.compute(final).energy, rel=1e-9
    )
    np.testing.assert_allclose(
        np.linalg.norm(final["magmoms"], axis=1), 2.2, rtol=0, atol=1e-12
    )


def test_atoms_without_moments_stay_as_they_are():
    system = iron(seed=8, repeat=3)
    m = system["magmoms"].copy()
    m[::4] = 0.0
    system = system.with_columns(magmoms=m)
    spin = SpinHamiltonian((A, B, D), CUTOFF, field=(0, 0, 50.0))
    md = MolecularDynamics(system, spin, timestep=1e-3)
    md.run(50, controls=[held(system), SpinLangevin(100.0, 0.1, seed=1)])
    after = md.system["magmoms"]
    assert np.abs(after[::4]).max() == 0.0
    assert np.isfinite(after).all() and np.abs(after - m).max() > 0.1
    mean = md.thermo["magnetization"][-1].to_numpy()
    np.testing.assert_allclose(mean, after.sum(axis=0) / (m.any(axis=1).sum()))


def test_a_run_finished_from_its_restart_is_the_run(tmp_path):
    system = iron(seed=9, repeat=3, spread=0.02, speed=1.0)
    spin = SpinHamiltonian((A, B, D), CUTOFF, anisotropy=1e-3)
    potential = Overlay([MORSE, spin])
    options = {"thermo": 10, "controls": [SpinLangevin(200.0, 0.1, seed=5)]}
    with MolecularDynamics(system, potential, timestep=1e-3) as md:
        md.run(60, **options)
        whole = (md.system, md.thermo)
    path = tmp_path / "md.restart"
    with MolecularDynamics(system, potential, timestep=1e-3) as md:
        frames = md.iterate(
            60, save_every=30, restart=path, restart_every=30, **options
        )
        for frame in frames:
            if frame.info["timestep"] >= 60:
                break
        frames.close()
    again = MolecularDynamics.load(path, potential)
    assert again.step == 30
    again.resume()
    np.testing.assert_allclose(again.system["magmoms"], whole[0]["magmoms"], atol=1e-11)
    np.testing.assert_allclose(
        again.system["positions"], whole[0]["positions"], atol=1e-11
    )
    np.testing.assert_allclose(
        again.thermo["magnetic_energy"].to_numpy(),
        whole[1]["magnetic_energy"].to_numpy(),
        atol=1e-10,
    )


def test_runs_without_moments_record_none():
    crystal = build_crystal("bcc", 2.8665, elements="Fe", repeat=(3, 3, 3))
    md = MolecularDynamics(crystal, MORSE, timestep=1e-3)
    md.run(2)
    assert "magnetization" not in md.thermo.columns
    # moments that no potential turns stay a column of the atoms
    md = MolecularDynamics(iron(repeat=3), MORSE, timestep=1e-3)
    md.run(2)
    np.testing.assert_array_equal(md.system["magmoms"], iron(repeat=3)["magmoms"])


def test_what_is_refused():
    system = iron(repeat=3)
    spin = SpinHamiltonian((A, B, D), CUTOFF)
    with pytest.raises(MissingProperty, match="magmoms"):
        MolecularDynamics(system.drop("magmoms"), spin)
    with pytest.raises(InvalidParameter, match="one SpinHamiltonian"):
        MolecularDynamics(system, Overlay([spin, spin]))
    with pytest.raises(InvalidParameter, match="path-integral"):
        MolecularDynamics(system, Overlay([MORSE, spin]), beads=4)
    # a box turned away from x
    turn = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    turned = system.with_box(mdapy.Box(system.box.matrix @ turn.T)).with_columns(
        positions=system["positions"] @ turn.T
    )
    with pytest.raises(InvalidParameter, match="along x"):
        MolecularDynamics(turned, spin)
    swapped = system.with_box(mdapy.Box(system.box.matrix[[0, 2, 1]]))
    with pytest.raises(InvalidParameter, match="along x"):
        MolecularDynamics(swapped, spin)
    md = MolecularDynamics(system, MORSE)
    with pytest.raises(InvalidParameter, match="needs magnetic moments"):
        md.run(1, controls=[SpinLangevin(100.0, 0.1)])
    md = MolecularDynamics(system, Overlay([MORSE, spin]))
    with pytest.raises(InvalidParameter, match="one SpinLangevin"):
        md.run(1, controls=[SpinLangevin(100.0, 0.1), SpinLangevin(100.0, 0.1)])
    with pytest.raises(InvalidParameter, match="Switch"):
        md.run(1, controls=[Switch(None), SpinLangevin(100.0, 0.1)])
    with pytest.raises(InvalidParameter, match="msst, a Switch"):
        md.run(1, controls=[Switch(None)])
    with pytest.raises(InvalidParameter, match="msst, a Switch"):
        md.run(1, ensemble="msst", barostat="z", shock_velocity=50.0)
    shells = SpinHamiltonian(([2.48], [0.01]), 2.6)
    md = MolecularDynamics(system, Overlay([MORSE, shells]))
    with pytest.raises(InvalidParameter, match="shells gives no forces"):
        md.run(1)
    half = np.arange(len(system)) < 10
    with pytest.raises(InvalidParameter, match="shells gives no forces"):
        md.run(1, controls=[Hold(half)])
    md.run(1, controls=[held(system)])
    for bad in (-1.0, (100.0, -1.0), (1.0, 2.0, 3.0), np.nan):
        with pytest.raises(InvalidParameter, match="temperature"):
            SpinLangevin(bad, 0.1)
    for bad in (0.0, -0.1, np.inf, [0.1, 0.2]):
        with pytest.raises(InvalidParameter, match="damping"):
            SpinLangevin(100.0, bad)
    for bad in (0, -3, 1.5, True):
        with pytest.raises(InvalidParameter, match="seed"):
            SpinLangevin(100.0, 0.1, seed=bad)
    assert repr(SpinLangevin(100.0, 0.1, seed=3)) == (
        "SpinLangevin(100.0 K, damping=0.1, seed=3)"
    )
    assert repr(SpinLangevin((0.0, 50.0), 0.1)) == (
        "SpinLangevin(0.0 to 50.0 K, damping=0.1, seed=None)"
    )
