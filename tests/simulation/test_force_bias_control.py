# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""ForceBias, the force-bias Monte Carlo between the steps of molecular
dynamics: what it does to a run, that it is a heat bath of oscillators, its
temperature, threads, restarts and seeds, and what it does not go with.
tests/simulation/test_deposit.py has it in a film that grows,
tests/simulation/test_domain.py on many processes, tests/cuda on a GPU."""

import io
import math

import numpy as np
import pytest

from mdapy import num_threads
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM, LAMMPS, Overlay, SpinHamiltonian, _gpu
from mdapy.errors import InvalidParameter
from mdapy.simulation import MolecularDynamics, ParallelTempering, _integrator
from mdapy.simulation.controls import (
    AdaptiveTimestep,
    AddForce,
    ChangeElements,
    Deform,
    ElectronicStopping,
    ForceBias,
    Hold,
    Indenter,
    Langevin,
    Move,
    SwapAtoms,
    Switch,
    TwoTemperature,
    Wall,
)
from mdapy.simulation.monte_carlo import force_bias_monte_carlo
from mdapy.units import AMU_A2_PER_PS2_TO_EV, BOLTZMANN
from simulation.force_bias_cases import oscillator, springs

from calculators.gpu_stand_in import stand_in

ZHOU = EAM.zhou(["Cu", "Ni"])


def alloy(cells=3, seed=0):
    """Copper and nickel in a crystal near 400 K."""
    system = random_alloy(
        build_crystal("fcc", 3.6, repeat=(cells,) * 3),
        {"Cu": 0.5, "Ni": 0.5},
        seed=seed,
    )
    v = np.random.default_rng(seed).normal(scale=2.3, size=(len(system), 3))
    return system.with_columns(velocities=v - v.mean(axis=0))


def dynamics(system=None, potential=ZHOU, timestep=0.002, **options):
    system = alloy() if system is None else system
    return MolecularDynamics(system, potential, timestep=timestep, **options)


def moves(**options):
    return ForceBias(
        **({"every": 10, "moves": 5, "max_move": 0.1, "seed": 3} | options)
    )


def test_what_the_moves_change():
    """At the end of the tenth step the run is that of no moves but for the
    places, which the function makes of them; the velocities and the time stay."""
    bare, md = dynamics(), dynamics()
    bare.run(10, thermo=5)
    md.run(10, thermo=5, controls=[moves(temperature=500.0, name="mc")])
    a, b = bare.system, md.system
    np.testing.assert_array_equal(a["velocities"], b["velocities"])
    assert md.thermo["time"].equals(bare.thermo["time"])
    made = force_bias_monte_carlo(
        a, ZHOU, temperature=500.0, moves=5, max_move=0.1, seed=3
    )
    d = b.box.minimum_image(b["positions"] - made.system["positions"])
    assert np.abs(d).max() < 1e-10
    change = b.box.minimum_image(b["positions"] - a["positions"])
    assert 0.05 < np.abs(change).max() < 0.5
    last, before = md.thermo[-1], bare.thermo[-1]
    change = last["potential_energy"][0] - before["potential_energy"][0]
    assert last["mc_energy"][0] == pytest.approx(change, abs=1e-9)
    told = made.records["sampled_temperature"][-1]
    assert last["mc_sampled_temperature"][0] == pytest.approx(told, rel=1e-9)
    assert md.thermo["mc_sampled_temperature"].to_list()[:2] == [None, None]
    assert md.thermo["mc_energy"].to_list()[:2] == [0.0, 0.0]


@pytest.mark.parametrize("bath", [False, True])
def test_a_heat_bath_of_oscillators(bath):
    """Oscillators at rest that only the moves heat get the temperature of the
    moves and the part too much that is derived, the velocities too, which the
    moves never touch. In a Langevin bath as strong as it the excess is less."""
    temperature, constant, n = 300.0, 1.0, 1500
    kt = BOLTZMANN * temperature
    width = math.sqrt(kt / constant)
    system, calculator = springs(constant, np.full(n, 30.0))
    ratio = 1.5
    control = moves(
        every=12, max_move=ratio * width, temperature=temperature, name="mc"
    )
    others = [Langevin(np.ones(n, dtype=bool), temperature, damping=0.05, seed=4)]
    md = dynamics(system, calculator, timestep=0.003)
    md.run(
        12 * 400, controls=[control, *others] if bath else [control], thermo=36,
        save_every=36,
    )  # fmt: skip
    thermo, frames = md.thermo[20:], md.frames[20:]
    v = np.mean([(f["velocities"] ** 2).mean() for f in frames])
    v *= 30.0 * AMU_A2_PER_PS2_TO_EV / kt
    x = thermo["potential_energy"].mean() / (1.5 * n * kt)
    excess = oscillator(ratio) - 1
    if bath:
        assert 1.0 < v < 1 + 0.9 * excess
        assert v < x < 1 + excess
        return
    assert v == pytest.approx(1 + excess, abs=0.01)
    assert x == pytest.approx(1 + excess, abs=0.01)
    # the whole energy is what the moves brought
    gained = thermo["potential_energy"] + thermo["kinetic_energy"] - thermo["mc_energy"]
    assert gained.abs().max() < 0.02 * thermo["mc_energy"].mean()


def test_the_temperature_of_the_moves(monkeypatch):
    """That of the thermostat at the step, or its own between two values."""
    seen = []
    make = _integrator._Native.force_bias

    def kept(self, count, temperature, before=None):
        seen.append((count, temperature))
        return make(self, count, temperature, before)

    monkeypatch.setattr(_integrator._Native, "force_bias", kept)
    md = dynamics()
    md.run(20, ensemble="nvt", temperature=(400.0, 800.0), controls=[moves(every=5)])
    assert seen == [(5, pytest.approx(t)) for t in (500.0, 600.0, 700.0, 800.0)]
    seen.clear()
    own = moves(temperature=(300.0, 500.0))
    md.run(23, ensemble="nph", pressure=0.0, controls=[own])
    assert [t for _, t in seen] == pytest.approx([300 + 2000 / 23, 300 + 4000 / 23])


@pytest.mark.parametrize(
    "options, controls",
    [
        ({"ensemble": "npt", "temperature": 700.0, "pressure": 0.0}, []),
        (
            {"ensemble": "nvt", "temperature": 700.0, "thermostat": "langevin",
             "seed": 2, "keep_momentum": True},
            [Deform(xx=1e-3), SwapAtoms(every=7, swaps=9, seed=5, name="swaps")],
        ),
        ({"ensemble": "nve"}, [AdaptiveTimestep(0.02)]),
    ],
)  # fmt: skip
def test_threads_and_restarts(tmp_path, options, controls):
    """The same run for any number of threads, and from a restart file of its
    middle."""
    control = moves(every=7, temperature=700.0, name="mc", mask=np.arange(108) % 4 > 0)
    options = options | {"controls": [*controls, control]}
    whole = {}
    for threads in (1, 3):
        with num_threads(threads):
            whole[threads] = md = dynamics()
            md.run(60, thermo=20, **options)
    one, other = whole[1].system, whole[3].system
    np.testing.assert_array_equal(one["positions"], other["positions"])
    assert whole[1].thermo.equals(whole[3].thermo)
    path = tmp_path / "md.restart"
    frames = dynamics().iterate(
        60, thermo=20, save_every=20, restart=path, restart_every=40, **options
    )
    for _ in range(4):
        next(frames)
    again = MolecularDynamics.load(path, ZHOU)
    frames.close()
    assert again.step == 40
    again.resume()
    d = one.box.minimum_image(again.system["positions"] - one["positions"])
    assert np.abs(d).max() < 1e-9
    a, b = again.thermo[-1], whole[1].thermo[-1]
    for name in ("mc_energy", "mc_sampled_temperature"):
        assert a[name][0] == pytest.approx(b[name][0], abs=1e-6)


def test_seeds_go_on_over_runs():
    """Two runs with a seed draw what one draws; without a seed, others."""

    def of(parts, seed):
        md = dynamics()
        for steps in parts:
            control = moves(every=5, temperature=400.0, seed=seed)
            md.run(steps, controls=[control])
        return md.system["positions"]

    one = of([20], 3)
    assert np.abs(of([10, 10], 3) - one).max() < 1e-9
    assert np.abs(of([20], None) - one).max() > 1e-3
    assert np.abs(of([20], 4) - one).max() > 1e-3


def test_swaps_come_first():
    """The energies of both, made at one step, are all the change."""
    bare, md = dynamics(), dynamics()
    bare.run(5, thermo=5)
    swaps = SwapAtoms(every=5, swaps=40, temperature=900.0, seed=1, name="swaps")
    md.run(5, thermo=5, controls=[moves(every=5, temperature=900.0, name="mc"), swaps])
    a, b = bare.thermo[-1], md.thermo[-1]
    assert b["swaps_accepted"][0] > 0
    assert b["potential_energy"][0] - a["potential_energy"][0] == pytest.approx(
        b["swaps_energy"][0] + b["mc_energy"][0], abs=1e-8
    )


def test_after_changes_of_element():
    """Swaps, then changes of element, then the moves, at one step: the energies of
    the three are all the change. An atom moves as far as the mass it has now
    allows, and the lightest is among the elements that may appear: here copper
    that becomes aluminum."""
    crystal = build_crystal("fcc", 3.7, elements="Cu", repeat=(6, 6, 6))
    zhou = EAM.zhou(["Al", "Cu"])
    controls = [
        moves(every=1, moves=1, max_move=0.2, temperature=3e4, name="mc"),
        ChangeElements(every=1, changes=3000, temperature=3e4, seed=2, name="changes",
                       chemical_potentials={"Al": 0.0, "Cu": 0.0}),
        SwapAtoms(every=1, swaps=10, pairs=[("Al", "Cu")], temperature=3e4, name="swaps"),
    ]  # fmt: skip
    md = dynamics(crystal, zhou, timestep=1e-8)
    md.run(2, thermo=1, controls=controls[:2])
    md.run(1, thermo=1, controls=controls)
    records = md.thermo
    added = sum(records[-1][f"{name}_energy"][0] for name in ("mc", "changes", "swaps"))
    energy = records["potential_energy"]
    assert energy[-1] - energy[-2] == pytest.approx(added, abs=1e-8)
    a = dynamics(crystal, zhou, timestep=1e-8)
    a.run(1, controls=controls[:2])
    system = a.system
    d = np.abs(system.box.minimum_image(system["positions"] - crystal["positions"]))
    light = system["element"] == "Al"
    assert 200 < light.sum() < 664
    ratio = (26.98 / 63.55) ** 0.25
    assert 0.93 * 0.2 < d[light].max() < 0.2001
    assert 0.93 * 0.2 * ratio < d[~light].max() < 0.2001 * ratio


def test_atoms_that_other_controls_move():
    """Atoms held stay, those moved go at their velocity, and the moves of
    others are along the axes they are free along."""
    system = alloy()
    n = len(system)
    groups = np.arange(n) % 4
    controls = [
        Hold(groups == 0),
        Hold(groups == 1, directions="x"),
        Move(groups == 2, (1.0, 0.0, 0.0)),
        AddForce(groups == 3, (0.0, 0.0, 0.01)),
        Indenter("sphere", center=(5.4, 5.4, 20.0), radius=3.0),
        moves(every=5, temperature=900.0, name="mc"),
    ]
    with dynamics(system) as md:
        md.run(5, thermo=5, controls=controls)
        d = md.system["positions"] - system["positions"]
        d -= np.round(d / 10.8) * 10.8
        told = md.thermo["mc_sampled_temperature"][-1]
    assert np.abs(d[groups == 0]).max() < 1e-12
    assert np.abs(d[groups == 1, 0]).max() < 1e-12
    assert np.abs(d[groups == 1, 1]).max() > 0.05
    np.testing.assert_allclose(d[groups == 2], [[0.01, 0, 0]] * (n // 4), atol=1e-12)
    assert np.abs(d[groups == 3]).max() > 0.05
    assert 900 < told < 3000
    with pytest.raises(InvalidParameter, match="needs atoms that move"):
        dynamics(system).run(
            5, controls=[Hold(groups == 0), moves(temperature=9.0, mask=groups == 0)]
        )


def test_the_log_names_the_moves():
    stream = io.StringIO()
    dynamics(log=stream).run(
        2, ensemble="nvt", temperature=(300, 400), controls=[moves(seed=None)]
    )
    assert (
        "ForceBias(every atom, every=10, moves=5, max_move=0.1, temperature=None, "
        "seed=None, name=None)" in stream.getvalue()
    )
    shown = repr(moves(temperature=(300, 400), mask=np.arange(5) > 1))
    assert "3 atoms" in shown and "300.0 to 400.0 K" in shown


@pytest.mark.parametrize(
    "options, message",
    [
        ({"every": 0}, "every must be a positive integer"),
        ({"moves": 1.5}, "moves must be a positive integer"),
        ({"max_move": 0.0}, "max_move must be positive"),
        ({"max_move": math.nan}, "max_move must be positive"),
        ({"max_move": True}, "max_move must be positive"),
        ({"temperature": -1.0}, "temperature must be positive"),
        ({"seed": 0}, "seed must be a positive integer"),
        ({"mask": [1, 0]}, "bool mask"),
        ({"name": "a b"}, "name must be a word"),
    ],
)
def test_invalid_options(options, message):
    with pytest.raises(InvalidParameter, match=message):
        moves(**options)


def test_refusals():
    system = alloy()
    n = len(system)
    control = moves(temperature=300.0, name="mc")
    some = np.arange(n) < 4
    grid = np.array([1.0, 1e4])
    stopping = ElectronicStopping({"Cu": (grid, grid), "Ni": (grid, grid)})
    electrons = TwoTemperature((1, 1, 1), 1e5, 100.0, 1e17, temperature=300.0)
    md = dynamics(system)

    def refused(message, controls, md=md, **options):
        with pytest.raises(InvalidParameter, match=message):
            md.run(1, controls=controls, **({"ensemble": "nve"} | options))

    refused("one ForceBias", [control, control])
    refused("two controls are named", [Move(some, (0, 0, 0), name="mc"), control])
    refused("one value for each", [moves(temperature=1.0, mask=np.ones(3, dtype=bool))])
    refused("force_bias_monte_carlo", [stopping, control])
    for other in (Switch(None), electrons, Wall("z")):
        refused("is not supported", [other, control])
    refused("ForceBias needs a temperature with nve", [moves()])
    refused("temperature with nph", [moves()], ensemble="nph", pressure=0.0)
    refused("which nphug does not hold", [control], ensemble="nphug", pressure=1.0)
    refused("no controls", [control], dynamics(system, beads=2))
    replicas = ParallelTempering(system, ZHOU, [300.0, 400.0])
    with pytest.raises(InvalidParameter, match="takes SwapAtoms and Indenter"):
        replicas.run(2, exchange_every=1, controls=[moves()])
    md.run(1)  # the refused runs left nothing behind
    change = system.box.minimum_image(md.system["positions"] - system["positions"])
    assert np.abs(change).max() < 0.05


def test_refused_with_magnetic_moments():
    system = alloy()
    system = system.with_columns(magmoms=np.tile([0.0, 0.0, 2.0], (len(system), 1)))
    model = Overlay([ZHOU, SpinHamiltonian((0.01, 0.5, 2.5), 4.0)])
    with pytest.raises(InvalidParameter, match="magnetic moments is not supported"):
        dynamics(system, model).run(1, controls=[moves(temperature=300.0)])


def test_refused_in_lammps():
    """The message says how atoms move so there."""
    pytest.importorskip("lammps")
    lj = LAMMPS("pair_style lj/cut 5.0\npair_coeff * * 0.1 2.3", ["Cu", "Ni"])
    with dynamics(potential=lj) as md:
        with pytest.raises(InvalidParameter, match="tfmc"):
            md.run(1, controls=[moves(temperature=300.0)])


def test_groups_on_the_gpu(monkeypatch):
    """The GPU has bits for 31 groups, the atoms of a ForceBias among them."""
    monkeypatch.setattr(_gpu, "cuda", stand_in)
    system = alloy()
    n = len(system)
    baths = [Langevin(np.arange(n) == k, 300.0, seed=k + 1) for k in range(31)]
    potential = EAM.zhou(["Cu", "Ni"], device="cuda")
    some = moves(every=1, temperature=300.0, mask=np.arange(n) > 50)
    with pytest.raises(InvalidParameter, match="at most 31 groups"):
        dynamics(system, potential).run(1, controls=[*baths, some])
    places = []
    for p in (potential, ZHOU):
        md = dynamics(system, p)
        md.run(1, controls=[*baths[:30], some])
        places.append(md.system["positions"])
    np.testing.assert_allclose(places[0], places[1], atol=1e-11)
