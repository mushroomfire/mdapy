# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Atoms that arrive at a surface during a run and leave it: the energy and
the momentum they bring, at thermal energies and at 60 eV, the distributions
they are drawn from, atoms alone in closed form, the same run as sessions one
after another and as LAMMPS with atoms given to it, and restarts while atoms
fly, after others left."""

import numpy as np
import polars as pl
import pytest

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM, NEP, LennardJones
from mdapy.elements import atomic_masses
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.simulation import MolecularDynamics, _controls, _integrator
from mdapy.simulation.controls import (
    AdaptiveTimestep,
    AddForce,
    Deform,
    Deposit,
    ElectronicStopping,
    ForceBias,
    Hold,
    Langevin,
    Move,
    SwapAtoms,
    Switch,
    TwoTemperature,
    Wall,
)

A = 3.615
MVV2E = _integrator._MVV2E
ZHOU = EAM.zhou(["Al", "Cu", "Zr"])


def slab(cells=6, layers=3, height=24.0, element="Cu"):
    """A crystal at 300 K with its (001) surface, under vacuum up to height."""
    s = build_crystal("fcc", A, elements=element, repeat=(cells, cells, layers))
    matrix = s.box.matrix.copy()
    matrix[2, 2] = height
    sigma = np.sqrt(8.617e-5 * 300.0 / (atomic_masses([element])[0] * MVV2E))
    v = np.random.default_rng(1).normal(size=(len(s), 3)) * sigma
    return s.with_box(mdapy.Box(matrix, pbc=(True, True, False))).with_columns(
        velocities=v - v.mean(axis=0)
    )


def layers_of(system):
    """The bottom layer, held, and the two above it, in a bath."""
    z = system["positions"][:, 2]
    return z < 1.0, (z > 1.0) & (z < 4.5)


def shooting(system, away, speed=30.0):
    """The system after an atom at the height away that flies up at a speed in
    Å/ps: once it left, no atom is at the place of its row."""
    return mdapy.System(
        np.vstack([[[2.0, 3.0, away]], system["positions"]]),
        system.box,
        elements=["Al", *system["element"]],
    ).with_columns(velocities=np.vstack([[[1.0, 0.0, speed]], system["velocities"]]))


def gap(a, b):
    """The largest distance between the atoms of two systems, and between
    their velocities."""
    d = a["positions"] - b["positions"]
    f = d @ np.linalg.inv(a.box.matrix)
    f[:, :2] -= np.round(f[:, :2])
    dx = np.abs(f @ a.box.matrix).max()
    return dx, np.abs(a["velocities"] - b["velocities"]).max()


def dynamics(system, potential=ZHOU, timestep=0.002, **options):
    return MolecularDynamics(system, potential, timestep=timestep, **options)


# -- restarts ------------------------------------------------------------------


def growing(system):
    """Atoms that arrive on a held and a bathed layer, one that leaves before
    the second arrival; atoms added to and moved too, by masks of the atoms at
    the start."""
    held, bathed = layers_of(system)
    push = np.zeros(len(system), dtype=bool)
    push[40:45] = True
    return [
        Hold(held),
        Langevin(bathed, 300.0, damping=0.05, seed=5, name="bath"),
        AddForce(push, (0.01, 0.0, 0.0)),
        Deposit({"Al": 0.5, "Zr": 0.5}, every=25, energy=[20.0, 30.0], atoms=2,
                angle=[0.0, 30.0], seed=7, name="film"),
    ]  # fmt: skip


def energetic(system):
    """Atoms of 60 eV, the time step set by the fastest, some slowed by the
    electrons, and two groups of moved atoms."""
    held, bathed = layers_of(system)
    slowed = np.arange(len(system)) % 3 > 0
    return [
        Hold(held),
        Langevin(bathed, 300.0, damping=0.05, seed=5),
        ElectronicStopping(STOPPING, min_energy=1.0, mask=slowed),
        AdaptiveTimestep(0.05, max_timestep=0.002),
        Deposit({"Al": 0.5, "Cu": 0.5}, every=50, energy=60.0, seed=9, name="film"),
    ]


def same(a, b, tolerance=1e-9):
    assert a.table.columns == b.table.columns
    assert a["element"].tolist() == b["element"].tolist()
    np.testing.assert_array_equal(a["id"], b["id"])
    dx, dv = gap(a, b)
    assert dx < tolerance and dv < 10 * tolerance


def tables_equal(a, b, tolerance=1e-8):
    assert a.columns == b.columns
    for name in a.columns:
        x, y = (np.stack(t[name].to_numpy()) for t in (a, b))
        np.testing.assert_allclose(y, x, rtol=tolerance, atol=tolerance, err_msg=name)


def restarted(tmp_path, of, stop, potential):
    """A run whole and one stopped at a step and resumed from its restart, the
    same, and the run after both; the system, the records and the atoms that
    left of the whole one."""
    system = shooting(slab(), 23.0)
    options = {"thermo": 5, "controls": of(system)}
    steps = 250 if of is energetic else 100
    with dynamics(system, potential) as md:
        md.run(steps, **options)
        whole, thermo, gone = md.system, md.thermo, md.departed
    path = tmp_path / "md.restart"
    with dynamics(system, potential) as md:
        frames = md.iterate(
            steps, save_every=5, restart=path, restart_every=stop, **options
        )
        for frame in frames:
            if frame.info["timestep"] > stop:
                break
        frames.close()
    again = MolecularDynamics.load(path, potential)
    assert again.step == stop and len(again.departed) == (stop > 25)
    again.resume()
    same(again.system, whole)
    assert gone["id"].to_list() == [1]
    assert again.departed.drop("positions", "velocities").equals(
        gone.drop("positions", "velocities")
    )
    tables_equal(thermo, again.thermo)
    # a restart of the restart, and a run after it with masks of the atoms now
    again.save(path)
    third = MolecularDynamics.load(path, potential)
    for md in (again, third):
        md.run(30, controls=of(md.system))
    same(third.system, again.system)
    arrived = 5 + 1 if of is energetic else 8 + 4
    assert third.system["id"].max() == len(system) + arrived
    return whole, thermo, gone, third.system


def settling(system):
    """Between the arrivals force-bias Monte Carlo moves the atoms above the
    bathed ones and those that arrived, all but one atom of the surface."""
    held, bathed = layers_of(system)
    mask = ~(held | bathed)
    mask[-1] = False
    return [
        *growing(system),
        ForceBias(every=25, moves=3, max_move=0.1, temperature=400.0, mask=mask,
                  seed=4, name="mc"),
    ]  # fmt: skip


CASES = [(growing, 25), (growing, 60), (growing, 75), (energetic, 150),
         (settling, 50), (settling, 60)]  # fmt: skip


@pytest.mark.parametrize("of, stop", CASES)
def test_a_restart_while_atoms_fly(tmp_path, of, stop):
    """Stopped at an arrival and between two, after an atom left: the rows of
    the atoms are then not their places in the system."""
    restarted(tmp_path, of, stop, ZHOU)


def as_on_the_processor(tmp_path, of, stop, potential, tolerance=1e-7):
    """The same with a potential on the GPU in double precision, and the
    results of the processor."""
    folders = [tmp_path / "cpu", tmp_path / "gpu"]
    for folder in folders:
        folder.mkdir()
    one, two = (
        restarted(folder, of, stop, p) for folder, p in zip(folders, (ZHOU, potential))
    )
    same(one[0], two[0], tolerance)
    tables_equal(one[1], two[1], 100 * tolerance)
    assert (
        one[2]
        .drop("positions", "velocities")
        .equals(two[2].drop("positions", "velocities"))
    )
    for name in ("positions", "velocities"):
        np.testing.assert_allclose(
            np.stack(two[2][name].to_numpy()), np.stack(one[2][name].to_numpy()),
            rtol=0, atol=tolerance,
        )  # fmt: skip
    same(one[3], two[3], tolerance)


@pytest.mark.parametrize("of, stop", CASES)
def test_the_steps_on_the_gpu(tmp_path, monkeypatch, of, stop):
    """With a stand-in for the device, which computes on the processor."""
    from mdapy.calculators import _gpu

    from calculators.gpu_stand_in import stand_in

    monkeypatch.setattr(_gpu, "cuda", stand_in)
    gpu = EAM.zhou(["Al", "Cu", "Zr"], device="cuda")
    as_on_the_processor(tmp_path, of, stop, gpu)


def test_the_masks_of_a_run_for_the_atoms_now():
    """What a restart sets up of the controls: of the rows 2, 5, 6 and 9 at
    the start, 5 left, and 10 and 12 arrived."""
    mask = np.array([True, True, False, True])
    before, now = np.array([2, 5, 6, 9]), np.array([2, 6, 9, 10, 12])
    wall = Wall("z")
    given = (Hold(mask), wall, ElectronicStopping(STOPPING, mask=mask),
             SwapAtoms(every=1, swaps=1, mask=mask), SwapAtoms(every=1, swaps=1),
             ForceBias(every=1, moves=1, max_move=0.1, mask=mask))  # fmt: skip
    hold, same_wall, stopping, swaps, every, moves = _controls.of_atoms(
        given, before, now
    )
    assert hold.mask.tolist() == [True, False, True, False, False]
    assert same_wall is wall and every.mask is None
    for control in (stopping, swaps, moves):
        assert control.mask.tolist() == [True, False, True, True, True]
    assert given[0].mask.tolist() == mask.tolist()


def test_runs_in_parts(tmp_path):
    """One seed over two runs is one run, a restart between them or not: the
    noise and the arrivals go on after an atom left."""
    system = shooting(slab(), 23.0)
    held, bathed = layers_of(system)

    def controls(md):
        # the masks of the atoms there are, told by their ids
        ids = md.system["id"] if "id" in md.system.table.columns else None
        n = len(system)

        def now(mask):
            return mask if ids is None else (ids <= n) & mask[np.minimum(ids, n) - 1]

        return [
            Hold(now(held)),
            Langevin(now(bathed), 300.0, damping=0.05, seed=5),
            Deposit("Cu", every=20, energy=20.0, seed=3),
        ]

    out = []
    path = tmp_path / "between.restart"
    for parts, saved in (((80,), False), ((40, 40), False), ((40, 40), True)):
        md = dynamics(system)
        for k, steps in enumerate(parts):
            if saved and k:
                md.save(path)
                md = MolecularDynamics.load(path, ZHOU)
            md.run(steps, controls=controls(md))
        out.append(md.system)
    assert len(out[0]) == len(system) - 1 + 4
    same(out[1], out[0])
    same(out[2], out[0])


def test_the_noise_stays_with_the_atoms():
    """An atom beyond the cutoff of the others that leaves changes nothing for
    them: the noise of the bath, the masks and the arrivals are those of the
    run in which it stays."""
    soft = LennardJones({"Cu": (0.4, 2.34), "Al": (0.4, 2.34)}, 4.0)
    out = []
    for speed in (30.0, 3.0):
        system = shooting(slab(height=32.0), 31.0, speed)
        held, bathed = layers_of(system)
        push = np.arange(len(system)) % 5 == 0
        push[0] = False
        controls = [
            Hold(held),
            Langevin(bathed, 300.0, damping=0.05, seed=5),
            AddForce(push, (0.0, 0.05, 0.0)),
            Deposit("Cu", every=30, energy=60.0, seed=3, position=31.4),
        ]
        with dynamics(system, soft, timestep=0.001) as md:
            md.run(120, controls=controls)
            out.append((md.system, md.departed.height))
    (left, one), (stayed, none) = out
    assert (one, none) == (1, 0)
    same(left, mdapy.System(table=stayed.table[1:], box=stayed.box))


# -- energy and momentum ---------------------------------------------------------

STOPPING = {
    e: (np.geomspace(1.0, 1000.0, 40), 0.15 * np.sqrt(np.geomspace(1.0, 1000.0, 40)))
    for e in ("Al", "Cu")
}


def drift(energy, timestep, scale, potential=ZHOU, **options):
    """How far the energy strays from what arrived and was lost, over 600
    steps with four arrivals, scale times as many of a shorter step."""
    controls = [
        Deposit({"Al": 0.5, "Cu": 0.5}, every=150 * scale, energy=energy, seed=2,
                angle=20.0, name="film")
    ]  # fmt: skip
    if "max_distance" in options:
        controls.append(AdaptiveTimestep(options["max_distance"]))
    if options.get("stopping"):
        controls.append(ElectronicStopping(STOPPING, min_energy=1.0))
    with dynamics(slab(layers=4, height=30.0), potential, timestep=timestep) as md:
        md.run(600 * scale, thermo=30 * scale, controls=controls)
        thermo = md.thermo
    # single precision sums the same energy differently for another order of atoms
    rounding = 1e-5 if potential.precision == "mixed" else 1e-9
    np.testing.assert_allclose(thermo["film_energy"][-1], 4 * energy, atol=rounding)
    e = thermo["total_energy"] - thermo["film_energy"]
    if options.get("stopping"):
        assert thermo["electronic_loss"][-1] > 5.0
        e = e + thermo["electronic_loss"]
    return np.abs(e - e[0]).max()


@pytest.mark.parametrize(
    "energy, timestep, options, order, most",
    [
        (0.2, 0.004, {}, 2, 0.1),
        (60.0, 0.001, {}, 2, 0.15),
        (60.0, 0.002, {"max_distance": 0.04}, 2, 0.01),
        # the loss takes the velocities half a step on, as LAMMPS does: one
        # order less
        (60.0, 0.002, {"max_distance": 0.04, "stopping": True}, 1, 0.1),
    ],
)
def test_the_energy_is_that_of_the_arrivals(energy, timestep, options, order, most):
    """In nve the energy changes by what the atoms bring, of a few hundred eV
    for 60 eV each, but for an error that falls as the step or its square."""
    coarse = drift(energy, timestep, 1, **options)
    options = dict(options)
    if "max_distance" in options:
        options["max_distance"] /= 2
    fine = drift(energy, timestep / 2, 2, **options)
    assert coarse < most
    assert 0.7 * 2**order < coarse / fine < 1.5 * 2**order


def test_the_momentum_is_that_of_the_arrivals():
    """Atoms that arrive and one that leaves bring and take their momenta."""
    system = shooting(slab(), 23.0)
    with dynamics(system) as md:
        md.run(120, controls=[Deposit("Al", every=30, energy=25.0, angle=40.0,
                                      azimuth=30.0, seed=4)])  # fmt: skip
        after, gone = md.system, md.departed
    mass = atomic_masses(["Al"])[0]
    speed = np.sqrt(2.0 * 25.0 / (mass * MVV2E))
    a, b = np.radians([40.0, 30.0])
    each = (
        mass
        * speed
        * np.array([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), -np.cos(a)])
    )

    def momentum(s):
        return atomic_masses(s["element"].tolist()) @ s["velocities"]

    assert gone.height == 1 and len(after) == len(system) + 4 - 1
    taken = mass * gone["velocities"].to_numpy()[0]
    np.testing.assert_allclose(
        momentum(after), momentum(system) + 4 * each - taken, atol=1e-8
    )


def test_the_stopping_counts_each_step_once():
    """The forces computed again when atoms arrive add no loss of their own:
    an atom that flies alone loses its kinetic energy to the electrons, with
    arrivals every other step as with one at the start."""
    box = mdapy.Box([30.0, 30.0, 40.0], pbc=(True, True, False))
    argon = LennardJones({"Ar": (0.0, 3.0)}, 2.0)
    system = mdapy.System(np.array([[5.0, 5.0, 5.0]]), box, elements="Ar")
    system = system.with_columns(velocities=np.array([[150.0, 0.0, 0.0]]))
    energies = np.geomspace(1.0, 1000.0, 40)
    stopping = ElectronicStopping(
        {"Ar": (energies, 0.3 * np.sqrt(energies))}, min_energy=1.0, min_neighbors=0
    )
    out = []
    for every in (40, 2):
        slow = Deposit("Ar", every=every, energy=1e-6, seed=1, position=30.0,
                       name="film")  # fmt: skip
        with MolecularDynamics(system, argon, timestep=0.0002) as md:
            md.run(40, controls=[stopping, slow])
            out.append((md.system["velocities"][0], md.thermo))
    (v, alone), (w, among) = out
    np.testing.assert_allclose(w, v, rtol=1e-4)
    loss = among["electronic_loss"][-1]
    assert loss > 2.0
    np.testing.assert_allclose(loss, alone["electronic_loss"][-1], rtol=1e-3)
    kept = among["total_energy"] - among["film_energy"]
    # the loss counts the last half step too, which the next step would take
    np.testing.assert_allclose(kept[0] - kept[-1], loss, rtol=1.5 / 80)


# -- what is drawn -----------------------------------------------------------------


def still(side=200.0, height=50.0, tilt=0.0):
    """One argon atom at the bottom of a large box, and argon and krypton that
    do not interact."""
    matrix = [[side, 0.0, 0.0], [tilt, 0.8 * side, 0.0], [0.0, 0.0, height]]
    box = mdapy.Box(matrix, pbc=(True, True, False))
    system = mdapy.System(np.array([[1.0, 1.0, 1.0]]), box, elements="Ar")
    return system, LennardJones({"Ar": (0.0, 3.0), "Kr": (0.0, 3.0)}, 0.5)


def least(x, box):
    """The smallest distance between atoms, by all pairs."""
    f = (x[:, None] - x[None]) @ np.linalg.inv(box.matrix)
    f[..., :2] -= np.round(f[..., :2])
    d = np.linalg.norm(f @ box.matrix, axis=-1)
    return d[np.triu_indices(len(x), 1)].min()


def test_the_atoms_are_drawn_from_their_distributions():
    """The places uniform over the plane, a tilted box too; the energies,
    angles and elements as often as given, independent of each other; and no
    two atoms closer than the cutoff. Kolmogorov-Smirnov distances below
    those of one sample in 1000, chi squared too."""
    system, gas = still(tilt=60.0)
    rng = np.random.default_rng(0)
    energies, angles = rng.exponential(5.0, 50), np.degrees(np.arcsin(rng.random(40)))
    deposit = Deposit({"Ar": 3, "Kr": 1}, every=10, atoms=2000, energy=energies,
                      angle=angles, seed=11, position=40.0)  # fmt: skip
    dt = 1e-6
    with MolecularDynamics(system, gas, timestep=dt) as md:
        md.run(1, controls=[deposit])
        after = md.system
    x, v = after["positions"][1:], after["velocities"][1:]
    elements = after["element"][1:]
    start = x - dt * v
    np.testing.assert_allclose(start[:, 2], 40.0, atol=1e-9)
    assert least(after["positions"], after.box) > 0.5
    n = len(x)

    def uniform(u):
        u = np.sort(u)
        k = np.arange(1, len(u) + 1)
        d = max((k / len(u) - u).max(), (u - (k - 1) / len(u)).max())
        return d * np.sqrt(len(u)) < 1.95

    f = system.box.to_fractional(start) % 1.0
    assert uniform(f[:, 0]) and uniform(f[:, 1])
    assert uniform(np.arctan2(v[:, 1], v[:, 0]) / (2 * np.pi) % 1.0)
    masses = atomic_masses(elements.tolist())
    energy = 0.5 * MVV2E * masses * (v**2).sum(axis=1)
    angle = np.degrees(np.arccos(-v[:, 2] / np.linalg.norm(v, axis=1)))
    which = np.abs(energy[:, None] - energies).argmin(axis=1)
    np.testing.assert_allclose(energy, energies[which], rtol=1e-8)
    turned = np.abs(angle[:, None] - angles).argmin(axis=1)
    np.testing.assert_allclose(angle, angles[turned], atol=1e-5)
    for drawn, kinds, limit in ((which, 50, 85.4), (turned, 40, 72.1)):
        counts = np.bincount(drawn, minlength=kinds)
        assert ((counts - n / kinds) ** 2).sum() / (n / kinds) < limit
    share = (elements == "Kr").mean()
    assert abs(share - 0.25) < 3.3 * np.sqrt(0.25 * 0.75 / n)
    for a, b in ((energies[which], angles[turned]), (energies[which], elements == "Kr"),
                 (f[:, 0], f[:, 1])):  # fmt: skip
        assert abs(np.corrcoef(a, b)[0, 1]) < 3.3 / np.sqrt(n)


def test_a_place_too_close_is_drawn_again():
    """Atoms are farther than the cutoff from those there, across the sides of
    the box too, and the run stops when the plane has no room."""
    system, _ = still(side=20.0)
    gas = LennardJones({"Ar": (0.0, 3.0)}, 6.0)
    beside = mdapy.System(np.array([[1.0, 1.0, 39.0]]), system.box, elements="Ar")
    rng = np.random.default_rng(3)
    for seed in rng.integers(1, 10**6, 20):
        with MolecularDynamics(beside, gas, timestep=1e-6) as md:
            md.run(1, controls=[Deposit("Ar", every=1, energy=1.0, atoms=2,
                                        seed=int(seed), position=40.0)])  # fmt: skip
            after = md.system
        assert least(after["positions"], after.box) > 6.0 - 1e-3
    with MolecularDynamics(beside, gas, timestep=1e-6) as md:
        with pytest.raises(CalculationFailed, match="the film may have grown"):
            md.run(1, controls=[Deposit("Ar", every=1, energy=1.0, atoms=9)])


# -- atoms alone -------------------------------------------------------------------


@pytest.mark.parametrize("swapped", [False, True])
def test_an_atom_in_closed_form(swapped):
    """An atom flies straight from the plane, back from a hard wall, and is
    taken out at the first event after it crosses the plane; its energy goes
    with it. In a box turned about z and of either hand too."""
    system, gas = still(side=30.0)
    turn = np.radians(25.0)
    r = np.array([[np.cos(turn), np.sin(turn), 0], [-np.sin(turn), np.cos(turn), 0],
                  [0, 0, 1.0]])  # fmt: skip
    matrix = system.box.matrix @ r
    if swapped:
        matrix = matrix[[1, 0, 2]]
    system = system.with_box(mdapy.Box(matrix, pbc=(True, True, False)))
    dt, energy = 0.001, 8.0
    speed = np.sqrt(2 * energy / (atomic_masses(["Ar"])[0] * MVV2E))
    a, b = np.radians([35.0, 70.0])
    v = speed * np.array([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), -np.cos(a)])
    deposit = Deposit("Ar", every=100, energy=energy, angle=35.0, azimuth=70.0,
                      position=20.0, seed=5, name="gas")  # fmt: skip
    with MolecularDynamics(system, gas, timestep=dt) as md:
        frames = list(
            md.iterate(
                1000,
                save_every=50,
                thermo=50,
                controls=[Wall("z", side="low", position=2.0), deposit],
            )
        )
        thermo, gone = md.thermo, md.departed
    np.testing.assert_allclose(frames[1]["velocities"][1], v, rtol=1e-12)
    first = frames[1]["positions"][1] - 50 * dt * v
    np.testing.assert_allclose(first[2], 20.0, atol=1e-9)
    back = 2 * 18.0 / (speed * np.cos(a)) / dt  # steps until the plane again
    leaves = int(np.ceil(back / 100) * 100)
    assert 200 < leaves < 1000
    assert gone["id"][0] == 2 and gone["step"][0] == leaves
    up = v * [1, 1, -1]
    np.testing.assert_allclose(gone["velocities"].to_numpy()[0], up, rtol=1e-12)
    there = first + v * [1, 1, 0] * leaves * dt
    there[2] = 4.0 - 20.0 + speed * np.cos(a) * leaves * dt
    difference = system.box.to_fractional(gone["positions"].to_numpy()[0] - there)
    np.testing.assert_allclose(difference - np.round(difference * [1, 1, 0]), 0,
                               atol=1e-9)  # fmt: skip
    # each atom leaves as many steps after it came; the last event takes out
    # the one due at the end of the run
    left = [
        max(0, (step - leaves - (step < 1000)) // 100 + 1) for step in thermo["step"]
    ]
    assert thermo["gas_left"].to_list() == left
    arrived = [(step + 99) // 100 for step in thermo["step"]]
    assert thermo["gas_arrived"].to_list() == arrived
    atoms = 1 + np.array(arrived) - np.array(left)
    assert thermo["atoms"].to_list() == atoms.tolist()
    np.testing.assert_allclose(thermo["gas_energy"], energy * (atoms - 1), atol=1e-9)
    np.testing.assert_allclose(
        thermo["total_energy"] - thermo["gas_energy"], 0.0, atol=1e-9
    )
    assert thermo.schema["atoms"] == pl.Int64 == thermo.schema["gas_left"]


# -- against sessions one after another, and LAMMPS ----------------------------------


@pytest.mark.parametrize("engine", ["mdapy", "lammps"])
def test_as_sessions_with_the_atoms_added(tmp_path, monkeypatch, engine):
    """The same run as one session for each arrival, each given the atoms of
    the last and the new one, in MDAPY and in LAMMPS with the same potential."""
    potential = ZHOU
    if engine == "lammps":
        pytest.importorskip("lammps")
        from mdapy.calculators import LAMMPS

        for name, value in (("_KB", 8.617343e-5), ("_MVV2E", 1.0364269e-4),
                            ("_FTM2V", 1.0 / 1.0364269e-4)):  # fmt: skip
            monkeypatch.setattr(_integrator, name, value)
        path = tmp_path / "AlCuZr.eam.alloy"
        ZHOU.write(path)
        names = ["Al", "Cu", "Zr"]
        ZHOU_FILE = EAM(path)
        potential = LAMMPS(
            f"pair_style eam/alloy\npair_coeff * * {path} {' '.join(names)}", names
        )
    else:
        ZHOU_FILE = ZHOU
    system, dt, every = slab(), 0.001, 60
    deposit = Deposit({"Al": 1, "Zr": 1}, every=every, energy=60.0, seed=6)
    with dynamics(system, ZHOU_FILE, timestep=dt) as md:
        frames = list(md.iterate(3 * every, save_every=1, controls=[deposit]))
    now = system
    for k in range(3):
        # where the atom started: it flew a step beyond the forces of the film
        after = frames[k * every + 1]
        x, v = after["positions"][-1], after["velocities"][-1]
        now = mdapy.System(
            np.vstack([now["positions"], x - dt * v]), system.box,
            elements=[*now["element"], after["element"][-1]],
        ).with_columns(velocities=np.vstack([now["velocities"], v]))  # fmt: skip
        with dynamics(now, potential, timestep=dt) as md:
            md.run(every)
            now = md.system
        dx, dv = gap(now, frames[(k + 1) * every])
        assert dx < 1e-6 and dv < 1e-4
    assert np.abs(now["velocities"]).max() > 20.0


# -- with swaps --------------------------------------------------------------------


def test_swaps_in_a_film_that_grows(tmp_path):
    """Swaps of neighbors that wait until the film has two elements: the energy
    is that of the arrivals and of the swaps, held atoms stay out, and a
    restart goes on."""
    system = shooting(slab(height=22.0), 21.5)  # one leaves
    system = system.with_columns(element=["Cu"] * len(system))
    held, _ = layers_of(system)
    controls = [
        Hold(held),
        Deposit({"Al": 1, "Zr": 1}, every=20, energy=30.0, seed=8, name="film"),
        SwapAtoms(every=10, swaps=3000, temperature=2000.0, max_distance=3.4, seed=2,
                  mask=~held, name="swap"),
    ]  # fmt: skip
    path = tmp_path / "md.restart"
    with dynamics(system, timestep=0.001) as md:
        md.run(200, thermo=10, controls=controls)
        thermo, whole = md.thermo, md.system
    assert thermo["swap_accepted"][0] == 0 and thermo["swap_accepted"][-1] > 0
    kept = thermo["total_energy"] - thermo["film_energy"] - thermo["swap_energy"]
    assert np.abs(kept - kept[0]).max() < 0.1
    assert (whole["element"][: len(system) - 1][held[1:]] == "Cu").all()
    assert (whole["element"] == "Cu").sum() == len(system) - 1
    with dynamics(system, timestep=0.001) as md:
        for frame in md.iterate(200, save_every=10, thermo=10, controls=controls,
                                restart=path, restart_every=110):  # fmt: skip
            if frame.info["timestep"] == 120:
                break
    again = MolecularDynamics.load(path, ZHOU)
    again.resume()
    same(again.system, whole)
    # only the film may swap: none until two atoms of it are neighbors
    film = [controls[0], Deposit({"Al": 1, "Zr": 1}, every=20, energy=30.0, seed=3),
            SwapAtoms(every=1, swaps=5, temperature=900.0, max_distance=3.0,
                      pairs=[("Al", "Zr")], mask=np.zeros(len(system), dtype=bool),
                      seed=2, name="swap")]  # fmt: skip
    with dynamics(system, timestep=0.001) as md:
        md.run(100, controls=film)
        assert md.thermo["swap_attempted"][-1] == 0
        assert {"Al", "Zr"} <= set(md.system["element"])


# -- what it takes and refuses -------------------------------------------------------


def test_columns_and_names(tmp_path):
    """A named system goes on with its ids; masses and movable directions of
    the arrivals; the log; the thermo of runs without a Deposit."""
    system = slab(3, height=22.0)
    n = len(system)
    movable = np.ones((n, 3), dtype=bool)
    movable[:9] = False
    system = system.with_columns(
        id=np.arange(n) + 101, movable=movable,
        mass=np.full(n, 64.0),
    )  # fmt: skip
    log = tmp_path / "md.log"
    deposit = Deposit({"Al": 1, "Cu": 3}, every=20, energy=[30.0, 40.0], name="film",
                      seed=2)  # fmt: skip
    with dynamics(system, timestep=0.001, log=log) as md:
        md.run(5)
        assert md.thermo.columns[-1] == "stress" and md.departed.height == 0
        waiting = md.iterate(5, save_every=5, controls=[Hold(np.zeros(n, bool))])
        md.run(40, controls=deposit)
        after = md.system
        assert md.thermo["atoms"].to_list() == [None, None, n + 2]
        assert md.thermo["temperature"][-1] > 0 and len(md.system) == n + 2
        with pytest.raises(InvalidParameter, match="not one for each"):
            next(waiting)
        md.velocities(300, seed=1)  # of the atoms there are now
        np.testing.assert_array_equal(md.system["velocities"][:9], 0.0)
        md.run(5)
    assert after["id"].tolist() == list(range(101, 101 + n + 2))
    assert after["movable"][n:].all() and not after["movable"][:9].any()
    np.testing.assert_allclose(
        after["mass"][n:], atomic_masses(after["element"][n:].tolist())
    )
    text = log.read_text()
    assert "every=20, energy=2 samples of mean 35, atoms=1, angle=0.0" in text
    assert "Deposit({'Al': 0.25, 'Cu': 0.75}, every" in text
    assert repr(Deposit("Cu", every=1, energy=2.0)).startswith("Deposit('Cu', every=1")


def test_a_session_goes_on_after_an_atom_left():
    """Its movable directions, a control and new velocities are of the atoms
    there are."""
    system = shooting(slab(), 23.0)
    movable = np.ones((len(system), 3), dtype=bool)
    movable[layers_of(system)[0]] = False
    with dynamics(system.with_columns(movable=movable)) as md:
        md.run(40, controls=[Deposit("Al", every=20, energy=20.0, atoms=1, seed=1)])
        assert md.departed.height == 1
        now = md.system
        still = ~now["movable"][:, 0]
        assert still.sum() == 72 and layers_of(now)[0][still].all()
        md.velocities(100, seed=3)
        np.testing.assert_array_equal(md.system["velocities"][still], 0.0)
        assert np.abs(md.system["velocities"][~still]).min() > 0.0
        moved = np.zeros(len(now), dtype=bool)
        moved[-1] = True
        md.run(10, controls=[Move(moved, (0.0, 0.0, 3.0), name="last"),
                             Langevin(~moved, 100.0, seed=1),
                             ElectronicStopping(STOPPING, mask=moved)])  # fmt: skip
        s = md.system
        np.testing.assert_allclose(s["velocities"][-1], [0, 0, 3.0])
        assert s["positions"][-1, 2] != now["positions"][-1, 2]
        np.testing.assert_array_equal(s["positions"][still], now["positions"][still])
        free = 3 * (len(now) - 72 - 1)
        m = atomic_masses(s["element"].tolist())[:-1]
        twice = MVV2E * (m[:, None] * s["velocities"][:-1] ** 2).sum()
        np.testing.assert_allclose(
            md.thermo["temperature"][-1], twice / (free * _integrator._KB), rtol=1e-9
        )


def test_the_first_step_of_an_arrival_is_short():
    """An AdaptiveTimestep knows an atom as it arrives, not a step later, nor
    after the every steps of its own."""
    deposit = Deposit("Ar", every=10, energy=60.0, seed=1, position=30.0)
    system, gas = still()
    with MolecularDynamics(system, gas, timestep=0.002) as md:
        md.run(1, controls=[deposit, AdaptiveTimestep(0.02, every=5)])
        x = md.system["positions"][1, 2]
    np.testing.assert_allclose(30.0 - x, 0.02, rtol=1e-9)


@pytest.mark.parametrize(
    "arguments, message",
    [
        (((),), "fractions of some"),
        (("Xx",), "unknown element"),
        (({"Cu": 0.0},), "must be positive"),
        (("Cu", {"every": 0}), "every must be a positive integer"),
        (("Cu", {"atoms": True}), "atoms must be a positive integer"),
        (("Cu", {"energy": 0.0}), "energy must be positive"),
        (("Cu", {"energy": []}), "or \\(K,\\) samples"),
        (("Cu", {"angle": [0.0, 90.0]}), "below 90"),
        (("Cu", {"azimuth": np.nan}), "azimuth must be finite"),
        (("Cu", {"position": np.inf}), "position must be finite"),
        (("Cu", {"seed": 0}), "seed must be a positive integer"),
        (("Cu", {"name": "a b"}), "name must be a word"),
    ],
)
def test_invalid_options(arguments, message):
    elements, options = (*arguments, {})[:2]
    with pytest.raises(InvalidParameter, match=message):
        Deposit(elements, **{"every": 10, "energy": 1.0, **options})


def refused(message, system, potential=ZHOU, others=(), error=InvalidParameter,
            deposit=None, **options):  # fmt: skip
    deposit = deposit or Deposit("Cu", every=5, energy=1.0)
    with dynamics(system, potential) as md:
        with pytest.raises(error, match=message):
            md.run(5, controls=[deposit, *others], **options)


def test_refusals():
    system = slab(3)
    n = len(system)
    refused('needs "nve"', system, ensemble="nvt", temperature=300.0)
    with dynamics(system, beads=2) as md:
        with pytest.raises(InvalidParameter, match="takes no controls"):
            md.run(5, controls=[Deposit("Cu", every=5, energy=1.0)])
    every = np.ones(n, dtype=bool)
    for other in (
        Deform(xx=0.1),
        Switch(None),
        TwoTemperature((2, 2, 2), heat_capacity=1.0, conductivity=1.0,
                       coupling=1.0, temperature=300.0),
        Wall("z", side="high"),
    ):  # fmt: skip
        refused("is not supported", system, others=[other])
    swap = SwapAtoms(every=1, swaps=1, temperature=300.0, mask=every, name="film")
    refused("needs max_distance", system, others=[swap])
    refused("one Deposit", system, others=[Deposit("Al", every=5, energy=1.0)])
    refused("two controls are named", system, others=[swap],
            deposit=Deposit("Cu", every=5, energy=1.0, name="film"))  # fmt: skip
    refused("columns \\['type', 'charge'\\].*system.drop\\('type', 'charge'\\)",
            system.with_columns(type=np.ones(n, dtype=int), charge=np.zeros(n)))  # fmt: skip
    refused("the potential has no Ni", system,
            deposit=Deposit({"Ni": 1, "Cu": 1}, every=5, energy=1.0))  # fmt: skip
    refused("above the plane", system,
            deposit=Deposit("Cu", every=5, energy=1.0, position=3.0))  # fmt: skip
    stopping = ElectronicStopping({"Cu": STOPPING["Cu"]})
    refused("no table for Al", system, others=[stopping],
            deposit=Deposit("Al", every=5, energy=1.0))  # fmt: skip
    matrix = system.box.matrix.copy()
    refused("periodic along two vectors", system.with_box(mdapy.Box(matrix)))
    leaning = matrix.copy()
    leaning[0, 2] = 1.0
    leaning = mdapy.Box(leaning, pbc=(True, True, False))
    refused("periodic along two vectors", system.with_box(leaning))
    unnamed = mdapy.System(system["positions"], system.box).with_columns(
        mass=np.full(n, 40.0)
    )
    lj = LennardJones((0.01, 2.0), 4.0)
    refused("needs an element column", unnamed, lj)


def test_refused_potentials():
    """What has no cutoff, or depends on the composition."""
    from mdapy.calculators import MIRAP, Springs

    from calculators.test_mirap import FILES

    system = slab(3)
    refused("has none", system, Springs(system["positions"], np.ones(len(system))))
    path = FILES / "experts.txt"
    model = MIRAP(path)
    element = model.elements[0]
    refused("experts", slab(3, element=element), model,
            deposit=Deposit(element, every=5, energy=1.0))  # fmt: skip


def test_swaps_refused_at_the_start():
    """Not when the film has two elements to swap."""
    lj = LennardJones({"Cu": (0.4, 2.34), "Al": (0.4, 2.34)}, 4.0)
    deposit = Deposit("Al", every=5, energy=1.0)
    for message, potential, distance in (
        ("swaps need an EAM", lj, 3.0),
        ("beyond the cutoff", ZHOU, 20.0),
    ):
        swaps = SwapAtoms(every=1, swaps=1, temperature=300.0, max_distance=distance)
        with dynamics(slab(), potential) as md:
            with pytest.raises(InvalidParameter, match=message):
                md.run(1, controls=[deposit, swaps])


def test_refused_in_lammps():
    pytest.importorskip("lammps")
    from mdapy.calculators import LAMMPS

    lj = LAMMPS("pair_style lj/cut 5.0\npair_coeff * * 0.1 2.3", ["Cu"])
    refused('engine="mdapy"', slab(3), lj)
    with dynamics(slab(3), lj) as md:
        assert md.departed.height == 0
    # with it, a potential of LAMMPS takes atoms as they come
    with dynamics(slab(3), lj, engine="mdapy", timestep=0.001) as md:
        md.run(6, controls=[Deposit("Cu", every=3, energy=60.0, seed=1)])
        assert len(md.system) == len(slab(3)) + 2


def test_nep(tmp_path):
    """The number of atoms and the elements change under NEP too, and an atom
    alone has an energy there, which goes to the energy added."""
    from calculators.nep_files import write_nep

    potential = NEP(write_nep(tmp_path / "nep.txt", zbl="universal"))
    a, b = potential.elements[:2]
    system = slab(element=a)
    alone = mdapy.System(np.zeros((1, 3)), mdapy.Box([50.0] * 3), elements=b)
    own = float(potential.compute(alone, ("energy",)).energy)
    with dynamics(system, potential, timestep=0.0005) as md:
        md.run(10, thermo=5, controls=[Deposit(b, every=5, energy=10.0, seed=1,
                                               name="film")])  # fmt: skip
        thermo = md.thermo
    np.testing.assert_allclose(thermo["film_energy"], [0.0, 10 + own, 20 + 2 * own])
    e = thermo["total_energy"] - thermo["film_energy"]
    assert np.abs(e - e[0]).max() < 1e-2


def with_mirap(device):
    """An element that is not there at the start arrives: the model, made for
    the elements of the atoms, is made again, and gives the others the energy
    it gave before; the last elements of the file first, so that the species
    of the atoms change, and with them the tables of the stopping."""
    from mdapy.calculators import MIRAP

    from calculators.test_mirap import FILES

    options = {} if device == "cpu" else {"device": device, "precision": "double"}
    potential = MIRAP(FILES / "plain.txt", **options)
    c, b, a = potential.elements
    system = slab(4, element=a)
    alone = [
        float(potential.compute(mdapy.System(
            np.zeros((1, 3)), mdapy.Box([50.0] * 3), elements=e), ("energy",)).energy)
        for e in (b, c)
    ]  # fmt: skip
    energies = np.geomspace(1.0, 1000.0, 40)
    stopping = ElectronicStopping(
        {
            e: (energies, k * np.sqrt(energies))
            for e, k in ((a, 0.2), (b, 0.1), (c, 0.4))
        },
        min_energy=5.0,
        min_neighbors=0,
    )
    with dynamics(system, potential, timestep=0.0005) as md:
        start = None  # the energy where a run began
        for element, own in zip((b, c), alone):
            md.run(20, thermo=10, controls=[stopping, Deposit(
                element, every=10, energy=20.0, seed=1, name="film")])  # fmt: skip
            start = md.thermo["total_energy"][0] if start is None else start
            thermo = md.thermo.tail(2)
            film, lost, total = (
                thermo[k].to_numpy()
                for k in ("film_energy", "electronic_loss", "total_energy")
            )
            np.testing.assert_allclose(film, (20 + own) * np.array([1, 2]), atol=1e-7)
            np.testing.assert_allclose(total - film + lost, start, atol=0.12)
            assert lost[-1] > 0.1
            start = total[-1]
        assert (md.system["element"] == b).sum() == 2
        return md.system


def coming_back(tmp_path, device):
    """The only atom of an element leaves, and another arrives after a restart,
    which knew of one element: with the species of the model then."""
    from mdapy.calculators import MIRAP

    from calculators.test_mirap import FILES

    options = {} if device == "cpu" else {"device": device, "precision": "double"}
    potential = MIRAP(FILES / "plain.txt", **options)
    c, _, a = potential.elements
    system = shooting(slab(4, element=a), 23.0)
    system = system.with_columns(element=[c] + [a] * (len(system) - 1))
    path = tmp_path / f"{device}.restart"
    with dynamics(system, potential, timestep=0.001) as md:
        # it leaves at the end of the run, when none arrives
        md.run(60, controls=[Deposit(a, every=100, energy=20.0, seed=1)])
        assert md.departed["element"].to_list() == [c]
        md.save(path)
    with MolecularDynamics.load(path, potential) as md:
        # until it meets the crystal
        md.run(300, controls=[Deposit(c, every=300, energy=20.0, seed=1)])
        return md.system


def swaps_with_mirap(**options):
    """Elements that are not there at the start arrive and trade places, each
    renumbering the species of the model: the energy is that of the arrivals
    and of the swaps, and of the system at the end."""
    from mdapy.calculators import MIRAP

    from calculators.test_mirap import FILES

    potential = MIRAP(FILES / "plain.txt", **options)
    c, b, a = potential.elements
    system = slab(4, element=a, height=18.0)
    swaps = SwapAtoms(every=10, swaps=200, temperature=20000.0, max_distance=3.4,
                      seed=2, name="swap")  # fmt: skip
    start = None
    with dynamics(system, potential, timestep=0.0005) as md:
        for element in (b, c):
            film = Deposit(element, every=100, energy=30.0, seed=8, name="film")
            md.run(200, thermo=10, controls=[film, swaps])
            thermo = md.thermo.tail(20)
            kept = (
                thermo["total_energy"] - thermo["film_energy"] - thermo["swap_energy"]
            )
            start = md.thermo["total_energy"][0] if start is None else start
            np.testing.assert_allclose(kept, start, atol=0.02)
            assert thermo["swap_accepted"][-1] > 0
            assert element in md.system["element"][: len(system)]
            start = thermo["total_energy"][-1]
        final = md.system
    np.testing.assert_allclose(
        thermo["potential_energy"][-1], potential.compute(final).energy, atol=1e-7
    )
    return final


def test_swaps_with_mirap():
    swaps_with_mirap()


def runs_after(potential):
    """A run without controls after one with arrivals, of a system whose
    movable column holds the bottom: those that arrived move on."""
    system = slab()
    held, _ = layers_of(system)
    system = system.with_columns(movable=np.repeat(~held[:, None], 3, axis=1))
    with dynamics(system, potential) as md:
        md.run(20, controls=[Deposit("Cu", every=10, energy=20.0, seed=1)])
        between = md.system
        md.run(150)  # until they meet the crystal
        after = md.system
    moved = np.abs(after["positions"] - between["positions"]).max(axis=1) > 0
    assert (moved == np.append(~held, [True, True])).all()
    return after


def test_mirap(tmp_path, monkeypatch):
    from mdapy.calculators import _gpu

    from calculators.gpu_stand_in import stand_in

    one, back = with_mirap("cpu"), coming_back(tmp_path, "cpu")
    monkeypatch.setattr(_gpu, "cuda", stand_in)
    same(one, with_mirap("cuda"))
    same(back, coming_back(tmp_path, "cuda"))


def test_a_run_after_the_arrivals(monkeypatch):
    from mdapy.calculators import _gpu

    from calculators.gpu_stand_in import stand_in

    one = runs_after(ZHOU)
    monkeypatch.setattr(_gpu, "cuda", stand_in)
    same(one, runs_after(EAM.zhou(["Al", "Cu", "Zr"], device="cuda")))
