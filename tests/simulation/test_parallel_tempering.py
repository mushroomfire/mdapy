# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Parallel tempering: the exchanges alone against the exact probabilities of
every assignment of the replicas; harmonic atoms and an ideal gas against
their exact averages; the runs of one process, of several and of a restart
alike; the temperatures of temperature_ladder."""

import io
import itertools
import math
import tracemalloc

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import (
    EAM,
    Calculator,
    CalculatorResult,
    LennardJones,
    Springs,
    _gpu,
)
from mdapy.core.threads import CancelToken
from mdapy.errors import Cancelled, InvalidParameter
from mdapy.simulation import MolecularDynamics, ParallelTempering, temperature_ladder
from mdapy.simulation.controls import AddForce, Indenter, SwapAtoms
from mdapy.units import BOLTZMANN, GPA_TO_EV_PER_A3
from simulation import processes

from calculators.gpu_stand_in import stand_in


def alloy(repeat=2, seed=0):
    system = build_crystal("fcc", 3.6, elements="Cu", repeat=(repeat,) * 3)
    kinds = np.random.default_rng(seed).choice(["Cu", "Ni"], len(system))
    kinds[:2] = "Cu", "Ni"
    return system.with_columns(element=list(kinds))


def zhou(**options):
    return EAM.zhou(["Cu", "Ni"], **options)


# -- the exchanges ---------------------------------------------------------------------


class Frozen:
    """A replica that does not move."""

    step = 0

    def __init__(self, energy, volume):
        self.exchanging = energy, volume, (0, 0, 0.0, 0.0)
        self.temperature = None

    def set_temperature(self, temperature, swaps):
        self.temperature = temperature


@pytest.mark.parametrize("count", [2, 4])
def test_exchanges_alone_give_the_exact_probability_of_every_assignment(count):
    """Replicas that do not move: the assignment of their temperatures has the
    probability exp(-sum b (U + P V)), summed over every assignment."""
    temperatures = np.array([300.0, 420.0, 600.0, 900.0])[:count]
    pt = ParallelTempering(alloy(1), zhou(), temperatures, seed=5)
    rng = np.random.default_rng(2)
    energies, volumes = rng.normal(scale=0.06, size=count), rng.normal(size=count)
    pressure = 0.05  # eV/Å³
    replicas = [Frozen(u, v) for u, v in zip(energies, volumes)]
    pt._ParallelTempering__engines = dict(enumerate(replicas))
    seen = {}
    sweeps = 40000
    for _ in range(sweeps):
        pt._ParallelTempering__exchange(pressure)
        at = tuple(int(k) for k in pt._ParallelTempering__at)
        seen[at] = seen.get(at, 0) + 1
    for temperature, replica in zip(temperatures, at):
        if replicas[replica].temperature is not None:
            assert replicas[replica].temperature == temperature
    enthalpies = energies + pressure * volumes
    weights = {
        at: math.exp(-sum(enthalpies[k] / (BOLTZMANN * t) for k, t in zip(at, temperatures)))
        for at in itertools.permutations(range(count))
    }  # fmt: skip
    total = sum(weights.values())
    for at, weight in weights.items():
        assert seen.get(at, 0) / sweeps == pytest.approx(weight / total, abs=0.012)
    table = pt.exchanges
    # two temperatures try every time, more take turns
    assert table["attempted"][0] == (sweeps if count == 2 else sweeps // 2)
    assert (table["accepted"] <= table["attempted"]).all()
    assert table["acceptance"].to_list() == pytest.approx(
        (table["accepted"] / table["attempted"]).to_list()
    )


def test_round_trips_go_from_the_lowest_to_the_highest_and_back():
    pt = ParallelTempering(alloy(1), zhou(), [300, 400, 500], seed=1)
    # equal energies: every exchange is accepted
    pt._ParallelTempering__engines = {k: Frozen(0.0, 1.0) for k in range(3)}
    places, trips = [], []
    for _ in range(12):
        pt._ParallelTempering__exchange(0.0)
        places.append(pt._ParallelTempering__at.tolist())
        trips.append(pt.round_trips.tolist())
    # pairs 0-1 and 1-2 in turn turn the three replicas around in six exchanges
    assert places[:6] == [[1, 0, 2], [1, 2, 0], [2, 1, 0], [2, 0, 1], [0, 2, 1], [0, 1, 2]]  # fmt: skip
    # replica 0 starts at the lowest temperature, and is back there at the fifth
    assert [t[0] for t in trips] == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2]
    # replica 2 comes from the highest: its first trip starts at the lowest
    assert trips[-1] == [2, 1, 1]


# -- averages known exactly ------------------------------------------------------------


def test_harmonic_atoms_have_the_exact_energies_and_acceptance():
    """Each of n atoms on a spring: the energy is a sum of 3n squares."""
    system = build_crystal("fcc", 3.6, elements="Cu", repeat=1)
    n = len(system)
    springs = Springs(system["positions"], np.full(n, 2.0))
    temperatures = np.array([300.0, 500.0, 800.0])
    pt = ParallelTempering(system, springs, temperatures, timestep=0.004, seed=4)
    pt.run(24000, exchange_every=20, thermostat_damping=0.05, thermo=20)
    table = pt.thermo.filter(pt.thermo["step"] > 1000)
    rng = np.random.default_rng(0)
    # the center of mass keeps its momentum, zero, and starts at its rest:
    # n - 1 atoms' worth of springs
    shape = 1.5 * (n - 1)
    for t in temperatures:
        u = table.filter(table["target"] == t)["potential_energy"].to_numpy()
        kt = BOLTZMANN * t
        assert u.mean() / kt == pytest.approx(shape, rel=0.07)
        assert u.var() / kt**2 == pytest.approx(shape, rel=0.2)
    for low, row in enumerate(pt.exchanges.iter_rows(named=True)):
        a, b = temperatures[low : low + 2]
        x, y = rng.gamma(shape, size=(2, 400000))
        exact = np.minimum(1, np.exp((1 / a - 1 / b) * (a * x - b * y))).mean()
        assert row["acceptance"] == pytest.approx(exact, abs=0.1)
    assert pt.round_trips.sum() > 100


def test_an_ideal_gas_at_constant_pressure():
    """Atoms that do not feel each other: the volume alone decides the
    exchanges, and its mean goes as the temperature."""
    n = 8
    x = np.random.default_rng(0).uniform(0, 19, (n, 3))
    system = mdapy.System(x, mdapy.Box(19.0), elements=["Ar"] * n)
    free = LennardJones({"Ar": (0.0, 3.0)}, 5.0)
    temperatures = np.array([300.0, 360.0, 430.0])
    pressure = n * BOLTZMANN * 300 / 19**3 / GPA_TO_EV_PER_A3
    pt = ParallelTempering(system, free, temperatures, timestep=0.01, seed=8)
    pt.run(9000, ensemble="npt", pressure=pressure, exchange_every=20, thermo=20,
           thermostat_damping=0.2, barostat_damping=0.5)  # fmt: skip
    table = pt.thermo.filter(pt.thermo["step"] > 1000)
    for t in temperatures:
        rows = table.filter(table["target"] == t)
        # the center of mass at rest: n - 1 atoms push, and the barostat's own
        # term adds (n - 1) / n
        expected = (n - 1 / n) * BOLTZMANN * t / (pressure * GPA_TO_EV_PER_A3)
        assert rows["volume"].mean() == pytest.approx(expected, rel=0.08)
    assert (pt.exchanges["acceptance"] > 0.3).all()
    # the boxes differ now
    with pytest.raises(InvalidParameter, match='"nvt" keeps: every replica needs'):
        pt.run(1)
    with pytest.raises(InvalidParameter, match='barostat "x" can bring'):
        pt.run(1, ensemble="npt", pressure=pressure, barostat="x")


# -- the engine ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"thermostat": "nose-hoover"},
        {"ensemble": "npt", "pressure": 0.0, "barostat": "tri", "thermostat": "nose-hoover"},
        {"ensemble": "npt", "pressure": 0.0, "barostat": "aniso"},
    ],
)  # fmt: skip
@pytest.mark.filterwarnings("ignore:.* without effect:UserWarning")
def test_without_an_exchange_each_replica_is_a_run_of_its_own(options):
    """And the ones on the GPU are those of the processor."""
    temperatures = [300.0, 900.0]
    pt = ParallelTempering(alloy(), zhou(), temperatures, timestep=0.002, seed=3)
    seeds = [pt._ParallelTempering__seed_of(k) for k in range(2)]
    pt.run(30, exchange_every=100, thermo=10, **options)
    settings = {"ensemble": "nvt", "thermostat": "langevin"} | options
    if settings["thermostat"] == "langevin":
        settings["keep_momentum"] = True
    for k, t in enumerate(temperatures):
        with MolecularDynamics(alloy(), zhou(), timestep=0.002) as md:
            md.velocities(t, seed=seeds[k])
            md.run(30, temperature=t, seed=seeds[k], thermo=10, **settings)
            a, b = pt.systems[k], md.system
            np.testing.assert_allclose(a["positions"], b["positions"], atol=1e-10)
            np.testing.assert_allclose(a.box.matrix, b.box.matrix, atol=1e-10)
            assert a.info["temperature"] == t and a.info["replica"] == k
            rows = pt.thermo.filter(pt.thermo["target"] == t)
            np.testing.assert_allclose(
                rows["potential_energy"], md.thermo["potential_energy"], atol=1e-8
            )


def test_an_exchange_keeps_the_rates_and_scales_the_velocities():
    """The heat baths: masses as the temperature, rates as they were."""
    pt = ParallelTempering(alloy(), zhou(), [300, 310], timestep=0.002, seed=3)
    frames = pt.iterate(20, save_every=10, exchange_every=100, ensemble="npt",
                        pressure=0.0, thermostat="nose-hoover")  # fmt: skip
    next(frames), next(frames)
    engine = pt._ParallelTempering__engines[0]
    names = ("eta_dot", "etap_dot", "omega_dot", "eta_mass", "etap_mass", "omega_mass")

    def read():
        kept = {n: np.array(getattr(engine, f"_Native__{n}")) for n in names}
        return kept, engine.temperature()

    before, t0 = read()
    assert np.abs(before["omega_dot"]).max() > 0
    engine.set_temperature(450.0, (0, 0, 0.0, 0.0))
    after, t1 = read()
    assert t1 / t0 == pytest.approx(1.5)
    for name in names:
        ratio = 1.0 if name.endswith("_dot") else 1.5
        np.testing.assert_allclose(after[name], ratio * before[name], rtol=1e-12)
    frames.close()
    # the options of other runs while these are read
    frames = pt.iterate(20, save_every=10, ensemble="npt", pressure=0.0)
    next(frames)
    with pytest.raises(InvalidParameter, match="being read"):
        pt.run(10)
    with pytest.raises(InvalidParameter, match="being read"):
        pt.save("unused")
    frames.close()


def tempered(comm=None, potential=None, steps=60, **options):
    pt = ParallelTempering(alloy(), potential or zhou(), [600, 640, 690, 750],
                           timestep=0.002, seed=3, comm=comm)  # fmt: skip
    controls = [SwapAtoms(every=10, swaps=20, seed=2, name="swaps")]
    pt.run(steps, exchange_every=5, thermo=20, controls=controls, **options)
    return pt


def same(a, b, atol=0.0):
    assert a.exchanges.equals(b.exchanges)
    np.testing.assert_array_equal(a.round_trips, b.round_trips)
    assert a.thermo["replica"].to_list() == b.thermo["replica"].to_list()
    for name in ("temperature", "potential_energy", "volume", "swaps_accepted"):
        np.testing.assert_allclose(a.thermo[name], b.thermo[name], atol=atol * 100)


def same_atoms(a, b, atol=0.0):
    for x, y in zip(a, b, strict=True):
        np.testing.assert_allclose(x["positions"], y["positions"], atol=atol)
        np.testing.assert_allclose(x["velocities"], y["velocities"], atol=atol * 10)
        assert x.table["element"].equals(y.table["element"])
        assert x.info == y.info


@pytest.mark.parametrize("size", [2, 3])
def test_replicas_shared_among_processes(monkeypatch, size):
    alone = tempered()
    systems = alone.systems

    def task(rank):
        pt = tempered()
        return pt.thermo, pt.exchanges, pt.round_trips, pt.systems

    assert alone.exchanges["accepted"].sum() > 3
    for thermo, exchanges, trips, there in processes.run(size, task, monkeypatch):
        assert thermo.equals(alone.thermo) and exchanges.equals(alone.exchanges)
        np.testing.assert_array_equal(trips, alone.round_trips)
        same_atoms(there, systems)


def test_processes_refuse_what_differs(monkeypatch):
    def differ(rank):
        with pytest.raises(InvalidParameter, match="differ in the systems"):
            ParallelTempering(alloy(), zhou(), [300, 400 + rank], seed=1)

    processes.run(2, differ, monkeypatch)

    def many(rank):
        with pytest.raises(InvalidParameter, match="3 processes for 2 temperatures"):
            ParallelTempering(alloy(), zhou(), [300, 400], seed=1)

    processes.run(3, many, monkeypatch)


def test_the_swaps_stay_with_the_temperature():
    pt = tempered()
    for t in pt.temperatures:
        rows = pt.thermo.filter(pt.thermo["target"] == t)
        tried = rows["swaps_attempted"].to_numpy()
        assert (np.diff(tried) > 0).all() and tried[0] == 0


def test_replicas_on_the_gpu(monkeypatch):
    """The stand-in for the GPU computes on the processor."""
    monkeypatch.setattr(_gpu, "cuda", stand_in)
    results = []
    for device in ("cpu", "cuda"):
        potential = zhou(device=device)
        pt = ParallelTempering(alloy(4), potential, [600, 620], timestep=0.002, seed=3)
        pt.run(20, exchange_every=5, thermo=10, thermostat="nose-hoover")
        results.append((pt, pt.systems))
    (a, xa), (b, xb) = results
    assert a.exchanges.equals(b.exchanges)
    for x, y in zip(xa, xb):
        np.testing.assert_allclose(x["positions"], y["positions"], atol=1e-9)
        assert x.info["replica"] == y.info["replica"]


def test_an_indenter_counts_in_the_exchanges():
    """A cluster in a sphere that holds it: its energy is part of the state."""
    x = build_crystal("fcc", 3.6, elements="Cu", repeat=1)["positions"] + 10
    system = mdapy.System(x, mdapy.Box(30.0, pbc=False), elements=["Cu"] * len(x))
    pt = ParallelTempering(system, EAM.zhou(["Cu"]), [300, 330], seed=1)
    wall = Indenter(center=x.mean(axis=0), radius=1.5, side="in", stiffness=0.1)
    frames = pt.iterate(20, save_every=10, exchange_every=10, controls=[wall])
    next(frames), next(frames)
    engine = pt._ParallelTempering__engines[0]
    r = np.linalg.norm(engine.system["positions"] - x.mean(axis=0), axis=1)
    held = 0.1 * (np.clip(r - 1.5, 0, None) ** 3).sum()
    # LAMMPS's fix indent: a force K (r - R)^2, an energy K/3 (r - R)^3
    alone = engine.record()["potential_energy"]
    assert held > 0
    assert engine.exchanging[0] - alone == pytest.approx(held / 3, rel=1e-6)
    assert len(list(frames)) == 1


# -- frames, logs and restarts ----------------------------------------------------------


def test_iterate_gives_the_frames_of_each_temperature():
    pt = ParallelTempering(alloy(), zhou(), [600, 640], timestep=0.002, seed=3)
    frames = list(pt.iterate(20, save_every=5, exchange_every=5, thermo=5))
    assert len(frames) == 5 and all(len(f) == 2 for f in frames)
    thermo = pt.thermo
    assert thermo["step"].to_list() == [s for s in range(0, 21, 5) for _ in range(2)]
    replicas = [s.info["replica"] for f in frames for s in f]
    assert replicas == thermo["replica"].to_list() and len(set(replicas)) == 2
    for f, step in zip(frames, range(0, 21, 5)):
        assert [s.info["temperature"] for s in f] == [600, 640]
        assert f[0].info["timestep"] == step
    # the next one does not give the last again
    assert len(list(pt.iterate(5, save_every=5))) == 1
    with pytest.raises(InvalidParameter, match="needs save_every"):
        pt.iterate(5, save_every=None)
    # frames of a run that is left end it
    for _ in pt.iterate(100, save_every=5):
        break
    assert pt.step == 30


def test_the_log_reads_as_one_table(tmp_path):
    path = tmp_path / "pt.log"
    done = []
    with ParallelTempering(alloy(), zhou(), [600, 640], seed=3, log=path) as pt:
        pt.run(20, exchange_every=5, thermo=10, ensemble="npt", pressure=0.5,
               progress=lambda a, b: done.append((a, b)))  # fmt: skip
        assert "2 replicas of 32 atoms" in repr(pt) and "step 20" in repr(pt)
        cancel = CancelToken()
        cancel.cancel()
        with pytest.raises(Cancelled):
            pt.run(10, ensemble="npt", pressure=0.5, cancel=cancel)
    assert done[-1] == (20, 20)
    table = np.loadtxt(path)
    assert table.shape == (6, 9)
    np.testing.assert_array_equal(table[:, 2], [600, 640] * 3)
    text = path.read_text()
    assert "2 replicas of 32 atoms, at 600, 640 K" in text
    assert "round trips" in text and "run 2 stopped" in text and "0.5 GPa" in text
    assert "closed" in repr(pt)
    assert len(pt.thermo) == 6  # and stays
    with pytest.raises(InvalidParameter, match="is closed"):
        pt.run(10)
    with pytest.raises(InvalidParameter, match="is closed"):
        pt.systems


@pytest.mark.parametrize("thermostat", ["langevin", "nose-hoover"])
def test_a_run_that_stopped_goes_on(tmp_path, monkeypatch, thermostat):
    """From a file written in its middle, on one process or on three, to the
    rounding of the forces, whose lists are built again."""
    options = {"thermostat": thermostat, "ensemble": "npt", "pressure": 0.0}
    whole = tempered(**options)
    path = tmp_path / "pt.restart"

    class Stop(Exception):
        pass

    def stop(done, total):
        if done == 45:
            raise Stop

    with pytest.raises(Stop):
        tempered(restart=path, restart_every=20, progress=stop, **options)
    log = io.StringIO()
    again = ParallelTempering.load(path, zhou(), log=log)
    assert again.step == 40
    again.resume()
    same(again, whole, 1e-9)
    same_atoms(again.systems, whole.systems, 1e-8)
    assert "continued from" in log.getvalue() and "resumed after 40" in log.getvalue()

    def task(rank):
        # the file at the end of the run on each process was the main one's
        pt = ParallelTempering.load(tmp_path / "kept", zhou())
        pt.run(20, exchange_every=5, **options)
        return pt.thermo["potential_energy"].to_numpy(), pt.exchanges

    def wrote(rank):
        # the file is written by the main process, the replicas of all in it
        tempered(restart=tmp_path / "shared", restart_every=20, **options)
        return ParallelTempering.load(tmp_path / "shared", zhou()).systems

    for systems in processes.run(3, wrote, monkeypatch):
        same_atoms(systems, whole.systems)
    whole.save(tmp_path / "kept")
    whole.run(20, exchange_every=5, **options)
    for energies, exchanges in processes.run(3, task, monkeypatch):
        np.testing.assert_allclose(
            energies, whole.thermo["potential_energy"], atol=1e-7
        )
        assert exchanges.equals(whole.exchanges)


def test_restart_files_of_others(tmp_path):
    pt = ParallelTempering(alloy(), zhou(), [600, 640], seed=3)
    pt.save(tmp_path / "pt")
    with pytest.raises(InvalidParameter, match="ParallelTempering.load"):
        MolecularDynamics.load(tmp_path / "pt", zhou())
    with pytest.raises(InvalidParameter, match="not a LennardJones"):
        ParallelTempering.load(tmp_path / "pt", LennardJones({"Cu": (0.1, 2.0)}, 4.0))
    with pytest.raises(InvalidParameter, match="no run to resume"):
        ParallelTempering.load(tmp_path / "pt", zhou()).resume()
    with pytest.raises(InvalidParameter, match="cannot write"):
        pt.save(tmp_path / "none" / "pt")
    with MolecularDynamics(alloy(), zhou()) as md:
        md.save(tmp_path / "md")
    with pytest.raises(InvalidParameter, match="MolecularDynamics.load"):
        ParallelTempering.load(tmp_path / "md", zhou())


# -- what is refused ---------------------------------------------------------------------


class Magnet(Calculator):
    cutoff = 3.0
    implemented = ("energy", "forces", "virial", "mforces")

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        n = len(system)
        return CalculatorResult(energy=0.0, forces=np.zeros((n, 3)))


@pytest.mark.parametrize(
    "given, match",
    [
        ({"temperatures": [300]}, "two or more positive"),
        ({"temperatures": [400, 300]}, "two or more positive"),
        ({"temperatures": "hot"}, "two or more positive"),
        ({"system": [alloy()]}, "one for each of the 2"),
        ({"system": [alloy(), alloy(1)]}, "system 1 differs"),
        ({"potential": "eam"}, "must be an MDAPY calculator"),
        ({"timestep": 0}, "timestep must be positive"),
        ({"seed": 0}, "seed must be a positive"),
        ({"potential": Magnet()}, "magnetic moments"),
    ],
)
def test_what_cannot_be_made(given, match):
    options = {"system": alloy(), "potential": zhou(), "temperatures": [300, 400]}
    options |= given
    first = [options.pop(k) for k in ("system", "potential", "temperatures")]
    with pytest.raises(InvalidParameter, match=match):
        ParallelTempering(*first, **options)


@pytest.mark.parametrize(
    "given, match",
    [
        ({"ensemble": "nve"}, '"nvt" or "npt"'),
        ({"ensemble": "npt"}, "needs a pressure"),
        ({"pressure": 1.0}, "pressure is one number"),
        ({"ensemble": "npt", "pressure": (0, 1)}, "pressure is one number"),
        ({"exchange_every": 0}, "exchange_every must be"),
        ({"thermostat_damping": math.inf}, "must be finite"),
        ({"controls": [SwapAtoms(every=1, swaps=1, temperature=300)]}, "leave out"),
        (
            {"controls": [Indenter(center=(0, 0, 0), radius=1, velocity=(1, 0, 0))]},
            "stays where it is",
        ),
        (
            {"controls": [AddForce(np.ones(32, dtype=bool), force=(0, 0, 1))]},
            "takes SwapAtoms and Indenter",
        ),
        ({"restart_every": 10}, "restart_every needs restart"),
    ],
)
def test_what_cannot_be_run(given, match):
    pt = ParallelTempering(alloy(), zhou(), [300, 400])
    with pytest.raises(InvalidParameter, match=match):
        pt.run(10, **given)


def boxes(change, matrix=None):
    first = mdapy.Box(np.diag([10.0, 11.0, 12.0]) if matrix is None else matrix)
    return first, mdapy.Box(first.matrix @ np.asarray(change, dtype=float))


def test_which_boxes_a_barostat_joins():
    from mdapy.simulation._tempering import _same_shape

    sheared = [[1, 0, 0], [0.1, 1.05, 0], [0, 0, 1]]
    cases = [
        (np.eye(3), {None, "iso", "aniso", "tri", "x", "xy"}),
        (1.1 * np.eye(3), {"iso", "aniso", "tri"}),
        (np.diag([1.1, 1, 1]), {"x", "aniso", "tri"}),
        (np.diag([1.1, 1.1, 1]), {"xy", "aniso", "tri"}),
        (np.diag([1.1, 1.2, 0.9]), {"aniso", "tri"}),
        (sheared, {"tri"}),
    ]
    for change, joined in cases:
        a, b = boxes(change)
        for barostat in (None, "iso", "aniso", "tri", "x", "xy"):
            assert _same_shape(a, b, barostat) == (barostat in joined), barostat
    # a sheet changes in its plane alone, and grows across it with its atoms
    a, b = boxes(sheared)
    sheet = [mdapy.Box(c.matrix, pbc=(True, True, False)) for c in (a, b)]
    assert _same_shape(*sheet, "tri") and not _same_shape(*sheet, "iso")
    a, b = boxes(np.diag([1, 1, 2]))
    sheet = [mdapy.Box(c.matrix, pbc=(True, True, False)) for c in (a, b)]
    assert _same_shape(*sheet, None) and not _same_shape(a, b, None)


def test_systems_of_other_orders_and_their_own_states():
    """One system for each temperature, the atoms in any order; held atoms
    stay the same ones."""
    a = alloy()
    order = np.random.default_rng(0).permutation(len(a))
    b = mdapy.System(table=a.table[order], box=a.box)
    pt = ParallelTempering([a, b], zhou(), [300, 400], seed=1)
    np.testing.assert_allclose(pt.systems[1]["positions"], b["positions"])
    movable = np.ones((len(a), 3), dtype=bool)
    movable[:4] = False
    held = a.with_columns(movable=movable)
    pt = ParallelTempering(held, zhou(), [300, 330], timestep=0.002, seed=1)
    pt.run(20, exchange_every=5)
    for system in pt.systems:
        d = system["positions"][:4] - a["positions"][:4]
        d -= np.round(d / 7.2) * 7.2
        assert np.abs(d).max() < 1e-10
    with pytest.raises(InvalidParameter, match="movable column"):
        ParallelTempering([held, a], zhou(), [300, 400])


@pytest.mark.parametrize("sheared", [False, True])
def test_held_atoms_are_at_the_same_places(sheared):
    """Replicas whose held atoms are elsewhere sample other states: refused.
    Periodic images are the same place, and a direction left free is free."""
    a = alloy()
    matrix = a.box.matrix.copy()
    if sheared:
        matrix[1, 0], matrix[2, 0], matrix[2, 1] = 1.3, -0.8, 2.1
        a = a.with_box(mdapy.Box(matrix), scale_positions=True)
    movable = np.ones((len(a), 3), dtype=bool)
    movable[:4] = False
    movable[4, 2] = False
    a = a.with_columns(movable=movable)

    def moved(atom, by):
        x = a["positions"].copy()
        x[atom] += by
        return ParallelTempering(
            [a, a.with_columns(positions=x)], zhou(), [300, 330], timestep=0.002, seed=1
        )

    moved(1, matrix[0] - 2 * matrix[2]).run(20, exchange_every=5)
    moved(4, [0.1, 0.2, 0.0])
    moved(4, matrix[2] + [0.1, 0.2, 0.0])
    moved(9, 0.1)
    for atom, by in ((1, [1e-6, 0, 0]), (3, matrix[0] / 2), (4, [0, 0, 0.1])):
        with pytest.raises(InvalidParameter, match=f"atom {atom} of system 1"):
            moved(atom, by)
    # an open direction has no images
    b = a.with_box(mdapy.Box(matrix, pbc=(True, True, False)))
    x = b["positions"].copy()
    x[0] += matrix[2]
    with pytest.raises(InvalidParameter, match="same places"):
        ParallelTempering([b, b.with_columns(positions=x)], zhou(), [300, 330])
    # and none at constant pressure
    with pytest.raises(InvalidParameter, match="takes no atoms held"):
        moved(9, 0.1).run(10, ensemble="npt", pressure=0.0)


def test_a_restart_with_atoms_held_along_one_direction(tmp_path):
    """The free directions may have taken an atom to any image since the start."""
    a = alloy()
    matrix = a.box.matrix.copy()
    matrix[2, 1] = 2.1
    a = a.with_box(mdapy.Box(matrix), scale_positions=True)
    movable = np.ones((len(a), 3), dtype=bool)
    movable[0, 1] = False
    x = a["positions"].copy()
    x[0] += 9 * matrix[2] - [0, 9 * 2.1, 0]
    a = a.with_columns(movable=movable)
    b = a.with_columns(positions=x)  # along the free directions alone
    pt = ParallelTempering([a, b], zhou(), [300, 330], timestep=0.002, seed=1)
    pt.run(20, exchange_every=5)
    pt.save(tmp_path / "held")
    again = ParallelTempering.load(tmp_path / "held", zhou())
    assert again.step == 20


def test_a_long_run_starts_at_once():
    """The stops of a run are found one at a time, not all before it starts."""
    token = CancelToken()
    calls = []

    def progress(done, steps):
        calls.append(done)
        token.cancel()

    pt = ParallelTempering(alloy(), zhou(), [300, 330], timestep=0.002, seed=1)
    tracemalloc.start()
    with pytest.raises(Cancelled):
        pt.run(2 * 10**9, exchange_every=6, thermo=4, progress=progress, cancel=token)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert calls == [4]
    assert peak < 50e6
    stops = []
    pt.run(20, exchange_every=6, thermo=4, progress=lambda done, _: stops.append(done))
    assert stops == [4, 6, 8, 12, 16, 18, 20]


# -- the temperatures ----------------------------------------------------------------------


def test_the_ladder_of_harmonic_atoms_is_geometric():
    """A constant heat capacity: the same ratio between every two, and the
    acceptance that a normal distribution of the energies gives."""
    n = 500
    known = np.array([200.0, 700.0, 1300.0])
    energy = 1.5 * n * BOLTZMANN * known
    for acceptance in (0.2, 0.4, 0.7):
        t = temperature_ladder(
            known, energy, lowest=300, highest=1200, acceptance=acceptance
        )
        assert t[0] == 300 and t[-1] == 1200
        ratio = t[1:] / t[:-1]
        np.testing.assert_allclose(ratio, ratio[0], rtol=1e-6)
        m = 1.5 * n * (ratio[0] - 1) ** 2 / ratio[0]
        got = math.erfc(math.sqrt(m) / 2)
        assert got >= acceptance
        fewer = (1200 / 300) ** (1 / (len(t) - 2)) if len(t) > 2 else 4.0
        m = 1.5 * n * (fewer - 1) ** 2 / fewer
        assert math.erfc(math.sqrt(m) / 2) < acceptance
        # and as gamma distributed energies give it, their exact distribution
        rng = np.random.default_rng(0)
        x, y = rng.gamma(1.5 * n, size=(2, 200000))
        exact = np.minimum(1, np.exp((1 - 1 / ratio[0]) * (x - ratio[0] * y))).mean()
        assert exact == pytest.approx(got, abs=0.01)


def test_the_ladder_follows_the_heat_capacity():
    """More temperatures where the energy rises faster, evenly likely."""
    known = np.array([300.0, 500.0, 600.0, 900.0])
    energy = np.array([0.0, 10.0, 30.0, 45.0])
    t = temperature_ladder(known, energy, lowest=300, highest=900)
    rise = np.diff(np.interp(t, known, energy))
    m = -np.diff(1 / t) * rise / BOLTZMANN
    np.testing.assert_allclose(m, m[0], rtol=1e-6)
    assert math.erfc(math.sqrt(m[0]) / 2) >= 0.4
    steps = np.diff(t)
    assert steps[(t[:-1] > 500) & (t[1:] < 600)].max() < steps[t[1:] < 500].max()
    # two are enough for a small rise
    t = temperature_ladder([300, 400], [0, 0.01], lowest=310, highest=390)
    np.testing.assert_array_equal(t, [310, 390])


@pytest.mark.parametrize(
    "given, match",
    [
        ({"temperatures": [300]}, "two or more"),
        ({"enthalpies": [0.0, 1.0, 0.5]}, "enthalpies must be"),
        ({"enthalpies": [0.0, 1.0]}, "enthalpies must be"),
        ({"lowest": 200}, "within the temperatures"),
        ({"lowest": 800}, "within the temperatures"),
        ({"acceptance": 1.0}, "between 0 and 1"),
    ],
)
def test_ladders_that_cannot_be(given, match):
    options = {"temperatures": [300, 500, 700], "enthalpies": [0.0, 1.0, 2.0],
               "lowest": 300, "highest": 700} | given  # fmt: skip
    with pytest.raises(InvalidParameter, match=match):
        temperature_ladder(options.pop("temperatures"), options.pop("enthalpies"), **options)  # fmt: skip
