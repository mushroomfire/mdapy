# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""ExchangeAtoms, atoms that come and go in molecular dynamics: what one round
changes and keeps, the energy and the momentum over a run, the number of atoms, the
temperature and the volume of ideal gases in closed form, seeds, restarts, beside
other controls, and refusals."""

import io
import math

import numpy as np
import pytest
from properties.test_insertion import wavelength

from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM, LAMMPS, LennardJones, Overlay, SpinHamiltonian
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.core.threads import num_threads
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.simulation import MolecularDynamics, ParallelTempering
from mdapy.simulation.controls import (
    AdaptiveTimestep,
    AddForce,
    ChangeElements,
    Deform,
    Deposit,
    ExchangeAtoms,
    ForceBias,
    Hold,
    Indenter,
    Langevin,
    SwapAtoms,
    Wall,
)
from mdapy.simulation.monte_carlo._exchange import _velocities
from simulation import processes
from simulation.test_semi_grand import equal_elements, in_errors
from simulation.test_swap_atoms import dynamics

from calculators.eam_files import write_setfl

_MU = -4.2  # eV, with which nickel comes to the crystal below
_GIVEN = {
    "element": "Ni", "every": 1, "chemical_potential": _MU, "min_distance": 1.5,
    "temperature": 2000.0,
}  # fmt: skip


@pytest.fixture(scope="module")
def potential(tmp_path_factory):
    return EAM(write_setfl(tmp_path_factory.mktemp("eam") / "alloy"))


@pytest.fixture(scope="module")
def nothing(tmp_path_factory):
    """Atoms without any energy."""
    return equal_elements(tmp_path_factory.mktemp("equal") / "equal", ("Cu", "Ni"))


def holed(cells=3, seed=2):
    """Copper with one atom of nickel for each eight, and wide enough for more."""
    crystal = build_crystal("fcc", 4.3, elements="Cu", repeat=(cells,) * 3)
    n = len(crystal)
    kinds = np.where(np.arange(n) % 8 == 0, "Ni", "Cu")
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    masses = np.where(kinds == "Ni", 58.6934, 63.546)
    v *= np.sqrt(units.BOLTZMANN * 900.0 / units.AMU_A2_PER_PS2_TO_EV / masses)[:, None]
    v -= masses @ v / masses.sum()
    return System(
        box=crystal.box, positions=crystal["positions"], elements=kinds,
    ).with_columns(
        velocities=v, mass=masses, type=np.where(kinds == "Ni", 2, 1), id=np.arange(n) + 5
    )  # fmt: skip


@pytest.mark.parametrize("held", [False, True])
def test_one_round(potential, held):
    """A step with a round at its end against the same step without: what stays is
    where it was, the energy is that recorded, no momentum comes, and the run goes on
    as a new one from there. With atoms held the others keep their velocities."""
    system = holed()
    more = []
    if held:
        mask = np.zeros(len(system), dtype=bool)
        mask[:9] = True
        more = [Hold(mask)]
    without = dynamics(system, potential)
    without.run(1, ensemble="nve", controls=more)
    md = dynamics(system, potential)
    md.run(
        1, ensemble="nve", controls=[*more, ExchangeAtoms(**_GIVEN, seed=4, name="h")]
    )
    before, after = without.system, md.system
    last = md.thermo[-1].to_dicts()[0]
    came, went = last["h_inserted"], last["h_removed"]
    assert came > 2 and went > 2
    assert last["atoms"] == len(after) == len(system) + came - went
    assert last["h_n"] == (after["element"] == "Ni").sum()
    stayed = np.isin(before["id"], after["id"])
    assert (~stayed).sum() == went and (before["element"][~stayed] == "Ni").all()
    assert stayed[0] or not held
    n = int(stayed.sum())
    assert (after["positions"][:n] == before["positions"][stayed]).all()
    assert (after["id"][:n] == before["id"][stayed]).all()
    assert (after["id"][n:] == before["id"].max() + 1 + np.arange(came)).all()
    assert (after["mass"][n:] == 58.6934).all() and (after["type"][n:] == 2).all()
    change = last["potential_energy"] - without.thermo["potential_energy"][-1]
    assert change == pytest.approx(last["h_energy"], abs=1e-9)
    assert last["potential_energy"] == pytest.approx(
        potential.compute(after).energy, abs=1e-9
    )
    if held:
        np.testing.assert_array_equal(
            after["velocities"][:n], before["velocities"][stayed]
        )
        return
    assert abs(after["mass"] @ after["velocities"]).max() < 1e-9
    new = dynamics(after, potential)
    new.run(20, ensemble="nve")
    md.run(20, ensemble="nve")
    d = after.box.minimum_image(md.system["positions"] - new.system["positions"])
    assert abs(d).max() < 1e-10
    assert md.thermo["h_energy"].is_null().to_list() == [False, False, True]


def test_velocities_of_a_round():
    """As matrices: velocities of zero total momentum in equilibrium are that after
    atoms went and others came, whose covariance is known."""
    masses = np.array([1.0, 3.0, 2.0, 5.0, 1.0])
    kept = np.array([True, False, True, True, False])
    now = np.append(masses[kept], [1.0, 1.0])

    def covariance(m):
        """Of sqrt(m) v: 1 less the part along sqrt(m)."""
        u = np.sqrt(m / m.sum())
        return np.eye(len(m)) - np.outer(u, u)

    # y = A y0 + B n: the columns by unit vectors
    unit = np.eye(3)[0]
    old = np.array([
        np.sqrt(now) * _velocities(
            np.outer(e, unit) / np.sqrt(masses)[:, None], masses, kept,
            np.zeros((2, 3)), 1.0, True)[:, 0]
        for e in np.eye(5)
    ]).T  # fmt: skip
    new = np.array([
        np.sqrt(now) * _velocities(
            np.zeros((5, 3)), masses, kept, np.outer(e, unit), 1.0, True)[:, 0]
        for e in np.eye(2)
    ]).T  # fmt: skip
    found = old @ covariance(masses) @ old.T + new @ new.T
    np.testing.assert_allclose(found, covariance(now), atol=1e-14)


def test_the_energy_of_a_run(potential):
    """The total energy changes by the potential energy of the rounds and the kinetic
    energy of those that come and go alone, and the momentum stays zero."""
    md = dynamics(holed(), potential)
    exchange = ExchangeAtoms(**(_GIVEN | {"every": 40}), trials=20, seed=1, name="h")
    md.run(200, ensemble="nve", thermo=1, controls=[exchange])
    thermo = md.thermo
    jumps = np.diff(thermo["total_energy"].to_numpy())
    at = np.arange(1, 201) % 40 == 0
    added = np.diff(thermo["h_energy"].to_numpy())
    assert (added[~at] == 0).all() and abs(added[at]).max() > 1.0
    assert abs(jumps[~at]).max() < 0.02 * abs(jumps[at]).max()
    atoms = md.system
    assert abs(atoms["mass"] @ atoms["velocities"]).max() < 1e-8


def gas_of(nothing, mean, host, ensemble, steps, *, every=5, trials=None, **options):
    """Numbers of atoms, temperatures and volumes of an ideal gas among others."""
    temperature, side = 900.0, 30.0
    kt = units.BOLTZMANN * temperature
    rng = np.random.default_rng(1)
    system = System(
        box=Box(np.eye(3) * side), positions=rng.random((host, 3)) * side,
        elements=["Cu"] * host,
    )  # fmt: skip
    md = MolecularDynamics(system, nothing, timestep=0.002)
    md.velocities(temperature, seed=2)
    density = mean / side**3
    exchange = ExchangeAtoms(
        "Ni", every=every, trials=trials or mean, seed=3, min_distance=1e-3, name="h",
        chemical_potential=kt * math.log(
            density * wavelength(58.6934, temperature) ** 3),
        temperature=temperature if ensemble == "nve" else None,
    )  # fmt: skip
    if ensemble != "nve":
        options["temperature"] = temperature
    md.run(steps, ensemble=ensemble, thermo=every, controls=[exchange], **options)
    thermo = md.thermo[len(md.thermo) // 10 :]
    return md, *(
        thermo[c].to_numpy().astype(float) for c in ("h_n", "temperature", "volume")
    )


def mean_of(values):
    blocks = np.array([b.mean() for b in np.array_split(values, 10)])
    return blocks.mean(), blocks.std(ddof=1) / math.sqrt(10)


@pytest.mark.parametrize(
    "ensemble, options",
    [
        ("nvt", {"thermostat_damping": 0.02}),
        (
            "nvt",
            {
                "thermostat": "langevin",
                "seed": 5,
                "thermostat_damping": 0.02,
                "keep_momentum": True,
            },
        ),
        ("nve", {}),
    ],
)
def test_an_ideal_gas(nothing, ensemble, options):
    """Few atoms of a host and a Poisson number of the gas: its mean and variance, and
    the temperature and its fluctuation, which the rounds do not disturb; at constant
    energy they are all that gives the gas its temperature, and the host, which then has
    none of it but by the total momentum, is one atom."""
    mean, host = 12.0, 1 if ensemble == "nve" else 6
    _, n, t, _ = gas_of(nothing, mean, host, ensemble, 8_000, every=2, **options)
    found, error = mean_of(n)
    assert in_errors(found, mean, error) < 4.5 and error < 0.5
    assert n.var() == pytest.approx(mean, rel=0.15)
    found, error = mean_of(t)
    assert in_errors(found, 900.0, error) < 4.5 and error < 15.0
    # the kinetic energy of 3 (n + host - 1) directions
    spread = np.mean((t / 900.0 - 1.0) ** 2 * 1.5 * (n + host - 1))
    assert spread == pytest.approx(1.0, abs=0.2)


def test_at_constant_pressure(nothing):
    """Of an ideal gas that comes and goes among N atoms the volume has the weight
    V^N exp[-(p / kT - zeta) V]."""
    host, side, temperature = 60, 30.0, 900.0
    kt = units.BOLTZMANN * temperature
    gas = 30.0 / side**3
    pressure = kt * (host / side**3 + gas)
    _, n, t, v = gas_of(
        nothing, 30.0, host, "npt", 10_000, every=2,
        pressure=pressure * units.EV_PER_A3_TO_GPA, thermostat_damping=0.05, barostat_damping=0.1,
    )  # fmt: skip
    found, error = mean_of(v / side**3)
    # N + 1 over N, and 1 / N more or less by what is done with the center of mass
    assert in_errors(found, 1.0 + 1.0 / host, math.hypot(error, 1.0 / host)) < 4.5
    assert error < 0.03
    ratio, error = mean_of(n / (v / side**3) / 30.0)
    assert in_errors(ratio, 1.0, error) < 4.5
    found, error = mean_of(t)
    assert in_errors(found, temperature, error) < 4.5


def test_threads_and_restarts(potential, tmp_path):
    """The same run for any number of threads; a run that goes on from a restart in
    its middle as one that did not stop."""
    system = holed()
    bath = np.arange(len(system)) % 2 == 0
    bias = ForceBias(every=6, moves=1, max_move=0.05, temperature=900.0, seed=2)
    controls = [
        ExchangeAtoms(**(_GIVEN | {"every": 7}), seed=6, name="h", trials=40),
        SwapAtoms(every=7, swaps=30, temperature=900.0, seed=6, name="sw"),
        Langevin(bath, 900.0, seed=3),
        Deform(xx=1e-3),
        bias,
    ]
    options = {"ensemble": "nve", "thermo": 20, "controls": controls}
    whole = {}
    for threads in (1, 3):
        with num_threads(threads):
            md = dynamics(system, potential)
            md.run(60, **options)
        whole[threads] = md
    one, other = whole[1].system, whole[3].system
    assert one.table.equals(other.table)
    assert whole[1].thermo.equals(whole[3].thermo)
    path = tmp_path / "md.restart"
    stopped = dynamics(system, potential)
    frames = stopped.iterate(
        60, save_every=20, restart=path, restart_every=40, **options
    )
    for _ in range(4):
        next(frames)
    again = MolecularDynamics.load(path, potential)
    frames.close()
    assert again.step == 40
    again.resume()
    assert (again.system["element"] == one["element"]).all()
    assert (again.system["id"] == one["id"]).all()
    d = one.box.minimum_image(again.system["positions"] - one["positions"])
    assert abs(d).max() < 1e-9
    a, b = again.thermo[-1], whole[1].thermo[-1]
    assert b["h_inserted"][0] > 0 and b["h_removed"][0] > 0 and b["sw_accepted"][0] > 0
    for name in [c for c in b.columns if c.startswith(("h_", "sw_", "atoms"))]:
        assert a[name][0] == pytest.approx(b[name][0], abs=1e-7)


def test_runs_that_follow_each_other(potential):
    """Two runs with a seed draw what one draws, ids are never used twice; the time
    step is that of the atoms there are after a round."""
    system = holed(2)

    def of(parts, seed):
        md = dynamics(system.drop("id"), potential)
        for steps in parts:
            md.run(steps, ensemble="nve", controls=[
                ExchangeAtoms(**(_GIVEN | {"every": 5}), seed=seed, trials=30, name="h"),
                AdaptiveTimestep(every=1000, max_distance=0.02),
            ])  # fmt: skip
        return md.system

    one, two = of((20,), 3), of((10, 10), 3)
    assert (one["id"] == two["id"]).all() and len(set(one["id"])) == len(one)
    np.testing.assert_allclose(one["positions"], two["positions"], atol=1e-8)
    assert len(of((20,), None)) > 0


def test_beside_changes_of_element(tmp_path):
    """Copper and gold that change into each other, in a mask, while nickel comes and
    goes."""
    three = equal_elements(tmp_path / "three", ("Cu", "Ni", "Au"))
    system = System(
        box=Box(np.eye(3) * 15.0),
        positions=np.random.default_rng(0).random((20, 3)) * 15.0,
        elements=["Ni"] * 6 + ["Cu"] * 14,
    )
    mask = np.arange(20) >= 10
    md = MolecularDynamics(system, three, timestep=0.001)
    md.velocities(900.0, seed=1)
    kt = units.BOLTZMANN * 900.0
    exchange = ExchangeAtoms(
        "Ni", every=2, trials=6.0, temperature=900.0, seed=1, min_distance=1e-3,
        chemical_potential=kt * math.log(6 * (wavelength(58.6934, 900.0) / 15.0) ** 3),
        name="h",
    )  # fmt: skip
    changes = ChangeElements(
        every=2, changes=20, chemical_potentials={"Cu": 0.0, "Au": 0.0},
        temperature=900.0, mask=mask, seed=1, name="mc",
    )  # fmt: skip
    md.run(40, ensemble="nve", controls=[exchange, changes])
    last = md.thermo[-1]
    elements = md.system["element"]
    assert last["h_inserted"][0] > 10 and last["h_removed"][0] > 10
    host = elements[elements != "Ni"]
    assert len(host) == 14 and (host[:4] == "Cu").all() and (host == "Au").sum() > 2
    for e in ("Cu", "Au"):
        assert last[f"mc_n_{e}"][0] == (host[4:] == e).sum()
    masses = np.array(
        [{"Cu": 63.546, "Ni": 58.6934, "Au": 196.966569}[e] for e in elements]
    )
    assert abs(masses @ md.system["velocities"]).max() < 1e-8


def test_no_atom_left(nothing):
    system = System(box=Box(np.eye(3) * 12), positions=[[1.0] * 3] * 1, elements=["Ni"])
    md = MolecularDynamics(system, nothing)
    with pytest.raises(CalculationFailed, match="every atom out"):
        md.run(1, ensemble="nve", controls=[
            ExchangeAtoms("Ni", every=1, chemical_potential=-99.0, temperature=300.0)
        ])  # fmt: skip
    x = [[1.0] * 3, [6.0] * 3]
    md = MolecularDynamics(
        System(box=system.box, positions=x, elements=["Ni", "Cu"]), nothing
    )
    md.velocities(300.0, seed=1)
    with pytest.raises(CalculationFailed, match="too few atoms"):
        md.run(1, ensemble="nvt", temperature=300.0, controls=[
            ExchangeAtoms("Ni", every=1, chemical_potential=-99.0)
        ])  # fmt: skip


def test_the_log_names_the_control(potential):
    stream = io.StringIO()
    md = dynamics(holed(2), potential, log=stream)
    control = ExchangeAtoms(**(_GIVEN | {"temperature": (300, 400)}))
    md.run(1, ensemble="nvt", temperature=300, controls=[control])
    text = (
        "ExchangeAtoms('Ni', every=1, chemical_potential=-4.2, trials=None, "
        "min_distance=1.5, temperature=300.0 to 400.0 K, seed=None, name=None)"
    )
    assert repr(control) == text and text in stream.getvalue()


@pytest.mark.parametrize(
    "options, message",
    [
        ({"element": "Xx"}, "element must be one"),
        ({"every": 0}, "every must be a positive integer"),
        ({"chemical_potential": math.nan}, "finite"),
        ({"trials": -1}, "trials must be a positive"),
        ({"min_distance": 0}, "min_distance must be a positive"),
        ({"temperature": 0.0}, "temperature must be positive"),
        ({"seed": 0}, "seed must be a positive integer"),
        ({"name": "a b"}, "name must be a word"),
    ],
)
def test_invalid_options(options, message):
    with pytest.raises(InvalidParameter, match=message):
        ExchangeAtoms(**(_GIVEN | options))


def test_refusals(potential):
    system = holed(2)
    n = len(system)
    control = ExchangeAtoms(**_GIVEN, name="h")
    md = dynamics(system, potential)

    def refused(message, controls, md=md, **options):
        with pytest.raises(InvalidParameter, match=message):
            md.run(1, controls=controls, **({"ensemble": "nve"} | options))

    refused("one ExchangeAtoms", [control, control])
    named = AddForce(np.ones(n, dtype=bool), (0, 0, 0))
    md.run(1, ensemble="nve", controls=[named, control])
    md = dynamics(system, potential)
    swaps = SwapAtoms(every=1, swaps=1, temperature=300.0, name="h")
    refused("two controls are named", [swaps, control], md)
    refused(
        "knows the energy of the potential alone", [control, Wall("z", side="high")], md
    )
    ball = Indenter(radius=3.0, center=(0, 0, 50.0), stiffness=1.0)
    refused("knows the energy of the potential alone", [control, ball], md)
    refused("knows the energy", [control, Deposit("Ni", every=1, energy=1.0)], md)
    changes = ChangeElements(
        every=1, changes=1, chemical_potentials={"Cu": 0, "Ni": 0}, temperature=300.0
    )
    refused("one of them only", [control, changes], md)
    own = ExchangeAtoms(**(_GIVEN | {"temperature": None}))
    refused("an ExchangeAtoms needs a temperature with nve", [own], md)
    refused(
        "an ExchangeAtoms needs a temperature, which msst", [control], md,
        ensemble="msst", shock_velocity=50.0,
    )  # fmt: skip
    far = ExchangeAtoms(**(_GIVEN | {"min_distance": 6.0}))
    refused("at most the cutoff", [far], md)
    refused("no Al", [ExchangeAtoms(**(_GIVEN | {"element": "Al"}))], md)
    extra = dynamics(system.with_columns(charge=np.zeros(n)), potential)
    refused("no values for the columns", [control], extra)
    plain = system.drop("type")
    lj = LennardJones({"Ni": (0.1, 2.3), "Cu": (0.1, 2.3)}, cutoff=5.0)
    refused("whole energies only", [control], dynamics(plain, lj))
    refused("whole energies only", [control], dynamics(plain, Overlay([potential, lj])))
    refused("no controls", [control], dynamics(system, potential, beads=2))
    replicas = ParallelTempering(plain, potential, [300.0, 400.0], timestep=0.002)
    with pytest.raises(InvalidParameter, match="does not take an ExchangeAtoms"):
        replicas.run(1, controls=[control])


def test_refused_with_magnetic_moments(potential):
    system = holed(2)
    system = system.with_columns(magmoms=np.tile([0.0, 0.0, 2.0], (len(system), 1)))
    model = Overlay([potential, SpinHamiltonian((0.01, 0.5, 2.5), 4.0)])
    with pytest.raises(InvalidParameter, match="magnetic moments is not supported"):
        dynamics(system, model).run(1, ensemble="nve", controls=ExchangeAtoms(**_GIVEN))


def test_refused_on_several_processes(potential, monkeypatch):
    def task(rank):
        md = dynamics(holed(5), potential)
        with pytest.raises(InvalidParameter, match="in one process, not under MPI"):
            md.run(1, ensemble="nve", controls=[ExchangeAtoms(**_GIVEN)])
        return True

    assert processes.run(2, task, monkeypatch) == [True, True]


def test_refused_in_lammps():
    """The message says how atoms come and go there."""
    pytest.importorskip("lammps")
    lj = LAMMPS("pair_style lj/cut 5.0\npair_coeff * * 0.1 2.3", ["Cu", "Ni"])
    with dynamics(holed(2).drop("mass", "type"), lj) as md:
        with pytest.raises(InvalidParameter, match="gcmc"):
            md.run(1, ensemble="nve", controls=[ExchangeAtoms(**_GIVEN)])
