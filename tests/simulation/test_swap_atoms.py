# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""SwapAtoms, the Monte Carlo of swaps in molecular dynamics: what one phase
changes and keeps, the energy and the momentum over a run, the temperature
that swaps alone give each element, seeds, restarts and refusals."""

import io
import math

import numpy as np
import pytest

from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM, LAMMPS, LennardJones, Overlay, SpinHamiltonian
from mdapy.core.threads import num_threads
from mdapy.errors import InvalidParameter
from mdapy.neighbor import NeighborList
from mdapy.simulation import MolecularDynamics, _integrator
from mdapy.simulation.controls import (
    AdaptiveTimestep,
    Deform,
    ElectronicStopping,
    Hold,
    Langevin,
    Move,
    SwapAtoms,
    Switch,
    TwoTemperature,
)
from mdapy.units import AMU_A2_PER_PS2_TO_EV, BOLTZMANN
from simulation import processes

from calculators.eam_files import write_setfl

_A = 3.3  # Å, near the equilibrium of the potential
_MASS = {"Cu": 64.0, "Ni": 16.0}  # far apart, so that a mistake shows


@pytest.fixture(scope="module")
def potential(tmp_path_factory):
    path = tmp_path_factory.mktemp("eam") / "alloy"
    write_setfl(path)
    return EAM(path)


def masses_of(elements):
    return np.array([_MASS[e] for e in elements])


def alloy(cells=3, seed=0, speed=2.0):
    """Copper and nickel at 50:50 in a crystal, with velocities of no total
    momentum."""
    system = random_alloy(
        build_crystal("fcc", _A, repeat=(cells,) * 3), {"Cu": 0.5, "Ni": 0.5}, seed=seed
    )
    m = masses_of(system["element"])
    v = np.random.default_rng(seed).normal(scale=speed, size=(len(system), 3))
    v *= np.sqrt(40.0 / m)[:, None]
    v -= (m @ v) / m.sum()
    return system.with_columns(mass=m, type=np.where(m > 30, 1, 2), velocities=v)


def dynamics(system, potential, **options):
    return MolecularDynamics(system, potential, timestep=0.002, **options)


def test_one_phase(potential):
    """A step with swaps at its end against the same step without: the same
    places, the atoms traded with their mass, type and velocity, the kinetic
    energy and the momentum kept, the energy changed by what is recorded; and
    the run goes on as a new one from there, with the forces of the traded
    atoms."""
    system = alloy()
    without = dynamics(system, potential)
    without.run(1, ensemble="nve")
    md = dynamics(system, potential)
    swaps = SwapAtoms(every=1, swaps=400, temperature=900.0, seed=4, name="mc")
    md.run(1, ensemble="nve", controls=[swaps])
    before, after = without.system, md.system
    assert (before["positions"] == after["positions"]).all()
    traded = before["element"] != after["element"]
    assert traded.sum() > 10
    assert (after["mass"] == masses_of(after["element"])).all()
    assert (after["type"] == np.where(after["element"] == "Cu", 1, 2)).all()

    def atoms(state):
        rows = np.column_stack([state["mass"], state["velocities"]])
        return rows[np.lexsort(rows.T)]

    assert (atoms(before) == atoms(after)).all()
    assert (before["velocities"][traded] != after["velocities"][traded]).any()
    start, first, last = without.thermo[0], without.thermo[-1], md.thermo[-1]
    assert start["step"][0] == 0
    assert last["mc_attempted"][0] == 400  # one at a time in a small system
    assert 10 < last["mc_accepted"][0] < 400
    change = last["potential_energy"][0] - first["potential_energy"][0]
    assert change == pytest.approx(last["mc_energy"][0], abs=1e-10)
    assert abs(change) > 0.1
    assert last["potential_energy"][0] == pytest.approx(
        potential.compute(after).energy, abs=1e-10
    )
    assert last["kinetic_energy"][0] == pytest.approx(
        first["kinetic_energy"][0], abs=1e-12
    )
    new = dynamics(after, potential)
    new.run(20, ensemble="nve")
    md.run(20, ensemble="nve")
    d = after.box.minimum_image(md.system["positions"] - new.system["positions"])
    assert abs(d).max() < 1e-11
    assert md.thermo["mc_energy"].is_null().to_list() == [False, False, True]


def test_the_energy_of_a_run(potential):
    """At constant energy the total energy changes by the swaps alone, to the
    error of the integrator, and the momentum stays zero."""
    md = dynamics(alloy(), potential)
    md.run(400, ensemble="nve")
    start = md.thermo["total_energy"][-1]
    swaps = SwapAtoms(every=4, swaps=20, temperature=900.0, seed=1, name="mc")
    md.run(400, ensemble="nve", thermo=4, controls=swaps)
    thermo = md.thermo.drop_nulls("mc_energy")
    changed = thermo["total_energy"].to_numpy() - start
    added = thermo["mc_energy"].to_numpy()
    assert thermo["mc_attempted"].to_list() == list(range(20, 2001, 20))
    assert thermo["mc_accepted"].dtype.is_integer()
    assert abs(added).max() > 5.0
    assert abs(changed - added).max() < 0.02 * abs(added).max()
    atoms = md.system
    assert abs(atoms["mass"] @ atoms["velocities"]).max() < 1e-9


def kinetic(potential, steps):
    """The mean kinetic energy of each element at constant energy with swaps
    at 900 K, over its value there at no total momentum, 3/2 kT (1 - m / M) an
    atom."""
    temperature = 900.0
    md = dynamics(alloy(2, seed=3), potential)
    md.velocities(2 * temperature, seed=3)
    swaps = SwapAtoms(every=4, swaps=20, temperature=temperature, seed=3)
    md.run(steps // 5, ensemble="nve", controls=[swaps])
    out = []
    for frame in md.iterate(steps, ensemble="nve", save_every=10, controls=[swaps]):
        m = frame["mass"]
        k = 0.5 * m * (frame["velocities"] ** 2).sum(axis=1) * AMU_A2_PER_PS2_TO_EV
        out.append([k[m == mass].sum() for mass in _MASS.values()])
    exact = [
        1.5 * BOLTZMANN * temperature * (m == mass).sum() * (1 - mass / m.sum())
        for mass in _MASS.values()
    ]
    return np.mean(out, axis=0) / exact


def test_swaps_hold_the_temperature_of_each_element(potential, monkeypatch):
    """Swaps are the only thermostat of a run at constant energy: every element
    has their temperature, of masses 64 and 16. With the velocities left at
    their places, a wrong rule, the atoms heat up without bound: more than
    twice too hot within 300 of the 6000 steps. The mean of the right run is
    known to some 3 %."""
    right = kinetic(potential, 6000)
    print("kinetic energy over the exact:", right)
    assert abs(right - 1.0).max() < 0.15

    def left(self, origin):
        self._masses = m = self._masses[origin]
        self._v = self._v - (m @ self._v) / m.sum()  # else it flies away

    monkeypatch.setattr(_integrator._HostAtoms, "trade", left)
    wrong = kinetic(potential, 300)
    print("velocities left at their places:", wrong)
    assert wrong.min() > 2.0


def test_the_temperature_of_the_swaps(potential, monkeypatch):
    """That of the thermostat at the step, or its own, both along a ramp."""
    from mdapy.simulation.monte_carlo import _swap

    seen = []
    advance = _swap._Swaps.advance

    def watched(self, chain, batches, temperature, *rest):
        seen.append((batches, temperature))
        return advance(self, chain, batches, temperature, *rest)

    monkeypatch.setattr(_swap._Swaps, "advance", watched)
    md = dynamics(alloy(), potential)
    follow = SwapAtoms(every=5, swaps=7)
    md.run(20, ensemble="nvt", temperature=(400.0, 800.0), controls=[follow])
    assert seen == [(7, pytest.approx(t)) for t in (500.0, 600.0, 700.0, 800.0)]
    seen.clear()
    own = SwapAtoms(every=10, swaps=7, temperature=(300.0, 500.0))
    # counted from the start of the run, not of the dynamics
    md.run(23, ensemble="nph", pressure=0.0, controls=[own])
    assert [t for _, t in seen] == pytest.approx([300 + 2000 / 23, 300 + 4000 / 23])


@pytest.mark.parametrize(
    "options, controls",
    [
        ({"ensemble": "npt", "temperature": 700.0, "pressure": 0.0}, []),
        (
            {
                "ensemble": "nvt",
                "temperature": 700.0,
                "thermostat": "langevin",
                "seed": 2,
                "keep_momentum": True,
            },
            [Deform(xx=1e-3)],
        ),
        ({"ensemble": "nve"}, [AdaptiveTimestep(0.02)]),
    ],
)
def test_threads_and_restarts(potential, tmp_path, options, controls):
    """The same run for any number of threads; and a run that goes on from a
    restart file in its middle, or in two runs with one seed, as one that did
    not stop, to the rounding of the forces."""
    swaps = SwapAtoms(every=7, swaps=30, temperature=700.0, seed=6, name="mc")
    options = options | {"controls": [*controls, swaps]}
    whole = {}
    for threads in (1, 3):
        with num_threads(threads):
            md = dynamics(alloy(), potential)
            md.run(60, thermo=20, **options)
        whole[threads] = md
    one, other = whole[1].system, whole[3].system
    assert (one["element"] == other["element"]).all()
    assert (one["element"] != alloy()["element"]).any()
    assert (one["positions"] == other["positions"]).all()
    assert whole[1].thermo.equals(whole[3].thermo)

    path = tmp_path / "md.restart"
    stopped = dynamics(alloy(), potential)
    frames = stopped.iterate(
        60, thermo=20, save_every=20, restart=path, restart_every=40, **options
    )
    for _ in range(4):  # step 60 is not written before its frame is read
        next(frames)
    again = MolecularDynamics.load(path, potential)
    frames.close()
    assert again.step == 40
    again.resume()
    assert (again.system["element"] == one["element"]).all()
    assert (again.system["mass"] == one["mass"]).all()
    d = one.box.minimum_image(again.system["positions"] - one["positions"])
    assert abs(d).max() < 1e-9
    a, b = again.thermo[-1], whole[1].thermo[-1]
    for name in ("mc_attempted", "mc_accepted"):
        assert a[name][0] == b[name][0]
    assert a["mc_energy"][0] == pytest.approx(b["mc_energy"][0], abs=1e-8)


def test_seeds_go_on_over_runs(potential):
    """Two runs with a seed draw what one draws; without a seed, others."""

    def of(parts, seed):
        md = dynamics(alloy(), potential)
        for steps in parts:
            md.run(steps, ensemble="nve", controls=[
                SwapAtoms(every=5, swaps=50, temperature=900.0, seed=seed)
            ])  # fmt: skip
        return md.system["element"]

    assert (of((20,), 3) == of((10, 10), 3)).all()
    assert (of((20,), 3) != of((20,), 4)).any()
    assert (of((20,), None) != of((20,), None)).any()


def test_mask_and_pairs(potential):
    """Atoms outside the mask, held here, keep their element; the thermostat
    of a group and the swaps of the others go together."""
    system = alloy()
    z = system["positions"][:, 2]
    low = z < z.min() + 1.0
    swaps = SwapAtoms(
        every=2, swaps=100, temperature=900.0, pairs=[("Ni", "Cu")], mask=~low, seed=1
    )
    md = dynamics(system, potential)
    controls = [Hold(low), Langevin(~low, 900.0, seed=1), swaps]
    md.run(10, ensemble="nve", controls=controls)
    changed = md.system["element"] != system["element"]
    assert changed.any() and not changed[low].any()
    assert f"{int((~low).sum())} atoms, every=2" in repr(swaps)


def test_swaps_of_neighbors(potential, tmp_path):
    """Only atoms next to each other where they are trade places: nothing goes
    far in a phase; the sweeps are recorded, and go on over a restart."""
    system = alloy(5)
    near = {"every": 1, "swaps": 200, "temperature": 900.0, "seed": 4, "name": "mc"}
    swaps = SwapAtoms(max_distance=2.8, **near)
    without = dynamics(system, potential)
    without.run(1, ensemble="nve")
    md = dynamics(system, potential)
    md.run(1, ensemble="nve", controls=[swaps])
    before, after = without.system, md.system
    traded = np.flatnonzero(before["element"] != after["element"])
    assert len(traded) > 10
    x = before["positions"]
    d = before.box.minimum_image((x[traded][:, None] - x[traded]).reshape(-1, 3))
    r = np.linalg.norm(d, axis=1).reshape(len(traded), -1) + 9.0 * np.eye(len(traded))
    assert (r.min(axis=1) < 2.8).all()
    pairs = len(NeighborList.build(before, 2.8).j) // 2
    last = md.thermo[-1]
    kept = last["mc_sweeps"][0] * pairs
    assert kept == pytest.approx(round(kept), abs=1e-9)
    assert last["mc_attempted"][0] < kept <= 200 + 8
    assert last["potential_energy"][0] == pytest.approx(
        potential.compute(after).energy, abs=1e-9
    )

    path = tmp_path / "md.restart"
    whole = dynamics(system, potential)
    whole.run(12, thermo=4, ensemble="nve", controls=[swaps])
    stopped = dynamics(system, potential)
    frames = stopped.iterate(
        12, thermo=4, save_every=4, restart=path, restart_every=8, ensemble="nve",
        controls=[swaps],
    )  # fmt: skip
    for _ in range(4):
        next(frames)
    again = MolecularDynamics.load(path, potential)
    frames.close()
    again.resume()
    a, b = again.thermo[-1], whole.thermo[-1]
    assert a["mc_sweeps"][0] == pytest.approx(b["mc_sweeps"][0], rel=1e-12)
    assert (again.system["element"] == whole.system["element"]).all()
    md.run(1, ensemble="nve", controls=[SwapAtoms(**near | {"name": "other"})])
    assert "other_sweeps" not in md.thermo.columns
    with pytest.raises(InvalidParameter, match="beyond the cutoff"):
        md.run(1, ensemble="nve", controls=[SwapAtoms(max_distance=50.0, **near)])
    with pytest.raises(InvalidParameter, match="no two atoms"):
        md.run(1, ensemble="nve", controls=[SwapAtoms(max_distance=0.5, **near)])


def test_the_log_names_the_swaps(potential):
    stream = io.StringIO()
    md = dynamics(alloy(), potential, log=stream)
    md.run(
        2,
        ensemble="nvt",
        temperature=(300, 400),
        controls=[SwapAtoms(every=1, swaps=1)],
    )
    assert (
        "SwapAtoms(every atom, every=1, swaps=1, temperature=None, pairs=None, "
        "max_distance=None, seed=None, name=None)" in stream.getvalue()
    )
    assert "temperature=300.0 K" in repr(SwapAtoms(every=1, swaps=1, temperature=300))
    assert "300.0 to 400.0 K" in repr(
        SwapAtoms(every=1, swaps=1, temperature=(300, 400))
    )


@pytest.mark.parametrize(
    "options, message",
    [
        ({"every": 0}, "every must be a positive integer"),
        ({"every": True}, "every must be a positive integer"),
        ({"swaps": 1.5}, "swaps must be a positive integer"),
        ({"max_distance": -1.0}, "max_distance must be a positive number"),
        ({"seed": 0}, "seed must be a positive integer"),
        ({"temperature": 0.0}, "temperature must be positive"),
        ({"temperature": (1, 2, 3)}, "temperature must be positive"),
        ({"temperature": math.inf}, "temperature must be positive"),
        ({"pairs": [("Cu", "Cu")]}, "not a pair of different elements"),
        ({"mask": [1, 0]}, "bool mask"),
        ({"name": "a b"}, "name must be a word"),
    ],
)
def test_invalid_options(options, message):
    with pytest.raises(InvalidParameter, match=message):
        SwapAtoms(**({"every": 1, "swaps": 1} | options))


def test_refusals(potential):
    system = alloy()
    n = len(system)
    swaps = SwapAtoms(every=1, swaps=1, temperature=300.0, name="mc")
    some = np.zeros(n, dtype=bool)
    some[:4] = True
    grid = np.array([1.0, 1e4])
    stopping = ElectronicStopping({"Cu": (grid, grid), "Ni": (grid, grid)})
    electrons = TwoTemperature((1, 1, 1), 1e5, 100.0, 1e17, temperature=300.0)
    md = dynamics(system, potential)

    def refused(message, controls, md=md, **options):
        options = {"ensemble": "nve"} | options
        with pytest.raises(InvalidParameter, match=message):
            md.run(1, controls=controls, **options)

    refused("one SwapAtoms", [swaps, swaps])
    refused("two controls are named", [Move(some, (0, 0, 0), name="mc"), swaps])
    refused(
        "one value for each", [SwapAtoms(every=1, swaps=1, mask=np.ones(3, dtype=bool))]
    )
    for other in (Switch(None), stopping, electrons):
        refused("is not supported", [other, swaps])
    for other in (Hold(some), Move(some, (0, 0, 0))):
        refused("held or moved do not swap", [other, swaps])
    bare = SwapAtoms(every=1, swaps=1)
    refused("temperature with nve", [bare])
    refused("temperature with nph", [bare], ensemble="nph", pressure=0.0)
    refused("which nphug does not hold", [swaps], ensemble="nphug", pressure=1.0)
    refused("no atom of", [SwapAtoms(every=1, swaps=1, temperature=1.0, pairs=[("Cu", "Au")])])  # fmt: skip
    refused("two elements", [SwapAtoms(every=1, swaps=1, temperature=1.0, mask=system["element"] == "Cu")])  # fmt: skip
    movable = system.with_columns(movable=np.repeat(~some[:, None], 3, axis=1))
    refused("do not move freely", [swaps], dynamics(movable, potential))
    refused(
        "an EAM, a NEP or a MIRAP potential",
        [swaps],
        dynamics(system, LennardJones([0.1, 2.3], 5.0)),
    )
    beads = dynamics(system, potential, beads=2)
    refused("no controls", [swaps], beads)
    # the refused runs left nothing behind
    md.run(1, ensemble="nve")
    assert (md.system["element"] == system["element"]).all()


def test_refused_with_magnetic_moments(potential):
    system = alloy()
    system = system.with_columns(magmoms=np.tile([0.0, 0.0, 2.0], (len(system), 1)))
    model = Overlay([potential, SpinHamiltonian((0.01, 0.5, 2.5), 4.0)])
    with pytest.raises(InvalidParameter, match="magnetic moments is not supported"):
        dynamics(system, model).run(
            1,
            ensemble="nve",
            controls=[SwapAtoms(every=1, swaps=1, temperature=300.0)],
        )


def test_refused_on_several_processes(potential, monkeypatch):
    def task(rank):
        md = dynamics(alloy(5), potential)
        with pytest.raises(InvalidParameter, match="in one process, not under MPI"):
            md.run(
                1,
                ensemble="nve",
                controls=[SwapAtoms(every=1, swaps=1, temperature=300.0)],
            )
        return True

    assert processes.run(2, task, monkeypatch) == [True, True]


def test_refused_in_lammps():
    """The message says how atoms swap there."""
    pytest.importorskip("lammps")
    lj = LAMMPS(
        "pair_style lj/cut 5.0\npair_coeff * * 0.1 2.3", ["Cu", "Ni"]
    )  # fmt: skip
    with dynamics(alloy().drop("mass"), lj) as md:
        with pytest.raises(InvalidParameter, match="atom/swap"):
            md.run(
                1,
                ensemble="nve",
                controls=[SwapAtoms(every=1, swaps=1, temperature=300.0)],
            )
