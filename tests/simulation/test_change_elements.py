# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""ChangeElements, the Monte Carlo of changes of element in molecular dynamics:
what one phase changes and keeps, the energy and the momentum over a run, the
temperature of each element and its fraction in closed form with the velocities
of the new masses, seeds, restarts, beside swaps, and refusals."""

import io
import math

import numpy as np
import pytest

from mdapy.calculators import (
    EAM,
    LAMMPS,
    MIRAP,
    LennardJones,
    Overlay,
    SpinHamiltonian,
    _gpu,
)
from mdapy.core.threads import num_threads
from mdapy.errors import InvalidParameter
from mdapy.simulation import MolecularDynamics, ParallelTempering, _integrator
from mdapy.simulation.controls import (
    ChangeElements,
    Deform,
    Deposit,
    ElectronicStopping,
    Hold,
    Move,
    SwapAtoms,
    Switch,
    TwoTemperature,
)
from mdapy.units import AMU_A2_PER_PS2_TO_EV, BOLTZMANN
from simulation import processes
from simulation.test_swap_atoms import alloy, dynamics, masses_of
from simulation.test_swap_mirap import FILES
from simulation.test_swap_mirap import alloy as three_elements

from calculators.eam_files import write_setfl

_EVEN = {"Cu": 0.0, "Ni": 0.27}  # leaves both elements
_GIVEN = {"every": 1, "changes": 200, "chemical_potentials": _EVEN}


@pytest.fixture(scope="module")
def potential(tmp_path_factory):
    path = tmp_path_factory.mktemp("eam") / "alloy"
    write_setfl(path)
    return EAM(path)


def twice_kinetic(state):
    return state["mass"] @ (state["velocities"] ** 2).sum(axis=1)


@pytest.mark.parametrize("held", [False, True])
def test_one_phase(potential, held):
    """A step with changes at its end against the same step without: the same
    places, the atoms with the type and the mass of their new element, the
    kinetic energy and the momentum kept, the energy changed by what is
    recorded; and the run goes on as a new one from there. With an atom held,
    each of the others keeps its kinetic energy."""
    system = alloy()
    mask, more = None, []
    if held:
        mask = np.ones(len(system), dtype=bool)
        mask[:5] = False
        more = [Hold(~mask)]
    without = dynamics(system, potential)
    without.run(1, ensemble="nve", controls=more)
    md = dynamics(system, potential)
    changes = ChangeElements(
        **_GIVEN, temperature=900.0, mask=mask, seed=4, name="mc",
        fractions={"Ni": 0.4}, stiffness=1.0,
    )  # fmt: skip
    md.run(1, ensemble="nve", controls=[*more, changes])
    before, after = without.system, md.system
    assert (before["positions"] == after["positions"]).all()
    other = before["element"] != after["element"]
    assert other.sum() > 10
    if held:
        assert not other[:5].any()
    assert (after["mass"] == masses_of(after["element"])).all()
    assert (after["type"] == np.where(after["element"] == "Cu", 1, 2)).all()
    first, last = without.thermo[-1], md.thermo[-1]
    assert last["mc_attempted"][0] == 200  # one at a time in a small system
    assert 10 < last["mc_accepted"][0] < 200
    places = after["element"][mask] if held else after["element"]
    nickel = int((places == "Ni").sum())
    assert last["mc_n_Ni"][0] == nickel and last["mc_n_Cu"][0] == len(places) - nickel
    acting = _EVEN["Ni"] - 2.0 * (nickel / len(places) - 0.4)
    assert last["mc_mu_Ni"][0] == pytest.approx(acting, abs=1e-12)
    change = last["potential_energy"][0] - first["potential_energy"][0]
    assert change == pytest.approx(last["mc_energy"][0], abs=1e-10)
    assert last["potential_energy"][0] == pytest.approx(
        potential.compute(after).energy, abs=1e-10
    )
    assert twice_kinetic(after) == pytest.approx(twice_kinetic(before), rel=1e-12)
    if held:
        np.testing.assert_allclose(
            after["mass"][:, None] * after["velocities"] ** 2,
            before["mass"][:, None] * before["velocities"] ** 2,
        )
        return
    assert abs(after["mass"] @ after["velocities"]).max() < 1e-10
    new = dynamics(after, potential)
    new.run(20, ensemble="nve")
    md.run(20, ensemble="nve")
    d = after.box.minimum_image(md.system["positions"] - new.system["positions"])
    assert abs(d).max() < 1e-11
    assert md.thermo["mc_energy"].is_null().to_list() == [False, False, True]


def test_the_energy_of_a_run(potential):
    """At constant energy the total energy changes by the changes alone, to the
    error of the integrator, and the momentum stays zero."""
    md = dynamics(alloy(), potential)
    md.run(400, ensemble="nve")
    start = md.thermo["total_energy"][-1]
    changes = ChangeElements(
        every=4, changes=20, chemical_potentials=_EVEN, temperature=900.0, seed=1,
        name="mc",
    )  # fmt: skip
    md.run(400, ensemble="nve", thermo=4, controls=changes)
    thermo = md.thermo.drop_nulls("mc_energy")
    changed = thermo["total_energy"].to_numpy() - start
    added = thermo["mc_energy"].to_numpy()
    assert thermo["mc_attempted"].to_list() == list(range(20, 2001, 20))
    assert thermo["mc_n_Ni"].dtype.is_integer()
    assert abs(added).max() > 5.0
    assert abs(changed - added).max() < 0.02 * abs(added).max()
    atoms = md.system
    assert abs(atoms["mass"] @ atoms["velocities"]).max() < 1e-9


def statistics(potential, steps, mu=None, *, ensemble="nve", **held):
    """The kinetic energy of each element over its exact value, and the
    fraction of copper, 64, beside nickel, 16: the means and their standard
    errors. mu: by default that which makes both alike in an ideal solution,
    where the numbers are in proportion to m^(3/2) exp(mu / kT)."""
    temperature = 900.0
    kt = BOLTZMANN * temperature
    if mu is None:
        mu = {"Cu": 0.0, "Ni": 1.5 * kt * math.log(64.0 / 16.0)}
    system = alloy(2, seed=3)
    md = dynamics(system, potential)
    md.velocities(temperature if ensemble == "nvt" else 2 * temperature, seed=3)
    changes = ChangeElements(
        every=4,
        changes=16,
        chemical_potentials=mu,
        temperature=temperature,
        seed=3,
        **held,
    )
    options = {"ensemble": ensemble, "controls": [changes]}
    if ensemble == "nvt":
        options |= {"temperature": temperature}
    md.run(steps // 5, **options)
    out = []
    for frame in md.iterate(steps, save_every=10, **options):
        m, copper = frame["mass"], frame["element"] == "Cu"
        k = 0.5 * m * (frame["velocities"] ** 2).sum(axis=1) * AMU_A2_PER_PS2_TO_EV
        # at no total momentum, 3/2 kT (1 - m / M) an atom
        exact = 1.5 * kt * (1.0 - m / m.sum())
        out.append(
            [k[copper].sum(), exact[copper].sum(), k[~copper].sum(),
             exact[~copper].sum(), copper.mean()]
        )  # fmt: skip
    blocks = np.array([b.mean(axis=0) for b in np.array_split(np.array(out), 10)])
    each = np.stack(
        [blocks[:, 0] / blocks[:, 1], blocks[:, 2] / blocks[:, 3], blocks[:, 4]], axis=1
    )
    return each.mean(axis=0), each.std(axis=0, ddof=1) / math.sqrt(10)


@pytest.fixture(scope="module")
def alike(tmp_path_factory):
    """Copper and nickel, both with the functions of copper."""
    folder = tmp_path_factory.mktemp("alike")
    write_setfl(folder / "one", elements=("Cu",))
    lines = (folder / "one").read_text().split("\n")
    head, element, rest = lines[:5], lines[5], [x for x in lines[6:] if x]
    counts = np.cumsum([len(x.split()) for x in rest])
    end = int(np.searchsorted(counts, 2000)) + 1  # of the embedding and the density
    own, pairs = rest[:end], rest[end:]
    head[3] = "2 Cu Ni"
    text = [*head, element, *own, element, *own, *pairs, *pairs, *pairs]
    (folder / "two").write_text("\n".join(text) + "\n")
    return EAM(folder / "two")


def test_the_velocities_of_the_new_masses(potential, monkeypatch):
    """The changes are the only thermostat of a run at constant energy: each
    element has their temperature. With the velocities as they were, a wrong
    rule, the atoms heat up without bound."""
    held = {"fractions": {"Cu": 0.5}, "stiffness": 5.0}  # so that both stay
    right, error = statistics(potential, 12000, _EVEN, **held)
    print("kinetic energies over the exact, fraction of copper:", right, error)
    assert abs(right[:2] - 1.0).max() < 0.1
    assert error.max() < 0.05 and 0.2 < right[2] < 0.8

    def left(self, masses, free, elements):
        self._masses = masses
        self._v = self._v - (masses @ self._v) / masses.sum()  # else it flies away

    monkeypatch.setattr(_integrator._HostAtoms, "change", left)
    wrong, _ = statistics(potential, 100, _EVEN, **held)
    print("velocities left as they were:", wrong)
    assert wrong[:2].min() > 1.2 and wrong[:2].max() > 1.5


def test_beside_a_thermostat(alike):
    """Atoms alike in energy, an ideal solution: the fraction is that of the
    masses."""
    right, error = statistics(alike, 12000, ensemble="nvt")
    print("kinetic energies over the exact, fraction of copper:", right, error)
    assert (abs(right - [1.0, 1.0, 0.5]) < 5 * error + [0.02, 0.02, 0.0]).all()
    assert error.max() < 0.03


def test_the_temperature_of_the_changes(potential, monkeypatch):
    """That of the thermostat at the step, or its own, both along a ramp."""
    from mdapy.simulation.monte_carlo import _semi_grand

    seen = []
    advance = _semi_grand._Changes.advance

    def watched(self, chain, batches, temperature, *rest):
        seen.append((batches, temperature))
        return advance(self, chain, batches, temperature, *rest)

    monkeypatch.setattr(_semi_grand._Changes, "advance", watched)
    md = dynamics(alloy(), potential)
    given = {"changes": 7, "chemical_potentials": _EVEN}
    follow = ChangeElements(every=5, **given)
    md.run(20, ensemble="nvt", temperature=(400.0, 800.0), controls=[follow])
    assert seen == [(7, pytest.approx(t)) for t in (500.0, 600.0, 700.0, 800.0)]
    seen.clear()
    own = ChangeElements(every=10, temperature=(300.0, 500.0), **given)
    md.run(23, ensemble="nph", pressure=0.0, controls=[own])
    assert [t for _, t in seen] == pytest.approx([300 + 2000 / 23, 300 + 4000 / 23])


@pytest.mark.parametrize("swaps", [False, True])
def test_threads_and_restarts(potential, tmp_path, swaps):
    """The same run for any number of threads; and a run that goes on from a
    restart file in its middle as one that did not stop, to the rounding of
    the forces; beside swaps, and with a fraction held."""
    controls = [
        Deform(xx=1e-3),
        ChangeElements(
            every=7, changes=30, chemical_potentials=_EVEN, fractions={"Cu": 0.7},
            stiffness=0.5, seed=6, name="mc",
        ),
    ]  # fmt: skip
    if swaps:
        controls.append(SwapAtoms(every=7, swaps=30, seed=6, name="sw"))
    options = {
        "ensemble": "nvt", "temperature": 700.0, "thermostat": "langevin", "seed": 2,
        "keep_momentum": True, "thermo": 20, "controls": controls,
    }  # fmt: skip
    whole = {}
    for threads in (1, 3):
        with num_threads(threads):
            md = dynamics(alloy(), potential)
            md.run(60, **options)
        whole[threads] = md
    one, other = whole[1].system, whole[3].system
    assert one.table.equals(other.table)
    assert whole[1].thermo.equals(whole[3].thermo)
    path = tmp_path / "md.restart"
    stopped = dynamics(alloy(), potential)
    frames = stopped.iterate(
        60, save_every=20, restart=path, restart_every=40, **options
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
    for name in [c for c in b.columns if c.startswith(("mc_", "sw_"))]:
        assert a[name][0] == pytest.approx(b[name][0], abs=1e-8)


def test_seeds_go_on_over_runs(potential):
    """Two runs with a seed draw what one draws; without a seed, others."""

    def of(parts, seed):
        md = dynamics(alloy(), potential)
        for steps in parts:
            md.run(steps, ensemble="nve", controls=[
                ChangeElements(every=5, changes=50, chemical_potentials=_EVEN,
                               temperature=900.0, seed=seed)
            ])  # fmt: skip
        return md.system["element"]

    assert (of((20,), 3) == of((10, 10), 3)).all()
    assert (of((20,), 3) != of((20,), 4)).any()
    assert (of((20,), None) != of((20,), None)).any()


def test_elements_that_vanish_and_return():
    """A MIRAP model with cutoffs that depend on the elements, whose species
    are counted among the elements there are: an element that none has at the
    start comes, one vanishes and returns, and the swaps beside go on with the
    elements there are then."""
    model = MIRAP(FILES / "per_type_cutoffs.txt")
    system = three_elements((3, 3, 3), seed=2)
    kinds = np.where(system["element"] == "Cr", "Cr", "Co")
    system = system.with_columns(element=kinds)
    md = MolecularDynamics(system, model, timestep=0.0005)
    swaps = SwapAtoms(every=1, swaps=50, temperature=3000.0, seed=1, name="sw")
    cobalt = [(kinds == "Co").sum()]
    full = [
        model.compute(
            system.with_columns(element=np.where(kinds == "Co", e, kinds))
        ).energy
        for e in ("Co", "Ni")
    ]
    even = (full[1] - full[0]) / cobalt[0]  # eV an atom
    rounds = (
        {"Co": 0.0, "Ni": 100.0}, {"Co": 100.0, "Ni": 0.0}, {"Co": 0.0, "Ni": even}
    )  # fmt: skip
    for potentials in rounds:
        changes = ChangeElements(
            every=1, changes=600, chemical_potentials=potentials, temperature=3000.0,
            seed=5, name="mc",
        )  # fmt: skip
        md.run(3, ensemble="nve", controls=[changes, swaps])
        state, last = md.system, md.thermo[-1]
        elements = state["element"]
        assert last["potential_energy"][0] == pytest.approx(
            model.compute(state).energy, abs=1e-8
        )
        assert (elements == "Cr").sum() == (kinds == "Cr").sum()
        cobalt.append(last["mc_n_Co"][0])
        assert cobalt[-1] == (elements == "Co").sum()
        assert last["sw_accepted"][0] > 0
    assert cobalt[1] == 0 and cobalt[2] == cobalt[0] and 0 < cobalt[3] < cobalt[0]
    assert (elements != kinds).sum() > 10
    # one element alone: nothing trades places until the changes bring another
    alone = system.with_columns(element="Co")
    md = MolecularDynamics(alone, model, timestep=0.0005)
    with pytest.raises(InvalidParameter, match="two elements"):
        md.run(1, ensemble="nve", controls=[swaps])
    md.run(3, ensemble="nve", controls=[changes, swaps])
    assert md.thermo["sw_attempted"][-1] > 0


def test_the_log_names_the_changes(potential):
    stream = io.StringIO()
    md = dynamics(alloy(), potential, log=stream)
    control = ChangeElements(
        **_GIVEN, fractions={"Ni": 0.5}, stiffness=2, temperature=(300, 400)
    )
    md.run(2, ensemble="nvt", temperature=300, controls=[control])
    text = (
        "ChangeElements(every atom, every=1, changes=200, chemical_potentials="
        "{'Cu': 0.0, 'Ni': 0.27}, fractions={'Ni': 0.5}, stiffness=2.0, "
        "temperature=300.0 to 400.0 K, seed=None, name=None)"
    )
    assert text in stream.getvalue() and repr(control) == text
    control = repr(ChangeElements(**_GIVEN, mask=np.ones(3, dtype=bool)))
    assert "(3 atoms, " in control and "fractions=None, stiffness=None" in control


@pytest.mark.parametrize(
    "options, message",
    [
        ({"every": 0}, "every must be a positive integer"),
        ({"changes": 1.5}, "changes must be a positive integer"),
        ({"chemical_potentials": {"Cu": 0.0}}, "at least two"),
        ({"fractions": {"Cu": 0.5}}, "need a stiffness"),
        ({"stiffness": 0.5}, "needs the fractions"),
        ({"seed": 0}, "seed must be a positive integer"),
        ({"temperature": 0.0}, "temperature must be positive"),
        ({"mask": [1, 0]}, "bool mask"),
        ({"name": "a b"}, "name must be a word"),
    ],
)
def test_invalid_options(options, message):
    with pytest.raises(InvalidParameter, match=message):
        ChangeElements(**(_GIVEN | options))


def test_refusals(potential):
    system = alloy()
    n = len(system)
    changes = ChangeElements(**_GIVEN, temperature=300.0, name="mc")
    some = np.zeros(n, dtype=bool)
    some[:4] = True
    grid = np.array([1.0, 1e4])
    stopping = ElectronicStopping({"Cu": (grid, grid), "Ni": (grid, grid)})
    electrons = TwoTemperature((1, 1, 1), 1e5, 100.0, 1e17, temperature=300.0)
    md = dynamics(system, potential)

    def refused(message, controls, md=md, error=InvalidParameter, **options):
        options = {"ensemble": "nve"} | options
        with pytest.raises(error, match=message):
            md.run(1, controls=controls, **options)

    def given(**options):
        return ChangeElements(**(_GIVEN | {"temperature": 300.0} | options))

    refused("one ChangeElements", [changes, changes])
    refused("two controls are named", [Move(some, (0, 0, 0), name="mc"), changes])
    refused("one value for each", [given(mask=np.ones(3, dtype=bool))])
    deposit = Deposit("Cu", every=10, energy=1.0)
    for other in (Switch(None), stopping, electrons, deposit):
        refused("is not supported", [other, changes])
    for other in (Hold(some), Move(some, (0, 0, 0))):
        refused("held or moved do not change", [other, changes])
    bare = ChangeElements(**_GIVEN)
    refused("temperature with nve", [bare])
    refused("temperature with nph", [bare], ensemble="nph", pressure=0.0)
    refused("which nphug does not hold", [changes], ensemble="nphug", pressure=1.0)
    gold = given(chemical_potentials={"Cu": 0.0, "Au": 0.0})
    refused("no parameters for", [gold])
    refused("no atom of", [given(mask=np.zeros(n, dtype=bool))])
    movable = system.with_columns(movable=np.repeat(~some[:, None], 3, axis=1))
    refused("do not move freely", [changes], dynamics(movable, potential))
    pairs = LennardJones([0.1, 2.3], 5.0)
    refused("an EAM, a NEP or a MIRAP", [changes], dynamics(system, pairs))
    refused("no controls", [changes], dynamics(system, potential, beads=2))
    # the refused runs left nothing behind
    md.run(1, ensemble="nve")
    assert (md.system["element"] == system["element"]).all()
    replicas = ParallelTempering(system, potential, [300.0, 400.0], timestep=0.002)
    with pytest.raises(InvalidParameter, match="does not take a ChangeElements"):
        replicas.run(1, controls=[changes])


def test_refused_with_magnetic_moments(potential):
    system = alloy()
    system = system.with_columns(magmoms=np.tile([0.0, 0.0, 2.0], (len(system), 1)))
    model = Overlay([potential, SpinHamiltonian((0.01, 0.5, 2.5), 4.0)])
    changes = ChangeElements(**_GIVEN, temperature=300.0)
    with pytest.raises(InvalidParameter, match="magnetic moments is not supported"):
        dynamics(system, model).run(1, ensemble="nve", controls=[changes])


def test_refused_on_several_processes(potential, monkeypatch):
    def task(rank):
        md = dynamics(alloy(5), potential)
        changes = ChangeElements(**_GIVEN, temperature=300.0)
        with pytest.raises(InvalidParameter, match="in one process, not under MPI"):
            md.run(1, ensemble="nve", controls=[changes])
        return True

    assert processes.run(2, task, monkeypatch) == [True, True]


def test_refused_in_lammps():
    """The message says how types change there."""
    pytest.importorskip("lammps")
    lj = LAMMPS("pair_style lj/cut 5.0\npair_coeff * * 0.1 2.3", ["Cu", "Ni"])
    changes = ChangeElements(**_GIVEN, temperature=300.0)
    with dynamics(alloy().drop("mass"), lj) as md:
        with pytest.raises(InvalidParameter, match="sgcmc"):
            md.run(1, ensemble="nve", controls=[changes])


def test_what_the_gpu_part_is_given(monkeypatch):
    """The atoms go to the chain of swaps that holds them, the species and the mask
    to the changes, which begin anew with them; the rest is that of the changes."""
    calls = []

    class Chain:
        energy = "the energy of the chain"

        def place(self, *given):
            calls.append(("place", *given))

        def place_atoms(self, *given):
            calls.append(("place_atoms", *given))

    class ChangeChain:
        size, numbers, members = 64, [3, 5], [0, 1]

        def __init__(self, chain, indices):
            calls.append(("made", chain, indices))

        def run(self):
            return "changed"

        def start(self, *given):
            calls.append(("start", *given))

    part = type("Part", (), {"ChangeChain": ChangeChain})
    monkeypatch.setattr(_gpu, "cuda", lambda: part)
    chain = Chain()
    changes = _gpu.Changes(chain, (0, 1))
    changes.place("species", "pairs", "mask")
    changes.place_atoms("atoms", "list", ("box", "origin"), "species", None)
    assert calls == [
        ("made", chain, [0, 1]),
        ("place", "species", "pairs", "mask"),
        ("start", "species", "mask"),
        ("place_atoms", "atoms", "list", "box", "origin", "species", None),
        ("start", "species", None),
    ]
    assert changes.energy == chain.energy and changes.run() == "changed"
    assert changes.size == 64
    changes.size = 32
    assert changes.size == 32
    assert changes.numbers == [3, 5] and changes.members == [0, 1]
