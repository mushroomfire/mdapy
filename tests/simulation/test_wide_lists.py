# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Between two builds of its neighbor list, MDAPY's dynamics gives MDAPY's
potentials the list with its skin as it is, and they pass over the pairs
beyond their cutoffs: the runs are those of a list of the pairs within the
cutoff at each step, to the last bit, the pairs being summed in the same
order. Other calculators are given those pairs."""

import dataclasses

import numpy as np
import pytest

import mdapy
from mdapy.calculators import EAM, LennardJones, Morse, Overlay
from mdapy.calculators._base import WITHOUT_ENERGY, WITHOUT_VIRIAL, Calculator
from mdapy.simulation import MolecularDynamics, minimize
from simulation.test_domain import copper, potentials


def run(system, potential, steps=60):
    with MolecularDynamics(system, potential, timestep=0.002) as md:
        md.velocities(900, seed=1)
        md.run(steps, ensemble="nvt", temperature=900, thermo=20)
        return md.system, md.thermo


@pytest.mark.parametrize(
    "name", ["EAM", "Lennard-Jones", "ADP", "MEAM", "NEP", "Tersoff",
             "Stillinger-Weber", "Morse", "Uhlenbeck-Ford"]
)  # fmt: skip
def test_the_runs_of_the_list_with_its_skin_are_those_of_the_pairs(
    monkeypatch, tmp_path, name
):
    if name == "EAM":
        potential, system = EAM.zhou(["Cu"]), copper(5)
    elif name == "Lennard-Jones":
        potential, system = LennardJones({"Cu": (0.4, 2.3)}, 5.0), copper(5)
    else:
        potential, system = potentials(tmp_path)[name]
    assert type(potential)._takes_wider_lists
    a, ta = run(system, potential)
    monkeypatch.setattr(type(potential), "_takes_wider_lists", False)
    b, tb = run(system, potential)
    np.testing.assert_array_equal(a["positions"], b["positions"])
    np.testing.assert_array_equal(a["velocities"], b["velocities"])
    assert ta.equals(tb)


@pytest.mark.parametrize("name", ["EAM", "Tersoff"])
@pytest.mark.filterwarnings("ignore:the minimization stopped at max_steps")
def test_so_are_the_minimizations(monkeypatch, tmp_path, name):
    if name == "EAM":
        potential, system = EAM.zhou(["Cu"]), copper(4)
        rng = np.random.default_rng(3)
        system = system.with_columns(
            positions=system["positions"] + rng.normal(0, 0.1, (len(system), 3))
        )
    else:
        potential, system = potentials(tmp_path)[name]
    a = minimize(system, potential, max_force=1e-6, cell="axes")
    monkeypatch.setattr(type(potential), "_takes_wider_lists", False)
    b = minimize(system, potential, max_force=1e-6, cell="axes")
    assert a.steps == b.steps and a.steps > 10
    np.testing.assert_array_equal(a.system["positions"], b.system["positions"])
    np.testing.assert_array_equal(a.system.box.matrix, b.system.box.matrix)


def test_other_calculators_get_the_pairs_within_their_cutoff():
    """A calculator that would count the pairs beyond its cutoff."""
    eam = EAM.zhou(["Cu"])
    seen = []

    class Counting(Calculator):
        cutoff = eam.cutoff
        implemented = eam.implemented

        def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
            seen.append(float(neighbors.distances.max()))
            return eam.compute(system, properties, neighbors=neighbors)

    with MolecularDynamics(copper(5), Counting(), timestep=0.002) as md:
        md.velocities(900, seed=1)
        md.run(30)
    assert len(seen) == 31 and max(seen) < eam.cutoff


@pytest.mark.parametrize("name", ["EAM", "Lennard-Jones", "ADP", "MEAM"])
def test_the_virial_left_out(tmp_path, name):
    """At the steps that need no pressure the dynamics asks for no virial:
    the same forces and energy without it."""
    if name == "EAM":
        potential, system = EAM.zhou(["Cu"]), copper(4)
    elif name == "Lennard-Jones":
        potential, system = LennardJones({"Cu": (0.4, 2.3)}, 5.0), copper(4)
    else:
        potential, system = potentials(tmp_path)[name]
    full = potential.compute(system, ("energy", "forces", "virial"))
    bare = potential.compute(system, ("energy", "forces", "virial", WITHOUT_VIRIAL))
    assert bare.virial is None and bare.atomic_virials is None
    assert full.virial is not None and bare.energy == full.energy
    np.testing.assert_array_equal(bare.forces, full.forces)


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("name", ["Lennard-Jones", "Morse", "EAM", "Overlay"])
def test_the_energy_left_out(name, threads):
    """At the steps that record none the dynamics asks for no energy: the same
    forces and virial without it."""
    lj = LennardJones({"Cu": (0.4, 2.3)}, 5.0)
    morse = Morse({"Cu": (0.3429, 1.3588, 2.866)}, 5.5)
    potential = {
        "Lennard-Jones": lj,
        "Morse": morse,
        "EAM": EAM.zhou(["Cu"]),
        "Overlay": Overlay([lj, morse]),
    }[name]
    system = copper(4)
    every = ("energy", "forces", "virial")
    with mdapy.num_threads(threads):
        full = potential.compute(system, every)
        bare = potential.compute(system, (*every, WITHOUT_ENERGY))
    if name != "EAM" or threads == 1:  # there they come with the forces
        assert bare.energy is None and bare.atomic_energies is None
    np.testing.assert_array_equal(bare.forces, full.forces)
    np.testing.assert_array_equal(bare.atomic_virials, full.atomic_virials)


def test_a_run_records_the_energies_of_its_steps():
    """Every step recorded or the last alone: the same energy and places, and
    atoms on one another are refused at a step that asks for no energy."""
    lj = LennardJones({"Cu": (0.4, 2.3)}, 5.0)

    def run(thermo):
        with MolecularDynamics(copper(4), lj, timestep=0.002) as md:
            md.velocities(600, seed=1)
            md.run(20, thermo=thermo)
            return md.system["positions"], md.thermo["potential_energy"].to_numpy()

    (x, every), (y, last) = run(1), run(20)
    np.testing.assert_array_equal(x, y)
    assert np.isfinite(every).all() and every[-1] == last[-1]
    system = copper(4)
    x = system["positions"].copy()
    x[1] = x[0]
    result = lj.compute(
        mdapy.System(x, system.box, elements="Cu"), ("energy", "forces", WITHOUT_ENERGY)
    )
    assert not np.isfinite(result.forces).all()


def test_a_calculator_that_adds_to_the_energy_of_another():
    """A class of the user's asks another potential with the properties it is
    asked for: it gets the energy at every step."""

    class Shifted(Calculator):
        cutoff, elements, implemented = 5.0, ("Cu",), LennardJones.implemented
        asked = []

        def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
            self.asked.append(tuple(properties))
            result = lj.compute(system, properties, neighbors=neighbors)
            return dataclasses.replace(result, energy=result.energy + 1.0)

    class Own(LennardJones):
        def compute(self, system, properties=("energy", "forces"), **options):
            result = super().compute(system, properties, **options)
            return dataclasses.replace(result, energy=result.energy + 1.0)

    lj, own = LennardJones({"Cu": (0.4, 2.3)}, 5.0), Own({"Cu": (0.4, 2.3)}, 5.0)

    def energies(potential):
        with MolecularDynamics(copper(4), potential, timestep=0.002) as md:
            md.velocities(600, seed=1)
            md.run(20, thermo=20)
            return md.thermo["potential_energy"].to_numpy()

    bare = energies(lj)
    for potential in (Shifted(), own):
        assert not potential._leaves_energy_out
        np.testing.assert_allclose(energies(potential), bare + 1.0, rtol=1e-12)
    both = Overlay([lj, Shifted()])
    assert not both._leaves_energy_out and np.isfinite(energies(both)).all()
    assert not any(WITHOUT_ENERGY in asked for asked in Shifted.asked)
    assert lj._leaves_energy_out and Overlay([lj, lj])._leaves_energy_out
