# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The random numbers of a seed that was given are one sequence over the
runs of a MolecularDynamics: a run in two parts is the run, bit for bit, for
the Langevin thermostat, baths and path integrals, on the processor, on the
stand-in for the GPU and on processes; through a restart file written between
the parts or in the second; after a run that was refused; and without a seed
every run draws its own."""

import numpy as np
import pytest

from mdapy.build import build_crystal
from mdapy.calculators import EAM, _gpu
from mdapy.errors import InvalidParameter
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import ElectronicStopping, Langevin
from simulation import processes

from calculators.gpu_stand_in import stand_in

STEPS, FIRST = 40, 14


def copper(device, beads=1):
    """Copper, its potential on a device, and the dynamics of them at 300 K,
    of the velocities of a seed."""
    crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3))
    potential = EAM.zhou(["Cu"], device=device)
    md = MolecularDynamics(crystal, potential, timestep=0.002, beads=beads)
    md.velocities(300, seed=1)
    return md, potential


def baths(md, part):
    # two baths of one seed, each on its atoms, and one of another
    third = np.arange(len(md.system)) % 3
    return {
        "controls": [
            Langevin(third == 0, 300.0, damping=0.1, seed=9),
            Langevin(third == 1, 600.0, damping=0.1, seed=9),
            Langevin(third == 2, 500.0, damping=0.2, seed=8),
        ]
    }


def thermostat(**more):
    def options(md, part):
        return {"ensemble": "nvt", "temperature": 400, "thermostat": "langevin",
                "seed": 5, **more}  # fmt: skip

    return options


# what makes the dynamics on a device, and the options of a part of its run
CASES = {
    "langevin": (copper, thermostat()),
    "langevin momentum": (copper, thermostat(keep_momentum=True)),
    "baths": (copper, baths),
    "path integrals": (lambda device: copper(device, beads=4), thermostat()),
}
ON_DEVICE = [name for name in CASES if name != "path integrals"]


def state(md):
    """What the atoms are at."""
    system = md.system
    return {name: system[name] for name in ("positions", "velocities")}


def in_parts(case, device, parts):
    make, options = CASES[case]
    with make(device)[0] as md:
        for part, steps in enumerate(parts):
            md.run(steps, thermo=steps, **options(md, part))
        return state(md)


def equal(a, b, atol=0.0):
    assert a.keys() == b.keys()
    for name in a:
        if atol:
            np.testing.assert_allclose(a[name], b[name], rtol=0, atol=atol)
        else:
            np.testing.assert_array_equal(a[name], b[name], err_msg=name)


@pytest.mark.parametrize("case", list(CASES))
def test_a_run_in_parts_is_the_run(case):
    whole = in_parts(case, "cpu", (STEPS,))
    equal(in_parts(case, "cpu", (FIRST, STEPS - FIRST)), whole)
    equal(in_parts(case, "cpu", (FIRST, 9, STEPS - FIRST - 9)), whole)
    twice = in_parts(case, "cpu", (STEPS // 2, STEPS // 2))
    equal(twice, whole)


@pytest.mark.parametrize("case", ON_DEVICE)
def test_a_run_in_parts_on_the_device_is_the_run(monkeypatch, case):
    monkeypatch.setattr(_gpu, "cuda", stand_in)
    whole = in_parts(case, "cuda", (STEPS,))
    equal(in_parts(case, "cuda", (FIRST, STEPS - FIRST)), whole)


@pytest.mark.parametrize("case", ["langevin", "baths"])
def test_a_run_in_parts_on_processes_is_the_run(monkeypatch, case):
    whole = in_parts(case, "cpu", (STEPS,))
    for split in processes.run(
        2, lambda rank: in_parts(case, "cpu", (FIRST, STEPS - FIRST)), monkeypatch
    ):
        equal(split, whole, atol=1e-9)  # the sums of the processes round


@pytest.mark.parametrize("case", list(CASES))
def test_a_restart_in_the_second_part_goes_on_in_the_sequence(tmp_path, case):
    """The run stopped in its second part and finished from the file, and the
    file written between the parts: the run, to the rounding of forces whose
    neighbor lists are built again."""
    make, options = CASES[case]
    whole = in_parts(case, "cpu", (STEPS,))
    path, between = tmp_path / "md.restart", tmp_path / "between.restart"
    rest = STEPS - FIRST
    md, potential = make("cpu")
    with md:
        md.run(FIRST, **options(md, 0))
        md.save(between)
        frames = md.iterate(
            rest, save_every=10, restart=path, restart_every=10, **options(md, 1)
        )
        for frame in frames:
            if frame.info["timestep"] >= FIRST + 20:
                break
        frames.close()
    again = MolecularDynamics.load(path, potential)
    assert again.step == FIRST + 10
    again.resume()
    equal(state(again), whole, atol=1e-11)
    again = MolecularDynamics.load(between, potential)
    assert again.step == FIRST
    again.run(rest, **options(again, 1))
    equal(state(again), whole, atol=1e-11)


def test_a_restart_on_the_device_goes_on_in_the_sequence(monkeypatch, tmp_path):
    monkeypatch.setattr(_gpu, "cuda", stand_in)
    make, options = CASES["baths"]
    whole = in_parts("baths", "cuda", (STEPS,))
    path = tmp_path / "md.restart"
    md, potential = make("cuda")
    with md:
        md.run(FIRST, **options(md, 0))
        md.save(path)
    again = MolecularDynamics.load(path, potential)
    again.run(STEPS - FIRST, **options(again, 1))
    equal(state(again), whole, atol=1e-11)


@pytest.mark.parametrize("case", ["langevin", "baths", "path integrals"])
def test_a_run_that_was_refused_leaves_the_sequence(case):
    make, options = CASES[case]
    whole = in_parts(case, "cpu", (STEPS,))
    with make("cpu")[0] as md:
        md.run(FIRST, **options(md, 0))
        refused = options(md, 1)
        # no table for copper: refused after the baths took their seeds
        stopping = ElectronicStopping({"Al": ([1.0, 2.0], [0.1, 0.2])})
        refused["controls"] = [*refused.get("controls", ()), stopping]
        with pytest.raises(InvalidParameter):
            md.run(5, **refused)
        md.run(STEPS - FIRST, **options(md, 1))
        equal(state(md), whole)


def test_another_seed_starts_its_own_sequence():
    """A seed that comes in a later run starts at its first numbers, as in
    a run of its own, and the seed of the first run goes on after it."""

    def run(md, steps, seed):
        md.run(steps, ensemble="nvt", temperature=400, thermostat="langevin",
               seed=seed)  # fmt: skip

    with copper("cpu")[0] as md:
        run(md, 10, 5)
        middle = md.system
        run(md, 10, 6)
        after = md.system
        run(md, 10, 5)
        end = state(md)
    with MolecularDynamics(middle, EAM.zhou(["Cu"]), timestep=0.002) as md:
        run(md, 10, 6)  # the first numbers of the seed 6
        np.testing.assert_allclose(
            md.system["velocities"], after["velocities"], rtol=0, atol=1e-11
        )
    with copper("cpu")[0] as md:
        run(md, 10, 5)
        run(md, 10, 6)
        run(md, 10, 6)  # further numbers of 6, not those 5 would draw now
        assert np.abs(state(md)["velocities"] - end["velocities"]).max() > 1e-3


@pytest.mark.parametrize("case", ["langevin", "baths"])
def test_without_a_seed_every_run_draws_its_own(case):
    make, options = CASES[case]

    def unseeded(md, part):
        chosen = options(md, part)
        if "seed" in chosen:
            return {**chosen, "seed": None}
        for control in chosen["controls"]:
            control.seed = None
        return chosen

    ends = []
    for _ in range(2):
        with make("cpu")[0] as md:
            md.run(10, **unseeded(md, 0))
            md.run(10, **unseeded(md, 1))
            ends.append(state(md)["velocities"])
    assert np.abs(ends[0] - ends[1]).max() > 1e-3
