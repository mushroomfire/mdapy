# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The image flags of the atoms go on from those of the starting system, so
that the unwrapped positions are continuous over runs joined, in MDAPY, in
LAMMPS, with beads and over a restart."""

import numpy as np
import pytest

import mdapy
from mdapy.analysis import MeanSquaredDisplacement
from mdapy.build import build_crystal
from mdapy.calculators import EAM, LAMMPS, LennardJones
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Deposit
from mdapy.transform import unwrap

SPEED = np.array([40.0, -30.0, 20.0])  # Å/ps


@pytest.fixture(scope="module")
def setfl(tmp_path_factory):
    path = tmp_path_factory.mktemp("eam") / "cu.eam.alloy"
    EAM.zhou(["Cu"]).write(path)
    return path


def potential_of(engine, setfl):
    if engine == "lammps":
        pytest.importorskip("lammps")
        return LAMMPS(f"pair_style eam/alloy\npair_coeff * * {setfl} Cu", ["Cu"])
    return EAM.zhou(["Cu"])


def drifting(swapped=False):
    """A crystal at rest that drifts, in a box whose vectors may be the other
    way round."""
    crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 4, 5))
    if swapped:
        crystal = crystal.with_box(
            mdapy.Box(crystal.box.matrix[[1, 0, 2]], origin=crystal.box.origin)
        )
    return crystal.with_columns(velocities=np.tile(SPEED, (len(crystal), 1)))


@pytest.mark.parametrize("swapped", [False, True])
@pytest.mark.parametrize("engine", ["mdapy", "lammps"])
def test_runs_joined(setfl, engine, swapped):
    """Each run from the end of the last: the crystal moves at its speed, and
    the mean squared displacement of the frames joined is that of the drift."""
    system, potential = drifting(swapped), potential_of(engine, setfl)
    frames, start = [], system["positions"]
    for _ in range(3):
        with MolecularDynamics(system, potential, timestep=0.002) as md:
            md.run(200, save_every=100, thermo=200)
            frames += md.frames[bool(frames) :]
            system = md.system
    assert np.abs(system["image"]).max() >= 3
    for k, frame in enumerate(frames):
        np.testing.assert_allclose(
            unwrap(frame)["positions"], start + 0.2 * k * SPEED, atol=1e-6
        )
    msd = MeanSquaredDisplacement(window=False).compute(frames).msd
    np.testing.assert_allclose(msd, (0.2 * np.arange(7)) ** 2 * (SPEED @ SPEED))


def test_more_boxes_than_the_flags_of_lammps_hold():
    """740 boxes in a run, where LAMMPS counts to 512 and goes on from -512, and
    as many in the next."""
    pytest.importorskip("lammps")
    atom = mdapy.System([[1.0, 1, 1]], mdapy.Box(4.0), elements="Cu")
    pair = LAMMPS("pair_style lj/cut 1.0\npair_coeff * * 0.1 0.9", ["Cu"])
    fast = atom.with_columns(velocities=[[1000.0, 0, -900]])
    with MolecularDynamics(fast, pair, timestep=0.001) as md:
        for time in (2.96, 5.92):
            md.run(2960, thermo=100)
            np.testing.assert_allclose(
                unwrap(md.system)["positions"],
                [[1 + 1000 * time, 1, 1 - 900 * time]],
                atol=1e-6,
            )


@pytest.mark.parametrize("engine", ["mdapy", "lammps"])
def test_atoms_that_start_outside_the_box(setfl, engine):
    """The first wrap counts: at the start the atoms are where they were."""
    system = drifting()
    away = np.random.default_rng(0).integers(-3, 4, (len(system), 3))
    flags = np.random.default_rng(1).integers(-3, 4, (len(system), 3))
    places = system["positions"] + (away - flags) @ system.box.matrix
    outside = system.with_columns(positions=places, image=flags)
    with MolecularDynamics(outside, potential_of(engine, setfl)) as md:
        md.run(0)
        after = md.system
    np.testing.assert_allclose(
        unwrap(after)["positions"], unwrap(outside)["positions"], atol=1e-9
    )
    np.testing.assert_allclose(
        after["positions"], system.box.wrap(after["positions"])[0], atol=1e-9
    )


def test_path_integrals():
    system = mdapy.System([[5.0, 5, 5]], mdapy.Box(10.0), elements="H").with_columns(
        velocities=[[40.0, 0, 0]], image=[[2, 0, -1]]
    )
    with MolecularDynamics(system, LennardJones({"H": (0.0, 1.0)}, 3.0), beads=4) as md:
        md.run(500, temperature=300)
        after = md.system
        beads = md.beads
    np.testing.assert_allclose(unwrap(after)["positions"], [[45.0, 5, -5]], atol=1e-9)
    assert len(beads) == 4
    for bead in beads:
        assert bead["image"].tolist() == after["image"].tolist()


def test_over_a_restart_and_beside_arrivals(tmp_path):
    """A restart keeps the flags, and atoms that arrive start without."""
    slab = build_crystal("fcc", 3.615, elements="Cu", repeat=(4, 4, 3))
    matrix = slab.box.matrix.copy()
    matrix[2, 2] = 40.0
    slab = slab.with_box(mdapy.Box(matrix, pbc=[True, True, False]))
    flags = np.tile([3, -2, 0], (len(slab), 1))
    slab = slab.with_columns(image=flags)
    copper = EAM.zhou(["Cu"])
    arrivals = Deposit("Cu", every=20, energy=1.0, position=30.0, seed=1)
    path = tmp_path / "md.restart"
    with MolecularDynamics(slab, copper, timestep=0.002) as md:
        md.run(50, controls=[arrivals], restart=path)
        end = md.system
    n = len(slab)
    assert len(end) > n
    np.testing.assert_array_equal(end["image"][:n].mean(axis=0).round(), [3, -2, 0])
    assert np.abs(end["image"][n:]).max() <= 1
    with MolecularDynamics.load(path, copper) as md:
        np.testing.assert_array_equal(md.system["image"], end["image"])
