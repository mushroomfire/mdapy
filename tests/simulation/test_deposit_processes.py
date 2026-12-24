# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Atoms that arrive at a surface and leave it on many processes, against the
same run on one: the arrays of the atoms once their rows are no longer their
places, the places tried across the bricks, the grid of the bricks by the
height of the film, restarts between numbers of processes, and what is
refused. The processes are threads (processes.py); tests/mpi has real ones."""

import numpy as np
import pytest

import mdapy
from mdapy.calculators import EAM, MIRAP, LennardJones, Springs
from mdapy.elements import atomic_masses
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.simulation import MolecularDynamics, _domain
from mdapy.simulation._controls import _HeatField
from mdapy.simulation.controls import AddForce, Deposit, Hold, Langevin, Switch

from . import processes
from .test_deposit import (
    CASES,
    ZHOU,
    dynamics,
    growing,
    refused,
    restarted,
    same,
    shooting,
    slab,
    still,
    tables_equal,
)

LIMIT = 1e-7  # Å, as between the processor and the GPU


def agree(one, many, limit=LIMIT):
    """Every process has the results of one process: the system, the records
    and the atoms that left."""
    for system, thermo, gone in many:
        same(system, one[0], limit)
        np.testing.assert_array_equal(system["mass"], one[0]["mass"])
        tables_equal(thermo, one[1], 100 * limit)
        names = ["id", "element", "step"]
        assert gone.select(names).equals(one[2].select(names))
        for name in ("positions", "velocities"):
            np.testing.assert_allclose(
                np.array(gone[name].to_list()), np.array(one[2][name].to_list()),
                rtol=0, atol=10 * limit,
            )  # fmt: skip


@pytest.fixture
def grids(monkeypatch):
    """The grids of the bricks the runs of the test had."""
    seen, start = set(), _domain.Bricks.start

    def noted(self, x):
        seen.add(tuple(int(c) for c in self.counts))
        return start(self, x)

    monkeypatch.setattr(_domain.Bricks, "start", noted)
    return seen


@pytest.mark.parametrize("size", [2, 4])
@pytest.mark.parametrize("of, stop", CASES)
def test_the_run_of_one_process(tmp_path, monkeypatch, of, stop, size):
    """Whole, resumed from a restart, and the run after both: held, bathed,
    pushed and slowed atoms, an adaptive step, and an atom that leaves."""
    folders = [tmp_path / "one", tmp_path / "many"]
    for folder in folders:
        folder.mkdir()
    one = restarted(folders[0], of, stop, ZHOU)
    many = processes.run(
        size, lambda rank: restarted(folders[1], of, stop, ZHOU), monkeypatch
    )
    for system, thermo, gone, third in many:
        weighed = [s.with_columns(mass=atomic_masses(s["element"].tolist()))
                   for s in (system, one[0])]  # fmt: skip
        agree((weighed[1], *one[1:3]), [(weighed[0], thermo, gone)])
        same(third, one[3], LIMIT)


def weighed(system):
    """The system with ids and a mass of its own for each atom."""
    n = len(system)
    return system.with_columns(id=np.arange(n) + 1, mass=60.0 + 0.01 * np.arange(n))


def after_two_left(path=None):
    """The first atom of the table leaves, so that the place of every other is
    one before its row, then an atom amid the others; an arrival between, new
    velocities, a run with springs whose constants are those of each atom, and
    a restart: every use of the rows of atoms as places."""
    crystal = shooting(slab(), 23.0)
    flying = [11.0, 11.0, 15.0]
    system = weighed(mdapy.System(
        np.insert(crystal["positions"], 100, flying, axis=0), crystal.box,
        elements=["Al", *["Cu"] * 99, "Zr", *["Cu"] * (len(crystal) - 100)],
    ).with_columns(
        velocities=np.insert(crystal["velocities"], 100, [0.0, 2.0, 120.0], axis=0)
    ))  # fmt: skip
    n = len(system)
    with dynamics(system) as md:
        md.run(30, controls=[Deposit("Zr", every=50, energy=20.0, seed=4)])
        assert md.departed["id"].to_list() == [1]
        first = md.system
        md.run(20, controls=[Deposit("Al", every=50, energy=20.0, seed=5)])
        assert md.departed["id"].to_list() == [1, 101]
        between = md.system
        for s, ids in (
            (first, [*range(2, n + 2)]),
            (between, [*range(2, 101), *range(102, n + 3)]),
        ):
            assert s["id"].tolist() == ids
            old = np.array(ids) <= n
            rows = np.array(ids)[old] - 1
            np.testing.assert_array_equal(s["mass"][old], system["mass"][rows])
            assert (s["element"][old] == system["element"][rows]).all()
            assert s["element"][~old].tolist() == ["Zr", "Al"][: (~old).sum()]
        md.velocities(200, seed=3)
        given = md.system
        n = len(given)
        springs = Springs(between["positions"], 1.0 + 0.01 * np.arange(n))
        md.run(20, thermo=5, controls=[Switch(springs, name="switch")])
        if path is None:
            return (first, between, given), (md.system, md.thermo, md.departed)
        md.save(path)
    with MolecularDynamics.load(path, ZHOU) as md:
        md.run(20, thermo=5, controls=[Langevin(np.arange(n) % 2 == 0, 300.0, seed=6)])
        return (first, between, given), (md.system, md.thermo, md.departed)


@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize("size", [2, 3, 4])
def test_places_that_are_not_the_rows(tmp_path, monkeypatch, size, saved):
    paths = [tmp_path / "one", tmp_path / "many"] if saved else [None, None]
    given, one = after_two_left(paths[0])
    many = processes.run(size, lambda rank: after_two_left(paths[1]), monkeypatch)
    for systems, results in many:
        for system, expected in zip(systems, given):
            same(system, expected, LIMIT)
        agree(one, [results])


def test_the_arrays_a_restart_keeps(monkeypatch):
    """The energies and virials of the atoms, which a heat field uses, after an
    atom left: those of one process, and again after they were put back."""
    system = weighed(shooting(slab(), 23.0))

    def kept(rank=0):
        with dynamics(system) as md:
            md.run(30, controls=[Deposit("Zr", every=50, energy=20.0, seed=4)])
            frames = md.iterate(10, save_every=5, ensemble="nvt", temperature=300.0,
                                controls=[_HeatField((1e-4, 0.0, 0.0), True)])  # fmt: skip
            next(frames)
            atoms = md._MolecularDynamics__engine._Native__atoms
            first = atoms.state()
            atoms.restore(first)
            again = atoms.state()
            frames.close()
            return first, again

    one = kept()[0]
    names = ["_x", "_v", "_forces", "_masses", "_ids", "_rows",
             "_HostAtoms__virials", "_HostAtoms__energies"]  # fmt: skip
    for states in processes.run(4, kept, monkeypatch):
        for state in states:
            for name in names:
                np.testing.assert_allclose(state[name], one[name], rtol=0, atol=1e-6,
                                           err_msg=name)  # fmt: skip


def stopped(system, path, stop):
    with dynamics(system) as md:
        frames = md.iterate(60, save_every=5, restart=path, restart_every=stop,
                            thermo=5, controls=growing(system))  # fmt: skip
        for frame in frames:
            if frame.info["timestep"] > stop:
                break
        frames.close()


def resumed(path):
    with MolecularDynamics.load(path, ZHOU) as md:
        md.resume()
        return md.system, md.thermo, md.departed


@pytest.mark.parametrize("stop", [20, 40])
def test_restarts_between_numbers_of_processes(tmp_path, monkeypatch, stop):
    """Before the atom left and after, from many processes to one and to
    another number, and from one to many."""
    system = weighed(shooting(slab(), 23.0))
    with dynamics(system) as md:
        md.run(60, thermo=5, controls=growing(system))
        one = md.system, md.thermo, md.departed
    assert one[2]["id"].to_list() == [1]

    def written(size, name):
        path = tmp_path / name
        if size == 1:
            stopped(system, path, stop)
        else:
            processes.run(size, lambda rank: stopped(system, path, stop), monkeypatch)
        return path

    agree(one, [resumed(written(4, "a"))])
    for before, after in ((4, 2), (1, 4)):
        path = written(before, f"{before}{after}")
        agree(one, processes.run(after, lambda rank: resumed(path), monkeypatch))


def crowded(seed, atoms=2):
    """Atoms of a gas beside the plane near corners of the box and faces of
    the bricks, and those that arrive between them; the places tried."""
    box = still(side=24.0)[0].box
    gas = LennardJones({"Ar": (0.0, 3.0)}, 6.0)
    x = [[0.2, 0.2, 39.0], [11.9, 9.7, 41.0 - 2.0]]
    with MolecularDynamics(
        mdapy.System(np.array(x), box, elements="Ar"), gas, timestep=1e-6
    ) as md:
        md.run(1, controls=[Deposit("Ar", every=1, energy=1.0, atoms=atoms,
                                    seed=seed, position=40.0)])  # fmt: skip
        return md.system["positions"]


def test_the_places_tried_are_those_of_one_process(monkeypatch):
    """Atoms on one process keep others away from places on all; a plane
    without room stops every process with the same error."""
    tried = []
    nearest = _domain._HostAtoms._least
    monkeypatch.setattr(_domain._HostAtoms, "_least",
                        lambda self, v: tried.append(1) or nearest(self, v))  # fmt: skip
    seeds = list(range(1, 9))
    one = [crowded(seed) for seed in seeds]
    assert len(tried) > 2 * len(seeds) + 5  # places were refused
    for size in (2, 4):
        many = processes.run(
            size, lambda rank: [crowded(s) for s in seeds], monkeypatch
        )
        for found in many:
            np.testing.assert_allclose(found, one, rtol=0, atol=1e-10)

    def full(rank):
        with pytest.raises(CalculationFailed, match="the film may have grown"):
            crowded(1, atoms=12)
        return True

    assert processes.run(4, full, monkeypatch) == [True] * 4


def test_atoms_that_arrive_where_a_process_has_none(monkeypatch, grids):
    """Two clusters on a diagonal leave two of four bricks empty; many atoms
    arrive at a time, on every process."""
    cube = mdapy.build.build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3))
    x = np.concatenate([cube["positions"] + 3.0, cube["positions"] + [33.0, 33.0, 3.0]])
    box = mdapy.Box([60.0, 60.0, 30.0], pbc=(True, True, False))
    system = mdapy.System(x, box, elements="Cu").with_columns(
        mass=np.full(len(x), 63.546)
    )

    def run(rank=0):
        with dynamics(system) as md:
            md.run(30, thermo=10, controls=[Deposit("Cu", every=10, energy=5.0,
                                                    atoms=12, seed=2)])  # fmt: skip
            return md.system, md.thermo, md.departed

    empty = []
    settle = _domain.DomainAtoms.insert

    def insert(self, *args):
        empty.append(len(self._x) == 0)
        return settle(self, *args)

    monkeypatch.setattr(_domain.DomainAtoms, "insert", insert)
    agree(run(), processes.run(4, run, monkeypatch))
    assert any(empty) and grids == {(2, 2, 1)}


def test_the_grid_is_that_of_the_film(monkeypatch, grids):
    """The box is high and the film thin: no cut along z, but for a film
    thicker than it is wide, whose bricks follow it as it grows; the grid
    before where that of the film would cut the box too thin."""
    lj = LennardJones({"Cu": (0.4, 2.3)}, 4.0)

    def run(system, every):
        def task(rank=0):
            with dynamics(system, lj) as md:
                md.run(20, thermo=10, controls=[
                    Hold(system["positions"][:, 2] < 1.0),
                    Deposit("Cu", every=every, energy=10.0, seed=2,
                            position=system["positions"][:, 2].max() + 8.0)])  # fmt: skip
                return md.system, md.thermo, md.departed

        return task

    def grid_of(system, every=10):
        system = system.with_columns(mass=np.full(len(system), 63.546))
        grids.clear()
        one = run(system, every)
        agree(one(), processes.run(4, one, monkeypatch))
        return grids.copy()

    assert grid_of(slab(height=80.0)) == {(1, 1, 4), (2, 2, 1)}
    assert grid_of(slab(3, layers=12, height=80.0)) == {(1, 1, 4)}
    # cut along x, a box 7.2 Å wide would not hold the ghosts within 7.5 Å
    monkeypatch.setattr(_domain, "grid", lambda p, h, pbc: (
        (4, 1, 1) if h[2, 2] < 79.0 else (1, 1, 4)))  # fmt: skip
    lj = LennardJones({"Cu": (0.4, 2.3)}, 6.5)
    assert grid_of(slab(2, layers=12, height=80.0), every=20) == {(1, 1, 4)}


@pytest.mark.parametrize("name", ["pair", "mirap"])
def test_other_potentials(monkeypatch, name):
    """A pair potential, and MIRAP, which computes the ghosts whole and gets
    an element that was not there."""
    from calculators.test_mirap import FILES

    if name == "pair":
        potential = LennardJones(
            {("Cu", "Cu"): (0.4, 2.3), ("Al", "Al"): (0.3, 2.4),
             ("Al", "Cu"): (0.35, 2.35)}, 5.0)  # fmt: skip
        a, b = "Cu", "Al"
    else:
        potential = MIRAP(FILES / "plain.txt")
        a, b = potential.elements[-1], potential.elements[0]
    system = shooting(slab(element=a), 23.0)
    system = weighed(system.with_columns(element=[a] * len(system)))

    def run(rank=0):
        with dynamics(system, potential, timestep=0.001) as md:
            md.run(40, thermo=10, controls=[
                Deposit(b, every=20, energy=20.0, seed=3, name="film")])  # fmt: skip
            return md.system, md.thermo, md.departed

    one = run()
    assert one[2].height == 1
    agree(one, processes.run(2, run, monkeypatch))


def test_what_is_refused(tmp_path, monkeypatch):
    """GPUs of several processes, a restart there after an atom left, and ids
    that differ from process to process."""
    from mdapy.calculators import _gpu

    from calculators.gpu_stand_in import stand_in

    def ids(rank):
        system = slab()
        system = system.with_columns(id=np.arange(len(system)) + 1 + rank)
        refused("differ in the ids of the atoms", system)
        return True

    assert processes.run(2, ids, monkeypatch) == [True, True]
    monkeypatch.setattr(_gpu, "cuda", stand_in)
    gpu = EAM.zhou(["Al", "Cu", "Zr"], device="cuda", precision="double")

    def on_gpus(rank):
        refused("one GPU, or on several processes with the potential on the processor",
                slab(), gpu)  # fmt: skip
        return True

    assert processes.run(2, on_gpus, monkeypatch) == [True, True]

    def go_on(rank):
        with MolecularDynamics.load(path, gpu) as md:
            md.run(5)
            return md.system

    for away in (23.0, None):
        path = tmp_path / f"{away}.restart"
        system = slab() if away is None else shooting(slab(), away)
        push = AddForce(np.arange(len(system)) == 9, (0.01, 0.0, 0.0))
        with dynamics(system, gpu) as md:
            md.run(30, controls=[push, Deposit("Cu", every=20, energy=20.0, seed=1)])
            assert md.departed.height == (away is not None)
            md.save(path)
        if away is None:  # rows are places still
            one = go_on(0)
            for many in processes.run(2, go_on, monkeypatch):
                same(many, one, LIMIT)
        else:
            with pytest.raises(InvalidParameter, match="resume it on one GPU"):
                processes.run(2, go_on, monkeypatch)
