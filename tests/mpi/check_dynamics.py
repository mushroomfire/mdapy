# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Run under mpirun: MDAPY's dynamics split among the processes gives the run
of one process, in every ensemble and with every control, to the rounding of
the forces, which sum in another order; and its restart files are those of
one process. The first process runs each case again alone and compares.
Prints "ok" on the first process, or raises.

    MDAPY_NUM_THREADS=1 mpirun -np 4 python tests/mpi/check_dynamics.py [case ...]
"""

import io
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from mpi4py import MPI

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import (
    EAM,
    MIRAP,
    LennardJones,
    Springs,
    StillingerWeber,
    Tersoff,
)
from mdapy.simulation import MolecularDynamics, _domain
from mdapy.simulation._controls import _HeatField
from mdapy.simulation.controls import (
    AdaptiveTimestep,
    AddForce,
    Deform,
    Deposit,
    ElectronicStopping,
    ForceBias,
    Hold,
    Indenter,
    Langevin,
    Move,
    Switch,
    TwoTemperature,
    Wall,
)

sys.path.insert(0, str(Path(__file__).parents[1]))
from calculators.potential_files import write_sw, write_tersoff  # noqa: E402

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
alone = _domain.world  # the processes of the run; None for one


def copper(repeat=11, tilt=0.0, pbc=(True, True, True)):
    crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(repeat,) * 3)
    matrix = crystal.box.matrix.copy()
    matrix[1, 0] += tilt * matrix[0, 0]
    return crystal.with_box(mdapy.Box(matrix, pbc=pbc), scale_positions=True)


def alloy(repeat=8):
    """Chromium, cobalt and nickel in layers along z, some of each in each:
    the bricks of the processes, with their ghosts, of other compositions
    than the whole."""
    system = build_crystal("fcc", 3.56, elements="Ni", repeat=(repeat,) * 3)
    z = system["positions"][:, 2] / system.box.matrix[2, 2]
    rng = np.random.default_rng(5)
    layer = np.clip((z * 3).astype(int), 0, 2)
    mixed = rng.random(len(system)) < 0.2
    layer[mixed] = rng.integers(0, 3, int(mixed.sum()))
    return system.with_columns(element=list(np.array(["Cr", "Co", "Ni"])[layer]))


MIRAPS = Path(__file__).parents[1] / "calculators" / "mirap_files"


def cases():
    crystal = copper()
    z = crystal["positions"][:, 2]
    bottom, top = z < z.min() + 2.0, z > z.max() - 2.0
    middle = ~(bottom | top)
    eam = EAM.zhou(["Cu"])
    lj = LennardJones({"Cu": (0.4, 2.3)}, 5.0)
    springs = Springs(crystal["positions"], np.full(len(crystal), 2.0))
    open_z = copper(pbc=(True, True, False))
    length = crystal.box.matrix[0, 0]
    # silicon and germanium, with a potential file of each process's own
    files = Path(tempfile.mkdtemp())
    silicon = build_crystal("diamond", 5.43, elements="Si", repeat=(8, 8, 8))
    kinds = np.random.default_rng(0).choice(["Si", "Ge"], len(silicon))
    sige = silicon.with_columns(element=list(kinds))
    sw = StillingerWeber(write_sw(files / "SiGe.sw", ("Si", "Ge")))
    tersoff = Tersoff(write_tersoff(files / "SiGe.tersoff", ("Si", "Ge")))
    # a film in a box twice as thick: the faces of the bricks move to share it
    matrix = crystal.box.matrix.copy()
    matrix[2, 2] *= 2.0
    film = crystal.with_box(mdapy.Box(matrix))
    matrix = crystal.box.matrix.copy()
    matrix[1, 0], matrix[2, 1] = 0.15 * matrix[0, 0], -0.15 * matrix[1, 1]
    slanted = crystal.with_box(mdapy.Box(matrix), scale_positions=True)
    # a film under vacuum and an atom above it, the first of the table, that a
    # force carries through the plane before the second arrival
    film_z = build_crystal("fcc", 3.615, elements="Cu", repeat=(11, 11, 3))
    matrix = film_z.box.matrix.copy()
    matrix[2, 2] = 40.0
    grown = mdapy.System(
        np.vstack([[[2.0, 3.0, 29.9]], film_z["positions"]]),
        mdapy.Box(matrix, pbc=(True, True, False)),
        elements="Cu",
    )
    height = grown["positions"][:, 2]
    return {
        "nve": (crystal, eam, {}),
        # atoms on the slanted faces of the box, on which side they are by
        # rounding, and their ghosts
        "slanted": (slanted, eam, {}),
        "film": (film, eam, {"ensemble": "npt", "temperature": 300, "pressure": 0.0,
                             "barostat": "aniso"}),
        "lj": (crystal, lj, {}),
        "sw": (sige, sw, {"ensemble": "npt", "temperature": 600, "pressure": 0.0}),
        "tersoff": (sige, tersoff, {"ensemble": "npt", "temperature": 600, "pressure": 0.0}),
        "tersoff hnemd": (sige, tersoff, {"ensemble": "nvt", "temperature": 600,
                                          "controls": [_HeatField((1e-4, 0.0, 0.0))]}),
        "nvt": (crystal, eam, {"ensemble": "nvt", "temperature": (300, 500)}),
        "npt": (crystal, eam, {"ensemble": "npt", "temperature": 300, "pressure": 1.0}),
        "npt tri": (
            copper(tilt=0.1),
            eam,
            {"ensemble": "npt", "temperature": 300, "pressure": 1.0, "barostat": "tri"},
        ),
        "nph aniso": (crystal, eam, {"ensemble": "nph", "pressure": 1.0, "barostat": "aniso"}),
        # atoms of two masses, whose noise gives up shares by mass
        "langevin": (
            crystal.with_columns(
                mass=np.where(np.arange(len(crystal)) % 3 == 0, 254.184, 63.546)),
            eam,
            {"ensemble": "nvt", "temperature": 400, "thermostat": "langevin", "seed": 5,
             "keep_momentum": True},
        ),
        "nphug": (crystal, eam, {"ensemble": "nphug", "pressure": 5.0, "barostat": "z"}),
        "msst": (crystal, eam, {"ensemble": "msst", "barostat": "x", "shock_velocity": 60.0}),
        "groups": (
            crystal,
            eam,
            {"controls": [Hold(bottom), Move(top, (0.0, 0.0, 0.5), name="top"),
                          AddForce(middle, (0.01, 0.0, 0.0)),
                          Langevin(middle, 300.0, damping=0.1, seed=9, name="bath")]},
        ),
        "deform": (crystal, eam, {"ensemble": "nvt", "temperature": 300,
                                  "controls": [Deform(xx=1e-3)]}),
        "adaptive": (crystal, eam, {"controls": [AdaptiveTimestep(0.02)]}),
        "wall": (open_z, eam, {"controls": [Wall("z", side="low", velocity=0.5)]}),
        "indenter": (
            open_z,
            eam,
            {"controls": [Indenter("sphere", center=(length / 2, length / 2, z.max() + 9.5),
                                   radius=10.0, velocity=(0.0, 0.0, -3.0), name="tip")]},
        ),
        "switch": (
            crystal,
            eam,
            {"ensemble": "nvt", "temperature": 300, "thermostat": "langevin", "seed": 2,
             "controls": [Switch(springs, name="switch")]},
        ),
        # every atom slowed into the cell of its electrons, hot above, cold below
        "two temperature": (
            crystal,
            eam,
            {"controls": [ElectronicStopping({"Cu": (np.geomspace(1e-3, 100.0, 20),
                                                     np.geomspace(1e-3, 0.5, 20))},
                                             min_energy=0.0, min_neighbors=0),
                          TwoTemperature((3, 3, 4), 3e4, 100.0, 5e17, mask=middle | top,
                                         temperature=np.where(np.indices((3, 3, 4))[2] >= 2,
                                                              3000.0, 600.0), seed=7)]},
        ),
        # copper in the lower part of its box, its top layers thrown into the
        # vacuum: cells of the electrons gain and lose them
        "electrons of a film": (
            film,
            eam,
            {"controls": [AddForce(top, (0.0, 0.0, 4.0)),
                          TwoTemperature((2, 3, 28), 3e6, 100.0, 5e17,
                                         temperature=3000.0, seed=8)]},
        ),
        "deposit": (
            grown,
            EAM.zhou(["Al", "Cu", "Zr"]),
            {"controls": [Hold(height < 1.0), AddForce(height > 20.0, (0.0, 0.0, 20.0)),
                          Langevin((height > 1.0) & (height < 4.5), 300.0, damping=0.1, seed=4),
                          AdaptiveTimestep(0.05, max_timestep=0.002),
                          Deposit({"Al": 1, "Zr": 1}, every=20, energy=[20.0, 60.0], atoms=5,
                                  angle=[0.0, 30.0], position=30.0, seed=3, name="film")]},
        ),
        # between the steps, moves drawn towards the forces
        "force bias": (crystal, eam, {"ensemble": "nvt", "temperature": 300,
                     "controls": [Hold(bottom), ForceBias(
                         every=10, moves=4, max_move=0.1, mask=middle, seed=3,
                         name="mc")]}),
        "hnemd": (crystal, eam, {"ensemble": "nvt", "temperature": 300,
                                 "controls": [_HeatField((0.0, 0.0, 1e-4))]}),
        "hnemd convective": (crystal, eam, {"ensemble": "nvt", "temperature": 300,
                                            "controls": [_HeatField((1e-4, 0.0, 0.0), True)]}),
        # the experts of the composition of all the atoms; a message layer
        "mirap": (alloy(), MIRAP(MIRAPS / "experts.txt"),
                  {"ensemble": "npt", "temperature": 600, "pressure": 0.0}),
        "mirap message": (alloy(), MIRAP(MIRAPS / "one_message.txt"),
                          {"ensemble": "npt", "temperature": 600, "pressure": 0.0}),
        # hot, a barostat of six components moving the box by 6 %: the
        # neighbor lists and the ghosts serve some steps and are found again
        "hot npt tri": (copper(tilt=0.1), eam,
                        {"ensemble": "npt", "temperature": 2500, "pressure": 12.0,
                         "barostat": "tri", "barostat_damping": 0.05,
                         "start": 5000, "steps": 100}),
    }  # fmt: skip


def run(crystal, potential, options, steps=40):
    log, options = io.StringIO(), dict(options)
    steps = options.pop("steps", steps)
    with MolecularDynamics(crystal, potential, timestep=0.002, log=log) as md:
        md.velocities(options.pop("start", 300), seed=1)
        md.run(steps, thermo=10, **options)
        out = md.system, md.thermo, md.electron_temperatures
        if any(isinstance(c, Deposit) for c in options.get("controls", ())):
            assert md.departed["id"].to_list() == [1]
    split = _domain.world() is not None
    if rank == 0:  # the main process writes the log, which names the processes
        assert (f"{comm.Get_size()} processes" in log.getvalue()) == split
    return out


def compare(a, b, name):
    (sa, ta, ga), (sb, tb, gb) = a, b
    assert (ga is None) == (gb is None), name
    if ga is not None:
        np.testing.assert_allclose(ga, gb, rtol=1e-9, err_msg=f"{name} electrons")
    assert sa["element"].tolist() == sb["element"].tolist(), name
    if "id" in sa.table.columns:
        np.testing.assert_array_equal(sa["id"], sb["id"], err_msg=name)
    x = sa["positions"] - sb["positions"]
    f = x @ np.linalg.inv(sa.box.matrix)
    f[:, sa.box.pbc] -= np.round(f[:, sa.box.pbc])
    gap = np.abs(f @ sa.box.matrix).max()
    assert gap < 1e-9, f"{name}: positions {gap}"
    assert np.abs(sa["velocities"] - sb["velocities"]).max() < 1e-9, name
    np.testing.assert_allclose(sa.box.matrix, sb.box.matrix, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(sa["image"], sb["image"])
    assert ta.columns == tb.columns and ta.height == tb.height, name
    for column in ta.columns:
        p, q = np.stack(ta[column].to_numpy()), np.stack(tb[column].to_numpy())
        np.testing.assert_allclose(
            p, q, rtol=1e-9, atol=1e-9, err_msg=f"{name} {column}"
        )


def stop(crystal, potential, options, path):
    """The run stopped after 20 of its 40 steps, its restart file written."""
    with MolecularDynamics(crystal, potential, timestep=0.002) as md:
        md.velocities(300, seed=1)
        frames = md.iterate(40, save_every=20, thermo=10, restart=path, restart_every=20,
                            **options)  # fmt: skip
        for frame in frames:
            if frame.info["timestep"] >= 40:
                break
        frames.close()


def finish(path, potential):
    again = MolecularDynamics.load(path, potential)
    again.resume()
    return again.system, again.thermo, again.electron_temperatures


names = sys.argv[1:] or list(cases())
everything = cases()
builds = [0]
borders = _domain.Bricks.borders


def counted(self, *args):
    builds[0] += 1
    return borders(self, *args)


_domain.Bricks.borders = counted
for name in names:
    crystal, potential, options = everything[name]
    builds[0] = 0
    split = run(crystal, potential, options)
    if name == "hot npt tri" and comm.Get_size() > 1:
        assert 4 < builds[0] < 40, f"{name}: {builds[0]} builds in 100 steps"
    if rank == 0:
        _domain.world = lambda: None
        try:
            compare(split, run(crystal, potential, options), name)
            if name == "electrons of a film":  # which fill the lower 14 of 28 cells
                assert np.isfinite(split[2][:, :, 14:]).any(), "no cell changed"
                assert np.isnan(split[2]).any(), "no vacuum"
        finally:
            _domain.world = alone
    comm.Barrier()
# the noise of a seed that is given is one sequence over the runs, the seed
# and how far it has come the same on every process: a run in two parts is the
# run, of the thermostat, of a bath and of the electrons (without the
# stopping, whose force the setup of a run leaves out)
if not sys.argv[1:]:
    for name in ("langevin", "groups", "two temperature", "electrons of a film"):
        crystal, potential, options = everything[name]
        both = [dict(options), dict(options)]
        if name == "two temperature":  # the grid of the first part goes on
            electrons = options["controls"][1]
            both = [
                {"controls": [TwoTemperature((3, 3, 4), 3e4, 100.0, 5e17, seed=7,
                                             mask=electrons.mask, temperature=start)]}
                for start in (1500.0, None)
            ]  # fmt: skip
        if name == "electrons of a film":
            both[1] = {"controls": [options["controls"][0],
                                    TwoTemperature((2, 3, 28), 3e6, 100.0, 5e17,
                                                   seed=8)]}  # fmt: skip
        ends = []
        for parts in ((40,), (15, 25)):
            with MolecularDynamics(crystal, potential, timestep=0.002) as md:
                md.velocities(300, seed=1)
                for steps, chosen in zip(parts, both):
                    md.run(steps, **chosen)
                ends.append(md.system)
        whole, parts = ends
        if rank == 0:
            gap = np.abs(parts["velocities"] - whole["velocities"]).max()
            assert gap < 1e-9, f"{name} in two parts: velocities {gap}"
            x = (parts["positions"] - whole["positions"]) @ np.linalg.inv(
                whole.box.matrix
            )
            gap = np.abs((x - np.round(x)) @ whole.box.matrix).max()
            assert gap < 1e-9, f"{name} in two parts: positions {gap}"
        comm.Barrier()
# restart files: of many processes read by many and by one, and of one by
# many; a copy for each, as the run finished from a file writes it again at its
# end
for name in ("langevin", "deposit"):
    crystal, potential, options = everything[name]
    folder = comm.bcast(tempfile.mkdtemp() if rank == 0 else None)
    path, copy = (
        os.path.join(folder, "md.restart"),
        os.path.join(folder, "copy.restart"),
    )
    whole = run(crystal, potential, options)
    stop(crystal, potential, options, path)
    if rank == 0:
        shutil.copy(path, copy)
    comm.Barrier()
    continued = finish(path, potential)
    if rank == 0:
        compare(whole, continued, "restart under MPI")
        _domain.world = lambda: None
        try:
            compare(whole, finish(copy, potential), "restart of MPI on one process")
            stop(crystal, potential, options, path)
        finally:
            _domain.world = alone
    comm.Barrier()
    continued = finish(path, potential)
    if rank == 0:
        compare(whole, continued, "restart of one process under MPI")
if rank == 0:
    print("ok", comm.Get_size(), "processes")
