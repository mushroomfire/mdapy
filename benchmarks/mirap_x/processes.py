# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""MIRAP-X on several GPUs, one process of MPI each: a run at constant pressure
split among them against the run of one, and the time of a step of both.

    mpirun -np 2 python processes.py MODEL.txt NX NY PRECISION STEPS

CrCoNi, fcc, NX x NY x NY cells, split along the longest side. A process
computes the ghosts within twice the reach of the energy of an atom, the cutoff
and that of each layer: 52 A for 6 A and 4 layers of 5 A.
"""

import sys
import time

import numpy as np
from mpi4py import MPI

from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import MIRAP
from mdapy.simulation import MolecularDynamics, _domain

comm = MPI.COMM_WORLD
path, nx, ny, precision, steps = (
    sys.argv[1],
    *map(int, sys.argv[2:4]),
    sys.argv[4],
    int(sys.argv[5]),
)
s = random_alloy(
    build_crystal("fcc", 3.55, elements="Ni", repeat=(nx, ny, ny)),
    {"Cr": 1, "Co": 1, "Ni": 1},
    seed=1,
)


def run():
    with MolecularDynamics(
        s, MIRAP(path, device="cuda", precision=precision), timestep=0.001
    ) as md:
        md.velocities(300, seed=1)
        md.run(4, ensemble="npt", temperature=300, pressure=0.0)
        t0 = time.perf_counter()
        md.run(steps, ensemble="npt", temperature=300, pressure=0.0, thermo=steps)
        return 1e3 * (time.perf_counter() - t0) / steps, md.system, md.thermo


ms, split, thermo = run()
if comm.Get_rank() == 0:
    _domain.world = lambda: None
    ms1, alone, thermo1 = run()
    d = (split["positions"] - alone["positions"]) @ np.linalg.inv(alone.box.matrix)
    d = (d - np.round(d)) @ alone.box.matrix
    dv = np.abs(np.asarray(split["velocities"]) - np.asarray(alone["velocities"])).max()
    e, e1 = (np.asarray(t["potential_energy"])[-1] / len(s) for t in (thermo, thermo1))
    print(
        f"{len(s)} atoms, {precision}, {steps} steps: {comm.Get_size()} GPUs {ms:.1f} ms a step, one {ms1:.1f}; "
        f"largest difference of a position {np.abs(d).max():.1e} A, of a velocity {dv:.1e} (largest "
        f"{np.abs(np.asarray(alone['velocities'])).max():.2g}), of the energy {abs(e - e1):.1e} eV/atom",
        flush=True,
    )
comm.Barrier()
