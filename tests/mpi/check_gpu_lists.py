# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Run under mpirun on a machine with a GPU: the ghosts and the neighbor
lists that the processes keep while the box changes shape, a GPU each,
against those found anew at the same step, as sets of pairs within the
cutoff: with atoms moved and a box compressed and sheared up to the bound at
which the list is built again, and in runs at constant pressure whose barostat
shears the box; for potentials that need ghosts within their cutoff and one,
MIRAP-X, that needs them farther; in slanted boxes, and in one cut along a
vector alone and thinner than twice the cutoff along the others. Prints "ok"
on the first process, or raises.

    MDAPY_NUM_THREADS=1 mpirun -np 4 python tests/mpi/check_gpu_lists.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
from mpi4py import MPI

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM, MIRAP
from mdapy.simulation import MolecularDynamics, _domain

sys.path.insert(0, str(Path(__file__).parents[1]))
from simulation import kept_lists  # noqa: E402

from calculators.mirap_files_of_any_size import write_mirap  # noqa: E402

comm = MPI.COMM_WORLD
size = comm.Get_size()
files = Path(tempfile.mkdtemp())
miraps = Path(__file__).parents[1] / "calculators" / "mirap_files"
gpu = {"device": "cuda", "precision": "double"}
# one layer of a short cutoff, for ghosts to 15 Å: the pairs grow as its 6th power
x_file = write_mirap(files / "x.txt", [8, 6, 4], [3, 2], [16],
                     equivariant={"layers": 1, "cutoff": 2.7})  # fmt: skip
POTENTIALS = {
    "EAM": (EAM.zhou(["Cu"], **gpu), ("Cu",), 3.615),
    "MIRAP, one message layer": (
        MIRAP(miraps / "one_message.txt", **gpu), ("Cr", "Co", "Ni"), 3.56,
    ),
    "MIRAP-X": (MIRAP(x_file, **gpu), ("Cr", "Co", "Ni"), 3.56),
}  # fmt: skip


def block(elements, a, thick, tilt=0.0):
    """An fcc alloy at least so thick (Å) along each vector, slanted by tilt."""
    repeat = tuple(int(np.ceil(t / a)) for t in thick)
    crystal = build_crystal("fcc", a, elements="Cu", repeat=repeat)
    h = crystal.box.matrix.copy()
    h[1, 0] += tilt * h[0, 0]
    h[2, 1] -= tilt * h[1, 1]
    crystal = crystal.with_box(mdapy.Box(h), scale_positions=True)
    chosen = np.random.default_rng(5).choice(elements, len(crystal))
    return crystal.with_columns(element=list(chosen))


# (kick, shear, whether one atom alone moves), each past the bound
WALKS = [(0.03, 0.001, False), (0.01, 0.012, False), (0.12, 0.0003, True)]
for name, (potential, elements, a) in POTENTIALS.items():
    c = float(potential.cutoff)
    small = block(elements, a, (2 * c,) * 3)
    potential._species(small)
    reach = _domain._reach(potential, staged=True)[0] + kept_lists.SKIN
    boxes = {
        # room for the compression, 15 %
        "slanted": block(elements, a, (max(1.4 * reach, 2.2 * c),) * 3, tilt=0.15),
        "thin": block(elements, a, (c + 2.5, c + 2.5, max(8 * c, 2.5 * reach))),
    }
    every = 7 if name == "MIRAP-X" else 1  # its checks take long
    for shape, system in boxes.items():
        for kick, shear, one in WALKS:
            builds = kept_lists.walk(
                comm, potential, system, kick, shear, one=one, every=every
            )
            assert builds >= 1, (name, shape, kick, shear)

        def run():
            with MolecularDynamics(system, potential, timestep=0.002) as md:
                md.velocities(600, seed=1)
                md.run(60, ensemble="npt", temperature=600, pressure=2.0,
                       barostat="tri", thermo=20)  # fmt: skip
                return md.system.box.matrix

        h, steps, builds = kept_lists.watched(run, f"{name}, {shape}", every)
        strain = np.linalg.inv(system.box.matrix) @ h - np.eye(3)
        assert steps >= 60 and builds < steps // 2, (name, shape, steps, builds)
        assert np.abs(strain - np.diag(np.diag(strain))).max() > 1e-6, "no shear"
        if comm.Get_rank() == 0:
            print(f"{name}, {shape}: {len(system)} atoms, ghosts to {reach:.2f} Å, "
                  f"{builds} builds in {steps} steps, strain "
                  f"{np.linalg.norm(strain):.1e}", flush=True)  # fmt: skip
if comm.Get_rank() == 0:
    print("ok", size, "processes")
