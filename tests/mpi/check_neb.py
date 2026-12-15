# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Run under mpirun: neb shares its images among the processes and gives
the path of one process, to the last bit, with the box of each image fixed
or changing; the first process finds it again alone and compares. Prints
"ok" on the first process, or raises.

    mpirun -np 3 python tests/mpi/check_neb.py
"""

import numpy as np
from mpi4py import MPI

from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import _domain, minimize, neb

comm = MPI.COMM_WORLD
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3))
x = crystal["positions"]
# a vacancy and its neighbor hopping into it
gone = 0
near = int(np.argsort(np.linalg.norm(x - x[gone], axis=1))[1])
initial = crystal.filter(np.arange(len(crystal)) != gone)
moved = x.copy()
moved[near] = x[gone]
final = crystal.with_columns(positions=moved).filter(np.arange(len(crystal)) != gone)
eam = EAM.zhou(["Cu"])
# the path of Bain in W at 10 GPa, from bcc to fcc, the boxes changing
w = EAM.zhou(["W"])
bcc = build_crystal("bcc", 3.165, elements="W")
fcc = bcc.with_box(
    bcc.box.matrix @ np.diag([0.89, 0.89, 0.89 * 2**0.5]), scale_positions=True
)
bain = [minimize(s, w, cell="axes", pressure=10.0, comm=MPI.COMM_SELF).system
        for s in (bcc, fcc)]  # fmt: skip
bands = [
    (initial, final, eam, {"images": 5, "max_force": 1e-3}),
    (*bain, w, {"images": 5, "cell": "axes", "pressure": 10.0, "max_force": 1e-4,
                "max_stress": 1e-4}),
]  # fmt: skip
for first, last, potential, options in bands:
    split = neb(first, last, potential, **options)
    if comm.Get_rank() == 0:
        world = _domain.world
        _domain.world = lambda: None
        alone = neb(first, last, potential, **options)
        _domain.world = world
        assert split.steps == alone.steps and split.converged
        np.testing.assert_array_equal(split.energies, alone.energies)
        for a, b in zip(split.images, alone.images):
            np.testing.assert_array_equal(a["positions"], b["positions"])
            np.testing.assert_array_equal(a.box.matrix, b.box.matrix)
if comm.Get_rank() == 0:
    print("ok", comm.Get_size(), "processes")
