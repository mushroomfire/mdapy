# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The end of the work of several processes of which one fails, by mpirun:
check_failure.py alone|every|late|phonons. alone: process 1 fails while the others
wait for it in a sum, as out of the memory of its GPU: the job ends with an
error. every: all fail, each with its own error. late: process 1 fails after
the last sum, and the others know. phonons: process 1 fails at its wave
vector of the phonons, of a DFT that computes nothing."""

import sys
from types import SimpleNamespace

import numpy as np
from mpi4py import MPI

import mdapy
from mdapy.calculators import DFT
from mdapy.calculators._dft import scf
from mdapy.properties.electronic import electronic_structure


class Nothing(DFT):
    """One atom whose response is none, and out of memory on process 1."""

    def __init__(self, comm):
        self.comm, self.smearing = comm, "fixed"

    def _fixed_density(self, system):
        return {"fermi": 0.0, "spins": 1, "bands": 4, "moments": None, "mesh": (1, 1, 1),
                "positions": np.zeros((1, 3)), "pseudos": [SimpleNamespace(ultrasoft=False)]}  # fmt: skip

    def _dynamical(self, fixed, counts, q, **given):
        if self.comm.Get_rank() == 1:
            raise MemoryError("no memory on process 1")
        return np.zeros((3, 3), dtype=complex)


comm, case = MPI.COMM_WORLD, sys.argv[1]
scf._FAILURE_WAIT = 1.0
rank = comm.Get_rank()
with scf.together(comm):
    pass
try:
    if case == "phonons":
        atom = mdapy.System(np.zeros((1, 3)), mdapy.Box(5.0), elements=["Al"])
        structure = electronic_structure(atom, Nothing(comm))
        structure.phonons((3, 1, 1), symmetry=False)
    with scf.together(comm):
        if case == "every" or (case == "alone" and rank == 1):
            raise MemoryError(f"no memory on process {rank}")
        comm.allreduce(1)
        if rank == 1:
            raise MemoryError("no memory on process 1")
except MemoryError as error:
    text = str(error)
except RuntimeError as error:
    text = str(error)
for line in comm.gather(text) or []:
    print(line, flush=True)
