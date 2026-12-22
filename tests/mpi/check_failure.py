# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The end of the work of several processes of which one fails, by mpirun:
check_failure.py alone|every|late. alone: process 1 fails while the others
wait for it in a sum, as out of the memory of its GPU: the job ends with an
error. every: all fail, each with its own error. late: process 1 fails after
the last sum, and the others know."""

import sys

from mpi4py import MPI

from mdapy.calculators._dft import scf

comm, case = MPI.COMM_WORLD, sys.argv[1]
scf._FAILURE_WAIT = 1.0
rank = comm.Get_rank()
with scf.together(comm):
    pass
try:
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
