# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The time of MDAPY's plane-wave DFT on one cell at Gamma by a band group of
every process: silicon in the diamond structure, REPEAT cubic cells a side,
every atom moved by a normal draw of 0.02 Angstrom (seed 0), PseudoDojo 0.4
norm-conserving at 300 eV, the energy and the forces from the free atoms.

    mpirun -np 2 python benchmarks/dft_band_groups.py REPEAT PSEUDO_DIR [host]

Each process takes the GPU of its rank on its machine; with host, the data of
the group pass through the processors instead of from GPU to GPU. Rank 0
prints a line of JSON: the atoms, the processes, the wall time of compute in
seconds, the energy in eV, the steps and the memory of the GPU of rank 0."""

import json
import sys
import time

import numpy as np
from mpi4py import MPI

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.calculators._dft import scf

if len(sys.argv) > 3 and sys.argv[3] == "host":
    scf._GROUP_TRANSPORT = "host"
comm = MPI.COMM_WORLD
repeat, pseudo = int(sys.argv[1]), sys.argv[2]
si = build_crystal("diamond", 5.431, elements="Si", repeat=(repeat,) * 3)
shift = np.random.default_rng(0).normal(scale=0.02, size=(len(si), 3))
si = si.with_columns(positions=si["positions"] + shift)
dft = DFT(300.0, pseudopotentials=pseudo, kpoints=(1, 1, 1), symmetry=False, comm=comm)
comm.Barrier()
began = time.perf_counter()
result = dft.compute(si, ("energy", "forces"))
comm.Barrier()
wall = time.perf_counter() - began
if comm.Get_rank() == 0:
    record = {"atoms": len(si), "ranks": comm.Get_size(), "transport": scf._GROUP_TRANSPORT,
              "wall": wall, "energy": result.energy, "iterations": dft.last["iterations"],
              "gpu_memory": dft.last.get("gpu_memory")}  # fmt: skip
    print(json.dumps(record), flush=True)
