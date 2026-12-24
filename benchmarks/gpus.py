# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Molecular dynamics on the GPUs of one node, one process of MPI each, for
the cases of benchmarks/gpu.py: MDAPY's own dynamics on many processes, or
LAMMPS with KOKKOS for the same run. start runs the first 50 steps on one GPU
and writes the atoms that both codes start from, start.data, and the input of
LAMMPS, in.run, into FOLDER; mdapy times the 300 steps from there and prints
the milliseconds of a step on the first process.

    python benchmarks/gpus.py start eam 80 FOLDER
    srun -n 4 --gpus-per-task=1 --gpu-bind=none --mpi=pmix \\
        python benchmarks/gpus.py mdapy eam mixed FOLDER
    cd FOLDER && srun -n 4 --gpus-per-task=1 --gpu-bind=none --mpi=pmix \\
        lmp -k on g 4 -sf kk -pk kokkos neigh full newton off -in in.run

FOLDER holds the files of the potentials that read one, and Cu_zhou.eam.alloy
for LAMMPS (see gpu.py). MDAPY gives the memory of the GPUs to MPI itself when
Open MPI moves it (built with CUDA), as KOKKOS does by default;
MDAPY_GPU_AWARE_MPI=0 sends it through the host.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import gpu  # noqa: E402

from mdapy.io import read, write  # noqa: E402

mode, name, given, folder = *sys.argv[1:4], Path(sys.argv[4])
if mode == "start":
    write(folder / "start.data", gpu.begin(name, int(given), folder))
    (folder / "in.run").write_text(gpu.lammps_input(gpu.CASES[name]))
    raise SystemExit(0)
from mpi4py import MPI  # noqa: E402

from mdapy.simulation import MolecularDynamics  # noqa: E402

comm = MPI.COMM_WORLD
system = read(folder / "start.data")
potential = gpu.potential(name, folder, given)
with MolecularDynamics(system, potential, timestep=gpu.CASES[name]["timestep"]) as md:
    md.run(0, thermo=1)  # builds the neighbor list
    comm.Barrier()
    start = time.perf_counter()
    md.run(gpu.STEPS, thermo=gpu.STEPS)
    comm.Barrier()
    took = (time.perf_counter() - start) / gpu.STEPS
if comm.Get_rank() == 0:
    print(f"{name} {len(system)} atoms, {comm.Get_size()} GPUs, {given}: "
          f"{took * 1e3:.3f} ms/step", flush=True)  # fmt: skip
