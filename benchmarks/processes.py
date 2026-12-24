# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Molecular dynamics on many processes of one thread, for the cases of
benchmarks/gpu.py on the processor: MDAPY's own dynamics, or the dynamics in
LAMMPS through MDAPY's LAMMPS calculator. Each run builds the crystal, gives
it the velocities of the temperature and runs 50 steps in MDAPY; a dynamics in
either code starts from these atoms and velocities, builds the neighbor list of
moving atoms, not of the perfect crystal, and is timed over 100 steps. Both have
a skin of 1 Å, or LAMMPS the one given last, and check their lists at every step.
It prints the milliseconds of a step on the first process, and those without the
setup of the run: LAMMPS builds its list and computes the forces, MDAPY computes
the forces with the list it has. A run of no steps takes that time.

    MDAPY_NUM_THREADS=1 srun -n 40 --mpi=pmix python benchmarks/processes.py eam mdapy 80 FOLDER
    MDAPY_NUM_THREADS=1 srun -n 40 --mpi=pmix python benchmarks/processes.py eam lammps 80 FOLDER [100 [SKIN]]

FOLDER holds Cu_zhou.eam.alloy, written by EAM.zhou(["Cu"]).write(path), and
the Si.sw, Si.tersoff, Ni.adp, library.meam and Cu.meam of the potentials folder
of LAMMPS.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import gpu  # noqa: E402

name, engine, repeat, folder = (
    sys.argv[1],
    sys.argv[2],
    int(sys.argv[3]),
    Path(sys.argv[4]),
)
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 100
skin = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0  # of LAMMPS
from mpi4py import MPI  # noqa: E402

from mdapy.build import build_crystal  # noqa: E402
from mdapy.calculators import (  # noqa: E402
    ADP,
    EAM,
    LAMMPS,
    MEAM,
    LennardJones,
    Morse,
    StillingerWeber,
    Tersoff,
)
from mdapy.simulation import MolecularDynamics  # noqa: E402

case = gpu.CASES[name]
comm = MPI.COMM_WORLD
structure, a, element, _ = case["crystal"]
system = build_crystal(structure, a, elements=element, repeat=(repeat,) * 3)
potential = {
    "eam": lambda: EAM(folder / "Cu_zhou.eam.alloy"),
    "lj": lambda: LennardJones((0.0104, 3.40), 8.5),
    "morse": lambda: Morse({"Cu": (0.3429, 1.3588, 2.866)}, 6.5),
    "sw": lambda: StillingerWeber(folder / "Si.sw"),
    "tersoff": lambda: Tersoff(folder / "Si.tersoff"),
    "adp": lambda: ADP(folder / "Ni.adp"),
    "meam": lambda: MEAM(folder / "library.meam", ["Cu"], folder / "Cu.meam"),
}[name]()
with MolecularDynamics(system, potential, timestep=case["timestep"]) as md:
    md.velocities(case["temperature"], seed=1)
    md.run(gpu.WARM, thermo=gpu.WARM)
    system = md.system
if engine == "lammps":
    text = case["lammps"]
    for file in ("Si.sw", "Si.tersoff", "Cu_zhou.eam.alloy", "Ni.adp", "library.meam",
                 "Cu.meam"):  # fmt: skip
        text = text.replace(file, str(folder / file))
    text += f"\nneighbor {skin} bin\nneigh_modify every 1 delay 0 check yes"
    potential = LAMMPS(text, [element])
with MolecularDynamics(system, potential, timestep=case["timestep"]) as md:
    md.run(0, thermo=1)  # builds the neighbor list

    def seconds(count):
        comm.Barrier()
        start = time.perf_counter()
        md.run(count, thermo=steps)
        comm.Barrier()
        return time.perf_counter() - start

    setup = min(seconds(0) for _ in range(3))
    took = seconds(steps)
if comm.Get_rank() == 0:
    print(f"{name} {engine} {len(system)} atoms, {comm.Get_size()} processes: "
          f"{took / steps * 1e3:.2f} ms/step, "
          f"{(took - setup) / steps * 1e3:.2f} without the setup", flush=True)  # fmt: skip
