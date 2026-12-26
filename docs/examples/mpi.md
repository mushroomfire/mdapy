# LAMMPS on many processes with MPI

LAMMPS can run a large system on many processes with MPI. Each process owns a part of the
box and the atoms in it. A script that uses LAMMPS through MDAPY can run in the same way.
`mpirun` starts the same script in every process, and all processes make every LAMMPS call
together. This holds for the [LAMMPS calculator](../simulation/potentials/lammps.md) and
for [`MolecularDynamics`](../simulation/running.md). LAMMPS splits the atoms among the
processes, and every process gets the complete results back.

This page heats a copper crystal with a void on many processes in LAMMPS and finds how
much of it stays fcc. One script builds the structure and runs it, and LAMMPS writes the
frames during the run. A second script analyzes the frames afterwards on all cores.

MDAPY's own dynamics also runs on many processes, with MDAPY's potentials. See [On many
processes](../simulation/processes.md).

## What it needs

You need three things:

- LAMMPS, built with MPI as a shared library;
- its Python module, installed in the Python that runs MDAPY;
- [mpi4py](https://mpi4py.readthedocs.io), built with the same MPI.

```bash
cmake -S lammps/cmake -B build -D BUILD_MPI=yes -D BUILD_SHARED_LIBS=yes -D PKG_MANYBODY=yes
cmake --build build -j 8
cmake --build build --target install-python  # into the Python that runs MDAPY
pip install mpi4py
```

A LAMMPS from pip or conda may have been built without MPI. In that case, every process
runs its own LAMMPS with the whole system. To find out, check `lammps().has_mpi_support`.
The [LAMMPS manual](https://docs.lammps.org/Python_install.html) describes other ways to
build it.

## Building and running

Save this script as `void.py`. Put the potential
[`Cu_mishin1.eam.alloy`](https://github.com/lammps/lammps/blob/develop/potentials/Cu_mishin1.eam.alloy)
of LAMMPS into the same folder:

<!-- skip-test -->
```python
from mpi4py import MPI  # first, so that MPI starts before LAMMPS

from mdapy.build import build_crystal
from mdapy.calculators import LAMMPS
from mdapy.simulation import MolecularDynamics

comm = MPI.COMM_WORLD
main = comm.rank == 0  # the main process, of rank 0

# 1. Building, on the main process alone; the others receive its system.
system = None
if main:
    crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(30, 30, 30))
    x, y, z = crystal.box.matrix.sum(axis=0) / 2  # the middle of the box
    void = (
        f"(positions.x - {x})**2 + (positions.y - {y})**2 + (positions.z - {z})**2 < 64"
    )
    system = crystal.filter(f"~({void})")  # a void of 8 Å radius
    print(f"{len(system)} atoms on {comm.size} processes", flush=True)
system = comm.bcast(system, root=0)

# 2. LAMMPS, on every process together: the same calls in the same order.
potential = LAMMPS(
    "pair_style eam/alloy\npair_coeff * * Cu_mishin1.eam.alloy Cu", elements=["Cu"]
)
with MolecularDynamics(system, potential, timestep=0.002) as md:
    md.velocities(1800.0, seed=1)
    # LAMMPS writes a frame every 1000 steps as it runs, and keeps none
    md.command(
        "dump frames all custom 1000 void.*.lammpstrj id element x y z\n"
        "dump_modify frames element Cu time yes"
    )
    md.run(5000, ensemble="npt", temperature=900.0, pressure=0.0, thermo=500)
    md.command("undump frames")
    thermo = md.thermo

# 3. The thermodynamic state, written by the main process.
if main:
    columns = ["time", "temperature", "potential_energy", "pressure", "volume"]
    thermo.select(columns).write_csv("thermo.csv")
```

The script has three parts, which run in different places:

1. **The main process builds the system.** The other processes wait at `comm.bcast`, which
   sends them the system of the main process. A `System` can be sent between processes
   like any other Python object.
2. **Every process runs LAMMPS.** Each process creates the calculator and the
   `MolecularDynamics` and makes the same calls in the same order, because together they
   drive one LAMMPS that spans all processes. The dump writes a frame with its time every
   1000 steps, starting from step 0. For each frame, the main process receives the atoms
   of one process at a time and writes them, so no frame stays in memory.
3. **The main process writes the thermodynamic data.** Every process has the same
   `thermo`, so only the main process writes it.

Run the script on 8 processes with

```bash
MDAPY_NUM_THREADS=1 mpirun -np 8 python void.py
```

On a cluster with Slurm, `srun` starts the processes. Name the MPI plugin of your cluster,
which is often PMIx:

```bash
MDAPY_NUM_THREADS=1 srun -n 16 --mpi=pmix python void.py
```

The script writes the frames `void.0.lammpstrj` to `void.5000.lammpstrj`, 21 MB in all,
and `thermo.csv`.

## Analyzing { #analysing }

Save this script as `analyse.py` in the same folder. Run it with `python analyse.py`, as
one process that uses all cores:

<!-- skip-test -->
```python
from mdapy.identify import CommonNeighborAnalysis
from mdapy.io import read_trajectory
from mdapy.visualization import render

cna = CommonNeighborAnalysis()
with read_trajectory("void.*.lammpstrj") as trajectory:
    for frame in trajectory:  # one frame in memory at a time
        fcc = cna.compute(frame).counts()["fcc"] / len(frame)
        print(f"{frame.info['time']:5.1f} ps: {fcc:.1%} fcc")
    last = trajectory[-1]

# a slice of 8 Å through the void, from above
middle = last.box.origin + last.box.matrix.sum(axis=0) / 2
slab = abs(last["positions.z"] - middle[2]) < 4
render(
    last,
    "void.png",
    atoms=slab,
    color=cna.compute(last),
    legend=True,
    view="top",
    width=800,
    height=800,
)
```

For the frames of 16 processes, it prints

```text
  0.0 ps: 99.8% fcc
  2.0 ps: 85.7% fcc
  4.0 ps: 85.9% fcc
  6.0 ps: 86.0% fcc
  8.0 ps: 85.9% fcc
 10.0 ps: 85.7% fcc
```

and draws a slice of the last frame:

![A slice through the void in copper at 900 K, colored by structure](images/mpi.png)

*A slice through the void, which has a radius of 8 Å, after 10 ps at 900 K. Most atoms are
still fcc. The others are scattered through the crystal and are classified as "other"
because of the thermal vibrations.*

LAMMPS writes the atoms of a dump in the order in which it stores them, each with its
`id`. The order does not matter for counting structures. [Frames in
files](../simulation/records.md#frames-in-files) explains how to match the atoms of a dump
to those of the system.

## How long it takes

The following times are for `void.py` on a node of the Triton cluster of Aalto University
(Intel Xeon Gold 6248, shared with other jobs), with LAMMPS stable_30Sep2026 built with
Open MPI 4.1.6:

| Processes | Time | Faster by |
|---:|---:|---:|
| 1 | 952 s | |
| 4 | 283 s | 3.4 |
| 16 | 87 s | 10.9 |

With 16 threads, `analyse.py` takes 5 to 8 s, including the picture. The fractions of fcc
atoms are the same for every number of processes.

## Why two scripts

You could build, run and analyze in one script under `mpirun`, with the analysis on the
main process after the run. With more atoms, more frames or a longer analysis, this costs
memory and leaves cores idle:

- **Frames kept in memory fill every process.** With `save_every`, LAMMPS gathers the
  atoms of all processes into each process, so every process keeps every complete frame
  until the script ends. This takes about 60 bytes per atom and frame on each process. A
  hundred frames of a million atoms would take 6 GB on each process, or about 100 GB on 16
  processes. In a test on 4 processes, keeping 40 frames of 108 000 atoms with
  `save_every` took 280 MB more on each process. Writing them with the dump took less than
  25 MB, whatever the number of frames.
- **The other processes would wait.** All processes that `mpirun` starts stay until the
  end of the script, but only LAMMPS uses them all. During an analysis on the main
  process, such as a dislocation analysis of every frame, the others are idle. In its own
  script, the analysis can use all cores, either with the threads of MDAPY or with one
  frame per process as in [Screening alloys in many processes](high-throughput.md). For
  the same reason, build a large structure, such as a polycrystal, in its own script and
  write it as a LAMMPS data file. `void.py` can then read it with `mdapy.io.read` on the
  main process.
- **Every process holds the whole system.** `comm.bcast` sends it to each process. Each
  process then passes all the atoms to LAMMPS, which keeps only those of its own part. For
  tens of millions of atoms, run LAMMPS with its own input script instead. It reads a data
  file in pieces on the main process, and each process keeps only its own atoms of each
  piece.

## What to keep in mind

- **Every line runs on every process** unless it is under `if main`. Building and
  analyzing outside of it would be repeated on each process, each with the whole system,
  for the same result.
- **Every LAMMPS call must run on every process**, so never put one under `if main`. This
  holds for `compute` of the calculator, for `MolecularDynamics` with its `run` and
  `command`, and for everything that calls them, such as `minimize` with the LAMMPS
  calculator. A call that only one process makes waits forever for the others.
- **The processes need the same inputs.** Use `comm.bcast` to send them what the main
  process has made, and give a seed to every random choice.
- **Write files and messages on the main process only.** Otherwise, every process writes
  the same file at the same time.
- **Set `MDAPY_NUM_THREADS=1` under `mpirun`.** The processes already use all cores, and
  MDAPY threads in each of them would compete for the cores. The analysis has its own
  script, where it can use every core as threads.
- **The trajectory depends on the number of processes** because of rounding. The processes
  add the forces in another order, and in molecular dynamics this small difference grows,
  as it does in LAMMPS alone. Averages, such as the temperature or the fraction of fcc
  atoms, agree.
- **`minimize` gains less.** It moves the atoms in MDAPY, which needs all the forces on
  every process at each step. With 108 000 atoms, 8 processes were 1.6 times as fast as
  one, but 7.2 times as fast in molecular dynamics. For large systems, use the minimizer
  of LAMMPS, which runs on the processes alone:
  `md.command("minimize 0 1e-6 1000 10000")`.
- **A small system gains little** from many processes, because each process holds only a
  few atoms. One process with the threads of LAMMPS is as fast, for example with Kokkos:
  `cmdargs=["-k", "on", "t", "8", "-sf", "kk"]`.

## See also

- [The LAMMPS calculator](../simulation/potentials/lammps.md) and [On many
  processes](../simulation/processes.md).
- [Running molecular dynamics](../simulation/running.md) and [Records and
  frames](../simulation/records.md).
- [Common neighbor analysis](../analysis/cna.md).

Next, in Pictures and figures: [A movie that flies through a crystal](movie.md).
