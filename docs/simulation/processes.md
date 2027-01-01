# On many processes

<p class="runs-on" markdown>**Runs on** the processor, on many processes with MPI · a [GPU](gpu.md) for each process · [LAMMPS](in-lammps.md) splits its own runs, see [LAMMPS on many processes](../examples/mpi.md)</p>

When a system is too large or too slow for one process, many processes can share it, on one
machine or on several nodes of a cluster. Start the same script with `mpirun`. MDAPY then
cuts the box into bricks, one for each process. Each process moves the atoms in its brick
and keeps copies of the atoms near it. The results are those of a run on one process, apart
from rounding, because the forces are summed in another order.

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics

crystal = build_crystal(
    "fcc", 3.615, elements="Cu", repeat=(50, 50, 50)
)  # 500 000 atoms
potential = EAM.zhou(["Cu"])

with MolecularDynamics(crystal, potential, timestep=0.002, log="md.log") as md:
    md.velocities(600, seed=1)
    md.run(
        10_000,
        ensemble="npt",
        temperature=300,
        pressure=0.0,
        thermo=500,
        restart="md.restart",
        restart_every=5000,
    )
    thermo = md.thermo
```

Save the script as `heat.py` and run it on 16 processes with one thread each:

```bash
MDAPY_NUM_THREADS=1 mpirun -np 16 python heat.py
```

On a cluster with Slurm, `srun` starts the processes. It needs the MPI plugin that your
cluster uses, often PMIx:

```bash
MDAPY_NUM_THREADS=1 srun -n 64 --mpi=pmix python heat.py
```

## What it needs

Install [mpi4py](https://mpi4py.readthedocs.io) with `pip install mpi4py`. It must be built
with the same MPI that starts the processes.

MDAPY splits a simulation when it sees that `mpirun` or `mpiexec` has started more than one
process, or `srun` with the plugin for PMIx or PMI-2 (`--mpi=pmix`, `--mpi=pmi2`). With
another launcher, put `from mpi4py import MPI` in the script before it creates the
`MolecularDynamics`.

## Every process runs the script

Each process runs the whole script from beginning to end. All of them must therefore make
the same calls of `MolecularDynamics` in the same order. Each process gets the complete
results: `system`, `thermo` and the frames of `save_every` and `iterate` are the same
everywhere.

The log and the restart files are written by the main process, which has rank 0. When your
script writes files itself, let only the main process do so, but let every process read the
frames:

<!-- skip-test -->
```python
import mdapy
from mpi4py import MPI

main = MPI.COMM_WORLD.rank == 0

with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    for frame in md.iterate(10_000, save_every=1000, ensemble="nvt", temperature=900):
        if main:
            mdapy.io.write(f"frame.{frame.info['timestep']}.xyz", frame)
```

A restart file does not depend on the number of processes. A run that stopped on 16
processes can continue on 32, or on one.

The processes must start from the same system and use the same settings. MDAPY checks this
when you create the `MolecularDynamics`, in `velocities` and at each run, and every process
raises `InvalidParameter` if one differs. This catches a common mistake. If each process had
its own temperature, for example, the result would be one system whose parts are at
different temperatures. To run different simulations at the same time, see
[below](#a-simulation-on-each-process).

If one process fails during a run, all of them end:

- When the others also reach the end of the run or fail, each process that failed raises its
  own error, and the others raise a `RuntimeError`.
- When the others are waiting for the one that failed, it prints its error after 30 s and
  ends the job. Otherwise the job would wait until the queue stops it.

The same holds for `minimize`, `neb` and [path-integral dynamics](pimd.md). It does not
cover a process that stops reading the frames of `iterate` before the others: they would
wait for it. Let all the processes stop at the same frame.

## A simulation on each process

You can also use MPI to run many independent simulations, for example one temperature or one
seed per process. With `comm=MPI.COMM_SELF` each process runs a simulation of its own, as if
it were alone:

<!-- skip-test -->
```python
from mpi4py import MPI

world = MPI.COMM_WORLD
temperature = 300 + 100 * world.rank

with MolecularDynamics(
    crystal, potential, timestep=0.002, log=f"md.{world.rank}.log", comm=MPI.COMM_SELF
) as md:
    md.velocities(temperature, seed=1)
    md.run(10_000, ensemble="nvt", temperature=temperature)
```

To give each simulation several processes, pass a communicator of a group.
`MPI.COMM_WORLD.Split(world.rank // 4)`, for example, makes groups of four.

`minimize`, `neb` and the [LAMMPS calculator](potentials/lammps.md) accept `comm` too. For
the LAMMPS calculator it names the processes on which LAMMPS computes, so `MPI.COMM_SELF`
gives each process a LAMMPS of its own. `neb` distributes its images over the processes, and
each process computes its own images. It therefore refuses a LAMMPS calculator that runs on
several processes, unless `neb` itself has `comm=MPI.COMM_SELF`. All the processes then
compute each image together.

## What it runs

The splitting works with all ensembles, and with all [controls](controls.md) except four:
`SwapAtoms`, `ChangeElements`, `ExchangeAtoms` and `SpinLangevin` run on one process, as do simulations with [magnetic
moments](spin-lattice.md) in general.

It works with these potentials:

- [EAM](potentials/eam.md), [ADP](potentials/adp.md), [MEAM](potentials/meam.md),
  [Tersoff](potentials/tersoff.md), [Stillinger–Weber](potentials/stillinger-weber.md) and
  the [pair potentials](potentials/pair-potentials.md);
- [MIRAP](potentials/mirap.md), [NEP](potentials/nep.md) and [models of
  PyTorch](potentials/torch.md);
- an [`Overlay`](potentials/overlay.md) of these.

Other calculators run on one process, for example [DFT-D3](potentials/d3.md),
[VASP](potentials/vasp.md) and those of ASE. With a [LAMMPS](potentials/lammps.md) potential
the dynamics runs in LAMMPS, which splits it itself.

Three methods share their work in another way:

- [Path-integral dynamics](pimd.md#on-many-processes) distributes the beads, not the atoms.
- [`neb`](neb.md#on-many-processes) distributes its images, with any calculator.
- In an [energy minimization](minimize.md) every process keeps all the atoms and takes the
  same steps. The processes share only the forces, each for the atoms of its brick.

## How the box is split

You need this section only if you want to know what limits the number of processes, or why a
run is slower than expected.

**Bricks.** The box is cut into a grid of bricks with the smallest possible surface between
them, as `processors * * *` of LAMMPS does it. For example, 16 processes cut a cube into 2 ×
2 × 4 bricks.

**Ghosts.** To compute the forces on its own atoms, a process also needs the atoms around
its brick. It keeps copies of them, called ghosts, up to a certain reach plus a skin of 1 Å.
The reach is the cutoff of the potential for most potentials on the processor. The box must
be thicker than the reach plus the skin along each vector along which it is cut. The bricks
themselves may be thinner, because ghosts are passed on from brick to brick. Along a vector
that is not cut, the box stays periodic and needs no ghosts.

For many-body potentials the processes exchange more than positions within each step. For
EAM they send the slope of the embedding function of each atom to its ghosts. For Tersoff,
MEAM and NEP they send the forces on the ghosts back to the atoms.

MIRAP on the processor computes the atoms and the ghosts together and needs a longer reach,
twice the sum of its cutoff and the cutoffs of its message layers. For the models of mirap
with a cutoff of 6 Å this is 12 Å without message layers and 24 Å for the XL models. [On a
GPU](#with-a-gpu-each) MIRAP needs only the cutoff. If a model has composition experts, they
are merged for the composition of the whole system, not of each brick. [Models of
PyTorch](potentials/torch.md) are computed in the same way as MIRAP on the processor.

**Moving atoms.** In most steps the ghosts only follow their atoms. When the atoms or the
box have changed so much that a pair could be missed, atoms that have left a brick go to the
process of their new brick, and the ghosts are determined anew. In a box that does not
change, this happens when an atom has moved half the skin.

**Balance.** Atoms can crowd into some of the bricks, for example in a film with vacuum
above it, a cluster, or a crystal behind a shock. MDAPY then moves the faces of the bricks
so that each process has about the same number of atoms, like `balance` of LAMMPS with the
style `shift`. In LAMMPS you ask for this with `fix balance`, in MDAPY it is automatic. It
happens when the neighbor lists are built and the process with the most atoms has more than
1.1 times the mean. No brick becomes thinner than a tenth of an evenly cut one.

As an example, take a copper film of 14 lattice planes in a box twice as high as the film,
cut into 4 bricks along the normal. With even bricks two processes would have no atoms.
After the faces have moved, each has 3 or 4 planes.

**Growing films.** A run with a [`Deposit`](deposition.md) chooses its grid anew when it
starts. It counts the box only up to the height that the atoms reach at that moment, without
the vacuum above. A thin film is therefore cut only in its plane, each brick reaches from
the bottom of the box to the top, and the film grows equally on every process. For a film
100 Å wide and 20 Å thick on 16 processes, the process with the most work has 2000 atoms and
ghosts. With the grid for a box 130 Å high it would have 4500. A thicker film is cut along
its height too, and the faces follow as it grows. The grid stays for the following runs
until another run with a `Deposit`.

**Threads.** Use one thread per process and as many processes as cores: set
`MDAPY_NUM_THREADS=1`. With one thread, each pair of atoms of EAM, ADP and the pair
potentials is computed only once among all the processes, as in LAMMPS with `newton on`, and
the forces on the ghosts are sent back to their atoms. With several threads each atom
computes all of its pairs itself, so that no two threads write to the same atom, and this
takes longer. [Performance](../performance/mpi.md) compares the times with those of LAMMPS.

The forces are summed in an order that depends on the number of processes and threads, so
their last digits differ.

## With a GPU each

If the potential has `device="cuda"`, each process keeps its atoms and their ghosts on a GPU
and computes the steps there, as on [one GPU](gpu.md). One GPU does not need this: a single
process, with the whole simulation on its GPU, is then the fastest.

In most steps the GPUs exchange only the positions of the ghosts, the values that the
potential needs from them, and the few sums for the thermostat and the barostat. The
neighbor list is built again when the atoms and the box have moved so far that a pair could
be missed, as on the processor. At a build the atoms go to the processes of their bricks,
whose faces move as on the processor, and the ghosts are determined anew.

How far the ghosts reach, in addition to the skin, and what is exchanged depends on the
potential:

| Potential | Reach of the ghosts | Exchanged besides the positions |
|---|---|---|
| Pair potentials | the cutoff | nothing |
| EAM | the cutoff | the slopes of the embedding functions, from the atoms to their ghosts |
| Stillinger–Weber, Tersoff | the cutoff | the forces on the ghosts, back to their atoms, and their virials under a heat field |
| NEP, MIRAP | the cutoff | the forces on the ghosts, back to their atoms, and their virials whenever virials are computed. For the message layers of MIRAP, such as the one of its size XL, also the features of the atoms to their ghosts, and on the way back the derivatives of the energy by the features of the ghosts. Under a heat field these come with three more numbers for each feature, for the virials of the atoms |
| [MIRAP-X](potentials/mirap.md#mirap-x) | the cutoff | the same as for MIRAP. Before each layer the ghosts receive the normalized features that the layer reads, and on the way back their atoms receive the derivatives of the energy by these features |
| ADP, MEAM | twice the cutoff | nothing |

A [`Deposit`](deposition.md) does not run with a GPU for each of several processes. Use one
GPU, or many processes on the processor.

### Sending from GPU to GPU

If your MPI can send the memory of a GPU directly, the data goes from GPU to GPU over NVLink
or PCIe. Such an MPI is often called GPU-aware or CUDA-aware. Otherwise the data goes
through the memory of the host, which takes longer.

MDAPY detects this by itself only for an Open MPI built with CUDA, which it asks with
`MPIX_Query_cuda_support`. For any other MPI, including one built for AMD GPUs, or to decide
yourself, set `MDAPY_GPU_AWARE_MPI` to `1` or `0` on every process:

```bash
MDAPY_GPU_AWARE_MPI=1 srun --ntasks-per-node=4 --gpus-per-node=4 --mpi=pmix python heat.py
```

Set `1` only if the MPI really can do this, because the processes crash otherwise.

### A GPU for each process

The processes on a machine take its GPUs in turn. The first process takes the first GPU, the
second process the second, and so on. When there are more processes than GPUs, they start
again from the first GPU. MDAPY reads the number of each process on its machine from the
launcher (`OMPI_COMM_WORLD_LOCAL_RANK` of Open MPI, `MPI_LOCALRANKID` of MPICH,
`SLURM_LOCALID` of Slurm). On a cluster whose nodes have 4 GPUs each:

```bash
srun -N 2 --ntasks-per-node=4 --gpus-per-node=4 --mpi=pmix python heat.py
```

Do not add `--gpu-bind=none`. When the GPUs of the job are spread unevenly over the
processors of the node, Slurm 26.05 can then give the processes a `CUDA_VISIBLE_DEVICES` in
which some of the GPUs are missing. Some processes share a GPU while another GPU is idle.
MDAPY compares the GPUs of the processes at the start of a simulation or a minimization, and
the first process gives a `UserWarning` when this happens. There is no warning when there
are more processes than GPUs and every GPU has some.

## Errors

`MolecularDynamics`, `minimize` and `neb` raise `InvalidParameter`:

- when `comm` is not a communicator of mpi4py, or mpi4py is not installed;
- on every process, when the processes of one simulation have different systems or options.

`MolecularDynamics` on several processes also raises it for:

- a calculator that cannot be split, or magnetic moments;
- a box that is thinner than the reach of the ghosts and the skin along a vector along which
  it is cut. `minimize` raises it for such a box too. Use fewer processes.

A run raises it when:

- the box shrinks until it is that thin;
- a `Switch` turns to a potential with a longer reach than the box allows;
- it has a `SwapAtoms`, a `ChangeElements` or an `ExchangeAtoms`, or a `Deposit` with a GPU for each process;
- an atom moves farther than one brick between two builds of the neighbor lists. This is a
  sign that the time step is far too long.
