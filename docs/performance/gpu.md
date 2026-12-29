# Molecular dynamics on the GPU

This page compares MDAPY with the KOKKOS package of LAMMPS. Both run the same molecular
dynamics at constant energy on one NVIDIA GPU, in mixed and in double precision, with 16 000
to 2 million atoms. The seven potentials are those that both programs can run on the
[GPU](../simulation/gpu.md): EAM, Lennard-Jones, Morse, ADP, Stillinger–Weber, Tersoff and
MEAM. The end of the page shows runs [on several GPUs](#on-several-gpus-of-a-node), also with
NEP and MIRAP.

## Results

The runs used a node of the Triton cluster of Aalto University with an NVIDIA Tesla
V100-PCIE-32GB (Volta, driver 580.173.02) and an Intel Xeon Gold 6134; MEAM ran on another
node of the same kind. Both programs were built with CUDA 12.6.2 and GCC 13.3.0:

- MDAPY 2.4 in development, with `-Ccmake.define.MDAPY_CUDA=ON
  -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=70`.
- LAMMPS stable_30Sep2026 with KOKKOS for this GPU (`Kokkos_ARCH_VOLTA70`), built once with
  `KOKKOS_PREC=mixed` and once in double precision.

![Atom-steps per second of MDAPY and LAMMPS KOKKOS on one V100 against the number of atoms](images/gpu.png)

*The number of atom-steps per second: higher is faster. Solid lines are in mixed precision,
dashed lines in double. For KOKKOS, the faster of its neighbor lists is shown at each size.*

### What they show

- **Mixed precision**: MDAPY is faster for five potentials at every size: 1.25 to 1.48 times
  for EAM, 1.09 to 1.39 for Lennard-Jones, 1.08 to 1.20 for Morse, 2.26 to 3.02 for ADP and
  3.33 to 3.44 for MEAM. For Stillinger–Weber and Tersoff it is 1.09 to 1.14 times as fast up
  to 262 144 atoms, and 0.98 to 1.04 times as fast for the larger systems.
- **Double precision**: MDAPY is faster for four potentials at every size: 2.27 to 2.64 times
  for ADP, 3.25 to 3.33 for MEAM, 1.06 to 1.29 for EAM and 1.01 to 1.14 for Morse. For
  Lennard-Jones it is 1.22 times as fast for the smallest system and 0.97 to 1.04 times as
  fast for the others. KOKKOS is faster for Stillinger–Weber and Tersoff. There MDAPY runs at
  0.97 to 0.99 of the speed of KOKKOS for 32 768 atoms, and at 0.76 to 0.85 from 262 144 atoms
  on.
- **Repeatable runs**: for the many-body potentials, MDAPY sums the forces on each atom from
  the derivatives of its pairs in a fixed order, so a run repeats to the last bit. KOKKOS adds
  the forces with atomic operations, in the order in which the threads reach them.

### Times

The tables list the time of a step in ms. For KOKKOS it is the time with the faster of its
neighbor lists.

#### Cu, EAM of Zhou et al.

| Atoms | MDAPY, mixed | KOKKOS, mixed | MDAPY, double | KOKKOS, double |
|---:|---:|---:|---:|---:|
| 32,000 | 0.40 | 0.59 | 0.49 | 0.63 |
| 256,000 | 1.69 | 2.25 | 2.67 | 3.04 |
| 864,000 | 5.02 | 6.50 | 8.48 | 9.16 |
| 2,048,000 | 11.46 | 14.32 | 19.49 | 20.70 |

#### Ar, Lennard-Jones

| Atoms | MDAPY, mixed | KOKKOS, mixed | MDAPY, double | KOKKOS, double |
|---:|---:|---:|---:|---:|
| 16,384 | 0.13 | 0.16 | 0.13 | 0.16 |
| 131,072 | 0.34 | 0.47 | 0.48 | 0.50 |
| 442,368 | 1.02 | 1.22 | 1.39 | 1.43 |
| 1,048,576 | 2.34 | 2.56 | 3.08 | 2.98 |

#### Cu, Morse

| Atoms | MDAPY, mixed | KOKKOS, mixed | MDAPY, double | KOKKOS, double |
|---:|---:|---:|---:|---:|
| 32,000 | 0.21 | 0.25 | 0.26 | 0.29 |
| 256,000 | 0.99 | 1.07 | 1.21 | 1.22 |
| 864,000 | 2.95 | 3.54 | 3.90 | 4.44 |
| 2,048,000 | 6.73 | 7.73 | 9.03 | 9.72 |

#### Ni, ADP

| Atoms | MDAPY, mixed | KOKKOS, mixed | MDAPY, double | KOKKOS, double |
|---:|---:|---:|---:|---:|
| 32,000 | 0.52 | 1.18 | 0.72 | 1.64 |
| 256,000 | 3.19 | 8.99 | 4.53 | 11.93 |
| 864,000 | 10.25 | 30.92 | 15.15 | 36.39 |
| 2,048,000 | 23.97 | 69.73 | 36.79 | 83.66 |

#### Si, Stillinger-Weber

| Atoms | MDAPY, mixed | KOKKOS, mixed | MDAPY, double | KOKKOS, double |
|---:|---:|---:|---:|---:|
| 32,768 | 0.25 | 0.28 | 0.33 | 0.32 |
| 262,144 | 1.20 | 1.38 | 1.86 | 1.57 |
| 884,736 | 3.79 | 3.84 | 5.95 | 4.79 |
| 2,097,152 | 9.10 | 8.88 | 14.14 | 11.06 |

#### Si, Tersoff

| Atoms | MDAPY, mixed | KOKKOS, mixed | MDAPY, double | KOKKOS, double |
|---:|---:|---:|---:|---:|
| 32,768 | 0.19 | 0.21 | 0.26 | 0.25 |
| 262,144 | 0.82 | 0.89 | 1.43 | 1.16 |
| 884,736 | 2.49 | 2.58 | 4.52 | 3.52 |
| 2,097,152 | 5.85 | 5.94 | 10.74 | 8.17 |

#### Cu, MEAM

| Atoms | MDAPY, mixed | KOKKOS, mixed | MDAPY, double | KOKKOS, double |
|---:|---:|---:|---:|---:|
| 32,000 | 2.03 | 6.79 | 2.71 | 8.98 |
| 256,000 | 12.37 | 42.59 | 18.02 | 59.98 |
| 864,000 | 41.14 | 137.07 | 58.70 | 190.70 |
| 2,048,000 | 97.42 | 325.15 | 139.00 | 458.73 |

## How it was measured

- **The systems** are fcc copper at 600 K with a time step of 2 fs for EAM, Morse and MEAM,
  fcc nickel at 600 K and 2 fs for ADP, diamond silicon at 1000 K and 1 fs for
  Stillinger–Weber and Tersoff, and fcc argon at 60 K and 5 fs for Lennard-Jones.
- **The potentials** are the EAM of Zhou et al. for copper, written by MDAPY; Lennard-Jones
  with ε = 0.0104 eV and σ = 3.40 Å, cut at 8.5 Å; Morse with D0 = 0.3429 eV,
  α = 1.3588 Å⁻¹ and r0 = 2.866 Å, cut at 6.5 Å; and `Ni.adp`, `Si.sw`, `Si.tersoff`, and
  `library.meam` with `Cu.meam` from the potentials folder of LAMMPS.
- **The start**: MDAPY builds the crystal, gives the atoms the velocities of the temperature
  and runs 50 steps at constant energy. Both programs start from this state and are timed
  over the next 300 steps. In this way both build the neighbor list of moving atoms, not of
  the perfect crystal, and rebuild it equally often. Both use a skin of 1 Å and check the
  list at every step.
- **The time** of LAMMPS is the loop time that it reports. The time of MDAPY is that of
  `run`, which also computes the forces once at the start and records the state at the end.
- **The neighbor lists of KOKKOS**: it ran with full lists and Newton's third law off, its
  default on GPUs, and with half lists and the law on, and the faster of the two counts. Its
  Stillinger–Weber, Tersoff and MEAM need the law on, so they ran with half lists only.

## Running it

The script is `benchmarks/gpu.py` in the source repository. The environment variables below
name the LAMMPS executables, and the script leaves out an executable that is not given.
`LAMMPS_POTENTIALS` is the potentials folder of LAMMPS.

```bash
LMP_KOKKOS_MIXED=/path/to/kokkos-mixed/lmp LMP_KOKKOS_DOUBLE=/path/to/kokkos/lmp \
    LAMMPS_POTENTIALS=/path/to/lammps/potentials python benchmarks/gpu.py run --output gpu.json
python benchmarks/gpu.py table gpu.json
python benchmarks/gpu.py plot gpu.json gpu.png
```

## On several GPUs of a node

Here MDAPY's own dynamics runs [on many processes](../simulation/processes.md#with-a-gpu-each),
with one MPI process on each GPU, and is compared with LAMMPS with KOKKOS and MPI. The runs are
in mixed precision on 1, 2 and 4 GPUs of one node, for the largest systems of the cases above
and a larger one for EAM. ADP and MEAM are not part of this comparison.

The node belongs to the Triton cluster of Aalto University and has four NVIDIA Tesla
V100-PCIE-32GB (driver 580.173.02), two on the PCIe of each of its two processors, without
NVLink. MDAPY 2.4 in development with mpi4py and LAMMPS stable_30Sep2026 ran on OpenMPI 5.0.3
built with CUDA. Such an MPI reads the memory of the GPUs directly, and MDAPY uses this, as
KOKKOS does by default.

The processes were started by `srun --mpi=pmix --gpus-per-task=1 --gpu-bind=none`. This gave
each process a GPU of its own on the nodes used here, but it
[does not on every node](../simulation/processes.md#a-gpu-for-each-process). Use the commands
at the [end of this page](#running-it_1) instead.

| Milliseconds per step | Atoms | 1 GPU, MDAPY | KOKKOS | 2 GPUs, MDAPY | KOKKOS | 4 GPUs, MDAPY | KOKKOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cu, EAM of Zhou et al. | 2,048,000 | 11.52 | 14.29 | 6.58 | 8.20 | 4.09 | 4.82 |
| Cu, EAM of Zhou et al. | 8,388,608 | 47.65 | 63.57 | 24.98 | 32.64 | 13.46 | 17.08 |
| Ar, Lennard-Jones | 1,048,576 | 2.34 | 2.60 | 1.62 | 1.72 | 1.18 | 1.15 |
| Cu, Morse | 2,048,000 | 6.73 | 7.73 | 4.26 | 4.50 | 2.73 | 2.74 |
| Si, Stillinger–Weber | 2,097,152 | 9.14 | 8.86 | 5.21 | 4.97 | 3.26 | 3.09 |
| Si, Tersoff | 2,097,152 | 5.84 | 5.94 | 3.73 | 3.51 | 2.46 | 2.27 |

### What they show

- **On 4 GPUs** MDAPY runs at 1.18 to 1.27 times the speed of KOKKOS for EAM, 1.00 for Morse,
  0.97 for Lennard-Jones, 0.95 for Stillinger–Weber and 0.92 for Tersoff.
- **On 2 GPUs** it runs at 1.25 to 1.31 times the speed for EAM, 1.06 for Morse, 1.06 for
  Lennard-Jones, 0.95 for Stillinger–Weber and 0.94 for Tersoff.
- **Without a CUDA-aware MPI** the data goes through the memory of the host, which is slower.
  With `MDAPY_GPU_AWARE_MPI=0`, which forces this, 4 GPUs need 5.32 ms per step for EAM with
  2 048 000 atoms, 1.83 ms for Lennard-Jones and 3.64 ms for Tersoff.
- **NEP**, measured in MDAPY alone with the UNEP-v1 model of [Song et al.
  (2024)](../reference/references.md#song2024) for fcc copper at 600 K in mixed precision: a
  step of 864 000 atoms takes 26.1, 15.1 and 8.9 ms on 1, 2 and 4 GPUs, and a step of
  256 000 atoms 8.1, 5.0 and 3.0 ms.

### MIRAP

The first table lists the milliseconds per step on one GPU with the
[MIRAP](../simulation/potentials/mirap.md) models trained on OMat24. The system is diamond at
3000 K with a time step of 1 fs, in mixed precision. A step of 1 ms gives 86.4 ns a day.

| GPU | Atoms | S | M | L | XL |
|---|---:|---:|---:|---:|---:|
| V100 | 512 | 0.47 | 0.65 | 0.88 | 1.40 |
| V100 | 8,000 | 1.09 | 1.93 | 3.65 | 8.08 |
| V100 | 125,000 | 10.4 | 21.8 | 43.4 | 105 |
| A100 | 512 | 0.39 | 0.48 | 0.65 | 1.09 |
| A100 | 8,000 | 0.86 | 1.25 | 2.02 | 4.44 |
| A100 | 125,000 | 5.2 | 10.3 | 19.6 | 53.5 |
| A100 | 729,000 | 26.6 | 55.0 | 108.6 | 303.9 |
| GH200 | 512 | 0.30 | 0.35 | 0.45 | 0.77 |
| GH200 | 8,000 | 0.53 | 0.74 | 1.18 | 2.43 |
| GH200 | 125,000 | 2.9 | 5.3 | 9.6 | 26.2 |

The runs below show how MDAPY scales over several GPUs. They were made before the kernels of
MIRAP became faster, so their times on one GPU are longer than MDAPY needs now. The models have
the sizes S, M and L, without message layers. The system is fcc Cr50Co30Ni20 in mixed precision,
on four V100-PCIE-32GB of one node with MDAPY 2.4 in development.

The table lists the milliseconds per step and, in brackets, the parallel efficiency. For a
system of fixed size, this is the time on one GPU divided by the number of GPUs times the time
on them. Where the number of atoms on each GPU is fixed, it is the time on one GPU divided by
the time on several.

| Atoms | GPUs | S | M | L |
|---|---:|---:|---:|---:|
| 1,000,188 | 1 | 59.5 | 143.0 | 317.9 |
| 1,000,188 | 2 | 32.1 (93 %) | 74.2 (96 %) | 159.7 (100 %) |
| 1,000,188 | 4 | 17.3 (86 %) | 38.8 (92 %) | 82.2 (97 %) |
| 1,000,188 for each GPU | 2 | 62.2 (96 %) | 145.7 (98 %) | 323.4 (98 %) |
| 1,000,188 for each GPU | 4 | 64.8 (92 %) | 150.3 (95 %) | 327.9 (97 %) |
| 256,000 | 1 | 14.5 | 36.2 | 80.0 |
| 256,000 | 2 | 8.6 (84 %) | 20.0 (91 %) | 41.9 (95 %) |
| 256,000 | 4 | 5.4 (68 %) | 11.2 (81 %) | 22.3 (90 %) |

The next table is for the size XL, which has one message layer and was trained on the same
data. The alloy is the same, and the runs were also on four V100-PCIE-32GB of one node, with
OpenMPI 4.1.6 built with CUDA. At constant pressure, each step also computes the virial:

| Atoms | GPUs | XL, constant volume | XL, constant pressure |
|---|---:|---:|---:|
| 256,000 | 1 | 188.3 | 191.3 |
| 256,000 | 2 | 98.7 (95 %) | 100.0 (96 %) |
| 256,000 | 4 | 52.4 (90 %) | 53.7 (89 %) |
| 1,000,188 | 1 | 762.6 | 765.8 |
| 1,000,188 | 2 | 392.6 (97 %) | 394.6 (97 %) |
| 1,000,188 | 4 | 200.7 (95 %) | 203.7 (94 %) |
| 500,000 for each GPU | 1 | 379.2 | |
| 500,000 for each GPU | 2 | 386.3 (98 %) | |
| 500,000 for each GPU | 4 | 398.9 (95 %) | |

Each case of MIRAP ran once, except those of 256 000 atoms at constant pressure, which ran
twice; the table gives their mean.

XL needs much memory. In mixed precision, one V100 of 32 GB could hold 1 000 188 atoms of this
alloy, at constant volume and at constant pressure. Four of them could hold 3 456 000 atoms at
constant volume, 864 000 on each. These are the largest sizes that were tried, and with 31 GiB
in use they leave little room for more. These runs had 220 steps, because the memory grows
when the neighbor list is built again.

The last table is for [MIRAP-X](../simulation/potentials/mirap.md#mirap-x) with the released
model `mirap-x-omat`. The alloy and the GPUs are the same, the volume is constant, and cuBLAS
computes the matrix products. The memory is that in use on the fullest GPU. Each case ran
twice, and the table gives the mean:

| Atoms | GPUs | X | Memory |
|---|---:|---:|---:|
| 16,384 | 1 | 1052 | 18.5 GiB |
| 16,384 | 2 | 543 (97 %) | 10.3 GiB |
| 16,384 | 4 | 288 (91 %) | 6.0 GiB |
| 32,000 | 1 | 2283 | 29.7 GiB |
| 32,000 | 2 | 1062 (108 %) | 18.4 GiB |
| 32,000 | 4 | 549 (104 %) | 10.1 GiB |

With 32 000 atoms the efficiency is above 100 %. One GPU cannot keep all intermediate values of
so many atoms and has to compute some of them again, while two GPUs can keep them all. If none
are kept (`MDAPY_MIRAP_KEEP=0`), the 32 000 atoms need 4.7, 3.4 and 2.6 GiB on 1, 2 and 4 GPUs,
and a step takes 2962, 1502 and 776 ms. These cases ran once.

### How it was measured

- **The comparison with KOKKOS** ran at constant energy with a skin of 1 Å. MDAPY runs 50
  steps on one GPU; both programs start from that state and are timed over 300 steps. KOKKOS
  used full neighbor lists with Newton's third law off for EAM, Lennard-Jones and Morse, and
  half lists with the law on for Stillinger–Weber and Tersoff, which need it.
- **NEP** ran 30 steps from 600 K with a time step of 2 fs. A run from the resulting state
  timed the next 100 steps.
- **MIRAP on one GPU** ran at a constant temperature with MDAPY 2.4 in development. It ran 200
  steps first, and at least the next 100 were timed.
- **MIRAP on several GPUs** ran at a constant temperature of 600 K with a time step of 1 fs. It
  ran 20 steps first. After that, 100 steps were timed for S, M and L, or 200 for 256 000 atoms.
  For XL, 50 steps were timed, or 100 for 256 000 atoms and for 1 000 188 atoms on one GPU. For
  X, 20 steps were timed, or 10 when no intermediate values were kept. The runs at constant
  pressure were at 0 GPa.

### Running it

The script is `benchmarks/gpus.py` in the source repository, which runs a case of
`benchmarks/gpu.py`. The command `start` writes the atoms from which both programs start and
the input of LAMMPS into a folder that also holds the files of the potentials. The command
`mdapy` times MDAPY on the processes on which you start it:

```bash
python benchmarks/gpus.py start eam 80 potentials
srun --ntasks-per-node=4 --gpus-per-node=4 --mpi=pmix \
    python benchmarks/gpus.py mdapy eam mixed potentials
cd potentials && srun --ntasks-per-node=4 --gpus-per-node=4 --mpi=pmix \
    lmp -k on g 4 -sf kk -pk kokkos neigh full newton off -in in.run
```
