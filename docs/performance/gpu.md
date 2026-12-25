# Molecular dynamics on the GPU

MDAPY and LAMMPS run the same molecular dynamics at constant energy on one NVIDIA GPU,
for each potential that MDAPY has on the [GPU](../simulation/gpu.md) and the
KOKKOS package of LAMMPS has too: EAM, Lennard-Jones, Morse, ADP, Stillinger–Weber,
Tersoff and MEAM, from 16 000 to 2 million atoms, in mixed and in double precision.

## Results

A node of the Triton cluster of Aalto University: an NVIDIA Tesla V100-PCIE-32GB (Volta,
driver 580.173.02) and an Intel Xeon Gold 6134, and another of its kind for MEAM. CUDA
12.6.2 and GCC 13.3.0; MDAPY 2.4 in development, built with `-Ccmake.define.MDAPY_CUDA=ON
-Ccmake.define.CMAKE_CUDA_ARCHITECTURES=70`; LAMMPS stable_30Sep2026 with KOKKOS for this
GPU (`Kokkos_ARCH_VOLTA70`), once with `KOKKOS_PREC=mixed` and once in double precision.

![Atom-steps per second of MDAPY and LAMMPS KOKKOS on one V100 against the number of atoms](images/gpu.png)

*How many atom-steps each runs in a second: higher is faster. Solid lines in mixed
precision, dashed in double; for KOKKOS the faster of its neighbor lists at each size.*

### What they show

- **Mixed precision**: MDAPY is the faster for EAM, 1.25 to 1.48 times, Lennard-Jones,
  1.09 to 1.39 times, Morse, 1.08 to 1.20 times, ADP, 2.26 to 3.02 times, and MEAM, 3.33
  to 3.44 times. For Stillinger–Weber and Tersoff it is 1.09 to 1.14 times as fast up to
  262 144 atoms, and 0.98 to 1.04 times for the larger systems.
- **Double precision**: MDAPY is the faster for ADP, 2.27 to 2.64 times, MEAM, 3.25 to
  3.33 times, EAM, 1.06 to 1.29 times, and Morse, 1.01 to 1.14 times. For Lennard-Jones it
  is 1.22 times as fast for the smallest system and 0.97 to 1.04 times for the others. For
  Stillinger–Weber and Tersoff KOKKOS is the faster: MDAPY runs at 0.97 to 0.99 of its
  speed for 32 768 atoms and at 0.76 to 0.85 from 262 144 atoms on.
- The many-body potentials of MDAPY sum the forces of each atom from the derivatives of
  its pairs in an order that does not change, so that a run repeats to the last bit;
  KOKKOS adds them up with atomic operations as the threads find them.

### Times

The time of a step in ms; for KOKKOS the faster of its neighbor lists.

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

- MDAPY builds the crystal, gives it the velocities of a temperature and runs 50 steps at
  constant energy. MDAPY and LAMMPS both start from these atoms and velocities and are
  timed over the next 300 steps, so that both build the neighbor list of moving atoms, not
  of the perfect crystal, and build it again as often. Both have a skin of 1 Å and check
  the list at every step. The systems are fcc copper at 600 K with a time step of 2 fs for
  EAM, Morse and MEAM, fcc nickel at 600 K and 2 fs for ADP, diamond silicon at 1000 K and
  1 fs for Stillinger–Weber and Tersoff, fcc argon at 60 K and 5 fs for Lennard-Jones.
- The potentials: the EAM of Zhou et al. for copper, written by MDAPY; Lennard-Jones
  with ε = 0.0104 eV and σ = 3.40 Å cut at 8.5 Å; Morse with D0 = 0.3429 eV,
  α = 1.3588 Å⁻¹ and r0 = 2.866 Å cut at 6.5 Å; and the files of the potentials
  folder of LAMMPS, `Ni.adp`, `Si.sw`, `Si.tersoff`, and `library.meam` with
  `Cu.meam`.
- LAMMPS reports the time of its loop. The time of MDAPY is that of `run`, which also
  computes the forces and records the state at its start and its end.
- KOKKOS ran with full neighbor lists and Newton's third law off, its default on GPUs,
  and with half lists and the law on; the faster counts. Its Stillinger–Weber, Tersoff
  and MEAM need the law on, so half lists only.

## Running it

The comparison is `benchmarks/gpu.py` in the source repository. It runs the LAMMPS
executables that the environment variables name and leaves out those not given;
`LAMMPS_POTENTIALS` is the potentials folder of LAMMPS.

```bash
LMP_KOKKOS_MIXED=/path/to/kokkos-mixed/lmp LMP_KOKKOS_DOUBLE=/path/to/kokkos/lmp \
    LAMMPS_POTENTIALS=/path/to/lammps/potentials python benchmarks/gpu.py run --output gpu.json
python benchmarks/gpu.py table gpu.json
python benchmarks/gpu.py plot gpu.json gpu.png
```

## On several GPUs of a node

MDAPY's own dynamics [on many processes](../simulation/processes.md#with-a-gpu-each),
one process of MPI on each GPU, against LAMMPS with KOKKOS and MPI, on 1, 2 and 4 GPUs
of one node, in mixed precision, for the largest systems of the cases above.

A node of the Triton cluster of Aalto University with four NVIDIA Tesla V100-PCIE-32GB
(driver 580.173.02), two on the PCIe of each of its two processors, without NVLink. MDAPY
2.4 in development with mpi4py and LAMMPS stable_30Sep2026 ran on OpenMPI 5.0.3 built with
CUDA, so that the memory of the GPUs goes to MPI itself, as KOKKOS does by default. The
processes were started by `srun --mpi=pmix --gpus-per-task=1 --gpu-bind=none`, which gave
each a GPU of its own on the nodes of this page, but
[does not on every node](../simulation/processes.md#a-gpu-for-each-process): the commands
[below](#running-it) do.

| Milliseconds per step | Atoms | 1 GPU, MDAPY | KOKKOS | 2 GPUs, MDAPY | KOKKOS | 4 GPUs, MDAPY | KOKKOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cu, EAM of Zhou et al. | 2,048,000 | 11.52 | 14.29 | 6.58 | 8.20 | 4.09 | 4.82 |
| Cu, EAM of Zhou et al. | 8,388,608 | 47.65 | 63.57 | 24.98 | 32.64 | 13.46 | 17.08 |
| Ar, Lennard-Jones | 1,048,576 | 2.34 | 2.60 | 1.62 | 1.72 | 1.18 | 1.15 |
| Cu, Morse | 2,048,000 | 6.73 | 7.73 | 4.26 | 4.50 | 2.73 | 2.74 |
| Si, Stillinger–Weber | 2,097,152 | 9.14 | 8.86 | 5.21 | 4.97 | 3.26 | 3.09 |
| Si, Tersoff | 2,097,152 | 5.84 | 5.94 | 3.73 | 3.51 | 2.46 | 2.27 |

### What they show

- On 4 GPUs MDAPY runs at 1.18 to 1.27 times the speed of KOKKOS for EAM, 1.00 for Morse,
  0.97 for Lennard-Jones, 0.95 for Stillinger–Weber and 0.92 for Tersoff; on 2 GPUs 1.25
  to 1.31, 1.06, 1.06, 0.95 and 0.94.
- An MPI that does not move the memory of the GPU sends it through the host: with
  `MDAPY_GPU_AWARE_MPI=0` the 4 GPUs take 5.32 ms a step for EAM of 2 048 000 atoms, 1.83
  ms for Lennard-Jones and 3.64 ms for Tersoff.
- NEP, in MDAPY alone: the UNEP-v1 model of Song et al. (2024) for fcc copper at 600 K
  takes 26.1, 15.1 and 8.9 ms a step for 864 000 atoms on 1, 2 and 4 GPUs, and 8.1, 5.0
  and 3.0 ms for 256 000, in mixed precision.

### MIRAP

The sizes S, M and L of mirap, without message layers, trained on OMat24, for fcc
Cr50Co30Ni20 in mixed precision, on four V100-PCIE-32GB of one node, MDAPY 2.4 in development:
milliseconds per step, and in brackets the efficiency, the time of one GPU over that of
several times their number, or over that of several where each has as many atoms as the one.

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

The size XL, with one message layer, trained on the same data, for the same alloy, also on
four V100-PCIE-32GB of one node, on OpenMPI 4.1.6 built with CUDA. At constant pressure
each step computes the virial:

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

Each case of MIRAP ran once, those of 256,000 atoms at constant pressure twice, of which
the mean is given.

XL needs much memory. In mixed precision a V100 of 32 GB took 1,000,188 atoms of this alloy, at
constant volume and at constant pressure, and four of them 3,456,000 at constant volume,
864,000 each. These are the largest sizes tried, and with 31 GiB in use they leave little
room. The runs had 220 steps, for the memory grows when the neighbor list is built again.

### How it was measured

The runs of the tables above, at constant energy, with a skin of 1 Å: MDAPY runs 50 steps
on one GPU, and both codes start from its atoms and are timed over 300. KOKKOS ran with
full neighbor lists and Newton's third law off for EAM, Lennard-Jones and Morse, and with
half lists and the law on for Stillinger–Weber and Tersoff, which need it. NEP ran 30
steps from 600 K with a time step of 2 fs, and a run from its atoms timed the next 100.
MIRAP ran at a constant temperature of 600 K with a time step of 1 fs, 20 steps and then
100 timed, 200 for 256 000 atoms; XL 50, but 100 for 256 000 atoms and for 1 000 188 on
one GPU, at constant pressure with that of 0 GPa.

### Running it

`benchmarks/gpus.py` in the source repository runs a case of `benchmarks/gpu.py`: `start`
writes the atoms both codes start from and the input of LAMMPS into a folder, which holds
the files of the potentials, and `mdapy` times MDAPY on the processes it is started on:

```bash
python benchmarks/gpus.py start eam 80 potentials
srun --ntasks-per-node=4 --gpus-per-node=4 --mpi=pmix \
    python benchmarks/gpus.py mdapy eam mixed potentials
cd potentials && srun --ntasks-per-node=4 --gpus-per-node=4 --mpi=pmix \
    lmp -k on g 4 -sf kk -pk kokkos neigh full newton off -in in.run
```
