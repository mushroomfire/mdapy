# Molecular dynamics on many processes

This page compares MDAPY's own molecular dynamics
[on many processes](../simulation/processes.md) with that of LAMMPS, which MDAPY runs through
its [LAMMPS calculator](../simulation/potentials/lammps.md). Both run the same dynamics at
constant energy on 4 to 40 MPI processes of one thread each. The potentials are six of those
in the [GPU benchmarks](gpu.md):

| System | Potential | Temperature | Time step | Atoms |
|---|---|---:|---:|---|
| copper | EAM of Zhou et al.; Morse | 600 K | 2 fs | 256 000 and 2 048 000 |
| nickel | ADP | 600 K | 2 fs | 256 000 and 2 048 000 |
| silicon | Stillinger–Weber; Tersoff | 1000 K | 1 fs | 262 144 and 2 097 152 |
| argon | Lennard-Jones | 60 K | 5 fs | 131 072 and 1 048 576 |

Both codes read the same files: the `eam/alloy` file written by
`EAM.zhou(["Cu"]).write(path)`, and `Ni.adp`, `Si.sw` and `Si.tersoff` of LAMMPS.

MDAPY runs the first 50 steps. Both codes then start from the atoms and velocities of that
state and are timed over the next 100 steps. In this way both build the neighbor list of
moving atoms and not of the perfect crystal. The script is `benchmarks/processes.py` in the
source repository.

## Results

The runs were made on 24 December 2026 on one node of the Triton cluster of Aalto University
with two Intel Xeon Gold 6230 (40 cores), OpenMPI 4.1.6 and GCC 12.3.0. The processes were
started by `srun --mpi=pmix`.

- MDAPY 2.4 in development was built with `pip install .` and used its skin of 1 Å.
- LAMMPS stable_30Sep2026 was built with MPI and the MANYBODY package and ran with
  `newton on`. It ran once with the same skin of 1 Å and once with its default of 2 Å.

Each time is the best of three runs. The runs were made in three rounds, each over all the
rows of the table.

The times contain the steps only. Before its first step, each code sets up the run: MDAPY
computes the forces, and LAMMPS builds its neighbor list and computes the forces. A run of no
steps measures this setup, and its time is subtracted. The setup is 1 to 2 % of the 100 steps
for MDAPY and 2 to 6 % for LAMMPS.

All ratios below are the time of a step of LAMMPS divided by that of MDAPY, where LAMMPS
counts with the faster of its two skins.

![The speed of MDAPY over that of LAMMPS on 4 to 40 processes, for six potentials](images/mpi.png)

*The speed of MDAPY relative to that of LAMMPS. Above 1, MDAPY is faster. The systems with
Lennard-Jones have half as many atoms as the others.*

### What they show

- **Five of the six potentials**: MDAPY is faster in every row. It runs at 1.19 to 1.35 times
  the speed of LAMMPS with EAM, 1.20 to 1.33 with Morse, 1.16 to 1.25 with ADP, 1.05 to 1.17
  with Tersoff and 1.03 to 1.14 with Stillinger–Weber.
- **Lennard-Jones**: LAMMPS is faster when each process has few atoms. With 131 072 atoms
  MDAPY runs at 0.97 times the speed of LAMMPS on 16 processes and at 0.91 on 40. With
  1 048 576 atoms the two are equally fast on 40 processes. In the other rows MDAPY is 1.05
  to 1.07 times as fast.
- **The OPT package of LAMMPS** is not in the table. For Lennard-Jones it is faster than MDAPY
  in every row: on a node with two Xeon Gold 6248, MDAPY runs at 0.73 to 0.85 times its speed.
- **The loop time that LAMMPS prints** is up to 9 % shorter than the time measured here. The
  two were compared for the smaller systems of EAM and Lennard-Jones with the skin of 1 Å.
  Relative to the loop time, MDAPY runs at 1.17 to 1.29 times the speed of LAMMPS with EAM. With
  Lennard-Jones it runs at 1.02, 0.88 and 0.90 times the speed on 4, 16 and 40 processes.
- **Another kind of node**, with two Xeon Gold 6248, gives similar ratios: 1.13 to 1.30 with
  EAM, 1.15 to 1.31 with Morse, 1.13 to 1.23 with ADP, 1.02 to 1.11 with Tersoff, 0.99 to 1.12
  with Stillinger–Weber and 0.77 to 1.10 with Lennard-Jones. The lowest of each is on 40
  processes. In these runs the two codes were on different nodes, and the times of MDAPY include
  its setup.
- **The skin**: in LAMMPS, Lennard-Jones gains the most from the smaller skin, while ADP is
  faster with 2 Å.
- **Earlier versions of this page** showed MDAPY at 0.66 to 1.12 times the speed of LAMMPS.
  Since then its pair potentials, EAM and ADP have become faster; see the [release
  notes](../about/release-notes.md).

In MDAPY, a process of one thread computes each pair of atoms and each three-body term once,
as LAMMPS does with `newton on`. Two neighboring processes share the pairs across the face
between their bricks half and half.

### Times

The table lists the time of a step in ms without the setup of the run, the best of three
runs. An asterisk (\*) marks times whose three runs differ by more than 5 %.

| Potential | Atoms | Processes | MDAPY, 1 Å | LAMMPS, 1 Å | LAMMPS, 2 Å | faster LAMMPS / MDAPY |
|---|---:|---:|---:|---:|---:|---:|
| EAM (Cu) | 256 000 | 4 | 80.3 | 104.1 | 111.5 | 1.30 |
| EAM (Cu) | 256 000 | 16 | 23.1 | 29.7 | 31.0 | 1.29 |
| EAM (Cu) | 256 000 | 40 | 13.0 | 15.5 | 17.0\* | 1.19 |
| EAM (Cu) | 2 048 000 | 4 | 634.6 | 844.4 | 876.5 | 1.33 |
| EAM (Cu) | 2 048 000 | 16 | 178.3 | 240.5 | 249.4 | 1.35 |
| EAM (Cu) | 2 048 000 | 40 | 96.3 | 125.3 | 134.4 | 1.30 |
| Lennard-Jones (Ar) | 131 072 | 4 | 15.2 | 15.9 | 26.0 | 1.05 |
| Lennard-Jones (Ar) | 131 072 | 16 | 4.91 | 4.74\* | 7.37\* | 0.97 |
| Lennard-Jones (Ar) | 131 072 | 40 | 3.29 | 3.01\* | 3.84 | 0.91 |
| Lennard-Jones (Ar) | 1 048 576 | 4 | 126.0 | 133.0\* | 203.4\* | 1.06 |
| Lennard-Jones (Ar) | 1 048 576 | 16 | 36.8 | 39.4 | 58.8 | 1.07 |
| Lennard-Jones (Ar) | 1 048 576 | 40 | 21.9 | 21.8\* | 31.0 | 1.00 |
| Morse (Cu) | 256 000 | 4 | 61.9 | 81.3 | 89.5 | 1.31 |
| Morse (Cu) | 256 000 | 16 | 17.8 | 22.8 | 24.9 | 1.28 |
| Morse (Cu) | 256 000 | 40 | 10.2 | 12.2\* | 12.8\* | 1.20 |
| Morse (Cu) | 2 048 000 | 4 | 489.0 | 629.7 | 688.6 | 1.29 |
| Morse (Cu) | 2 048 000 | 16 | 137.7 | 183.0 | 200.5\* | 1.33 |
| Morse (Cu) | 2 048 000 | 40 | 75.9 | 100.3\* | 107.5\* | 1.32 |
| Stillinger–Weber (Si) | 262 144 | 4 | 78.5 | 87.7 | 87.4 | 1.11 |
| Stillinger–Weber (Si) | 262 144 | 16 | 22.3 | 24.2 | 24.1 | 1.08 |
| Stillinger–Weber (Si) | 262 144 | 40 | 12.3 | 12.7\* | 12.7 | 1.03 |
| Stillinger–Weber (Si) | 2 097 152 | 4 | 627.1 | 716.6 | 716.3 | 1.14 |
| Stillinger–Weber (Si) | 2 097 152 | 16 | 173.9\* | 198.3 | 196.5\* | 1.13 |
| Stillinger–Weber (Si) | 2 097 152 | 40 | 92.6 | 103.0\* | 103.4\* | 1.11 |
| Tersoff (Si) | 262 144 | 4 | 96.7 | 104.7 | 106.2 | 1.08 |
| Tersoff (Si) | 262 144 | 16 | 27.0 | 29.1 | 29.4 | 1.08 |
| Tersoff (Si) | 262 144 | 40 | 14.6 | 15.3 | 15.5\* | 1.05 |
| Tersoff (Si) | 2 097 152 | 4 | 772.0 | 853.0 | 861.7 | 1.10 |
| Tersoff (Si) | 2 097 152 | 16 | 211.5 | 237.7 | 239.7 | 1.12 |
| Tersoff (Si) | 2 097 152 | 40 | 113.4 | 133.1 | 132.4 | 1.17 |
| ADP (Ni) | 256 000 | 4 | 161.3 | 207.0 | 201.3 | 1.25 |
| ADP (Ni) | 256 000 | 16 | 48.2 | 61.8 | 58.6 | 1.22 |
| ADP (Ni) | 256 000 | 40 | 26.7 | 32.6 | 32.1 | 1.20 |
| ADP (Ni) | 2 048 000 | 4 | 1298.7 | 1639.9 | 1502.5 | 1.16 |
| ADP (Ni) | 2 048 000 | 16 | 369.6 | 477.1 | 442.5 | 1.20 |
| ADP (Ni) | 2 048 000 | 40 | 212.1\* | 261.3 | 246.5 | 1.16 |
