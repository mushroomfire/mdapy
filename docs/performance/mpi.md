# Molecular dynamics on many processes

MDAPY and LAMMPS run the same molecular dynamics at constant energy, split among 4 to 40
processes of one thread each with MPI, with six potentials of the [GPU
benchmarks](gpu.md): copper with the EAM of Zhou et al. and with a Morse potential at 600
K, nickel with ADP at 600 K, argon with Lennard-Jones at 60 K, and silicon with
Stillinger–Weber and Tersoff at 1000 K, each at about 250 000 and 2 million atoms,
Lennard-Jones at half as many: MDAPY's own dynamics [on many processes](../simulation/processes.md), and LAMMPS through MDAPY's
[LAMMPS calculator](../simulation/potentials/lammps.md). Both read the same files: the
`eam/alloy` file written by `EAM.zhou(["Cu"]).write(path)`, and the `Ni.adp`, `Si.sw` and
`Si.tersoff` of LAMMPS. MDAPY runs the first 50 steps, of 2 fs for copper and nickel, 5 fs
for argon and 1 fs for silicon; both codes start from its atoms and velocities, so that
both build the neighbor list of moving atoms, not of the perfect crystal, and are timed
over the next 100; `benchmarks/processes.py` runs them.

## Results

A node of the Triton cluster of Aalto University with two Intel Xeon Gold 6230, 40 cores,
OpenMPI 4.1.6 and GCC 12.3.0, the processes started by `srun --mpi=pmix`, on 24 December
2026. MDAPY 2.4 in development, built with `pip install .`, with its skin of 1 Å; LAMMPS
stable_30Sep2026 with MPI and the MANYBODY package, `newton on`, once with the same skin of
1 Å and once with its default of 2 Å. Each time is the best of three runs, taken in three
rounds over all the rows on that one node.

The times are those of the steps alone. Both codes set up a run before its first step,
MDAPY with the forces, LAMMPS with its neighbor list and the forces; a run of no steps is
timed on its own and taken off, 1 to 2 % of the 100 steps of MDAPY and 2 to 6 % of those of
LAMMPS. The ratios below are those of the faster of the two times of LAMMPS.

![The speed of MDAPY over that of LAMMPS on 4 to 40 processes, for six potentials](images/mpi.png)

*The speed of MDAPY over that of LAMMPS, the shorter time of a step of LAMMPS over that
of MDAPY: above 1 MDAPY is the faster. Lennard-Jones has half as many atoms.*

### What they show

- MDAPY is the faster with five of the six potentials in every row: 1.19 to 1.35 times the
  speed of LAMMPS with EAM, 1.20 to 1.33 with Morse, 1.16 to 1.25 with ADP, 1.05 to 1.17
  with Tersoff and 1.03 to 1.14 with Stillinger–Weber.
- With Lennard-Jones LAMMPS is the faster where a process has few atoms: with 131 072 atoms
  MDAPY runs at 0.97 of its speed on 16 processes and at 0.91 on 40. With 1 048 576 atoms
  the two are equal on 40 processes, and in the other rows MDAPY is 1.05 to 1.07 times as
  fast.
- The OPT package of LAMMPS, not in the table, is faster than MDAPY for Lennard-Jones in every
  row: on a node with two Xeon Gold 6248, MDAPY runs at 0.73 to 0.85 of its speed.
- The loop time LAMMPS prints itself, compared for the smaller systems of two potentials with
  the skin of 1 Å, is up to 9 % shorter than the time here. Against it MDAPY runs at 1.17 to
  1.29 times the speed with EAM, and at 1.02, 0.88 and 0.90 with Lennard-Jones on 4, 16 and
  40 processes.
- On nodes with two Xeon Gold 6248, the two codes on different nodes and the setup of MDAPY
  left in its times, the ratios are 1.13 to 1.30 with EAM, 1.15 to 1.31 with Morse, 1.13 to
  1.23 with ADP, 1.02 to 1.11 with Tersoff, 0.99 to 1.12 with Stillinger–Weber and 0.77 to
  1.10 with Lennard-Jones, the lowest of each on 40 processes.
- Lennard-Jones gains the most from the smaller skin in LAMMPS; ADP is faster there with
  2 Å.
- Earlier versions of this page showed MDAPY at 0.66 to 1.12 times the speed of LAMMPS, before
  its pair potentials, EAM and ADP were made faster: see the [release
  notes](../about/release-notes.md).
- Each process of one thread computes each pair of atoms and each term of three bodies
  once, as LAMMPS does with `newton on`, the pairs across the faces of its brick shared
  half and half with the processes beside it.

### Times

The time of a step in ms, without the setup of the run, the best of three runs; \* where
the three differ by more than 5 %.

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
