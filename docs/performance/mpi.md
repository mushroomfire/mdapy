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

!!! note "Before the faster pair potentials"
    These times were taken before `EAM`, `ADP` and the pair potentials were made faster for
    MDAPY 2.4, by 20 to 30 % on one thread. They are being measured again.

Nodes of the Triton cluster of Aalto University with two Intel Xeon Gold 6248, 40 cores,
OpenMPI 4.1.6 and GCC 12.3.0, the processes started by `srun --mpi=pmix`. MDAPY 2.4 in
development, built with `pip install .`, with its skin of 1 Å; LAMMPS stable_30Sep2026
with MPI and the MANYBODY package, `newton on`, once with the same skin of 1 Å and once
with its default of 2 Å. Each time is the best of three runs, one on one node and two on
another. The ratios below are those of the faster of the two times of LAMMPS.

![The speed of MDAPY over that of LAMMPS on 4 to 40 processes, for six potentials](images/mpi.png)

*The speed of MDAPY over that of LAMMPS, the shorter time of a step of LAMMPS over that
of MDAPY: above 1 MDAPY is the faster. Lennard-Jones has half as many atoms.*

### What they show

- LAMMPS is the faster for Lennard-Jones, EAM, Morse and ADP in every row: MDAPY runs at
  0.66 to 0.81 of its speed with Lennard-Jones, 0.86 to 0.94 with EAM, 0.83 to 0.94 with
  Morse and 0.95 to 0.98 with ADP.
- MDAPY is the faster for Tersoff, 1.02 to 1.10 times, and for Stillinger–Weber in all
  rows but one, 0.99 to 1.12 times.
- Lennard-Jones gains the most from the smaller skin in LAMMPS; ADP is as fast there with
  2 Å or faster.
- Earlier versions of this page showed MDAPY at 0.90 to 1.28 times the speed of LAMMPS,
  measured in another way: see the [release notes](../about/release-notes.md).
- Each process of one thread computes each pair of atoms and each term of three bodies
  once, as LAMMPS does with `newton on`, the pairs across the faces of its brick shared
  half and half with the processes beside it.

### Times

The time of a step in ms, the best of three runs; \* where the three differ by more than 5
%.

| Potential | Atoms | Processes | MDAPY, 1 Å | LAMMPS, 1 Å | LAMMPS, 2 Å | faster LAMMPS / MDAPY |
|---|---:|---:|---:|---:|---:|---:|
| EAM (Cu) | 256 000 | 4 | 116.6 | 107.2 | 114.5 | 0.92 |
| EAM (Cu) | 256 000 | 16 | 33.4 | 30.3 | 31.7 | 0.91 |
| EAM (Cu) | 256 000 | 40 | 17.2 | 14.8 | 15.7\* | 0.86 |
| EAM (Cu) | 2 048 000 | 4 | 911.3 | 857.4 | 924.8 | 0.94 |
| EAM (Cu) | 2 048 000 | 16 | 261.3 | 242.2 | 253.6\* | 0.93 |
| EAM (Cu) | 2 048 000 | 40 | 132.3 | 118.5\* | 124.6\* | 0.90 |
| Lennard-Jones (Ar) | 131 072 | 4 | 21.4 | 17.1 | 26.4 | 0.80 |
| Lennard-Jones (Ar) | 131 072 | 16 | 6.76 | 4.92 | 7.31 | 0.73 |
| Lennard-Jones (Ar) | 131 072 | 40 | 3.79\* | 2.50\* | 3.79\* | 0.66 |
| Lennard-Jones (Ar) | 1 048 576 | 4 | 173.3 | 140.5\* | 212.8\* | 0.81 |
| Lennard-Jones (Ar) | 1 048 576 | 16 | 51.9 | 42.3 | 61.0 | 0.81 |
| Lennard-Jones (Ar) | 1 048 576 | 40 | 27.4 | 21.5\* | 31.2 | 0.78 |
| Morse (Cu) | 256 000 | 4 | 89.5 | 80.5\* | 88.2\* | 0.90 |
| Morse (Cu) | 256 000 | 16 | 26.6 | 22.9 | 24.6 | 0.86 |
| Morse (Cu) | 256 000 | 40 | 14.3 | 11.9\* | 12.7 | 0.83 |
| Morse (Cu) | 2 048 000 | 4 | 692.1 | 651.8 | 716.1 | 0.94 |
| Morse (Cu) | 2 048 000 | 16 | 205.2 | 187.9\* | 203.6\* | 0.92 |
| Morse (Cu) | 2 048 000 | 40 | 107.2 | 94.6 | 101.3 | 0.88 |
| Stillinger–Weber (Si) | 262 144 | 4 | 81.5 | 89.1 | 89.3 | 1.09 |
| Stillinger–Weber (Si) | 262 144 | 16 | 23.3 | 24.5 | 24.4 | 1.05 |
| Stillinger–Weber (Si) | 262 144 | 40 | 12.1 | 11.9 | 12.0 | 0.99 |
| Stillinger–Weber (Si) | 2 097 152 | 4 | 650.5 | 728.3 | 729.4 | 1.12 |
| Stillinger–Weber (Si) | 2 097 152 | 16 | 182.8 | 200.0 | 198.6 | 1.09 |
| Stillinger–Weber (Si) | 2 097 152 | 40 | 92.0 | 96.6 | 97.0 | 1.05 |
| Tersoff (Si) | 262 144 | 4 | 98.8 | 107.7 | 108.3 | 1.09 |
| Tersoff (Si) | 262 144 | 16 | 27.6 | 29.3 | 29.6 | 1.06 |
| Tersoff (Si) | 262 144 | 40 | 14.1 | 14.4 | 14.7 | 1.02 |
| Tersoff (Si) | 2 097 152 | 4 | 788.7 | 864.6 | 876.2 | 1.10 |
| Tersoff (Si) | 2 097 152 | 16 | 218.0 | 235.7 | 239.2 | 1.08 |
| Tersoff (Si) | 2 097 152 | 40 | 109.1\* | 119.0\* | 120.5 | 1.09 |
| ADP (Ni) | 256 000 | 4 | 204.4 | 208.8 | 199.8 | 0.98 |
| ADP (Ni) | 256 000 | 16 | 62.0 | 62.4 | 59.8 | 0.97 |
| ADP (Ni) | 256 000 | 40 | 32.3 | 30.8\* | 30.7 | 0.95 |
| ADP (Ni) | 2 048 000 | 4 | 1607.9 | 1698.7 | 1553.0 | 0.97 |
| ADP (Ni) | 2 048 000 | 16 | 468.7 | 489.5 | 453.1 | 0.97 |
| ADP (Ni) | 2 048 000 | 40 | 248.3\* | 247.3 | 236.7 | 0.95 |
