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

A node of the Triton cluster of Aalto University with two Intel Xeon Gold 6248, 40 cores,
OpenMPI 4.1.6 and GCC 12.3.0, the processes started by `srun --mpi=pmix`, on 24 December
2026. MDAPY 2.4 in development, built with `pip install .`, with its skin of 1 Å; LAMMPS
stable_30Sep2026 with MPI and the MANYBODY package, `newton on`, once with the same skin of
1 Å and once with its default of 2 Å. Each time is the best of three runs, taken in three
rounds over all the rows. The ratios below are those of the faster of the two times of
LAMMPS.

![The speed of MDAPY over that of LAMMPS on 4 to 40 processes, for six potentials](images/mpi.png)

*The speed of MDAPY over that of LAMMPS, the shorter time of a step of LAMMPS over that
of MDAPY: above 1 MDAPY is the faster. Lennard-Jones has half as many atoms.*

### What they show

- MDAPY is the faster in every row but one: 1.18 to 1.34 times the speed of LAMMPS with EAM
  and with Morse, 1.16 to 1.24 with ADP, 1.03 to 1.14 with Stillinger–Weber and 1.05 to
  1.13 with Tersoff.
- With Lennard-Jones the two are close, 1.01 to 1.15 times, and on 40 processes with 131 072
  atoms, 3300 atoms each, LAMMPS is the faster: MDAPY runs at 0.82 of its speed.
- The OPT package of LAMMPS, not in the table, is faster than MDAPY for Lennard-Jones in every
  row: MDAPY runs at 0.73 to 0.85 of its speed.
- The times of LAMMPS include the setup of its run of 100 steps, which a long run does not
  notice. The loop time it reports itself, without the setup, is up to 13 % shorter with
  Lennard-Jones at 1 Å: against it MDAPY runs at 0.85 to 1.03 times the speed. With EAM and
  256 000 atoms, timed on another node of the same kind, it is 5 to 8 % shorter, and MDAPY
  is still the faster.
- Lennard-Jones gains the most from the smaller skin in LAMMPS; ADP is faster there with
  2 Å.
- Earlier versions of this page showed MDAPY at 0.66 to 1.12 times the speed of LAMMPS, before
  its pair potentials, EAM and ADP were made faster: see the [release
  notes](../about/release-notes.md).
- Each process of one thread computes each pair of atoms and each term of three bodies
  once, as LAMMPS does with `newton on`, the pairs across the faces of its brick shared
  half and half with the processes beside it.

### Times

The time of a step in ms, the best of three runs; \* where the three differ by more than 5
%.

| Potential | Atoms | Processes | MDAPY, 1 Å | LAMMPS, 1 Å | LAMMPS, 2 Å | faster LAMMPS / MDAPY |
|---|---:|---:|---:|---:|---:|---:|
| EAM (Cu) | 256 000 | 4 | 81.3 | 107.1 | 113.7 | 1.32 |
| EAM (Cu) | 256 000 | 16 | 23.2 | 30.4 | 31.7 | 1.31 |
| EAM (Cu) | 256 000 | 40 | 12.4 | 14.7 | 16.5 | 1.18 |
| EAM (Cu) | 2 048 000 | 4 | 646.4 | 848.0 | 921.1 | 1.31 |
| EAM (Cu) | 2 048 000 | 16 | 180.0 | 241.4 | 247.8\* | 1.34 |
| EAM (Cu) | 2 048 000 | 40 | 92.7 | 118.1 | 125.1 | 1.27 |
| Lennard-Jones (Ar) | 131 072 | 4 | 15.5 | 16.9 | 26.3 | 1.09 |
| Lennard-Jones (Ar) | 131 072 | 16 | 4.85 | 4.92 | 7.62\* | 1.01 |
| Lennard-Jones (Ar) | 131 072 | 40 | 3.01 | 2.48\* | 3.77 | 0.82 |
| Lennard-Jones (Ar) | 1 048 576 | 4 | 127.2 | 140.6\* | 210.6\* | 1.10 |
| Lennard-Jones (Ar) | 1 048 576 | 16 | 36.5 | 42.0 | 60.9 | 1.15 |
| Lennard-Jones (Ar) | 1 048 576 | 40 | 20.4 | 21.5 | 30.9 | 1.06 |
| Morse (Cu) | 256 000 | 4 | 62.7 | 84.0 | 92.3 | 1.34 |
| Morse (Cu) | 256 000 | 16 | 17.9 | 23.3 | 24.7 | 1.30 |
| Morse (Cu) | 256 000 | 40 | 10.0 | 11.8\* | 12.6\* | 1.18 |
| Morse (Cu) | 2 048 000 | 4 | 494.4 | 647.7\* | 712.5 | 1.31 |
| Morse (Cu) | 2 048 000 | 16 | 138.7 | 186.1\* | 278.7 | 1.34 |
| Morse (Cu) | 2 048 000 | 40 | 74.3 | 95.1\* | 102.0 | 1.28 |
| Stillinger–Weber (Si) | 262 144 | 4 | 80.2 | 89.6 | 89.0 | 1.11 |
| Stillinger–Weber (Si) | 262 144 | 16 | 22.5 | 24.5 | 24.4 | 1.09 |
| Stillinger–Weber (Si) | 262 144 | 40 | 11.7\* | 12.0 | 12.0 | 1.03 |
| Stillinger–Weber (Si) | 2 097 152 | 4 | 638.9 | 727.7 | 732.5\* | 1.14 |
| Stillinger–Weber (Si) | 2 097 152 | 16 | 176.1 | 200.8 | 199.5 | 1.13 |
| Stillinger–Weber (Si) | 2 097 152 | 40 | 87.9 | 96.8 | 97.3 | 1.10 |
| Tersoff (Si) | 262 144 | 4 | 98.3 | 106.8 | 108.7 | 1.09 |
| Tersoff (Si) | 262 144 | 16 | 26.9 | 29.2 | 29.6 | 1.08 |
| Tersoff (Si) | 262 144 | 40 | 13.7 | 14.4 | 14.7 | 1.05 |
| Tersoff (Si) | 2 097 152 | 4 | 781.6 | 865.5 | 878.2 | 1.11 |
| Tersoff (Si) | 2 097 152 | 16 | 211.8 | 237.0 | 239.9 | 1.12 |
| Tersoff (Si) | 2 097 152 | 40 | 104.9 | 118.3 | 120.3 | 1.13 |
| ADP (Ni) | 256 000 | 4 | 162.4 | 211.6 | 201.7 | 1.24 |
| ADP (Ni) | 256 000 | 16 | 48.0 | 62.3 | 59.2 | 1.23 |
| ADP (Ni) | 256 000 | 40 | 25.3\* | 31.0 | 30.7 | 1.21 |
| ADP (Ni) | 2 048 000 | 4 | 1317.7 | 1668.5 | 1529.9 | 1.16 |
| ADP (Ni) | 2 048 000 | 16 | 370.3 | 486.7 | 447.3 | 1.21 |
| ADP (Ni) | 2 048 000 | 40 | 198.2 | 246.0\* | 231.2\* | 1.17 |
