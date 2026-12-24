# Performance

How fast MDAPY is beside the programs that do the same work. Every comparison ran on
nodes of the Triton cluster of Aalto University, and each page gives the machine, the
versions, every time it measured and the script that measures them. A program is timed
only where it gives the result of MDAPY.

| Page | What is compared | Sizes | Machine |
|---|---|---|---|
| [Analyses](comparison.md) | the analyses MDAPY shares with OVITO and freud | 4 000 to 2 million atoms | two Intel Xeon Gold 6248, 40 cores |
| [Reading and writing files](files.md) | LAMMPS dumps, LAMMPS data files and extended XYZ, with OVITO and ASE | 4 000 to nearly 10 million atoms | two Intel Xeon Gold 6148, 40 cores |
| [Building structures](builders.md) | single crystals and polycrystals of copper, with Atomsk | 4 000 to nearly 10 million atoms | two Intel Xeon Gold 6148, 40 cores |
| [Molecular dynamics on the GPU](gpu.md) | seven potentials, with the KOKKOS package of LAMMPS | 16 000 to 2 million atoms | one NVIDIA V100, and several GPUs of a node |
| [Molecular dynamics on many processes](mpi.md) | six potentials, with LAMMPS, on 4 to 40 processes | 250 000 and 2 million atoms | two Intel Xeon Gold 6230, 40 cores |
| [Plane-wave DFT](dft.md) | four cells to their ground state, with the forces and the stress, with Quantum ESPRESSO | 54 to 216 atoms | NVIDIA A100, H100 and GH200; two AMD EPYC 7713 |
| [Training a potential](mirap-training.md) | an epoch of three sizes of MIRAP on two training sets, with mirap | 105 000 and 387 000 frames | one NVIDIA V100 |

The times belong to those machines: the analyses ran on another kind of node than the
files and the builders, so their times do not compare with those.
