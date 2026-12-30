# Performance

These pages compare the speed of MDAPY with that of other programs that do the same work.
All measurements ran on nodes of the Triton cluster of Aalto University. Each page names
the machine and the versions, lists the times, and gives the script that measured them, so
that you can repeat the comparison on your own machine.

| Page | What is compared | Sizes | Machine |
|---|---|---|---|
| [Analyses](comparison.md) | the analyses that MDAPY shares with OVITO and freud | 4 000 to 2 million atoms | two Intel Xeon Gold 6248, 40 cores |
| [Reading and writing files](files.md) | LAMMPS dumps, LAMMPS data files and extended XYZ, with OVITO and ASE | 4 000 to nearly 10 million atoms | two Intel Xeon Gold 6148, 40 cores |
| [Building structures](builders.md) | single crystals and polycrystals of copper, with Atomsk | 4 000 to nearly 10 million atoms | two Intel Xeon Gold 6148, 40 cores |
| [Molecular dynamics on the GPU](gpu.md) | seven potentials, with the KOKKOS package of LAMMPS; MIRAP and NEP on several GPUs, in MDAPY alone | 4 000 to 8.4 million atoms | one to four NVIDIA V100 of a node, one A100 |
| [Molecular dynamics on many processes](mpi.md) | six potentials, with LAMMPS, on 4 to 40 processes | 131 000 to 2 million atoms | two Intel Xeon Gold 6230, 40 cores |
| [Plane-wave DFT](dft.md) | the ground state, forces and stress of four cells, with Quantum ESPRESSO; MDAPY alone on several GPUs, and its memory | 54 to 216 atoms; up to 1000 on several GPUs | NVIDIA A100, H100, GH200 and V100; two AMD EPYC 7713 |
| [Training a potential](mirap-training.md) | an epoch of four sizes of MIRAP on two training sets, with mirap | 105 000 and 387 000 frames | one NVIDIA V100 |

The machines differ from page to page, so compare the times within a page only. For
example, the analyses ran on another kind of node than the files and the builders.

On the pages about analyses, files and builders, a program is timed only after a check that
its result agrees with that of MDAPY. The DFT page lists the energies of both codes beside
their times.
