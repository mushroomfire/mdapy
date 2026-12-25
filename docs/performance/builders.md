# Building structures

This page compares MDAPY with [Atomsk](https://atomsk.univ-lille.fr). Both programs build
fcc copper, as a single crystal and as a polycrystal of 20 grains, and write it as a LAMMPS
data file. The structures have 4 000 to nearly 10 million atoms. Before the timing, a check
makes sure that both programs build the same structure.

## Results

The programs ran on a node of the Triton cluster of Aalto University with no other job on
it: two Intel Xeon Gold 6148 (40 cores, two NUMA nodes), 191 GB of memory, Linux. The
versions are Python 3.13, MDAPY 2.0.0 built with GCC 12.3, and Atomsk Beta 0.13.1, the
statically linked program of its release. The [analyses](comparison.md) ran on another kind
of node, with Intel Xeon Gold 6248, so do not compare their times with these.

![Time of Atomsk over the time of MDAPY for each case and size](images/builders.png)

*How many times faster MDAPY is than Atomsk. Each row is a case, with the largest gain on
top. Each point is a size, larger and darker for more atoms. The number on the right is the
speed-up at the largest size.*

### What they show

- **Single crystal**: MDAPY is 30 to 75 times faster than Atomsk. At nearly 10 million atoms
  it takes 0.34 s and Atomsk 25.5 s. Building the crystal only repeats the unit cell, so
  MDAPY spends most of this time on writing the file.
- **Polycrystal**: MDAPY is 44 to 101 times faster. At nearly 10 million atoms it takes
  0.48 s and Atomsk 48.3 s. Here too, MDAPY spends most of the time on writing the file.

### Times and memory

Each time is the shortest of three. The memory is the peak resident memory of the process
minus its peak before the timings. Atomsk is a process of its own, and its memory was not
measured, so its column shows 0.

#### Atomsk

| Case | Atoms | MDAPY 2.0.0 (s) | Atomsk Beta 0.13.1 (s) | Atomsk / MDAPY | MDAPY (MB) | Atomsk (MB) |
|---|---:|---:|---:|---:|---:|---:|
| fcc single crystal, written as a LAMMPS data file | 4,000 | 0.0014 | 0.044 | 30.3 | 0 | 0 |
| fcc single crystal, written as a LAMMPS data file | 32,000 | 0.0031 | 0.151 | 48.4 | 3 | 0 |
| fcc single crystal, written as a LAMMPS data file | 256,000 | 0.010 | 0.710 | 68.0 | 40 | 0 |
| fcc single crystal, written as a LAMMPS data file | 2,048,000 | 0.077 | 5.317 | 68.9 | 143 | 0 |
| fcc single crystal, written as a LAMMPS data file | 9,841,500 | 0.343 | 25.539 | 74.5 | 413 | 0 |
| Polycrystal of 20 grains, written as a LAMMPS data file | 3,981 | 0.0059 | 0.585 | 100.0 | 0 | 0 |
| Polycrystal of 20 grains, written as a LAMMPS data file | 31,995 | 0.010 | 0.450 | 44.3 | 2 | 0 |
| Polycrystal of 20 grains, written as a LAMMPS data file | 255,941 | 0.017 | 1.540 | 88.8 | 39 | 0 |
| Polycrystal of 20 grains, written as a LAMMPS data file | 2,047,788 | 0.109 | 10.208 | 93.5 | 64 | 0 |
| Polycrystal of 20 grains, written as a LAMMPS data file | 9,841,309 | 0.478 | 48.292 | 100.9 | 311 | 0 |

## Cases

| Case | MDAPY | Atomsk |
|---|---|---|
| Single crystal | `mdapy.io.write(path, build_crystal("fcc", 3.615, elements="Cu", repeat=(n, n, n)))` | `atomsk --create fcc 3.615 Cu -duplicate n n n path.lmp` |
| Polycrystal | `mdapy.io.write(path, build_polycrystal(unit, box, seeds, orientations=rotations, min_distance=0.01))` | `atomsk --polycrystal unit.xsf parameters.txt path.lmp` |

Atomsk always writes the structure it builds to a file. Therefore the time of both programs
includes building the structure and writing it as a LAMMPS data file.

The polycrystal fills a cubic periodic box with 20 grains. The grains are the Voronoi cells
of 20 seeds at random places, and each contains fcc copper in a random orientation. Both
programs get the same seeds and orientations: Atomsk reads three angles of rotation for each
seed, about x, then y, then z, and MDAPY the rotation matrices of the same angles.

Atomsk does not remove any atoms where grains meet. By default, MDAPY removes atoms that are
closer than 0.7 times the nearest-neighbor distance. For this comparison `min_distance` is
0.01 Å instead, so that MDAPY only removes atoms at the same place.

## How it is measured

- MDAPY runs in a process of its own with 40 threads. This process starts Atomsk as a
  command, with `OMP_NUM_THREADS` set to 40, so the time of Atomsk includes starting the
  program.
- Before the timings, a separate process builds the structure with both programs, reads both
  files with MDAPY and compares them:
    - The single crystals must have the same box and the same atoms, in any order, within
      1e-9 Å (Atomsk writes 12 decimals).
    - The polycrystals must have the same box, the same number of atoms within 0.5 %, and the
      same lattice in each grain. The atoms themselves are at different places, because each
      program has its own rule for placing the lattice in a grain: MDAPY puts a lattice site
      at the seed, and Atomsk puts the center of a block of lattice at a center of the cell.
      As a result, the atoms of Atomsk in a grain are those of MDAPY moved by one vector,
      which is different for each grain. The check confirms that this vector is the same
      within 1e-6 Å for every atom of a grain away from its faces.
- The times of MDAPY were measured later than those of Atomsk, on another node of the same
  kind.
- Each process first builds a structure of 500 atoms as a warm-up. It then builds the
  structure three times, and the shortest time counts.

## Running it

The script is `benchmarks/comparison.py` in the source repository, and this comparison is its
group `builders`. It runs the command `atomsk`, or the program that the environment variable
`ATOMSK` names.

```bash
ATOMSK=/path/to/atomsk python benchmarks/comparison.py run --group builders \
    --sizes 4000 32000 256000 2048000 9841500 --threads 40 --memory 170 --timeout 1800 \
    --output builders.json   # as above
python benchmarks/comparison.py table builders.json
python benchmarks/comparison.py plot builders.json builders.png
```
