# Reading and writing files

This page compares MDAPY with [OVITO](https://www.ovito.org) and
[ASE](https://wiki.fysik.dtu.dk/ase/). The programs read and write LAMMPS dumps, LAMMPS data
files and extended XYZ, plain and gzipped, with 4 000 to nearly 10 million atoms. A program is
timed only if it reads the same positions that MDAPY wrote, or writes a file from which MDAPY
reads back the same system.

## Results

The programs ran on a node of the Triton cluster of Aalto University with no other job on it:
two Intel Xeon Gold 6148 (40 cores, two NUMA nodes), 191 GB of memory, Linux. The versions are
Python 3.13, MDAPY 2.0.0 built with GCC 12.3, and OVITO 3.17.1 and ASE 3.29.0 from pip. The
[analyses](comparison.md) ran on another kind of node, with Intel Xeon Gold 6248, so do not
compare their times with these.

![Time of OVITO and of ASE over the time of MDAPY for each case and size](images/files.png)

*How many times faster MDAPY is. Each row is a case, with the largest gain on top. Each point
is a size, larger and darker for more atoms. The number on the right is the speed-up at the
largest size.*

### What they show

- **OVITO**: from 32 000 atoms on, MDAPY reads the three plain formats 4.7 to 24 times faster
  and writes them 8.2 to 24 times faster. At 4 000 atoms it reads 1.0 to 1.3 times faster and
  writes 2.0 to 3.6 times faster.
- **ASE**: from 32 000 atoms on, MDAPY reads the plain formats 27 to 308 times faster and
  writes them 43 to 130 times faster. At 4 000 atoms it reads 4.9 to 12 times faster and
  writes 9.4 to 13 times faster. For a data file of nearly 10 million atoms, ASE needs 45 s
  and 18 GB of memory.
- **Gzipped files**: MDAPY compresses on all threads. From 256 000 atoms on, it writes them 14
  to 35 times faster than OVITO and 48 to 185 times faster than ASE. Most of the time of
  reading is spent on decompressing, so the gain is smaller there: at all sizes, MDAPY reads 1.1
  to 2.0 times faster than OVITO and 3.8 to 14.5 times faster than ASE.
- **Nearly 10 million atoms**: MDAPY reads each plain format in 0.12 to 0.15 s and writes it
  with every digit in 0.26 to 0.35 s. For gzipped files, reading takes 3.2 to 3.7 s and
  writing 1.8 to 2.0 s.

### Times and memory

Each time is the shortest of three. The memory is what the call needed beyond the system: the
peak resident memory of the process minus its peak before the timings.

#### OVITO

| Case | Atoms | MDAPY 2.0.0 (s) | OVITO 3.17.1 (s) | OVITO / MDAPY | MDAPY (MB) | OVITO (MB) |
|---|---:|---:|---:|---:|---:|---:|
| Read a LAMMPS dump | 4,000 | 0.0011 | 0.0013 | 1.1 | 0 | 1 |
| Read a LAMMPS dump | 32,000 | 0.0015 | 0.0082 | 5.3 | 1 | 5 |
| Read a LAMMPS dump | 256,000 | 0.0049 | 0.057 | 11.7 | 0 | 0 |
| Read a LAMMPS dump | 2,048,000 | 0.028 | 0.482 | 17.0 | 122 | 110 |
| Read a LAMMPS dump | 9,841,500 | 0.122 | 2.327 | 19.0 | 770 | 573 |
| Write a LAMMPS dump | 4,000 | 0.0007 | 0.0027 | 3.6 | 0 | 0 |
| Write a LAMMPS dump | 32,000 | 0.0015 | 0.019 | 12.3 | 2 | 0 |
| Write a LAMMPS dump | 256,000 | 0.010 | 0.151 | 15.1 | 30 | 0 |
| Write a LAMMPS dump | 2,048,000 | 0.073 | 1.195 | 16.3 | 54 | 0 |
| Write a LAMMPS dump | 9,841,500 | 0.334 | 5.772 | 17.3 | 39 | 0 |
| Read a LAMMPS data file | 4,000 | 0.0012 | 0.0015 | 1.3 | 0 | 0 |
| Read a LAMMPS data file | 32,000 | 0.0018 | 0.011 | 5.8 | 1 | 5 |
| Read a LAMMPS data file | 256,000 | 0.0047 | 0.083 | 17.8 | 0 | 0 |
| Read a LAMMPS data file | 2,048,000 | 0.036 | 0.687 | 18.8 | 146 | 47 |
| Read a LAMMPS data file | 9,841,500 | 0.145 | 3.459 | 23.8 | 921 | 125 |
| Write a LAMMPS data file | 4,000 | 0.0011 | 0.0027 | 2.6 | 0 | 0 |
| Write a LAMMPS data file | 32,000 | 0.0022 | 0.020 | 8.9 | 2 | 0 |
| Write a LAMMPS data file | 256,000 | 0.013 | 0.154 | 12.2 | 34 | 0 |
| Write a LAMMPS data file | 2,048,000 | 0.087 | 1.254 | 14.4 | 204 | 0 |
| Write a LAMMPS data file | 9,841,500 | 0.347 | 5.907 | 17.0 | 131 | 0 |
| Read extended XYZ | 4,000 | 0.0010 | 0.0011 | 1.0 | 0 | 0 |
| Read extended XYZ | 32,000 | 0.0016 | 0.0074 | 4.7 | 1 | 3 |
| Read extended XYZ | 256,000 | 0.0056 | 0.059 | 10.5 | 0 | 0 |
| Read extended XYZ | 2,048,000 | 0.031 | 0.484 | 15.7 | 111 | 0 |
| Read extended XYZ | 9,841,500 | 0.145 | 2.339 | 16.1 | 568 | 11 |
| Write extended XYZ | 4,000 | 0.0015 | 0.0031 | 2.0 | 0 | 0 |
| Write extended XYZ | 32,000 | 0.0025 | 0.021 | 8.2 | 1 | 0 |
| Write extended XYZ | 256,000 | 0.0096 | 0.162 | 16.8 | 20 | 0 |
| Write extended XYZ | 2,048,000 | 0.057 | 1.292 | 22.8 | 14 | 0 |
| Write extended XYZ | 9,841,500 | 0.262 | 6.226 | 23.8 | 0 | 0 |
| Read a gzipped LAMMPS dump | 4,000 | 0.0023 | 0.0030 | 1.3 | 0 | 0 |
| Read a gzipped LAMMPS dump | 32,000 | 0.012 | 0.019 | 1.6 | 0 | 1 |
| Read a gzipped LAMMPS dump | 256,000 | 0.086 | 0.147 | 1.7 | 0 | 0 |
| Read a gzipped LAMMPS dump | 2,048,000 | 0.718 | 1.210 | 1.7 | 142 | 32 |
| Read a gzipped LAMMPS dump | 9,841,500 | 3.663 | 5.854 | 1.6 | 830 | 0 |
| Write a gzipped LAMMPS dump | 4,000 | 0.019 | 0.026 | 1.4 | 0 | 0 |
| Write a gzipped LAMMPS dump | 32,000 | 0.084 | 0.214 | 2.6 | 8 | 0 |
| Write a gzipped LAMMPS dump | 256,000 | 0.131 | 1.794 | 13.7 | 62 | 0 |
| Write a gzipped LAMMPS dump | 2,048,000 | 0.508 | 14.797 | 29.1 | 106 | 0 |
| Write a gzipped LAMMPS dump | 9,841,500 | 2.008 | 69.989 | 34.9 | 85 | 0 |
| Read a gzipped LAMMPS data file | 4,000 | 0.0023 | 0.0033 | 1.4 | 0 | 1 |
| Read a gzipped LAMMPS data file | 32,000 | 0.011 | 0.022 | 1.9 | 0 | 3 |
| Read a gzipped LAMMPS data file | 256,000 | 0.082 | 0.168 | 2.0 | 0 | 0 |
| Read a gzipped LAMMPS data file | 2,048,000 | 0.707 | 1.380 | 2.0 | 141 | 13 |
| Read a gzipped LAMMPS data file | 9,841,500 | 3.525 | 6.684 | 1.9 | 914 | 48 |
| Write a gzipped LAMMPS data file | 4,000 | 0.019 | 0.026 | 1.4 | 0 | 0 |
| Write a gzipped LAMMPS data file | 32,000 | 0.080 | 0.216 | 2.7 | 8 | 0 |
| Write a gzipped LAMMPS data file | 256,000 | 0.129 | 1.787 | 13.9 | 60 | 0 |
| Write a gzipped LAMMPS data file | 2,048,000 | 0.497 | 14.858 | 29.9 | 267 | 0 |
| Write a gzipped LAMMPS data file | 9,841,500 | 2.023 | 69.931 | 34.6 | 175 | 0 |
| Read gzipped extended XYZ | 4,000 | 0.0021 | 0.0024 | 1.1 | 0 | 0 |
| Read gzipped extended XYZ | 32,000 | 0.011 | 0.017 | 1.6 | 0 | 1 |
| Read gzipped extended XYZ | 256,000 | 0.077 | 0.134 | 1.8 | 0 | 0 |
| Read gzipped extended XYZ | 2,048,000 | 0.659 | 1.089 | 1.7 | 139 | 39 |
| Read gzipped extended XYZ | 9,841,500 | 3.188 | 5.236 | 1.6 | 671 | 0 |
| Write gzipped extended XYZ | 4,000 | 0.019 | 0.025 | 1.3 | 0 | 0 |
| Write gzipped extended XYZ | 32,000 | 0.083 | 0.198 | 2.4 | 7 | 0 |
| Write gzipped extended XYZ | 256,000 | 0.120 | 1.626 | 13.5 | 54 | 0 |
| Write gzipped extended XYZ | 2,048,000 | 0.457 | 13.309 | 29.1 | 65 | 0 |
| Write gzipped extended XYZ | 9,841,500 | 1.843 | 63.886 | 34.7 | 0 | 0 |

#### ASE

| Case | Atoms | MDAPY 2.0.0 (s) | ASE 3.29.0 (s) | ASE / MDAPY | MDAPY (MB) | ASE (MB) |
|---|---:|---:|---:|---:|---:|---:|
| Read a LAMMPS dump | 4,000 | 0.0011 | 0.0054 | 4.9 | 0 | 1 |
| Read a LAMMPS dump | 32,000 | 0.0015 | 0.041 | 26.8 | 1 | 5 |
| Read a LAMMPS dump | 256,000 | 0.0049 | 0.345 | 70.7 | 0 | 34 |
| Read a LAMMPS dump | 2,048,000 | 0.028 | 2.863 | 101.2 | 122 | 412 |
| Read a LAMMPS dump | 9,841,500 | 0.122 | 14.035 | 114.8 | 770 | 2208 |
| Read a LAMMPS data file | 4,000 | 0.0012 | 0.014 | 11.7 | 0 | 7 |
| Read a LAMMPS data file | 32,000 | 0.0018 | 0.124 | 66.8 | 1 | 59 |
| Read a LAMMPS data file | 256,000 | 0.0047 | 1.012 | 217.0 | 0 | 510 |
| Read a LAMMPS data file | 2,048,000 | 0.036 | 8.181 | 224.3 | 146 | 4009 |
| Read a LAMMPS data file | 9,841,500 | 0.145 | 44.730 | 308.3 | 921 | 18392 |
| Write a LAMMPS data file | 4,000 | 0.0011 | 0.014 | 12.8 | 0 | 0 |
| Write a LAMMPS data file | 32,000 | 0.0022 | 0.104 | 47.2 | 2 | 2 |
| Write a LAMMPS data file | 256,000 | 0.013 | 0.861 | 68.0 | 34 | 32 |
| Write a LAMMPS data file | 2,048,000 | 0.087 | 7.123 | 81.8 | 204 | 234 |
| Write a LAMMPS data file | 9,841,500 | 0.347 | 34.116 | 98.3 | 131 | 120 |
| Read extended XYZ | 4,000 | 0.0010 | 0.0089 | 8.6 | 0 | 1 |
| Read extended XYZ | 32,000 | 0.0016 | 0.070 | 43.9 | 1 | 8 |
| Read extended XYZ | 256,000 | 0.0056 | 0.602 | 106.7 | 0 | 52 |
| Read extended XYZ | 2,048,000 | 0.031 | 4.943 | 160.2 | 111 | 531 |
| Read extended XYZ | 9,841,500 | 0.145 | 23.354 | 160.8 | 568 | 2667 |
| Write extended XYZ | 4,000 | 0.0015 | 0.014 | 9.4 | 0 | 0 |
| Write extended XYZ | 32,000 | 0.0025 | 0.108 | 43.1 | 1 | 2 |
| Write extended XYZ | 256,000 | 0.0096 | 0.957 | 99.3 | 20 | 7 |
| Write extended XYZ | 2,048,000 | 0.057 | 7.232 | 127.4 | 14 | 16 |
| Write extended XYZ | 9,841,500 | 0.262 | 34.089 | 130.2 | 0 | 150 |
| Read a gzipped LAMMPS dump | 4,000 | 0.0023 | 0.0088 | 3.8 | 0 | 0 |
| Read a gzipped LAMMPS dump | 32,000 | 0.012 | 0.069 | 5.9 | 0 | 4 |
| Read a gzipped LAMMPS dump | 256,000 | 0.086 | 0.562 | 6.5 | 0 | 28 |
| Read a gzipped LAMMPS dump | 2,048,000 | 0.718 | 4.653 | 6.5 | 142 | 411 |
| Read a gzipped LAMMPS dump | 9,841,500 | 3.663 | 22.356 | 6.1 | 830 | 2259 |
| Read a gzipped LAMMPS data file | 4,000 | 0.0023 | 0.016 | 7.0 | 0 | 7 |
| Read a gzipped LAMMPS data file | 32,000 | 0.011 | 0.139 | 12.3 | 0 | 58 |
| Read a gzipped LAMMPS data file | 256,000 | 0.082 | 1.176 | 14.4 | 0 | 465 |
| Read a gzipped LAMMPS data file | 2,048,000 | 0.707 | 10.221 | 14.5 | 141 | 4006 |
| Read a gzipped LAMMPS data file | 9,841,500 | 3.525 | 48.558 | 13.8 | 914 | 18460 |
| Write a gzipped LAMMPS data file | 4,000 | 0.019 | 0.140 | 7.4 | 0 | 0 |
| Write a gzipped LAMMPS data file | 32,000 | 0.080 | 1.057 | 13.2 | 8 | 2 |
| Write a gzipped LAMMPS data file | 256,000 | 0.129 | 9.782 | 76.1 | 60 | 33 |
| Write a gzipped LAMMPS data file | 2,048,000 | 0.497 | 78.245 | 157.3 | 267 | 242 |
| Write a gzipped LAMMPS data file | 9,841,500 | 2.023 | 373.525 | 184.6 | 175 | 120 |
| Read gzipped extended XYZ | 4,000 | 0.0021 | 0.012 | 5.7 | 0 | 1 |
| Read gzipped extended XYZ | 32,000 | 0.011 | 0.101 | 9.5 | 0 | 7 |
| Read gzipped extended XYZ | 256,000 | 0.077 | 0.791 | 10.3 | 0 | 38 |
| Read gzipped extended XYZ | 2,048,000 | 0.659 | 6.576 | 10.0 | 139 | 550 |
| Read gzipped extended XYZ | 9,841,500 | 3.188 | 31.244 | 9.8 | 671 | 2742 |
| Write gzipped extended XYZ | 4,000 | 0.019 | 0.094 | 5.1 | 0 | 0 |
| Write gzipped extended XYZ | 32,000 | 0.083 | 0.699 | 8.4 | 7 | 2 |
| Write gzipped extended XYZ | 256,000 | 0.120 | 5.750 | 47.8 | 54 | 7 |
| Write gzipped extended XYZ | 2,048,000 | 0.457 | 46.186 | 101.1 | 65 | 2 |
| Write gzipped extended XYZ | 9,841,500 | 1.843 | 222.012 | 120.5 | 0 | 149 |

## Cases

| Case | MDAPY | OVITO | ASE |
|---|---|---|---|
| Read a LAMMPS dump | `mdapy.io.read(path)` | `import_file(path).compute()` | `ase.io.read(path, format="lammps-dump-text")` |
| Write a LAMMPS dump | `mdapy.io.write(path, system)` | `export_file(data, path, "lammps/dump", columns=[...], precision=17)` | ASE writes no dumps |
| Read a LAMMPS data file | `mdapy.io.read(path)` | `import_file(path, atom_style="atomic").compute()` | `ase.io.read(path, format="lammps-data", atom_style="atomic", units="metal")` |
| Write a LAMMPS data file | `mdapy.io.write(path, system)` | `export_file(data, path, "lammps/data", atom_style="atomic", precision=17)` | `ase.io.write(path, atoms, format="lammps-data", atom_style="atomic", masses=True)` |
| Read extended XYZ | `mdapy.io.read(path)` | `import_file(path).compute()` | `ase.io.read(path, format="extxyz")` |
| Write extended XYZ | `mdapy.io.write(path, system)` | `export_file(data, path, "xyz", columns=[...], precision=17)` | `ase.io.write(path, atoms, format="extxyz")` |

The gzipped cases use the same calls with a path that ends in `.gz`.

The system is fcc copper with atoms displaced at random by 0.1 Å along each axis. The dump has
the columns `id type x y z`. The data file has the atom style atomic and the mass of copper.
The extended XYZ file contains the species and the positions.

MDAPY writes every number with as many digits as are needed to read it back exactly, at most
17. OVITO is asked for 17 significant digits. ASE writes the positions of a data file in full,
but those of extended XYZ with 8 decimals only, so its extended XYZ file is about a third
smaller.

## How it is measured

- Each program runs in a process of its own. MDAPY and OVITO have 40 threads
  (`MDAPY_NUM_THREADS`, `OVITO_THREAD_COUNT`). ASE reads and writes in Python on one thread.
- Before the timings, a separate process checks each program, and a program that differs is
  not timed. For reading, its positions must agree with those that MDAPY reads within 1e-12 Å,
  and the types and elements must be the same. For writing, MDAPY reads back the file of the
  program and must find the positions within 1e-12 Å (1e-8 Å for the extended XYZ of ASE) and
  the same types and elements.
- MDAPY writes the file to read before the timings, so the file is in the cache of the
  operating system. The times are therefore those of reading from memory and parsing, not of
  the disk. Written files go to the local disk of the node as fast as the operating system
  accepts them.
- The times of MDAPY for LAMMPS data files were measured last, on another node of the same
  kind.
- Each process first reads or writes a system of 500 atoms, so that loading libraries and
  starting threads is not timed. It then reads or writes the system three times, and the
  shortest time counts.
- The times do not include making the system or converting it into OVITO's data collection or
  ASE's atoms for writing.

## Running it

The script is `benchmarks/comparison.py` in the source repository, and this comparison is its
group `files`. It needs OVITO (`pip install ovito`) and ASE (`pip install ase`).

```bash
python benchmarks/comparison.py run --group files \
    --sizes 4000 32000 256000 2048000 9841500 \
    --threads 40 --memory 170 --timeout 1800 --output files.json   # as above
python benchmarks/comparison.py table files.json
python benchmarks/comparison.py plot files.json files.png
```
