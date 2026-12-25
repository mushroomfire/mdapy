# Reporting a problem

Please send problems and questions to the
[issue tracker](https://github.com/mushroomfire/mdapy/issues). When you report a problem, paste
the output of `show_versions` into the issue. It describes the installation and the machine:

```python
import mdapy as mp

mp.show_versions()
```

```text
MDAPY                2.0.0
Atom indices         32 bits
Python               3.13.16 | packaged by Anaconda, Inc. | (main, Oct  1 2026, 20:19:24) [Clang 20.1.8 ]
Platform             macOS-27.0.1-arm64-arm-64bit-Mach-O

CPU                  Apple M5
Logical CPUs         10, 10 usable
MDAPY threads        10
Memory               24.0 GB
GPU                  Apple M5 (Metal, ray tracing)
GPU part             none
FFmpeg               not found

numpy                2.5.4 (accelerate)
polars               2.0.0
matplotlib           3.11.2
spglib               2.8.0
seekpath             2.2.2

ase                  3.29.0
freud-analysis       3.6.1
lammps               2026.9.30
mdapy-cuda12         not installed
mdapy-rocm6          not installed
nvidia-cublas-cu12   not installed
nvidia-cufft-cu12    not installed
nvidia-cusolver-cu12 not installed
ovito                3.18.0
pymatgen-core        2026.10.16
torch                2.11.0
```

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `file` | text stream | the standard output | Where to print the report. |

```python
import mdapy as mp

with open("report.txt", "w") as report:
    mp.show_versions(file=report)
```

## What it tells

| Line | Meaning |
|---|---|
| Atom indices | 32 bits, or 64 bits in a build for more atoms ([64-bit atom indices](../getting-started/installation.md#64-bit-atom-indices)). |
| glibc | The version of the C library in use. Only on Linux ([An old Linux](../getting-started/installation.md#an-old-linux)). |
| Logical CPUs | The number of the machine, and how many of them this process may use. In a job on a cluster or under `taskset` it may use fewer. |
| MDAPY threads | How many threads MDAPY uses now ([Parallelism](../structures/parallelism.md)). |
| GPU | The GPU that draws pictures, and how, or `none found` ([Pictures on the GPU](../getting-started/installation.md#pictures-on-the-gpu)). |
| GPU part | The package with the GPU part of MDAPY and the GPU on which it runs, or `none` when it is not installed ([On a GPU](../getting-started/installation.md#on-a-gpu)). |
| FFmpeg | Whether MDAPY can write [movies](../analysis/visualization/movies.md). |
| numpy | Its version and, in parentheses, the linear algebra library under the name that numpy uses. On conda-forge this is always `blas`, whichever library conda installed. |
| numpy to seekpath | The packages that MDAPY requires. |
| The packages below them | Optional packages, each used for a feature of its own when it is installed. |

`show_versions` reads the versions of the packages from their installed files and does not import
them, so the report takes less than a second.

## Which form

A [new issue](https://github.com/mushroomfire/mdapy/issues/new/choose) starts from one of five
forms, and each form gives the issue its label. Choose the one that fits:

| Form | Label | When | For example |
|---|---|---|---|
| Bug report | `bug` | MDAPY gives a wrong result, raises an error it should not, or crashes | a structure type that differs from OVITO's; a file that reads with other programs but not with `mdapy.io.read`; a segmentation fault |
| Feature request | `feature request` | something MDAPY does not do yet, or an option of something it does | an analysis of OVITO that MDAPY lacks; a file format; a column more in a result |
| Performance | `performance` | it works, but takes too long or too much memory | an analysis that takes minutes for a million atoms; a run out of memory |
| Documentation | `documentation` | a page is wrong, missing or unclear, or an example does not run | a parameter with no explanation; a picture whose code is not on its page |
| Question | `question` | how to do something, or anything you are not sure where to put | how to compute a property per grain; which analysis suits a liquid |

If you are not sure whether something is a bug, use the question form. If it turns out to be a
bug, the issue gets that label later. Please search the
[issues](https://github.com/mushroomfire/mdapy/issues?q=is%3Aissue) first, including the closed
ones, because the answer may already be there. Write one issue for each problem.

## What to write

The form for a bug asks for everything that is needed to reproduce the problem:

- what happened, and what you expected;
- the shortest script that shows the problem and runs as it is. If possible, use a structure from
  [`build_crystal`](../reference/api/build.md#mdapy.build.build_crystal), or else attach the
  smallest file that shows the problem;
- the full error message with the whole traceback;
- the output of `show_versions`.

The form for a feature request asks what the feature is for, how you would call it, and how its
results can be checked. MDAPY accepts a feature when an analytic result, mature software or the
paper that defines the method can confirm it.

The form for performance asks for the time or memory that you measured, the numbers of atoms and
threads, and a script that measures it.
