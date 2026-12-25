# History

The name MDAPY first stood for *Molecular Dynamics Analysis in Python*, because it began as
an analysis library. Since then it has grown into a toolkit for a whole atomistic simulation.
It has been written three times:

| Series | Years | How it was built | Code |
|---|---|---|---|
| 0.x | 2022–2025 | Python, with [Taichi](https://github.com/taichi-dev/taichi) for the kernels | Branch [`mdapy_old`](https://github.com/mushroomfire/mdapy/tree/mdapy_old), last release 0.11.5 |
| 1.x | 2025–2026 | Rewritten with every kernel in C++, and with NumPy and polars as its only requirements | Branch [`1.x`](https://github.com/mushroomfire/mdapy/tree/1.x), last release 1.0.10, [documentation](https://mdapy.readthedocs.io) |
| 2.x | 2026– | Rewritten again from scratch, for the reasons below | Branch [`master`](https://github.com/mushroomfire/mdapy) |

Taichi was no longer updated, and this also limited the versions of Python on which 0.x could
run. Therefore 1.x was written anew, to be easy to update and maintain. It needs only NumPy and
polars, and no longer SciPy and Taichi.

2.x was written from scratch once more. It has many more features and a clearer organization
and is easier to maintain. The main differences from 1.x are:

- **No OpenMP.** The [OpenMP](https://www.openmp.org) runtime of 1.x could clash with those of
  other packages. 2.x has a thread pool of its own, so it can run in one process with
  [PyTorch](https://pytorch.org) and [LAMMPS](https://www.lammps.org).
- **No third-party code.** 1.x contained code from about ten other projects, which had to be kept
  working. 2.x contains none.
- **A consistent API.** In 1.x an analysis was a method that changed the system. In 2.x a
  `System` never changes, and all analyses are classes that you use in the same way.
- **More tests.** Tests cover more than 99 % of the code that runs without a GPU, and compare each
  feature with analytic results and with mature software.
- **Many small calculations at once.** You can limit the threads of each process, so thousands
  of small calculations can run side by side without competing for the cores.
