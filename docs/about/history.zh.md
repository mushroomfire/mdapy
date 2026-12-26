# 历史

MDAPY 这个名称最初代表 *Molecular Dynamics Analysis in Python*（用 Python 做分子动力学分析），因为它起初是一个分析库。后来它发展成了覆盖整个原子模拟的工具包。它前后写过三次：

| 系列 | 年份 | 构建方式 | 代码 |
|---|---|---|---|
| 0.x | 2022–2025 | Python，计算内核用 [Taichi](https://github.com/taichi-dev/taichi) | 分支 [`mdapy_old`](https://github.com/mushroomfire/mdapy/tree/mdapy_old)，最后一个版本 0.11.5 |
| 1.x | 2025–2026 | 所有计算内核用 C++ 重写，仅依赖 NumPy 和 polars | 分支 [`1.x`](https://github.com/mushroomfire/mdapy/tree/1.x)，最后一个版本 1.0.10，[文档](https://mdapy.readthedocs.io) |
| 2.x | 2026– | 再次从头重写，原因见下 | 分支 [`master`](https://github.com/mushroomfire/mdapy) |

Taichi 已经不再更新，这也限制了 0.x 能用的 Python 版本。因此 1.x 重新写过，目的是便于更新和维护。它只需要 NumPy 和 polars，不再需要 SciPy 和 Taichi。

2.x 又从头写了一次。它的功能多得多，组织更清晰，也更容易维护。与 1.x 的主要区别是：

- **不用 OpenMP。** 1.x 的 [OpenMP](https://www.openmp.org) 运行时可能与其他包的冲突。2.x 有自己的线程池，因此可以与 [PyTorch](https://pytorch.org) 和 [LAMMPS](https://www.lammps.org) 在同一个进程中运行。
- **没有第三方代码。** 1.x 包含来自约十个其他项目的代码，必须一直维护它们，使它们能用。2.x 不含第三方代码。
- **统一的 API。** 在 1.x 中，分析是会改变体系的方法。在 2.x 中，`System` 从不改变，所有分析都是类，用法相同。
- **测试更多。** 不需要 GPU 的代码，99 % 以上有测试覆盖。测试把每项功能与解析结果和成熟的软件比较。
- **同时做许多小计算。** 你可以限制每个进程的线程数，这样几千个小计算可以并排运行，而不争抢 CPU 核。

<!-- translated from c0df30844e5c -->
