# 历史

MDAPY 这个名称最初代表 *Molecular Dynamics Analysis in Python*（用 Python 做分子动力学分析），即它起步时的分析库；此后它发展成覆盖整个原子模拟流程的工具包。它被写过三次。

| 系列 | 年份 | 构建方式 | 代码 |
|---|---|---|---|
| 0.x | 2022–2025 | Python，内核用 [Taichi](https://github.com/taichi-dev/taichi) | 分支 [`mdapy_old`](https://github.com/mushroomfire/mdapy/tree/mdapy_old)，最后版本 0.11.5 |
| 1.x | 2025–2026 | 所有内核用 C++ 重写，仅依赖 NumPy 和 polars | 分支 [`1.x`](https://github.com/mushroomfire/mdapy/tree/1.x)，最后版本 1.0.10，[文档](https://mdapy.readthedocs.io) |
| 2.x | 2026– | 从头再次重写，原因见下 | 分支 [`master`](https://github.com/mushroomfire/mdapy) |

Taichi 不再更新，这也限制了 0.x 可运行的 Python 版本。1.x 的重写是为了易于更新和维护，它只需要 NumPy 和 polars，不再需要 SciPy 和 Taichi。

2.x 更进一步：更易维护、更稳定、更一致，没有外部代码而更轻量，功能多得多，组织更清晰。具体而言：

- **OpenMP。**1.x 的 [OpenMP](https://www.openmp.org) 运行时可能与其他包的运行时冲突。2.x 运行自己的线程池，因此能与 [PyTorch](https://pytorch.org) 和 [LAMMPS](https://www.lammps.org) 共处一个进程。
- **第三方代码。**1.x 携带十份第三方代码，需要构建并维持其可用。2.x 一份也没有。
- **API。**1.x 中分析是改变体系的方法。2.x 中 `System` 从不改变，每个分析都是形式统一的类。
- **测试。**测试覆盖超过 99 % 的代码，并将每项功能与解析结果和成熟软件比较，使 2.x 更稳定。
- **大量小计算。**可以为每个进程限制线程数，因此并排运行的数千个小计算不会争抢核心。

<!-- translated from e72c2b9cfe6c -->
