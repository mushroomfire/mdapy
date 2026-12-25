# LAMMPS 计算器

<!-- skip-test -->
```python
from mdapy.calculators import LAMMPS

calculator = LAMMPS(
    "pair_style eam/alloy\npair_coeff * * CuNi.eam.alloy Cu Ni",
    elements=["Cu", "Ni"],
)
calculator.compute(system, ("energy", "forces", "virial"))
calculator.close()
```

`LAMMPS(pair, elements, *, commands="", cmdargs=(), cutoff=None, comm=None)` 通过 LAMMPS 的 Python 模块（按 [LAMMPS 文档](https://docs.lammps.org/Python_install.html)所述安装），使 LAMMPS 能计算的任何相互作用成为一个计算器。

!!! warning "仅限 metal 单位"
    LAMMPS 以 metal 单位运行，与 MDAPY 的单位相同：Å、eV、ps 和 amu。`pair` 中的命令必须按 metal 单位定义相互作用；按其他单位（例如 real 或 si）编写的势函数会给出错误结果。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `pair` | str | | | 定义相互作用的 LAMMPS 命令，例如 `pair_style` 和 `pair_coeff`，按 metal 单位 |
| `elements` | str 序列 | | | 每个 LAMMPS 原子类型对应的元素，从类型 1 起 |
| `commands` | str | `""` | | 在 `pair` 之前运行的 LAMMPS 命令，例如 `newton on` |
| `cmdargs` | str 序列 | `()` | | LAMMPS 的命令行参数，例如 `["-k", "on", "t", "4", "-sf", "kk"]` 表示 4 线程的 Kokkos |
| `cutoff` | float64 | `None` | Å | 相互作用的最大截断半径；不给出时向 LAMMPS 查询，早于 30 Sep 2026 的 LAMMPS 无法给出 |
| `comm` | mpi4py 通信器 | `None` | | LAMMPS 在哪些进程上计算，例如 `MPI.COMM_SELF` 表示每个进程有自己的 LAMMPS；默认为 `MPI.COMM_WORLD` 的进程：见[在多个进程上](../processes.md#a-simulation-on-each-process) |

| 属性或方法 | 含义 |
|---|---|
| `elements` | 每个原子类型的元素 |
| `cutoff` | 相互作用的最大截断半径，单位 Å |
| `comm` | LAMMPS 所用的进程，或 `None` |
| `compute(system, properties, *, neighbors=None)` | 全部性质；LAMMPS 自己搜索近邻，因此不使用 `neighbors` |
| `close()` | 关闭 LAMMPS 实例；下次计算会启动一个新实例 |

当原子及其元素保持不变时（例如 [`minimize`](../minimize.md) 过程中），计算器保持同一个 LAMMPS 实例，即使盒子改变（但周期方向不变）也是如此；原子、元素或周期方向改变时则启动新实例。任何盒子都可以：LAMMPS 收到的是旋转成其受限三斜形式的盒子，力和维里再旋转回来。沿非周期方向，LAMMPS 采用包围原子的固定边界。使用 Kokkos 时，LAMMPS 在 Python 退出时关闭。

当 LAMMPS 拒绝命令（附 LAMMPS 的错误信息）、无法给出未提供的截断半径，或无法在 `comm` 的进程上运行（例如不带 MPI 的 LAMMPS 用于多于一个进程）时，构造函数抛出 `InvalidParameter`；没有 LAMMPS Python 模块时抛出 `ImportError`。当原子的元素不对应任何原子类型时，`compute` 抛出 `InvalidParameter`。

!!! quote "请引用"
    [Thompson et al. (2022)](../../reference/references.md#thompson2022)，以及所用势函数的论文。

<!-- translated from 922be7f994b2 -->
