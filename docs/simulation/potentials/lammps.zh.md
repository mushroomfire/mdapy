# LAMMPS 计算器

有了 `LAMMPS`，LAMMPS 中的任何相互作用都可以用作 MDAPY 的计算器。如果 MDAPY 自己没有你需要的势函数，就用它。相互作用用 LAMMPS 的命令描述，同时写明每个原子类型是什么元素：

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

这个计算器需要 LAMMPS 的 Python 模块，安装方法见 [LAMMPS 文档](https://docs.lammps.org/Python_install.html)。

用这个计算器做[分子动力学](../running.md)时，整个模拟都在 LAMMPS 中运行。[在 LAMMPS 中](../in-lammps.md)一页介绍这种方式，以及怎样改由 MDAPY 移动原子。

!!! warning "只能用 metal 单位"
    LAMMPS 按 metal 单位运行，与 MDAPY 的单位相同：Å、eV、ps 和 amu。`pair` 中的命令必须按 metal 单位定义相互作用。为 real 或 si 等其他单位编写的势函数，会得到错误的结果。

## 参数 { #parameters }

`LAMMPS(pair, elements, *, commands="", cmdargs=(), cutoff=None, comm=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `pair` | str | | | 按 metal 单位定义相互作用的 LAMMPS 命令，例如 `pair_style` 和 `pair_coeff` |
| `elements` | str 序列 | | | LAMMPS 的每个原子类型是什么元素，从类型 1 开始 |
| `commands` | str | `""` | | 在 `pair` 之前运行的 LAMMPS 命令，例如 `newton on` |
| `cmdargs` | str 序列 | `()` | | LAMMPS 的命令行参数，例如 `["-k", "on", "t", "4", "-sf", "kk"]` 表示用四个线程的 Kokkos |
| `cutoff` | float64 | `None` | Å | 相互作用的最大截断半径。默认向 LAMMPS 查询。早于 30 Sep 2026 的版本不能查询，需要自己设定 |
| `comm` | mpi4py 通信器 | `None` | | LAMMPS 在哪些进程上计算，默认为 `MPI.COMM_WORLD` 的所有进程。用 `MPI.COMM_SELF` 时，每个进程各有一个 LAMMPS，见[在多个进程上](../processes.md#a-simulation-on-each-process) |

| 属性或方法 | 含义 |
|---|---|
| `elements` | 每个原子类型是什么元素 |
| `cutoff` | 相互作用的最大截断半径，单位 Å |
| `comm` | LAMMPS 在哪些进程上计算，或 `None` |
| `compute(system, properties, *, neighbors=None)` | 总是计算所有性质。LAMMPS 自己搜索近邻，所以不使用 `neighbors` |
| `close()` | 关闭 LAMMPS。下一次计算会重新启动它 |

## 工作方式 { #how-it-acts }

**多次计算共用一个 LAMMPS。** 启动 LAMMPS 需要时间，所以计算器在两次计算之间不关闭它。前提是原子、它们的元素和周期方向都不变，例如在 [`minimize`](../minimize.md) 的过程中。盒子可以变化。如果原子、元素或周期方向变了，计算器会启动一个新的 LAMMPS。使用 Kokkos 时，LAMMPS 在 Python 退出时关闭。

**盒子。** 可以使用任何盒子。计算器把它旋转成 LAMMPS 要求的受限三斜形式，再把力和维里旋转回来。在非周期的方向上，LAMMPS 在原子周围使用固定边界。

## 错误 { #errors }

`LAMMPS` 在下面几种情况会抛出 `InvalidParameter`：

- LAMMPS 不接受某条命令，这时错误信息包含 LAMMPS 的报错；
- `elements` 中有的名称不是元素符号；
- `cutoff` 不是正数，或者没有设 `cutoff`，而 LAMMPS 又不能报告截断半径；
- LAMMPS 不能在 `comm` 的多个进程上运行，例如编译时没有启用 MPI。

没有 LAMMPS 的 Python 模块时，它抛出 `ImportError`。如果某个原子的元素不属于任何原子类型，`compute` 抛出 `InvalidParameter`；体系没有 `element` 列时，抛出 `MissingProperty`。

!!! quote "请引用"
    [Thompson et al. (2022)](../../reference/references.md#thompson2022)，以及所用势函数的论文。

<!-- translated from 0aba52da3f6d -->
