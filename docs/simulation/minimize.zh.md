# 能量最小化

开始模拟或计算某个性质之前，常常要先把原子移到最近的能量极小值，让它们不再受力。`minimize` 就是做这件事的，它还可以同时弛豫盒子：

<!-- skip-test -->
```python
from mdapy.simulation import minimize

result = minimize(system, potential)  # 盒子固定，只弛豫原子位置
result = minimize(system, potential, cell="full")  # 盒子也一起弛豫
result.system.box, result.stress  # 弛豫后的盒子及其应力（GPa）
result = minimize(system, potential, cell="isotropic", pressure=10.0)
```

所用的方法是 FIRE 2.0（[Guénolé et al. (2020)](../reference/references.md#guenole2020)），它改进了 [Bitzek et al. (2006)](../reference/references.md#bitzek2006) 的快速惯性弛豫引擎。它的每一步都与 LAMMPS 默认设置下的 `min_style fire` 相同。

`mdapy.simulation.minimize(system, calculator, *, max_force=1e-3, max_steps=1000, max_step=0.1, timestep=0.001, cell=None, pressure=0.0, max_stress=1e-2, save_every=None, callback=None, log=None, log_every=10, comm=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 初始构型，需要有 `mass` 或 `element` 列。如果想让原子沿某些方向保持不动，加上 `movable` 列，并在这些方向设为 False。它是 (N, 3) 的 bool 数组，与 VASP 的选择性动力学（selective dynamics）类似 |
| `calculator` | `Calculator` | | | 计算能量和力，盒子弛豫时还计算维里 |
| `max_force` | float64 | 1e-3 | eV/Å | 每个原子受的力都小于这个值时，最小化就收敛了 |
| `max_steps` | int32 | 1000 | | 最大步数 |
| `max_step` | float64 | 0.1 | Å | 以当前速度计算，原子在一步中沿 x、y 或 z 最多移动多远（LAMMPS 的 `dmax`） |
| `timestep` | float64 | 0.001 | ps | FIRE 开始时的时间步长（LAMMPS 在 metal 单位下的 `timestep`） |
| `cell` | str | `None` | | 盒子可以怎样变化，见下面的表 |
| `pressure` | float64 | 0.0 | GPa | 盒子弛豫时的外部静水压强 |
| `max_stress` | float64 | 1e-2 | GPa | 弛豫盒子时，每个参与弛豫的应力分量与目标值的差也要在这个范围内才算收敛。对角分量的目标值是 −`pressure`，非对角分量是 0 |
| `save_every` | int32 | `None` | | 每隔这么多步把构型存入 `frames`，第一个和最后一个构型也会保存 |
| `callback` | callable | `None` | | 每步之后调用的函数，形式为 `callback(step, system, energy, max_force)`。它返回 True 时，最小化就停止 |
| `log` | str、路径或流 | `None` | | 把日志写入文件（会覆盖原有内容）或流（例如 `sys.stdout`），见[下文](#the-log) |
| `log_every` | int32 | 10 | | 日志每隔多少步写一行 |
| `comm` | mpi4py 通信器 | `None` | | 哪些进程分担力的计算，默认是 MPI 启动的所有进程。用 `MPI.COMM_SELF` 时，每个进程做自己的最小化，见[在多个进程上](processes.md#a-simulation-on-each-process) |

## 弛豫盒子 { #relaxing-the-box }

`cell` 决定盒子可以怎样变化，原子会随盒子一起移动。沿非周期的方向，盒子矢量保持不变。

| `cell` | 盒子 | 弛豫的应力分量 |
|---|---|---|
| `None` | 不变 | 无 |
| `"isotropic"` | 整体按一个比例缩放 | 对角分量的平均值 |
| `"axes"` | 沿每个笛卡尔轴按各自的比例缩放 | 对角分量 |
| `"full"` | 可以有任意应变，但不旋转 | 全部 |
| `"c"` | 前两个矢量不变，第三个矢量的长度和方向都可以变 | 前两个矢量所在平面上的应力：沿法向的分量和两个剪切分量 |

压强为 $p$ 时，`minimize` 求的是焓 $E + pV$ 的极小值，所以弛豫后盒子的应力对角分量为 $-p$。

`"c"` 用于两个晶体之间的界面，例如[晶界](../properties/grain-boundary-energy.md)。界面平面保持晶体的晶格，两个晶体则可以相互分开或滑动。这时压强只作用在这个平面上。在极小值处，应力沿平面法向的分量是 $-p$，平面上的两个剪切分量为零，`max_stress` 检查的就是这三个分量。平面内的应力则由固定的两个矢量决定。这种方式要求盒子沿第三个矢量是周期的。

弛豫盒子时，得到的极小值与 LAMMPS 的 `fix box/relax` 相同，但经过的路径不同，因为 LAMMPS 这时用 `min_style cg`，而不是 FIRE。另外，LAMMPS 的盒子始终保持受限三斜形式，所以两个盒子可能相差一个旋转。

## 结果 { #results }

`minimize` 返回 `MinimizeResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 最后的构型，带有 `forces` 和 `atomic_energies` 列，`info` 中有 `energy`、`virial`（eV）和 `stress`（GPa） |
| `converged` | bool | 是否收敛，即每个原子受的力都小于 `max_force`，而且在弛豫盒子时，每个参与弛豫的应力分量与目标值的差都在 `max_stress` 以内 |
| `steps` | int32 | 走过的步数 |
| `energy` | float64 | 最后构型的能量（eV） |
| `max_force` | float64 | 最后的构型中单个原子受到的最大的力（eV/Å） |
| `stress` | (3, 3) float64 或 `None` | 最后构型的应力（GPa），拉伸为正；计算器不计算维里时为 `None` |
| `frames` | `System` 的元组或 `None` | 设了 `save_every` 时保存的构型，每个都与 `system` 的形式相同，`info` 中的 `timestep` 是步数。没有设 `save_every` 时为 `None` |

只要计算器能计算维里，就会有 `stress` 和 `virial`，盒子不变时也是如此。

如果到了 `max_steps` 还没有收敛，`minimize` 会发出警告，并报告此时最大的力。最后的构型照常返回，`converged` 为 `False`。

## 跟踪最小化的过程 { #following-a-minimization }

用 `save_every` 可以保存通往极小值途中的构型，再把它们写成轨迹：

<!-- skip-test -->
```python
from mdapy.io import write

result = minimize(system, potential, cell="full", save_every=10)
write("relaxation.xyz", result.frames)
```

用 `callback` 可以得到每一步之后的能量和最大的力。下面的例子把铜晶体的每个原子随机移动约 0.1 Å，再用 `minimize` 弛豫，直到力小于 1e-4 eV/Å：

<!-- skip-test -->
```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.visualization import plot

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(4, 4, 4))
shake = np.random.default_rng(0).normal(0, 0.1, (len(crystal), 3))
shaken = crystal.with_columns(positions=crystal["positions"] + shake)

steps = []  # 每步之后的步数、能量和最大力


def record(step, system, energy, max_force):
    steps.append((step, energy, max_force))


result = minimize(shaken, potential, max_force=1e-4, callback=record)
step, energy, force = np.array(steps).T

with plot.style():
    fig, (top, bottom) = plot.figure("single", 100, nrows=2, sharex=True)
    top.semilogy(step, energy - result.energy)
    top.set_ylabel("Energy above the minimum (eV)")
    bottom.semilogy(step, force)
    bottom.set_ylabel("Largest force (eV/Å)")
    bottom.set_xlabel("Step")
    plot.save(fig, "images/minimize", formats=("png",))
```

![扰动后的铜用 FIRE 最小化](images/minimize.png)

*最小化过程中，能量与极小值的差和最大的力。两者在 121 步内都下降了几个数量级。曲线上的每个折点都是一次能量上升的步：这时 FIRE 退回半步，让原子停下，再用更短的时间步长重新开始。*

### 日志 { #the-log }

`log` 用与[分子动力学日志](records.md#log)相同的格式记录最小化。开头是说明，然后在开始时、每隔 `log_every` 步和最后一步各写一行，末尾写明最小化是怎样结束的。各列是 `step`、`energy`（eV）、`max_force`（eV/Å）、`max_stress`（GPa）和用时 `wall`（秒）。`max_stress` 是参与弛豫的应力分量与目标值的最大偏差，不弛豫盒子时为 NaN。

## 质量 { #the-masses }

FIRE 像分子动力学那样移动原子，所以需要质量。质量只影响到达极小值的路径，不影响极小值本身。MDAPY 使用 `mass` 列，没有这一列时使用元素的标准原子量。LAMMPS 的质量取自 data 文件，EAM 则取自势函数文件。质量相同时，时间步长的控制、速度的混合和退回半步的做法都与 LAMMPS 相同。

## 在多个进程上 { #on-many-processes }

用 `mpirun` 启动时，MDAPY 自己的势函数由各个进程分担力的计算。每个进程计算盒子中自己那个区块里的原子，与[在多个进程上的分子动力学](processes.md)一样，然后每个进程都移动所有原子。结果与一个进程得到的相同，只差舍入误差。[LAMMPS](potentials/lammps.md) 势函数由 LAMMPS 自己划分；使用其他计算器时，每个进程都计算整个体系。只有主进程写日志。

## 错误 { #errors }

`minimize` 在下面几种情况会抛出 `InvalidParameter`：

- `max_force`、`max_step`、`timestep`、`save_every` 或 `log_every` 不是正数，或者弛豫盒子时 `max_stress` 不是正数；
- `max_steps` 是负数；
- `cell` 不是上面列出的值，或者对沿第三个矢量不是周期的盒子用了 `"c"`；
- 计算器不能计算能量和力，或者弛豫盒子时不能计算维里；
- `log` 既不是路径也不是流、无法写入，或者与计算器自己的日志是同一个文件；
- 使用 MPI 时，各进程的体系或参数不同，或者盒子[太薄，不能切成这么多区块](processes.md#how-the-box-is-split)。

体系既没有质量也没有元素时，抛出 [`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty)。能量或力不是有限值时，例如原子重叠了，抛出 `CalculationFailed`。

!!! quote "请引用"
    [Guénolé et al. (2020)](../reference/references.md#guenole2020) 和 [Bitzek et al. (2006)](../reference/references.md#bitzek2006)。

<!-- translated from 203723572407 -->
