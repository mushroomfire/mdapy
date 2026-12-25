# 能量最小化

`mdapy.simulation.minimize(system, calculator, *, max_force=1e-3, max_steps=1000,
max_step=0.1, timestep=0.001, cell=None, pressure=0.0, max_stress=1e-2,
save_every=None, callback=None, log=None, log_every=10, comm=None)` 对位置（以及可选地对盒子）最小化能量，使用 FIRE 2.0 ([Guénolé et al. (2020)](../reference/references.md#guenole2020))，即 [Bitzek et al. (2006)](../reference/references.md#bitzek2006) 的快速惯性弛豫引擎，做法同默认设置下的 LAMMPS `min_style fire`。

<!-- skip-test -->
```python
from mdapy.simulation import minimize

result = minimize(system, potential)  # 固定盒子中的位置
result = minimize(system, potential, cell="full")  # 以及盒子
result.system.box, result.stress  # 弛豫后的盒子及其应力（GPa）
result = minimize(system, potential, cell="isotropic", pressure=10.0)
```

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 起始构型，须有 `mass` 或 `element` 列；`movable` 列（(N, 3) bool，同 VASP 的 selective dynamics）为 False 处使该原子保持静止 |
| `calculator` | `Calculator` | | | 计算能量和力，盒子弛豫时还计算维里 |
| `max_force` | float64 | 1e-3 | eV/Å | 每个力都低于它时收敛 |
| `max_steps` | int32 | 1000 | | 最大步数 |
| `max_step` | float64 | 0.1 | Å | 以当前速度运动的原子在一步中沿 x、y 或 z 至多移动这么远（LAMMPS 的 `dmax`） |
| `timestep` | float64 | 0.001 | ps | 动力学的初始时间步长（metal 单位下的 LAMMPS `timestep`） |
| `cell` | str | `None` | | 盒子如何变化，见下表 |
| `pressure` | float64 | 0.0 | GPa | 盒子弛豫时的外部静水压强 |
| `max_stress` | float64 | 1e-2 | GPa | 盒子弛豫时，每个被弛豫的应力分量与 $-p$ 的差都在此以内时收敛（对角元为 −`pressure`，非对角元为 0） |
| `save_every` | int32 | `None` | | 每隔这么多步保存一次构型（含第一个和最后一个），放入 `frames` |
| `callback` | callable | `None` | | 每步之后以 `callback(step, system, energy, max_force)` 调用；返回 True 则停止最小化 |
| `log` | str、路径或流 | `None` | | 把最小化过程写入该文件（覆盖）或该流（如 `sys.stdout`），同[分子动力学的日志](records.md#log)：先是表头，然后每 `log_every` 步和最后一步写 `step`、`energy` (eV)、`max_force` (eV/Å)、`max_stress`（GPa，被弛豫应力分量与目标的最大偏差；盒子不变时为 NaN）和 `wall` (s)，最后说明如何结束 |
| `log_every` | int32 | 10 | | 每隔这么多步向日志写一行 |
| `comm` | mpi4py 通信器 | `None` | | 分担力计算的进程；`MPI.COMM_SELF` 使每个进程单独做自己的最小化；默认为 MPI 启动的所有进程：见[多进程](processes.md#a-simulation-on-each-process) |

`cell` 决定盒子沿其周期方向如何变化；原子随之移动，非周期方向的晶格矢量保持不变。在 `pressure` 为 $p$ 时最小化的是焓 $E + pV$，因此弛豫后盒子的应力对角元为 $-p$。

| `cell` | 盒子 | 弛豫的应力分量 |
|---|---|---|
| `None` | 不变 | 无 |
| `"isotropic"` | 按一个因子缩放 | 对角元的平均 |
| `"axes"` | 沿每个笛卡尔轴按各自因子缩放 | 对角元 |
| `"full"` | 取任意不含旋转的应变 | 全部 |
| `"c"` | 保持前两个矢量，第三个改变长度和方向 | 前两个矢量所在平面上的面力：法向分量和两个切向分量 |

`"c"` 用于两个晶体之间的界面，例如[晶界](../properties/grain-boundary-energy.md)：界面保持晶体的晶格，两晶体则彼此分开和相对滑移。此时 `pressure` 只作用于该平面：在极小值处沿其法向的应力为 $-p$，面上的两个切应力为零，`max_stress` 判断这三个；沿平面方向的应力由固定矢量决定。盒子沿其第三个矢量必须周期。

它返回 `MinimizeResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 最后的构型，带 `forces` 和 `atomic_energies` 列，以及 `info` 中的 `energy`、`virial` (eV) 和 `stress` (GPa) |
| `converged` | bool | 是否每个力都低于 `max_force`，且盒子弛豫时每个被弛豫的应力分量与 $-p$ 之差在 `max_stress` 以内 |
| `steps` | int32 | 已走的步数 |
| `energy` | float64 | 最后构型的能量（eV） |
| `max_force` | float64 | 最后构型的最大力（eV/Å） |
| `stress` | (3, 3) float64 或 `None` | 最后构型的应力（GPa），拉伸为正；计算器不计算维里时为 `None` |
| `frames` | `System` 的 tuple 或 `None` | 给 `save_every` 时为保存的构型，带 `system` 的列和 `info`，`info` 中以 `timestep` 记步数；否则为 `None` |

只要计算器计算维里，`virial` 和 `stress` 就会写入 `info`，结果的 `stress` 也会给出，即使盒子不变也是如此。

对位置的步进与 LAMMPS 相同：同样的时间步长控制、混合和上坡步后回退半步，质量取自 `mass` 列，没有时取元素的标准原子量。质量改变的是路径，不是极小值；LAMMPS 从 data 文件取质量，EAM 则从势函数文件取。盒子弛豫通过另一条路径到达 LAMMPS `fix box/relax` 的极小值（LAMMPS 用 `min_style cg` 而非 FIRE 运行它）；LAMMPS 把盒子保持为受限三斜形式，所以两个盒子相差一个旋转。

保存的帧显示最小化的过程，含每一步的盒子和应力，并可写为轨迹：

<!-- skip-test -->
```python
from mdapy.io import write

result = minimize(system, potential, cell="full", save_every=10)
write("relaxation.xyz", result.frames)
```

回调逐步跟随最小化过程。对每个原子随机位移约 0.1 Å 的铜，弛豫到力低于 1e-4 eV/Å：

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

![扰动铜的 FIRE 最小化](images/minimize.png)

*能量和最大力在 121 步内下降若干数量级。每个折点是一次上坡步：FIRE 回退半步，让原子停下，并用更短的时间步长重新开始。*

在 `mpirun` 下，MDAPY 自带势函数的力在进程间分担：每个进程计算盒子中自己那一块的原子（同[多进程动力学](processes.md)），每个进程对全部原子走 FIRE 的步，即单进程的最小化，误差仅为力的舍入。[LAMMPS](potentials/lammps.md) 势函数按 LAMMPS 的划分计算，其他计算器在每个进程上整个计算。只有主进程写日志。

若到了 `max_steps` 仍未收敛，函数会发出警告并给出当时的最大力，照常返回已得到的结果，其 `converged` 为 `False`。

当 `max_force`、`max_step`、`timestep`、`max_stress`、`save_every` 或 `log_every` 不为正，`max_steps` 为负，`cell` 未知，在沿第三个矢量非周期的盒子中用 `"c"`，计算器不计算能量和力（盒子弛豫时不计算维里），或 `log` 既非路径也非流、或无法写入时，`minimize` 抛出 `InvalidParameter`；体系既没有质量也没有元素时抛出 [`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty)。

!!! quote "请引用"
    [Guénolé et al. (2020)](../reference/references.md#guenole2020) 和 [Bitzek et al. (2006)](../reference/references.md#bitzek2006)。

<!-- translated from c5db9d5b5704 -->
