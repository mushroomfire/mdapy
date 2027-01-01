# 在 LAMMPS 中

<p class="runs-on" markdown>**运行环境** [LAMMPS](https://www.lammps.org)，stable_30Sep2026</p>

使用 [LAMMPS 计算器](potentials/lammps.md)时，模拟在 LAMMPS 中进行，脚本里 `MolecularDynamics` 的用法不变。如果需要 MDAPY 没有的势函数或软件包，或者手头已经有 LAMMPS 的输入，就可以这样做。MDAPY 把每段模拟翻译成 LAMMPS 的 fix，LAMMPS 可以用 MPI 在多个进程上运行，也可以在 GPU 上运行：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import LAMMPS
from mdapy.simulation import MolecularDynamics

potential = LAMMPS(
    "pair_style eam/alloy\npair_coeff * * Cu_mishin1.eam.alloy Cu", elements=["Cu"]
)
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))
with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(10000, ensemble="npt", temperature=300, pressure=0.0, thermo=100)
    md.command("compute peratom all pe/atom")  # 两段模拟之间的任意 LAMMPS 命令
```

还有两个更完整的例子。[从 MDAPY 运行 LAMMPS](../examples/molecular-dynamics.md) 介绍怎样使用多个线程或 GPU，以及哪些任务直接用 LAMMPS 更合适；[用 MPI 在多个进程上运行 LAMMPS](../examples/mpi.md) 介绍怎样使用 MPI。

## 对应 LAMMPS 的哪个 fix { #what-runs-as-which-fix }

| 在 MDAPY 中 | 在 LAMMPS 中 |
|---|---|
| `ensemble="nve"`、`"nvt"`、`"npt"`、`"nph"` | `fix nve`、`nvt`、`npt`、`nph` |
| `thermostat="langevin"` | `fix langevin` 加 `fix nve` 或 `fix nph` |
| `"nphug"`、`"msst"` | `fix nphug`、`fix msst` |
| [`Hold`](controls.md) | `fix setforce` |
| [`Move`](controls.md) | `fix move linear` |
| [`AddForce`](controls.md) | `fix addforce` |
| [`Langevin`](controls.md) | `fix langevin ... tally yes`，作用于这组原子 |
| [`Deform`](deformation.md) | `fix deform` |
| [`AdaptiveTimestep`](adaptive-timestep.md) | `fix dt/reset` |
| [`Wall`](walls.md) | `fix wall/reflect`；移动的壁面用 `fix wall/piston`，它只能放在 z 的下侧并向上移动 |
| [`Indenter`](indentation.md) | `fix indent` |
| [`ElectronicStopping`](electronic-stopping.md) | `fix electron/stopping` |
| [`TwoTemperature`](two-temperature.md) | `fix ttm`，仅限[它能做到的情况](two-temperature.md#in-lammps) |
| [`Switch`](switching.md) | 没有，请用 `engine="mdapy"` |
| [`SpinLangevin`](spin-lattice.md) | 没有。把 LAMMPS 的势函数和磁性势函数一起放进 `Overlay`，用 MDAPY 自带的分子动力学运行 |
| [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics) | 没有。它需要 MDAPY 的 `EAM`、`NEP` 或 `MIRAP`。LAMMPS 有自己的 `fix atom/swap`，可以用 `md.command` 定义 |
| [`ExchangeAtoms`](grand-canonical-monte-carlo.md#in-molecular-dynamics) | 没有，它需要 MDAPY 的 `EAM`、`NEP` 或 `MIRAP`。LAMMPS 有自己的 `fix gcmc`，可以用 `md.command` 定义。在 stable_30Sep2026 中，它移除原子时不减去零密度处的嵌入能：用一个这部分能量为 5.4 eV 的 EAM 势，我们得到 51 个原子，而不是 6 个 |
| [`ForceBias`](force-bias.md#between-the-steps-of-molecular-dynamics) | 没有，请用 `engine="mdapy"`，或者用 `md.command` 定义 LAMMPS 自己的 `fix tfmc` |
| [`Deposit`](deposition.md) | 没有，请用 `engine="mdapy"` |

## 在 MDAPY 自带的分子动力学中使用 LAMMPS 势函数 { #a-lammps-potential-in-mdapys-dynamics }

有些功能只有 MDAPY 自带的分子动力学才有。想配合 LAMMPS 的势函数使用它们，就加上 `engine="mdapy"`。这时由 MDAPY 移动原子，LAMMPS 在每一步计算力、能量和维里。这样就能使用：

- [路径积分](pimd.md)（`beads`）和 `movable` 列；
- `mass` 列中的质量与 LAMMPS 所用的不同，例如同位素的质量；
- [`Switch`](switching.md)、[`ForceBias`](force-bias.md#between-the-steps-of-molecular-dynamics) 和 [`Deposit`](deposition.md)；
- `fix ttm` 做不到的 [`TwoTemperature`](two-temperature.md)，即以下任一情况：热容、热导率或耦合系数随温度变化，由电子接收 [`ElectronicStopping`](electronic-stopping.md) 的能量，与电子耦合的原子有几种质量，或者用在[带真空的盒子](two-temperature.md#in-a-box-with-vacuum)中；
- 任意取向的盒子中的[壁面](walls.md)，以及只沿某些方向[固定](controls.md)的原子；
- 任意一侧的移动壁面；
- 一段模拟中超过 24 个控制项；
- [续算文件](restart.md)。

下面的例子用 `movable` 列让铜平板的底部不能沿 z 移动，由 LAMMPS 移动原子时做不到这一点：

<!-- skip-test -->
```python
import numpy as np

z = crystal["positions"][:, 2]
movable = np.ones((len(crystal), 3), dtype=bool)
movable[z < 4.0, 2] = False  # 底部两层
slab = crystal.with_columns(movable=movable)
with MolecularDynamics(slab, potential, timestep=0.002, engine="mdapy") as md:
    md.velocities(600, seed=1)
    md.run(2000, ensemble="nvt", temperature=300)
```

结果与 MDAPY 自己的 EAM 读取同一个势函数文件得到的相同，只差舍入误差。这种用法有几个限制：

- 模拟只能在一个进程上运行，由 CPU 移动原子。
- 每一步都是 LAMMPS 的一次 `run 0`，近邻列表每次都要重建。用 EAM 这样快的势函数时，会比 LAMMPS 自己推进慢几倍；用机器学习势这样计算量大的势函数时，只慢一点。如果整段模拟都能由 LAMMPS 完成，就交给 LAMMPS。
- 不能使用 `command` 和 `lammps`。
- [HNEMD](../properties/hnemd.md) 和 [Green–Kubo](../properties/green-kubo.md) 要用到每个原子的热流，所以仍然需要 MDAPY 的势函数。

## 盒子与单位 { #the-box-and-the-units }

LAMMPS 用 metal 单位，这也是 MDAPY 的单位。MDAPY 通过 LAMMPS 的 Python 模块调用它，安装方法见 [LAMMPS 文档](https://docs.lammps.org/Python_install.html)。计算器里有相互作用的命令、每个原子类型对应的元素，以及 LAMMPS 的命令行参数，例如 Kokkos 的参数。

盒子可以有任意取向，也可以不是周期的。MDAPY 把它转成 LAMMPS 需要的形式，再把所有结果转回 `system` 的取向。沿非周期的方向，LAMMPS 会让盒子收缩到刚好包住原子，但不会小于 `system` 的盒子（边界条件 `m`）。

MDAPY 自带的分子动力学也这样处理盒子，只是非周期方向上盒子变大的时刻不同：LAMMPS 在重建近邻列表时扩大盒子，MDAPY 在每次记录时扩大。

## LAMMPS 命令 { #lammps-commands }

MDAPY 没有封装的功能，可以用两种方法使用：`command(commands)` 在两段模拟之间执行一行或多行 LAMMPS 命令，`lammps` 则是 LAMMPS 实例本身。你自己定义的 fix 和 compute 会一直保留，直到你把它们删除；MDAPY 定义的 fix 在每段模拟结束时删除。

## 用 dump 写出帧 { #frames-from-a-dump }

LAMMPS 也可以用 `dump` 自己写出帧：

<!-- skip-test -->
```python
with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.command(
        "dump frames all custom 500 frames.*.lammpstrj id element x y z vx vy vz\n"
        "dump_modify frames element Cu time yes"
    )
    md.run(5000, ensemble="nvt", temperature=300)
    md.command("undump frames")
```

这样写出的帧与 `iterate` 的帧有三点不同：

- **顺序。** LAMMPS 按自己存放原子的顺序写出，这个顺序在模拟过程中会变。每个原子都有一个 `id`，按 `system` 中的顺序从 1 开始编号。[`AtomicDisplacement`](../analysis/displacement.md) 和 [`MeanSquaredDisplacement`](../analysis/msd.md) 就是用它来对应不同帧中的原子，`frame.sort("id")` 则能恢复 `system` 的顺序。
- **取向。** 坐标是 LAMMPS 盒子里的坐标。如果盒子从原点开始，第一个矢量沿 x，第二个在 xy 平面内，坐标就与 `system` 的一致。`build_crystal` 生成的盒子就是这样。
- **精度。** LAMMPS 默认写六位有效数字，用 `dump_modify` 的 `format float %.10g` 可以写得更多。

大多数情况下用 [`iterate`](records.md#frames-in-files) 更好。凡是能存放多帧的文件格式它都能写，而且不论在 LAMMPS 还是 MDAPY 中，都保持 `system` 的顺序和取向。用 [MPI](../examples/mpi.md) 在多个进程上运行时，用 LAMMPS 写更合适，因为 `iterate` 会让每个进程都收到每一帧的所有原子。

## 错误 { #errors }

| 由谁抛出 | 错误 | 什么时候 |
|---|---|---|
| 使用 LAMMPS 计算器的 `MolecularDynamics` | `InvalidParameter` | 有元素没有对应的原子类型；用 `movable` 列固定了原子；`mass` 列与 LAMMPS 中的质量相差超过 0.5 %；LAMMPS 拒绝执行命令；设了 `engine="mdapy"`，却要在多个进程上运行 |
| | `ImportError` | 没有安装 LAMMPS 的 Python 模块 |
| `run`、`iterate` | `InvalidParameter` | LAMMPS 做不到所要求的事。如果 `engine="mdapy"` 可以做到，错误信息会说明 |
| `command` | `InvalidParameter` | 模拟在 MDAPY 中进行；LAMMPS 拒绝执行某条命令 |
| `lammps` | `InvalidParameter` | 模拟在 MDAPY 中进行；已经调用过 `close` |

其他错误见[运行分子动力学](running.md#errors)。

<!-- translated from 57ce1971e7bb -->
