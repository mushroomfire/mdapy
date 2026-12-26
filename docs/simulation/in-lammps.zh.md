# 在 LAMMPS 中

<p class="runs-on" markdown>**运行位置** [LAMMPS](https://www.lammps.org)，stable_30Sep2026</p>

使用 [LAMMPS 计算器](potentials/lammps.md)时，同样的调用在 LAMMPS 中运行：使用它的 fix `nve`、`nvt`、`npt`、`nph`、`nphug` 和 `msst`，控制项也作为它的 fix，可使用其任何势函数和软件包，用 MPI 在多个进程上或在 GPU 上运行：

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
    md.command("compute peratom all pe/atom")  # 两次运行之间的任意 LAMMPS 命令
```

[从 MDAPY 运行 LAMMPS](../examples/molecular-dynamics.md) 说明它不适合什么，以及如何在多线程或 GPU 上运行；[用 MPI 在多个进程上运行 LAMMPS](../examples/mpi.md) 用 MPI 运行它。

## 各项对应哪个 fix { #what-runs-as-which-fix }

| 在 MDAPY 中 | 在 LAMMPS 中 |
|---|---|
| `ensemble="nve"`、`"nvt"`、`"npt"`、`"nph"` | `fix nve`、`nvt`、`npt`、`nph` |
| `thermostat="langevin"` | `fix langevin` 加 `fix nve` 或 `fix nph` |
| `"nphug"`、`"msst"` | `fix nphug`、`fix msst` |
| [`Hold`](controls.md) | `fix setforce` |
| [`Move`](controls.md) | `fix move linear` |
| [`AddForce`](controls.md) | `fix addforce` |
| [`Langevin`](controls.md) | 原子组上的 `fix langevin ... tally yes` |
| [`Deform`](deformation.md) | `fix deform` |
| [`AdaptiveTimestep`](adaptive-timestep.md) | `fix dt/reset` |
| [`Wall`](walls.md) | `fix wall/reflect`，运动壁面用 `fix wall/piston`（仅从下方沿 z） |
| [`Indenter`](indentation.md) | `fix indent` |
| [`ElectronicStopping`](electronic-stopping.md) | `fix electron/stopping` |
| [`TwoTemperature`](two-temperature.md) | `fix ttm`，在它[能做到](two-temperature.md#how-it-acts)的情况下 |
| [`Switch`](switching.md) | 无：仅 MDAPY 动力学，`engine="mdapy"` |
| [`SpinLangevin`](spin-lattice.md) | 无：仅 MDAPY 动力学，LAMMPS 的势函数放在 `Overlay` 中 |
| [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics) | 无：仅限使用 MDAPY 的 `EAM`、`NEP` 或 `MIRAP` 的 MDAPY 动力学；`md.command` 可定义 LAMMPS 自己的 `fix atom/swap` |
| [`Deposit`](deposition.md) | 无：仅 MDAPY 动力学，`engine="mdapy"` |

## MDAPY 动力学中的 LAMMPS 势函数 { #a-lammps-potential-in-mdapys-dynamics }

`engine="mdapy"` 在 MDAPY 自己的动力学中运行 LAMMPS 计算器：MDAPY 移动原子，LAMMPS 计算每一步的力、能量和维里。它让 LAMMPS 的任何 pair style 得到 LAMMPS 引擎做不到的功能：

- [路径积分](pimd.md)（`beads`）、`movable` 列，以及与元素质量不同的 `mass` 列（例如同位素）；
- [`Switch`](switching.md) 和 [`Deposit`](deposition.md)；
- 热容、热导率或耦合随温度变化、接受 [`ElectronicStopping`](electronic-stopping.md) 能量、耦合多种质量的原子，或处于[带真空的盒子](two-temperature.md#in-a-box-with-vacuum)中的 [`TwoTemperature`](two-temperature.md)；
- 任意取向盒子中的[壁面](walls.md)和沿某些方向[固定](controls.md)的原子、任意一侧的运动壁面，以及一次运行中超过 24 个控制项；
- [续算文件](restart.md)。

下面用 `movable` 列固定铜平板底部沿 z 方向的运动，LAMMPS 引擎会拒绝这一点：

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

该运行与 MDAPY 自己读取同一文件的 EAM 给出的运行一致到力的舍入误差。它在单个进程上运行，时间步在 CPU 上推进，每一步是 LAMMPS 的一次 `run 0`，LAMMPS 会重新构建其近邻列表：对 EAM 这样快的势函数，比 LAMMPS 自己推进慢几倍；对开销大的势函数（例如机器学习势），只慢一点。LAMMPS 自己能完成的运行请保留其引擎。`command` 和 `lammps` 不可用，[HNEMD](../properties/hnemd.md) 和 [Green–Kubo](../properties/green-kubo.md) 仍需要能给出每个原子热流的 MDAPY 势函数。

## 盒子与单位 { #the-box-and-the-units }

在 LAMMPS 中，动力学以 metal 单位运行（即 MDAPY 的单位），通过按 [LAMMPS 文档](https://docs.lammps.org/Python_install.html)所述安装的 Python 模块运行；`potential` 给出相互作用的命令、每个原子类型的元素以及 LAMMPS 的命令行参数（例如 Kokkos 的参数）。盒子可以任意取向且不必周期：LAMMPS 得到旋转为其自身形式的盒子，非周期方向为收缩包裹但永远不小于 `system` 的盒子（边界 `m`），所有结果按 `system` 的取向返回。MDAPY 自己的动力学在同样形式的盒子中工作，并像 LAMMPS 一样给出增大后的盒子；LAMMPS 在重新构建近邻列表时增大它，MDAPY 在每次记录时增大。

## LAMMPS 命令 { #lammps-commands }

`command(commands)` 在两次运行之间运行任意 LAMMPS 命令，一行或多行；`lammps` 是 LAMMPS 实例本身，用于 MDAPY 未封装的功能。命令定义的 fix 和 compute 会一直保留，直到某个命令删除它们；MDAPY 为一次运行定义的 fix 在运行结束时删除。

## 由 dump 写出帧 { #frames-from-a-dump }

使用 LAMMPS 时，`dump` 也能由 LAMMPS 自己写出帧：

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

LAMMPS 按它保存原子的顺序写出原子，该顺序在运行中会变化，每个原子带 `id`，按 `system` 的顺序从 1 编号。[`AtomicDisplacement`](../analysis/displacement.md) 和 [`MeanSquaredDisplacement`](../analysis/msd.md) 按它匹配各帧原子，`frame.sort("id")` 把它们排回 `system` 的顺序。其位置是 LAMMPS 的位置，对原点处、第一个矢量沿 x、第二个在 xy 平面内的盒子（如 `build_crystal` 生成的盒子），它们就是 `system` 的位置，精确到 dump 默认写出的六位数字（`format float %.10g` 写得更多）。`iterate` 是更好的选择：它能以任何支持多帧的格式写出，原子顺序和取向与 `system` 一致，LAMMPS 和 MDAPY 中都可以。dump 适合用 [MPI](../examples/mpi.md) 在多个进程上的运行，因为 `iterate` 会让每个进程接收每一帧的全部原子。

## 错误 { #errors }

使用 LAMMPS 计算器的 `MolecularDynamics` 对没有原子类型的元素、固定了原子的 `movable` 列和被 LAMMPS 拒绝的命令抛出 `InvalidParameter`，没有 LAMMPS Python 模块时抛出 `ImportError`；LAMMPS 引擎做不到的功能抛出 `InvalidParameter`，并指出做法 `engine="mdapy"`。在 MDAPY 动力学中，在多个进程上使用 LAMMPS 计算器抛出 `InvalidParameter`。`command` 在 MDAPY 中以及对 LAMMPS 拒绝的命令抛出 `InvalidParameter`；在 MDAPY 中和 `close` 之后访问 `lammps` 也抛出该异常。见[运行](running.md#errors)。

<!-- translated from a52beb07c9b1 -->
