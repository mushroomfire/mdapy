# 记录与帧

<p class="runs-on" markdown>**运行位置** CPU · [GPU](gpu.md) · [LAMMPS](in-lammps.md)</p>

[分子动力学](running.md)的运行边进行边给出：`thermo` 中的热力学状态、显示进度的日志，以及原子：在 `frames` 中，或由 `iterate` 逐个给出，写入文件或直接送入分析。

## `thermo` 的列 { #columns-of-thermo }

`thermo` 是迄今全部运行的 polars `DataFrame`，每次运行中每 `thermo` 步一行，开始和结束时各一行。

| `thermo` 的列 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `step` | int64 | | 时间步序号 |
| `time` | float64 | ps | 时间 |
| `temperature` | float64 | K | 温度，由 3N − 3 个方向（或 `movable` 列放开的方向）的动能得到 |
| `potential_energy`、`kinetic_energy`、`total_energy` | float64 | eV | 全部原子的能量 |
| `internal_energy` | float64 | eV | 电子处于某温度时，即[带 `electron_temperature` 的 DFT](../dft/warm-dense-matter.md#free-energy-and-internal-energy)：包含电子自由能的 `total_energy` 减去其 −TS |
| `pressure` | float64 | GPa | 压强；在 MDAPY 中使用不给维里的计算器时为 NaN |
| `volume` | float64 | Å³ | 盒子体积 |
| `stress` | (6,) float64 | GPa | 按 Voigt 顺序 xx、yy、zz、yz、xz、xy 的应力，拉伸时为正，坐标轴与 `system` 相同 |
| `hugoniot` | float64 | K | `"nphug"` 时：状态离 Hugoniot 曲线有多远，即它缺少的能量除以 1 K 的动能：见 [Hugoniostat](hugoniostat.md) |
| `shock_velocity`、`particle_velocity` | float64 | Å/ps | `"nphug"` 时：到达该状态的定常冲击波速度及其波后物质的速度；`"msst"` 时给出后者 |
| `rayleigh`、`lagrangian_position`、`msst_energy` | float64 | GPa、Å、eV | `"msst"` 时：见[多尺度冲击技术](msst.md#parameters) |
| `<name>_force` | (3,) float64 | eV/Å | 命名的 [`Move`](controls.md) 时，势函数作用在其原子上的力；命名的 [`Indenter`](indentation.md#parameters) 时，原子作用在压头上的力 |
| `<name>_energy` | float64 | eV | 命名的 [`Langevin`](controls.md) 时，自运行开始以来它给其原子组的热量，取走热量时为负；命名的 `Indenter` 时为其能量 |
| `primitive_kinetic_energy`、`spring_energy`、`ring_polymer_energy` | float64 | eV | 有 `beads` 时：见[路径积分](pimd.md#results)，其能量、温度和压强为量子估计量 |
| `electronic_loss` | float64 | eV | 有 [`ElectronicStopping`](electronic-stopping.md) 时，自运行开始以来原子传给电子的能量 |
| `electron_temperature`、`electron_energy` | float64 | K、eV | 有 [`TwoTemperature`](two-temperature.md#results) 时，含电子的各格子上电子的平均温度，以及电子能量 |
| `magnetization`、`mean_moment`、`magnetic_energy`、`spin_temperature` | (3,) float64、float64、float64、float64 | μ<sub>B</sub>、μ<sub>B</sub>、eV、K | 有[运动的磁矩](spin-lattice.md#results)时：原子的平均磁矩、磁矩大小的平均值、磁矩的能量及其温度 |
| `<name>_attempted`、`<name>_accepted` | int64 | | 命名的 [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics) 时，自运行开始以来尝试和接受的交换次数；其 `<name>_energy` 是交换增加的势能 |
| `<name>_sweeps` | float64 | | 带 `max_distance` 的命名 `SwapAtoms` 时，自运行开始以来每对[近邻](swap-monte-carlo.md#swaps-of-neighbors)平均被尝试的次数 |
| `atoms`、`<name>_arrived`、`<name>_left` | int64 | | 有 [`Deposit`](deposition.md#results) 时，原子数；命名的控制项给出自运行开始以来到达和移出的原子数；其 `<name>_energy` 是两者增加的能量 |
| `<name>_lambda` | float64 | | 命名的 [`Switch`](switching.md) 时，λ |
| `<name>_difference` | float64 | eV | 命名的 `Switch` 时，目标势的能量减去原势的能量 |

## 日志 { #log }

给出 `log` 时，动力学边运行边写出它在做什么，使长时间运行能显示进度，例如在终端用 `tail -f md.log`：

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(5, 5, 5))
copper = EAM.zhou(["Cu"])
with MolecularDynamics(crystal, copper, timestep=0.002, log="md.log") as md:
    md.velocities(600, seed=1)
    md.run(200, thermo=50)
```

```text
# MDAPY 2.2.0, molecular dynamics, 2026-11-19 13:29:02
# 500 atoms; box vectors 18.0750 18.0750 18.0750 Å long, periodic along a b c
# engine: MDAPY on the processor, 10 threads
# machine: Apple M5, 10 logical CPUs, 10 usable, 24.0 GB of memory
# potential: EAM(elements=('Cu',), cutoff=5.715751993501819)
# time step: 0.002 ps
#
# run 1: 200 steps, nve; thermo every 50
#     step        time   temperature    potential_energy    kinetic_energy        total_energy      pressure            volume      wall
         0      0.0000       600.000        -1769.991294         38.700444        -1731.290850      0.697585         5905.2042      0.00
        50      0.1000       256.824        -1747.829401         16.565321        -1731.264079      3.565728         5905.2042      0.02
       100      0.2000       324.699        -1752.217267         20.943354        -1731.273913      3.078099         5905.2042      0.03
       150      0.3000       307.193        -1751.084251         19.814151        -1731.270099      3.109218         5905.2042      0.04
       200      0.4000       301.119        -1750.691224         19.422382        -1731.268842      3.167338         5905.2042      0.06
# run 1: 200 steps in 0.06 s; 3340.2 steps/s, 1.67 million atom-steps/s, 577.2 ns/day
```

每次运行写出其设置、每 `thermo` 步一行（即 `thermo` 记录的行，带 `wall`，即自运行开始的秒数）以及速度；提前停止（被取消或失败）的运行会说明停在哪里。引擎是 CPU 上的 MDAPY 及其线程数，GPU 上的 MDAPY 及其显存、计算能力、多处理器数和精度，或 LAMMPS 及其进程数和命令行参数；机器一行是 CPU、其逻辑核数、本进程可用的核数和内存，名称同 `mdapy.show_versions()`，MPI 下为主进程的信息。[能量最小化](minimize.md)和[弹性带](neb.md)也在表头写出机器，势函数在 GPU 上时还写出该 GPU。非数字行的行首为 `#`，因此 `numpy.loadtxt("md.log")` 把每次运行的行读作一张表。MPI 下只有主进程写日志。`MolecularDynamics` 的每次运行和 `iterate` 写入同一日志，`close` 关闭它。自带日志的计算器（例如 [DFT](../dft/logs.md#in-molecular-dynamics)）写到另一个文件：两者用同一文件会抛出 `InvalidParameter`，因为它们的行格式不同。

## 写入文件的帧 { #frames-in-files }

`save_every` 保存的帧随 `MolecularDynamics` 或其 `frames` 的存在而留在内存中，每帧每个原子约 60 字节：一百帧、一百万个原子需要 6 GB。`iterate` 同 `run` 一样运行，但运行到哪一帧就给出哪一帧，一帧也不保留，因此 [`mdapy.io.write`](../structures/io.md) 可以在运行进行时把它们逐个写入文件，[`read_trajectory`](../structures/trajectory.md) 再逐个读回：

<!-- skip-test -->
```python
import mdapy
from mdapy.identify import CommonNeighborAnalysis
from mdapy.io import read_trajectory

with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    frames = md.iterate(5000, save_every=500, ensemble="nvt", temperature=300)
    mdapy.io.write("frames.xyz", frames)  # 内存中同时只有一帧

cna = CommonNeighborAnalysis()
with read_trajectory("frames.xyz") as trajectory:
    for frame in trajectory:
        print(frame.info["time"], cna.compute(frame).counts()["fcc"])
```

也可以不经文件，边来边分析：

<!-- skip-test -->
```python
with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    for frame in md.iterate(5000, save_every=500, ensemble="nvt", temperature=300):
        print(frame.info["time"], cna.compute(frame).counts()["fcc"])
```

每一帧都是一个 `System`，形式与 `system` 给出的相同：原子按 `system` 中的顺序排列，带全精度的速度、镜像和其他列、盒子，以及 `info` 中的步数和时间，LAMMPS 和 MDAPY 中都一样。运行随帧的读取而推进（从第一帧起），读取停止处运行就停止，例如用 `break` 跳出循环时，已运行的步数保留；读取帧期间，该动力学不接受其他 `run`、`iterate`、`velocities` 或 `command`。和 `save_every` 一样，若上一次运行没有给出开始时的原子，它会给出开始时的原子，使相继运行的帧首尾相接、各出现一次。

[在 LAMMPS 中](in-lammps.md#frames-from-a-dump)，LAMMPS 的 `dump` 也能写出帧。

## 错误 { #errors }

当 `log` 既不是路径也不是流，或无法写入时，抛出 `InvalidParameter`；`iterate` 抛出 `run` 会抛出的异常，选项方面的立即抛出，其余在读取帧时抛出，没有 `save_every` 时抛出 `InvalidParameter`；读取 `iterate` 的帧期间，`run`、`iterate`、`velocities` 和 `command` 抛出 `InvalidParameter`。见[运行](running.md#errors)。

<!-- translated from 9b654edbfd85 -->
