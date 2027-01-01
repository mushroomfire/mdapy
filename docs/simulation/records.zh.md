# 记录与帧

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md) · [LAMMPS](in-lammps.md)</p>

一次[分子动力学](running.md)模拟会留下三类结果：

- 温度、压强等热力学状态，存成一张表，放在 `thermo` 里；
- 日志，一个文本文件，用来查看模拟的进度；
- 原子的位置和速度，可以保存在内存里（`frames`），也可以用 `iterate` 逐帧读取，边模拟边写文件或分析。

## `thermo` 的列 { #columns-of-thermo }

`thermo` 是 polars 的 `DataFrame`，包含到目前为止的所有模拟。每段模拟开始时记一行，之后每 `thermo` 步记一行，结束时再记一行。如果一段模拟紧接着上一段开始，交接的那一步只有一行。只属于某个系综或控制项的列，在其他模拟的行里是空值（null）。

| `thermo` 的列 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `step` | int64 | | 时间步序号 |
| `time` | float64 | ps | 时间 |
| `temperature` | float64 | K | 温度，由 3N − 3 个方向的动能算出；如果 `movable` 列或控制项固定或移动了原子，就只算仍能自由运动的方向 |
| `potential_energy`、`kinetic_energy`、`total_energy` | float64 | eV | 全部原子的能量 |
| `internal_energy` | float64 | eV | 用于电子有温度的情况，例如[设了 `electron_temperature` 的 DFT](../dft/warm-dense-matter.md#free-energy-and-internal-energy)。这时 `total_energy` 包含电子的自由能，而这一列是 `total_energy` 去掉电子的熵项 −TS |
| `pressure` | float64 | GPa | 压强。在 MDAPY 中，如果计算器不计算维里，则为 NaN |
| `volume` | float64 | Å³ | 盒子体积 |
| `stress` | (6,) float64 | GPa | 应力，按 Voigt 顺序 xx、yy、zz、yz、xz、xy 排列，拉伸时为正，坐标轴与 `system` 相同 |
| `hugoniot` | float64 | K | 用于 `"nphug"` 和 `"msst"`：当前状态离 Hugoniot 曲线有多远，即它还缺的能量除以 N_f k_B，其中 N_f 是自由度的数目。见 [Hugoniostat](hugoniostat.md) |
| `shock_velocity`、`particle_velocity` | float64 | Å/ps | 用于 `"nphug"`：到达当前状态的定常冲击波的速度，以及波后物质的速度。`"msst"` 只记录后者 |
| `rayleigh`、`lagrangian_position`、`msst_energy` | float64 | GPa、Å、eV | 用于 `"msst"`，见[多尺度冲击技术](msst.md#parameters) |
| `<name>_force` | (3,) float64 | eV/Å | [`Move`](controls.md) 设了名称时，是势函数作用在这组原子上的力；[`Indenter`](indentation.md#parameters) 设了名称时，是原子作用在压头上的力 |
| `<name>_energy` | float64 | eV | [`Langevin`](controls.md) 设了名称时，是这段模拟开始以来热浴传给这组原子的热量，取走热量时为负；`Indenter` 设了名称时，是压头的能量 |
| `primitive_kinetic_energy`、`spring_energy`、`ring_polymer_energy` | float64 | eV | 设了 `beads` 时才有。这时能量、温度和压强都由量子估计量算出，见[路径积分](pimd.md#results) |
| `electronic_loss` | float64 | eV | 使用 [`ElectronicStopping`](electronic-stopping.md) 时，这段模拟开始以来原子传给电子的能量 |
| `electron_temperature`、`electron_energy` | float64 | K、eV | 使用 [`TwoTemperature`](two-temperature.md#results) 时，电子的平均温度（对含有电子的格子取平均）和电子的能量 |
| `magnetization`、`mean_moment`、`magnetic_energy`、`spin_temperature` | (3,) float64、float64、float64、float64 | μ<sub>B</sub>、μ<sub>B</sub>、eV、K | [磁矩参与运动](spin-lattice.md#results)时：原子的平均磁矩（矢量）、磁矩大小的平均值、磁矩的能量和磁矩的温度 |
| `<name>_attempted`、`<name>_accepted` | int64 | | [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics) 设了名称时，这段模拟开始以来尝试和接受的交换次数。它的 `<name>_energy` 是这些交换增加的势能 |
| `<name>_energy` | float64 | eV | [`ForceBias`](force-bias.md#between-the-steps-of-molecular-dynamics) 设了名称时，这段模拟开始以来它的移动所增加的势能 |
| `<name>_sampled_temperature` | float64 | K | `ForceBias` 设了名称时，最近一轮移动的[采样温度](force-bias.md#choosing-the-largest-move)，第一轮之前为空值（null） |
| `<name>_sweeps` | float64 | | `SwapAtoms` 设了名称和 `max_distance` 时，这段模拟开始以来每对[近邻](swap-monte-carlo.md#swaps-of-neighbors)平均尝试过多少次 |
| `atoms`、`<name>_arrived`、`<name>_left` | int64 | | 使用 [`Deposit`](deposition.md#results) 时的原子数。如果设了名称，还记录这段模拟开始以来到达和移除的原子数；它的 `<name>_energy` 是两者合起来增加的能量 |
| `atoms`、`<name>_n`、`<name>_inserted`、`<name>_removed` | int64 | | 使用 [`ExchangeAtoms`](grand-canonical-monte-carlo.md#in-molecular-dynamics) 时的原子总数。设了名称时，还有它那种元素的原子数，以及这段模拟开始以来出现和消失的原子数；它的 `<name>_energy` 是这些原子增加的势能 |
| `<name>_lambda` | float64 | | [`Switch`](switching.md) 设了名称时，λ 的值 |
| `<name>_difference` | float64 | eV | `Switch` 设了名称时，目标势函数的能量减去原势函数的能量 |

## 日志 { #log }

想随时了解长时间模拟的进度，就给 `MolecularDynamics` 设 `log`。日志每写一行都立即存入文件，所以可以在终端用 `tail -f md.log` 查看：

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

日志开头说明这次模拟的情况：

- `engine` 是移动原子的程序。它可能是 CPU 上的 MDAPY，后面写线程数；也可能是 GPU 上的 MDAPY，后面写显存、计算能力（compute capability）、多处理器数和精度；还可能是 LAMMPS，后面写进程数和命令行参数。
- `machine` 依次是 CPU 型号、逻辑 CPU 数、本进程可用的逻辑 CPU 数和内存，与 `mdapy.show_versions()` 显示的相同。使用 MPI 时，写的是主进程所在的机器。

接下来，每段模拟先写自己的设置，再每 `thermo` 步写一行 `thermo` 的主要列，结束时写运行速度。最后一列 `wall` 是这段模拟开始以来的秒数。如果模拟被取消或出错，日志会写明停在哪一步。

凡不是数据的行都以 `#` 开头，所以 `numpy.loadtxt("md.log")` 能把所有模拟的数据读成一张表。同一个 `MolecularDynamics` 的 `run` 和 `iterate` 都写进同一个日志，直到调用 `close` 才关闭。使用 MPI 时，只有主进程写日志。

有的计算器也能写日志，例如 [DFT](../dft/logs.md#in-molecular-dynamics)。请给它另设一个文件：两种日志的列不同，如果用了同一个文件，MDAPY 会抛出 `InvalidParameter`。

[能量最小化](minimize.md)和[微动弹性带](neb.md)也能写日志，开头同样写明机器，以及势函数所用的 GPU。

## 把帧写入文件 { #frames-in-files }

用 `save_every` 保存的帧一直留在内存里，直到 `MolecularDynamics` 和它的 `frames` 都不再使用。每帧每个原子约占 60 字节，所以一百万个原子的一百帧需要 6 GB。

体系很大或模拟很长时，请改用 `iterate`。它和 `run` 一样进行模拟，但每到要保存的一步就把这一帧交给你，自己不保留。这样，模拟还在进行，[`mdapy.io.write`](../structures/io.md) 就能把各帧逐个写入文件；[`read_trajectory`](../structures/trajectory.md) 也能逐帧读回来：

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

也可以不写文件，直接分析每一帧：

<!-- skip-test -->
```python
with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    for frame in md.iterate(5000, save_every=500, ensemble="nvt", temperature=300):
        print(frame.info["time"], cna.compute(frame).counts()["fcc"])
```

每一帧都是一个 `System`，与 `md.system` 的形式相同：包含盒子，原子按初始体系的顺序排列，速度、镜像标志和其他列都是全精度。`info` 里有步数和时间。在 LAMMPS 和 MDAPY 中都是这样。

只有在你读取帧的时候，模拟才往前走：

- 读第一帧时模拟才开始，停止读取时模拟就停下，例如在 `for` 循环里用 `break`。已经走过的步数会保留。如果把迭代器存进了变量，请调用它的 `close()` 来结束这段模拟。
- 在此之前，同一个 `MolecularDynamics` 不接受新的 `run`、`iterate`、`velocities` 或 `command`。

和 `run` 的 `save_every` 一样，`iterate` 也会返回开始时的原子，除非上一段模拟已经返回过。所以把连续几段模拟的帧接在一起，每一步只出现一次。

使用 LAMMPS 计算器时，也可以让 LAMMPS 用 [`dump`](in-lammps.md#frames-from-a-dump) 写出各帧。

## 错误 { #errors }

- `log` 既不是路径也不是流，或者文件无法写入时，抛出 `InvalidParameter`。
- `iterate` 没有设 `save_every` 时，抛出 `InvalidParameter`。它在调用时就检查各个参数，`run` 的其他错误则在读取帧的过程中抛出。
- 还在读取 `iterate` 的帧时，调用 `run`、`iterate`、`velocities` 或 `command` 会抛出 `InvalidParameter`。

`run` 的错误见[运行分子动力学](running.md#errors)。

<!-- translated from e268608db708 -->
