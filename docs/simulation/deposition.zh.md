# 沉积

<p class="runs-on" markdown>**运行环境** CPU，也可以用[多个进程](processes.md) · [GPU](gpu.md)，单进程 · 不支持 [LAMMPS](in-lammps.md)</p>

!!! tip "使用 LAMMPS 势函数时"
    要用 LAMMPS 的势函数沉积原子，请把 LAMMPS 计算器传给 `MolecularDynamics(..., engine="mdapy")`。这时动力学由 MDAPY 完成，力由 LAMMPS 计算，详见 [在 MDAPY 自带的分子动力学中使用 LAMMPS 势函数](in-lammps.md#a-lammps-potential-in-mdapys-dynamics)。

想用蒸气或溅射出的原子生长薄膜，或者模拟溅射和离子注入，可以用 `Deposit` 让原子落到表面上。它是[分子动力学](running.md)的一个[控制项](controls.md)。表面上方有一个垂直于 z 的平面，每隔一定步数，新原子就从这个平面上的随机位置出发，向下运动。向上飞过这个平面的原子会从模拟中移除。

下面的例子中，1400 K 蒸发出来的铜落在 300 K 的铜 (001) 表面上。晶体的最底层固定不动，上面两层是热浴，把落下的原子带来的能量带走，其余原子自由运动：

```python
import numpy as np

import mdapy
from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Deposit, Hold, Langevin
from mdapy.visualization import plot, render

copper = EAM.zhou(["Cu"])
a = 3.615
crystal = build_crystal("fcc", a, elements="Cu", repeat=(6, 6, 3))  # 432 个原子
matrix = crystal.box.matrix.copy()
matrix[2, 2] = 32.0  # 留出真空；原子从盒子的上表面进入
crystal = crystal.with_box(mdapy.Box(matrix, pbc=(True, True, False)))
z = crystal["positions"][:, 2]
bottom, middle = z < 1.0, (z > 1.0) & (z < 5.0)

rng = np.random.default_rng(1)
vapor = rng.gamma(2.0, units.BOLTZMANN * 1400.0, 10_000)  # eV，平均 2 kT
arrivals = Deposit("Cu", every=300, energy=vapor, seed=1, name="film")
layers = [Hold(bottom), Langevin(middle, 300.0, seed=1)]

with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(1000, controls=layers)
    frames = list(md.iterate(45_000, save_every=1500, controls=[*layers, arrivals]))
    thermo, gone = md.thermo, md.departed

film = frames[-1]
len(film), thermo["film_arrived"][-1], gone.height  # 582, 150, 0
```

这块晶体每层有 72 个原子。数一数每层里的新原子，就能看出薄膜是怎样生长的：

```python
def coverage(system):
    new = system["positions"][system["id"] > len(crystal), 2]
    layer = np.round((new - z.max()) / (a / 2)).astype(int)
    return [(layer == k).sum() / 72 for k in (1, 2, 3)]


covered = np.array([coverage(frame) for frame in frames])
arrived = np.arange(len(frames)) * 5 / 72
with plot.style():
    fig, ax = plot.figure("single", 70)
    for k in range(3):
        ax.plot(arrived, covered[:, k], label=f"layer {k + 1}")
    ax.set_xlabel("Atoms arrived (layers)")
    ax.set_ylabel("Coverage")
    ax.legend()
    plot.save(fig, "images/deposition-coverage", formats=("png",))

new = film["id"] > len(crystal)
colors = np.where(new[:, None], (0.78, 0.56, 0.20), (0.58, 0.62, 0.66))
render(film, "images/deposition.png", color=colors, view=(1.0, 2.0, -0.6),
       width=900, height=640)  # fmt: skip
```

![带有到达原子的铜晶体](images/deposition.png)

*晶体（灰色）和落到上面的 150 个原子（金色）。有些原子还在飞行。*

![前三层覆盖度随到达原子数的变化](images/deposition-coverage.png)

*最初三个新原子层的覆盖度随到达原子数的变化。第一层快要填满时，第二层才开始生长。*

## 模拟没有包括什么 { #what-the-simulation-leaves-out }

- **真实的生长速率。** 这里 90 ps 长出两层，相当于 4 m/s。实验中薄膜的生长速率是 0.1 到 10 nm/s，至少慢一亿倍。模拟中的原子落下后能找到一个位置，但来不及扩散，下一批原子就到了。[交换原子](#an-alloy-film)可以弥补其中一部分：它会重新排布元素，但不能说明这需要多长时间。在前后两个原子到达之间用[力偏置蒙特卡洛](force-bias.md#between-the-steps-of-molecular-dynamics)可以让位置弛豫，同样没有时间。
- **薄膜的真实温度。** 每个原子把自己的动能和结合能带到表面，在铜中约为 3.5 eV，这些热量全都要往下流到热浴。所以在模拟的沉积速率下，薄膜顶部比热浴热。薄膜越厚，温差越大；导热差的材料，例如金属玻璃，温差也更大。想知道影响有多大，可以比较两种沉积速率。也可以把很长的沉积分成几段模拟，每段都给已经长出的原子加一个 `Langevin`。一段模拟的掩码，对应它开始时的原子，共 `len(md.system)` 个。
- **电荷。** 离子当作中性原子处理。

`thermo` 中的 `temperature` 不是薄膜的温度，因为它把飞行中的原子也算在内，而一个 0.2 eV 的原子相当于 1500 K。要得到薄膜的温度，请用平面以下、并且有近邻的那些原子的速度来计算。

## 能量和角度 { #the-energies-and-angles }

`energy` 和 `angle` 可以是一个数，也可以是一组样本，每个到达的原子从中抽取一个。常见的分布只要一两行代码：

```python
u = rng.random(10_000)
vapor = rng.gamma(2.0, units.BOLTZMANN * 1400.0, 10_000)  # 1400 K 蒸发
binding = 3.5  # eV
sputtered = binding * np.sqrt(u) / (1.0 - np.sqrt(u))  # Thompson 分布
sputtered = sputtered[sputtered < 100.0]  # 原子得到的能量不会超过离子能传给它的
cosine = np.degrees(np.arcsin(np.sqrt(rng.random(10_000))))  # 来自平面源
```

- **蒸发的原子。** 离开蒸气的原子，平均能量是 2 kT，而不是 3/2 kT，因为速度快的原子离开得更频繁。
- **溅射出的原子。** 它们服从 [Thompson (1968)](../reference/references.md#thompson1968) 的分布，与 E / (E + U)<sup>3</sup> 成正比，其中 U 是靶材表面的结合能。
- **自己的样本。** 实验测得的样本，或者用 SRIM 等程序算出的样本，也传给这两个参数。

!!! warning "能量和角度独立抽取"
    每个原子从整个 `energy` 中抽取能量，从整个 `angle` 中抽取角度。如果快原子和慢原子的入射角度不同，这种关联就会丢失。这时请把能量分成几个范围，每个范围单独做一段模拟，并使用对应的角度。

## 高能原子 { #energetic-atoms }

能量超过约 10 eV 时，固定的时间步长对撞击过程来说太长了。这时请加上 [`AdaptiveTimestep`](adaptive-timestep.md)，它在原子到达时缩短时间步长；再加上 [`ElectronicStopping`](electronic-stopping.md)，它扣除快原子损失给电子的能量。下面让 60 eV 的原子一个一个地到达：

```python
from mdapy.simulation.controls import AdaptiveTimestep, ElectronicStopping

energies = np.geomspace(1.0, 1000.0, 50)
stopping = ElectronicStopping(
    {"Cu": (energies, 0.12 * np.sqrt(energies))}, min_energy=5.0
)
impacts = Deposit("Cu", every=1000, energy=60.0, seed=1, name="ions")
with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(1000, controls=layers)
    md.run(5000, controls=[*layers, AdaptiveTimestep(0.02), stopping, impacts])
    md.thermo["ions_left"][-1]  # 溅射或反射的原子数
    md.departed  # 是哪些原子，速度多大
```

- **两次撞击之间的时间。** `every` 数的是步数，不是时间。用了自适应时间步长以后，两次到达之间的时间会变化。`every` 要足够大，让晶体在两次撞击之间冷却下来。
- **单次撞击。** 把 `every` 设成与这段模拟的步数相同。模拟结束时，平面以上的原子也会移除，所以 `departed` 里就是这次撞击溅射出的原子。
- **势函数**必须能描述靠得这么近的原子。很多势函数在拟合时没有考虑这样的距离，常见的做法是加上 [ZBL 排斥](potentials/pair-potentials.md)。
- **溅射产额。** 模拟结束时还在平面以下的原子不计入。模拟要足够长，让慢原子也能到达平面，否则得到的产额偏低。

这里的产额与 LAMMPS 的 `fix deposit` 和 `fix electron/stopping` 做过比较。两个程序都让单个铜原子垂直落在铜 (001) 表面上，每种能量撞击 10 000 次，使用相同的势函数、阻止本领、时间步长规则、固定层和热浴。下表是平均每次撞击溅射出的原子数和它的标准误差：

| 能量 | MDAPY | LAMMPS |
|---|---|---|
| 100 eV | 0.203 ± 0.004 | 0.195 ± 0.004 |
| 200 eV | 0.511 ± 0.007 | 0.503 ± 0.007 |

晶体只有五个晶胞厚，阻止本领也只是一个简单的函数。这些数字用来比较两个程序，不是对实验的预测。

## 合金薄膜 { #an-alloy-film }

要沉积合金，就在 `elements` 中写出每种元素的比例。基底可以是另一种元素，只要势函数包含所有这些元素。在同一段模拟中加上 [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics)，薄膜中相邻的原子就会在生长的同时交换位置。这个例子使用的势函数，是 [Cheng 等 (2009)](../reference/references.md#cheng2009) 针对这种合金拟合的。[金属玻璃薄膜](../examples/glass-film.md)说明了从哪里下载它，并用它生长薄膜：

<!-- skip-test -->
```python
from mdapy.simulation.controls import SwapAtoms

potential = EAM("ZrCuAl.lammps.eam")
arrivals = Deposit(
    {"Zr": 0.47, "Cu": 0.46, "Al": 0.07}, every=500, energy=vapor, seed=1, name="film"
)
swaps = SwapAtoms(every=100, swaps=2000, temperature=500.0, max_distance=3.6,
                  mask=~bottom, seed=1)  # fmt: skip
with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(200_000, thermo=5000, controls=[*layers, arrivals, swaps],
           restart="film.restart", restart_every=50_000)  # fmt: skip
```

这里必须设 `max_distance`，否则飞行中的原子会与薄膜中的原子交换位置。薄膜中一旦有了两种可以交换的元素，交换就开始了。

## 使用多个进程 { #on-many-processes }

设了 `seed` 以后，无论用多少个[进程](processes.md)，到达的原子都相同，到达的步数、元素、能量和角度也相同。最初，它们出发的位置也相同。后来，舍入误差会使两次模拟逐渐分开，同一批原子的任意两次模拟都会这样。于是，在一次模拟中离某个原子太近而不能用的位置，在另一次中可能是空的。

用 4 个进程生长的薄膜，与单进程生长的在统计上一致。我们比较了八对模拟，每一对的两次模拟都有相同的 400 次到达。离开的原子数、每个原子的能量、热浴吸收的热量、薄膜厚度和能量收支，差异都小于差值的标准误差的两倍。

下表是每步所用的时间，单位 ms，每个进程一个线程，在两颗 Intel Xeon Gold 6248 上测得。铜薄膜宽 200 Å，使用 Zhou 等人的 EAM，最底层固定，上面是热浴，每 500 步到达一个原子。LAMMPS 用 `fix deposit` 模拟同样的薄膜，一次把 skin 设为 1 Å，与 MDAPY 相同，一次用它自己的默认值 2 Å。每个时间只测了一次，较薄的薄膜运行 5000 步，较厚的运行 1500 步：

| 原子数 | 进程数 | MDAPY, 1 Å | LAMMPS, 1 Å | LAMMPS, 2 Å | 较快的 LAMMPS / MDAPY |
|---:|---:|---:|---:|---:|---:|
| 72 600 | 1 | 80.9 | 94.7 | 107.1 | 1.17 |
| 72 600 | 2 | 41.2 | 48.6 | 54.7 | 1.18 |
| 72 600 | 4 | 21.5 | 24.5 | 27.3 | 1.14 |
| 72 600 | 8 | 11.9 | 12.8 | 14.6 | 1.08 |
| 72 600 | 16 | 6.72 | 6.60 | 7.46 | 0.98 |
| 72 600 | 32 | 4.51 | 3.85 | 4.40 | 0.85 |
| 338 800 | 4 | 103.3 | 130.9 | 148.1 | 1.27 |
| 338 800 | 8 | 57.4 | 68.1 | 76.5 | 1.19 |
| 338 800 | 16 | 31.6 | 34.9 | 39.5 | 1.10 |
| 338 800 | 32 | 18.2 | 19.5 | 22.8 | 1.07 |

十行中有八行是 MDAPY 更快。模拟较薄的薄膜，进程数不超过 8 时，MDAPY 的速度是 LAMMPS 的 1.08 到 1.18 倍。模拟较厚的薄膜，无论用表中哪种进程数，都是 1.07 到 1.27 倍。较薄的薄膜用 16 和 32 个进程时是 LAMMPS 更快，MDAPY 的速度分别是它的 0.98 倍和 0.85 倍。处理到达的原子占 MDAPY 所用时间的 2 % 到 5 %，较厚的薄膜用 16 个进程时占 7 %。

## 参数 { #parameters }

`Deposit(elements, *, every, energy, atoms=1, angle=0.0, azimuth=None, position=None, seed=None, name=None)` 通过 `controls` 传给 `run` 或 `iterate`，一段模拟只能有一个：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `elements` | str 或从 str 到 float64 的映射 | | | 到达的原子的元素，或者每种元素的比例，每个原子的元素按比例抽取。比例会归一化，使总和为 1 |
| `every` | int32 | | | 两次到达之间的步数。第一批原子在模拟开始时到达 |
| `energy` | float64 或 (K,) float64 | | eV | 每个原子的动能，必须为正；也可以是一组样本，每个原子抽取其中一个，各样本被抽到的概率相同 |
| `atoms` | int32 | 1 | | 一次到达多少个原子 |
| `angle` | float64 或 (K,) float64 | 0.0 | 度 | 速度与法线的夹角，从 0 到小于 90；也可以像 `energy` 那样是一组样本 |
| `azimuth` | float64 | `None` | 度 | 速度在平面内的方向，从 x 轴转向 y 轴度量。默认对每个原子随机抽取 |
| `position` | float64 | `None` | Å | 平面的 z 坐标，平面必须在所有原子之上。默认是盒子的上表面 |
| `seed` | int32 | `None` | | 随机数种子，必须为正。`None` 表示每次不同。几段模拟用同一个种子时，会延续[同一个随机数序列](ensembles.md#seeds-over-several-runs) |
| `name` | str | `None` | | 设了名称时，`thermo` 记录到达和离开的原子，见[结果](#results) |

- **盒子**沿两个垂直于 z 的矢量必须是周期的，沿第三个矢量必须是开放的。
- **平面**与薄膜最高原子的距离，应当始终大于势函数的截断半径。新原子出发时，与其他所有原子的距离都大于截断半径。如果抽到的位置离某个原子太近，MDAPY 会重新抽取。平面离粗糙的薄膜很近时，就只剩薄膜低谷上方的位置可用；连续抽 100 次都不成功，模拟就会停止，并抛出 `CalculationFailed`。薄膜中的原子如果升到平面以上，也同样会移除。
- **各层的安排。** 最底层要固定，否则到达的原子的动量会把整块晶体往下推。热浴要放在撞击影响不到的深度，以免减慢受撞击的原子。`Deposit` 只能与 `ensemble="nve"` 一起使用，因为作用在所有原子上的恒温器或恒压器，也会减慢飞行中的原子。
- **新原子**不属于这段模拟中的任何 `Hold`、`Move`、`AddForce` 或 `Langevin`。`ElectronicStopping` 对它们起作用，`SwapAtoms` 也可能交换它们，`ForceBias` 也会移动它们，无论掩码是什么。
- **开销。** 每次有原子到达，MDAPY 都要重建一次近邻列表，并多算一次力。无论一次到达多少个原子（`atoms`），这在 CPU 上都相当于两三步的时间，在 GPU 上相当于三到六步。

## 结果 { #results }

`md.system` 是当前的原子，新原子排在最后。`id` 列（int64）用来识别它们，编号是 1、2、3……，如果体系原来就有 `id`，就接着往下编，用过的编号不会再用。各帧的原子数会变化，xyz、LAMMPS dump 和 MDAPY 自己的轨迹格式都能保存。

使用 `Deposit` 时，`thermo` 还会记录：

| 列 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `atoms` | int64 | | 原子数 |
| `<name>_arrived` | int64 | | 这段模拟开始以来到达的原子数 |
| `<name>_left` | int64 | | 这段模拟开始以来移除的原子数 |
| `<name>_energy` | float64 | eV | 原子的到达和离开所增加的能量：到达的原子的动能和势能，减去移除的原子的动能和势能 |

`<name>_energy` 可以用来检查时间步长。没有热浴时，`total_energy` 减去 `<name>_energy` 应当保持不变，只剩时间步长的误差。有热浴时，还要减去每个设了名称的 `Langevin` 和 `ForceBias` 的 `<name>_energy`；使用 `ElectronicStopping` 时，要加上 `electronic_loss`。

`md.departed` 是一个 `polars.DataFrame`，列出所有各段模拟中移除的原子：

| 列 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `id` | int64 | | 原子的 `id` |
| `element` | 与体系的 `element` 相同 | | 原子的元素 |
| `step` | int64 | | 在哪一步之后移除：原子越过平面以后，下一次有原子到达的时候，或者模拟结束的时候 |
| `positions` | (3,) float64 | Å | 移除时的位置 |
| `velocities` | (3,) float64 | Å/ps | 移除时的速度 |

这些内容全都保存在[续算文件](restart.md)里，续算时到达的原子也不变。

## 错误 { #errors }

参数超出表中的范围时，`Deposit` 会抛出 `InvalidParameter`。`run` 和 `iterate` 在下面几种情况会抛出该异常：

- 系综不是 `"nve"`，或者动力学设了[路径积分](pimd.md)的 `beads`；
- 盒子不满足“沿两个垂直于 z 的矢量是周期的，沿第三个矢量开放”，或者有原子在平面以上；
- 势函数没有截断半径，或者不认识到达的某种元素，或者 `ElectronicStopping` 没有这种元素的表；
- 势函数是带有成分专家的 [MIRAP](potentials/mirap.md) 模型，因为专家要按成分混合；
- 体系没有 `element` 列，或者有 `element`、`id`、`mass`、`image` 和 `movable` 以外的列，例如 `type`。新原子在其他列中没有数值，请先去掉这些列；
- 势函数带有磁矩；
- 一段模拟中有两个 `Deposit`，或者有一个，但同时用了下面任何一项：`Deform`、`Switch`、`TwoTemperature`、`SpinLangevin`、[`thermal_conductivity`](../properties/thermal-conductivity.md) 的热场、没有设 `max_distance` 的 `SwapAtoms`，或者 z 方向高侧的 `Wall`；
- 多个进程各用一个 GPU，或者多个进程中使用 `SwapAtoms`。这两种情况请只用一个进程。

<!-- translated from 982e9dfd0d31 -->
