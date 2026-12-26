# 沉积

<p class="runs-on" markdown>**运行环境** CPU，也可以用[多个进程](processes.md) · [GPU](gpu.md)，单进程 · 不支持 [LAMMPS](in-lammps.md)</p>

!!! tip "使用 LAMMPS 势函数时"
    `MolecularDynamics(..., engine="mdapy")` 配合 LAMMPS 计算器在 MDAPY 动力学中运行 `Deposit`，力由 LAMMPS 计算。见 [MDAPY 动力学中的 LAMMPS 势函数](in-lammps.md#a-lammps-potential-in-mdapys-dynamics)。

`Deposit` 是[分子动力学](running.md)运行的一个[控制项](controls.md)，让原子到达表面：用于由蒸气或溅射原子生长的薄膜、溅射和注入。每隔若干步，原子从表面上方垂直于 z 的平面上的随机位置出发，向下运动。平面上方向上运动的原子被移除。

1400 K 蒸发的铜落在其 300 K 的 (001) 表面上。底层固定，其上两层是带走热量的热浴，其余自由运动：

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
matrix[2, 2] = 32.0  # 真空；原子在其上表面处进入
crystal = crystal.with_box(mdapy.Box(matrix, pbc=(True, True, False)))
z = crystal["positions"][:, 2]
bottom, middle = z < 1.0, (z > 1.0) & (z < 5.0)

rng = np.random.default_rng(1)
vapour = rng.gamma(2.0, units.BOLTZMANN * 1400.0, 10_000)  # eV，平均 2 kT
arrivals = Deposit("Cu", every=300, energy=vapour, seed=1, name="film")
layers = [Hold(bottom), Langevin(middle, 300.0, seed=1)]

with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(1000, controls=layers)
    frames = list(md.iterate(45_000, save_every=1500, controls=[*layers, arrivals]))
    thermo, gone = md.thermo, md.departed

film = frames[-1]
len(film), thermo["film_arrived"][-1], gone.height  # 582, 150, 0
```

晶体的一层有 72 个原子。每层新原子的数目显示它如何生长：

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

*晶体（灰色）和到达其上的 150 个原子。有些还在飞行。*

![前三层覆盖度随到达原子数的变化](images/deposition-coverage.png)

*第一层几乎填满时第二层开始。*

## 模拟没有包括什么 { #what-the-simulation-leaves-out }

- **速率。** 这里两层在 90 ps 内长成，即 4 m/s。实验中薄膜以 0.1 到 10 nm/s 生长，慢一亿倍或更多。原子停在落处，但不像两次到达之间那样扩散。[原子交换](#an-alloy-film)能找回其中一部分：元素的排布，而不是它所需的时间。
- **热量。** 每个原子带来其动能和与表面的结合能（铜中约 3.5 eV），全部必须向下流到热浴。在这样的速率下，薄膜顶部比热浴热，薄膜越厚、导热越差（如金属玻璃）越明显。请比较两种速率。长时间沉积可以分段运行，每段为之前生长的原子加一个 `Langevin`：运行的 mask 针对其开始时的原子，即 `len(md.system)` 个。
- **温度。** `thermo` 中的温度是全部原子的，包括飞行中的原子，一个 0.2 eV 的原子相当于一个 1500 K 的原子。要得到薄膜温度，取平面以下且有近邻的那些原子的速度。
- **电荷。** 这里离子是中性原子。

## 能量和角度 { #the-energies-and-angles }

`energy` 和 `angle` 可给一个数或样本，每个原子从中抽一个。常见分布各一行：

```python
u = rng.random(10_000)
vapour = rng.gamma(2.0, units.BOLTZMANN * 1400.0, 10_000)  # 1400 K 蒸发
binding = 3.5  # eV
sputtered = binding * np.sqrt(u) / (1.0 - np.sqrt(u))  # Thompson 分布
sputtered = sputtered[sputtered < 100.0]  # 没有原子超过离子给出的能量
cosine = np.degrees(np.arcsin(np.sqrt(rng.random(10_000))))  # 来自平面源
```

离开蒸气的原子平均能量为 2 kT，不是 3/2 kT，因为快原子离开得更频繁。第二个是 [Thompson (1968)](../reference/references.md#thompson1968) 的溅射原子分布，正比于 E / (E + U)<sup>3</sup>，U 为靶表面结合能。来自 SRIM 等程序或实测的样本以同样方式给出。

!!! warning "能量和角度独立抽取"
    每个原子从全部 `energy` 中抽能量、从全部 `angle` 中抽角度。快原子与慢原子角度不同的表会丢失这一关系：对每个能量范围用各自角度运行一次。

## 高能原子 { #energetic-atoms }

约 10 eV 以上时固定时间步长对撞击来说太长。[`AdaptiveTimestep`](adaptive-timestep.md) 在原子到达时缩短步长，[`ElectronicStopping`](electronic-stopping.md) 扣除原子损失给电子的能量。60 eV 的原子，一次一个：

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
    md.departed  # 它们是什么、走得多快
```

- `every` 计步数而非时间：用自适应时间步长时到达间隔的时间会变。把 `every` 取得足够长，使晶体在两次撞击之间冷却。
- 一次运行一次撞击：`every` 与运行一样长。运行结束时也移除原子，使 `departed` 保存该撞击溅射出的原子。
- 势函数必须能描述如此接近的原子。许多势函数在那里未拟合；常见做法是添加 [ZBL 排斥](potentials/pair-potentials.md)。
- 产额不能靠离开缓慢或运行结束后才离开的原子来统计：运行结束时仍在平面以下的原子不计入。

与 LAMMPS 的 `fix deposit` 和 `fix electron/stopping` 核对：单个铜原子垂直落在铜 (001) 上，每个代码和能量各 10 000 次撞击，用相同的势函数、阻止、时间步长规则、固定层和热浴。每次撞击溅射原子数及标准误差：

| 能量 | MDAPY | LAMMPS |
|---|---|---|
| 100 eV | 0.203 ± 0.004 | 0.195 ± 0.004 |
| 200 eV | 0.511 ± 0.007 | 0.503 ± 0.007 |

晶体厚五个晶胞，阻止为简单函数：这些数字用于比较两个代码，不是实验产额。

## 合金薄膜 { #an-alloy-film }

`elements` 给出各元素的比例。基底可以是另一种元素，只要势函数包含全部元素。配合 [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics)，薄膜中的近邻在生长时交换位置。所用势函数出自 [Cheng et al. (2009)](../reference/references.md#cheng2009)，是针对该合金拟合的；[金属玻璃薄膜](../examples/glass-film.md)说明在哪里获取它并用它生长薄膜：

<!-- skip-test -->
```python
from mdapy.simulation.controls import SwapAtoms

potential = EAM("ZrCuAl.lammps.eam")
arrivals = Deposit(
    {"Zr": 0.47, "Cu": 0.46, "Al": 0.07}, every=500, energy=vapour, seed=1, name="film"
)
swaps = SwapAtoms(every=100, swaps=2000, temperature=500.0, max_distance=3.6,
                  mask=~bottom, seed=1)  # fmt: skip
with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(200_000, thermo=5000, controls=[*layers, arrivals, swaps],
           restart="film.restart", restart_every=50_000)  # fmt: skip
```

`max_distance` 是必需的：没有它，飞行中的原子会与薄膜原子交换位置。当薄膜有两种可交换元素时交换开始。

## 多进程 { #on-many-processes }

在 4 个[进程](processes.md)上生长的薄膜与单进程的相同：八对各 400 次到达的运行（每对到达相同）中，离开的原子、每原子能量、热浴热量、厚度和能量平衡的差异小于差值标准误差的两倍。

下表是每步时间（ms），每进程一个线程，用 Zhou 等人的 EAM 在 200 Å 宽的铜薄膜上，底层固定、其上热浴、每 500 步一个原子，对比 LAMMPS 在同一薄膜上的 `fix deposit`：一次用 1 Å 的 skin（即 MDAPY 的），一次用其默认的 2 Å；较薄的膜运行 5000 步，较厚的膜运行 1500 步，各运行一次，在两颗 Intel Xeon Gold 6248 上：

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

十行中八行 MDAPY 更快：较薄的膜在至多 8 个进程上为 LAMMPS 速度的 1.08 到 1.18 倍，较厚的膜为 1.07 到 1.27 倍。较薄的膜在 16 和 32 个进程上则是 LAMMPS 更快：MDAPY 的速度为其 0.98 和 0.85。原子到达的处理占 MDAPY 时间的 2 % 到 5 %，较厚的膜在 16 个进程上占 7 %。

## 参数 { #parameters }

`Deposit(elements, *, every, energy, atoms=1, angle=0.0, azimuth=None, position=None,
seed=None, name=None)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `elements` | str 或 str 到 float64 的映射 | | | 原子的元素，或各元素的比例（归一化到和为 1），按此抽取每个原子的元素 |
| `every` | int32 | | | 两次到达间的步数；第一批在运行开始时到达 |
| `energy` | float64 或 (K,) float64 | | eV | 每个原子的动能，须为正；或样本，每个原子从中抽一个，等概率 |
| `atoms` | int32 | 1 | | 一次到达的原子数 |
| `angle` | float64 或 (K,) float64 | 0.0 | 度 | 速度与法向的夹角，0 到小于 90；或如 `energy` 的样本 |
| `azimuth` | float64 | `None` | 度 | 速度在面内的方向，从 x 朝向 y；默认对每个原子抽取 |
| `position` | float64 | `None` | Å | 平面的 z，位于每个原子之上；默认为盒子上面 |
| `seed` | int32 | `None` | | 抽取的种子，须为正；`None` 时不可预测；带种子的运行抽取[同一个序列](ensembles.md#seeds-over-several-runs) |
| `name` | str | `None` | | 给名称时 `thermo` 记录下面的内容 |

- **平面**与薄膜最高原子的距离应保持大于势函数的截断半径：原子出发处离其他每个原子都比截断半径远，位置反复抽取直到满足。若平面贴近粗糙的薄膜，就只剩下凹谷上方的位置可用。抽 100 次位置后运行以 `CalculationFailed` 停止。升到平面以上的薄膜原子像其他原子一样移除。
- **盒子**沿两个垂直于 z 的矢量周期，沿第三个开放。
- **分层。** 固定底层，否则到达原子的动量会把晶体向下推。热浴应设在撞击波及不到的下方原子上，因为位于撞击波及处的热浴会制动这些原子。带 `Deposit` 的运行不接受对全部原子的恒温器或恒压器，只能 `ensemble="nve"`：否则它们会制动飞行中的原子。
- **到达的开销**是一次近邻列表和一次力计算：CPU 上为两三步的时间，GPU 上为三到六步，不论一次到达多少 `atoms`。
- **到达的原子**不在运行的任何 `Hold`、`Move`、`AddForce` 或 `Langevin` 中。它们受 `ElectronicStopping` 作用，`SwapAtoms` 也会移动它们，无论其 mask 如何。
- **在[多进程](processes.md)上**，对同一 `seed`，到达的原子与单进程相同：步数、元素、能量和角度相同。起始位置也相同，直到两次运行因舍入而分开（同样原子的两次运行随时间都会如此）：之后一次运行中离某原子太近的位置在另一次中可能是空闲的。

## 结果 { #results }

`md.system` 有当前的原子，后到达的原子排在其余原子之后。其 `id` (int64) 标识每个：1、2、3 依此类推，或从体系原有 `id` 续编，且不重复使用。xyz、LAMMPS dump 和 MDAPY 自有格式的轨迹可保存原子数不同的帧。

带 `Deposit` 的运行中 `thermo` 记录：

| 列 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `atoms` | int64 | | 原子数 |
| `<name>_arrived` | int64 | | 运行开始以来到达的原子数 |
| `<name>_left` | int64 | | 运行开始以来移除的原子数 |
| `<name>_energy` | float64 | eV | 两者带来的能量：到达原子的动能与势能，减去移除原子的 |

没有热浴时，`total_energy` 减 `<name>_energy` 在时间步长误差内为常数：可用来检查时间步长。有热浴时还要减去每个带名称 `Langevin` 的 `<name>_energy`，并加上 `electronic_loss`。

`md.departed` 是一个 `polars.DataFrame`，列出所有运行中移除的原子：

| 列 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `id` | int64 | | 原子 |
| `element` | 体系中 `element` 的类型 | | 它的元素 |
| `step` | int64 | | 在其后被移除的步数，即越过平面后的第一次到达时或运行结束时 |
| `positions` | (3,) float64 | Å | 它所在位置 |
| `velocities` | (3,) float64 | Å/ps | 它的速度 |

[续算文件](restart.md)保存这一切，运行以同样的到达继续。

## 错误 { #errors }

以下情况抛出 `InvalidParameter`：选项超出范围；`"nve"` 以外的系综；[路径积分](pimd.md)的 `beads`；势函数或 `ElectronicStopping` 表中没有的元素；不符合上述要求的盒子；平面以上的原子；无截断半径的势函数，或带专家的 [MIRAP](potentials/mirap.md) 模型（专家按组分合并）；体系中 `element`、`id`、`mass`、`image` 和 `movable` 以外的列（到达原子没有其值，如 `type`：请删去）；磁矩；每进程一个 GPU 的多进程，或带 `SwapAtoms` 的多进程：请在单进程运行；以及同一运行中的 `Deform`、`Switch`、`TwoTemperature`、不带 `max_distance` 的 `SwapAtoms` 或沿 z 的高侧 `Wall`。

<!-- translated from 48aeb29e0bea -->
