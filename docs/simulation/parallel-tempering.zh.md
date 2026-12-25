# 副本交换（并行回火）

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md)（势函数在 GPU 上时） · 任意计算器 · [多个进程](processes.md)，每个进程负责一部分副本</p>

团簇、小合金或缺陷可能有几个由高势垒隔开的状态。低温下分子动力学停留在出发的状态，其平均值仅属于该状态。`mdapy.simulation.ParallelTempering` 让同样的原子同时在几个温度下运行，即*副本*，并让相邻温度不时交换其副本，每次交换按使每个温度保持平衡的规则接受 ([Hukushima and Nemoto 1996](../reference/references.md#hukushima1996))。副本于是在热时越过势垒，把找到的东西带到低温。该方法也叫 replica exchange；[Earl and Deem (2005)](../reference/references.md#earl2005) 作了综述。

!!! warning "不适用于大体系，也不适用于玻璃"
    体系越大温度必须靠得越近，因此副本数随原子数平方根增长，从最低温到最高温的路程也随之增长。它适用于几十到几千原子。对块体玻璃收益有限 ([Berthier and Reichman 2023](../reference/references.md#berthier2023))：副本只在顶端忘记其结构，带下来的并不比从那里淬火更好。要使玻璃或合金的元素有序趋向平衡，请在缓慢冷却时交换原子：[`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics)。

    它也不是为机器学习势收集训练结构的方法。每个温度的取样方式与普通动力学相同，因此结构就是相同温度和压强下普通运行的结构，而后者更便宜：见[生成结构](../mlip/generation.md)。

## 熔化的团簇 { #a-cluster-that-melts }

十三个氩原子组成二十面体，在某温度范围内反复熔化和凝固。六个短运行给出若干温度下的平均能量，`temperature_ladder` 由此找出交换频率相等的温度：

```python
import numpy as np
from mdapy import Box, System
from mdapy.calculators import LennardJones
from mdapy.simulation import ParallelTempering, temperature_ladder
from mdapy.simulation.controls import Indenter

potential = LennardJones({"Ar": (0.0104, 3.4)}, cutoff=13.6)

# 二十面体中心一个原子，顶点十二个
golden = (1 + 5**0.5) / 2
corners = [[0, s, t * golden] for s in (1, -1) for t in (1, -1)]
corners = np.vstack([np.roll(corners, k, axis=1) for k in range(3)])
places = np.vstack([[0, 0, 0], 3.67 * corners / np.hypot(1, golden)]) + 25.0
cluster = System(places, Box(50.0, pbc=False), elements=["Ar"] * 13)

# 没有原子能离开的球
wall = Indenter(center=(25, 25, 25), radius=13.6, side="in", stiffness=0.01)
options = {
    "exchange_every": 50,
    "thermo": 50,
    "thermostat_damping": 0.5,
    "controls": [wall],
}

few = ParallelTempering(
    cluster, potential, [22, 27, 32, 37, 42, 48], timestep=0.01, seed=1
)
few.run(4000, **options)
late = few.thermo.filter(few.thermo["step"] > 1000)
means = [
    late.filter(late["target"] == t)["potential_energy"].mean()
    for t in few.temperatures
]
temperature_ladder(few.temperatures, means, lowest=22, highest=48)
# 22、27.7、31.8、35.6、40.6 和 48 K
```

对如此小的体系，比必需更近的温度无害，且给出更光滑的曲线。能量涨落给出每个温度的热容：

<!-- skip-test -->
```python
from mdapy.units import BOLTZMANN
from mdapy.visualization import plot

temperatures = np.geomspace(22, 48, 10)
with ParallelTempering(
    cluster, potential, temperatures, timestep=0.01, seed=2, log="tempering.log"
) as pt:
    pt.run(1_000_000, **options)

pt.exchanges  # 每两个相邻温度的尝试、接受和接受率
pt.round_trips  # 每个副本从最低温到最高温再返回的次数

rows = pt.thermo.filter(pt.thermo["step"] > 100_000)
capacity = []
for t in temperatures:
    energy = rows.filter(rows["target"] == t)["potential_energy"]
    # 以每原子 kB 计，其中 3/2 为动能部分
    capacity.append(energy.var() / (BOLTZMANN * t) ** 2 / 13 + 1.5)

with plot.style():
    fig, ax = plot.figure("single", 65)
    ax.plot(temperatures, capacity, "o-")
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel(r"Heat capacity ($k_\mathrm{B}$ per atom)")
    plot.save(fig, "images/parallel-tempering", formats=("png",))
```

![十三个氩原子的热容](images/parallel-tempering.png)

*由一次含十个温度的运行得到的 Ar<sub>13</sub> 热容：共一千万步，在一个 Apple M5 核上每步 0.29 ms，即 `MolecularDynamics` 一步的时间。*

35 K 附近的峰是团簇熔化：在几开尔文范围内它时而是二十面体、时而是液滴。该运行中每个副本从最低温到最高温再返回 17 到 29 次，54 到 76 % 的交换被接受。换种子的第二次运行给出的热容相差至多 0.3 $k_\mathrm{B}$。最后一个温度处的上升是原子离开液滴所致，取决于球半径。

## 读取结果 { #reading-the-results }

- `thermo` 每隔 `thermo` 步对**每个温度**记一行。`target` 是恒温器保持的温度，`replica` 是当时在那里的副本。一个 `target` 的行是该温度平衡的样本，`"npt"` 下亦然。
- **某温度处的原子是不同副本的片段。** 它们给出平均，不给出时间：没有扩散、速度关联或粘度。
- **够长吗？** 每个副本应从最低温到最高温再返回数次，即 `round_trips`。这必要但不充分：游走可能很快而副本在顶端并不改变状态。运行两次，一次从有序、一次从熔融或无序状态（`system` 对每个温度可取），平均应一致。
- 两相邻间接受率接近 0 会把温度分成永不相遇的两组。在其间加一个。远高于 0.4 时温度靠得比必要更近：能量正态分布时约 0.2 对游走最优 ([Earl and Deem 2005](../reference/references.md#earl2005))，更高则为非正态分布处留有余量。

## 选择温度 { #choosing-the-temperatures }

最高温必须是体系在运行的一小部分内忘记其状态的温度。最低温是关心的温度。两者之间的温度这样选取。

`temperature_ladder(temperatures, enthalpies, *, lowest, highest, acceptance=0.4)` 取几个短运行的平均能量，给出数目最少的一组温度，使每对相邻温度都以相同且不低于该值的概率交换：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `temperatures` | (K,) float64 | | K | 短运行的温度，两个或更多，递增 |
| `enthalpies` | (K,) float64 | | eV | 每个温度下整个体系的平均势能，恒压时加压强乘平均体积；不含不参与交换的动能；须递增 |
| `lowest`、`highest` | float64 | | K | 结果的首末温度，在短运行温度范围内 |
| `acceptance` | float64 | 0.4 | | 交换的最低概率 |

它返回温度，(M,) float64，单位 K。能量按正态分布处理，涨落由其平均值的斜率给出；两温度的平均接受率为 $\operatorname{erfc}(\sqrt{m}/2)$，其中 $m = (1/k_\mathrm{B}T_1 - 1/k_\mathrm{B}T_2)(H_2 - H_1)$，$H$ 为焓。当能量未平衡、低于玻璃化转变，或在一级相变处（能量有两个峰）时，实际接受率不同：短运行后查看 `exchanges`。

## 参数 { #parameters }

`ParallelTempering(system, potential, temperatures, *, timestep=0.001, seed=None, log=None,
comm=None)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System`，或每个温度一个 | | | 每个副本出发的原子，或每个温度一个体系（最低温在前），原子相同 |
| `potential` | `Calculator` | | | 相互作用，副本共享 |
| `temperatures` | (M,) float64 | | K | 两个或更多温度，递增 |
| `timestep` | float64 | 0.001 | ps | 每个副本的时间步长；按最高温选择 |
| `seed` | int64 | `None` | | 速度、随机力和交换的种子；`None` 时不可预测 |
| `log` | str、路径或流 | `None` | | 写表头、每 `thermo` 步每个温度一行，以及每次运行的交换 |
| `comm` | mpi4py 通信器 | `None` | | 分担副本的进程；默认为 MPI 启动的所有进程 |

`run(steps, *, ...)` 运行每个副本，`iterate(steps, *, save_every, ...)` 还给出原子：每 `save_every` 步一个 tuple，每个温度一个 `System`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `steps` | int32 | | | 每个副本的步数 |
| `exchange_every` | int32 | 100 | | 两次交换间的步数；相邻对 0–1、2–3、… 与 1–2、3–4、… 轮流尝试 |
| `ensemble` | str | `"nvt"` | | `"nvt"`（盒子相同的副本）或 `"npt"` |
| `pressure` | float64 | `None` | GPa | `"npt"` 的压强，每个副本一个值 |
| `barostat` | str | `"iso"` | | 盒子如何变化，同[系综](ensembles.md)；副本盒子只能在它改变的方面不同 |
| `thermostat` | str | `"langevin"` | | `"langevin"`（所有原子自由时随机力总和为零）或 `"nose-hoover"` |
| `thermostat_damping` | float64 | `None` | ps | `None` 时为 100 个时间步 |
| `barostat_damping` | float64 | `None` | ps | `None` 时为 1000 个时间步 |
| `thermo` | int32 | 100 | | 每隔这么多步记录每个副本的状态 |
| `controls` | 序列 | `None` | | 不带温度的 `SwapAtoms`，以及不移动的 `Indenter` |
| `progress`、`cancel` | | `None` | | 同 [`MolecularDynamics.run`](running.md) |
| `restart`、`restart_every` | str 或路径、int32 | `None`、1000 | | 写一个包含每个副本的[续算文件](restart.md) |

它持有的内容：

| 名称 | 类型 | 含义 |
|---|---|---|
| `thermo` | `polars.DataFrame` | 分子动力学的[记录](records.md)，带 `target`（float64，K）和 `replica` (int64)；每个温度一行 |
| `exchanges` | `polars.DataFrame` | 每对相邻一行：`lower`、`upper`（float64，K）、`attempted`、`accepted` (int64) 和 `acceptance` (float64) |
| `round_trips` | (M,) int64 | 每个副本从最低温到最高温再返回的次数 |
| `systems` | `System` 的 tuple | 当前各温度的原子，最低温在前，`info` 中带 `temperature` 和 `replica` |
| `temperatures` | (M,) float64 | 单位 K |
| `step` | int32 | 已运行步数 |

`save(path)`、`ParallelTempering.load(path, potential)` 和 `resume()` 与[分子动力学](restart.md)的用法相同，进程数也可以与保存时不同。从文件继续的运行与未中断的运行在舍入内一致，但不逐位一致，因为近邻列表会重建。

## 配合原子交换 { #with-swaps-of-atoms }

`controls` 中的 [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics) 在每个副本所在温度下交换其元素；`thermo` 中其计数属于该温度。低温下很难被接受的交换在高温下完成，再传到低温：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation.controls import SwapAtoms

# 108 个原子的 Cu3Au，元素随机
alloy = build_crystal("fcc", 3.8, elements="Cu", repeat=3)
elements = ["Au"] * 27 + ["Cu"] * 81
alloy = alloy.with_columns(element=np.random.default_rng(1).permutation(elements))

with ParallelTempering(
    alloy, EAM.zhou(["Cu", "Au"]), np.geomspace(400, 900, 8), timestep=0.002, seed=1
) as pt:
    pt.run(
        100_000,
        ensemble="npt",
        pressure=0.0,
        controls=[SwapAtoms(every=20, swaps=200, name="swaps")],
    )
```

## 在 GPU 上和多进程上 { #on-a-gpu-and-on-many-processes }

势函数在 GPU 上时，副本在两次交换之间逐个在那里运行，并共享势函数。副本本身占显存很少。在 RTX A2000 上测量，全部共用一个势函数：

| 每个副本的原子数 | EAM，每多一个副本 | NEP，每多一个副本 |
|---|---|---|
| 2048 | 4 MiB | 2.5 MiB |
| 10 976 | 20 MiB | 16 MiB |

小体系填不满 GPU，副本轮流运行，所以也不能一起填满：M 个副本耗时是一个的 M 倍。一个副本的一步，在同一 GPU 和 Core i5-12600K 的四个线程上：

| 每个副本的原子数 | EAM, GPU | EAM, 4 线程 | NEP, GPU | NEP, 4 线程 |
|---|---|---|---|---|
| 500 | 0.37 ms | 0.82 ms | 0.40 ms | 2.5 ms |
| 2048 | 0.38 ms | 1.8 ms | 0.46 ms | 8.0 ms |
| 10 976 | 0.55 ms | 7.4 ms | 0.87 ms | 39 ms |

因此对几百个原子和经验势，一个 CPU 节点（每个副本占几个核）同样好或更好。在 MPI 下每个进程取其份额的副本，有多个 GPU 时各用自己的：

```bash
MDAPY_NUM_THREADS=2 mpirun -np 10 python tempering.py
```

进程数至多等于温度数，最好是其约数。结果不依赖进程数到最后一位。每个进程持有相同记录；在所有进程上读 `systems`。

## 错误 { #errors }

对不递增的温度、不是相同原子的体系、由 `movable` 列固定而各副本不在同一位置的原子、`"npt"` 下有固定原子、彼此的差别无法由运行消除的盒子、进程多于温度、磁矩、`"nvt"` 和 `"npt"` 以外的系综，以及上述以外的控制项，抛出 `InvalidParameter`；能量或力不再有限时抛出 `CalculationFailed`；取消时抛出 `Cancelled`。这里没有 LAMMPS 引擎：`LAMMPS` 计算器把力交给 MDAPY 动力学。LAMMPS 自有 `temper`。

## 方法 { #the-method }

两个相邻温度 $T_1$ 和 $T_2$、势能 $U_1$ 和 $U_2$、体积 $V_1$ 和 $V_2$ 的副本以概率

$$
\min\left(1, \exp\left[\left(\frac{1}{k_\mathrm{B} T_1} - \frac{1}{k_\mathrm{B} T_2}\right)
\left(U_1 - U_2 + P (V_1 - V_2)\right)\right]\right),
$$

交换，即交换后与交换前两状态概率之比。交换的是温度这个数；原子留在原处，在各自的处理器或 GPU 上。

**速度**乘以温度比的平方根，动能于是从规则中消去。恒温器和恒压器也有动能：其速率保持不变、质量与温度成正比，对它们起同样作用 ([Mori and Okamoto 2010](../reference/references.md#mori2010))。`Indenter` 中的能量属于 $U$。

**哪些相邻对尝试。** 对 0–1、2–3、… 和 1–2、3–4、… 轮流。刚被接受的副本继续沿同一方向移动，比随机抽对更快穿越温度 ([Syed et al. 2022](../reference/references.md#syed2022))。

**与以下对比**：四个不移动副本的全部 24 种分配的精确概率；弹簧上原子的精确能量、涨落和接受率；恒压下理想气体的精确体积；不发生任何交换时，与 `MolecularDynamics` 的运行在舍入误差内一致；以及 LAMMPS 的 `temper`，108 个氩原子在 40、44、48.5 和 53.5 K 下 80 000 步：平均能量在 8.1 eV 中相差至多 2.9 meV（其统计误差的 1.6 倍），接受率这里为 0.41、0.40、0.43，那里为 0.41、0.44、0.39 ± 0.01。13 个 Lennard-Jones 原子的热容（四次 16 温度运行）峰位于 $k_\mathrm{B}T/\varepsilon$ = 0.2867 ± 0.0003，每原子 9.00 ± 0.05 $k_\mathrm{B}$；[Frantz (1995)](../reference/references.md#frantz1995) 用蒙特卡洛得到 0.2875 ± 0.0007 和 9.06 ± 0.01。峰以上的数值取决于约束原子的球：这里的球固定不动，该文中的球以质心为中心。

!!! quote "请引用"
    [Hukushima and Nemoto (1996)](../reference/references.md#hukushima1996)；恒压时还引用 [Mori and Okamoto (2010)](../reference/references.md#mori2010)。

<!-- translated from 40952939efb5 -->
