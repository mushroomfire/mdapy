# 副本交换（并行回火）

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md)（势函数在 GPU 上时） · 任意计算器 · [多个进程](processes.md)，每个进程负责一部分副本</p>

团簇、小块合金或缺陷可能有好几个状态，中间隔着很高的势垒。温度低时，分子动力学会一直停在出发时的状态，得到的平均值也只描述这一个状态。

`ParallelTempering` 的办法是同时模拟体系的多个拷贝，称为*副本*，每个副本有自己的温度。每隔一段时间，温度相邻的两个副本会尝试交换温度。交换是否接受，由一个规则决定，它使每个温度都保持平衡（[Hukushima and Nemoto 1996](../reference/references.md#hukushima1996)）。这样，副本在温度高时越过势垒，再把找到的状态带到低温。这种方法也叫 replica exchange，[Earl and Deem (2005)](../reference/references.md#earl2005) 写过综述。

!!! warning "什么时候不适用"
    - **大体系。** 体系越大，温度就要排得越密。副本数与原子数的平方根成正比，从最低温度走到最高温度的路程也是如此。这种方法适合几十到几千个原子。
    - **块体玻璃。** 收益不大（[Berthier and Reichman 2023](../reference/references.md#berthier2023)）。副本只有在最高温度才会忘掉自己的结构，它带下来的结构，并不比从最高温度直接淬火得到的更好。要让玻璃或合金中元素的排布更接近平衡，请在缓慢冷却的同时用 [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics) 交换原子。
    - **机器学习势的训练结构。** 每个温度的抽样方式都与普通的分子动力学相同，所以在同样的温度和压强下做普通模拟，得到的是同一类结构，开销还更低。见[生成结构](../mlip/generation.md)。

## 熔化的团簇 { #a-cluster-that-melts }

十三个氩原子组成一个二十面体。在一段温度范围内，这个团簇会反复熔化和凝固。正式模拟之前，先用六段短的模拟测出几个温度下的平均能量。`temperature_ladder` 根据这些能量选出一组温度，使每一对相邻温度的交换都同样频繁：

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

这个体系很小，多用几个温度增加的开销很少，还能使曲线更平滑，所以长的模拟用了十个温度。每个温度下的热容由能量的涨落得到：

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

*Ar<sub>13</sub> 的热容，由一次使用十个温度的模拟得到。35 K 附近的峰对应团簇的熔化。*

**熔化。** 峰宽几开尔文。在这个范围内，团簇有时是二十面体，有时是液滴。最后一个温度处的上升，是因为有原子离开了液滴，它与球的半径有关。

**模拟的质量。** 每个副本从最低温度走到最高温度再回来 17 到 29 次，54 到 76 % 的交换被接受。换一个种子再做一次，热容最多相差 0.3 $k_\mathrm{B}$。

**开销。** 这次模拟一共做了一千万步，在 Apple M5 的一个核上每步 0.29 ms，与 `MolecularDynamics` 的一步同样快。

## 怎样看结果 { #reading-the-results }

- **`thermo` 中每个温度一行**，每 `thermo` 步记录一次。`target` 是恒温器保持的温度，`replica` 是当时在这个温度的副本。`target` 相同的所有行，都是这个温度下平衡态的样本，使用 `"npt"` 时也一样。
- **不要计算与时间有关的性质。** 一个温度下的原子轮流来自不同的副本。可以对它们取平均，但它们不构成一条轨迹，所以不能用来计算扩散、速度关联和粘度。
- **检查模拟是否够长。** 每个副本都应当从最低温度到最高温度往返好几次，`round_trips` 就是往返的次数。只看这一点还不够，因为副本可能很快地走过各个温度，在最高温度却没有改变状态。所以请做两次，一次从有序的状态开始，一次从熔化或随机的状态开始，看平均值是否一致。`system` 可以为每个温度指定一个起始状态。
- **看 `exchanges` 中每一对温度的接受率。** 如果某一对的接受率接近 0，所有温度就分成了两组，互不相通，这时要在两者之间加一个温度。如果远高于 0.4，说明温度排得太密，没有必要。能量服从正态分布时，约 0.2 的接受率使副本移动得最快（[Earl and Deem 2005](../reference/references.md#earl2005)）。取得高一些，可以为能量不服从正态分布的情况留出余量。

## 选择温度 { #choosing-the-temperatures }

最低温度就取你关心的温度。最高温度要足够高，让体系只用模拟的一小部分时间就能忘掉原来的状态。要确定中间的温度，先做几段短的模拟，再把它们的平均能量传给 `temperature_ladder(temperatures, enthalpies, *, lowest, highest, acceptance=0.4)`。它返回个数最少的一组温度，使相邻温度交换的概率不低于 `acceptance`，并且每一对都相同：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `temperatures` | (K,) float64 | | K | 短模拟的温度，至少两个，递增 |
| `enthalpies` | (K,) float64 | | eV | 每个温度下整个体系的平均势能。恒压时要加上压强乘以平均体积。不要计入动能，它对交换没有影响。这些值必须递增 |
| `lowest`、`highest` | float64 | | K | 结果中的第一个和最后一个温度，必须在短模拟的温度范围内 |
| `acceptance` | float64 | 0.4 | | 交换的最低概率，在 0 和 1 之间 |

结果是一个 (M,) float64 数组，单位 K。这个函数假定能量服从正态分布，涨落由平均能量的斜率得到。两个温度之间的平均接受率就是 $\operatorname{erfc}(\sqrt{m}/2)$，其中 $m = (1/k_\mathrm{B}T_1 - 1/k_\mathrm{B}T_2)(H_2 - H_1)$，$H$ 是焓。

低于玻璃化转变温度时，能量没有达到平衡；在一级相变处，能量有两个峰。这两种情况下，上面的假定不成立，实际的接受率会不同，所以请先做一段短的模拟，再检查 `exchanges`。

## 参数 { #parameters }

`ParallelTempering(system, potential, temperatures, *, timestep=0.001, seed=None, log=None, comm=None)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System`，或每个温度一个 | | | 所有副本的起始原子；也可以为每个温度各指定一个体系，最低温度的在最前。所有体系的原子必须相同 |
| `potential` | `Calculator` | | | 势函数，所有副本共用 |
| `temperatures` | (M,) float64 | | K | 至少两个温度，递增 |
| `timestep` | float64 | 0.001 | ps | 每个副本的时间步长，要按最高温度来选 |
| `seed` | int64 | `None` | | 速度、随机力和交换的种子，必须为正。`None` 表示随机的种子 |
| `log` | str、路径或流 | `None` | | 日志写入的文件或流，已有的文件会被覆盖。内容是表头，每 `thermo` 步每个温度一行，以及每段模拟的交换情况 |
| `comm` | mpi4py 通信器 | `None` | | 分担副本的进程，默认是 MPI 启动的所有进程 |

`run(steps, *, ...)` 运行所有副本。`iterate(steps, *, save_every, ...)` 还会每隔 `save_every` 步返回一次原子，形式是元组，每个温度一个 `System`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `steps` | int32 | | | 每个副本的步数 |
| `exchange_every` | int32 | 100 | | 两次交换之间的步数。0–1、2–3、… 这些对与 1–2、3–4、… 这些对轮流尝试。只有两个温度时，只有一对，每次都尝试 |
| `ensemble` | str | `"nvt"` | | `"nvt"`，这时所有副本的盒子必须相同，或 `"npt"` |
| `pressure` | float64 | `None` | GPa | 使用 `"npt"` 时的压强，所有副本相同 |
| `barostat` | str | `"iso"` | | 盒子怎样变化，见[系综](ensembles.md)。各副本的盒子只能在恒压器会改变的方面有所不同 |
| `thermostat` | str | `"langevin"` | | `"langevin"` 或 `"nose-hoover"`。所有原子都自由时，`"langevin"` 的随机力总和为零 |
| `thermostat_damping` | float64 | `None` | ps | 恒温器的阻尼时间，`None` 表示 100 个时间步 |
| `barostat_damping` | float64 | `None` | ps | 恒压器的阻尼时间，`None` 表示 1000 个时间步 |
| `thermo` | int32 | 100 | | 每隔多少步记录一次所有副本 |
| `controls` | 序列 | `None` | | 没有设温度的 `SwapAtoms`，以及不移动的 `Indenter` |
| `progress`、`cancel` | | `None` | | 与 [`MolecularDynamics.run`](running.md) 相同 |
| `restart`、`restart_every` | str 或路径、int32 | `None`、1000 | | 每 `restart_every` 步以及结束时，写一个包含所有副本的[续算文件](restart.md) |

这个对象有下面这些属性：

| 名称 | 类型 | 含义 |
|---|---|---|
| `thermo` | `polars.DataFrame` | 分子动力学的[记录](records.md)，每个温度一行，另有 `target`（float64，K）和 `replica`（int64）两列 |
| `exchanges` | `polars.DataFrame` | 每对相邻温度一行：`lower`、`upper`（float64，K）、`attempted`、`accepted`（int64）和 `acceptance`（float64） |
| `round_trips` | (M,) int64 | 每个副本从最低温度到最高温度往返的次数 |
| `systems` | `System` 元组 | 每个温度下当前的原子，最低温度的在最前，`info` 中有 `temperature` 和 `replica` |
| `temperatures` | (M,) float64 | 各个温度，单位 K |
| `step` | int32 | 到目前为止运行的步数 |

`save(path)`、`ParallelTempering.load(path, potential)` 和 `resume()` 的用法与[分子动力学](restart.md)相同，续算时可以换用不同的进程数。续算会重新建立近邻列表，所以结果与没有中断的模拟只差舍入误差，但不是逐位相同。

## 同时交换原子 { #with-swaps-of-atoms }

在 `controls` 中加上 [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics)，每个副本里不同元素的原子就会交换位置，所用的温度是副本当时的温度。低温下几乎不会接受的交换，可以在高温下完成，新的排布再传到低温。`thermo` 中交换的计数属于温度，不属于副本：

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

## 使用 GPU 和多个进程 { #on-a-gpu-and-on-many-processes }

**显存。** 所有副本共用一个势函数，每个副本自己只占很少的显存。在 RTX A2000 上，每多一个副本，显存增加：

| 每个副本的原子数 | EAM，每多一个副本 | NEP，每多一个副本 |
|---|---|---|
| 2048 | 4 MiB | 2.5 MiB |
| 10 976 | 20 MiB | 16 MiB |

**速度。** 副本在 GPU 上一个接一个地运行，所以 M 个副本的时间是一个的 M 倍。小体系不能充分利用 GPU，增加副本也不能改变这一点。下表是一个副本一步的时间，分别在同一块 GPU 上和 Core i5-12600K 的四个线程上测得：

| 每个副本的原子数 | EAM, GPU | EAM, 4 线程 | NEP, GPU | NEP, 4 线程 |
|---|---|---|---|---|
| 500 | 0.37 ms | 0.82 ms | 0.40 ms | 2.5 ms |
| 2048 | 0.38 ms | 1.8 ms | 0.46 ms | 8.0 ms |
| 10 976 | 0.55 ms | 7.4 ms | 0.87 ms | 39 ms |

在 CPU 节点上，副本可以同时运行，每个用几个核。对几百个原子和经验势来说，这与一块 GPU 同样快，甚至更快。用 MPI 启动脚本，每个进程就计算一部分副本。有多块 GPU 时，每个进程使用自己的一块：

```bash
MDAPY_NUM_THREADS=2 mpirun -np 10 python tempering.py
```

进程数最多等于温度的个数。进程数能整除温度个数时，副本分配得均匀。无论用多少个进程，结果都逐位相同，每个进程的记录也都相同。`systems` 会从所有进程收集原子，所以要在每个进程上都读取它。

## 错误 { #errors }

`ParallelTempering` 在下面几种情况会抛出 `InvalidParameter`：

- `temperatures` 不是递增的，或者少于两个；
- 各体系的原子不同，或者由 `movable` 列固定的原子在各副本中的位置不同；
- 进程比温度多；
- 势函数带有磁矩。

`run` 和 `iterate` 在下面几种情况会抛出该异常：

- 系综不是 `"nvt"` 或 `"npt"`，或者使用 `"npt"` 时有固定的原子；
- 使用 `"nvt"` 时设了压强，或者 `pressure` 不是单个数；
- `thermostat_damping` 是无穷大；
- 各副本的盒子，在恒压器不会改变的方面也有不同；
- `controls` 中有其他控制项。只能用没有设温度的 `SwapAtoms` 和不移动的 `Indenter`。

能量或力不再是有限的数时，它们抛出 `CalculationFailed`；模拟被取消时，抛出 `Cancelled`。

使用 `LAMMPS` 计算器时，力由 LAMMPS 计算，动力学由 MDAPY 完成。要在 LAMMPS 自身中做副本交换，请用它的 `temper` 命令。

## 方法 { #the-method }

两个相邻的副本，温度是 $T_1$ 和 $T_2$，势能是 $U_1$ 和 $U_2$，体积是 $V_1$ 和 $V_2$，它们交换的概率是

$$
\min\left(1, \exp\left[\left(\frac{1}{k_\mathrm{B} T_1} - \frac{1}{k_\mathrm{B} T_2}\right)
\left(U_1 - U_2 + P (V_1 - V_2)\right)\right]\right).
$$

其中的整个指数项 exp[…]，等于交换后两个状态的概率除以交换前的概率。原子在 `Indenter` 中的能量也属于 $U$。交换的只有温度，它只是一个数，原子仍留在各自的 CPU 或 GPU 上。

**速度。** 交换时，速度乘以温度之比的平方根，所以动能在规则中消去。恒温器和恒压器也有动能。它们的速率保持不变，质量随温度按比例缩放，这样这些动能也消去（[Mori and Okamoto 2010](../reference/references.md#mori2010)）。

**各对的顺序。** 0–1、2–3、… 与 1–2、3–4、… 轮流尝试。交换被接受的副本会继续朝同一方向走，所以走过各个温度比随机选对时更快（[Syed et al. 2022](../reference/references.md#syed2022)）。

### 检验 { #how-it-was-checked }

- **精确结果。** 四个不动的副本分配到各温度，共有 24 种方式，得到的概率与精确值一致。弹簧上的原子与精确的能量、能量涨落和接受率一致。恒压下的理想气体与精确的体积一致。
- **`MolecularDynamics`。** 没有发生交换时，两者的结果相同，只差舍入误差。
- **LAMMPS 的 `temper`。** 108 个氩原子在 40、44、48.5 和 53.5 K 下运行 80 000 步。平均能量的大小约为 8.1 eV，两者最多相差 2.9 meV，是统计误差的 1.6 倍。接受率在 MDAPY 中是 0.41、0.40 和 0.43，在 LAMMPS 中是 0.41、0.44 和 0.39 ± 0.01。
- **文献值。** 13 个 Lennard-Jones 原子用 16 个温度模拟四次，热容的峰在 $k_\mathrm{B}T/\varepsilon$ = 0.2867 ± 0.0003，高度是每原子 9.00 ± 0.05 $k_\mathrm{B}$。[Frantz (1995)](../reference/references.md#frantz1995) 用蒙特卡洛得到 0.2875 ± 0.0007 和 9.06 ± 0.01。在峰以上，结果与约束原子的球有关：这里的球固定在空间中，而在他的工作中，球心在团簇的质心上。

!!! quote "请引用"
    [Hukushima and Nemoto (1996)](../reference/references.md#hukushima1996)；恒压时，还有 [Mori and Okamoto (2010)](../reference/references.md#mori2010)。

<!-- translated from 6a829a519ee1 -->
