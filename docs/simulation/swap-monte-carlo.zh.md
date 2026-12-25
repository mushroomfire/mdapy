# 原子交换蒙特卡洛

<p class="runs-on" markdown>**运行环境** CPU 和 [GPU](gpu.md)，使用 [EAM](potentials/eam.md)、[NEP](potentials/nep.md) 或 [MIRAP](potentials/mirap.md) 势函数</p>

`mdapy.simulation.swap_monte_carlo(system, calculator, *, temperature, swaps,
pairs=None, mask=None, max_distance=None, record_every=None, seed=0, log=None,
progress=None, cancel=None)` 使合金中元素的排布在某温度下达到平衡：不同元素的原子交换位置，每次交换按能量变化接受或拒绝，即 [Metropolis et al. (1953)](../reference/references.md#metropolis1953) 的规则。组分恒定，每个位置保持原处。在晶体中扩散做同样的工作，但所需时间远超分子动力学；这里只有平衡排布有意义，达到平衡的过程不对应任何时间演化。

铜、金原子数之比为 3:1 的无序合金，700 K：

```python
import numpy as np
from mdapy.analysis import WarrenCowley
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM
from mdapy.simulation import swap_monte_carlo
from mdapy.visualization import plot

potential = EAM.zhou(["Cu", "Au"])
ordered = build_crystal("l1_2", 3.75, elements=["Cu", "Au"], repeat=(8, 8, 8))
random = random_alloy(ordered, {"Cu": 0.75, "Au": 0.25}, seed=1)

result = swap_monte_carlo(random, potential, temperature=700.0, swaps=200_000, seed=1)
result.system  # 结束时的原子
result.acceptance  # 0.18
result.records["energy"]  # 从 -7567.6 eV 降到约 -7607 eV，然后涨落
```

第二近邻壳层的 Warren–Cowley 参数在有序晶体中为 1（金的次近邻全是金），在无序合金中为 0。逐步加热有序晶体、冷却无序合金，可见有序在何处丧失：

```python
order = WarrenCowley(num_neighbors=(12, 6))


def sweep(system, temperatures):
    # 每个温度从前一个的排布开始
    second = []
    for k, temperature in enumerate(temperatures):
        system = swap_monte_carlo(
            system, potential, temperature=temperature, swaps=200_000, seed=k
        ).system
        second.append(order.compute(system)["Cu", "Au", 1])
    return second


warm = np.arange(250.0, 801.0, 50.0)
heated = sweep(ordered, warm)
cooled = sweep(random, warm[::-1])

with plot.style():
    fig, ax = plot.figure("single", 70)
    ax.plot(warm, heated, "o-", label="heated")
    ax.plot(warm[::-1], cooled, "s-", label="cooled")
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Warren–Cowley parameter, second shell")
    ax.legend()
    plot.save(fig, "images/swap-monte-carlo", formats=("png",))
```

![加热和冷却时 Cu3Au 的有序度](images/swap-monte-carlo.png)

*刚性晶格上 2048 个原子的 Cu<sub>3</sub>Au 的有序度，加热和冷却，每个温度 200 000 次交换。*

500 K 以上两条路径一致：即平衡。以下则不一致：冷却时有序畴在不同亚晶格上形成，仍被接受的交换很少，运行太短。从两侧出发是检查运行是否足够长的最简单方法。相变温度是该势函数在既不膨胀也不振动的晶格上的温度，不是对合金的预测。

!!! warning "抽取的交换与尝试的交换"
    `swaps` 是**抽取**的交换数。大体系中同时抽取许多，与同批中先前交换重叠的被丢弃而不计算其能量：约剩一半，本合金 6912 原子中为 0.62，131 072 原子中为 0.53；小体系（如本例）全部保留。`attempted` 给出计算了能量的交换数，这才是与其他程序尝试数比较的量。

## 近邻交换 { #swaps-of-neighbors }

给 `max_distance` 时只有比它近的原子交换位置。平衡相同；到达它的路径不同：原子不再跨盒子跳跃，因此组分局部守恒并以扩散方式移动，如层混合或析出物长大。1500 K 下固定位置上铜中的金层：

```python
crystal = build_crystal("fcc", 3.75, repeat=(6, 6, 24))
z = crystal["positions"][:, 2]
layer = np.where((z > 33.0) & (z < 56.0), "Au", "Cu")
layered = crystal.with_columns(element=list(layer))
near = {"temperature": 1500.0, "max_distance": 3.2, "seed": 1}  # Å

short = swap_monte_carlo(layered, potential, swaps=20_000, **near)
longer = swap_monte_carlo(layered, potential, swaps=100_000, **near)
far = swap_monte_carlo(layered, potential, temperature=1500.0, swaps=20_000, seed=1)
short.sweeps, longer.sweeps  # 0.88 和 4.4：每对近邻被尝试的次数


def gold(system):
    # 每个晶格常数厚薄层中的金比例
    slab = (z / 3.75 + 1e-6).astype(int)
    return np.bincount(slab, system["element"] == "Au") / np.bincount(slab)


with plot.style():
    fig, ax = plot.figure("single", 70)
    height = 3.75 * (np.arange(24) + 0.5)
    ax.plot(height, gold(layered), "k:", label="start")
    ax.plot(height, gold(short.system), "o-", label="neighbors, 20 000 swaps")
    ax.plot(height, gold(longer.system), "s-", label="neighbors, 100 000 swaps")
    ax.plot(height, gold(far.system), "^-", label="any distance, 20 000 swaps")
    ax.set_xlabel("z (Å)")
    ax.set_ylabel("Fraction of gold")
    ax.set_ylim(-0.05, 1.45)
    ax.legend()
    plot.save(fig, "images/swap-neighbors", formats=("png",))
```

![铜中金层通过近邻交换铺开](images/swap-neighbors.png)

*近邻交换时金从其层铺开，任意距离原子交换时金立刻遍布各处。*

- `max_distance` 应处于第一和第二近邻壳层之间，其距离取决于晶体；没有默认值。至多为势函数截断半径。
- 每对比 `max_distance` 近的位置抽到的机会相同，与其原子无关。因此元素对按它们作为近邻的频率尝试，而非均等。无可交换的对（两个同元素原子，或不在 `pairs` 中的对）会被抽到但不计入 `attempted`。在稀合金中几乎每次抽取都如此，1 % 某元素时 100 次中 98 次：只关心平衡时，让任意距离的原子交换。
- 按 `sweeps` 比较运行，而不是按抽取的交换数：前者是未被丢弃的抽取（无可交换者也计入）除以原子对总数。一个 sweep 不是以秒计的时间。真实合金主要靠空位扩散，要越过势垒，而交换并不考虑这些势垒。
- LAMMPS 的 `fix neighbor/swap` 先抽一个原子再抽它的一个近邻（带权重），对的选择方式不同，因此给出其他平均值。

## 分子动力学中的交换 { #swaps-in-molecular-dynamics }

`SwapAtoms` 是[分子动力学](running.md)运行的一个[控制项](controls.md)，每隔若干步做同样的交换。两次之间原子运动、在新近邻周围弛豫、振动，盒子膨胀：元素与位置一起达到平衡（[Sadigh et al. 2012](../reference/references.md#sadigh2012) 这样结合两者）。同一合金，600 K、零压，分别从无序和有序排布出发：

```python
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import SwapAtoms

ordered = build_crystal("l1_2", 3.85, elements=["Cu", "Au"], repeat=(6, 6, 6))
random = random_alloy(ordered, {"Cu": 0.75, "Au": 0.25}, seed=1)
swaps = SwapAtoms(every=10, swaps=200, seed=1, name="swaps")

for start in (random, ordered):
    with MolecularDynamics(start, potential, timestep=0.002) as md:
        md.velocities(600, seed=1)
        md.run(2000, ensemble="npt", temperature=600, pressure=0.0, controls=[swaps])
        order.compute(md.system)["Cu", "Au"]
        # 无序出发 -0.130 和 0.029，有序出发 -0.128 和 0.027
        md.thermo["swaps_accepted"]  # 每条记录处已接受的次数
```

不做交换时，4 ps 动力学使两者保持原样。这种运行的构型还能给出两种元素的[化学势差](../properties/chemical-potential.md)，进而得到合金的自由能。

`SwapAtoms(*, every, swaps, temperature=None, pairs=None, mask=None, max_distance=None,
seed=None, name=None)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `every` | int32 | | | 两次交换间的步数，交换在步末进行 |
| `swaps` | int64 | | | 每次抽取的交换数，向上取整到整批 |
| `temperature` | float64 或 (float64, float64) | `None` | K | 交换温度，或运行开始和结束时的值；默认取 `"nvt"` 或 `"npt"` 恒温器的温度（含其升降温）；`"nve"` 和 `"nph"` 需给出 |
| `pairs` | (str, str) 序列 | `None` | | 交换位置的元素对，同下 |
| `mask` | (N,) bool | `None` | | 原子可交换的位置；默认全部 |
| `max_distance` | float64 | `None` | Å | 只有在交换时刻比它近的原子交换位置：[近邻交换](#swaps-of-neighbors) |
| `seed` | int32 | `None` | | 抽取的种子，须为正；`None` 时不可预测；带种子的运行抽取[同一个序列](ensembles.md#seeds-over-several-runs) |
| `name` | str | `None` | | 给名称时 `thermo` 记录 `<name>_attempted` 和 `<name>_accepted`（int64，运行开始以来尝试和接受的交换数）以及 `<name>_energy`（float64，eV，它们加入的势能）；给 `max_distance` 时还有 `<name>_sweeps` (float64) |

- 两个原子带着质量和速度一起走，因此动能和动量不变，力重新计算：有交换的步多一次计算。
- 体系的一行是一个位置而非一个原子：其 `element`、`type` 和 `mass` 在帧间改变。按行跟踪原子的随时间分析（如各元素的扩散或速度关联）需要无交换运行的帧。
- `"nve"` 或 `"nph"` 下交换与原子交换热量：它们是恒温器，能量不再恒定。交换所维持的温度略低于其设定温度，误差随时间步长平方下降。在质量 64 和 16、900 K 的 32 原子测试中，3 fs 时为 16 K、2 fs 时 8 K、1 fs 时 2 K；0.5 fs 时在 0.3 K 统计误差内看不到。请用恒温器，或取常用时间步长的一半或更小；振动更快的轻原子和强键需要更小的步长。
- 交换温度与恒温器温度不同时没有平衡。
- 它们在 MDAPY 动力学中单进程运行；不在 LAMMPS 中（其自有 `fix atom/swap` 由 `md.command` 定义），也不与 `beads`、磁矩、`"nphug"`、`"msst"`、`Switch`、`ElectronicStopping` 或 `TwoTemperature` 并用。固定、移动或沿某方向不自由的原子必须在 `mask` 之外。

## 使用 NEP 势函数 { #with-a-nep-potential }

[`NEP`](potentials/nep.md) 可代替 EAM 势函数：

<!-- skip-test -->
```python
from mdapy.calculators import NEP

potential = NEP("nep.txt")  # 铬、钴、镍的
alloy = random_alloy(
    build_crystal("fcc", 3.55, repeat=(10, 10, 10)),
    {"Cr": 1 / 3, "Co": 1 / 3, "Ni": 1 / 3},
)
result = swap_monte_carlo(alloy, potential, temperature=700.0, swaps=200_000)
swaps = SwapAtoms(every=100, swaps=2000, temperature=700.0)
```

一次交换比 EAM 昂贵得多：55 296 个 CrCoNi 原子（截断半径 6 和 4 Å，80 个神经元）中，Xeon Gold 6230 单线程每秒尝试 1100 次、20 线程 17 000 次，而镍钴 EAM 势函数为 120 000 和 370 000。在那台机器上，计算一次全部原子的能量和力约相当于 2500 到 3000 次尝试，因此每次交换都算总能量会慢数千倍。

在分子动力学中，每轮交换除交换本身外，还要重新计算为每个原子保存的量并再算一次力：单线程约等于 N 个原子中 N/14 到 N/8 次尝试、20 线程 N/12（55 296 到 442 368 原子）。每轮至少尝试约 N/10 次交换，即 `swaps` 约 N/5，宁可少做几轮。

## 使用 MIRAP 势函数 { #with-a-mirap-potential }

没有消息层的 [`MIRAP`](potentials/mirap.md) 模型（mirap 的 S、M、L 之一）以同样方式给出：

<!-- skip-test -->
```python
from mdapy.calculators import MIRAP

potential = MIRAP("mirap-m-matpes-r2scan.txt.xz")
result = swap_monte_carlo(alloy, potential, temperature=700.0, swaps=20_000)
```

32 000 个 CrCoNi 原子中，Xeon Gold 6248 单线程每秒尝试：S 档 630 次，M 180 次，L 60 次；全部 40 核（此处最优数目）为 11 000、3900 和 1500。4000 个原子中能同时尝试的相距足够远的交换很少，20 线程上为 4800、1700 和 690，增加线程只对 L 有用，提速四分之一。计算一次全部原子的能量和力，在 32 000 原子中约相当于 500 到 700 次尝试，在 4000 原子中相当于 35 到 90 次。

带消息层的模型（如 XL 尺寸）被拒绝：通过它们一次交换会影响两倍远的原子。[磁性模型](potentials/mirap.md#magnetic-models)同样被拒绝。模型的[组分专家](potentials/mirap.md#the-model-of-a-system)按整个盒子混合，盒子组分在交换中保持不变。

## 在 GPU 上 { #on-the-gpu }

GPU 上的势函数（如 `EAM.zhou(["Cu", "Au"], device="cuda")` 或 `NEP("nep.txt", device="cuda")`）在那里做 `swap_monte_carlo` 和 `SwapAtoms` 的交换。它们总以双精度计算，即使势函数为混合精度（其动力学保持混合精度）：同一 `seed` 下交换与 CPU 相同（能量变化舍入除外），GPU 上的运行在宽度超过势函数截断半径两倍的盒子中可逐位复现。

EAM 从约一万原子起划算。NVIDIA V100 在 6912 原子中每秒尝试 12 万次交换，相当于最多 20 线程的 Xeon Gold 6248；55 296 原子中 80 万次，四倍；442 368 原子中 370 万次，六倍。分子动力学中每轮交换除交换本身外约耗时四到七步：应一次做很多交换，而非频繁做少量交换。

NEP 从约一千原子起划算。上述 CrCoNi 中 V100 在 6912 原子中每秒尝试 21 000 次，是最多 20 线程 Xeon Gold 6230 的四倍；55 296 原子中 120 000 次，七倍；442 368 原子中 290 000 次，十六倍。一轮除交换外耗时约 7 到 10 步，即 N 个原子中 N/40 到 N/13 次尝试：上面 `swaps` 约 N/5 在此同样合适。一百万原子在 `swap_monte_carlo` 中占 GPU 显存 3.9 GB，混合精度分子动力学带交换 9.4 GB、不带 6.6 GB。

MIRAP 也从约一千原子起划算。随机 CrCoNi 中，V100 对比 20 线程的 Xeon Gold 6248（每秒尝试的交换数）：

| 原子数 | S, GPU | S, CPU | M, GPU | M, CPU | L, GPU | L, CPU |
|---|---|---|---|---|---|---|
| 6912 | 8 700 | 5 800 | 4 400 | 2 100 | 2 600 | 820 |
| 55 296 | 54 000 | 9 600 | 26 000 | 3 100 | 12 000 | 990 |
| 442 368 | 120 000 | 8 300 | 41 000 | 2 300 | 17 000 | 570 |

一轮除交换外耗时约 4 到 7 步。一百万原子在 `swap_monte_carlo` 中占 GPU 显存：S 为 2.5 GB、M 为 4.6 GB、L 为 6.1 GB；混合精度分子动力学用 S 时占 8.9 GB，交换在此之上再占 2.0 GB。势函数的首次交换会重新读取模型，S 需 0.6 s、L 需 2.4 s。

## 参数 { #parameters }

`swap_monte_carlo` 的：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 原子，须有 `element` 列 |
| `calculator` | `EAM`、`NEP` 或 `MIRAP` | | | 势函数；`device="cuda"` 时[在 GPU 上](#on-the-gpu)做交换 |
| `temperature` | float64 | | K | 温度，须为正 |
| `swaps` | int64 | | | 抽取的交换数，向上取整到整批 |
| `pairs` | (str, str) 序列 | `None` | | 交换位置的元素对，如 `[("Cu", "Au")]`，无论原子数多少各对抽取机会相同；默认为可移动原子中每两种元素 |
| `mask` | (N,) bool | `None` | | 可移动的原子；默认全部 |
| `max_distance` | float64 | `None` | Å | 只有比它近的原子交换位置：[近邻交换](#swaps-of-neighbors) |
| `record_every` | int64 | `None` | | 每抽取这么多次交换记录一次能量，向上取整到整批；默认等于可移动原子数 |
| `seed` | int64 | 0 | | 抽取的种子：同一种子、同样的交换，与线程数无关 |
| `log` | str、路径或流 | `None` | | 把每条记录写入该文件（覆盖）或该流 |
| `progress` | callable | `None` | | 以 `progress(done, total)`（已抽取的交换数）调用 |
| `cancel` | `CancelToken` | `None` | | 停止运行，运行抛出 `Cancelled` |

## 结果 { #results }

一个 `SwapMonteCarloResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 最后一次交换后的原子，`info` 中带 `energy` |
| `records` | `polars.DataFrame` | 起始，然后每抽取 `record_every` 次一行：`drawn`、`attempted` 和 `accepted`（int64，至此的交换数）以及 `energy`（float64，eV）；给 `max_distance` 时还有 `sweeps` (float64) |
| `drawn` | int64 | 抽取的交换数 |
| `attempted` | int64 | 计算了能量变化的交换数 |
| `accepted` | int64 | 接受的交换数 |
| `acceptance` | float64 | `accepted` 除以 `attempted`，无尝试时为 NaN |
| `sweeps` | float64 或 `None` | 给 `max_distance` 时，每对近邻平均被尝试的次数 |

`system` 的一行是一个位置：其位置和其他列保持，而 `element` 以及体系原有时的 `type`、`mass` 和 `velocities` 是现在在那里的原子的。给定体系的力、能量和逐原子维里被丢弃。

只有能量不再漂移后，对 `records` 的平均才属于平衡：请略去之前的行。

## 错误 { #errors }

对超出范围的选项、EAM、NEP 和 MIRAP 以外的势函数、带消息层或磁性的 MIRAP 模型、平均原子 EAM、势函数的 `Overlay`、可移动原子中少于两种元素、含有某种在这些原子中不存在的元素的元素对、超过势函数截断半径的 `max_distance`，或没有两个原子比它近，抛出 `InvalidParameter`；体系没有元素时抛出 `MissingProperty`；能量不是有限数时抛出 `CalculationFailed`；取消时抛出 `Cancelled`。`SwapAtoms` 对超出范围的选项抛出 `InvalidParameter`，遇到不能与它并用的内容时，`run` 和 `iterate` 抛出该异常。

## 方法 { #the-method }

**一次交换。** 抽取一个元素对，再各抽一个原子。交换以概率 $\min(1, \exp(-\Delta E / k_\mathrm{B} T))$ 接受，否则撤销，从而以恒定组分下的 Boltzmann 概率到达各排布。[Kawasaki (1966)](../reference/references.md#kawasaki1966) 为研究动力学而在恒定磁化强度下交换晶格上的自旋；这里两原子可在任意距离，只关心平衡。只有两原子截断半径内的原子能量改变，因此一次尝试在任何大小体系中开销相同。

**同时多个交换。** 一批中每个交换占用其两个原子及截断半径内的全部近邻。占用了同批中此前交换已占用原子的交换被丢弃。其他交换的能量变化精确可加，因此每个可在任意线程上独立接受或拒绝。一次抽取的数目只取决于原子及其近邻的数目，无论从一批执行之前还是之后的构型出发，被丢弃的交换都相同：每批保持细致平衡，分布与逐个交换一致。

**NEP。** 原子能量取决于其元素及近邻元素，因此交换改变的原子能量与 EAM 相同：两个原子及其模型最大截断半径内的近邻。构成每个原子描述符的近邻求和及其神经元输入被保存：交换周围只重新计算与其两个原子相关的对，而非其近邻的全部对。

**MIRAP。** 对无消息层的模型同样成立。每个原子保存其矩及其归一化量、第一层神经元输入和能量。交换的两个原子重新计算，周围原子则按与这两个原子的对计算变化。在角度截断半径之外看到两者的原子保持其角向矩，只有少数描述符改变：仅就这些修正其神经元。网络耗时最多，因此线程分担每次交换的原子。

**近邻交换。** 比 `max_distance` 近的位置对一次列出，均等地抽取其中一个。每次抽取占用其原子及近邻，无可交换的也占：因此哪些交换被丢弃只取决于抽取和位置，不取决于元素，平衡成立。

**哪些保持固定。** 原子不在新近邻周围弛豫。因此尺寸差异很大的元素之间的交换比允许弛豫时更少发生，有序与偏析也有所不同。分子动力学中的 `SwapAtoms` 让它们弛豫；[`minimize`](minimize.md) 在运行结束时弛豫它们。

!!! quote "请引用"
    [Metropolis et al. (1953)](../reference/references.md#metropolis1953)；分子动力学中的交换还引用 [Sadigh et al. (2012)](../reference/references.md#sadigh2012)。

<!-- translated from 750c81e24642 -->
