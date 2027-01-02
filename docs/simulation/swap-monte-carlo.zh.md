# 蒙特卡洛交换原子

<p class="runs-on" markdown>**运行环境** CPU 和 [GPU](gpu.md)，使用 [EAM](potentials/eam.md)、[NEP](potentials/nep.md) 或 [MIRAP](potentials/mirap.md) 势函数</p>

合金中哪些元素彼此相邻，取决于温度。晶体里的原子通过扩散达到这种排布，需要的时间远远超出分子动力学（MD）的范围。`swap_monte_carlo` 改用蒙特卡洛（MC）交换来求它：两个不同元素的原子互换位置，再按 [Metropolis 等 (1953)](../reference/references.md#metropolis1953) 的规则，由能量的变化决定接受还是拒绝这次交换。

组分保持不变，原子的位置也不变，变的只是各个位置上的元素。只有达到平衡以后的排布才有意义，达到平衡的过程并不代表真实的时间演化。

下面的例子从铜金原子数之比为 3:1 的随机合金开始，让它在 700 K 达到平衡：

```python
import numpy as np
from mdapy.analysis import WarrenCowley
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM
from mdapy.simulation.monte_carlo import swap_monte_carlo
from mdapy.visualization import plot

potential = EAM.zhou(["Cu", "Au"])
ordered = build_crystal("l1_2", 3.75, elements=["Cu", "Au"], repeat=(8, 8, 8))
random = random_alloy(ordered, {"Cu": 0.75, "Au": 0.25}, seed=1)

result = swap_monte_carlo(random, potential, temperature=700.0, swaps=200_000, seed=1)
result.system  # 结束时的原子
result.acceptance  # 0.18
result.records["energy"]  # 从 -7567.6 eV 降到约 -7607 eV，然后涨落
```

合金有序吗？可以看第二近邻壳层的 Warren–Cowley 参数。在有序晶体中，金原子的第二近邻全是金，这个参数为 1；在随机合金中，它为 0。要知道有序在什么温度消失，可以把有序的晶体逐步加热，再用同样的方式冷却随机合金：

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

*刚性晶格上 2048 个原子的 Cu<sub>3</sub>Au，在加热和冷却时第二近邻壳层的 Warren–Cowley 参数，每个温度抽取 200 000 次交换。*

500 K 以上，两条曲线一致，说明合金在那里达到了平衡。500 K 以下，两条曲线不同。冷却时，有序畴在不同的子晶格上形成，能被接受的交换又很少，所以模拟的长度不够。从两端各做一次，是检查模拟是否够长的最简单的办法。

这里得到的转变温度，属于这个势函数，而且晶格既不膨胀也不振动。它不是对真实合金的预测。

!!! warning "抽取的交换与尝试的交换"
    `swaps` 是**抽取**的交换次数。体系很大时，MDAPY 一次抽取一批交换，其中与同批里更早的交换重叠的会被丢弃，不计算能量。留下的约有一半：这个合金有 6912 个原子时是 0.62，有 131 072 个原子时是 0.53。在这里这样的小体系中，抽取的交换全部留下。`attempted` 是计算过能量变化的交换次数，与其他程序的尝试次数比较时，请用这个数。

## 近邻交换 { #swaps-of-neighbors }

设了 `max_distance` 时，只有距离小于它的原子才交换位置。平衡态相同，达到平衡的过程却不同。原子不再跨过整个盒子，所以组分在局部守恒，只通过扩散改变，例如多层膜混合或析出相长大的时候。

下面的例子跟踪铜里的一层金，原子的位置固定，温度是 1500 K：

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
    # 每个薄层（厚一个晶格常数）中金的比例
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

![铜中的金层通过近邻交换铺开](images/swap-neighbors.png)

*沿 z 的金原子分数，包括开始时和三段模拟之后。近邻交换时，金从原来的层向外铺开；任意距离的原子都能交换时，金立刻遍布各处。*

- **怎样选 `max_distance`。** 把它设在第一和第二近邻壳层之间。这两个距离取决于晶体，所以没有默认值。它不能超过势函数的截断半径。
- **抽取什么。** 距离小于 `max_distance` 的每一对位置，不管上面是什么原子，被抽到的机会都相同。所以一对元素被尝试的机会，取决于它们有多少次互为近邻，而不是每对元素机会相等。如果这一对位置没有可交换的，也就是两个原子属于同一种元素，或者这两种元素不在 `pairs` 里，它就只算抽取，不计入 `attempted`。在稀合金中，抽取的几乎都是这样的位置对，某种元素占 1 % 时，100 次里有 98 次。如果只需要平衡态，请改为交换任意距离的原子。
- **比较不同的模拟。** 请按 `sweeps` 比较，不要按抽取的交换次数。`sweeps` 是没有被丢弃的抽取次数，包括没有可交换的那些，再除以位置对的数目。一个 sweep 并不对应若干秒的时间：真实合金主要靠空位扩散，要越过势垒，而这里的交换不考虑这些。想知道合金怎样随时间变化，请用[空位的动力学蒙特卡洛](vacancy-monte-carlo.md)。
- **与 LAMMPS 比较。** LAMMPS 的 `fix neighbor/swap` 先抽一个原子，再按权重抽它的一个近邻。这样选出的原子对不同，所以平均值也不同。

## 分子动力学中的交换 { #swaps-in-molecular-dynamics }

`SwapAtoms` 是一个[控制项](controls.md)，它在[分子动力学](running.md)中每隔一定步数做一轮同样的交换。两轮之间，原子在新的近邻中弛豫和振动，如果用了恒压器，盒子也会膨胀，所以元素的排布和原子的位置一起达到平衡。[Sadigh 等 (2012)](../reference/references.md#sadigh2012) 就是这样把 MC 和 MD 结合起来的。

下面让同一个合金在 600 K 和零压下运行，一次从随机排布开始，一次从有序排布开始：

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

如果没有交换，4 ps 的动力学之后，两种排布都与原来一样。由这种模拟的构型，还可以计算两种元素的[化学势差](../properties/chemical-potential.md)，进而得到合金的自由能。

`SwapAtoms(*, every, swaps, temperature=None, pairs=None, mask=None, max_distance=None, seed=None, name=None)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `every` | int32 | | | 两轮交换之间的步数，交换在一步结束时进行 |
| `swaps` | int64 | | | 每轮抽取的交换次数，向上取到整批 |
| `temperature` | float64 或 (float64, float64) | `None` | K | 交换用的温度，或者它在模拟开始和结束时的值。默认是 `"nvt"` 或 `"npt"` 的恒温器温度，升温或降温时也随之变化；`"nve"` 和 `"nph"` 必须设定它 |
| `pairs` | (str, str) 序列 | `None` | | 哪些元素对交换位置，与下文的相同 |
| `mask` | (N,) bool | `None` | | 哪些位置上的原子可以交换，默认全部 |
| `max_distance` | float64 | `None` | Å | 只有距离小于它的原子才交换位置，距离按进行交换时的位置计算，见[近邻交换](#swaps-of-neighbors) |
| `seed` | int32 | `None` | | 抽取用的随机数种子，必须为正；`None` 表示每次不同。几段模拟用同一个种子时，会延续[同一个随机数序列](ensembles.md#seeds-over-several-runs) |
| `name` | str | `None` | | 设了名称时，`thermo` 记录 `<name>_attempted` 和 `<name>_accepted`（int64，这段模拟开始以来尝试和接受的交换次数），以及 `<name>_energy`（float64，eV，这些交换增加的势能）；设了 `max_distance` 时还有 `<name>_sweeps`（float64） |

- **一轮交换的开销。** 两个原子交换时带着各自的质量和速度，所以动能和动量不变。之后要重新计算力，所以有交换的步要多算一次。
- **一行是一个位置，不是一个原子。** 体系中一行的 `element`、`type` 和 `mass` 会在各帧之间改变。如果一种分析要按行跟踪原子随时间的变化，例如每种元素的扩散或速度自关联，请使用没有交换的模拟的帧。
- **交换用的温度。** 如果它与恒温器的温度不同，体系就不会达到平衡。
- **没有恒温器时。** 使用 `"nve"` 或 `"nph"` 时，交换与原子之间有热量流动，相当于一个恒温器，能量不再守恒。这时原子的温度会稳定在比交换用的温度略低的地方，误差与时间步长的平方成正比。用 32 个质量为 64 和 16 的原子在 900 K 测试，时间步长为 3 fs 时误差是 16 K，2 fs 时是 8 K，1 fs 时是 2 K；0.5 fs 时，在 0.3 K 的统计误差内看不到偏差。请使用恒温器，或者把时间步长减到平常的一半以下。原子越轻、键越硬，振动越快，时间步长就要越短。
- **不能与什么一起使用。** `SwapAtoms` 需要 MDAPY 在单个进程中做动力学。它不能与 `beads`、磁矩、`"nphug"`、`"msst"`、`Switch`、`ElectronicStopping`、`TwoTemperature` 或 [`thermal_conductivity`](../properties/thermal-conductivity.md) 的热场一起使用。与 [`Deposit`](deposition.md) 一起使用时，必须设 `max_distance`。固定的、被移动的，以及在某个方向上不能自由运动的原子，必须在 `mask` 之外。在 LAMMPS 中，可以用 `md.command` 定义它自己的 `fix atom/swap`。

## 使用 NEP 势函数 { #with-a-nep-potential }

要使用 [`NEP`](potentials/nep.md)，把它传到 EAM 势函数的位置就行：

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

用 NEP 时，一次交换的开销比 EAM 大得多。对 55 296 个原子的 CrCoNi（截断半径 6 和 4 Å，80 个神经元），Xeon Gold 6230 用一个线程每秒尝试 1100 次交换，用 20 个线程每秒 17 000 次。换成镍钴的 EAM 势函数，则分别是 120 000 次和 370 000 次。算一次全部原子的能量和力，所用的时间相当于约 2500 到 3000 次尝试。如果每次交换都计算总能量，就会慢几千倍。

在分子动力学中，一轮交换除了交换本身，还有固定的开销：MDAPY 要准备为每个原子保存的数值，还要再算一次力。原子数为 N 时，这部分时间用一个线程相当于 N/14 到 N/8 次尝试，用 20 个线程相当于 N/12 次，从 55 296 到 442 368 个原子都是如此。所以每轮至少要尝试约 N/10 次交换，也就是把 `swaps` 设为 N/5 左右，同时减少交换的轮数。

## 使用 MIRAP 势函数 { #with-a-mirap-potential }

没有消息层的 [`MIRAP`](potentials/mirap.md) 模型用法相同。在 mirap 的各种尺寸中，S、M 和 L 就是这样的模型：

<!-- skip-test -->
```python
from mdapy.calculators import MIRAP

potential = MIRAP("mirap-m-matpes-r2scan.txt.xz")
result = swap_monte_carlo(alloy, potential, temperature=700.0, swaps=20_000)
```

对 32 000 个原子的 CrCoNi，Xeon Gold 6248 用一个线程时，每秒尝试的交换次数在尺寸 S 下是 630，M 是 180，L 是 60。用全部 40 个核时，分别是 11 000、3900 和 1500，这是该体系最快的情况。只有 4000 个原子时，相距足够远、能同时尝试的交换很少，用 20 个线程时是 4800、1700 和 690，再增加线程只对 L 有用，能快四分之一。算一次全部原子的能量和力，所用的时间在 32 000 个原子时相当于约 500 到 700 次尝试，在 4000 个原子时相当于 35 到 90 次。

有消息层的模型，例如尺寸 XL，不能使用，因为通过这些层，一次交换会影响到两倍远的原子。[磁性模型](potentials/mirap.md#magnetic-models)也不能使用。如果模型有[成分专家](potentials/mirap.md#the-model-of-a-system)，它们按整个盒子的成分混合，而交换不改变这个成分。

## 在 GPU 上 { #on-the-gpu }

势函数在 GPU 上时，例如 `EAM.zhou(["Cu", "Au"], device="cuda")` 或 `NEP("nep.txt", device="cuda")`，`swap_monte_carlo` 和 `SwapAtoms` 都在 GPU 上做交换。对 EAM 和 NEP，交换总是用双精度计算；如果势函数使用混合精度，也只有动力学部分以混合精度运行。对 MIRAP，交换使用势函数自己的精度：在 GPU 上默认是混合精度，传入 `precision="double"` 则是双精度。

混合精度下，MIRAP 的读出和拟合网络用单精度计算，而交换所改变的各个累加量以双精度保存。在 1024 个原子的 VTa 中，一次交换的能量变化与双精度相差约 1e-5 eV。误差不随交换次数增长：平均每个原子接受 50 次交换后，全部原子的总能量误差仍在 2e-5 eV 以内。

`seed` 相同时，GPU 上的交换与 CPU 上的相同，只有能量变化的舍入误差起作用时例外。如果盒子的宽度超过势函数截断半径的两倍，在 GPU 上重复同一段模拟，结果逐位相同。

**EAM。** 原子数达到一万左右时，用 GPU 才划算。NVIDIA V100 在 6912 个原子中每秒尝试 12 万次交换，与最多用 20 个线程的 Xeon Gold 6248 相当。在 55 296 个原子中是 80 万次，是 Xeon 的四倍；在 442 368 个原子中是 370 万次，是六倍。在分子动力学中，一轮交换除交换本身外，还需要大约四到七步的时间。所以应当一次做很多交换，而不是频繁地做少量交换。

**NEP。** 原子数达到几千时，用 GPU 就划算。对上面的 CrCoNi，V100 在 6912 个原子中每秒尝试 21 000 次交换，是最多用 20 个线程的 Xeon Gold 6230 的四倍。在 55 296 个原子中是 120 000 次，是七倍；在 442 368 个原子中是 290 000 次，是十六倍。一轮交换除交换本身外，还需要 7 到 10 步的时间，原子数为 N 时相当于 N/40 到 N/13 次尝试，所以这里把 `swaps` 设为 N/5 左右也合适。对一百万个原子，`swap_monte_carlo` 需要 3.9 GB 显存。使用混合精度的分子动力学，有交换时需要 9.4 GB，没有交换时需要 6.6 GB。

**MIRAP。** 同样是原子数达到几千时，用 GPU 就划算。下表比较 V100 和用 20 个线程的 Xeon Gold 6248，数字是在随机的 CrCoNi 中每秒尝试的交换次数：

| 原子数 | 尺寸 | GPU，混合精度 | GPU，双精度 | CPU |
|---|---|---|---|---|
| 6912 | S | 10 000 | 9 300 | 5 800 |
| | M | 5 700 | 4 800 | 2 100 |
| | L | 3 400 | 2 800 | 820 |
| 55 296 | S | 58 000 | 55 000 | 9 600 |
| | M | 34 000 | 28 000 | 3 100 |
| | L | 20 000 | 12 000 | 990 |
| 442 368 | S | 150 000 | 115 000 | 8 300 |
| | M | 56 000 | 39 000 | 2 300 |
| | L | 27 000 | 16 000 | 570 |

多数消费级和工作站 GPU 的双精度很慢，因此提速更明显。在 8192 个原子的 VTa 中，RTX A2000 用 S 时，混合精度每秒尝试 12 500 次交换，双精度 4200 次；用 L 时分别是 5900 次和 690 次。

一轮交换除交换本身外，还需要 4 到 7 步的时间。对一百万个原子，`swap_monte_carlo` 用双精度时，S 需要 2.5 GB 显存，M 需要 4.6 GB，L 需要 6.1 GB。使用混合精度的分子动力学，用 S 时需要 8.9 GB，交换再增加 2.0 GB。势函数第一次做交换时，MDAPY 会重新读取模型，S 需要 0.6 s，L 需要 2.4 s。

## 参数 { #parameters }

`swap_monte_carlo(system, calculator, *, temperature, swaps, pairs=None, mask=None, max_distance=None, record_every=None, seed=0, log=None, progress=None, cancel=None)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 原子，必须有 `element` 列 |
| `calculator` | `EAM`、`NEP` 或 `MIRAP` | | | 势函数；设了 `device="cuda"` 时，[在 GPU 上](#on-the-gpu)做交换 |
| `temperature` | float64 | | K | 温度，必须为正 |
| `swaps` | int64 | | | 抽取的交换次数，向上取到整批 |
| `pairs` | (str, str) 序列 | `None` | | 哪些元素对交换位置，例如 `[("Cu", "Au")]`。无论各有多少原子，每对元素被抽到的机会都相同。默认是可移动原子中任意两种元素组成的所有元素对 |
| `mask` | (N,) bool | `None` | | 哪些原子可以移动，默认全部 |
| `max_distance` | float64 | `None` | Å | 只有距离小于它的原子才交换位置，见[近邻交换](#swaps-of-neighbors) |
| `record_every` | int64 | `None` | | 每抽取多少次交换记录一次能量，向上取到整批；默认是可移动的原子数 |
| `seed` | int64 | 0 | | 抽取用的随机数种子，不能为负。种子相同时，无论用多少线程，交换都相同 |
| `log` | str、路径或流 | `None` | | 每条记录写入这个文件或流，已有的文件会被覆盖 |
| `progress` | callable | `None` | | 调用方式是 `progress(done, total)`，两个参数都是抽取的交换次数 |
| `cancel` | `CancelToken` | `None` | | 用来取消计算，取消后抛出 `Cancelled` |

## 结果 { #results }

`swap_monte_carlo` 返回一个 `SwapMonteCarloResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 最后一次交换后的原子，`info` 中有 `energy` |
| `records` | `polars.DataFrame` | 第一行是开始时的状态，之后每抽取 `record_every` 次交换一行：`drawn`、`attempted` 和 `accepted`（int64，到这时为止的交换次数），以及 `energy`（float64，eV）；设了 `max_distance` 时还有 `sweeps`（float64） |
| `drawn` | int64 | 抽取的交换次数 |
| `attempted` | int64 | 计算过能量变化的交换次数 |
| `accepted` | int64 | 接受的交换次数 |
| `acceptance` | float64 | `accepted` 除以 `attempted`，没有尝试时为 NaN |
| `sweeps` | float64 或 `None` | 设了 `max_distance` 时，每对近邻平均被尝试的次数 |

`system` 的一行是一个位置。这个位置的坐标和其他列保持不变，而 `element`，以及体系中有的 `type`、`mass` 和 `velocities`，属于现在位于那里的原子。原体系中每个原子的力、能量和维里会被去掉。

只有能量不再漂移时，对 `records` 取的平均才代表平衡态，请去掉在此之前的行。

## 错误 { #errors }

`swap_monte_carlo` 在下面几种情况会抛出 `InvalidParameter`：

- 参数超出允许的范围；
- 势函数不是 EAM、NEP 或 MIRAP，例如是 `Overlay`；
- EAM 是平均原子势，或者 MIRAP 模型有消息层或是磁性模型；
- 可移动的原子中不到两种元素，或者没有 `pairs` 中某种元素的原子；
- `max_distance` 大于势函数的截断半径，或者没有两个可移动的原子距离小于它。

体系没有元素时，它抛出 `MissingProperty`；能量不是有限的数时，抛出 `CalculationFailed`；计算被取消时，抛出 `Cancelled`。

参数超出允许的范围时，`SwapAtoms` 会抛出 `InvalidParameter`。使用上面那些势函数，或者 [`SwapAtoms` 不能一起使用的功能](#swaps-in-molecular-dynamics)时，`run` 和 `iterate` 会抛出该异常。

## 方法 { #the-method }

**一次交换。** MDAPY 先抽一对元素，再从每种元素中抽一个原子，以概率 $\min(1, \exp(-\Delta E / k_\mathrm{B} T))$ 接受这次交换，否则撤销它。时间足够长时，每种排布出现的概率就是组分恒定时的 Boltzmann 概率。[Kawasaki (1966)](../reference/references.md#kawasaki1966) 在磁化强度恒定的条件下交换晶格上的自旋，用来研究它的动力学。这里的两个原子可以相距任意远，也只关心平衡态。只有在这两个原子截断半径以内的原子，能量才会改变，所以无论体系多大，一次尝试的开销都相同。

**同时做很多交换。** 一批中的每次交换，都占用它的两个原子和它们截断半径内的全部近邻。如果一次交换要占用的原子已经被更早的交换占用，它就被丢弃。余下的交换，能量变化可以精确相加，所以每一次都可以在任意线程上单独决定接受还是拒绝。一次抽取多少交换，只取决于原子数和它们的近邻数。从一批交换之后的状态出发，被丢弃的交换与从之前的状态出发时相同。因此每一批都满足细致平衡，得到的分布与逐个交换时一样。

**使用 NEP 时。** 一个原子的能量取决于它自己的元素和近邻的元素。所以一次交换会改变能量的原子与 EAM 相同，即两个原子和它们在模型最大截断半径内的近邻。MDAPY 为每个原子保存组成描述符的近邻求和，以及神经元的输入。交换时，在周围只计算包含这两个原子之一的原子对，不用计算近邻的所有原子对。

**使用 MIRAP 时。** 对没有消息层的模型，上面的做法同样成立。MDAPY 为每个原子保存矩和它们的归一化因子、第一层神经元的输入，以及能量。交换的两个原子重新计算；对周围的原子，只计算它们与这两个原子组成的原子对带来的变化。如果一个原子到这两个原子的距离都超过角向截断半径，它的角向矩就不变，描述符只改变少数几个，所以只针对这几个修正神经元。神经网络占用大部分时间，因此由各线程分担每次交换涉及的原子。

**近邻交换。** MDAPY 先把距离小于 `max_distance` 的位置对全部列出，再以相等的概率从中抽取。每次抽取都占用它的原子和近邻，没有可交换的也一样。这样，哪些交换被丢弃只取决于抽取的结果和位置，与元素无关，所以满足细致平衡。

**什么保持不变。** 在 `swap_monte_carlo` 中，原子不会在新的近邻中弛豫。因此尺寸相差很大的元素，交换的次数比能弛豫时少，有序和偏析也会不同。`SwapAtoms` 让原子在两轮交换之间弛豫，[`minimize`](minimize.md) 则可以在模拟结束后让它们弛豫。

!!! quote "请引用"
    [Metropolis 等 (1953)](../reference/references.md#metropolis1953)；在分子动力学中做交换时，还有 [Sadigh 等 (2012)](../reference/references.md#sadigh2012)。

<!-- translated from 20de34221d71 -->
