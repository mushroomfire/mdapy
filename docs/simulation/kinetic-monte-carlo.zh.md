# 动力学蒙特卡洛

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md)（势函数在 GPU 上时） · 任意计算器</p>

分子动力学能达到纳秒量级。空位跳跃这类热激活事件，在这段时间里往往很少发生，因为两次事件之间，原子要振动很多次。动力学蒙特卡洛跳过了等待的过程：它从一个状态走到下一个状态，每次发生一个事件，时间则按体系在每个状态停留多久往前推进。室温下，势垒为半个电子伏特时，一步大约相当于十微秒。

MDAPY 用两个函数来做这件事：

- `find_events` 寻找离开一个状态的事件，不需要事先知道有哪些事件。它随机选一个中心，推动附近的原子，再从那里开始[二聚体](dimer.md)搜索。然后从鞍点的两侧分别做能量最小化，看这个鞍点是否把原来的状态和一个新状态连接起来。这个新状态称为产物。
- `kinetic_monte_carlo` 完成整个行走。在每个状态下，它先找出事件，再按速率抽取其中一个，然后从这个事件的产物继续。只要原子的排列与以前的状态相同，以前找到的事件就会继续使用，所以很长的行走也只需要很少的新搜索。

这就是 [Henkelman 和 Jónsson (2001)](../reference/references.md#henkelman2001) 的自适应动力学蒙特卡洛。

如果合金的原子始终在晶格上，只通过空位的跳跃移动，可以用[空位的动力学蒙特卡洛](vacancy-monte-carlo.md)。它的势垒来自拟合的模型，能模拟数十亿次跳跃。

下面的例子寻找铜中一个空位在 600 K 下的事件。缺一个近邻的原子有十二个，搜索就以它们为中心：

```python
import numpy as np
from mdapy.analysis import CoordinationNumber
from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators import EAM
from mdapy.simulation.monte_carlo import find_events, kinetic_monte_carlo
from mdapy.visualization import plot

copper = EAM.zhou(["Cu"])
a = 3.615
crystal = build_crystal("fcc", a, elements="Cu", repeat=(3, 3, 3))
system = add_vacancies(crystal, atoms=[0])


def around_the_vacancy(state):
    # 缺一个近邻的十二个原子
    return CoordinationNumber(cutoff=3.0).compute(state).coordination < 12


catalog = find_events(system, copper, temperature=600.0, centers=around_the_vacancy)
catalog.events
# 13 行：十二个 0.5502 eV 到 0.5509 eV 的跳跃，每个反向相同，
# 速率 2.4e-4 /ps，以及一个超出能量窗口的 4.86 eV 事件
catalog.searches, catalog.confidence  # (61, 0.990)
catalog.outcomes
# {'new event': 13, 'known event': 44, 'not converged': 0,
#  'barrier out of range': 0, 'not connected': 4}
```

十二个近邻中的每一个都能跳进空位，势垒与[微动弹性带](neb.md)找到的相同。这十二个势垒相差不到 1 meV，这也是 `max_force` 为 0.01 eV/Å 时鞍点收敛的精度。每种跳跃都被搜索找到了好几次。有 56 次搜索通向这十二个事件之一以后，置信度达到 0.99，搜索停止。4.86 eV 的那个事件在窗口之外，所以不计入。

第二部分让空位在晶体中行走 1000 个事件。这里的 `centers` 是一个函数，所以每到一个新状态，搜索都会跟着空位走：

```python
walk = kinetic_monte_carlo(
    system, copper, temperature=600.0, steps=1000, centers=around_the_vacancy
)
len(walk.catalogs)  # 911 个状态
sum(c.searches for c in walk.catalogs)  # 61，全部在第一个状态
walk.times[-1] / 1000.0  # 350 ns

# 空位的每一步跳跃：与移动的原子方向相反，
# 取最接近的晶格矢量
hops = []
for before, after in zip(walk.states[:-1], walk.states[1:]):
    d = system.box.minimum_image(
        walk.catalogs[after].system["positions"]
        - walk.catalogs[before].system["positions"]
    )
    hop = d[np.argmax(np.linalg.norm(d, axis=1))]
    hops.append(-np.round(hop / (a / 2)) * (a / 2))
track = np.cumsum([np.zeros(3), *hops], axis=0)

# 1 到 30 次跳跃之后的均方位移，对行走的所有片段取平均
lags = np.arange(1, 31)
squared = [((track[n:] - track[:-n]) ** 2).sum(axis=1).mean() for n in lags]
times = np.array([(walk.times[n:] - walk.times[:-n]).mean() for n in lags])

# 空位有十二种长度为 a / sqrt 2 的跳跃，扩散系数 D = k a^2
rate = catalog.events.filter(catalog.events["relevant"])["rate"].mean()
with plot.style():
    fig, ax = plot.figure("single", 70)
    ax.plot(times / 1000.0, squared, "o", label="walk")
    ax.plot(times / 1000.0, 6.0 * rate * a**2 * times, label="6 D t")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Mean squared displacement (Å²)")
    ax.legend()
    plot.save(fig, "images/kinetic-monte-carlo", formats=("png",))
```

![铜中空位的均方位移](images/kinetic-monte-carlo.png)

*600 K 下空位的均方位移，对一次 1000 个事件的行走的所有片段取平均。直线由扩散系数得到，扩散系数由单个跳跃的速率算出。每次跳跃的长度都是 a / √2。*

各点与直线在单次行走的统计误差范围内一致。这个误差随时间增大，最后一个点约为 14 %。

只有第一个状态做了搜索。后面的每个状态都与第一个状态相同，只是空位换了位置，所以不用搜索就能得到它的事件。在一台 Apple M5 上，这 1000 个事件的行走用了 22 s。

## 几个状态之间势垒很低 { #basins }

有些状态之间的势垒比其他势垒低得多。这时行走会在它们之间来回跳，几乎每一步都花在这里。这样一组状态称为一个盆地（basin）。设 `basins=5` 时，行走在两个状态之间来回穿过五次以后，MDAPY 就把它们合并成一个盆地。此后，一步就能离开整个盆地。

铜中空位旁边有一个镁原子，就是这种情况。镁原子与空位交换位置的势垒是 0.23 eV，而空位要离开它，至少需要越过 0.52 eV：

```python
elements = np.array(["Mg", *["Cu"] * (len(crystal) - 1)])
beside = add_vacancies(crystal.with_columns(element=elements), atoms=[3])
walk = kinetic_monte_carlo(
    beside,
    EAM.zhou(["Cu", "Mg"]),
    temperature=600.0,
    steps=100,
    centers=around_the_vacancy,
    basins=5,
)
walk.jumps.sum(), walk.jumps.max()  # 100 步共 2426 个事件，一步最多 216 个
walk.times[-1] / 1000.0  # 23 ns

# 事件最多的一步：离开盆地的事件，在它所离开的状态中
k = int(walk.jumps.argmax())
walk.catalogs[walk.left[k]].events[int(walk.events[k])]  # 0.57 eV

# 行走在 41 个状态中各停留了多大比例的时间
share = walk.occupation / walk.times[-1]
```

为了看清节省了多少，我们让这个合金做了两次行走，各约 30 000 个事件，时间都在 300 ns 左右：

| | 步数 | 事件数 | 时间 | 力的计算次数 | 在 Apple M5 上用时 | 在镁原子旁的平均停留时间 |
|---|---|---|---|---|---|---|
| `basins=None` | 30 000 | 30 000 | 292 ns | 142 万 | 409 s | 807 ± 43 ps |
| `basins=5` | 1500 | 32 780 | 318 ns | 47 万 | 151 s | 773 ± 41 ps |

由事件列表中的速率算出的平均停留时间是 807 ps。温度和势垒越低，节省得越多。铅原子与空位交换位置的势垒是 0.05 eV。在 250 K 下，200 个单次事件只有 0.2 ns，而设 `basins=5` 时，200 步达到 3 s，相当于 3.7 × 10¹² 个事件。

合并状态需要一些搜索。只有知道所有出路，才能正确地抽取离开盆地的一步，所以 MDAPY 在合并时会对每个状态再做搜索。看起来相同的盆地只需做一次。镁原子旁的第一个状态，搜索次数因此从 55 增加到 64。铅原子旁的第一个状态，在 600 K 下从 80 增加到 96，在 250 K 下从 18 增加到 96，因为在这个温度下，单个状态只需要找到最低的事件。

这不是近似。MDAPY 同时抽取三样东西：盆地中最后到达的状态、离开盆地的事件和经过的时间。它们的分布与一次一次地跳跃时完全相同。什么时候合并状态只由行走的过去决定，所以也不影响统计结果。

使用盆地时，有几项结果的含义要留意：

- `states` 只列出每一步结束时所在的状态。在两个这样的状态之间，行走可能到过盆地中的任何状态。要找第 `i` 步的事件，应该查它所离开的状态的事件列表，即 `walk.catalogs[walk.left[i]].events[int(walk.events[i])]`，而不是 `walk.states[i]` 的事件列表。
- `jumps` 是每一步代表的事件数。
- `occupation` 是行走在每个状态停留的总时间，盆地内部的状态也包括在内。一个性质对时间的平均是 `(walk.occupation * values).sum() / walk.times[-1]`，其中每个状态取一个值。
- 每一步之后的位置和时间都是精确的，所以可以像上面那样用它们计算扩散系数。一个很长的步中途，原子在什么位置，没有记录。

一开始可以取 5。每一对状态在合并之前，最多要花费这么多步。所以数值取小一些可以节省步数，例如缺陷带着它的盆地在晶体中移动时。数值取大一些，则能看到更多的单次跳跃。不论取多少，统计结果都一样。

## 参数 { #parameters }

`mdapy.simulation.monte_carlo.find_events(system, calculator, *, temperature, confidence=0.99, centers=None, radius=4.0, magnitude=0.1, window=20.0, max_barrier=20.0, max_searches=1000, prefactor=10.0, prefactor_radius=None, distance=0.1, barrier_difference=0.01, max_force=0.01, max_steps=1000, max_step=0.2, seed=0, parallel=1, log=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 出发的状态，必须有 `mass` 或 `element` 列。MDAPY 会先把它弛豫到能量极小点。要让原子在某些方向上不动，就加一个 `movable` 列，(N, 3) bool，在这些方向上设为 False |
| `calculator` | `Calculator` | | | 计算能量和力 |
| `temperature` | float64 | | K | 计算速率和 `window` 用的温度 |
| `confidence` | float64 | 0.99 | | 相关事件达到这个置信度时，搜索停止，见[方法](#the-method) |
| `centers` | (N,) bool 或 callable | `None` | | 搜索可以从哪些原子附近开始。可以是掩码，也可以是一个函数，它根据弛豫后的状态返回掩码。`None` 表示所有能自由移动的原子 |
| `radius` | float64 | 4.0 | Å | 与中心的距离不超过它的原子都会被推动 |
| `magnitude` | float64 | 0.1 | Å | 随机推动的标准差，指原子的每个坐标 |
| `window` | float64 | 20.0 | kT | 势垒最多比最低的势垒高出这么多时，事件才算相关。其他事件不计入置信度，行走中也绝不会发生 |
| `max_barrier` | float64 | 20.0 | eV | 鞍点比原来的状态高出的能量超过它时，丢弃这个鞍点 |
| `max_searches` | int32 | 1000 | | 一个状态最多搜索多少次 |
| `prefactor` | float64 或 `"vineyard"` | 10.0 | THz | 尝试频率，所有事件相同。设为 `"vineyard"` 时，MDAPY 计算每个相关事件自己的尝试频率，见[指前因子](#the-prefactor) |
| `prefactor_radius` | float64 或 `None` | `None` | Å | 用于 `prefactor="vineyard"`：只让与位移最大的原子相距不超过这个值的原子振动，其他原子固定。`None` 表示所有原子 |
| `distance` | float64 | 0.1 | Å | 如果每个原子与它在另一个构型中的位置相距都不超过这个值，两个构型就算相同 |
| `barrier_difference` | float64 | 0.01 | eV | 两个鞍点的能量差小于它，并且构型相同时，属于同一个事件 |
| `max_force` | float64 | 0.01 | eV/Å | 二聚体的收敛标准。状态和产物弛豫到它的十分之一 |
| `max_steps` | int32 | 1000 | | 每次搜索和每次能量最小化的最大步数 |
| `max_step` | float64 | 0.2 | Å | 二聚体的一步中，原子沿 x、y 或 z 方向移动的最大距离 |
| `seed` | int32 | 0 | | 所有随机数的种子。种子相同时，找到的事件和得到的行走都相同 |
| `parallel` | int32 | 1 | | 同时运行多少个搜索，见[同时运行多个搜索](#several-searches-at-once)。结果与它无关 |
| `log` | str、路径或流 | `None` | | 日志写入的文件或流，已有的文件会被覆盖。每次搜索或行走的每一步写一行，见[日志](#the-log) |

`mdapy.simulation.monte_carlo.kinetic_monte_carlo(system, calculator, *, temperature, steps, ...)` 的参数与上面相同，另外还有三个：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `steps` | int32 | | | 行走中的事件数。使用 `basins` 时，离开一个盆地的一步算一个 |
| `reuse_radius` | float64 或 `None` | 8.0 | Å | 在后面的状态中，如果某个原子周围这个距离以内的所有原子排列与以前相同，以前围绕它的搜索就继续有效，见[重复使用事件](#events-used-again)。它必须大于 `radius`。`None` 表示每个新状态都从头搜索 |
| `basins` | int32 或 `None` | `None` | | 在两个状态之间穿过多少次以后，把它们合并成一个盆地，以后行走用一步离开整个盆地，见[几个状态之间势垒很低](#basins)。`None` 表示每步一个事件 |

回到以前到过的状态时，行走使用第一次到达时找到的事件。

### 同时运行多个搜索 { #several-searches-at-once }

各个搜索互相独立。设 `parallel=8` 时，MDAPY 同时运行八个搜索，每个搜索用一个线程。这个数大致取 CPU 的核数即可。随机数只取决于搜索的序号，所以无论 `parallel` 取多少，得到的事件都相同，直到最后一位。

这适用于在 CPU 上运行的 MDAPY 势函数。使用其他计算器或在 GPU 上时，搜索一个接一个地运行。势函数的计算量越大，加速越明显，因为 Python 本身同一时间只能运行一个线程。在一台 Apple M5 上用 MIRAP 计算 107 个原子，八个搜索同时运行用了 3.2 s，用四个线程逐个运行用了 7.5 s。用 EAM 时，两种方式的用时差不多。

### 日志 { #the-log }

`find_events` 的日志中，一行对应一次搜索：

- `search` 是搜索的序号；
- `event` 是找到的事件在目前已找到的事件中排第几行，没有找到时为 −1；
- `barrier` 的单位是 eV；
- `events` 是相关事件的个数，`hits` 是找到它们的搜索次数；
- 后面是 `confidence`、`computations` 和 `wall`（s）。

最后几行统计每种结局各有多少次搜索。`kinetic_monte_carlo` 的日志中，一行对应一步，内容是 `step`、`time`（ps）、`energy`（eV）、`barrier`（eV）、`state`、`states`（已知状态的个数）、`computations` 和 `wall`（s）。使用 `basins` 时，`wall` 之前还有两列：`basin`（这一步同时离开多少个状态）和 `jumps`。

## 结果 { #results }

`find_events` 返回一个 `EventCatalog`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 弛豫后的状态，搜索从这里开始，`info` 中有它的 `energy` |
| `energy` | float64 | 这个状态的能量，单位 eV |
| `temperature` | float64 | 计算速率和窗口用的温度，单位 K |
| `events` | `polars.DataFrame` | 每个事件一行，势垒最低的在最前，使用 `basins` 的行走后来找到的事件接在它们后面：`barrier` 和 `reverse_barrier`（float64，eV，分别从原来的状态和从产物到鞍点的势垒）、`prefactor`（float64，THz）、`rate`（float64，1/ps）、`count`（int32，有多少次搜索找到了它，包括以前状态中的搜索）和 `relevant`（bool，是否在窗口之内）。设 `prefactor="vineyard"` 时，窗口之外的事件的指前因子和速率是 NaN |
| `saddles` | `System` 序列 | 每个事件的鞍点，顺序与 `events` 相同，`info` 中有它的 `energy` |
| `products` | `System` 序列 | 每个事件通向的状态，已经弛豫，顺序与 `events` 相同，`info` 中有它的 `energy` |
| `confidence` | float64 | 达到的置信度 |
| `searches` | int32 | 在这个状态下搜索的次数 |
| `outcomes` | dict | 每种结局各有多少次搜索：`"new event"`（新事件）、`"known event"`（已知事件）、`"not converged"`（二聚体没有找到鞍点）、`"barrier out of range"`（势垒低于 0 或高于 `max_barrier`）和 `"not connected"`（从鞍点出发，不是恰好有一侧回到原来的状态，或者能量最小化没有收敛） |
| `computations` | int64 | 能量和力一共计算了多少次 |
| `reused` | int32 | 行走中以前的状态所做的搜索，有多少次在这里继续有效。`find_events` 的结果中是 0 |

`kinetic_monte_carlo` 返回一个 `KineticMonteCarloResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 最后的状态 |
| `times` | (steps + 1,) float64 | 到达每个状态的时间，单位 ps |
| `energies` | (steps + 1,) float64 | 每个状态的能量，单位 eV |
| `barriers` | (steps,) float64 | 每一步越过的势垒，单位 eV；使用 `basins` 时是最后越过的势垒 |
| `events` | (steps,) int32 | 每一步发生的事件，用行号表示，即它在所离开状态 `catalogs[left[i]]` 的 `events` 中排第几行 |
| `states` | (steps + 1,) int32 | 每一步之后的状态，用它在 `catalogs` 中的索引表示。再次到达的状态，索引不变 |
| `catalogs` | `EventCatalog` 元组 | 每个不同状态的事件，按第一次到达的顺序排列。`catalogs[i].system` 就是状态 i |
| `computations` | int64 | 能量和力一共计算了多少次 |
| `left` | (steps,) int32 | 每一步的事件离开的是哪个状态，用它在 `catalogs` 中的索引表示。不使用 `basins` 时就是 `states[:-1]` |
| `jumps` | (steps,) float64 | 每一步代表多少个事件。不使用 `basins` 时是 1 |
| `occupation` | (states,) float64 | 在每个状态停留的总时间，单位 ps。它们的和等于 `times` 的最后一个值 |

## 错误 { #errors }

如果参数超出范围，`basins` 不是大于等于 1 的整数，`reuse_radius` 不大于 `radius`，`centers` 不是 (N,) bool 掩码，或者其中没有能自由移动的原子，或者计算器不能计算能量和力，这两个函数都会抛出 `InvalidParameter`。体系既没有质量也没有元素时，抛出 `MissingProperty`。

它们在下面几种情况会抛出 `CalculationFailed`：

- 第一个状态或某个事件的产物在 `max_steps` 步之内没有弛豫好；
- 能量或力不是有限的数；
- 在某个状态下，所有搜索都没有找到事件（只有 `kinetic_monte_carlo` 会这样）。

设 `prefactor="vineyard"` 时，如果某个事件的振动不能确定指前因子，例如鞍点有两个不稳定方向，它们会给出 `RuntimeWarning`。这个事件的指前因子取 10 THz。

## 方法 { #the-method }

**搜索。** 每次搜索随机选一个中心，把 `radius` 以内的每个原子都推动一下，位移服从高斯分布，大小由 `magnitude` 决定。[二聚体](dimer.md)沿这个推动的方向出发，爬到一个鞍点。从鞍点开始，MDAPY 沿不稳定方向向两侧各移动 0.2 Å，再做能量最小化。得到的两个极小点中，必须有一个是出发的状态，另一个必须与它不同，也就是产物。否则，这次搜索记为“not connected”。如果鞍点与某个已知的鞍点在 `distance` 和 `barrier_difference` 的范围内一致，它们就是同一个事件，这个事件的 `count` 加一。能量很平坦时，两次搜索通向同一个鞍点，停下来的位置却可能相距较远。因此，如果两个事件的产物相同、势垒也几乎相同，MDAPY 会让两个鞍点继续收敛。两者重合，就是同一个事件；两者始终分开，就是通向同一产物的两条路径，两者的速率都计入。

**窗口。** 只有势垒比最低势垒高出不超过 `window` kT 的事件才算相关。高出 20 kT 的事件，平均五亿步才会抽到一次。

**置信度**表示事件找得有多全。设已找到的相关事件有 $N_f$ 个，找到其中任意一个的搜索有 $N_s$ 次。置信度是方程 $C = 1 - \exp(-C N_s / N_f)$ 的最大的根 $C$，与 EON 相同（[Chill 等 2014](../reference/references.md#chill2014)）。因此，当 $N_s \ge N_f\,(-\ln(1 - c)) / c$ 时，搜索停止；`confidence` 为 $c = 0.99$ 时，这个数是 4.65 $N_f$。

!!! warning "仍可能漏掉事件"
    置信度是已找到的相关事件所占比例的期望值，每个事件按搜索找到它的频率加权。它不是所有事件都已找到的概率。很少被搜索找到的事件，仍可能漏掉。

**行走。** 在每个状态下抽取一个相关事件，抽到的概率与它的速率 $k_i = \nu_i \exp(-\Delta E_i / k_\mathrm{B} T)$ 成正比。体系在这个状态停留的时间是 $-\ln u / \sum_i k_i$，其中 $u$ 是 (0, 1] 内的随机数（[Bortz 等 1975](../reference/references.md#bortz1975)）。

### 重复使用事件 { #events-used-again }

一个事件只改变它周围的原子。因此，行走每到一个新状态，MDAPY 先看哪些是已经知道的：

1. **整个状态与以前的某个状态相同**，只是平移、转动或镜像了，或者相同元素的原子交换了位置。这时它的事件就是以前那个状态的事件，按同样的方式移动过来，不需要再搜索，也不需要再收敛。单质晶体中的单个缺陷就是这种情况。
2. **某些中心的周围环境是已知的。** 对每个中心，MDAPY 把 `reuse_radius` 以内的所有原子与以前状态中各个中心的周围环境比较。两者在 `distance` 以内一致时（可以先转动或取镜像），以前从那个中心开始的搜索在这里也有效。这些搜索找到的事件会在完整的新状态中重新收敛，所以势垒包含了更远处所有原子的影响。如果某个事件没有重新出现，找到过它的中心就像新中心一样重新搜索。
3. **其余的中心都是新的。** MDAPY 在它们周围搜索，直到它们单独达到 `confidence`。

周围环境已知的中心，连同带来的搜索，也必须达到 `confidence`，否则会补做搜索。事件列表的 `confidence` 取两个值中较低的一个，所以它的含义与从头搜索的状态相同。但是，漏掉过一次的事件，在后面依靠这些搜索的状态中可能一直缺失。如果行走中不同的环境很少，可以选更高的 `confidence`，例如 0.9999。这时搜索次数增加一倍，但只在有新环境的地方才需要。

这里假设 `reuse_radius` 以外的原子不会在附近产生新的事件。要检验这一点，可以用更大的半径或者 `None` 重复一段较短的行走。这种重复使用鞍点的方法由 [Xu 和 Henkelman (2008)](../reference/references.md#xu2008) 提出。

### 指前因子 { #the-prefactor }

设 `prefactor="vineyard"` 时，MDAPY 由状态和鞍点的振动计算每个相关事件的指前因子，与 [`vineyard_rate`](transition-rates.md) 相同。模拟盒子中有 N 个原子并且全部参与时，状态需要计算 6 N 次力，每个事件再计算 6 N 次。重复使用的事件保留原来的指前因子。

原子数超过一千左右时，可以用 `prefactor_radius` 只让事件附近的原子振动。这是一种近似。下表是空位跳跃的指前因子，除以让所有原子振动得到的值：

| `prefactor_radius` | 铜（Mishin 的 EAM），863 个原子 | 钨（Zhou 的 EAM），685 个原子 |
|---|---|---|
| 4 Å | 0.96 | 0.23 |
| 6 Å | 1.26 | 0.70 |
| 8 Å | 1.30 | 0.90 |
| 10 Å | 1.30 | 0.98 |
| `None` | 1（4.31 THz） | 1（37.7 THz） |

对钨来说，半径越大，结果越接近所有原子都参与的值。对铜来说，结果稳定在比它高 30 % 的地方，在 600 K 下，这对速率的影响相当于势垒降低 14 meV。原因是盒子的体积固定不变。到达鞍点时，晶体需要更大的空间，铜需要多出 0.11 个原子体积。体积固定时，所有原子就会被稍微压紧。盒子越大，每个原子受到的影响越小，但加起来并不减小。如果两个状态都让盒子处于零压，铜的指前因子就是 7.6 THz，而不是 4.3 THz，盒子中有 107、255 或 499 个原子时都是如此。半径较小时，远处的原子不参与，这种影响也就少算了一部分。

出于同样的原因，盒子应该取行走温度下的晶格常数，而不是 0 K 的晶格常数。这样得到的是膨胀后晶体的势垒，正好弥补两个指前因子之间的差别。

### 怎样离开盆地 { #how-a-basin-is-left }

抽取的方法来自 [Athènes 和 Bulatov (2014)](../reference/references.md#athenes2014) 的路径分解，这里用连续时间写出。MDAPY 先从速率表中逐个消去盆地的状态，再倒着进行，为每个状态抽取行走经过了多少次、停留了多久。整个过程只有正数的加、乘、除，所以速率相差三十个数量级时，结果仍然准确。在此之前，[Novotny (1995)](../reference/references.md#novotny1995) 曾用吸收马尔可夫链研究体系怎样离开亚稳态，[Puchala 等 (2010)](../reference/references.md#puchala2010) 提出过寻找盆地中各个状态的算法。

**盆地中的窗口。** 对单个状态，`window` 从最低的势垒算起。在盆地中，最低的势垒属于留在盆地内部的跳跃，通向外面的事件可能在窗口之外。因此，对盆地中的状态，窗口从离开盆地的最低事件算起。合并状态时，MDAPY 会在每个状态中继续搜索，直到离开盆地的事件单独达到 `confidence`。这样，一步所用的事件在事件列表中可能不是 `relevant`，因为这一列始终是对单个状态而言的。

**没有出路的状态。** 盆地中有些状态只通向同一盆地的其他状态。在这样的状态中寻找出路时，置信度不能告诉我们何时停止。MDAPY 再做一定次数的搜索，次数等于内部事件达到置信度所需的次数：`confidence` 为 0.99 时，每个内部事件 4.65 次。如果仍然没有找到出路，就认为这个状态没有出路。

**不合并的情况。** 在下面几种情况下，不论行走在两个状态之间穿过多少次，都仍然一步一个事件：

- 其中一个状态的搜索达到 `max_searches` 时停止，没有达到 `confidence`；
- 合并后的盆地没有已知的出路，例如小体系的所有状态都已知道时；
- 在盆地内部和离开盆地的一步中，某个原子的移动范围会达到盒子的一半或更多。有了这个限制，行走中两个状态之间的最短矢量总是原子真实的位移；
- 合并后的盆地会超过 200 个状态。

**局限。** 每个新的盆地都要先穿过若干次才能合并。在小盒子中，如果低势垒贯穿整个晶体，行走仍然会变慢，因为盆地不能伸展到盒子的一半。

!!! quote "请引用"
    [Henkelman 和 Jónsson (2001)](../reference/references.md#henkelman2001)；二聚体引用 [Henkelman 和 Jónsson (1999)](../reference/references.md#henkelman1999)，置信度引用 [Chill 等 (2014)](../reference/references.md#chill2014)，重复使用事件引用 [Xu 和 Henkelman (2008)](../reference/references.md#xu2008)，使用 `basins` 时引用 [Athènes 和 Bulatov (2014)](../reference/references.md#athenes2014)。

<!-- translated from fb5e1873f57f -->
