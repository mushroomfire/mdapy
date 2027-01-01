# 动力学蒙特卡洛

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md)（势函数在 GPU 上时） · 任意计算器</p>

分子动力学能达到纳秒量级。空位跳跃这类热激活事件，在这段时间里往往很少发生，因为两次事件之间，原子要振动很多次。动力学蒙特卡洛跳过了等待的过程：它从一个状态走到下一个状态，每次发生一个事件，时间则按体系在每个状态停留多久往前推进。室温下，势垒为半个电子伏特时，一步大约相当于十微秒。

MDAPY 用两个函数来做这件事：

- `find_events` 寻找离开一个状态的事件，不需要事先知道有哪些事件。它随机选一个中心，推动附近的原子，再从那里开始[二聚体](dimer.md)搜索。然后从鞍点的两侧分别做能量最小化，看这个鞍点是否把原来的状态和一个新状态连接起来。这个新状态称为产物。
- `kinetic_monte_carlo` 完成整个行走。在每个状态下，它先找出事件，再按速率抽取其中一个，然后从这个事件的产物继续。只要原子的排列与以前的状态相同，以前找到的事件就会继续使用，所以很长的行走也只需要很少的新搜索。

这就是 [Henkelman 和 Jónsson (2001)](../reference/references.md#henkelman2001) 的自适应动力学蒙特卡洛。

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

`mdapy.simulation.monte_carlo.kinetic_monte_carlo(system, calculator, *, temperature, steps, ...)` 的参数与上面相同，另外还有两个：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `steps` | int32 | | | 行走中的事件数 |
| `reuse_radius` | float64 或 `None` | 8.0 | Å | 在后面的状态中，如果某个原子周围这个距离以内的所有原子排列与以前相同，以前围绕它的搜索就继续有效，见[重复使用事件](#events-used-again)。它必须大于 `radius`。`None` 表示每个新状态都从头搜索 |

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

最后几行统计每种结局各有多少次搜索。`kinetic_monte_carlo` 的日志中，一行对应一步，内容是 `step`、`time`（ps）、`energy`（eV）、`barrier`（eV）、`state`、`states`（已知状态的个数）、`computations` 和 `wall`（s）。

## 结果 { #results }

`find_events` 返回一个 `EventCatalog`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 弛豫后的状态，搜索从这里开始，`info` 中有它的 `energy` |
| `energy` | float64 | 这个状态的能量，单位 eV |
| `temperature` | float64 | 计算速率和窗口用的温度，单位 K |
| `events` | `polars.DataFrame` | 每个事件一行，势垒最低的在最前：`barrier` 和 `reverse_barrier`（float64，eV，分别从原来的状态和从产物到鞍点的势垒）、`prefactor`（float64，THz）、`rate`（float64，1/ps）、`count`（int32，有多少次搜索找到了它，包括以前状态中的搜索）和 `relevant`（bool，是否在窗口之内）。设 `prefactor="vineyard"` 时，窗口之外的事件的指前因子和速率是 NaN |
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
| `barriers` | (steps,) float64 | 每一步越过的势垒，单位 eV |
| `events` | (steps,) int32 | 每一步发生的事件，用行号表示，即它在所离开状态的 `events` 中排第几行 |
| `states` | (steps + 1,) int32 | 每一步之后的状态，用它在 `catalogs` 中的索引表示。再次到达的状态，索引不变 |
| `catalogs` | `EventCatalog` 元组 | 每个不同状态的事件，按第一次到达的顺序排列。`catalogs[i].system` 就是状态 i |
| `computations` | int64 | 能量和力一共计算了多少次 |

## 错误 { #errors }

如果参数超出范围，`reuse_radius` 不大于 `radius`，`centers` 不是 (N,) bool 掩码，或者其中没有能自由移动的原子，或者计算器不能计算能量和力，这两个函数都会抛出 `InvalidParameter`。体系既没有质量也没有元素时，抛出 `MissingProperty`。

它们在下面几种情况会抛出 `CalculationFailed`：

- 第一个状态或某个事件的产物在 `max_steps` 步之内没有弛豫好；
- 能量或力不是有限的数；
- 在某个状态下，所有搜索都没有找到事件（只有 `kinetic_monte_carlo` 会这样）。

设 `prefactor="vineyard"` 时，如果某个事件的振动不能确定指前因子，例如鞍点有两个不稳定方向，它们会给出 `RuntimeWarning`。这个事件的指前因子取 10 THz。

## 方法 { #the-method }

**搜索。** 每次搜索随机选一个中心，把 `radius` 以内的每个原子都推动一下，位移服从高斯分布，大小由 `magnitude` 决定。[二聚体](dimer.md)沿这个推动的方向出发，爬到一个鞍点。从鞍点开始，MDAPY 沿不稳定方向向两侧各移动 0.2 Å，再做能量最小化。得到的两个极小点中，必须有一个是出发的状态，另一个必须与它不同，也就是产物。否则，这次搜索记为“not connected”。如果鞍点与某个已知的鞍点在 `distance` 和 `barrier_difference` 的范围内一致，它们就是同一个事件，这个事件的 `count` 加一。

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

**局限。** 势垒很低的事件会拖慢行走。如果一个原子在两个位置之间来回跳，大部分步数都会花在这些跳跃上，因为 MDAPY 不会把这样的状态归为一组。

!!! quote "请引用"
    [Henkelman 和 Jónsson (2001)](../reference/references.md#henkelman2001)；二聚体引用 [Henkelman 和 Jónsson (1999)](../reference/references.md#henkelman1999)，置信度引用 [Chill 等 (2014)](../reference/references.md#chill2014)，重复使用事件引用 [Xu 和 Henkelman (2008)](../reference/references.md#xu2008)。

<!-- translated from e71bf1bc8c74 -->
