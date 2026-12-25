# 动力学蒙特卡洛

<p class="runs-on" markdown>**运行位置** CPU · [GPU](gpu.md)（势函数在 GPU 上时） · 任意计算器</p>

`mdapy.simulation.find_events(system, calculator, *, temperature, confidence=0.99,
centers=None, radius=4.0, magnitude=0.1, window=20.0, max_barrier=20.0,
max_searches=1000, prefactor=10.0, distance=0.1, barrier_difference=0.01,
max_force=0.01, max_steps=1000, max_step=0.2, seed=0, log=None)` 在不被告知事件是什么的情况下，找出从某状态出发的热激活事件（如空位跳跃）：从某中心附近原子的随机推动出发做[二聚体](dimer.md)搜索，每个鞍点通过最小化连接到该状态和一个产物。`mdapy.simulation.kinetic_monte_carlo(system, calculator, *, temperature, steps, ...)` 则在状态间行走，每次一个事件，按其速率抽取，时间按体系在每个状态中等待的时间前进：即自适应动力学蒙特卡洛 ([Henkelman and Jónsson 2001](../reference/references.md#henkelman2001))。分子动力学只能达到纳秒，而在室温下势垒为半电子伏的行走中，每一步持续约十微秒。

600 K 铜中空位的事件，搜索以缺一个近邻的十二个原子为中心：

```python
import numpy as np
from mdapy.analysis import CoordinationNumber
from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import find_events, kinetic_monte_carlo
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

十二个近邻各以相同的势垒跳入空位，[nudged elastic band](neb.md) 给出同样的值；搜索各找到它们几次，当这十二个事件和找到它们的 56 次搜索达到 0.99 的置信度时停止。十二个势垒相差不到 1 meV，即鞍点在 `max_force` 为 0.01 eV/Å 时的收敛程度。

8 个事件的行走，空位在晶体中游走；中心（这里是一个函数）随状态跟随它：

```python
walk = kinetic_monte_carlo(
    system, copper, temperature=600.0, steps=8, centers=around_the_vacancy
)
len(walk.catalogs)  # 6 个状态，重访的状态只搜索一次
walk.times[-1]  # 2858 ps

# 空位的路径：每一步，沿移动原子的跳跃反向，
# 取最接近的晶格矢量
track = [np.zeros(3)]
for before, after in zip(walk.states[:-1], walk.states[1:]):
    d = system.box.minimum_image(
        walk.catalogs[after].system["positions"]
        - walk.catalogs[before].system["positions"]
    )
    hop = d[np.argmax(np.linalg.norm(d, axis=1))]
    track.append(track[-1] - np.round(hop / (a / 2)) * (a / 2))
squared = (np.array(track) ** 2).sum(axis=1)

# 十二个长度 a / sqrt 2 跳跃的空位扩散：D = k a^2
rate = catalog.events.filter(catalog.events["relevant"])["rate"].mean()
with plot.style():
    fig, ax = plot.figure("single", 70)
    ax.step(walk.times / 1000.0, squared, where="post", label="walk")
    ax.plot(walk.times / 1000.0, 6.0 * rate * a**2 * walk.times, label="6 D t")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Squared displacement (Å²)")
    ax.legend()
    plot.save(fig, "images/kinetic-monte-carlo", formats=("png",))
```

![铜中空位的位移平方](images/kinetic-monte-carlo.png)

*600 K 下一次 8 个事件行走中空位的位移平方（每步跳跃 a / √2），以及由单个跳跃速率得到的扩散系数直线。2.9 ns 内八次跳跃与十二个跳跃速率的平均次数相当；这次行走几次回退，停在直线之下，多次行走的平均则沿该直线。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 状态，先弛豫到能量极小；须有 `mass` 或 `element` 列；`movable` 列（(N, 3) bool）在为 False 的方向上使原子保持静止 |
| `calculator` | `Calculator` | | | 计算能量和力 |
| `temperature` | float64 | | K | 速率和能量窗口的温度 |
| `confidence` | float64 | 0.99 | | 找到的相关事件达到该置信度时搜索停止：见[方法](#the-method) |
| `centers` | (N,) bool 或 callable | `None` | | 搜索可以作为中心的原子，或给出它们的、以弛豫状态为参数的函数；默认为每个可自由移动的原子 |
| `radius` | float64 | 4.0 | Å | 中心该距离内的原子被推动 |
| `magnitude` | float64 | 0.1 | Å | 它们每个坐标随机推动的标准差 |
| `window` | float64 | 20.0 | kT | 势垒高出最低势垒超过该值的事件不相关：不计入置信度，行走也从不取它们 |
| `max_barrier` | float64 | 20.0 | eV | 高出状态超过该值的鞍点被丢弃 |
| `max_searches` | int32 | 1000 | | 一个状态的最大搜索次数 |
| `prefactor` | float64 | 10.0 | THz | 每个事件的尝试频率 |
| `distance` | float64 | 0.1 | Å | 当没有原子离其在另一构型中的位置超过该值时，两个构型相同 |
| `barrier_difference` | float64 | 0.01 | eV | 两个鞍点能量之差小于该值且构型相同时，属于同一事件 |
| `max_force` | float64 | 0.01 | eV/Å | 二聚体的收敛判据；状态和产物弛豫到其十分之一 |
| `max_steps` | int32 | 1000 | | 每次搜索和最小化的最大步数 |
| `max_step` | float64 | 0.2 | Å | 二聚体一步中原子沿 x、y 或 z 的最大位移 |
| `seed` | int32 | 0 | | 随机中心、推动和抽取的种子：同一种子，事件和行走相同 |
| `log` | str、路径或流 | `None` | | 把每次搜索或行走每一步的一行写入该文件（覆盖）或该流 |

`kinetic_monte_carlo` 取同样的参数以及 `steps` (int32)，即行走的事件数；行走中每个新状态像 `find_events` 那样搜索，重访的状态保留首次访问找到的事件。

`find_events` 的日志对每次搜索记 `search`、`event`（它在已找到事件中的行号，无则为 −1）、`barrier` (eV)、`events` 和 `hits`（已找到的相关事件及找到它们的搜索次数）、`confidence`、`computations` 和 `wall` (s)，末尾是各结果类别的搜索次数。`kinetic_monte_carlo` 的日志每一步记 `step`、`time` (ps)、`energy` (eV)、`barrier` (eV)、`state`、`states`（已知状态数）、`computations` 和 `wall` (s)。

## 结果 { #results }

`find_events` 返回 `EventCatalog`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 状态：搜索出发的极小点，带 `info` 中的 `energy` |
| `energy` | float64 | 它的能量（eV） |
| `temperature` | float64 | 速率和能量窗口的温度，K |
| `events` | `polars.DataFrame` | 每个事件一行，按势垒升序：`barrier` 和 `reverse_barrier`（float64，eV，分别从状态和从产物到鞍点）、`rate`（float64，1/ps）、`count`（int32，找到它的搜索次数）和 `relevant`（bool，在能量窗口内） |
| `saddles` | `System` 的 tuple | 每个事件的鞍点，按 `events` 顺序，带 `info` 中的 `energy` |
| `products` | `System` 的 tuple | 每个事件通向的状态（极小点），按 `events` 顺序，带 `info` 中的 `energy` |
| `confidence` | float64 | 达到的置信度 |
| `searches` | int32 | 已做的搜索次数 |
| `outcomes` | dict | 各结果类别的搜索次数：`"new event"`、`"known event"`、`"not converged"`（二聚体未找到鞍点）、`"barrier out of range"`（低于 0 或高于 `max_barrier`）和 `"not connected"`（鞍点不能一侧回到该状态、另一侧通向别处） |
| `computations` | int64 | 能量和力的计算次数 |

`kinetic_monte_carlo` 返回 `KineticMonteCarloResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 最后的状态 |
| `times` | (steps + 1,) float64 | 各状态相对第一个的时间，ps |
| `energies` | (steps + 1,) float64 | 各状态能量，eV |
| `barriers` | (steps,) float64 | 每一步事件的势垒，eV |
| `events` | (steps,) int32 | 每一步事件在所离开状态目录的 `events` 中的行号 |
| `states` | (steps + 1,) int32 | 每个状态在 `catalogs` 中的索引；重访状态保留其索引 |
| `catalogs` | `EventCatalog` 的 tuple | 每个不同状态的事件，按首次访问顺序；`catalogs[i].system` 是状态 i |
| `computations` | int64 | 能量和力的计算次数 |

## 错误 { #errors }

对超出范围的选项、形状或类型不对的 `centers` mask、没有可自由移动原子的中心，或不计算能量和力的计算器，两者都抛出 `InvalidParameter`；体系既没有质量也没有元素时抛出 `MissingProperty`；第一个状态在 `max_steps` 内不能弛豫，或能量或力不是有限数时抛出 `CalculationFailed`。当某状态的搜索找不到事件时 `kinetic_monte_carlo` 也抛出 `CalculationFailed`。

## 方法 { #the-method }

**搜索。** 每次搜索随机取一个中心，把其 `radius` 内每个原子按 `magnitude` 的随机高斯位移推动；沿推动方向启动的[二聚体](dimer.md)爬到鞍点。从鞍点沿其不稳定方向向两侧各走 0.2 Å 并最小化，得到两个极小点：一个必须是该状态、另一个不是，否则该搜索为 "not connected"。另一个即产物。与之前找到的鞍点在 `distance` 和 `barrier_difference` 以内的鞍点是同一事件，其 `count` 增加。

**能量窗口。** 只有在最低势垒之上 `window` kT 以内的事件相关：高出 20 kT 的事件每五亿步才抽到一次。

**置信度。** 找到 $N_f$ 个相关事件、找到它们的搜索为 $N_s$ 次时，当 $N_s \ge N_f\,(-\ln(1 - c)) / c$（$c = 0.99$ 时为 4.65 $N_f$）时搜索停止：即 EON 的置信度 ([Chill et al. 2014](../reference/references.md#chill2014))，为 $C = 1 - \exp(-C N_s / N_f)$ 的最大根 $C$。它是找到的相关事件的期望份额（每个按搜索找到它的频率加权），不是全部找到的概率：很少找到的事件仍可能缺失。

**行走。** 每一步按其速率的概率抽取该状态的一个相关事件，$k_i = \nu \exp(-\Delta E_i / k_\mathrm{B} T)$，所有事件用同一个 `prefactor` $\nu$，时间对 (0, 1] 内的随机数 $u$ 前进 $-\ln u / \sum_i k_i$，即体系在该状态中的等待时间 ([Bortz et al. 1975](../reference/references.md#bortz1975))。状态按原子逐一区分：同一构型但两个同元素原子互换是另一个状态，重新搜索。

两个状态之间往返的低势垒事件（如原子在两个位点间），占行走的大部分步数而没有推进：这里没有任何机制把这类状态归并。每个事件由其振动得到的前置因子来自 [`vineyard_rate`](transition-rates.md)。

!!! quote "请引用"
    [Henkelman and Jónsson (2001)](../reference/references.md#henkelman2001)，二聚体引用 [Henkelman and Jónsson (1999)](../reference/references.md#henkelman1999)，置信度引用 [Chill et al. (2014)](../reference/references.md#chill2014)。

<!-- translated from d2eb102a9edc -->
