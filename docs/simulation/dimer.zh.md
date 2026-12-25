# 从单个状态寻找鞍点

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md)（势函数在 GPU 上时） · 任意计算器</p>

用[微动弹性带](neb.md)（NEB）找一个事件的鞍点，要先知道事件前后的两个状态。可是很多时候，并不知道事件会通向哪里。`dimer` 只需要初态。它从极小点附近出发，沿能量上升最缓的方向往上爬，到鞍点停下。它采用 [Henkelman and Jónsson (1999)](../reference/references.md#henkelman1999) 的二聚体方法，只用到力。有了鞍点和极小点，就可以用 [`vineyard_rate`](transition-rates.md) 计算事件的速率。

下面以铜里的一个空位为例。先把它的一个近邻朝空位推一点，再从那里开始搜索：

```python
import numpy as np
from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import dimer, minimize
from mdapy.visualization import plot

potential = EAM.zhou(["Cu"])
a = 3.615
crystal = build_crystal("fcc", a, elements="Cu", repeat=(4, 4, 4))
relaxed = minimize(add_vacancies(crystal, atoms=[0]), potential, max_force=1e-4)
x = relaxed.system["positions"]

# 空位在原点，把它的一个近邻朝空位推二十分之一的距离
neighbor = np.argmin(np.linalg.norm(x - [a / 2, a / 2, 0.0], axis=1))
hop = np.zeros_like(x)
hop[neighbor] = -x[neighbor]
start = relaxed.system.with_columns(positions=x + hop / 20)

energies = []


def record(step, system, energy, curvature, max_force):
    energies.append(energy)


saddle = dimer(start, potential, mode=hop, max_force=1e-4, callback=record)
print(f"{saddle.energy - relaxed.energy:.3f} eV after {saddle.steps} steps")
# 0.551 eV，用了 109 步
print(f"curvature {saddle.curvature:.2f} eV/Å²")  # 曲率 -1.08 eV/Å²

with plot.style():
    fig, ax = plot.figure("single", 70)
    ax.plot(np.arange(1, len(energies) + 1), np.array(energies) - relaxed.energy)
    ax.set_xlabel("Step")
    ax.set_ylabel("Energy above the minimum (eV)")
    plot.save(fig, "images/dimer", formats=("png",))
```

![二聚体搜索过程中的能量](images/dimer.png)

*搜索过程中相对于极小点的能量。最后停在 0.551 eV，也就是这次跳跃的势垒。*

最初几步，能量沿二聚体方向仍是向上弯曲的，所以二聚体一直往上走。此后它沿自身方向爬升，在其他方向上弛豫。在鞍点处，这个原子正从四个原子之间挤过，这四个原子同时是它原来的位置和空位的近邻。同样用 Zhou 的 EAM 计算这次跳跃，[微动弹性带](neb.md)得到的势垒也是 0.551 eV。

## 寻找多个事件 { #finding-several-events }

二聚体找到的，通常是离起点和初始方向最近的鞍点。如果知道要找哪个事件，就像上面的例子那样，从通向它的位移出发。如果不知道，就随机推动缺陷附近的原子，从那里出发，每次搜索会找到一条离开这个状态的路：

```python
# 随机推动空位周围的十二个原子
near = np.linalg.norm(relaxed.system.box.minimum_image(x), axis=1) < 3.0
for seed in range(4):
    push = np.random.default_rng(seed).normal(0.0, 0.1, x.shape) * near[:, None]
    found = dimer(relaxed.system.with_columns(positions=x + push), potential,
                  mode=push, max_force=1e-4)  # fmt: skip
    moved = np.linalg.norm(found.system["positions"] - x, axis=1)
    print(f"atom {moved.argmax()}: {found.energy - relaxed.energy:.3f} eV")
# 原子 251：0.551 eV
# 原子 31：0.551 eV
# 原子 27：0.551 eV
# 原子 31：0.551 eV
```

每次搜索找到的，都是一个近邻跳进空位，四次搜索一共找到三个不同的近邻。几次搜索可能通向同一个鞍点。如果两个结果的 `energy`、位置和 `mode` 都一致，它们就是同一个事件。[`find_events`](kinetic-monte-carlo.md) 会自动做这样的多次搜索，并比较结果。

## 参数 { #parameters }

`mdapy.simulation.dimer(system, calculator, *, mode=None, seed=0, separation=0.01, max_force=0.01, max_steps=1000, max_step=0.1, timestep=0.001, turns=4, callback=None, log=None, log_every=10)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 起始构型，通常是把极小点的某些原子移开一点，必须有 `mass` 或 `element` 列。要让原子在某些方向上不动，例如大晶胞中远离缺陷的原子，就加一个 `movable` 列，(N, 3) bool，在这些方向上设为 False |
| `calculator` | `Calculator` | | | 计算能量和力 |
| `mode` | (N, 3) float64 | `None` | | 二聚体的初始方向，长度任意。从极小点移开时的位移是不错的选择。`None` 表示随机方向 |
| `seed` | int32 | 0 | | 随机初始方向的种子 |
| `separation` | float64 | 0.01 | Å | 二聚体中心与远端像点的距离。鞍点处方向和曲率的误差与它的平方成正比，直到力的舍入误差占主导 |
| `max_force` | float64 | 0.01 | eV/Å | 每个原子受的力都小于这个值，并且沿二聚体的曲率为负时，搜索收敛 |
| `max_steps` | int32 | 1000 | | 最大步数 |
| `max_step` | float64 | 0.1 | Å | 一步中原子沿 x、y 或 z 方向移动的最大距离。曲率为正时，每一步都移动这么远 |
| `timestep` | float64 | 0.001 | ps | FIRE 最初的时间步长 |
| `turns` | int32 | 4 | | 每一步中二聚体最多转动几次，每次转动要多算一次力 |
| `callback` | callable | `None` | | 每一步之后调用的函数，调用方式是 `callback(step, system, energy, curvature, max_force)`，其中 `system` 是二聚体的中心。它返回 True 时，搜索停止 |
| `log` | str、路径或流 | `None` | | 日志写入的文件或流，已有的文件会被覆盖，格式与[分子动力学的日志](records.md#log)相同，见[日志](#the-log) |
| `log_every` | int32 | 10 | | 日志相邻两行之间的步数 |

### 日志 { #the-log }

日志以表头开始，最后一行说明搜索是怎样结束的。中间每 `log_every` 步写一行，最后一步也写一行，内容是 `step`、`max_force`（eV/Å）、`energy`（eV）、`curvature`（eV/Å²）、`turns` 和 `wall`（s）。

## 结果 { #results }

`dimer` 返回一个 `DimerResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 最后的构型，搜索收敛时就是鞍点。计算器算出的力在 `forces` 列中，能量在 `info` 的 `energy` 中 |
| `energy` | float64 | 这个构型的能量，单位 eV |
| `mode` | (N, 3) float64 | 二聚体的方向，单位长度。能量的曲率沿这个方向最低，在鞍点处，能量沿这个方向是极大值 |
| `curvature` | float64 | 能量沿 `mode` 的曲率，单位 eV/Å²，在鞍点处为负 |
| `converged` | bool | 是否每个原子受的力都小于 `max_force`，并且曲率为负 |
| `steps` | int32 | 做了多少步 |
| `max_force` | float64 | 原子受到的最大的力，单位 eV/Å |
| `computations` | int32 | 能量和力一共计算了多少次，包括二聚体的所有像点 |

## 二聚体 { #the-dimer }

二聚体由两个像点组成：一个是中心，也就是原子所在的构型；另一个是远端像点，在二聚体的方向上，与中心相距 `separation`。每一步分为两部分。

**转动。** 根据两个像点上的力，二聚体转向曲率最低的方向，也就是能量向上弯曲最缓、或者向下弯曲最陡的方向。每次转动都在一个试探角度上再计算一次远端像点，并把曲率拟合成角度的函数（[Heyden et al. 2005](../reference/references.md#heyden2005)）。每次转动都与之前的转动共轭。

**移动。** 接下来怎么走，取决于沿二聚体的曲率：

- 曲率为正时，原子还在极小点的势阱里，二聚体沿自身方向往上走 `max_step`。
- 曲率为负时，二聚体用 FIRE 移动，并把力沿二聚体的分量反向。这样它沿自身方向往上，在其他方向上往下，直到不再受力。这个点沿二聚体是极大值，在与它垂直的方向上是极小值，也就是鞍点。

搜索收敛以后，二聚体最多再转动 20 次，这时另一侧的近端像点也要计算。因此，鞍点处的方向和曲率精确到 `separation` 的二阶。

**开销。** 每一步要在中心和远端像点各算一次力，每次转动再算一次。收敛后的转动，每次要算两个像点。第一个例子的搜索在 109 步里一共算了约 460 次。

## 错误 { #errors }

`dimer` 在下面几种情况会抛出 `InvalidParameter`：

- `separation`、`max_force`、`max_step` 或 `timestep` 不为正，或者 `max_steps` 为负；
- `turns` 或 `log_every` 不是正整数；
- `mode` 的形状不对，含有非有限的数，或者在原子可以移动的方向上没有分量；
- 计算器不能计算能量和力；
- 日志无法写入。

体系既没有质量也没有元素时，它抛出 [`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty)；能量或力不是有限的数时，抛出 [`CalculationFailed`](../reference/api/utilities.md#mdapy.errors.CalculationFailed)。

!!! quote "请引用"
    [Henkelman and Jónsson (1999)](../reference/references.md#henkelman1999)，二聚体的转动还要引用 [Heyden et al. (2005)](../reference/references.md#heyden2005)。

<!-- translated from 0ceb2dc319e5 -->
