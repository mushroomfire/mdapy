# 从单个状态寻找鞍点

<p class="runs-on" markdown>**运行位置** CPU · [GPU](gpu.md)（势函数在 GPU 上时） · 任意计算器</p>

`mdapy.simulation.dimer(system, calculator, *, mode=None, seed=0, separation=0.01,
max_force=0.01, max_steps=1000, max_step=0.1, timestep=0.001, turns=4, callback=None,
log=None, log_every=10)` 用 [Henkelman and Jónsson (1999)](../reference/references.md#henkelman1999) 的二聚体方法，仅凭力寻找某构型附近能量的鞍点。与 [nudged elastic band](neb.md) 不同，它不需要末态：从极小点附近出发，沿能量上升最缓的方向爬出，找到事先未知的出路的鞍点。其鞍点和极小点用 [`vineyard_rate`](transition-rates.md) 给出事件的速率。

铜中一个空位，它的一个近邻被向空位推了一点：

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

# 原点空位的一个近邻，向空位推进二十分之一
neighbor = np.argmin(np.linalg.norm(x - [a / 2, a / 2, 0.0], axis=1))
hop = np.zeros_like(x)
hop[neighbor] = -x[neighbor]
start = relaxed.system.with_columns(positions=x + hop / 20)

energies = []


def record(step, system, energy, curvature, max_force):
    energies.append(energy)


saddle = dimer(start, potential, mode=hop, max_force=1e-4, callback=record)
print(f"{saddle.energy - relaxed.energy:.3f} eV after {saddle.steps} steps")
# 109 步后 0.551 eV
print(f"curvature {saddle.curvature:.2f} eV/Å²")  # 曲率 -1.08 eV/Å²

with plot.style():
    fig, ax = plot.figure("single", 70)
    ax.plot(np.arange(1, len(energies) + 1), np.array(energies) - relaxed.energy)
    ax.set_xlabel("Step")
    ax.set_ylabel("Energy above the minimum (eV)")
    plot.save(fig, "images/dimer", formats=("png",))
```

![二聚体搜索过程中的能量](images/dimer.png)

*搜索过程中的能量，从被推动的近邻到鞍点，它在那里从同时与其位点和空位点相邻的四个原子之间挤过：用 Zhou 的 EAM 为 0.551 eV，即同一跳跃的 [nudged elastic band](neb.md) 势垒。二聚体先沿自身方向向上走（那里能量向上弯曲），然后沿自身爬升、在垂直方向弛豫。*

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 起始构型，通常是位移了一些原子的极小点；须有 `mass` 或 `element` 列；`movable` 列（(N, 3) bool）在为 False 的方向上使原子保持静止 |
| `calculator` | `Calculator` | | | 计算能量和力 |
| `mode` | (N, 3) float64 | `None` | | 二聚体的起始方向，长度任意；离开极小点的位移是个好选择；默认由 `seed` 给出随机方向 |
| `seed` | int32 | 0 | | 起始随机方向的种子 |
| `separation` | float64 | 0.01 | Å | 二聚体中心与远端像点的距离 |
| `max_force` | float64 | 0.01 | eV/Å | 原子上的力都不超过它且沿二聚体的曲率为负时收敛 |
| `max_steps` | int32 | 1000 | | 最大步数 |
| `max_step` | float64 | 0.1 | Å | 一步中原子沿 x、y 或 z 至多移动这么远；曲率为正处每步移动这么远 |
| `timestep` | float64 | 0.001 | ps | FIRE 动力学的初始时间步长 |
| `turns` | int32 | 4 | | 每步中二聚体最多转动次数，每次再算一次力 |
| `callback` | callable | `None` | | 每步之后以 `callback(step, system, energy, curvature, max_force)` 调用，二聚体中心作为 `System`；返回 True 则停止 |
| `log` | str、路径或流 | `None` | | 把搜索写入该文件（覆盖）或该流，同[分子动力学的日志](records.md#log)：先是表头，然后每 `log_every` 步和最后一步写 `step`、`max_force` (eV/Å)、`energy` (eV)、`curvature` (eV/Å²)、`turns` 和 `wall` (s)，最后说明如何结束 |
| `log_every` | int32 | 10 | | 每隔这么多步向日志写一行 |

它返回 `DimerResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 最后的构型，收敛时在鞍点上，带计算器的 `forces` 列和 `info` 中的 `energy` |
| `energy` | float64 | 它的能量（eV） |
| `mode` | (N, 3) float64 | 二聚体方向，单位长度：能量曲率最低的方向，鞍点沿它是极大点 |
| `curvature` | float64 | 能量沿 `mode` 的曲率（eV/Å²）；鞍点处为负 |
| `converged` | bool | 是否原子上的力都不超过 `max_force` 且曲率为负 |
| `steps` | int32 | 已走步数 |
| `max_force` | float64 | 原子上的最大力（eV/Å） |
| `computations` | int32 | 二聚体中心和远端像点的能量和力的计算次数 |

## 二聚体 { #the-dimer }

二聚体是相距 `separation` 的两个像点：中心即原子所在处，远端像点沿其方向。根据两者上的力，它转向能量向上弯曲最缓或向下弯曲最陡的方向，即最低曲率方向：每次转动在一个试探角再计算一次远端像点，并把曲率拟合为角度的函数 ([Heyden et al. 2005](../reference/references.md#heyden2005))，每次转动与之前的转动共轭。然后中心移动一步。沿二聚体的曲率为正时（仍在极小点的势阱中），它沿二聚体向上走 `max_step`。曲率为负（越过拐点）时，它按 FIRE 运动，力沿二聚体的部分反向：沿二聚体向上、其他方向向下，走到不受力处，即沿二聚体为极大、垂直方向为极小的点。在该鞍点处二聚体再转一次，同时计算一个近端像点，使其方向和曲率即鞍点处的值，精确到间距的二阶。

二聚体找到离起点最近、沿其初始方向的鞍点。沿离开极小点的位移出发（如上面的跳跃），它找到该事件的鞍点。从缺陷附近原子的随机推动出发，每次搜索找到一条出路，未知邻居状态的事件就是这样找到的，也就是 [`find_events`](kinetic-monte-carlo.md) 自动做的：

```python
# 空位周围的十二个原子，各随机推动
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

每次推动都导致一个近邻跳入空位，四次搜索中有三个不同的近邻。多次搜索可能找到同一鞍点；`energy`、位置和 `mode` 与之前找到的匹配的鞍点是同一事件。

较小的 `separation` 给出更精确的曲率和方向，误差按其平方减小，直到力的舍入占主导。每步计算一次中心，每次转动再算一次，至多 `turns` 次；上面的搜索在 109 步中计算了 461 次。用 `movable` 固定的原子（如大盒子中远离缺陷的原子）不参与二聚体，停在原处。

当 `separation`、`max_force`、`max_step` 或 `timestep` 不为正，`max_steps` 为负，`turns` 或 `log_every` 不是正整数，`mode` 形状不对、非有限或在原子可移动方向上没有分量，计算器不计算能量和力，或 `log` 无法写入时，`dimer` 抛出 `InvalidParameter`；体系既没有质量也没有元素时抛出 [`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty)；能量或力不是有限数时抛出 [`CalculationFailed`](../reference/api/utilities.md#mdapy.errors.CalculationFailed)。

!!! quote "请引用"
    [Henkelman and Jónsson (1999)](../reference/references.md#henkelman1999)，转动引用 [Heyden et al. (2005)](../reference/references.md#heyden2005)。

<!-- translated from cb071df71889 -->
