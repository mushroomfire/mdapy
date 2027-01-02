# 自由能势垒

温度高时，原子振动得很厉害，跳跃的势垒和势垒附近的振动都与 0 K 时不同。`mdapy.properties.transport.free_energy_barrier(path, calculator, temperature)` 计算某个温度下两个状态之间沿路径的自由能，以及事件发生的速率，不作任何简谐近似。温度低时用 [`vineyard_rate`](transition-rates.md)，它的计算量小得多。但是晶体受热膨胀以后，它的结果可能差几个数量级，静止的初态甚至可能不稳定。

先要准备两样东西：用 [`neb`](neb.md) 在 0 K 下找到的路径，以及这个温度下的盒子大小，后者用一段短的恒压模拟得到。下面以 700 K 时铜里的一个空位为例：

```python
import numpy as np
import mdapy as mp
from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators import EAM
from mdapy.properties.transport import free_energy_barrier
from mdapy.simulation import MolecularDynamics, minimize, neb

copper = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=3)

# 原子 0 处是空位，它沿 [011] 的近邻跳进来
positions = crystal["positions"]
neighbor = np.argmin(np.linalg.norm(positions - positions[0] - [0, 1.81, 1.81], axis=1))
jumped = positions.copy()
jumped[neighbor] = positions[0]
first = add_vacancies(crystal, atoms=[0])
second = add_vacancies(crystal.with_columns(positions=jumped), atoms=[0])
first = minimize(first, copper, max_force=1e-4).system
second = minimize(second, copper, max_force=1e-4).system
path = neb(first, second, copper, images=7)
path.barrier  # eV，0 K 时为 0.55

# 700 K 时的盒子，由零压强下的模拟得到
with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(1400.0, seed=1)
    md.run(5000, ensemble="npt", temperature=700.0, pressure=0.0, thermo=10)
    volume = md.thermo["volume"][200:].mean()
box = mp.Box(np.cbrt(volume))

result = free_energy_barrier(
    path, copper, 700.0, box=box, planes=11, time=10.0, recrossing=50
)
result.barrier, result.barrier_error  # eV，0.33 和 0.01
result.rate, result.rate_error  # 1/s，4.4e9 和 0.8e9，这是十二种跳跃中的一种
```

为了在一分钟内运行完，例子用的盒子小，平均的时间也短。要发表的结果应该用更大的晶胞，并采用默认设置或更长的时间。

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    x, f, error = result.distances, result.free_energy, result.free_energy_error
    ax.fill_between(x, f - error, f + error, alpha=0.3, lw=0)
    ax.plot(x, f, label="free energy, 700 K")
    x, energy = path.profile()
    ax.plot(x, energy - energy[0], "--", label="energy, 0 K")
    ax.set_xlabel("distance along the path (Å)")
    ax.set_ylabel("energy (eV)")
    ax.legend()
    plot.save(fig, "images/free-energy-barrier", formats=("png",))
```

![铜中空位跳跃过程的自由能](images/free-energy-barrier.png)

*700 K 时铜中空位跳跃过程的自由能，色带是标准误差，虚线是同一条路径在 0 K 时的能量。晶体膨胀和原子振动使势垒从 0.55 eV 降到约 0.33 eV。*

!!! warning "直接用 `rate`，不要把势垒和尝试频率相乘"
    `barrier` 是自由能，已经包含了振动的贡献。不要把它代入 ν<sub>0</sub> exp(−F / k<sub>B</sub>T)，再配上 `vineyard_rate` 算出的尝试频率或估计的 10 THz：这样会把振动熵算两次。它的数值还与经过初态的那个平面有关，而速率与平面无关，完整的答案就是 `rate`。

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `path` | `NEBResult` 或 `System` 序列 | | `neb` 得到的路径，或者按顺序排列的 3 个或更多像点，第一个是初态。它们的盒子必须相同，并且有 `element` 或 `mass` 列。`movable` 列固定的分量保持不动 |
| `calculator` | `Calculator` | | 计算能量和力。力可以在 GPU 上算，时间积分在 CPU 上做 |
| `temperature` | float64 | | 单位 K |
| `box` | `Box` | `None` | 该温度下的盒子，路径会随之应变到这个盒子里。不给时保持路径原来的盒子 |
| `planes` | int32 | 20 | 计算平均力的平面数，这些平面横切路径 |
| `time` | float64 | 40.0 | 每个平面上求平均的时间，单位 ps。另有五段初态的模拟，每段也是这么长 |
| `recrossing` | int32 | 200 | 跟踪多少次越过最高点的轨迹，看其中哪些真是事件。设为 0 时，`rate` 是过渡态理论的速率，偏高 |
| `tube` | float64 | `None` | 原子离它在路径上的位置最远多少，单位 Å。默认是最近的两个原子间距的一半：再远，原子就到了相邻的位置，体系已经是另一个状态 |
| `timestep` | float64 | 0.002 | 时间步长，单位 ps |
| `seed` | int32 | 0 | 随机数种子 |
| `log` | 路径或流 | `None` | 每个平面写一行，最后写结果 |
| `progress`、`cancel` | | `None` | 见[并行](../structures/parallelism.md) |
| `comm` | mpi4py 的通信器 | `None` | 分担这些平面的进程，默认是 MPI 启动的全部进程。结果与进程数无关 |

路径不必在该温度下重新弛豫。只要经过同一个山口，用哪条路径结果都一样。把 0 K 的路径放进膨胀后的盒子就很合适，因为静止的初态在这个盒子里可能不稳定。

## 结果 { #results }

`free_energy_barrier` 返回一个 `FreeEnergyBarrier`。误差都是标准误差。

| 属性 | 类型 | 含义 |
|---|---|---|
| `rate`、`rate_error` | float64 | 这一种事件的速率，单位 1/s |
| `barrier`、`barrier_error` | float64 | 最高点的自由能减去初态的自由能，单位 eV |
| `temperature` | float64 | 单位 K |
| `transition_state_rate` | float64 | 假设每次越过最高点都是事件时的速率，单位 1/s |
| `transmission`、`transmission_error` | float64 或 `None` | 越过最高点的轨迹中真正是事件的比例；`recrossing=0` 时为 `None` |
| `top` | float64 | 最高点所在平面沿路径的距离，单位 Å |
| `start_density`、`start_density_error` | float64 | 初态在其平面处的概率密度，单位 1/Å |
| `distances` | (M,) float64 | 沿路径的距离，单位 Å |
| `free_energy`、`free_energy_error` | (M,) float64 | `distances` 处的自由能减去初态的自由能，单位 eV |
| `energy` | (M,) float64 | 路径本身在 `distances` 处的势能，单位 eV |
| `planes` | (P,) float64 | 各平面沿路径的距离，单位 Å |
| `mean_force`、`mean_force_error` | (P,) float64 | 各平面处自由能的斜率，单位 eV/Å |
| `refused` | (P,) float64 | 每个平面上，会使原子离开管道的步所占的比例 |
| `tube` | float64 | 管道的半径，单位 Å |

等价事件的速率要相加。fcc 晶体中的空位可以跳到十二个近邻中的任意一个，所以它跳跃的频率是 `rate` 的十二倍。

如果两个状态等价，路径终点的自由能在误差范围内应该是零，可以用来检查结果。

下面几种情况 MDAPY 会发出警告：

- 超过 0.2 % 的步会使原子离开管道，通常是因为另一个原子也在跳。这时速率与 `tube` 有关，应该用两个值各算一次；
- 平均值变化太慢，`time` 不够长；
- 势垒低于 2 k<sub>B</sub>T，这时速率没有多大意义，应该改为在[分子动力学模拟](running.md)中数跳跃的次数；
- 越过最高点的轨迹中真正是事件的不到 30 %，说明路径离原子实际走的路很远；
- 从最高点出发的轨迹中，超过 5 % 在 4 ps 内没有到达任何一个状态。两个状态之间可能还有一个状态，例如某些 bcc 金属的势函数中，空位两个位置的正中间。这时应该只给到那个状态为止的路径。

这个函数只知道给它的那条路径。如果高温下事件以另一种方式发生，它发现不了。

## 错误 { #errors }

`free_energy_barrier` 会抛出

- `InvalidParameter`：参数无效；各像点的原子或盒子不同；原子既没有元素也没有质量；体系的周期方向少于两个，又没有固定的原子；计算器不能计算力，或者会改变磁矩；
- `CalculationFailed`：自由能的最高点在路径的一端；经过最高点的轨迹没有一条连接两个状态；或者力不是有限值；
- `Cancelled`：计算被取消。

## 定义 { #definition }

设 X(s) 是路径上长度为 s 处的位置，长度对所有原子计算，**n** 是路径的方向，**κ** = d**n**/ds 是它的曲率，**u** = **x** − X(s) 是原子的位移。在每个平面 **n** · **u** = 0 上，由该温度下的分子动力学得到自由能的斜率

$$
\frac{\mathrm{d}F}{\mathrm{d}s} =
\left\langle (\mathbf{n} \cdot \nabla V)\,(1 - \boldsymbol{\kappa} \cdot \mathbf{u}) \right\rangle_s ,
$$

其中 V 是势能（[Swinburne 和 Marinica 2018](../reference/references.md#swinburne2018)）。速率是

$$
k = \gamma \, \sqrt{\frac{k_\mathrm{B} T}{2 \pi} \sum_i \frac{n_i^2}{m_i}} \;\,
p(0) \, \exp\left(-\frac{F(s^*) - F(0)}{k_\mathrm{B} T}\right) .
$$

s\* 是原子越过次数最少的平面。p(0) 是初态在平面 s = 0 处的概率密度，即 `start_density`，由不受平面约束的分子动力学得到。γ 就是 `transmission`：从最高点的平面出发，沿时间向前和向后各算一条轨迹，如果它来自初态，并且不再越过这个平面就到达末态，就算一个事件（[Bennett 1977](../reference/references.md#bennett1977)）。温度低时，取 γ = 1，这个公式就变成[简谐过渡态理论](transition-rates.md#definition)的公式。

所有平均都在管道内进行：如果某一步会使原子离开管道，就不走这一步，并把速度反向。初态的模拟还不会越过最高点的平面。

!!! quote "请引用"
    [Swinburne 和 Marinica (2018)](../reference/references.md#swinburne2018)。

<!-- translated from d6b353e7f1f5 -->
