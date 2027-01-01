# 力偏置蒙特卡洛

<p class="runs-on" markdown>**运行环境** CPU 和 [GPU](gpu.md)，使用任何不带磁矩的势函数</p>

力偏置蒙特卡洛（force-bias Monte Carlo）每次同时移动所有原子。每个原子移动的距离是随机的，顺着受力方向的可能性大于逆着受力方向。所有移动都被接受，计算中没有时间步长，也没有速度。移动足够多次以后，原子在你指定的温度下达到平衡。如果只想让结构在某个温度下弛豫、混合，不关心中间经过了什么，就可以用这种方法，例如在[薄膜生长](#between-the-steps-of-molecular-dynamics)时，用在前后两个原子到达之间。它由 [Mees 等 (2012)](../reference/references.md#mees2012) 提出，MDAPY 采用 [Bal 和 Neyts (2014)](../reference/references.md#bal2014) 的形式，文献中常称为 tfMC。

移动一次要计算一次力，代价与分子动力学（MD）的一步相同。下面的例子让铜从完美晶体升温到 300 K：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation.monte_carlo import force_bias_monte_carlo
from mdapy.visualization import plot

potential = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(4, 4, 4))  # 256 个原子

result = force_bias_monte_carlo(
    crystal, potential, temperature=300.0, moves=2000, max_move=0.05, seed=1
)
result.system  # 最后一次移动后的原子
result.records["energy"]  # 从 -906.2 eV 升到约 -896 eV，然后涨落
result.records["sampled_temperature"][5:].mean()  # 316 K
```

`max_move` 是原子在一次移动中沿 x、y 或 z 最多能走的距离，单位 Å。只有这个参数需要你来选。

## 选择最大移动距离 { #choosing-the-largest-move }

移动距离越长，结构变化越快，但实际采样的**温度会高于你指定的温度**。高出的部分至少随 `max_move` 的平方增大。温度越低，原子振动越小，高出的比例就越大。因此 MDAPY 会根据受力算出实际采样的温度，记录为 `sampled_temperature`。

选择 `max_move` 时，用几个不同的值各移动几百次，读出 `sampled_temperature`，再取偏差可以接受的最大值：

```python
def excess(temperature, max_move):
    result = force_bias_monte_carlo(
        crystal, potential, temperature=temperature, moves=1000, max_move=max_move,
        record_every=10, seed=1,
    )  # fmt: skip
    # 前一半是晶体升温的过程，不计入
    sampled = result.records["sampled_temperature"][50:].mean()
    return 100 * (sampled / temperature - 1)


lengths = np.array([0.05, 0.1, 0.15, 0.2, 0.25])
with plot.style():
    fig, ax = plot.figure("single", 70)
    for temperature, mark in ((300.0, "o-"), (1000.0, "s-")):
        too_hot = [excess(temperature, length) for length in lengths]
        # 300 K 时为 5、23、57、120 和 223 %；1000 K 时为 2、7、17、32 和 55 %
        ax.plot(lengths, too_hot, mark, label=f"{temperature:.0f} K")
    ax.set_xlabel("Largest move (Å)")
    ax.set_ylabel("Excess temperature (%)")
    ax.set_yscale("log")
    ax.legend()
    plot.save(fig, "images/force-bias", formats=("png",))
```

![高出的温度随最大移动距离的变化](images/force-bias.png)

*铜在五种最大移动距离下的采样温度，纵轴是它比指定温度高出的百分比。*

!!! warning "常用的取值在室温附近偏热"
    常见的建议是把最大移动距离取为近邻距离的 5 到 10 %。对铜来说就是 0.13 到 0.26 Å。在 300 K 下这样移动，晶体的势能会比该温度下应有的值高 40 到 265 %，见下表。

下表把采样温度与直接测量的结果作比较。表中列出 256 个铜原子的平均势能，以完美晶体为零点，并与同一温度下分子动力学的势能相比：

| 温度 | `max_move` | 能量偏差 | `sampled_temperature` 的偏差 |
|---|---|---|---|
| 300 K | 0.05 Å | 5.3 ± 0.1 % | 5.4 % |
| 300 K | 0.1 Å | 23.0 ± 0.1 % | 22.8 % |
| 300 K | 0.128 Å | 40.4 ± 0.2 % | 39.5 % |
| 300 K | 0.255 Å | 265.3 ± 0.4 % | 235.5 % |
| 1000 K | 0.05 Å | 1.5 ± 0.1 % | 1.7 % |
| 1000 K | 0.1 Å | 6.8 ± 0.1 % | 7.1 % |
| 1000 K | 0.128 Å | 11.4 ± 0.1 % | 11.9 % |
| 1000 K | 0.255 Å | 56.8 ± 0.2 % | 58.9 % |

误差为标准误差。分子动力学的时间步长取 1 fs，因为取 4 fs 时，它自己的能量就偏高 0.3 到 0.5 %。能量偏差不超过 40 % 时，采样温度反映的偏差准确到 1 个百分点以内。能量偏差为 265 % 时，采样温度反映的偏差偏小，但仍能看出移动距离太长。

`sampled_temperature` 有以下限制：

- 它适用于**接近平衡**的固体，即原子在各自的位置附近振动。
- **弛豫过程中它没有意义。** 在刚被撞击的区域，或者离能量极小很远的结构中，力很大是别的原因造成的，与移动距离无关。
- 在液体中没有测试过。飞行中的原子不受力，也不适用。
- 它只说明移动距离是否足够短，不说明移动次数是否足够多。要检查能量是否不再漂移，可能的话再从两个不同的结构出发作对比。

## 在分子动力学的步与步之间 { #between-the-steps-of-molecular-dynamics }

`ForceBias` 是[分子动力学](running.md)的[控制项](controls.md)，每隔若干步做一轮这样的移动。薄膜生长时，前后两个原子到达的间隔很短，来不及弛豫，这些移动可以补上一部分：[`Deposit`](deposition.md) 让原子到达，分子动力学模拟撞击的过程，然后由这些移动让表面弛豫。

下面的例子中两者的 `every` 相同，所以每个原子有 500 步的时间落到表面，然后才开始移动。固定层和热浴层不参与移动：

```python
import mdapy
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Deposit, ForceBias, Hold, Langevin

slab = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 3))
matrix = slab.box.matrix.copy()
matrix[2, 2] = 24.0  # 表面上方是真空
slab = slab.with_box(mdapy.Box(matrix, pbc=(True, True, False)))
z = slab["positions"][:, 2]
bottom, middle = z < 1.0, (z > 1.0) & (z < 5.0)

arrivals = Deposit("Cu", every=500, energy=0.25, seed=1)
moves = ForceBias(
    every=500, moves=100, max_move=0.05, temperature=300.0,
    mask=~(bottom | middle), seed=1, name="moves",
)  # fmt: skip
layers = [Hold(bottom), Langevin(middle, 300.0, seed=1)]

with MolecularDynamics(slab, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(10_000, thermo=500, controls=[*layers, arrivals, moves])
    md.thermo["moves_sampled_temperature"]  # 311 到 315 K
    md.thermo["moves_energy"][-1]  # 所有移动增加的能量，单位 eV
```

`ForceBias(*, every, moves, max_move, temperature=None, mask=None, seed=None, name=None)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `every` | int32 | | | 两轮移动之间的步数，移动在一步结束时进行 |
| `moves` | int32 | | | 每轮移动的次数 |
| `max_move` | float64 | | Å | 最轻的原子沿一个轴的最大移动距离，[见上文](#choosing-the-largest-move)。`Deposit` 或 `ChangeElements` 可能带来的元素也计算在内 |
| `temperature` | float64 或 (float64, float64) | `None` | K | 移动的温度，或者模拟开始和结束时的温度。默认采用 `"nvt"` 或 `"npt"` 恒温器的温度，变温时也跟着变；`"nve"` 和 `"nph"` 必须指定 |
| `mask` | (N,) bool | `None` | | 参与移动的原子，默认为全部。后来到达的原子总是参与 |
| `seed` | int32 | `None` | | 随机数种子，必须是正数；`None` 表示每次都不同。几段模拟用同一个种子时，会接着用[同一个随机数序列](ensembles.md#seeds-over-several-runs) |
| `name` | str | `None` | | 设了名称时，`thermo` 记录 `<name>_energy`（eV），即这段模拟开始以来移动所增加的势能，以及 `<name>_sampled_temperature`（K），即最近一轮的采样温度 |

- **一轮的代价。** 每次移动计算一次力，所以移动 100 次的代价与模拟 100 步相同。
- **速度和时间。** 两者都不变。平衡时速度与位置无关，所以动力学可以带着原来的速度，从新的位置继续。
- **热量交换。** 这些移动相当于一个热浴。在 `"nve"` 中，它们先让原子的位置达到采样温度，速度随后也达到，总能量不再守恒。
- **飞行中的原子。** 不受力的原子随机移动，一轮中沿每个轴大约移动 `max_move * sqrt(moves / 6)`，速度不变。
- **固定的原子。** `Hold` 和 `Move` 的原子，以及 `movable` 列设为 False 的方向，都不受影响。
- **与 `SwapAtoms` 和 `ChangeElements` 同用。** 三者在同一步进行时，先交换原子，再改变元素，最后移动。原子变成另一种元素以后，最大移动距离按新的质量计算。
- **不能同用的功能。** `ForceBias` 需要 MDAPY 自带的分子动力学，可以在一个或[多个进程](processes.md)上运行。它不能与 `beads`、磁矩、`"nphug"`、`"msst"`、`Switch`、`Wall`、`TwoTemperature`、[`thermal_conductivity`](../properties/thermal-conductivity.md) 的热场或 `ElectronicStopping` 同用。级联碰撞中如果用了电子阻止，要在之后让晶体弛豫，请在第二段模拟中再做这些移动，或者用 `force_bias_monte_carlo`。在 LAMMPS 中，可以用 `md.command` 定义它自己的 `fix tfmc`，该命令属于 MC 包。

## 没有时间 { #no-time }

这些移动不代表真实的时间演化，MDAPY 也不给它们指定时间。[Bal 和 Neyts (2014)](../reference/references.md#bal2014) 表明，一次移动能让一个过程前进多少，取决于是什么过程。用这些移动到达某个状态；想知道需要多长时间，请用分子动力学或[动力学蒙特卡洛](kinetic-monte-carlo.md)。这种方法是否比分子动力学更快达到平衡，也因体系而异，请用自己的体系比较两者。

## 在 GPU 上运行 { #on-the-gpu }

使用 MDAPY [在 GPU 上](gpu.md)的势函数时，例如 `EAM.zhou(["Cu"], device="cuda")`，整个移动都在 GPU 上完成。种子相同时，CPU 和 GPU 产生的随机数相同。两者的结果起初只相差力的舍入误差，移动很多次以后逐渐分开，就像两段分子动力学模拟那样。平均值是一样的。

## 参数 { #parameters }

`force_bias_monte_carlo(system, calculator, *, temperature, moves, max_move, mask=None, record_every=100, seed=0, log=None, progress=None, cancel=None)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 原子，要有 `mass` 或 `element` 列；`movable` 列是 (N, 3) bool，原子在设为 False 的方向上保持不动 |
| `calculator` | `Calculator` | | | 任何能计算能量和力的势函数 |
| `temperature` | float64 | | K | 温度，必须是正数 |
| `moves` | int64 | | | 移动的次数，每次移动所有原子 |
| `max_move` | float64 | | Å | 最轻的原子沿 x、y 或 z 的最大移动距离。质量为 m 的原子最多移动 `max_move * (m_min / m) ** 0.25` |
| `mask` | (N,) bool | `None` | | 参与移动的原子，默认为全部 |
| `record_every` | int64 | 100 | | 两次记录之间移动的次数 |
| `seed` | int64 | 0 | | 随机数种子，不能是负数。种子相同时，无论用多少线程，移动都相同 |
| `log` | str、路径或流 | `None` | | 写入每条记录的文件或流；已有的文件会被覆盖 |
| `progress` | 可调用对象 | `None` | | 以 `progress(done, total)` 的形式调用，参数是移动的次数 |
| `cancel` | `CancelToken` | `None` | | 停止计算，随后抛出 `Cancelled` |

盒子不变。要让盒子膨胀，请在带[恒压器](ensembles.md)的模拟中使用 `ForceBias`。

## 结果 { #results }

`force_bias_monte_carlo` 返回 `ForceBiasResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 最后一次移动后的原子，`info` 中有它们的 `energy`，`image` 列是原子跨过的周期镜像。速度保持原样 |
| `records` | `polars.DataFrame` | 开始时一行，之后每移动 `record_every` 次一行，最后一次也有一行：`moves`（int64）、`energy`（float64，eV）和 `sampled_temperature`（float64，K） |

各个原子的移动互相独立，所以质心会漂移。把位置与参考结构比较时，要先减去平均位移。

## 错误 { #errors }

参数超出范围、势函数不能计算力或带有磁矩、没有原子可以移动时，`force_bias_monte_carlo` 抛出 `InvalidParameter`。体系既没有质量也没有元素时抛出 `MissingProperty`，能量或力不是有限值时抛出 `CalculationFailed`，取消计算时抛出 `Cancelled`。

参数超出范围时，`ForceBias` 抛出 `InvalidParameter`。遇到[不能与 `ForceBias` 同用的功能](#between-the-steps-of-molecular-dynamics)时，`run` 和 `iterate` 抛出该异常。

## 方法 { #the-method }

**一次移动。** 原子沿某个轴受力 $F$ 时，沿这个轴移动 $\xi D$，其中 $D$ 是它的最大移动距离，$\xi$ 在 −1 和 1 之间。设 $\gamma = F D / 2 k_\mathrm{B} T$，$\xi$ 的概率密度为

$$
p(\xi) = \frac{e^{\gamma (2\xi + 1)} - e^{-\gamma}}{e^{\gamma} - e^{-\gamma}} \quad (\xi < 0),
\qquad
p(\xi) = \frac{e^{\gamma} - e^{\gamma (2\xi - 1)}}{e^{\gamma} - e^{-\gamma}} \quad (\xi > 0).
$$

不受力时，它是以零为中心的三角形。受力很大时，几乎所有移动都沿着力的方向。MDAPY 用两个随机数直接抽取 $\xi$，没有舍弃，无论力有多大都适用。

**平衡。** 把宽度为 $D$ 的窗口随机放在原子上，再在窗口内按恒定力的 Boltzmann 权重抽取新位置，得到的是同一个概率密度。因此在恒定的力下，无论 $D$ 多大，这些移动都严格保持 Boltzmann 分布。在晶体中，力在移动的途中会变化，误差就来自这里。所有移动都被接受，所以误差得不到修正。

**误差。** 对于做简谐振动的原子，如果最大移动距离为 $D$，势能偏高的比例为

$$
\varepsilon \approx \frac{1}{15} \left( \frac{D}{\sigma} \right)^2 ,
$$

其中 $\sigma$ 是热振动的宽度，等于 $\sqrt{k_\mathrm{B} T / k}$；$k$ 是其他原子不动、只移动这一个原子时的刚度。$D / \sigma$ 的更高阶项会让误差更大。

**采样温度。** 在简谐晶体中，$\langle F^2 \rangle$ 等于 $k$ 乘以 $k_\mathrm{B} T (1 + \varepsilon)$。MDAPY 对参与移动的原子和轴取平均，

$$
S = \frac{1}{15} \left\langle \left( \frac{F D}{k_\mathrm{B} T} \right)^2 \right\rangle
= \varepsilon (1 + \varepsilon), \qquad
T_\mathrm{s} = T (1 + \varepsilon) = \frac{T}{2} \left( 1 + \sqrt{1 + 4 S} \right) ,
$$

所以既不需要知道 $k$，也不需要另做一次模拟。

!!! quote "请引用"
    [Mees 等 (2012)](../reference/references.md#mees2012) 和 [Bal 和 Neyts (2014)](../reference/references.md#bal2014)。

<!-- translated from 29ad2700e0dc -->
