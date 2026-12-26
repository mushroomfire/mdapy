# NEMD 热导率

<p class="runs-on" markdown>**运行环境** CPU · [GPU](../simulation/gpu.md)（势函数在 GPU 上时） · [LAMMPS](../simulation/in-lammps.md)</p>

`mdapy.properties.transport.nemd(system, potential, temperature)` 由非平衡分子动力学（NEMD）给出晶体沿某盒子矢量的热导率：一个高温和一个低温 Langevin 热浴驱动热量在两者之间流过晶体，热导率等于热流除以它建立的温度梯度。它在 MDAPY 中运行（CPU 或 [GPU](../simulation/gpu.md)），[LAMMPS 计算器](../simulation/potentials/lammps.md)则在 LAMMPS 中运行；热浴是 [`Langevin`](../simulation/controls.md) 控制。热浴控制的是开始时处于其切片中的原子，各为一组：在液体中这些原子会漂出其切片，热导率就没有意义了。液体应采用 [Green–Kubo](green-kubo.md) 热导率或 `convective=True` 的 [HNEMD](hnemd.md)；在液态氩和液态硅中，NEMD 给出的值是上述方法结果的四倍。

40 K 下的固态氩，盒子长 8.4 nm、宽 4.2 nm，热浴为 45 和 35 K：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import LennardJones
from mdapy.properties.transport import nemd

argon = LennardJones({"Ar": (0.0104, 3.405)}, 8.5, shift=True)
crystal = build_crystal("fcc", 5.28, elements="Ar", repeat=(8, 8, 16))  # 4096 个原子

result = nemd(
    crystal,
    argon,
    40.0,
    difference=10.0,
    timestep=0.004,
    equilibration=2500,
    relaxation=50000,
    production=250000,
    every=50,
)
result  # NEMD(0.6024 ± 0.018 W/(m K) at 40.0055 K over 84.48 Å)
result.flux, result.gradient  # eV/(ps Å²) 和 K/Å
```

302 500 步（1.2 ns）在 MDAPY 中用 8 个核运行 8 分钟。各切片的温度，以及测量期间热浴交换的热量：

<!-- skip-test -->
```python
import numpy as np
from mdapy.visualization import plot

x, t = result.positions / 10, result.temperatures  # nm，K
half = len(t) // 2
with plot.style():
    fig, (a, b) = plot.figure("double", 60, ncols=2)
    a.plot(x, t, marker="o", markersize=4, lw=0)
    for part in (np.arange(2, half - 1), np.arange(half + 2, len(t) - 1)):
        line = np.polyfit(x[part], t[part], 1)
        a.plot(x[part], np.polyval(line, x[part]), color="0.5", lw=1)
    a.set(xlabel="Position along z (nm)", ylabel="Temperature (K)")
    time = result.times - result.times[0]
    b.plot(time, result.hot - result.hot[0], label="given by the hot bath")
    b.plot(time, -(result.cold - result.cold[0]), "--", label="taken by the cold bath")
    b.set(xlabel="Time of the measurement (ps)", ylabel="Heat (eV)")
    b.legend()
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/nemd", formats=("png",))
```

![低温与高温热浴之间固态氩各切片的温度，以及热浴交换的热量](images/nemd.png)

*a：低温热浴位于盒子两端、高温热浴位于中间；两者之间温度线性下降，两侧都是 0.11 K/Å，在热浴处有跳变，因为那里的原子被强制热化。直线是除紧邻热浴的切片外各切片的拟合，其斜率给出梯度；紧邻热浴的切片偏离这些直线 0.1 到 0.3 K，热浴两侧相同。每个点位于其切片原子的平均位置，切片含一到两个原子面，面间距 2.64 Å。b：高温热浴给出的热量与低温热浴取走的热量在整个测量中以同一速率 0.152 eV/ps 增长：经过 200 ps 的 `relaxation` 后，从测量开始即为稳态。热流等于该速率除以两倍的盒子截面，因为热量从高温热浴向两个方向流动。*

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 晶体，带 `element` 列，处在沿 `axis` 周期、具有该温度下尺寸、沿该轴较长的盒子中 |
| `potential` | `Calculator` | | | 相互作用：任何计算能量和力的计算器，在 MDAPY 中用 CPU 或 GPU，或在 LAMMPS 中 |
| `temperature` | float64 | | K | 平均温度 |
| `difference` | float64 | `temperature` 的五分之一 | K | 两个热浴的温差 |
| `axis` | int32 | 2 | | 热流所沿的盒子矢量 |
| `bins` | int32 | 20 | | 跨该矢量的切片数，偶数且至少 10 |
| `damping` | float64 | 0.1 | ps | 热浴的阻尼时间 |
| `timestep` | float64 | 0.001 | ps | 时间步长 |
| `equilibration` | int32 | 10000 | | 首先用 Nosé–Hoover 控温器在目标温度下运行的步数 |
| `relaxation` | int32 | 50000 | | 测量前加热浴运行以达到稳态的步数 |
| `production` | int32 | 200000 | | 测量步数 |
| `every` | int32 | 100 | | 温度和热量采样之间的步数 |
| `blocks` | int32 | 5 | | 测量中用于估计标准误差的分块数，至少 2 |
| `seed` | int32 | 1 | | 初始速度和热浴的随机数种子 |
| `progress` | callable | `None` | | 以 `progress(done, total)`（已运行步数）调用 |
| `cancel` | `CancelToken` | `None` | | 停止计算，计算抛出 `Cancelled` |

**盒子尺寸。** 比热浴间距长的声子无法像体相中那样携带热量：NEMD 的热导率随盒子长度增大而趋近体相值。对 40 K、宽 4.2 nm 的固态氩，每个长度在一块 GPU 上运行三次 1 ns，得到

| 长度 | κ (W/(m K)) |
|---|---|
| 4.2 nm | 0.40 ± 0.01 |
| 8.4 nm | 0.58 ± 0.01 |
| 16.9 nm | 0.69 ± 0.02 |
| 33.8 nm | 0.76 ± 0.02 |

1/κ 对 1/L 的直线在无限长度处达到 0.90 ± 0.03 W/(m K)。8.4 nm 的三次运行散布在 0.566 到 0.597 W/(m K)，上面那次在 CPU 上给出 0.602，与单次运行由分块得到的误差 0.015 到 0.025 W/(m K) 相容。应取不同种子运行的平均，并比较长度递增的盒子。[Green–Kubo 关系](green-kubo.md)和 [HNEMD](hnemd.md) 不需要这样的长度。

**切片和热浴。** 无论用于温度还是热浴，每个切片都是开始时处于其中的原子组：组不变，适用于原子停留在其切片中的晶体。沿轴的第一个切片中的原子是低温热浴，中间切片中的原子是高温热浴；其余在恒能量下运行。因此，热浴中振动越过其切片边界的原子不会计入相邻切片的温度；如果按每次采样时原子所在位置划分切片，它会加热或冷却相邻切片，且热浴一侧比另一侧更甚。`difference` 越大误差越小，只要梯度保持线性。

## 结果 { #results }

`nemd` 返回一个 `NEMD`；所有数组都是只读的。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperature` | float64 | K | 测量期间的平均温度 |
| `kappa` | float64 | W/(m K) | 沿轴的热导率 |
| `error` | float64 | W/(m K) | 其标准误差，由测量分块得到 |
| `flux` | float64 | eV/(ps Å²) | 通过盒子每一半的热流 |
| `gradient` | float64 | K/Å | 温度梯度，两半的平均 |
| `positions` | (B,) float64 | Å | 开始时各切片原子沿轴的平均位置 |
| `temperatures` | (B,) float64 | K | 各切片原子的平均温度 |
| `times` | (S,) float64 | ps | 测量中各记录的时间 |
| `hot`, `cold` | (S,) float64 | eV | 自测量开始起，高温热浴和低温热浴给出的热量，低温热浴的为负 |
| `length` | float64 | Å | 盒子垂直于切片方向的长度 |
| `area` | float64 | Å² | 切片面积 |

## 定义 { #definition }

单位时间、单位面积上热浴驱动通过盒子每一半的热量为

$$
J = \frac{1}{2A}\,\frac{1}{2}\left(\frac{dQ_\mathrm{hot}}{dt} - \frac{dQ_\mathrm{cold}}{dt}\right),
$$

其中 $A$ 为切片面积，$Q_\mathrm{hot}$ 和 $Q_\mathrm{cold}$ 为热浴给出的热量，其斜率在测量上拟合得到；热导率为 $\kappa = J / |dT/dz|$，$dT/dz$ 是两半中各切片温度斜率的平均，紧邻热浴的切片除外。含 $N$ 个原子的切片的温度为 $\sum_i m_i v_i^2 / (3 N k_B)$。

## 错误 { #errors }

当盒子沿轴不周期、温度不为正、温差不为正或不小于温度的两倍、轴不是 0、1 或 2、切片数为奇数或小于 10、切片中没有原子、步数或阻尼时间不为正、分块少于两个或每个分块少于两个样本、`potential` 不是计算器，以及出现 [`MolecularDynamics`](../simulation/running.md) 的错误时，`nemd` 抛出 `InvalidParameter`；被中止时抛出 `Cancelled`。

<!-- translated from 379cfa044675 -->
