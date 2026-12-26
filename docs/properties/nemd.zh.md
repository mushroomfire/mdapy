# NEMD 热导率

<p class="runs-on" markdown>**运行环境** CPU · [GPU](../simulation/gpu.md)（势函数在 GPU 上时） · [LAMMPS](../simulation/in-lammps.md)</p>

`nemd` 像实验测量那样计算晶体的热导率（非平衡分子动力学，NEMD）。高温热浴和低温热浴使热量流过两者之间的晶体，热导率等于热流除以由此形成的温度梯度。这种方法适用于任何势函数，还能给出热导率怎样依赖于晶体的长度。

!!! warning "只适用于晶体"
    热浴作用于开始时位于其薄层中的原子。在液体中，这些原子会扩散离开，结果没有意义。在液态氩和液态硅中，得到的值是正确值的四倍。对液体请使用 [Green–Kubo](green-kubo.md)，或使用 `convective=True` 的 [HNEMD](hnemd.md)。

下面以 40 K 的固态氩为例，盒子长 8.4 nm，宽 4.2 nm，两个热浴的温度为 45 K 和 35 K：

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

共 302 500 步，即 1.2 ns，在 8 个核上需要 8 分钟。绘制沿盒子的温度和热浴交换的热量，检查温度是否线性变化、热流是否稳定：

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

![低温热浴与高温热浴之间固态氩各薄层的温度，以及热浴交换的热量](images/nemd.png)

*a：沿盒子各薄层的温度。低温热浴在盒子两端，高温热浴在中间。两者之间温度线性变化，两侧都是 0.11 K/Å。直线是对热浴及其相邻薄层以外的所有薄层的拟合；热浴及其相邻薄层偏离直线 0.1 到 0.3 K。b：测量期间高温热浴放出的热量和低温热浴吸收的热量。两者以相同的恒定速率 0.152 eV/ps 增长，说明经过 200 ps 的 `relaxation` 后，热流已经稳定。*

热量从高温热浴向两个方向流出，因此热流等于该速率除以盒子横截面积的两倍。

## 参数 { #parameters }

`nemd(system, potential, temperature, *, difference=None, axis=2, bins=20, damping=0.1, timestep=0.001, equilibration=10000, relaxation=50000, production=200000, every=100, blocks=5, seed=1, progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 晶体，带有 `element` 列，盒子沿 `axis` 周期且较长。盒子保持不变，因此必须采用该温度下的尺寸 |
| `potential` | `Calculator` | | | 任意能给出能量和力的计算器。动力学在 MDAPY 中运行，可以在 CPU 或 GPU 上；用 [LAMMPS 计算器](../simulation/potentials/lammps.md)时在 LAMMPS 中运行 |
| `temperature` | float64 | | K | 两个热浴的平均温度 |
| `difference` | float64 | `temperature` 的五分之一 | K | 高温热浴比低温热浴高多少 |
| `axis` | int32 | 2 | | 热量沿哪个盒子矢量流动 |
| `bins` | int32 | 20 | | 沿 `axis` 把盒子分成多少个薄层，为不小于 10 的偶数 |
| `damping` | float64 | 0.1 | ps | 热浴的阻尼时间，热浴是 [`Langevin`](../simulation/controls.md) 恒温器 |
| `timestep` | float64 | 0.001 | ps | 时间步长 |
| `equilibration` | int32 | 10000 | | 使整个晶体达到给定温度的步数 |
| `relaxation` | int32 | 50000 | | 测量之前有热浴的步数，在此期间热流趋于稳定 |
| `production` | int32 | 200000 | | 测量的步数 |
| `every` | int32 | 100 | | 每隔多少步记录一次温度和热量 |
| `blocks` | int32 | 5 | | 为估计误差，把测量分成多少段，至少 2 段 |
| `seed` | int32 | 1 | | 初始速度和热浴的随机数种子 |
| `progress` | callable | `None` | | 以 `progress(done, total)` 的形式调用，参数是已运行的步数和总步数 |
| `cancel` | `CancelToken` | `None` | | 停止计算，并抛出 `Cancelled` |

**薄层。** 沿轴的第一个薄层是低温热浴，中间的薄层是高温热浴，其他所有原子的运动都不加恒温器。每个薄层包含哪些原子在开始时确定，之后不变，热浴和温度的计算都是如此。这样，热浴中的原子振动越过薄层边缘时，不会改变相邻薄层的温度。

**温差。** 只要热浴之间的温度仍然线性变化，`difference` 越大，误差越小。

### 盒子的长度 { #the-length-of-the-box }

自由程超过热浴间距的声子不能走完全程，携带的热量比在大晶体中少，因此热导率随盒子长度增大。对 40 K 的固态氩，盒子宽 4.2 nm，在 GPU 上三次 1 ns 运行的平均值为：

| 长度 | κ (W/(m K)) |
|---|---|
| 4.2 nm | 0.40 ± 0.01 |
| 8.4 nm | 0.58 ± 0.01 |
| 16.9 nm | 0.69 ± 0.02 |
| 33.8 nm | 0.76 ± 0.02 |

要得到大晶体的值，可以绘制 1/κ 随 1/L 的变化，再把直线外推到 1/L = 0。这里得到 0.90 ± 0.03 W/(m K)。

由各段得到的单次运行的误差（这里为 0.015 到 0.025 W/(m K)）与各次运行之间的离散程度一致。8.4 nm 的三次运行给出 0.566 到 0.597 W/(m K)，上面的示例给出 0.602 W/(m K)。请用不同的种子多次运行并取平均。[Green–Kubo](green-kubo.md) 和 [HNEMD](hnemd.md) 不需要这种外推。

## 结果 { #results }

`nemd` 返回 `NEMD`。所有数组都只读。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperature` | float64 | K | 测量期间所有原子的平均温度 |
| `kappa` | float64 | W/(m K) | 沿轴的热导率 |
| `error` | float64 | W/(m K) | 热导率的标准误差，由各段得到 |
| `flux` | float64 | eV/(ps Å²) | 流过盒子每一半的热流 |
| `gradient` | float64 | K/Å | 温度梯度，取两半的平均 |
| `positions` | (B,) float64 | Å | 开始时每个薄层中的原子沿轴的平均位置 |
| `temperatures` | (B,) float64 | K | 每个薄层中原子的平均温度 |
| `times` | (S,) float64 | ps | 测量中每次记录的时间，从 0 开始 |
| `hot`、`cold` | (S,) float64 | eV | 从测量开始起，高温热浴和低温热浴放出的热量。低温热浴的值变为负数 |
| `length` | float64 | Å | 盒子在垂直于薄层方向上的长度 |
| `area` | float64 | Å² | 薄层的面积 |

## 错误 { #errors }

以下情况 `nemd` 抛出 `InvalidParameter`：

- 盒子沿该轴不是周期的，或 `axis` 不是 0、1 或 2；
- 温度不为正，或 `difference` 不在零与温度的两倍之间；
- `bins` 为奇数或小于 10，或某个薄层没有原子；
- 某个步数、`damping` 或 `seed` 不为正；
- `blocks` 小于 2，或每段的记录少于两次；
- `potential` 不是计算器。

它还会抛出 [`MolecularDynamics`](../simulation/running.md) 的错误；取消计算时抛出 `Cancelled`。

## 定义 { #definition }

流过盒子每一半的热流为

$$
J = \frac{1}{2A}\,\frac{1}{2}\left(\frac{dQ_\mathrm{hot}}{dt} - \frac{dQ_\mathrm{cold}}{dt}\right),
$$

其中 $A$ 是薄层的面积，$Q_\mathrm{hot}$ 和 $Q_\mathrm{cold}$ 是两个热浴放出的热量，它们的斜率在整个测量期间拟合得到。热导率为 $\kappa = J / |dT/dz|$。梯度 $dT/dz$ 是两半中温度斜率的平均值，不计热浴及其相邻的薄层。含 $N$ 个原子的薄层的温度为 $\sum_i m_i v_i^2 / (3 N k_B)$，其中 $m_i$ 和 $v_i$ 是其中原子的质量和速度，$k_B$ 是 Boltzmann 常数。

<!-- translated from 26e217d85b6c -->
