# Peierls–Nabarro 模型

`peierls_nabarro` 给出在滑移面内扩展的直位错的位错芯，只需两个由小规模计算得到的输入：面内的滑移能和弹性常数。它给出芯宽或不全位错间距，以及使位错运动的应力的数量级。`gamma_surface` 给出[面内每种滑移](defect-energies.md)的能量。

!!! warning "Peierls 应力只是数量级"
    Peierls 能量和应力用于比较不同材料和位错特征，并不给出可以依赖的数值。它们随芯宽指数下降，并取决于弹性能离散化的形式（见[下文](#how-far-the-peierls-stress-goes)）。错排量和芯宽则几乎不受影响。要得到数值，应让位错[在原子晶体中](../examples/peierls-stress.md)运动。

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.defects import gamma_surface, peierls_nabarro

a, elastic = 3.5197, (243.9, 145.8, 123.9)  # 镍：Å 和 GPa，来自下面的势函数
axes = [(1, -1, 0), (1, 1, -2), (1, 1, 1)]
crystal = build_crystal("fcc", a, elements="Ni", orientation=axes, repeat=(1, 1, 4))
crystal = crystal.with_box(mp.Box(crystal.box.matrix, pbc=(True, True, False)))
surface = gamma_surface(crystal, EAM.zhou(["Ni"]), (12, 18))

# x 沿 [1-10]，y 沿 [11-2]，z 沿 [111]
burgers = [a / np.sqrt(2), 0, 0]
edge = peierls_nabarro(
    surface, burgers, [0, 1, 0], elastic, a / np.sqrt(8), orientation=axes
)
screw = peierls_nabarro(
    surface, burgers, [1, 0, 0], elastic, a * np.sqrt(6) / 4, orientation=axes
)
edge.width, screw.width  # Å，约 25.1 和 11.3：不全位错间距
screw.peierls_stress  # GPa，几 MPa
```

与弛豫原子的错排量对比，以及到下一行途中的应力：

```python
from mdapy.analysis import disregistry
from mdapy.build import dislocation_cylinder
from mdapy.simulation import minimize
from mdapy.visualization import plot

options = {"elements": "Ni", "dissociation": edge.width}
core = dislocation_cylinder("fcc edge", a, elastic, 50.0, **options)
perfect = dislocation_cylinder("fcc edge", a, elastic, 50.0, **options, displaced=False)
core = minimize(core, EAM.zhou(["Ni"]), max_force=1e-3).system
atoms = disregistry(core, perfect, [-a / np.sqrt(2), 0, 0])
atoms.width  # Å，约 25

with plot.style():
    fig, axs = plot.figure("double", ncols=2)
    plot.disregistry(edge, ax=axs[0], marker="", label="model")
    middle = np.interp(0.5, atoms.disregistry @ atoms.burgers / (a**2 / 2), atoms.x)
    part = atoms.disregistry @ atoms.burgers / (a**2 / 2)
    axs[0].plot(atoms.x - middle, part, "o", ms=2, label="atoms")
    axs[0].set(xlim=(-45, 45))
    axs[0].legend()
    axs[1].plot(screw.position, 1000 * screw.stress)
    axs[1].set(xlabel="position (Å)", ylabel="stress (MPa)")
    plot.save(fig, "images/peierls-nabarro", formats=("png",))
```

![镍中位错的 Peierls–Nabarro 模型](images/peierls-nabarro.png)

*左：镍刃位错跨滑移面的滑移量（以 Burgers 矢量为单位），模型与同一势函数下弛豫原子的对比。右：螺位错从一行原子到下一行途中束缚它的应力；其最大值即 Peierls 应力。*

## 参数 { #parameters }

`peierls_nabarro(fault, burgers, line, elastic, spacing, *, orientation=None, axis="z",
peierls=True)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `fault` | `GammaSurfaceResult` 或 `StackingFaultResult` | | | 滑移能：该面的 γ 面，或 `stacking_fault_energy` 沿 Burgers 矢量、覆盖整个周期的曲线（它忽略侧向滑移，因而忽略不全位错） |
| `burgers` | (3,) float64 | | Å | Burgers 矢量，为 `fault` 的一个周期，在其晶体的笛卡尔轴下 |
| `line` | (3,) float64 | | | 面内位错线方向，同样的笛卡尔轴；长度任意 |
| `elastic` | array_like of float64 | | GPa | 立方晶体的 (C11, C12, C44)，或任意晶体的 (6, 6) Voigt 矩阵 |
| `spacing` | float64 | | Å | 一个原子面内沿位错线的原子行间距 |
| `orientation` | (3, 3) | 相同坐标轴 | | `fault` 晶体的 x、y、z 在 `elastic` 坐标轴下的方向 |
| `axis` | int32 或 str | `"z"` | | 垂直于该面的笛卡尔轴，同 `fault` |
| `peierls` | bool | `True` | | 让位错移到下一行，以得到 Peierls 能量和应力；否则只求位错芯，耗时更少 |

`spacing` 是该面每个原子的面积除以沿位错线的周期：

| 面和 Burgers 矢量 | 刃型 | 螺型 | 60° |
|---|---|---|---|
| fcc 和金刚石 {111}，a/2⟨110⟩ | a/√8 | a√6/4 | a√6/4 |
| bcc {110}，a/2⟨111⟩ | a√3/6 | a√6/3 | |
| hcp (0001)，a/3⟨11-20⟩ | a/2 | a√3/2 | a√3/2 |

金刚石中 shuffle 组的两个面相距远，glide 组的相距近；由 `gamma_surface` 的 `height` 选择。

## 结果 { #results }

一个 `PeierlsNabarroResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `x` | (M,) float64 | 垂直于位错线的各原子行位置（Å），沿法向 × `line`，芯中心为 0 |
| `disregistry` | (M, 3) float64 | 上方面相对下方面的位移（Å），从 0 到 Burgers 矢量 |
| `burgers` | (3,) float64 | 所给的 Burgers 矢量 |
| `width` | float64 | 达到 Burgers 矢量四分之一和四分之三处之间的距离（Å）：对紧凑芯为半宽的两倍，对分解芯为不全位错间距 |
| `misfit_energy` | float64 | 跨该面的错配能（eV/Å） |
| `position` | (Q,) float64 或 None | 中心移到下一行途中的位置（Å），从 0 到 `spacing` |
| `stress` | (Q,) float64 或 None | 沿 Burgers 矢量把它束缚在该处的剪应力（GPa） |
| `peierls_energy` | float64 或 None | 无应力时到下一行的势垒（eV/Å），为数量级 |
| `peierls_stress` | float64 或 None | 绝对值最大的 `stress`（GPa），为数量级 |

[`plot.disregistry`](../analysis/visualization/plots.md) 绘出位错芯，和它绘[原子](../analysis/dislocation-cores.md)位错芯一样。

用 Zhou 等人的势函数，本模型、两条不全位错线之间的弹性力，以及弛豫原子经[位错分析](../analysis/dislocations.md)给出的不全位错间距（Å）：

| 位错 | 模型 | 弹性理论 | 原子 |
|---|---|---|---|
| Al 刃型 | 51.6 | 45.8 | 46.0 |
| Al 螺型 | 24.7 | 17.9 | 21.1 |
| Ni 刃型 | 25.1 | 23.9 | 25.3 |
| Ni 螺型 | 11.3 | 9.2 | 12.9 |

在硅中，用 Stillinger 和 Weber 势函数，shuffle 组的位错保持紧凑：螺位错宽 2.4 Å、Peierls 应力 2.4 GPa，60° 位错宽 4.8 Å、应力 1.4 GPa。

## Peierls 应力能信多远 { #how-far-the-peierls-stress-goes }

离散的原子行阻碍运动，而给出它们之间的弹性能并没有唯一的方法。对正弦型的滑移能、行距为一个 Burgers 矢量、以及连续模型给出的半宽 $\zeta$，在宽位错芯上彼此一致的三种取法给出如下 Peierls 应力（以下面定义的 $K$ 为单位）：

| ζ / 行距 | 本函数 | \|sin\| | 在区界处截断 | Joós 和 Duesbery |
|---|---|---|---|---|
| 0.5 | 0.046 | 0.027 | 0.019 | 0.044 |
| 0.75 | 0.014 | 0.0060 | 0.0036 | 0.0090 |
| 1 | 4.2e-3 | 1.3e-3 | 7.2e-4 | 1.9e-3 |
| 1.5 | 2.8e-4 | 5.8e-5 | 2.9e-5 | 8.1e-5 |
| 2 | 1.5e-5 | 2.6e-6 | 1.2e-6 | 3.5e-6 |

本函数把 Burgers 矢量均匀分布在两行之间，做法同 Bulatov 和 Kaxiras；`|sin|` 采用由行间弹簧得到的波数 $k$ 的能量；第三种保留 $|k|$ 直到原子行的最短波长。最后一列是连续模型位错芯刚性移动时，错配能在各原子行上的求和。在两行的半宽处，它们相差可达一个数量级。

分解的位错芯还多一层影响：两个不全位错与原子行的相对位置不同步，γ 面的微小变化会改变应力。从 12 × 18 点到 24 × 36 点，镍螺位错的应力在 2 到 8 MPa 之间变化，而其宽度变化 0.1 Å。低于几 MPa 的应力只说明位错很容易运动。

该模型适用于在一个面内扩展的位错芯。bcc 金属的螺位错不是这样：其芯分布在三个面上，需要[原子模拟](../examples/peierls-stress.md)。

## 错误 { #errors }

在下列情况抛出 `InvalidParameter`：Burgers 矢量或位错线不在面内；Burgers 矢量不是 `fault` 的周期或不沿其曲线；曲线未覆盖整个周期；`spacing` 不为正；`orientation` 非正交；以及：

- 层错能不为正，其不全位错会永远分开。短程势函数会给出这样的层错：用 Stillinger 和 Weber 势函数，硅的 glide 组层错完全没有能量；
- 芯太宽，超过 2000 行原子：滑移能很低，或 `spacing` 小得过分；
- 找不到位错芯或它到下一行的路径；`peierls=False` 只给出位错芯。

## 定义 { #definition }

在面上下两部分晶体之间，错排量 $\boldsymbol\delta(x)$ 从 0 增加到 Burgers 矢量 $\mathbf b$。在相距 $h$ 的原子行 $x_i$ 上，位错线单位长度的能量为

$$
E = h \sum_i \gamma(\boldsymbol\delta_i)
- \frac{1}{4\pi} \iint \boldsymbol\rho(x) \cdot K \boldsymbol\rho(x') \ln |x - x'|
\, dx\, dx' ,
\qquad \boldsymbol\rho = \frac{d\boldsymbol\delta}{dx} ,
$$

其中 $\gamma$ 是以 Fourier 级数表示的 γ 面，$\boldsymbol\rho$ 在两行之间为常数。$K$ 是各向异性晶体中直位错的能量因子：外半径每增大 $e$ 倍，弹性能增加 $\mathbf b \cdot K \mathbf b / 4\pi$；在各向同性晶体中，刃型部分为 $\mu / (1 - \nu)$，螺型部分为 $\mu$。垂直于面的位移忽略不计，仅 `fault` 弛豫中包含的部分除外。

当 $\gamma = \gamma_u \sin^2 (\pi \delta / b)$ 且原子行很密时，位错芯就是 Peierls 和 Nabarro 的解：

$$
\delta = b \left( \frac{1}{\pi} \arctan \frac{x}{\zeta} + \frac12 \right) , \qquad
\zeta = \frac{K b^2}{4 \pi^2 \gamma_u} .
$$

位错沿 $x$ 周期重复，周期为 18 倍不全位错间距加 80 倍半宽，这对宽度的影响小于 1 %。位错芯是 $E$ 对所有 $\boldsymbol\delta_i$ 的极小值。沿 Burgers 矢量施加应力 $\tau$ 时，加上功 $\tau h \sum_i \boldsymbol\delta_i \cdot \mathbf b / b$，并从该位错芯一路追踪平衡态到移过一行后的同一位错芯。途中最大的 $|\tau|$ 是 Peierls 应力，$\tau = 0$ 处超出位错芯能量的最高能量是 Peierls 能量。

## 另见 { #see-also }

- [缺陷能量](defect-energies.md)（含 `gamma_surface`）和示例[铜和钨的 γ 面](../examples/gamma-surface.md)。
- 原子的[位错芯](../analysis/dislocation-cores.md)。
- 由原子模拟得到的[铁中螺位错的 Peierls 应力](../examples/peierls-stress.md)。

!!! quote "请引用"
    离散原子行的模型引用 [Bulatov and Kaxiras (1997)](../reference/references.md#bulatov1997)；将其与第一性原理 γ 面结合时引用 [Lu et al. (2000)](../reference/references.md#lu2000)；刚性位错芯在原子行上求和引用 [Joós and Duesbery (1997)](../reference/references.md#joos1997)。

<!-- translated from fae07a2cdc48 -->
