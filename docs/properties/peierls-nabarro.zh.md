# Peierls–Nabarro 模型

位错芯有多宽，位错运动有多容易？Peierls–Nabarro 模型可以回答这两个问题，而不必模拟位错本身。`peierls_nabarro` 只需要两个由小规模计算得到的输入：滑移面内[每种滑移的能量](defect-energies.md)，以及弹性常数。它给出位错芯的宽度或不全位错之间的距离，以及使位错运动的应力的数量级。

!!! warning "Peierls 应力只是数量级"
    Peierls 能量和应力可以用来比较不同的材料，或比较刃位错和螺位错，但不是可以依赖的数值。它们随位错芯的宽度指数下降，并且取决于弹性能怎样离散化（见[下文](#how-far-the-peierls-stress-goes)）。错排量和芯宽几乎不受离散方式的影响。要得到可靠的应力，请[在原子晶体中](../examples/peierls-stress.md)使位错运动。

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

下一个示例把滑移面两侧的相对滑移（即错排量）与弛豫后原子的错排量比较，并绘出位错移动到下一排原子的过程中的应力：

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

![镍中位错的 Peierls-Nabarro 模型](images/peierls-nabarro.png)

*左：镍中刃位错滑移面两侧的相对滑移，除以 Burgers 矢量，分别来自模型和使用同一势函数弛豫的原子。右：使螺位错停在一排原子与下一排原子之间各个位置所需的应力。其最大值就是 Peierls 应力。*

## 参数 { #parameters }

`peierls_nabarro(fault, burgers, line, elastic, spacing, *, orientation=None, axis="z", peierls=True)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `fault` | `GammaSurfaceResult` 或 `StackingFaultResult` | | | 滑移能量：该面的 γ 面，或 `stacking_fault_energy` 沿 Burgers 矢量给出的一个完整周期的曲线。曲线不允许侧向滑移，因此模型找不到需要侧向滑移的不全位错，例如 fcc 中的不全位错 |
| `burgers` | (3,) float64 | | Å | Burgers 矢量，用 `fault` 所用晶体的笛卡尔坐标轴表示。它必须是 `fault` 的一个周期 |
| `line` | (3,) float64 | | | 滑移面内位错线的方向，坐标轴同上，长度任意 |
| `elastic` | float64 的 array_like | | GPa | 立方晶体的 (C11, C12, C44)，或任意晶体的 (6, 6) Voigt 矩阵 |
| `spacing` | float64 | | Å | 同一个原子面内，平行于位错线的相邻两排原子之间的距离 |
| `orientation` | (3, 3) | 坐标轴相同 | | `fault` 所用晶体沿 x、y、z 的方向，用 `elastic` 的坐标轴表示 |
| `axis` | int32 或 str | `"z"` | | 垂直于滑移面的笛卡尔轴，与 `fault` 所用的相同 |
| `peierls` | bool | `True` | | 是否把位错移动到下一排，从而得到 Peierls 能量和应力。`False` 只计算位错芯，速度更快 |

`spacing` 等于面内每个原子的面积除以沿位错线的周期：

| 面和 Burgers 矢量 | 刃位错 | 螺位错 | 60° |
|---|---|---|---|
| fcc 和金刚石 {111}，a/2⟨110⟩ | a/√8 | a√6/4 | a√6/4 |
| bcc {110}，a/2⟨111⟩ | a√3/6 | a√6/3 | |
| hcp (0001)，a/3⟨11-20⟩ | a/2 | a√3/2 | a√3/2 |

在金刚石结构中，滑移面可以位于相距较远的两个原子面之间（shuffle 组），也可以位于相距较近的两个原子面之间（glide 组），由 `gamma_surface` 的 `height` 选择。

## 结果 { #results }

函数返回 `PeierlsNabarroResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `x` | (M,) float64 | 各排原子在垂直于位错线方向上的位置，单位 Å，沿滑移面法向与 `line` 的叉积。位错芯的中心在 0 |
| `disregistry` | (M, 3) float64 | 上方原子面相对于下方原子面的位移，单位 Å，从 0 到 Burgers 矢量 |
| `burgers` | (3,) float64 | 给出的 Burgers 矢量 |
| `width` | float64 | 错排量达到 Burgers 矢量四分之一处与达到四分之三处之间的距离，单位 Å。对紧凑的位错芯，它是半宽的两倍；对分裂的位错芯，它是不全位错之间的距离 |
| `misfit_energy` | float64 | 滑移面两侧的失配能，单位 eV/Å |
| `position` | (Q,) float64 或 None | 位错中心移向下一排的过程中的位置，单位 Å，从 0 到 `spacing` |
| `stress` | (Q,) float64 或 None | 使位错停在各个位置所需的沿 Burgers 矢量的切应力，单位 GPa |
| `peierls_energy` | float64 或 None | 无应力时移到下一排的能量势垒，单位 eV/Å；只是数量级 |
| `peierls_stress` | float64 或 None | `stress` 绝对值的最大值，单位 GPa；只是数量级 |

[`plot.disregistry`](../analysis/visualization/plots.md) 绘制位错芯，也可以绘制[原子模拟](../analysis/dislocation-cores.md)中的位错芯。

芯宽有多准确？下表比较用三种方法得到的不全位错间距，单位 Å，使用 Zhou 等人的势函数。三种方法分别是：本模型、两条不全位错线之间的弹性力，以及对弛豫后的原子做[位错分析](../analysis/dislocations.md)。

| 位错 | 模型 | 弹性理论 | 原子 |
|---|---|---|---|
| Al 刃位错 | 51.6 | 45.8 | 46.0 |
| Al 螺位错 | 24.7 | 17.9 | 21.1 |
| Ni 刃位错 | 25.1 | 23.9 | 25.3 |
| Ni 螺位错 | 11.3 | 9.2 | 12.9 |

在使用 Stillinger 和 Weber 势函数的硅中，shuffle 组的位错保持紧凑。螺位错宽 2.4 Å，Peierls 应力为 2.4 GPa；60° 位错宽 4.8 Å，Peierls 应力为 1.4 GPa。

## Peierls 应力的可靠程度 { #how-far-the-peierls-stress-goes }

位错运动时受到阻力，是因为原子排成离散的行。模型没有规定两排原子之间的弹性能应怎样计算，每种取法都给出不同的 Peierls 应力。下表中，前三列应力对应三种取法。最后一列是另一种做法：保持位错芯的形状不变，对各排原子的失配能求和。表中采用正弦形式的滑移能量，各排原子相距一个 Burgers 矢量，$\zeta$ 是连续模型给出的半宽。应力除以下文定义的 $K$：

| ζ / 排间距 | 本函数 | \|sin\| | 在布里渊区边界截断 | Joós 和 Duesbery |
|---|---|---|---|---|
| 0.5 | 0.046 | 0.027 | 0.019 | 0.044 |
| 0.75 | 0.014 | 0.0060 | 0.0036 | 0.0090 |
| 1 | 4.2e-3 | 1.3e-3 | 7.2e-4 | 1.9e-3 |
| 1.5 | 2.8e-4 | 5.8e-5 | 2.9e-5 | 8.1e-5 |
| 2 | 1.5e-5 | 2.6e-6 | 1.2e-6 | 3.5e-6 |

- **本函数**让错排量在相邻两排原子之间线性增长，与 Bulatov 和 Kaxiras 的做法相同。
- **`|sin|`** 采用弹簧链中波数为 $k$ 的波的能量。
- **在布里渊区边界截断**保留连续模型的 $|k|$，直到原子排列所允许的最短的波。
- **Joós 和 Duesbery** 取连续模型的位错芯，使它刚性移动，再对各排原子的失配能求和。

对很宽的位错芯，前三种取法给出相同的弹性能。尽管如此，半宽为两排间距时，它们的应力相差可达一个数量级。

分裂的位错芯更加敏感，因为两个不全位错不会同时越过原子排。对镍中的螺位错，当 γ 面的点数在 12 × 18 与 24 × 36 之间变化时，应力在 2 到 8 MPa 之间变化，而芯宽只改变 0.1 Å。低于几 MPa 的应力只说明位错容易运动。

这个模型只适用于在一个面内扩展的位错芯。bcc 金属的螺位错不同：它的位错芯在三个面上扩展，因此必须[用原子模拟](../examples/peierls-stress.md)研究。

## 错误 { #errors }

以下情况 `peierls_nabarro` 抛出 `InvalidParameter`：

- Burgers 矢量或位错线不在滑移面内，或 Burgers 矢量不是 `fault` 的周期；
- Burgers 矢量不沿 `StackingFaultResult` 的曲线，或曲线没有覆盖一个完整周期；
- `spacing` 不为正，或 `orientation` 不正交；
- 层错能不为正，两个不全位错会无限分开。短程势函数会给出这样的层错，例如用 Stillinger 和 Weber 的势函数时，硅的 glide 组的层错完全没有能量；
- 位错芯需要的原子排超过 2000，原因是滑移能量很低，或 `spacing` 过小；
- 没有求出位错芯；
- 没有求出移到下一排的路径。此时 `peierls=False` 仍能给出位错芯。

## 定义 { #definition }

错排量 $\boldsymbol\delta(x)$ 是滑移面上方的晶体相对于下方晶体的位移。跨过位错时，它从 0 增长到 Burgers 矢量 $\mathbf b$。各排原子位于 $x_i$，间距为 $h$，单位长度位错线的能量为

$$
E = h \sum_i \gamma(\boldsymbol\delta_i)
- \frac{1}{4\pi} \iint \boldsymbol\rho(x) \cdot K \boldsymbol\rho(x') \ln |x - x'|
\, dx\, dx' ,
\qquad \boldsymbol\rho = \frac{d\boldsymbol\delta}{dx} ,
$$

$\gamma$ 是 γ 面，由其 Fourier 级数求值；$\boldsymbol\rho$ 在相邻两排之间为常数。$K$ 是各向异性晶体中直位错的能量因子：外半径每变为原来的 $e$ 倍，弹性能增加 $\mathbf b \cdot K \mathbf b / 4\pi$。在各向同性晶体中，刃型部分的能量因子为 $\mu / (1 - \nu)$，螺型部分为 $\mu$。除了 `fault` 中已经包含的弛豫之外，模型不包含垂直于滑移面的位移。

如果 $\gamma = \gamma_u \sin^2 (\pi \delta / b)$，并且各排原子靠得很近，位错芯就是 Peierls 和 Nabarro 的结果：

$$
\delta = b \left( \frac{1}{\pi} \arctan \frac{x}{\zeta} + \frac12 \right) , \qquad
\zeta = \frac{K b^2}{4 \pi^2 \gamma_u} .
$$

位错沿 $x$ 周期重复，周期为不全位错间距的 18 倍加上半宽的 80 倍，由此引起的宽度变化小于 1 %。

位错芯是 $E$ 对所有 $\boldsymbol\delta_i$ 的极小值。沿 Burgers 矢量的应力 $\tau$ 增加功 $\tau h \sum_i \boldsymbol\delta_i \cdot \mathbf b / b$。MDAPY 从这个位错芯出发，沿平衡态一直跟踪到下一排处的同样的位错芯。这一过程中 $|\tau|$ 的最大值就是 Peierls 应力。Peierls 能量是 $\tau = 0$ 处的最高能量与位错芯能量之差。

## 另见 { #see-also }

- [缺陷能量](defect-energies.md)，其中有 `gamma_surface`，以及示例[铜和钨的 γ 面](../examples/gamma-surface.md)。
- 原子模拟中的[位错芯](../analysis/dislocation-cores.md)。
- [铁中螺位错的 Peierls 应力](../examples/peierls-stress.md)，由原子模拟得到。

!!! quote "请引用"
    原子排离散的模型：[Bulatov 和 Kaxiras (1997)](../reference/references.md#bulatov1997)；结合第一性原理 γ 面的用法：[Lu 等 (2000)](../reference/references.md#lu2000)；对刚性位错芯的各排原子求和：[Joós 和 Duesbery (1997)](../reference/references.md#joos1997)。

<!-- translated from 817a6974cf8f -->
