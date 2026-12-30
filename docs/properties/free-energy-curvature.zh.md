# 自由能曲率

`SelfConsistentPhonons.curvature` 判断晶体在给定温度下是否稳定。它计算原子的平均位置稍微移动时，自由能怎样变化。如果朝哪个方向移动自由能都升高，晶体就是稳定的；如果沿某个方向降低，晶体就会变成另一种结构。随着温度变化，某个频率的平方连续地经过零，那里就是二级相变。

只看[自洽声子](self-consistent-phonons.md)得不到这个答案。自洽声子属于一个确实存在的简谐晶体，所以即使真实晶体不稳定，频率仍然是实数。曲率补上了缺少的部分，即能量的三阶和四阶导数，并对原子的运动取平均。结果仍是一组 [`Phonons`](phonons.md#results)，晶体不稳定时会出现虚频。它们是晶体在该温度下的静态声子。

下面以立方钙钛矿 RbCaF<sub>3</sub> 为例。低于 193 K 时，CaF<sub>6</sub> 八面体相对转动，晶体变成四方结构（[Almairac 等 (1977)](../reference/references.md#almairac1977)）。这种转动是波矢为 R 的声子。力由通用的 [MIRAP](../simulation/potentials/mirap.md) 模型计算：

<!-- skip-test -->
```python
from mdapy import System
from mdapy.calculators import MIRAP
from mdapy.properties.phonons import self_consistent_phonons
from mdapy.simulation import minimize

# https://github.com/mushroomfire/MIRAP_models/releases/download/v1.0/mirap-m-omat.txt.xz
potential = MIRAP("mirap-m-omat.txt.xz")
places = [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]]
crystal = System(
    [[4.5 * x for x in place] for place in places],
    4.5,
    elements=["Rb", "Ca", "F", "F", "F"],
)
cell = minimize(crystal, potential, cell="isotropic").system

temperatures, start = [500.0, 400.0, 300.0, 250.0, 200.0, 150.0], None
points = []
for temperature in temperatures:
    result = self_consistent_phonons(
        cell, potential, temperature, supercell=4, start=start, tolerance=0.01
    )
    start = result.phonons
    curvature = result.curvature(cutoff_third=4.6, cutoff_fourth=3.7)
    squares, errors = curvature.squared_frequencies([0.5, 0.5, 0.5])  # R
    points.append((start.frequencies([0.5, 0.5, 0.5])[0] ** 2, squares[0], errors[0]))
    print(temperature, points[-1])  # THz²
```

<!-- skip-test -->
```python
import numpy as np

from mdapy.visualization import plot

hot, squares, errors = np.array(points).T
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(temperatures, hot, "s-", color="0.6", label="self-consistent phonons")
    ax.errorbar(
        temperatures, squares, errors, fmt="o-", color="#0072B2", label="curvature"
    )
    ax.axhline(0, color="0.3", lw=0.6)
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Squared frequency at R (THz²)")
    ax.legend(frameon=False)
    plot.save(fig, "images/free-energy-curvature", formats=("png",))
```

![立方 RbCaF3 软模频率的平方](images/free-energy-curvature.png)

*立方 RbCaF<sub>3</sub> 中 R 处八面体转动模式的频率平方，盒子取晶体静止时的大小：自洽声子（灰色）和曲率（蓝色），竖线是标准误差。自洽频率在所有温度下都是实数。曲率在约 280 K 经过零，低于这个温度时立方晶体不稳定。*

这个模型算出的相变温度比实验高约 90 K。结果取决于模型、体积（这里用晶体静止时的体积）和超胞。在笔记本电脑的处理器上，每个温度需要一到三分钟，其中约一半用于计算曲率。

## 参数 { #parameters }

`SelfConsistentPhonons.curvature(cutoff_third, cutoff_fourth=None, *, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff_third` | float64 | | Å | 计算三个原子的三阶导数，其中每个原子到另外两个的距离都不超过这个值。最大可取超胞最短矢量的一半再减去 0.001 Å |
| `cutoff_fourth` | float64 或 `None` | `None` | Å | 四阶导数的截断半径，对应四个原子，要求相同。`None` 表示不包含四阶导数 |
| `cancel` | `CancelToken` | `None` | | 停止计算，并抛出 `Cancelled` |

这个方法使用 `self_consistent_phonons` 已经计算过的超胞，不需要再算力。温度和统计方式与自洽声子相同。

**先让自洽声子收敛。** 只有 `converged` 的结果，曲率才是正确的。研究软模时，`tolerance` 要比计算其他性质时更小，因为它是对所有模式的平均，而软模的误差高于平均值。请查看频率平方的误差，并调低 `tolerance`，直到误差足以回答你的问题。

**检查超胞。** 软模受其他所有模式运动的影响，而小超胞只包含其中少数几个。2 × 2 × 2 个晶胞的超胞同样包含波矢 R，但用它计算这个例子，相变温度约为 70 K，而不是 280 K。这个例子没有用 6 × 6 × 6 个晶胞的超胞算过，相变温度可能还会变。在相信一个相变温度之前，请换更大的超胞重复计算。

**截断半径。** 先取第二近邻的距离，再逐步增大，直到频率的平方不再变化。自由参数的个数随截断半径迅速增加，四阶导数尤其如此，所以 `cutoff_fourth` 往往可以比 `cutoff_third` 小。

**是否包含四阶导数。** 只含三阶导数的一项叫作气泡项。它计算量较小，通常也是较大的一项。由于它降低频率的平方，只用这一项时，晶体看上去可能没有实际那么稳定。在相变附近，或者原子移动较大时，请同时设置 `cutoff_fourth`。结果中两种都有，可以比较：`bubble` 不含四阶导数，`phonons` 包含四阶导数。

## 结果 { #results }

这个方法返回 `FreeEnergyCurvature`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `phonons` | `Phonons` | | 曲率对应的声子。出现虚频表示晶体不稳定 |
| `bubble` | `Phonons` | | 不含四阶导数的结果。没有设置 `cutoff_fourth` 时，就是 `phonons` 本身 |
| `squared_frequencies(q)` | 两个 float64 数组 | THz² | 一个或多个波矢处频率的平方（按升序排列）及其标准误差。虚频的平方为负 |
| `wave_vectors` | (S, 3) float64 | | 含 S 个晶胞的超胞所能容纳的波矢，第一个是 Γ，以倒格矢为单位 |
| `frequency_error` | float64 | THz | 频率的标准误差，对 `wave_vectors` 处的各模式取均方根 |
| `constants` | `ForceConstants` | | 自洽的二阶力常数，以及取平均后的三阶和四阶导数 |
| `temperature`、`quantum` | float64、bool | K | 温度和所用的统计 |

在相变附近，请看频率的平方，不要看频率本身。平方连续地经过零，误差在那里仍是有限的。如果计算做了很多轮，软模的误差会偏大，在我们的测试中最多偏大到两倍。

要检验晶体是否稳定，就在超胞的所有波矢处找频率平方的最小值。Γ 处有三个模式是整个晶体的平移，值为零，所以要去掉 Γ，或者单独查看 Γ 处的其他模式。下面检验体心立方镁：

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import primitive_cell, self_consistent_phonons
from mdapy.simulation import minimize

potential = EAM.zhou(["Mg"])
crystal = build_crystal("bcc", 3.57, elements="Mg")
cell = primitive_cell(minimize(crystal, potential, cell="isotropic").system)
result = self_consistent_phonons(cell, potential, 100.0, supercell=4, tolerance=0.01)
curvature = result.curvature(3.7, 3.7)
squares, errors = curvature.squared_frequencies(curvature.wave_vectors)
print(squares[1:, 0].min())  # 0.3 THz²: 对小位移稳定
```

!!! warning "曲率为正只说明晶体对小位移稳定"
    越过一个势垒之后，可能还有自由能更低的结构。用同一个势函数在 100 K 做分子动力学，这种镁晶体会离开 bcc 结构，尽管所有频率的平方都为正。所以曲率看不出一级相变。要找一级相变，请比较两种结构的[自由能](free-energy.md)。

### 取平均后的导数 { #the-averaged-derivatives }

`constants` 是对原子运动取平均的结果。[`force_constants`](force-constants.md) 用小位移拟合的是原子静止时的导数，两者不同，温度越高差别越大。`constants` 可以传给其他需要三阶力常数的函数，例如 [`thermal_conductivity`](thermal-conductivity.md)。

### 与分子动力学比较 { #compared-with-molecular-dynamics }

[`thermal_phonons`](thermal-phonons.md) 从经典分子动力学中原子的真实分布得到同一个曲率，不使用高斯分布的近似。非简谐性较弱时，两者一致。用 EAM 势函数计算 300 K 的铜，并设 `quantum=False`，两者相差不超过 0.02 THz，而自洽声子最多高出 0.15 THz。对 300 K 的 RbCaF<sub>3</sub>，使用 2 × 2 × 2 个晶胞的超胞时，R 处软模的频率在自洽声子中是 1.4 THz，在曲率中是 1.0 THz，在动力学中是 1.2 THz。剩下的差别来自高斯分布：换一种方法，由原子移动后的平均受力计算曲率，得到的同样是 1.0 THz。

## 错误 { #errors }

`curvature` 会抛出：

- `InvalidParameter`：截断半径不是正数，或者对超胞来说太长；构型太少，不足以确定力常数；这样的截断半径需要超过 2 GB 的内存。
- `InvalidParameter`：包含这些四阶导数后，自洽声子不是自由能的极小值。原因可能是构型太少，也可能是原子的振动即将维持不住这种结构，自洽计算快要没有解了。
- `Cancelled`：计算被取消。

## 定义 { #definition }

把原子的平均位置固定在 $R$，此时自洽声子的自由能记为 $F(R)$。它的斜率等于势能斜率的平均 $\langle\partial V\rangle$。自洽分布随 $R$ 的变化决定了曲率（[Bianco 等 (2017)](../reference/references.md#bianco2017)）。用 $\Phi$、$\Phi_3$ 和 $\Phi_4$ 表示二阶、三阶和四阶导数对该分布的平均，用 $C$ 表示位移的协方差，则

$$
\frac{\partial^2 F}{\partial R\,\partial R} = \Phi + \tfrac12\, \Phi_3 : \frac{\partial C}{\partial R},
\qquad
\frac{\partial C}{\partial R} = 2\Lambda : \Big(\Phi_3 + \tfrac12\, \Phi_4 : \frac{\partial C}{\partial R}\Big),
$$

也就是 $\Phi + \Phi_3\,\Lambda\,(1 - \Phi_4\Lambda)^{-1}\,\Phi_3$。去掉其中的 $\Phi_4$ 就是气泡项。在质量加权坐标下，自洽声子的两个模式 $\mu$ 和 $\nu$ 之间有

$$
\Lambda_{\mu\nu} = \frac{\hbar}{4\,\omega_\mu\omega_\nu}
\left[ \frac{n_\mu - n_\nu}{\omega_\mu - \omega_\nu} - \frac{1 + n_\mu + n_\nu}{\omega_\mu + \omega_\nu} \right],
$$

其中 $n$ 是量子统计的占据数；经典统计时它等于 $-k_B T / (2\,\omega_\mu^2\omega_\nu^2)$。

MDAPY 用最小二乘法从力拟合 $\Phi_3$ 和 $\Phi_4$，拟合时使用晶体的对称性，构型的权重与自洽声子相同。对高斯分布，用三次多项式拟合力，所得的最高次系数恰好就是取平均后的导数。曲率在超胞中计算，因此在 `wave_vectors` 处是准确的，在它们之间靠插值得到。把构型分成十组，每次去掉一组重新计算，就得到误差。

曲率是静态性质。三阶导数在有限频率下怎样使谱线变宽，这里不计算。

!!! quote "请引用"
    曲率请引用 [Bianco 等 (2017)](../reference/references.md#bianco2017)，自洽声子请引用 [Errea 等 (2014)](../reference/references.md#errea2014)。

<!-- translated from 1cbf1bb1d0ac -->
