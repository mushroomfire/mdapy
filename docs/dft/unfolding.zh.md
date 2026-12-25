# 能带反折叠

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

计算合金或含缺陷的晶体需要超胞。超胞的布里渊区很小，能带折叠到里面，就不能再与完美晶体的能带比较。`unfold` 把它们还原到原胞布里渊区中的一条路径上。

对路径上的每个波矢，`unfold` 返回超胞的每个态和它的谱权重。谱权重表示这个态有多大一部分具有原胞在这个波矢处的平移对称性。`unfold` 是 `ElectronicStructure` 的方法，这个对象由 [`electronic_structure(system, dft)`](electronic-structure.md) 返回：

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell
from mdapy.visualization import plot

silicon = build_crystal("diamond", 5.431, elements="Si")
primitive = primitive_cell(silicon)
cell = build_crystal("diamond", 5.431, elements="Si", repeat=(2, 1, 1))
elements = list(cell["element"])
elements[0] = "C"  # 16 个原子中有一个碳原子
alloy = cell.with_columns(element=elements)

structure = electronic_structure(alloy, DFT(400.0, kspacing=0.25, smearing="fixed"))
unfolded = structure.unfold(primitive, "fcc", points=31, bands=40)
a = unfolded.spectral(np.linspace(-13.0, 5.0, 1801))  # (1, P, 1801)，每 eV
with plot.style():
    fig, ax = plot.figure("single")
    plot.unfolded_bands(unfolded, ax=ax, size=6.0)
    ax.set_ylim(-13, 5)
    plot.save(fig, "images/electronic-unfolded", formats=("png",))
```

![硅中含碳时的反折叠能带](images/electronic-unfolded.png)

*15 个硅原子和 1 个碳原子的能带，反折叠到硅原胞的路径上。每个点是一个态，点的面积与权重成正比。在路径的大部分区段，这些点与[硅的能带](bands.md)一致。在 X、L 和 W 附近，这些能带发生分裂。它们之间颜色很淡的点，是在各处权重都很小的态。*

## 参数 { #parameters }

`unfold(primitive, path, *, points=51, bands=None)`

| 参数 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `primitive` | System | | 原胞。超胞的盒子矢量必须是原胞晶格矢量的整数组合。在上面的例子中，它是无缺陷晶体的 `primitive_cell` |
| `path` | str 或若干段 | | `primitive` 的布里渊区中的路径，写法与 [`band_structure`](bands.md) 相同 |
| `points` | int32 | 51 | 路径每一段上的波矢数，包括两个端点 |
| `bands` | int32 | 与自洽计算相同 | 超胞的能带数。超胞的能带数是原胞的好几倍：这里的 16 个原子有 32 条占据带，`bands=40` 再加上 8 条空带 |

## 结果 { #results }

`unfold` 返回一个 `UnfoldedBandStructure`。表中 S 是自旋数，P 是波矢数，B 是能带数，F 是能量点数。

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `k` | (P, 3) float64 | 波矢，以原胞的倒格矢为单位 |
| `distances` | (P,) float64 | 各波矢沿路径的距离，单位 1/Å |
| `energies` | (S, P, B) float64 | 超胞的能量，单位 eV，以 `fermi` 为零点，在每个波矢处从低到高排列 |
| `weights` | (S, P, B) float64 | 每个态的谱权重，从 0 到 1 |
| `fermi` | float64 | 费米能级，单位 eV |
| `labels` | (float64, str) 的元组 | 每个特殊点的距离和标签 |
| `spectral(energies, sigma=0.05)` | (S, P, F) float64 | 每 eV 的谱函数：各个态的权重，用宽度为 `sigma`（eV）的 Gauss 函数展宽 |

**权重的含义。** 在完美晶体中，非简并态的权重是 0 或 1。原胞有若干个波矢折叠到超胞态自身的波矢上，这个态就是原胞在其中一个波矢处的态。对所有这些波矢求和，一个态的权重之和为 1。缺陷使不同波矢的态混合，权重就分散开来。简并态平分它们的权重，因此在完美晶体中，一组简并态只有权重之和是整数。

**画图。** `plot.unfolded_bands(unfolded, ax=None, color=None, size=4.0)` 把权重超过 1 % 的每个态画成一个点。点的面积等于 `size` 乘以权重，单位为 points²。自旋向上和自旋向下用不同的颜色。

## 错误 { #errors }

遇到以下情况，`unfold` 抛出 `InvalidParameter`：

- 盒子不是 `primitive` 的超胞；
- `path` 是 [`band_structure`](bands.md) 不接受的路径，或者 `points` 小于 2；
- `bands` 小于 1；
- 计算器使用了 `constrain_moments`。

如果有能带不收敛，则抛出 `CalculationFailed`。

## 定义 { #definition }

设 $\psi_{n\mathbf K} = \sum_{\mathbf G} c_n(\mathbf K + \mathbf G)\, e^{i(\mathbf K + \mathbf G)\cdot\mathbf r}$ 是超胞的一个态，$\mathbf k$ 是折叠到 $\mathbf K$ 的一个原胞波矢。这个态在 $\mathbf k$ 处的谱权重为

$$
P_{n\mathbf K}(\mathbf k) = \frac{\sum_{\mathbf g} |c_n(\mathbf k + \mathbf g)|^2}
{\sum_{\mathbf G} |c_n(\mathbf K + \mathbf G)|^2},
$$

其中分子对原胞的倒格矢 $\mathbf g$ 求和。也就是说，在组成这个态的平面波中，只计入波矢等于 $\mathbf k$ 加上一个这样的倒格矢的那些（[Popescu and Zunger 2012](../reference/references.md#popescu2012)）。使用超软和 PAW 赝势时，系数取自态的光滑部分。

谱函数为 $A(\mathbf k, E) = \sum_n P_{n\mathbf K}(\mathbf k)\, \delta(E - \varepsilon_n(\mathbf K))$，其中每个 δ 函数用宽度为 `sigma` 的 Gauss 函数代替。

<!-- translated from 28f11705f5f2 -->
