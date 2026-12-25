# 能带反折叠

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

超胞（合金或含缺陷的晶体）的能带会折叠进它较小的布里渊区。`unfold` 把它们搬回到穿过原胞布里渊区的一条路径上：在该路径的每个波矢处，给出超胞的所有态及各自的谱权重，即该态在这个波矢处具有原胞平移对称性的部分。`unfold` 是 `ElectronicStructure` 的方法，后者是 [`electronic_structure(system, dft)`](electronic-structure.md) 的结果；下面的 `structure` 就是这样一个对象。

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

![硅中碳的反折叠能带](images/electronic-unfolded.png)

*15 个硅原子和 1 个碳原子的能带反折叠到硅原胞的路径上，每个态画成面积与其权重成正比的点：路径的大部分上是[硅的能带](bands.md)；在 X、L 和 W 附近，硅的能带发生劈裂，它们之间还有权重处处很小的暗弱态。*

`primitive` 是原胞：体系的盒子是它晶格矢量的整数组合；这里是无缺陷晶体的 `primitive_cell`。`path`、`points` 和 `bands` 是该晶胞中 `band_structure` 的参数。`bands` 按超胞计数能带数，应是原胞能带数的整数倍：这里 16 个原子取 40，即 32 条占据带加 8 条空带。

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `k` | (P, 3) float64 | 波矢，以原胞倒格矢为单位 |
| `distances` | (P,) float64 | 它们沿路径的距离，单位 1/Å |
| `energies` | (S, P, B) float64 | 超胞的能量（eV），相对于 `fermi`，每个波矢处升序排列 |
| `weights` | (S, P, B) float64 | 每个态的谱权重，从 0 到 1 |
| `fermi` | float64 | 费米能级（eV） |
| `labels` | (float64, str) 的元组 | 每个特殊点的距离和标签 |
| `spectral(energies, sigma=0.05)` | (S, P, F) float64 | 谱函数：各态权重，每个态用宽度为 `sigma` eV 的 Gauss 函数展宽，单位 1/eV |

在完美晶体中权重为 0 或 1：超胞的每个态就是原胞在折叠到其波矢上的某个波矢处的一个态，一个态在这些波矢上的权重之和为 1。缺陷使它们混合，权重随之弥散。简并组中的各态均分权重。`plot.unfolded_bands(unfolded, ax=None, color=None, size=4.0)` 把权重超过 1% 的每个态画成面积为 `size` 乘以其权重（单位 point²）的点，自旋向上和向下用两种颜色。

## 定义 { #definition }

超胞的态 $\psi_{n\mathbf K} = \sum_{\mathbf G} c_n(\mathbf K +
\mathbf G)\, e^{i(\mathbf K + \mathbf G)\cdot\mathbf r}$ 在折叠到 $\mathbf K$ 上的原胞波矢 $\mathbf k$ 处的谱权重为

$$
P_{n\mathbf K}(\mathbf k) = \frac{\sum_{\mathbf g} |c_n(\mathbf k + \mathbf g)|^2}
{\sum_{\mathbf G} |c_n(\mathbf K + \mathbf G)|^2},
$$

分子中对原胞的倒格矢 $\mathbf g$ 求和，即态的平面波中等于 $\mathbf k$ 加某一个这样的倒格矢的那些（[Popescu and Zunger (2012)](../reference/references.md#popescu2012)）。对超软和 PAW 赝势，系数取态的光滑部分的系数。谱函数为 $A(\mathbf k, E) = \sum_n P_{n\mathbf K}(\mathbf k)\, \delta(E - \varepsilon_n(\mathbf K))$，其中每个 delta 函数取宽度为 `sigma` 的 Gauss 函数。

<!-- translated from 64f6d8a89048 -->
