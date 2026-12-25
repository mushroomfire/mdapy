# 投影态密度

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

各电子态投影到赝势所带的原子赝轨道上（例如铁的 3s、4s、3p 和 3d），这些赝轨道按 Löwdin 方法正交归一化（超软和 PAW 赝势在其重叠算符下进行），做法同 Quantum ESPRESSO 的 `projwfc.x`。`projected_dos` 给出每个原子、每个赝轨道的态密度（其各 m 分量合在一起），形式同 `dos` 给出的总态密度；`populations` 给出自洽场中每个赝轨道的电子数，有自旋时还给出其磁矩。二者都是 `ElectronicStructure` 的方法，它是 [`electronic_structure(system, dft)`](electronic-structure.md) 的结果，该函数运行一次自洽场；下面的 `structure` 就是这样一个对象。

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell
from mdapy.visualization import plot

iron = primitive_cell(build_crystal("bcc", 2.83, elements="Fe"))
dft = DFT(1200.0, kspacing=0.2, smearing="marzari-vanderbilt", magmoms={"Fe": 2.5})
structure = electronic_structure(iron, dft)
populations = structure.populations()
populations.channels  # ((0, '3S', 0), (0, '3P', 1), (0, '3D', 2), (0, '4S', 0))
populations.populations  # 电子数：1.98, 6.00, 6.84, 0.96
populations.moments  # μB：0.00, 0.00, 2.41, -0.06

pdos = structure.projected_dos(energies=np.linspace(-8.0, 6.0, 1401), bands=16)
d = pdos.channels.index((0, "3D", 2))
with plot.style():
    fig, ax = plot.figure("single")
    for s, sign, style in ((0, 1, "-"), (1, -1, "--")):  # 自旋向上，再向下画在下方
        ax.plot(pdos.energies, sign * pdos.dos[s], color="0.6", ls=style)
        ax.plot(pdos.energies, sign * pdos.projected[s, d], ls=style)
    plot.save(fig, "images/electronic-projected", formats=("png",))
```

![铁的投影态密度](images/electronic-projected.png)

*铁磁铁的态密度（灰色），自旋向上在上方、向下在下方，以及其 3d 赝轨道的态密度；该赝轨道几乎包含了费米能级 5 eV 以内的全部态密度：向上自旋态填满，向下自旋态半空，即 3d 的 2.4 μB。*

旋量按自旋向上和自旋向下投影到每个赝轨道上，全相对论赝势的轨道还投影到态 $|l\,j\,m_j\rangle$ 上，做法同 `projwfc.x`：它们的通道在标签中带有 j，如金的 `(0, "5D5/2", 2)` 和 `(0, "5D3/2", 2)`。磁化旋量在标量相对论赝轨道上的磁矩是矢量，(C, 3)；在全相对论赝轨道上则不给出磁矩。

| 属性 | 类型 | 含义 |
|---|---|---|
| `channels` | (int32, str, int32) 的元组 | 每个通道的原子、赝轨道标签（全相对论赝轨道带 j，如 `"5D5/2"`）及其 l |
| `projected` | (S, C, F) float64 | `ProjectedDOS` 的属性：每个通道的态密度，单位 1/eV |
| `dos`、`energies`、`fermi`、`mesh` | | `ProjectedDOS` 的属性：同 `ElectronicDOS` |
| `populations` | (C,) float64 | `OrbitalPopulations` 的属性：每个通道的电子数，两种自旋合计 |
| `moments` | (C,) 或 (C, 3) float64 或 `None` | `OrbitalPopulations` 的属性：共线自旋时为每个通道的向上电子数减向下电子数；磁化旋量在标量相对论赝轨道上时为每个通道的矢量；μB |
| `of_atoms()` | (N,) float64 | `OrbitalPopulations` 的方法：每个原子的电子数 |
| `atoms` | int32 | `OrbitalPopulations` 的属性：原子数 N |
| `spilling` | float64 | 各态落在赝轨道之外部分的平均值：`ProjectedDOS` 中对所要求的能带求平均，`OrbitalPopulations` 中对占据态求平均 |

`iron.with_columns(populations)` 把每个原子的电子数添加为列 `lowdin_electrons`，有自旋时还把磁矩添加为 `lowdin_moment`。

赝轨道张成原子附近的态；远高于费米能级的态以及原子之间的态会漏出它们之外，因此各通道之和等于总密度减去漏出部分。用四面体方法时，每个通道的态密度按四面体各顶点权重的平均值对每个四面体加权；简并组中的各态均分投影值，否则本征求解器会随机划分它们。利用自洽场的对称性时，每个星中只解一个波矢，再由对称操作把其投影转到被移动的原子上；旋量的自旋会随操作转动，因此旋量的投影在每个波矢处都要求解。

<!-- translated from bb2e29ec249a -->
