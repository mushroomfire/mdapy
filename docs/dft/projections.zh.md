# 投影态密度

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

通过投影可以知道每个原子轨道对电子态贡献多少。MDAPY 把电子态投影到赝势文件所含的原子赝轨道上，例如铁的 3s、3p、3d 和 4s。有两个方法：

- `projected_dos` 返回每个原子每个赝轨道的态密度，已对轨道的各个 m 求和，形式与 `dos` 返回的总态密度相同；
- `populations` 返回自洽计算中每个赝轨道上的电子数，考虑自旋时还有磁矩。

两者都是 [`electronic_structure(system, dft)`](electronic-structure.md) 返回的 `ElectronicStructure` 的方法，下文把这个对象称为 `structure`。与 Quantum ESPRESSO 的 `projwfc.x` 一样，赝轨道先用 Löwdin 方法正交归一化，超软和 PAW 赝势还计入重叠算符。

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

*铁磁性铁的总态密度（灰色）和其中 3d 赝轨道的部分（彩色），自旋向上画在轴的上方，自旋向下画在下方。在费米能级上下 5 eV 以内，几乎全部态密度都来自 3d 态。自旋向上的 3d 态已占满，自旋向下的占据一半左右，所以 3d 磁矩为 2.4 μB。*

结果的形式取决于自旋的类型：

- **旋量，使用标量相对论赝势**：分别投影到自旋向上和自旋向下的每个赝轨道上。如果旋量带有磁化强度，磁矩就是矢量，形状为 (C, 3)。
- **全相对论赝势**：轨道属于确定的总角动量 j。电子态投影到 $|l\,j\,m_j\rangle$ 上，与 `projwfc.x` 相同，通道的名称中含有 j，例如金的 `(0, "5D5/2", 2)` 和 `(0, "5D3/2", 2)`。这种情况没有磁矩。

下表中，C 是通道数，S 是自旋数，F 是能量点数，N 是原子数：

| 属性 | 类型 | 含义 |
|---|---|---|
| `channels` | (int32, str, int32) 的元组 | 每个通道的原子、赝轨道名称（全相对论时含 j，例如 `"5D5/2"`）和 l |
| `projected` | (S, C, F) float64 | 属于 `ProjectedDOS`：每个通道的态密度，单位 1/eV |
| `dos`、`energies`、`fermi`、`mesh` | | 属于 `ProjectedDOS`：与 `ElectronicDOS` 相同 |
| `populations` | (C,) float64 | 属于 `OrbitalPopulations`：每个通道的电子数，两种自旋之和 |
| `moments` | (C,) 或 (C, 3) float64 或 `None` | 属于 `OrbitalPopulations`：每个通道的磁矩，单位 μB。共线自旋时是数值，即自旋向上减自旋向下；有磁化强度的旋量配合标量相对论赝轨道时是矢量；其他情况为 `None` |
| `of_atoms()` | (N,) float64 | 属于 `OrbitalPopulations`：每个原子的电子数 |
| `atoms` | int32 | 属于 `OrbitalPopulations`：原子数 N |
| `spilling` | float64 | 电子态落在赝轨道之外的平均比例；`ProjectedDOS` 对你要求的能带求平均，`OrbitalPopulations` 对占据态求平均 |

`iron.with_columns(populations)` 在体系中加入 `lowdin_electrons` 列，即每个原子的电子数；考虑自旋时，还加入磁矩 `lowdin_moment`。

## 投影没有包含的部分 { #what-the-projections-leave-out }

赝轨道描述的是原子附近的态。远高于费米能级的态，以及原子之间的态，有一部分落在赝轨道之外。这一部分称为 spilling，各通道之和等于总态密度减去 spilling。

## 怎样计算 { #how-they-are-computed }

使用四面体方法时，每个四面体以各顶点投影的平均值为权重，得到通道的态密度。一组简并态平均分配它们的投影，否则投影会由本征求解器随机分配。如果计算使用了对称性，每个波矢星只计算一个波矢，再由对称操作把投影变换到相应的原子上。旋量的投影在每个波矢处都要计算，因为自旋会随对称操作转动。

<!-- translated from 146d5b1c2cd4 -->
