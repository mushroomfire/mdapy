# 原子的电荷与磁矩 { #charges-and-moments-of-the-atoms }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

晶胞的电荷密度可以用三种方式分配给各原子：按 Hirshfeld 权重和按 Bader 分割面（在 [DFT](dft.md) 的每次计算中或之后进行），以及通过电子结构的[赝轨道投影](projections.md)。

## 在每次计算中 { #in-each-computation }

设置 `hirshfeld=True` 时，每次计算还按 Hirshfeld 方法把密度分给各原子：网格上的每个点按各自由原子（即赝势的自由原子）在该处的密度比例分给各原子。原子的电荷是其价电子数减去它分得的电子数，有自旋时其磁矩是它分得的磁化强度。它们保存在 `last` 中，并成为结果的 `hirshfeld_charge`（基本电荷）和 `hirshfeld_moment`（Bohr 磁子）两列，因而也进入 `attach` 和 `write` 给出的每个构型：

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.io import write

dft = DFT(600.0, magmoms={"Fe": 2.5, "Ni": 0.6}, hirshfeld=True)
frame = dft.compute(system, ("energy", "forces", "virial")).attach(system)
frame["hirshfeld_charge"], frame["hirshfeld_moment"]
write("labels.xyz", frame)  # 带这两列
```

各份额覆盖整个晶胞，因此无论晶胞如何，中性晶胞中电荷之和为零，磁矩之和等于 `magnetization`；超软和 PAW 赝势的缀加电荷计入在内，PAW 的单中心修正不计入。与球内磁矩不同，它们不需要半径，并且随原子运动平滑变化，这正是电荷和磁矩模型的标签所需要的。它们依赖于赝势，因为赝势的自由原子决定份额：只应在用相同文件计算的标签之间比较。

设置 `bader=True` 时，每次计算还按 Bader 零通量面分割密度，做法同 [`ElectronicStructure.bader`](#bader-charges-of-a-ground-state)：`last` 保存 `bader_charges`、`bader_volumes`（Å³），有自旋时还有 `bader_moments`；结果中有 `bader_charge`、`bader_volume` 和 `bader_moment` 列。Bader 电荷比 Hirshfeld 电荷大（后者把每个点分给附近所有原子），并且当原子运动使零通量面越过密度的某个鞍点时会发生跳变。

## 基态的 Bader 电荷 { #bader-charges-of-a-ground-state }

`bader()` 按价电子密度梯度的零通量面把它分给各原子（[Bader 1990](../reference/references.md#bader1990)）：每个极大值点的盆，即沿密度上升能到达它的那些点。每个原子得到其盆内的电子、等于价电子数减去这些电子的电荷以及盆的体积：

<!-- skip-test -->
```python
import numpy as np

import mdapy
from mdapy.properties.electronic import electronic_structure
from mdapy.transform import replicate
from mdapy.visualization import render

# 金红石
a, c, u = 4.594, 2.959, 0.305
box = mdapy.Box(np.diag([a, a, c]))
fractions = [[0, 0, 0], [0.5, 0.5, 0.5], [u, u, 0], [1 - u, 1 - u, 0],
             [0.5 + u, 0.5 - u, 0.5], [0.5 - u, 0.5 + u, 0.5]]  # fmt: skip
rutile = mdapy.System(
    np.array(fractions) @ box.matrix, box, elements=["Ti"] * 2 + ["O"] * 4
)
structure = electronic_structure(rutile, DFT(1000.0, smearing="gaussian", sigma=0.05))
bader = structure.bader()
bader.charges  # e：Ti 上 2.27，O 上 -1.13
bader.volumes  # Å³：7.2 和 12.0
charged = replicate(rutile.with_columns(bader), (3, 3, 1))  # bader_charge, bader_volume
render(charged, "images/electronic-bader.png", color="bader_charge", colormap="coolwarm",
       value_range=(-2.5, 2.5), legend="Bader charge (e)", radius=0.5, view="top")  # fmt: skip
```

![金红石的 Bader 电荷](images/electronic-bader.png)

*沿 c 方向看的金红石，每个原子按其 Bader 电荷着色：钛给出 2.27 个电子给氧，化学式中的两个氧各得 1.13 个。*

| 属性 | 类型 | 含义 |
|---|---|---|
| `charges` | (N,) float64 | 每个原子的价电子数减去其盆内电子数，e |
| `volumes` | (N,) float64 | 每个盆的体积，Å³ |
| `moments` | (N,) float64 或 `None` | 有自旋时每个盆的磁化强度，μB |
| `nonnuclear` | (A, 3) float64 | 距所有原子超过 0.53 Å 的极大值点位置（Å） |
| `vacuum_electrons`、`vacuum_volume` | float64 | 真空区的电子数和体积（Å³） |

`system.with_columns(bader)` 添加 `bader_charge`、`bader_volume` 列，有自旋时还添加 `bader_moment`。

盆的划分采用 [Yu and Trinkle (2011)](../reference/references.md#yu2011) 的权重方法：密度网格上的每个点按通过其 Voronoi 胞各面的通量比例分给密度更高的近邻，适用于任意晶胞，因此盆交界面上的点按比例分给两边，电荷随网格加密快速收敛。赝势的价电子密度未必在原子核处有极大值：盆按价电子密度加上赝势的部分芯电荷划分，后者在核处形成极大值，正如 VASP 电荷的分割面是含芯电子的全电子密度的分割面；计数的电子是价电子，含超软和 PAW 赝势的缀加电荷。远离所有原子的极大值（低密度金属可能出现）把其盆归给最近的原子，并列在 `nonnuclear` 中。在含芯电荷的密度低于 1e-3 e/Å³ 处（即真空中），这些点不属于任何原子。有自旋时，磁化强度按相同的盆分配，因此各磁矩之和等于总磁化强度。

<!-- translated from a41f3e7e71c0 -->
