# 原子的电荷与磁矩 { #charges-and-moments-of-the-atoms }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

要给每个原子指定电荷和磁矩，就必须把晶胞的电子密度分给各个原子。MDAPY 有三种分法：

- **Hirshfeld** 按自由原子密度的比例，把空间中的每个点分给附近的原子。[DFT](dft.md) 可以在每次计算中同时求出这种电荷。
- **Bader** 用原子之间的曲面切分电子密度。这种电荷可以在每次计算中求出，也可以事后由电子结构计算。
- **Löwdin** 把电子结构中的态[投影到赝轨道](projections.md)上。

## 在每次计算中 { #in-each-computation }

设置 `hirshfeld=True` 后，每次计算还会求出 Hirshfeld 电荷。网格上的每个点按比例分给各原子，比例取自由原子在该点的密度，自由原子的密度来自赝势。原子的电荷等于它的价电子数减去它分到的电子数。有自旋时，原子的磁矩就是它分到的磁化强度。

电荷和磁矩保存在 `last` 中。计算结果也包含它们，列名为 `hirshfeld_charge`（基本电荷）和 `hirshfeld_moment`（Bohr 磁子），因此 `attach` 会把它们加入原子体系，`write` 会把它们写入每一帧：

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.io import write

dft = DFT(600.0, magmoms={"Fe": 2.5, "Ni": 0.6}, hirshfeld=True)
frame = dft.compute(system, ("energy", "forces", "virial")).attach(system)
frame["hirshfeld_charge"], frame["hirshfeld_moment"]
write("labels.xyz", frame)  # 带这两列
```

各原子分到的部分合起来覆盖整个晶胞。因此，中性晶胞的电荷之和为零，磁矩之和等于 `magnetization`。这里的密度包含超软赝势和 PAW 赝势的缀加电荷，但不包含 PAW 的单中心修正。

与球内的磁矩不同，Hirshfeld 电荷和磁矩不需要指定半径，而且随原子的移动平滑变化，因此适合作为电荷模型和磁矩模型的标签。它们依赖于赝势，因为自由原子由赝势决定，所以只能比较用相同赝势文件算出的标签。

设置 `bader=True` 后，每次计算还会求出 Bader 电荷，方法与 [`ElectronicStructure.bader`](#bader-charges-of-a-ground-state) 相同。这时 `last` 包含 `bader_charges`、`bader_volumes`（Å³），有自旋时还有 `bader_moments`；计算结果则有 `bader_charge`、`bader_volume` 和 `bader_moment` 三列。

Bader 电荷比 Hirshfeld 电荷大，因为 Hirshfeld 方法把每个点分给附近的所有原子。原子移动时，如果两个原子之间的分界面越过电子密度的鞍点，Bader 电荷会发生跳变。

## 基态的 Bader 电荷 { #bader-charges-of-a-ground-state }

`bader()` 沿梯度通量为零的曲面切分价电子密度（[Bader 1990](../reference/references.md#bader1990)）。这些曲面在密度的每个极大值周围围出一个盆：从盆内任一点出发，沿密度上升的方向都会到达这个极大值。原子的电荷等于它的价电子数减去盆内的电子数。`bader()` 还返回每个盆的体积：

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

*沿 c 方向看的金红石，每个原子按 Bader 电荷着色。每个钛原子失去 2.27 个电子，化学式单元中的两个氧原子各得到 1.13 个。*

| 属性 | 类型 | 含义 |
|---|---|---|
| `charges` | (N,) float64 | 每个原子的价电子数减去盆内的电子数，e |
| `volumes` | (N,) float64 | 每个盆的体积，Å³ |
| `moments` | (N,) 或 (N, 3) float64，或 `None` | 有自旋时每个盆的磁矩，μB；非共线自旋时为矢量 |
| `nonnuclear` | (A, 3) float64 | 与所有原子的距离都大于 0.53 Å 的极大值的位置，Å |
| `vacuum_electrons`、`vacuum_volume` | float64 | 真空中的电子数和真空的体积（Å³） |

`system.with_columns(bader)` 添加 `bader_charge` 和 `bader_volume` 列，有自旋时还添加 `bader_moment` 列。

**网格上的做法。** MDAPY 使用 [Yu 与 Trinkle (2011)](../reference/references.md#yu2011) 的权重方法。密度网格上的每个点把自己的电子分给密度更高的相邻点，比例由穿过其 Voronoi 胞各个面的通量决定。因此，两个盆交界处的点分别有一部分属于两边；无论晶胞是什么形状，电荷都随网格加密很快收敛。

**原子核处。** 赝势的价电子密度在原子核处不一定有极大值。因此 MDAPY 用价电子密度加上赝势的部分芯电荷来确定盆，芯电荷会在核处产生极大值。用 VASP 计算 Bader 电荷时也是类似的做法，分界面由包含芯电子的全电子密度确定。计数时只计价电子，其中包括超软赝势和 PAW 赝势的缀加电荷。

**原子之间的极大值。** 低密度金属的电子密度可能在远离所有原子的地方有极大值。这个盆归最近的原子所有，它的位置列在 `nonnuclear` 中。

**真空。** 如果某点的密度（包括芯电荷）低于 1e-3 e/Å³，这个点不属于任何原子。这些点的电子数和体积记在 `vacuum_electrons` 和 `vacuum_volume` 中。

**磁矩。** 有自旋时，磁化强度按同样的盆来分，因此各原子的磁矩之和等于总磁矩。

<!-- translated from 38517eaf36db -->
