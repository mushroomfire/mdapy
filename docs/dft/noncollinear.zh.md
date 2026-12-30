# 非共线磁性与自旋轨道耦合

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

共线自旋时，每个磁矩都沿同一条轴朝上或朝下。有两个参数可以突破这个限制。`magmoms` 用矢量设置时，磁矩可以指向任意方向；`spin_orbit=True` 则把电子的自旋与它的运动耦合起来。这两种情况下，能带都变成旋量，每条能带有自旋向上和自旋向下两个分量，只容纳一个电子而不是两个。

## 非共线磁性 { #noncollinear-magnetism }

计算螺旋磁序，以及阻挫磁体的三角磁序和倾斜磁序时，用矢量设置 `magmoms`。这时磁化强度是一个矢量场，每一点的方向都可以不同：

<!-- skip-test -->
```python
import numpy as np

from mdapy.calculators import DFT

# triangle: 三角晶格的三个原子的 System，沿 a、b、c 都是周期性的；
# 磁矩在平面内互成 120 度
moments = 2.0 * np.array(
    [[np.cos(t), np.sin(t), 0.0] for t in np.radians([0, 120, 240])]
)
dft = DFT(800.0, kpoints=(6, 6, 8), magmoms=moments)
result = dft.compute(triangle, ("energy", "forces", "virial"))
dft.last["magnetization"]  # 晶胞磁矩矢量，接近零
dft.last["magnetic_moments"]  # (3, 3)：每个原子的矢量
```

按元素设置的字典中，如果有的元素是矢量，有的是数值，数值就表示沿 z 的磁矩。怎样把磁矩画成箭头，见[振动与磁结构](../analysis/visualization/vibrations-and-moments.md#magnetic-structures)。

自洽计算中，磁矩转动得很慢。初始磁矩应接近你要找的态。

- **方向。** 不考虑自旋轨道耦合时，能量只取决于磁矩之间的夹角。如果所有初始磁矩相互平行，能量、力、应力和能级就与共线计算相同。
- **对称性。** 初始磁矩决定磁群，磁群用来约化 k 点。它包含使磁矩保持不变的晶体对称操作，以及使磁矩反向、并与时间反演结合的操作。计算不能达到破坏这种对称性的态。设置 `symmetry=False` 后，磁矩可以自由转动。
- **赝势。** 模守恒、超软和 PAW 赝势都可以使用。HSE06 需要模守恒赝势。
- **其他参数。** [DFT+U](functionals.md#dftu)、`precision="mixed"` 和 `start` 的用法与共线自旋相同，`hirshfeld` 和 `bader` 返回的磁矩是矢量，形状为 (N, 3)。`"r2scan"` 和 `"kdt16"` 泛函不支持非共线自旋。[电子结构](electronic-structure.md)中，`cohp` 以及对外场和原子位移的响应不支持非共线自旋。

### 磁矩转动时的交换关联 { #exchange-and-correlation-of-turning-moments }

在每一点，交换关联由沿局部磁化方向的两个密度 (n ± |**m**|)/2 计算，与 Quantum ESPRESSO 相同。所以使用 LDA 时，两个程序的结果一致。

PBE、PBEsol 和 HSE06 中交换的梯度修正则不同。在 **m** 为零的地方，(n ± |**m**|)/2 的梯度有尖点。因此，在 |**m**| 远小于 n 的地方，MDAPY 使用 multi-collinear 方法（[Pu 等 2023](../reference/references.md#pu2023)），把共线的修正对所有方向求平均。所以使用 PBE 且磁矩不平行时，能量与 Quantum ESPRESSO 不同。

这个差别并不小。以 bcc 铁的一种自旋螺旋为例，相邻原子层的磁矩转过 45°。MDAPY 得到的能量比共线铁磁态高 39 meV/原子。如果使用 |**m**| 的梯度，不论用 MDAPY 还是全电子程序 Elk，结果都是 50 到 51 meV（[比较的细节](verification.md#iron-with-other-pseudopotentials-and-with-elk)）。

不论磁矩转动多小，这个差别都有一部分存在。在原子之间，磁化强度会变号，|**m**| 在那里有尖点。因此，即使同样是铁磁体，Elk 的非共线计算也比共线计算高 6.5 meV/原子。以非共线计算的铁磁体为参照，使用 |**m**| 的形式仍使铁的自旋螺旋能量升高 14%，使 [FeGe](verification.md#fege) 的刚度升高 19%。

所以，只能在同一种形式之内比较磁矩转动后的能量，也不要在一个训练集中混用两种形式。

## 自旋轨道耦合 { #spin-orbit-coupling }

`spin_orbit=True` 把电子的自旋与它绕原子核的运动耦合起来。这会使重元素的能级分裂零点几 eV 到几 eV，例如铅的 6p 能级，以及金和钨的 5d 能级。它还使磁化方向与晶体的取向联系起来。

计算需要全相对论赝势，例如 PseudoDojo 的 FR 赝势表。这种赝势的每个投影子都对应一个角动量 l 和一个总角动量 j = l ± 1/2。

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.phonons import primitive_cell

gold = primitive_cell(build_crystal("fcc", 4.08, elements="Au"))
iron = primitive_cell(build_crystal("bcc", 2.83, elements="Fe"))
dft = DFT(800.0, kpoints=(8, 8, 8), spin_orbit=True, pseudopotentials="pd-fr")
result = dft.compute(gold, ("energy", "forces", "virial"))  # 无磁化

dft = DFT(1200.0, kpoints=(12, 12, 12), spin_orbit=True,
          magmoms=[[0.0, 0.0, 2.5]], pseudopotentials="pd-fr")  # fmt: skip
dft.compute(iron)  # 沿 z 磁化；沿 x 磁化时能量不同
```

- **不设置 `magmoms`** 时，磁化强度保持为零，相当于 Quantum ESPRESSO 的 `domag = .false.`。非磁性晶体用这种设置。
- **设置 `magmoms`** 时，数值表示沿 z 的磁矩，也可以用矢量。这时能量与磁化方向有关，两个方向的能量之差就是磁各向异性能。它只有几 μeV 到几 meV，需要很密的 k 点网格。用[力定理](magnetic-anisotropy.md)，只需一次共线计算就能得到。
- **赝势。** 全相对论的模守恒、超软和 PAW 赝势都可以使用，例如 pslibrary 的 `rel-pbe` 数据集。它们可以与标量相对论赝势混用，后者对两种自旋的作用相同。
- **不设置 `spin_orbit` 时使用全相对论赝势。** 模守恒赝势会平均成标量相对论赝势，与 Quantum ESPRESSO 相同。超软和 PAW 赝势会被拒绝，应改用相应的标量相对论文件。
- **其他参数。** 支持的参数与非共线自旋相同，只是 DFT+U 需要模守恒赝势。

### 怎样计算 { #how-it-is-computed }

投影子作用在总角动量为 j 的态上（[Theurich 和 Hill 2001](../reference/references.md#theurich2001)）。使用超软和 PAW 赝势时，计算包含缀加电荷（[Dal Corso 和 Mosca Conte 2005](../reference/references.md#dalcorso2005)、[Dal Corso 2010](../reference/references.md#dalcorso2010)）。

使用 PBE 且所有初始磁矩相互平行时，梯度修正使用 **m** 沿磁矩方向的符号。自旋轨道耦合会使某些点的 **m** 偏离这个方向超过 90°，符号在那里跳变，`pw.x` 的计算因此稳定不下来。MDAPY 改用平滑的符号函数，使 PAW 的铁在 20 步左右收敛。磁各向异性能与 `pw.x` 的值相差不超过 1%，磁矩小 0.01 到 0.04 μB。

<!-- translated from e9f4419d81ac -->
