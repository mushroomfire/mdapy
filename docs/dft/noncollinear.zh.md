# 非共线磁性与自旋轨道耦合

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

以矢量给出磁矩使自旋非共线，`spin_orbit=True` 把电子的自旋与其运动耦合起来；两者都使能带成为旋量。

## 非共线磁性 { #noncollinear-magnetism }

`magmoms` 为矢量时自旋是非共线的：每条能带是由自旋向上和向下两部分组成的旋量，容纳一个电子，磁化强度是逐点转向的矢量场，例如阻挫磁体中的螺旋、三角和倾斜磁序：

<!-- skip-test -->
```python
import numpy as np

from mdapy.calculators import DFT

# triangle: 三角晶格的三个原子的 System，沿 a、b、c 周期；
# 磁矩在平面内互成 120 度
moments = 2.0 * np.array(
    [[np.cos(t), np.sin(t), 0.0] for t in np.radians([0, 120, 240])]
)
dft = DFT(800.0, kpoints=(6, 6, 8), magmoms=moments)
result = dft.compute(triangle, ("energy", "forces", "virial"))
dft.last["magnetization"]  # 晶胞磁矩矢量，接近零
dft.last["magnetic_moments"]  # (3, 3)：每个原子的矢量
```

按元素给出的映射中，矢量中间的单个数值表示沿 z 方向。只能靠转动磁矩才能达到的状态收敛很慢，因为角度是逐步弛豫的：应从接近目标状态的磁矩出发。

- **方向**：没有自旋轨道耦合时，能量只取决于磁矩之间的夹角。初始全部平行的磁矩给出与共线计算相同的能量、力、应力和能级。
- **对称性**：初始磁矩决定磁群，从而决定 k 点：保持磁矩不变的晶体操作，以及使磁矩反向、再与时间反演结合的操作。打破它的状态无法达到；`symmetry=False` 使磁矩可自由转动。
- **赝势**：模守恒、超软和 PAW。
- **与其他选项**：[DFT+U](functionals.md#dftu)、`precision="mixed"`、`start` 以及[电子结构](electronic-structure.md)对非共线自旋的支持与共线自旋相同；`hirshfeld` 和 `bader` 以矢量形式 (N, 3) 给出磁矩。

交换关联取沿局域磁化方向的密度 (n ± |**m**|)/2，与 Quantum ESPRESSO 相同。PBE、PBEsol 和 HSE06 的交换梯度修正则不同：当 |**m**| 远小于 n 时采用多共线方法（[Pu et al. 2023](../reference/references.md#pu2023)），即把共线修正对所有方向取平均，因为 (n ± |**m**|)/2 的修正在 **m** 消失处有尖点。因此对 PBE 和不平行的磁矩，能量与 Quantum ESPRESSO 不同；对 LDA 则一致。

差别并不小。在 bcc 铁中，一个相邻原子面间磁矩转过 45° 的螺旋，比共线铁磁体高 39 meV/原子，而按 |**m**| 的梯度计算则为 50 到 51 meV，MDAPY 和全电子程序 Elk 均如此（[验证](verification.md#iron-with-other-pseudopotentials-and-with-elk)）。其中一部分不论磁矩转得多小都存在：一旦自旋是非共线的，Elk 中铁磁体本身就比共线铁磁体高 6.5 meV/原子，因为 |**m**| 在原子之间磁化强度变号处有尖点。从非共线铁磁体起算，按 |**m**| 的形式仍使铁的该螺旋能量高 14 %，[FeGe](verification.md#fege) 的刚度高 19 %。转动磁矩的能量应在同一种形式内比较和用于训练。

## 自旋轨道耦合 { #spin-orbit-coupling }

`spin_orbit=True` 把电子的自旋与其绕原子核的运动耦合，使重元素的能级分裂十分之几 eV 到数 eV（如铅的 6p 或金和钨的 5d），并把磁化方向与晶体联系起来。能带与非共线自旋时一样是旋量，赝势是全相对论的：每个投影子属于一个 l 和一个总角动量 j = l ± 1/2，如 PseudoDojo 的 FR 赝势集。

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
dft.compute(iron)  # 沿 z 磁化；沿 x 给出另一个能量
```

- **不给 `magmoms`** 时磁化强度固定为零，如同 Quantum ESPRESSO 的 `domag = .false.`：非磁性晶体。
- **给出时**（沿 z 的数值或矢量），磁化方向改变能量。两个方向之间的能量差即磁各向异性能，微电子伏到毫电子伏量级，需要密的 k 点网格；[力定理](magnetic-anisotropy.md)可由一次共线自洽场得到它。
- **赝势**：全相对论的模守恒、超软和 PAW 赝势，如 pslibrary 的 `rel-pbe` 数据集。标量相对论赝势可与它们并用，对两种自旋作用相同。
- **不设 `spin_orbit`** 时，全相对论模守恒赝势按其标量相对论平均起作用，与 Quantum ESPRESSO 相同；超软和 PAW 的则被拒绝：应使用它们的标量相对论文件。
- **与其他选项**：支持非共线自旋所支持的各项。

投影子通过总角动量 j 的态起作用（[Theurich and Hill 2001](../reference/references.md#theurich2001)），超软和 PAW 赝势的投影子连同其缀加电荷（[Dal Corso and Mosca Conte 2005](../reference/references.md#dalcorso2005)，[Dal Corso 2010](../reference/references.md#dalcorso2010)）。

对 PBE 且初始全部平行的磁矩，梯度修正按 **m** 在该方向上投影的正负取号；当自旋轨道耦合使 **m** 与该方向的夹角越过 90° 时，符号发生跳变：这时 `pw.x` 的自洽场无法稳定。MDAPY 在那里取光滑的符号，因此带 PAW 的铁约 20 步收敛；其磁各向异性能与 `pw.x` 相差在 1 % 以内，磁矩小 0.01 到 0.04 μB。

<!-- translated from 837b2b3d7cb4 -->
