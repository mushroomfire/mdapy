# Dzyaloshinskii–Moriya 相互作用

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#dzyaloshinskiimoriya-interaction)</p>

在没有反演对称性的铁磁体中，自旋轨道耦合使磁矩偏好某一种旋转方向胜过另一种：这就是 Dzyaloshinskii–Moriya 相互作用（[Dzyaloshinsky 1958](../reference/references.md#dzyaloshinsky1958)，[Moriya 1960](../reference/references.md#moriya1960)）。它使 B20 晶体和薄膜出现长周期螺旋和斯格明子。`spiralization` 针对缓慢变化的磁矩给出它，方法是用小波矢平面[自旋螺旋](spin-spirals.md)及其上自旋轨道耦合的一阶项（[Heide et al. 2009](../reference/references.md#heide2009)）：

<!-- skip-test -->
```python
import numpy as np

import mdapy
from mdapy.calculators import DFT
from mdapy.properties.magnetism import spiralization

# FeGe，P2_1 3：铁和锗位于 (u, u, u) 及其三个像
a, rows = 4.670, []  # Å
for u in (0.134, 0.842):
    rows += [[u, u, u], [0.5 - u, -u, 0.5 + u], [-u, 0.5 + u, 0.5 - u], [0.5 + u, 0.5 - u, -u]]  # fmt: skip
crystal = mdapy.System(
    (np.array(rows) % 1.0) * a, mdapy.Box(np.eye(3) * a),
    elements=["Fe"] * 4 + ["Ge"] * 4,
)  # fmt: skip
# 全相对论赝势；沿螺旋方向取更多 k 点
dft = DFT(1100.0, kpoints=(8, 8, 24), smearing="fermi-dirac", sigma=0.05,
          tolerance=1e-8, magmoms={"Fe": 1.5}, pseudopotentials="pd-fr")  # fmt: skip
result = spiralization(crystal, dft, mesh=(16, 16, 24), log="fege.log")

print(result.tensor)  # 每晶胞 meV Å
print(result.density)  # mJ/m²
print(result.error)  # 拟合误差，每晶胞 meV Å
```

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `system` | System | | 晶胞，可含任意多个磁性原子 |
| `calculator` | DFT | | 铁磁体的计算器，带 `magmoms`，不带 `spin_spiral` 和 `spin_orbit`；全相对论模守恒赝势 |
| `mesh` | int32 或 (3,) int32 | 计算器的 k 点 | 沿每个倒格矢用于自旋轨道耦合的 k 点，在每个螺旋的密度下单遍计算 |
| `log` | str、路径或流 | None | 每个螺旋一行并即时写出，铁磁体在先：波矢、能量、磁矩、步数和一阶项 |

函数自行选择螺旋。螺旋沿晶体对称性确定整个张量所需的最少几个倒格矢方向：立方晶体或三重、四重对称的薄膜中只需一个。在等价的方向中取 k 点最多的矢量。沿含 N 个 k 点的矢量，波矢取其 2/N、4/N 和 6/N，因此 N 决定 q 有多小；N 至少为 12。像示例中那样拉长的网格用较少的 k 点就能得到小 q。

**q**/2 因此是一个 k 点。螺旋的两种自旋位于 **k** − **q**/2 和 **k** + **q**/2。除非它们是同一组点，否则即使在没有磁矩的晶体中，两者的求和也不同，相差一个与 q 成线性的量，看起来像这个相互作用。要使两者成为同一组点，只要 **q** 是 k 点即可；**q**/2 是 k 点时，这组点还与铁磁体的网格相同，使螺旋的能量可与铁磁体的能量比较。

有三项需要收敛，而 `error` 不包含其中任何一项：

- **自旋轨道耦合的 k 点** `mesh`。在金属中这是收敛最慢的一项。`mesh` 沿螺旋方向是计算器 k 点的整数倍，沿其他矢量可任意取。一遍计算的代价相当于自洽场的几步，因此密网格开销很小。
- **自洽场的 k 点**，即计算器的 `kpoints`。与能量不同，相互作用对自洽场缺失部分是一阶的，因此无论 `mesh` 多密，它的误差都保留。应在同一 `mesh` 下比较两个自洽场网格。
- **展宽和容差。** 容差取 1e-8 eV。使用宽展宽时应增加 `bands`：仍含电子的最高能带可能是一对自旋态中的一个，另一个就被漏掉了。超过满带的 1e-4 时给出警告。

`spirals` 给出两种网格上的一阶项 `dmi_x` 和 `field_x`，由此立刻看出 k 点离收敛还有多远。

## 结果 { #results }

`spiralization` 返回一个 `Spiralization`，其数组是只读的：

| 名称 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `tensor` | (3, 3) float64 | 每晶胞 meV Å | D：磁矩绕单位矢量 **n** 旋转、波矢 **q** 很小的螺旋，每晶胞能量为 **n** · D **q** |
| `density` | (3, 3) float64 | mJ/m² | D 除以晶胞体积 |
| `error` | float64 | 每晶胞 meV Å | 对 q 拟合的误差 |
| `stiffness` | (3, 3) float64 或 None | 每晶胞 meV Å² | 无自旋轨道耦合的平面螺旋能量 **q** · S **q** 中的 S；当螺旋方向不足以确定它时为 None |
| `spirals` | polars.DataFrame | | 每个螺旋一行：`q1`、`q2`、`q3`（分数），`qx`、`qy`、`qz`（1/Å），`energy`（每晶胞 meV，不含自旋轨道耦合，相对铁磁体），`dmi_x`、`dmi_y`、`dmi_z`（每晶胞 meV，磁矩绕 x、y、z 旋转的一阶项），`field_x`、`field_y`、`field_z`（自洽场 k 点上的同一量），`moment`（Bohr 磁子，各球磁矩中最大者）和 `iterations` |
| `mesh` | (3,) int32 | | 自旋轨道耦合的 k 点 |
| `field_mesh` | (3,) int32 | | 自洽场的 k 点 |

张量的行是轴 **n**，列是 **q** 的方向。沿 **q** 方向随 **r** 前进，磁矩绕 **n** 逆时针旋转。张量具有晶体的对称性：B20 晶体中为 D 乘单位矩阵；对称性 3m 或 4mm、法线沿 z 的薄膜中只有 D<sub>xy</sub> = −D<sub>yx</sub>。晶体的镜像给出相反的符号。

**拟合。** 三个螺旋的一阶项 A(q) 用 D q + c q³ + e q⁵ 拟合，恰好通过三点。`error` 是 D 与两种 D q + c q³ 拟合（分别取前两个螺旋和全部三个）结果的最大差别；若对称张量对能量的偏差更大，则取该偏差。三次项有多大取决于材料和 q 的范围：在 [FeGe](verification.md#fege) 中，它在第一个螺旋（0.11 1/Å）处是 D q 的 2 %，在第三个（0.34 1/Å）处约 15 %。只有多个 q 才能显现出它，因此用三个螺旋。当 `error` 相对 D 不小时，应沿螺旋方向增加 k 点。

B20 晶体中能量最低的波矢为 −D/2S，螺旋的螺距为 4πS/|D|。不要把它当作预言：对 FeGe，这类计算给出 [1000 到 1560 Å](verification.md#fege)，而实测为 700 Å。

`spiral_energies(system, calculator, q, spin_orbit=True)` 是其下一层：除能量外，它的 `SpiralEnergies` 还包含 `dmi`（(Q, 3) float64，磁矩绕 x、y、z 旋转的一阶项，meV 每磁性原子）和 `dmi_atoms`（(Q, N, 3) float64，每个原子的自旋轨道耦合部分）。每个螺旋的 **q**/2 必须是 k 点。

## 错误 { #errors }

当晶体对称性不允许这种相互作用（如有反演）、沿螺旋方向的 k 点少于 12、`mesh` 在这些方向上不是该 k 点数的整数倍时，`spiralization` 抛出 `InvalidParameter`。带 `spin_orbit` 的 `spiral_energies` 在 **q** 的一半不是 k 点时抛出它。两者在没有全相对论赝势时，以及遇到[螺旋](exchange.md#errors)不支持的设置（超软和 PAW 赝势、DFT+U、`"r2scan"`、`"hse"`、混合精度和约束磁矩）时都抛出它。单遍计算中某条能带不收敛时抛出 `CalculationFailed`。

## 定义 { #definition }

全相对论模守恒赝势精确地等于对两种自旋相同的部分加自旋轨道耦合。对每个 l，用 j = l ± 1/2 的投影子，

$$
V = \sum_l \frac{(l+1) V_{l+} + l V_{l-}}{2l+1}
  + \sum_l \frac{2}{2l+1} \left( V_{l+} - V_{l-} \right) \mathbf L \cdot \mathbf S .
$$

螺旋的自洽场取第一部分。（不带 `spin_orbit` 的计算器则对每对取一个平均投影子，与之接近但不相等。）第二部分中只有沿磁矩轴的 L<sub>n</sub>S<sub>n</sub> 有一阶贡献：其余分量随螺旋旋转，在晶体上抵消。由 Hellmann–Feynman 定理，自由能的改变等于第二部分在不含它时的能带中的期望值：

$$
E(\mathbf n, \mathbf q) = \mathbf n \cdot \mathbf A(\mathbf q), \qquad
A_a(\mathbf q) = \sum_{\mathbf k b} f_{\mathbf k b}
\langle \psi_{\mathbf k b} | \textstyle\sum_l \frac{2}{2l+1} (V_{l+} - V_{l-}) L_a S_z | \psi_{\mathbf k b} \rangle ,
$$

其中 S<sub>z</sub> 在自旋坐标架中沿该轴。因此一次自洽场就给出所有轴 **n** 的能量。晶胞中磁性原子间的相位由螺旋的自洽场决定，而不是固定为 **q** · **x**。**A** 是 **q** 的奇函数，D 是它在零点的斜率。对缓慢变化的单位磁化强度 **e**(**r**)，能量密度为

$$
w = \sum_{aj} \frac{D_{aj}}{V} \left( \mathbf e \times \partial_j \mathbf e \right)_a ,
$$

在 B20 晶体中为 −(D/V) **e** · (∇ × **e**)：通常写法 w = D **e** · (∇ × **e**) 中的 D 符号相反。负的 D 偏好右手螺旋。

**这是一阶方法。** 它在自旋轨道耦合相对交换劈裂很弱时成立。在铁和铂的一个测试晶体中，它比带完整耦合的超胞[大 7 到 18 %](verification.md#the-supercell-with-the-whole-coupling)；FeGe 的差别没有测过。不计算二阶项、原子对之间的相互作用 D<sub>ij</sub>，以及子格磁矩偏离螺旋平面的倾斜。

<!-- translated from 972d273ef2d2 -->
