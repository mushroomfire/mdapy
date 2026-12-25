# Dzyaloshinskii–Moriya 相互作用

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#dzyaloshinskiimoriya-interaction)</p>

在没有反演对称性的铁磁体中，自旋轨道耦合使磁矩更倾向于朝某一个方向旋转，而不是相反的方向。这就是 Dzyaloshinskii–Moriya 相互作用（[Dzyaloshinsky 1958](../reference/references.md#dzyaloshinsky1958)，[Moriya 1960](../reference/references.md#moriya1960)）。B20 结构的晶体和薄膜中的长周期螺旋和斯格明子就由它产生。

`spiralization` 计算磁矩在空间中缓慢变化时这种相互作用的强度。它计算波矢很小的平面[自旋螺旋](spin-spirals.md)，再以一阶微扰加上自旋轨道耦合（[Heide 等 2009](../reference/references.md#heide2009)）：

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
| `system` | System | | 晶胞，可以包含任意多个磁性原子 |
| `calculator` | DFT | | 铁磁体的计算器。它需要 `magmoms` 和全相对论模守恒赝势，但不能设置 `spin_spiral` 或 `spin_orbit` |
| `mesh` | int32 或 (3,) int32 | 计算器的 k 点 | 计算自旋轨道耦合所用的 k 点，即沿各倒格矢的数目。MDAPY 用每个螺旋的密度，在这些 k 点上求解一次能带 |
| `log` | str、路径或流 | None | 文件或流，每算完一个螺旋就立即写入一行，铁磁体排在最前。内容为波矢、能量、磁矩、步数和一阶能量 |

## 螺旋的选取 { #the-spirals }

`spiralization` 自己选取螺旋。它们沿尽可能少的几个倒格矢，只要结合晶体的对称性足以确定整个张量。在立方晶体以及具有三重或四重对称性的薄膜中，一个矢量就够了。如果几个矢量同样合适，就选 k 点最多的那个。

沿一个有 N 个 k 点的矢量，三个波矢 **q** 分别是该倒格矢的 2/N、4/N 和 6/N。因此 N 决定 **q** 能有多小，它至少为 12。像例子中那样拉长的网格，用不多的 k 点就能得到小的 **q**。

这样选取时，**q**/2 总是一个 k 点。这一点很重要，因为螺旋的两种自旋分别位于 **k** − **q**/2 和 **k** + **q**/2。如果这两组点不相同，那么即使晶体没有磁矩，两组点上的求和也不同，差值与 **q** 成正比，看起来就像这种相互作用。要让两组点相同，只需 **q** 是一个 k 点。而当 **q**/2 是 k 点时，它们还与铁磁体的网格相同，因此螺旋的能量可以与铁磁体的能量相比较。

## 收敛 { #convergence }

有三项需要收敛。结果中的 `error` 不包含其中任何一项。

- **自旋轨道耦合的 k 点，** 即 `mesh`。在金属中，这一项收敛得最慢。在螺旋的方向上，`mesh` 必须是计算器 k 点数的整数倍；在其他方向上可以任意选取。这一步的耗时只相当于自洽计算的几步，所以很密的网格代价也不大。
- **自洽计算的 k 点，** 即计算器的 `kpoints`。密度的误差对能量没有一阶影响，但对这种相互作用有。所以无论 `mesh` 多密，这个误差都会保留。应在相同的 `mesh` 下比较两种 `kpoints`。
- **展宽和容差。** 容差取 1e-8 eV。展宽较大时应增大 `bands`：如果最高的能带仍有电子，它可能属于一对自旋相反的能带，而另一条没有被计算。当这条能带中的电子超过满带的 1e-4 时，MDAPY 会发出警告。

从 `spirals` 表可以直接看出 k 点离收敛还有多远，因为它列出两套网格上的一阶能量：`dmi_x` 对应 `mesh`，`field_x` 对应计算器的 k 点。

## 结果 { #results }

`spiralization` 返回 `Spiralization`，其中的数组都是只读的：

| 名称 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `tensor` | (3, 3) float64 | 每晶胞 meV Å | D。若螺旋的 **q** 很小，磁矩绕单位矢量 **n** 旋转，则每晶胞的能量为 **n** · D **q** |
| `density` | (3, 3) float64 | mJ/m² | D 除以晶胞体积 |
| `error` | float64 | 每晶胞 meV Å | 对 q 拟合的误差（见下文） |
| `stiffness` | (3, 3) float64 或 None | 每晶胞 meV Å² | S，即交换刚度。没有自旋轨道耦合时，平面螺旋的能量为 **q** · S **q**。螺旋的方向不足以确定它时为 None |
| `spirals` | polars.DataFrame | | 每个螺旋一行：`q1`、`q2`、`q3`（分数坐标），`qx`、`qy`、`qz`（1/Å），`energy`（每晶胞 meV，相对于铁磁体，不含自旋轨道耦合），`dmi_x`、`dmi_y`、`dmi_z`（每晶胞 meV，磁矩绕 x、y、z 旋转时自旋轨道耦合的一阶能量），`field_x`、`field_y`、`field_z`（同一个量，但在自洽计算的 k 点上），`moment`（Bohr 磁子，各原子球内磁矩的最大值）和 `iterations` |
| `mesh` | (3,) int32 | | 计算自旋轨道耦合的 k 点 |
| `field_mesh` | (3,) int32 | | 自洽计算的 k 点 |

**张量。** `tensor` 和 `density` 的行对应转轴 **n** 的方向，列对应 **q** 的方向。当 **r** 沿 **q** 前进时，磁矩绕 **n** 逆时针旋转。张量具有晶体的对称性。在 B20 晶体中，它等于 D 乘以单位矩阵。对法线沿 z、对称性为 3m 或 4mm 的薄膜，只有 D<sub>xy</sub> = −D<sub>yx</sub> 不为零。对晶体的镜像，张量的符号相反。

**拟合。** MDAPY 用 D q + c q³ + e q⁵ 拟合三个螺旋的一阶能量 A(q)，拟合曲线经过全部三个点。为估计误差，还用 D q + c q³ 拟合两次，一次只用前两个螺旋，一次用全部三个。`error` 是这些拟合之间 D 的最大变化。如果具有晶体对称性的张量与螺旋斜率的偏差比这更大，`error` 就取这个偏差。

三次项有多大取决于材料和 q 的范围，而且只有用多个 q 才能看出来，所以要计算三个螺旋。在 [FeGe](verification.md#fege) 中，第一个螺旋（0.11 1/Å）处的三次项是 D q 的 2 %，第三个螺旋（0.34 1/Å）处约为 15 %。如果 `error` 与 D 相比不算小，应增加螺旋方向上的 k 点。

**螺距。** 在 B20 晶体中，波矢为 −D/2S 时能量最低，螺旋的螺距为 4πS/|D|。不要把它当作预测值。对 FeGe，这类计算得到 [1000 到 1560 Å](verification.md#fege)，而实验测得的螺距是 700 Å。

**单个螺旋的能量。** `spiral_energies(system, calculator, q, spin_orbit=True)` 计算你指定的螺旋，每个螺旋的 **q**/2 必须是 k 点。它返回的 `SpiralEnergies` 除能量外还有两个数组，单位都是每个磁性原子 meV：`dmi`，(Q, 3) float64，磁矩绕 x、y、z 旋转时的一阶能量；`dmi_atoms`，(Q, N, 3) float64，每个原子的自旋轨道耦合的贡献。

## 错误 { #errors }

以下情况 `spiralization` 抛出 `InvalidParameter`：

- 晶体的对称性不允许这种相互作用，例如有反演对称性；
- 螺旋方向上的 k 点少于 12 个；
- `mesh` 不是螺旋方向上 k 点数的整数倍。

`spin_orbit=True` 时，如果 **q**/2 不是 k 点，`spiral_energies` 抛出该异常。

如果没有任何全相对论赝势，`spiralization` 以及 `spin_orbit=True` 时的 `spiral_energies` 也会抛出该异常。对[自旋螺旋](exchange.md#errors)不支持的各种设置，两个函数都会抛出该异常：超软赝势和 PAW 赝势、计算器设置了 `spin_orbit`、DFT+U、`"r2scan"`、`"hse"`、混合精度、约束磁矩、`total_magnetization` 和 `relax_moments`。

如果有螺旋不收敛，或者有能带在计算自旋轨道耦合的 k 点上不收敛，则抛出 `CalculationFailed`。

## 定义 { #definition }

全相对论模守恒赝势可以严格地分成两部分：一部分对两种自旋相同，另一部分是自旋轨道耦合。用 j = l ± 1/2 的分量 $V_{l\pm}$ 表示，即

$$
V = \sum_l \frac{(l+1) V_{l+} + l V_{l-}}{2l+1}
  + \sum_l \frac{2}{2l+1} \left( V_{l+} - V_{l-} \right) \mathbf L \cdot \mathbf S .
$$

螺旋的自洽计算使用第一个求和。（在其他不设置 `spin_orbit` 的计算中，计算器把每对投影子平均成一个，这与第一个求和接近，但不相等。）在第二个求和中，只有沿磁矩转轴的 L<sub>n</sub>S<sub>n</sub> 有一阶贡献。其他分量随螺旋旋转，在整个晶体中相互抵消。由 Hellmann–Feynman 定理，自由能的变化等于这一项在不含它的能带中的期望值：

$$
E(\mathbf n, \mathbf q) = \mathbf n \cdot \mathbf A(\mathbf q), \qquad
A_a(\mathbf q) = \sum_{\mathbf k b} f_{\mathbf k b}
\langle \psi_{\mathbf k b} | \textstyle\sum_l \frac{2}{2l+1} (V_{l+} - V_{l-}) L_a S_z | \psi_{\mathbf k b} \rangle ,
$$

其中 S<sub>z</sub> 沿自旋坐标系中的转轴方向。因此，一次自洽计算就足以得到所有转轴 **n** 的结果。晶胞中各磁性原子之间的相位由螺旋的自洽计算得到，并不固定为 **q** · **x**。

**A** 是 **q** 的奇函数，D 是它在零点的斜率。对缓慢变化的单位磁化强度 **e**(**r**)，能量密度为

$$
w = \sum_{aj} \frac{D_{aj}}{V} \left( \mathbf e \times \partial_j \mathbf e \right)_a ,
$$

在 B20 晶体中，它等于 −(D/V) **e** · (∇ × **e**)。因此，这里的 D 与常见形式 w = D **e** · (∇ × **e**) 中的 D 符号相反。D 为负时，右手螺旋的能量更低。

**这是一阶方法。** 只有自旋轨道耦合比交换劈裂弱得多时，它才成立。在一个铁铂测试晶体中，它的结果比包含完整耦合的超胞[大 7 到 18 %](verification.md#the-supercell-with-the-whole-coupling)。对 FeGe，这个差别有多大还不知道。MDAPY 不计算二阶项、原子对之间的相互作用 D<sub>ij</sub>，也不计算亚晶格磁矩偏离螺旋平面的倾斜。

<!-- translated from 6d5a5b91207a -->
