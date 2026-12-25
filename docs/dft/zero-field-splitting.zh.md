# 零场分裂

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#zero-field-splitting)</p>

自旋为 1 或更大时，即使没有磁场，能级也会分裂。金刚石中带负电的氮-空位色心是三重态，分裂为 2.87 GHz。这种色心用作磁力计和量子比特，依靠的就是这个频率。

未配对电子的磁偶极子相互作用，由此产生一部分分裂，`zero_field_splitting` 计算的就是这一部分。它使用自洽计算得到的占据轨道，返回自旋 Hamilton 量 $\mathbf S\cdot\mathbf D\cdot\mathbf S$ 中的张量 **D**、以 MHz 为单位的参数 D 和 E，以及主轴。它是 `ElectronicStructure` 的方法，这个对象由 [`electronic_structure(system, dft)`](electronic-structure.md) 返回。

下面的例子计算氮-空位色心，即空位旁有一个氮原子，立方晶胞有 64 个位点。晶胞比中性时多一个电子，磁矩为 2 Bohr 磁子，因此是三重态：

<!-- skip-test -->
```python
import numpy as np

from mdapy import System
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.simulation import minimize
from mdapy.visualization import render

diamond = build_crystal("diamond", 3.567, elements="C", repeat=(2, 2, 2))  # 64 个原子
distance = np.linalg.norm(diamond["positions"] - 3.567, axis=1)  # 到中间原子的距离
cell = diamond.filter(distance > 0.1)  # 空位周围的 63 个原子
near = np.flatnonzero(distance[distance > 0.1] < 1.6)  # 它的四个近邻
elements = ["C"] * 63
elements[near[0]] = "N"
center = System(cell["positions"], cell.box, elements=elements)
moments = np.zeros(63)
moments[near[1:]] = 0.7  # 在三个碳原子的悬挂键上
dft = DFT(
    800.0, kpoints=(1, 1, 1), smearing="fixed",
    charge=-1, total_magnetization=2, magmoms=moments,
)  # fmt: skip
relaxed = minimize(center, dft, max_force=0.02).system
result = electronic_structure(relaxed, dft)
zfs = result.zero_field_splitting()
zfs.D, zfs.E  # 3097 和 0.00 MHz
zfs.axes[2]  # 沿 [1, -1, -1]，从空位指向氮原子，或反向
zfs.spin, zfs.spin_squared  # 1.0, 2.010
m = result.magnetization()  # μB/Å³
render(
    relaxed,
    "images/zero-field-nv.png",
    radius=0.25,
    mesh=m.isosurface(0.06),
    mesh_color="#d32b48",
)
```

![金刚石中带负电的氮-空位色心的自旋密度](images/zero-field-nv.png){ width="60%" }

*磁化强度为 0.06 μB/Å³ 的等值面。两个未配对电子分布在空位周围三个碳原子的悬挂键上，氮原子（蓝色）几乎没有磁化。*

这个色心有三重轴，所以 E 为零。计算得到的 D 为 3097 MHz，大于测量值 2872 MHz（[Felton et al. 2009](../reference/references.md#felton2009)），因为单个行列式高估了自旋极化的作用（[见下文](#the-unpaired-electrons-and-the-others)）。

63 个原子的晶胞只是示例，并没有收敛。215 个原子时，D 约小 4 %，而只计未配对电子的 D 约大 1.5 %。与实验比较之前，要先比较几个逐渐增大的晶胞。截断能的影响较小：1100 eV 使结果增大 0.2 %。

`zero_field_splitting` 在 Γ 点重新求解一遍所有的占据带，耗时与自洽计算差不多，几百个原子的晶胞最多为自洽计算的两倍。

## 结果 { #results }

`zero_field_splitting` 返回一个 `ZeroFieldSplitting`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `tensor` | (3, 3) float64 | MHz | **D**，直角坐标，对称，迹为零 |
| `D` | float64 | MHz | 绝对值最大的主值（即沿 z 的主值）的 3/2 |
| `E` | float64 | MHz | 沿 x 和沿 y 的主值之差的一半，与 `D` 同号，大小至多为它的三分之一；有三重或更高的对称轴时为零 |
| `axes` | (3, 3) float64 | | 主轴 x、y、z，每行一个，构成右手系的单位矢量组 |
| `unpaired` | (3, 3) float64 | MHz | 只计未配对电子的张量（[见下文](#the-unpaired-electrons-and-the-others)） |
| `spin` | float64 | | S，两种自旋的电子数之差的一半 |
| `spin_squared` | float64 | | 占据轨道的 S² 期望值 |

1 cm⁻¹ 等于 29 979 MHz。三重态的能级位于 D/3 + E、D/3 − E 和 −2D/3。

## 适用条件 { #what-it-takes }

- **k 点。** 只能用 Γ 点，`kpoints=(1, 1, 1)`，也就是大晶胞中的缺陷或盒子中的分子。
- **自旋。** 自旋必须是共线的，N↑ − N↓ 为 2 或更大，每条能带必须全满或全空。设置 [`total_magnetization`](fixed-moment.md) 和 `smearing="fixed"` 可以保证这两点。
- **电荷。** 晶胞可以[带电荷](charged-cells.md)。电荷只通过轨道影响结果，因为使晶胞保持中性的背景没有自旋。
- **赝势。** 必须是模守恒赝势。超软和 PAW 赝势的光滑轨道在原子附近缺少一部分电荷，而同一原子上的两个电子正是在那里相互作用最强。对碳的 2p 电子，结果会小 24 %，所以使用这两种赝势会报错。

## 盒子 { #the-box }

每个电子只与一定距离以内的电子相互作用，这个距离是盒子最小厚度的一半。更远的部分都不计入，包括缺陷的周期镜像。只要自旋密度的范围不到盒子的一半，得到的就是单独一个缺陷的结果。盒子更小时会有误差，它随尺寸增大而减小，比尺寸的任何幂次都快。

其他程序对所有镜像求和，但不含 G = 0 的项（[Rayson and Briddon 2008](../reference/references.md#rayson2008)）。它们的结果因此包含其他晶胞的场，这部分贡献一般按 1/L³ 减小，在立方盒子中按 1/L⁵ 减小。无论用哪种方法，轨道本身仍随晶胞尺寸变化。

## 未配对电子与其他电子 { #the-unpaired-electrons-and-the-others }

`tensor` 是由所有占据轨道构成的行列式的期望值，用 Kohn-Sham 轨道计算时，通常引用的就是这个值。它由两部分组成：

- N↑ − N↓ 个未配对电子的贡献，即 `unpaired`；
- 配对电子的贡献。未配对电子使每一对电子的自旋向上轨道和自旋向下轨道略微分开。这些电子对因此有了自旋密度，也与未配对电子相互作用。

**第二部分被高估了。** 如果自旋向上和自旋向下的轨道不同，行列式就不是自旋 S 的纯态，还混有一些自旋 S + 1 的成分，`spin_squared` 也就大于 S (S + 1)。准确到极化的一阶，这种 *自旋污染* 多加了一项相互作用：每个电子与它自己引起的极化之间的相互作用。自旋 1/2 并没有这样的相互作用（[Jost and van Wüllen 2013](../reference/references.md#jost2013)）。

**其中有多少是真实的，** 取决于未配对电子。如果它们以相同的方式极化其他电子，第二部分有 (2S − 1)/(2S) 是真实的，对三重态就是一半。如果它们相距很远，如双自由基，第二部分就全都不是真实的。因此，真实的分裂通常介于两个值之间。对紧凑的缺陷或分子的三重态，它接近中间值：

<!-- skip-test -->
```python
def principal(tensor):  # 张量的 D
    values = np.linalg.eigvalsh(tensor)
    return 1.5 * values[np.argmax(np.abs(values))]


principal(zfs.unpaired)  # 2098 MHz
principal(0.5 * (zfs.tensor + zfs.unpaired))  # 2597 MHz，中点
```

[Sinnecker and Neese (2006)](../reference/references.md#sinnecker2006) 使用未配对的自然轨道，`unpaired` 也是这样。[Biktagirov et al. (2020)](../reference/references.md#biktagirov2020) 用额外的 M = S − 1 的自洽计算去除虚假的部分，同样准确到一阶。

## 未计入的内容 { #what-it-leaves-out }

- **自旋轨道耦合，** 它在二阶使能级分裂。对金刚石中缺陷的轻原子，它很小。在 O₂ 中它是较大的一部分，占测量值 3.96 cm⁻¹ 中的 2.5。原子更重时，它占主导。
- **原子芯。** 真实轨道有尖峰的地方，赝轨道是光滑的。使用 PseudoDojo 赝势时，同一原子上两个 2p 电子的相互作用，对碳小 3 %，对氧小 13 %。
- **原子的运动。** 结果对应 0 K 下的给定结构，不含零点运动。

## 定义 { #definition }

电子之间的偶极相互作用为

$$
\hat H = C\sum_{i<j}\hat s_{ia}\,K_{ab}(\mathbf r_i-\mathbf r_j)\,\hat s_{jb},\qquad
K_{ab}(\mathbf r)=\frac{\delta_{ab}r^2-3r_ar_b}{r^5},\qquad
C=\frac{\mu_0}{4\pi}(g_e\mu_B)^2.
$$

设占据轨道为 $\phi_n$，自旋为 $\sigma_n=\pm1$。对它们构成的行列式，这个相互作用的期望值等于 $\mathbf S\cdot\mathbf D\cdot\mathbf S$ 的期望值，其中

$$
D_{ab}=\frac{C}{2S(2S-1)}\sum_{n<m}\sigma_n\sigma_m\iint K_{ab}(\mathbf r-\mathbf r')
\left[|\phi_n(\mathbf r)|^2|\phi_m(\mathbf r')|^2
-\phi_n^*(\mathbf r)\phi_m(\mathbf r)\phi_m^*(\mathbf r')\phi_n(\mathbf r')\right],
$$

第一项是直接部分，第二项是交换部分。自旋相反的电子对在两部分中都带负号。在交换部分，这个负号来自自旋翻转 $s_xs_x+s_ys_y$，并用到 $K$ 的迹为零。

这个和只依赖于两种自旋的密度矩阵之差，因此 MDAPY 用这个差的本征矢（即自然轨道）来计算。未配对轨道的权重为 1。每一对电子贡献两个轨道，权重为 $\pm\sin\theta$，其中 $\cos\theta$ 是这对电子的自旋向上轨道与自旋向下轨道的重叠。自旋平方的期望值为 $S^2=S(S+1)+\sum\sin^2\theta$。

积分化为在倒格子上的求和，所用的变换为

$$
K_{ab}(\mathbf G)=4\pi\left(\frac{G_aG_b}{G^2}-\frac{\delta_{ab}}3\right)
\left[1-\frac{3j_1(GR)}{GR}\right],
$$

其中 $R$ 是盒子最小厚度的一半，$j_1$ 是球 Bessel 函数。这就是去掉 $R$ 以外部分的核，它在 G = 0 处为零。

## 错误 { #errors }

遇到以下情况，`zero_field_splitting` 抛出 `InvalidParameter`：

- 自洽计算没有采用共线自旋；
- 使用了 Γ 以外的 k 点；
- 有赝势是超软或 PAW 的；
- 有能带既不是全满也不是全空，即占据数与 0 和 1 相差都超过 1e-3；
- 自旋小于 1，因为这样的自旋没有分裂。

如果有能带不收敛，则抛出 `CalculationFailed`。

<!-- translated from 810fcd260402 -->
