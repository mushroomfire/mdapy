# 零场分裂

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#zero-field-splitting)</p>

自旋为 1 及以上体系的能级在没有任何磁场时就发生分裂：金刚石带负电氮-空位色心的三重态分裂 2.87 GHz，这一频率正是它用作磁力计和量子比特的基础。`zero_field_splitting` 根据自洽场的占据轨道计算来自未配对电子磁偶极相互作用的那部分分裂：自旋 Hamilton 量 $\mathbf S\cdot\mathbf D\cdot\mathbf S$ 中的张量 **D**、其 D 和 E（MHz）以及主轴。它是 `ElectronicStructure` 的方法，后者是 [`electronic_structure(system, dft)`](electronic-structure.md) 的结果。

含 64 个位点的立方胞中的该色心：一个氮原子挨着一个空位，比中性晶胞多一个电子，磁矩 2 Bohr 磁子，即三重态：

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

![金刚石带负电氮-空位色心的自旋密度](images/zero-field-nv.png){ width="60%" }

*色心磁化强度为 0.06 μB/Å³ 的位置：两个未配对电子分布在空位周围三个碳原子的悬挂键上，氮原子（蓝色）上几乎没有。*

由于三重轴，E 为零。实验测得 D 为 2872 MHz（[Felton et al. 2009](../reference/references.md#felton2009)）；3097 MHz 偏高，因为单行列式中自旋极化的贡献过大（[见下文](#the-unpaired-electrons-and-the-others)）。63 个原子的晶胞是示例，并未收敛：215 个原子时 D 小 4 %，而仅由未配对电子得到的 D 大 1.6 %。与实验比较之前应比较尺寸递增的晶胞。截断能的影响较小：1100 eV 使结果增加 0.2 %。

轨道还要再求解一次（Γ 点的全部占据带），耗时与自洽场本身相当，在数百个原子的晶胞中最多为两倍。

## 结果 { #results }

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `tensor` | (3, 3) float64 | MHz | Cartesian 坐标下的 **D**，对称且无迹 |
| `D` | float64 | MHz | 绝对值最大的主值（即沿 z 的主值）的 3/2 |
| `E` | float64 | MHz | 沿 x 和 y 的主值之差的一半，与 `D` 同号，至多为其三分之一；存在三重或更高对称轴时为零 |
| `axes` | (3, 3) float64 | | 主轴 x、y、z（按行），右手系单位矢量组 |
| `unpaired` | (3, 3) float64 | MHz | 仅未配对电子的张量（[见下文](#the-unpaired-electrons-and-the-others)） |
| `spin` | float64 | | S，两种自旋电子数之差的一半 |
| `spin_squared` | float64 | | 占据轨道的 S² 期望值 |

1 cm⁻¹ 等于 29 979 MHz。三重态的能级位于 D/3 + E、D/3 − E 和 −2D/3。

## 适用条件 { #what-it-takes }

- 仅 Γ 点，`kpoints=(1, 1, 1)`：大晶胞中的缺陷或盒子中的分子。
- 共线自旋且 N↑ − N↓ 为 2 或以上，能带全满或全空：[`total_magnetization`](fixed-moment.md) 加 `smearing="fixed"` 可同时保证两点。晶胞的[电荷](charged-cells.md)只改变轨道；使晶胞呈电中性的背景不带自旋。
- 模守恒赝势。超软和 PAW 赝势的光滑轨道在原子附近缺一部分电荷，而那里正是同一原子上两个电子相互作用最强之处：对碳的 2p 电子，结果偏低 24 %，故被拒绝。

## 盒子 { #the-box }

每个电子只与距离在盒子最小厚度一半以内的电子作用；此范围以外的部分（包括缺陷的镜像）不计入。于是只要自旋密度的跨度小于盒子的一半，结果就是缺陷单独的结果，较小盒子带来的误差比其尺寸的任何幂次衰减得都快。其他程序对全部镜像求和但不含 G = 0 项（[Rayson and Briddon 2008](../reference/references.md#rayson2008)），从而使其他晶胞的场留在结果中，这一项一般按 1/L³ 衰减，立方胞中按 1/L⁵ 衰减。两种做法中，轨道本身仍随晶胞尺寸变化。

## 未配对电子与其他电子 { #the-unpaired-electrons-and-the-others }

`tensor` 是全部占据轨道行列式中的期望值，即用 Kohn-Sham 轨道计算时通常引用的值。它由两部分组成。一部分来自 N↑ − N↓ 个未配对电子，即 `unpaired`。另一部分来自配对电子：未配对电子使每对电子的向上和向下轨道略微分开，由此在它们上面留下的自旋密度也作用于未配对电子。

第二部分被高估了。向上和向下轨道不同的行列式并非单一自旋态，其中混有一些自旋 S + 1 的成分（`spin_squared` 大于 S (S + 1)），在极化的一阶上，这种*自旋污染*添加了一个电子与它自己引起的极化之间的偶极相互作用，而自旋 1/2 是没有这一项的（[Jost and van Wüllen 2013](../reference/references.md#jost2013)）。当未配对电子以相同方式极化其他电子时，第二部分中有 (2S − 1)/(2S) 是真实的：三重态为一半。当它们相距很远时（如双自由基），则全是虚假的。因此分裂通常介于两个值之间，对紧凑缺陷或分子的三重态接近中点：

<!-- skip-test -->
```python
def principal(tensor):  # 张量的 D
    values = np.linalg.eigvalsh(tensor)
    return 1.5 * values[np.argmax(np.abs(values))]


principal(zfs.unpaired)  # 2098 MHz
principal(0.5 * (zfs.tensor + zfs.unpaired))  # 2597 MHz，中点
```

[Sinnecker and Neese (2006)](../reference/references.md#sinnecker2006) 取未配对自然轨道，`unpaired` 也是如此；[Biktagirov et al. (2020)](../reference/references.md#biktagirov2020) 用 M = S − 1 的额外自洽场去除虚假部分，精度同样到一阶。

## 未计入的内容 { #what-it-leaves-out }

- 自旋轨道耦合，它在二阶上使能级分裂。对碳缺陷的轻原子它很小；在 O₂ 中它是较大的部分，占实测 3.96 cm⁻¹ 中的 2.5，对更重的原子则占主导。
- 原子芯。赝轨道在真实轨道出现峰值处是光滑的。用 PseudoDojo 赝势时，同一原子两个 2p 电子的相互作用对碳偏小 3 %、对氧偏小 13 %。
- 原子运动：所得值是给定结构在 0 K、不含零点运动的值。

## 定义 { #definition }

电子的偶极相互作用

$$
\hat H = C\sum_{i<j}\hat s_{ia}\,K_{ab}(\mathbf r_i-\mathbf r_j)\,\hat s_{jb},\qquad
K_{ab}(\mathbf r)=\frac{\delta_{ab}r^2-3r_ar_b}{r^5},\qquad
C=\frac{\mu_0}{4\pi}(g_e\mu_B)^2,
$$

在自旋为 $\sigma_n=\pm1$ 的占据轨道 $\phi_n$ 的行列式中的期望值即 $\mathbf S\cdot\mathbf D\cdot\mathbf S$ 的期望值，其中

$$
D_{ab}=\frac{C}{2S(2S-1)}\sum_{n<m}\sigma_n\sigma_m\iint K_{ab}(\mathbf r-\mathbf r')
\left[|\phi_n(\mathbf r)|^2|\phi_m(\mathbf r')|^2
-\phi_n^*(\mathbf r)\phi_m(\mathbf r)\phi_m^*(\mathbf r')\phi_n(\mathbf r')\right],
$$

包括直接项和交换项。异号自旋对两项都带负号，其中交换项经自旋翻转 $s_xs_x+s_ys_y$ 和 $K$ 的迹（为零）得到。该和仅依赖两种自旋的密度矩阵之差，并在其本征矢（自然轨道）上求取：未配对轨道权重为 1，每对电子给出两个轨道，权重为 $\pm\sin\theta$，$\cos\theta$ 为其向上和向下轨道的重叠，$S^2=S(S+1)+\sum\sin^2\theta$。积分是以下变换在倒格子上的求和：

$$
K_{ab}(\mathbf G)=4\pi\left(\frac{G_aG_b}{G^2}-\frac{\delta_{ab}}3\right)
\left[1-\frac{3j_1(GR)}{GR}\right],
$$

其中 $R$ 为盒子最小厚度的一半，$j_1$ 为球 Bessel 函数：即去掉 $R$ 以外部分的核，它在 G = 0 处为零。

## 错误 { #errors }

遇到以下情况 `zero_field_splitting` 抛出 `InvalidParameter`：没有共线自旋的自洽场、Γ 以外的 k 点、超软或 PAW 赝势、既非全满也非全空的能带（占据数与 0 和 1 相差超过 1e-3），或自旋小于 1（没有分裂）；当某条能带不收敛时抛出 `CalculationFailed`。

<!-- translated from fbf6524d5705 -->
