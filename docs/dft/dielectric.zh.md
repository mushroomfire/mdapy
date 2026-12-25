# 介电响应 { #dielectric-response }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

电场使绝缘体中的电子发生移动，也对离子施加力。`dielectric` 计算均匀电场的这两种作用：

- 高频介电张量 ε∞，描述离子固定不动时电子的响应；
- 每个原子的 Born 有效电荷，即单位电场对这个原子的作用力。

它使用密度泛函微扰理论。电场改变能带，能带改变电子密度，密度改变势，势又反过来作用于能带。MDAPY 反复迭代，直到它们自洽。`dielectric` 是 `ElectronicStructure` 的方法，这个对象由 [`electronic_structure(system, dft)`](electronic-structure.md) 返回：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell

silicon_carbide = primitive_cell(
    build_crystal("zincblende", 4.36, elements=["Si", "C"])
)
dft = DFT(800.0, kspacing=0.2, smearing="fixed")
structure = electronic_structure(silicon_carbide, dft)
response = structure.dielectric(10)  # 过 Γ 点的 10 × 10 × 10 个波矢
response.epsilon  # 对角元为 6.964
response.born_charges  # 对角元：Si 为 +2.696，C 为 −2.703
```

| 属性 | 类型 | 含义 |
|---|---|---|
| `epsilon` | (3, 3) float64 | ε∞；行是极化的方向，列是电场的方向 |
| `born_charges` | (N, 3, 3) float64 | 每个原子的 Born 有效电荷，单位 e；行是电场的方向，列是力的方向 |
| `mesh` | (3,) int32 | 沿各倒格矢的波矢数 |

`silicon_carbide.with_columns(response)` 添加 `born_charges` 列。

## 波矢网格 { #the-mesh-of-wave-vectors }

与 [`phonons`](dfpt.md) 一样，`dielectric` 先把自洽计算的密度收敛到 1e-12 eV。然后它固定这一密度，在自己的网格上求解能带，其中 −k 处的能带由 k 处的能带得到。两个张量都是对每个波矢的占据带求和，所以随网格收敛得很慢。

`mesh` 是一个或三个整数。默认沿三个矢量取相同的数目，即让每个方向上相邻波矢的间距都不超过 0.25 1/Å 的最小数目。硅为 9 × 9 × 9。上面的 3C-SiC 晶胞则为 12 × 12 × 12，因为它的约化矢量之间的夹角是 60°、90° 和 120°，数目由最长的倒格矢决定。

**对原胞，沿三个矢量应取相同的数目。** 无论原胞选用哪组矢量，这样的网格都具有晶体的对称性，张量也就具有晶体的对称性。如果沿对称性相关的矢量取不同的数目，对称性就被破坏。对上面的 3C-SiC 晶胞，12 × 10 × 10 的网格使 ε∞ 改变 0.02。

**有效电荷需要比能量更高的 `encut`，** 因为每个波矢有自己的一套平面波。使用 PAW 数据集时，3C-SiC 中碳的有效电荷在 760 eV 时误差为 0.002，从 1200 eV 起误差小于 1e-4。只有在网格很密、截断能很高的极限下，所有原子的有效电荷之和才为零。上面的例子中，这个和是 −0.007。

## 适用范围 { #what-it-works-with }

`dielectric` 适用于绝缘体，支持模守恒赝势、超软赝势和 PAW 数据集，它们也可以在同一个晶胞中混用；泛函可以是 LDA 或 GGA。对金属，它抛出 `CalculationFailed`。

共线自旋时，每种自旋的能带必须要么全满、要么全空，例如磁性绝缘体。在自洽计算中使用较小的展宽就可以找到磁矩。其中一种自旋可以完全没有电子，例如孤立的氢原子。

目前还不支持以下情况。`dielectric` 在开始计算之前就抛出 `InvalidParameter`，并指出是哪一项：

- 旋量，即非共线的 `magmoms`、`spin_orbit` 或 `spin_spiral`；
- r2SCAN、HSE06 和[热电子泛函](functionals.md#free-energies-for-hot-electrons)；
- DFT+U（`hubbard`）；
- `constrain_moments` 和 `total_magnetization`；
- `excitation`、`charge` 和 `dipole_correction`。

## 定义 { #definition }

方法来自 [Baroni 等 (2001)](../reference/references.md#baroni2001) 和 [Gonze 与 Lee (1997)](../reference/references.md#gonze1997)。公式采用 hartree 原子单位。$f$ 是满带的占据数：不考虑自旋时为 2；有自旋时为 1，这时对能带的求和也遍历两种自旋。

在晶体中，位置算符 $r_a$ 通过它与哈密顿量的对易子 $[H, r_a] = -i\, \partial H_k / \partial k_a$ 出现，这就是动能和赝势投影子对波矢的导数。对能量为 $\varepsilon_v$ 的每条占据带 $\psi_v$，由方程

$$
(H - \varepsilon_v + \alpha P_v)\, x^a_v = P_c\, [H, r_a]\, \psi_v,
$$

解出 $x^a_v = P_c\, r_a \psi_v$。其中 $P_v$ 和 $P_c = 1 - P_v$ 分别投影到占据带和空带，$\alpha$ 是占据带宽度的两倍。电场 $E_b$ 使电子的势增加 $E_b r_b$，能带改变 $\Delta\psi^b_v$：

$$
(H - \varepsilon_v + \alpha P_v)\, \Delta\psi^b_v = -\left(x^b_v + P_c\, \Delta V^b \psi_v\right),
\qquad
\Delta n^b = 2 \sum_k w_k \sum_v f\, \mathrm{Re}\left(\psi_v^* \Delta\psi^b_v\right),
$$

其中 $\Delta V^b$ 是由 $\Delta n^b$ 引起的势的变化，包括 Hartree 势的变化（去掉平均值）和每种自旋的交换关联势的变化。后者是交换关联势沿 $\Delta n^b$ 的导数。MDAPY 在每个点上计算能量密度的各个导数如何随密度（包括芯电荷）和密度梯度变化，用的是中心差分，步长为这些量在该点大小的 1e-4。之后的梯度和散度运算与计算势本身时相同。

方程用预条件共轭梯度法求解，势用 Anderson 方法混合，直到 $\Delta V^b$ 的变化小于 1e-10 hartree（网格上的均方根）。设 $\Omega$ 为晶胞体积，两个张量为

$$
\varepsilon^\infty_{ab} = \delta_{ab} - \frac{8\pi}{\Omega} \sum_k w_k \sum_v f\,
\mathrm{Re} \langle x^a_v | \Delta\psi^b_v \rangle,
\qquad
Z^*_{I,ab} = Z_I\, \delta_{ab} - \int \Delta n^a \frac{\partial V_\mathrm{loc}}{\partial u_{Ib}}
- 2 \sum_k w_k \sum_v f\, \mathrm{Re}\langle \Delta\psi^a_v | \frac{\partial
  V_\mathrm{nl}}{\partial u_{Ib}} | \psi_v \rangle
- \int \Delta V^a_\mathrm{xc} \frac{\partial n_\mathrm{core}}{\partial u_{Ib}},
$$

其中 $Z_I$ 是原子 $I$ 的离子电荷，$u_{Ib}$ 是它的位移。因此，$Z^*$ 是原子受力对电场的导数。

### 超软赝势与 PAW { #ultrasoft-pseudopotentials-and-paw }

使用这些赝势时，能带的正交归一是相对于重叠算符 $S = 1 + \sum_{ij} |\beta_i\rangle q_{ij} \langle\beta_j|$ 而言的。对位于 $\tau$ 的原子，每一对投影子有缀加电荷 $Q_{ij}(r)$，它的积分为 $q_{ij}$，相对于原子的偶极矩为 $d^a_{ij} = \int (r - \tau)_a\, Q_{ij}(r)\, dr$。这时能带之间的位置矩阵元按 [Tóbik 与 Dal Corso (2004)](../reference/references.md#tobik2004) 计算：

$$
(H - \varepsilon_v S + \alpha S P_v S)\, x^a_v = -i\, P_c^\dagger
\left(\frac{\partial H_k}{\partial k_a} - \varepsilon_v \frac{\partial S_k}{\partial k_a}\right) \psi_v,
\qquad
b^a_v = P_c^\dagger \left(S x^a_v + C_a \psi_v\right),
$$

$$
C_a = \sum_{ij} |\beta_i\rangle \left( i\, q_{ij} \left\langle \frac{\partial \beta_j}{\partial k_a} \right|
+ d^a_{ij} \langle\beta_j| \right),
$$

其中 $P_c^\dagger = 1 - S P_v$，投影子的导数在其原子的相位固定时求出。在 $\Delta\psi_v$ 的方程（左边与这里 $x^a_v$ 的方程相同）和 ε∞ 中，用 $b^a_v$ 代替 $x^a_v$。

另外还要加上两项。投影子占据数的变化 $\Delta\rho_{ij}$ 带来相应的缀加电荷，密度的变化要加上它。势的变化要加上投影子强度的变化 $\Delta D_{ij} = \int \Delta V Q_{ij}$。对 PAW，还有单中心强度的变化 $\Delta D^1_{ij}$，用沿 $\Delta\rho$ 的中心差分计算。这些强度同样收敛到 1e-10 hartree（均方根）；如果它们自身均方根的 1e-7 比这个值大，例如重元素，则收敛到 1e-7 的相对精度。由于电场不改变 $S$，能带的变化只包含空带。

Born 有效电荷是极化对原子位移的导数。用 $\partial_b$ 表示对 $u_{Ib}$ 的导数，这个位移带动该原子的投影子、投影子的导数以及它的电荷；用 $n_\mathrm{aug}$ 表示缀加电荷。于是

$$
\begin{aligned}
Z^*_{I,ab} = Z_I\, \delta_{ab}
&- \sum_k w_k \sum_v f \Big\{ 2\, \mathrm{Re} \langle \Delta\psi^a_v | \partial_b H - \varepsilon_v \partial_b S | \psi_v \rangle
+ \mathrm{Re} \langle \psi_v | \partial_b S | x^a_v \rangle + \mathrm{Re} \langle \psi_v | \partial_b C_a | \psi_v \rangle \\
&\qquad - \mathrm{Re} \sum_w \langle \psi_v | \partial_b S | \psi_w \rangle \langle \psi_w | C_a + \Delta V^a + \Delta D^a | \psi_v \rangle \Big\} \\
&- \int \Delta V^a\, \partial_b n_\mathrm{aug} - \sum_{ij} \Delta D^{1,a}_{ij}\, \partial_b \rho_{ij}
- \int \Delta V^a_\mathrm{xc}\, \partial_b n_\mathrm{core},
\end{aligned}
$$

其中 $w$ 遍历占据带。$\partial_b H$ 在电子的势固定时求出，最后三项在能带固定时求出。没有重叠算符时，这就是前面的表达式。

<!-- translated from 9d70e46144f4 -->
