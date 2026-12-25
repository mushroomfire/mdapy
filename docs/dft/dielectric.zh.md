# 介电响应 { #dielectric-response }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

`dielectric` 用密度泛函微扰理论给出绝缘体的高频介电张量 ε∞（即离子固定不动时电子的介电张量），以及每个原子的 Born 有效电荷，即单位均匀电场对该原子的作用力：自洽场的能带对电场作出响应，响应改变密度，密度又改变势，直到两者自洽。它是 `ElectronicStructure` 的一个方法，后者是 [`electronic_structure(system, dft)`](electronic-structure.md) 的结果；下面的 `structure` 就是这样一个对象。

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
| `epsilon` | (3, 3) float64 | ε∞，行对应极化方向，列对应电场方向 |
| `born_charges` | (N, 3, 3) float64 | 每个原子的 Born 有效电荷，单位 e，行对应电场方向，列对应力的方向 |
| `mesh` | (3,) int32 | 网格沿各倒格矢方向的波矢数 |

`silicon_carbide.with_columns(response)` 添加列 `born_charges`。

自洽场的密度（`dielectric` 与 [`phonons`](dfpt.md) 一样，先把它收敛到 1e-12 eV）在求解能带时保持固定，能带在网格的每一个波矢上求解（−k 处的能带由 k 处的得到）；`mesh` 为一个或三个整数，默认沿三个矢量取相同的数目，且是使相邻波矢间距不超过 0.25 1/Å 的最小数目：硅为 9 × 9 × 9，上面的 3C-SiC 晶胞为 12 × 12 × 12，其约化矢量之间夹角为 60°、90° 和 120°，其中最长的倒格矢决定了数目。沿原胞的三个矢量取相同的数目，无论原胞采用哪组基矢，所得网格都是倒格子除以该数目构成的网格，晶体的对称操作把这个网格映射到它自身：张量保持该对称性。取不同的数目则破坏对称性，对上述晶胞取 12 × 10 × 10 时，3C-SiC 的 ε∞ 相差 0.02。两个张量作为对每个波矢的占据带的求和，都随网格收敛得很慢。原子电荷之和只有随网格和截断能增大才趋于零（上例为 −0.007）。电荷需要比能量更高的 `encut`，因为每个波矢有自己的一套平面波：用 PAW 数据集时，3C-SiC 中碳的电荷在 760 eV 下偏差 0.002，从 1200 eV 起偏差小于 1e-4。

采用共线自旋时，每个自旋的能带必须全满或全空，如磁性绝缘体，这时小的展宽即可找到磁矩。某一自旋可以不含任何电子，如彼此分开的氢原子。响应计算接受模守恒与超软赝势以及 PAW 数据集（也可在同一晶胞中混用），泛函为 LDA 或 GGA。目前它会在任何计算开始之前指名拒绝：旋量（非共线的 `magmoms`、`spin_orbit` 或 `spin_spiral`）、r2SCAN、HSE06、[热电子泛函](functionals.md#free-energies-for-hot-electrons)、DFT+U（`hubbard`）、`constrain_moments`、`total_magnetization`、`excitation`、`charge` 和 `dipole_correction`。

## 定义 { #definition }

介电响应按照 [Baroni 等 (2001)](../reference/references.md#baroni2001) 和 [Gonze 与 Lee (1997)](../reference/references.md#gonze1997)，采用 hartree 原子单位，对能带的求和也包括自旋，$f$ 为满带的占据数，无自旋时为 2，有自旋时为 1。晶体中的位置算符 $r_a$ 通过它与哈密顿量的对易子 $[H, r_a] = -i\, \partial H_k / \partial k_a$ 引入，即动能和赝势投影子对波矢的导数：对能量为 $\varepsilon_v$ 的每条占据带 $\psi_v$，

$$
(H - \varepsilon_v + \alpha P_v)\, x^a_v = P_c\, [H, r_a]\, \psi_v,
$$

其中 $P_v$ 和 $P_c = 1 - P_v$ 分别是到占据带和空带上的投影算符，$\alpha$ 为占据带宽度的两倍，解得 $x^a_v = P_c\, r_a \psi_v$。电场 $E_b$ 给电子的势增加 $E_b r_b$，其能带的变化满足

$$
(H - \varepsilon_v + \alpha P_v)\, \Delta\psi^b_v = -\left(x^b_v + P_c\, \Delta V^b \psi_v\right),
\qquad
\Delta n^b = 2 \sum_k w_k \sum_v f\, \mathrm{Re}\left(\psi_v^* \Delta\psi^b_v\right),
$$

$\Delta V^b$ 是由 $\Delta n^b$ 引起的 Hartree 势（去掉其平均值）和各自旋交换关联势的变化，后者即交换关联势沿该密度变化方向的导数：每一点上能量密度的各导数随其密度（含芯电荷）及密度梯度的变化而变化，用对其自身输入的中心差分计算，步长为该点输入大小的 1e-4，然后像势那样做同样的梯度和散度运算。这些方程用预条件共轭梯度法求解，并用 Anderson 方法混合，直到 $\Delta V^b$ 的变化（网格上的均方根）小于 1e-10 hartree。于是，设 $\Omega$ 为晶胞体积，

$$
\varepsilon^\infty_{ab} = \delta_{ab} - \frac{8\pi}{\Omega} \sum_k w_k \sum_v f\,
\mathrm{Re} \langle x^a_v | \Delta\psi^b_v \rangle,
\qquad
Z^*_{I,ab} = Z_I\, \delta_{ab} - \int \Delta n^a \frac{\partial V_\mathrm{loc}}{\partial u_{Ib}}
- 2 \sum_k w_k \sum_v f\, \mathrm{Re}\langle \Delta\psi^a_v | \frac{\partial V_\mathrm{nl}}{\partial u_{Ib}} | \psi_v \rangle
- \int \Delta V^a_\mathrm{xc} \frac{\partial n_\mathrm{core}}{\partial u_{Ib}},
$$

$Z_I$ 为原子 $I$ 的离子电荷，$u_{Ib}$ 为其位移：即它所受的力对电场的导数。

### 超软赝势与 PAW { #ultrasoft-pseudopotentials-and-paw }

它们的能带在交叠算符 $S = 1 + \sum_{ij} |\beta_i\rangle q_{ij} \langle\beta_j|$ 下正交归一，位于 $\tau$ 的原子的每一对投影子带有缀加电荷 $Q_{ij}(r)$，其积分为 $q_{ij}$，关于该原子的偶极矩为 $d^a_{ij} = \int (r - \tau)_a\, Q_{ij}(r)\, dr$。于是能带之间的位置算符按照 [Tóbik 与 Dal Corso (2004)](../reference/references.md#tobik2004) 处理：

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

其中 $P_c^\dagger = 1 - S P_v$，投影子的导数是在其原子相位固定时取的。在 $\Delta\psi_v$ 的方程（其左端与 $x^a_v$ 的方程相同）和 ε∞ 中，$b^a_v$ 取代 $x^a_v$。密度的变化还要加上投影子占据数变化 $\Delta\rho_{ij}$ 带来的缀加电荷，势的变化还要加上强度 $\Delta D_{ij} = \int \Delta V Q_{ij}$，PAW 还要加上单中心强度的变化 $\Delta D^1_{ij}$（沿 $\Delta\rho$ 做中心差分）；这些量也收敛到 1e-10 hartree（均方根），或当这一值更大时（如重元素）收敛到其自身均方根的 1e-7。电场不进入 $S$，所以能带的变化保持在空带之中。

电荷是极化对位移的导数。以 $\partial_b$ 记对 $u_{Ib}$ 的导数（位移带动该原子的投影子、投影子的导数和电荷一起移动），$n_\mathrm{aug}$ 为缀加电荷，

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

其中 $w$ 遍历占据带，$\partial_b H$ 在电子的势固定时取，最后三项在能带固定时取。没有交叠算符时，它就是上面的表达式。

<!-- translated from 9bd941dad037 -->
