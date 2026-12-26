# 微扰理论计算声子

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

`phonons` 不需要建超胞就能计算晶体的简谐[声子](../properties/phonons.md)。它使用密度泛函微扰理论：原子以波矢 **q** 位移，位移的相位逐个晶胞变化，能带随之改变；对任意 **q**，这种响应都可以在原来的晶胞中计算。

由响应得到 **q** 处的动力学矩阵，也就是能量对这种位移的二阶导数。`phonons` 对你指定的超胞所能容纳的每个波矢计算这个矩阵。这些矩阵的傅里叶求和就是这个超胞的力常数，与在超胞中[移动原子](../properties/phonons.md)得到的相同。

`phonons` 是 [`electronic_structure(system, dft)`](electronic-structure.md) 返回的 `ElectronicStructure` 的方法，下文把这个对象称为 `structure`。

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell
from mdapy.visualization import plot

silicon = primitive_cell(build_crystal("diamond", 5.431, elements="Si"))
dft = DFT(450.0, kpoints=(6, 6, 6), smearing="fixed", tolerance=1e-9)
structure = electronic_structure(silicon, dft)
vibrations = structure.phonons(4)  # 4 × 4 × 4 晶胞的波矢
vibrations.frequencies([0.0, 0.0, 0.0])  # THz
bands = vibrations.band_structure("fcc")
dos = vibrations.dos(20)

with plot.style():
    fig, (left, right) = plot.figure(
        "single", ncols=2, sharey=True, width_ratios=[3, 1]
    )
    plot.band_structure(bands, ax=left)
    plot.phonon_dos(dos, ax=right)
    plot.save(fig, "images/electronic-phonons", formats=("png",))
```

![用微扰理论计算的硅的声子](images/electronic-phonons.png)

*用 PBE 计算的硅的声子谱（左）和声子态密度（右）。4 × 4 × 4 个晶胞对应 64 个波矢，对称性约化后剩下 8 个，图中结果由这 8 个波矢的动力学矩阵得到。*

| 参数 | 默认值 | 含义 |
|---|---|---|
| `supercell` | — | 晶胞沿各个矢量重复的次数，一个数或三个数；动力学矩阵在波矢 (i/n₁, j/n₂, k/n₃) 处计算，力常数属于这个超胞 |
| `mesh` | 自洽计算的网格 | 电子沿每个倒格矢的波矢数，一个数或三个数，网格经过 Γ 点 |
| `symmetry` | `True` | 利用晶体的对称性和时间反演，只计算互不等价的波矢和原子 |

结果是一个 [`Phonons`](../properties/phonons.md#results)，与移动原子的方法得到的对象相同。它的力常数对两个原子对称，对所有原子求和为零，所以整个晶体平移不消耗能量。

金属保留自己的展宽：能带的占据数也会对位移作出响应，在 Γ 点处费米能级也会响应。对极性晶体，要加上非解析修正。所需的介电张量和 Born 有效电荷由同一个 `structure` 计算：

<!-- skip-test -->
```python
silicon_carbide = primitive_cell(
    build_crystal("zincblende", 4.36, elements=["Si", "C"])
)
structure = electronic_structure(silicon_carbide, dft)
response = structure.dielectric(10)
polar = structure.phonons(4).with_dielectric(response.epsilon, response.born_charges)
```

## 响应怎样计算 { #how-the-response-is-computed }

**先让密度进一步收敛。** 密度的误差对力常数的影响是一阶的，对能量的影响是二阶的。所以不论计算器的 `tolerance` 是多少，`phonons` 都会先让自洽计算继续下去，直到密度的变化低于 1e-12 eV。这只需要几步，两个原子用时 0.3 到 3 s。`structure` 会保留改进后的密度，之后的计算都使用它。

**电子的网格。** 响应需要 `mesh` 各波矢处的能带，还需要这些波矢都平移 **q** 之后的能带。对金属，`mesh` 应取 `supercell` 的整数倍。否则两组波矢构成不同的网格，可能使频率变成虚数，`phonons` 会对此发出警告（[收敛性](electron-phonon.md#convergence)）。

**对称性。** 在每个 **q** 处，`phonons` 利用两类对称操作：使 **q** 保持不变的操作，即 **q** 的[小群](../reference/glossary.md)；以及把 **q** 变为 −**q** 的操作，这些操作要与时间反演结合。电子的波矢中，只计算这些操作下互不等价的；原子也只移动互不等价的，每个原子沿三个方向。以硅的 Γ 点为例，4 × 4 × 4 网格的 64 个波矢只剩 8 个，两个原子只需移动一个。使用 `symmetry=False` 时，每个原子都要移动，并使用整个网格。只有在 Γ 点，$\mathbf k$ 与 $-\mathbf k$ 的能带互为复共轭，两者取一即可，所以只需要一半网格。MDAPY 同时求解多个位移，数量以显存为限。

## 磁性晶体 { #crystals-with-spin }

计算共线自旋的磁性晶体时，在计算器中用数值设置 `magmoms`。这时两种自旋各自在自己的势中响应，这个势随密度和磁化强度的变化而变化。金属的两种自旋共用一个费米能级。`phonons` 只使用把每个原子变到初始磁矩相同的原子上的对称操作，所以反铁磁体的对称性由磁矩决定，比晶体本身低：

<!-- skip-test -->
```python
iron = primitive_cell(build_crystal("bcc", 2.87, elements="Fe"))
dft = DFT(
    1200.0,
    kpoints=(12, 12, 12),
    smearing="marzari-vanderbilt",
    sigma=0.2,
    magmoms={"Fe": 3.0},
    tolerance=1e-9,
)
vibrations = electronic_structure(iron, dft).phonons(4)
```

## 超软赝势与 PAW { #ultrasoft-pseudopotentials-and-paw }

超软赝势和 PAW 数据集也可以使用。这时密度有自己的截断能，即计算器的 `ecutrho`，能带的响应则在自己的光滑网格上计算。晶体的对称性减少计算量的方式与模守恒赝势相同。

## 分子与表面 { #molecules-and-surfaces }

如果晶胞中有真空，`ecutrho` 的默认值，即四倍 `encut`，对响应计算可能太低。`encut` 较低时，氧这类原子的部分芯电荷很集中，会被截断，于是在本应是真空的地方，密度会在零附近振荡（[力与密度网格](convergence.md#forces-and-the-grid-of-the-density)）。交换关联的二阶导数在那里按 $|n|^{-2/3}$ 增大，不论位移多小，都不能再正确描述位移的影响。

以三重态 O₂ 为例，`encut` 为 544 eV，Γ 点的矩阵与由力的差分得到的矩阵相差：

| `ecutrho` | LDA (eV/Å²) | PBE (eV/Å²) |
|---|---|---|
| 4 `encut` | 1.0 | 3 到 5 |
| 6 `encut` | 0.1 | 0.2 到 0.3 |
| 8 `encut` | 1e-4 | 4e-3 |
| 12 `encut` | 6e-5 | 2e-4 |

有些格点上某种自旋的密度为负，或者原子移动 0.01 Å 就会使密度变号。如果这些格点对交换响应的贡献超过 0.05 eV/Å²，`phonons` 会发出警告。这时应提高 `ecutrho`，至少取 `encut` 的八倍。

## 支持哪些设置 { #what-the-response-supports }

响应计算支持模守恒、超软赝势和 PAW 数据集，支持 LDA 和 GGA 泛函，可以不考虑自旋，也可以用共线自旋。盒子必须在每个方向都有周期性。下列设置目前还不支持，`phonons` 在计算响应之前就会拒绝：

- 旋量，即非共线的 `magmoms`、`spin_orbit` 或 `spin_spiral`；
- r2SCAN、HSE06 和依赖电子温度的泛函；
- DFT+U（`hubbard`）；
- `constrain_moments` 和 `total_magnetization`；
- `excitation` 和 `charge`；
- `dipole_correction`。

需要这些设置时，改用[移动原子](../properties/phonons.md)的方法计算声子，只要能计算力，任何设置都可以。

对金属，由同样的响应还能得到电子与声子之间的矩阵元，见[电声耦合](electron-phonon.md)。

计算器设置了 `comm` 时，多块 GPU 上的进程分担声子的波矢，每个进程都得到同样的 `Phonons`，见[用多块 GPU 计算电子结构](gpus.md#the-electronic-structure-on-several-gpus)。

## 耗时 { #phonon-times }

计算量随互不等价的声子波矢数增加。对 fcc 晶体，2 × 2 × 2 个晶胞有 3 个这样的波矢，4 × 4 × 4 有 8 个，6 × 6 × 6 有 16 个；而移动原子的方法分别需要 8、64 和 216 个晶胞的超胞。

下表是在一块 Tesla V100 上、自洽计算完成之后的用时，单位为秒。移动原子时，超胞使用与同一网格对应的 k 点，写在括号中：

| 晶体 | 晶胞 | 波矢数 | 微扰理论 | 移动原子 |
|---|---|---|---|---|
| 硅，450 eV，电子网格 6 × 6 × 6 | 2 × 2 × 2 | 3 | 3.2 | 1.2 (3 × 3 × 3) |
| | 3 × 3 × 3 | 4 | 8.9 | 8.5 (2 × 2 × 2) |
| | 4 × 4 × 4 | 8 | 19 | — |
| | 6 × 6 × 6 | 16 | 57 | — |
| 硅，218 eV，4 × 4 × 4 | 2 × 2 × 2 | 3 | 0.7 | 0.6 (2 × 2 × 2) |
| 铝，218 eV，6 × 6 × 6，有展宽 | 2 × 2 × 2 | 3 | 1.0 | 0.3 (3 × 3 × 3) |
| 3C-SiC，327 eV，4 × 4 × 4 | 2 × 2 × 2 | 3 | 0.9 | 1.2 (2 × 2 × 2) |

450 eV 的硅就是上面的例子（`tolerance=1e-9`）。两种方法的频率相差 1e-3 THz，因为 0.01 Å 的位移带有非谐部分。表中有两项空缺：4 × 4 × 4 的超胞没有与 6 × 6 × 6 网格对应的 k 点；6 × 6 × 6 的超胞有 432 个原子，节点的内存放不下。

小晶胞的小超胞，常常是移动原子更快。超胞越大，微扰理论的优势越明显。

## 定义 { #definition }

所用方程来自 [Baroni 等 (2001)](../reference/references.md#baroni2001)，金属用 [de Gironcoli (1995)](../reference/references.md#degironcoli1995) 的方法，与 Quantum ESPRESSO 的 `ph.x` 相同。在格矢为 $\mathbf R$ 的晶胞中，原子 $J$ 的位移为 $u_{Jb}\, e^{i\mathbf q\cdot\mathbf R}$。动力学矩阵是每个晶胞能量的二阶导数，

$$
D_{Ia,Jb}(\mathbf q) = \frac{\partial^2 E}{\partial u^*_{Ia}\, \partial u_{Jb}}
= \sum_{\mathbf R} C_{Ia,Jb}(\mathbf R)\, e^{i\mathbf q\cdot\mathbf R},
$$

也就是力常数 $C$ 的傅里叶求和。

### 能带的响应 { #the-response-of-the-bands }

原子 $J$ 沿方向 $b$ 的位移记作 $p = (J, b)$，它会改变这个原子的局域势、投影子和芯电荷。这些变化构成波矢为 $\mathbf q$ 的微扰 $\Delta V^p_\mathrm{bare}$ 和 $\Delta n^p_c$，使能带 $\psi_{\mathbf k v}$ 增加一个波矢为 $\mathbf k + \mathbf q$ 的变化 $\Delta\psi^p_{\mathbf k v}$：

$$
(H_{\mathbf k+\mathbf q} - \varepsilon_{\mathbf k v} + \alpha P_{\mathbf k+\mathbf q})\,
\Delta\psi^p_{\mathbf k v} = -\left(\tilde\theta_{\mathbf k v} - P_{\mathbf k v}\right)
\left(\Delta V^p_\mathrm{bare} + \Delta V^p_\mathrm{Hxc}\right) \psi_{\mathbf k v},
\qquad
\Delta n^p = \frac{4}{\Omega} \sum_{\mathbf k} w_{\mathbf k} \sum_v
u^*_{\mathbf k v}\, \Delta u^p_{\mathbf k v},
$$

其中 $u$ 是能带的周期部分。

- 对绝缘体，$\tilde\theta = 1$，$P_{\mathbf k v}$ 是 $\mathbf k + \mathbf q$ 处占据能带的投影算符。
- 使用展宽时，$\tilde\theta_{\mathbf k v}$ 是能带的占据数，$P_{\mathbf k v} = \sum_m \beta_{vm} |\psi_{\mathbf k+\mathbf q, m}\rangle\langle\psi_{\mathbf k+\mathbf q, m}|$，其中 $\beta$ 是 de Gironcoli 为每对能带定义的权重。这样费米能级附近能带的占据数也会变化，分母中不会出现很小的能量差。
- 对金属的 $\mathbf q = 0$，费米能级移动 $-\int\Delta n^p / N(\varepsilon_F)$。因此 $\Delta n^p$ 要加上费米能级处的局域态密度乘以这个移动量，使电子数保持不变。

### 势的变化 { #the-change-of-the-potential }

$\Delta V^p_\mathrm{Hxc}$ 由两部分组成。一部分是 $\Delta n^p$ 的 Hartree 势，即 $4\pi\Delta n^p(\mathbf q+\mathbf G)/|\mathbf q+\mathbf G|^2$。另一部分是 $\Delta n^p + \Delta n^p_c$ 引起的交换关联势的一阶变化。在每个格点上，它使用泛函对密度和对 $\sigma = |\nabla n|^2$ 的精确二阶导数，梯度按波矢为 $\mathbf q$ 的函数计算。$\Delta n^p$ 与 $\Delta V^p_\mathrm{Hxc}$ 相互依赖，所以像基态密度一样，通过混合迭代到自洽。

微扰、Hartree 势和梯度包含 $\mathbf q + \mathbf G$ 在密度截断能以内的平面波，也就是 $\mathbf q$ 所对应的超胞的平面波。`ph.x` 则对 $\mathbf G$ 做截断，只有 `ecutrho` 收敛时两者才相同。以布里渊区边界处铁的一个矩阵为例，截断能 544 eV，芯电荷很硬，矩阵元最大为 60 eV/Å²。如果对 $\mathbf G$ 截断，`ecutrho` 为截断能的 4 倍时，与超胞结果相差 0.93 eV/Å²，6 倍时相差 0.004（[与力的比较](verification.md#a-wave-vector)）。

### 动力学矩阵 { #the-dynamical-matrix }

由能带的变化得到

$$
D_{p p'} = 4 \sum_{\mathbf k} w_{\mathbf k} \sum_v
\langle \Delta\psi^p_{\mathbf k v} | \Delta V^{p'}_\mathrm{bare} | \psi_{\mathbf k v} \rangle
+ \int \left(\Delta V^p_\mathrm{xc}\right)^* \Delta n^{p'}_c
+ \delta_{IJ} \left[ \int n\, \frac{\partial^2 V_\mathrm{loc}}{\partial u_{Ia} \partial u_{Ib}}
+ 2 \sum_{\mathbf k} w_{\mathbf k} \sum_v f_{\mathbf k v}
\langle \psi_{\mathbf k v} | \frac{\partial^2 V_\mathrm{nl}}{\partial u_{Ia} \partial u_{Ib}} | \psi_{\mathbf k v} \rangle
+ \int V_\mathrm{xc} \frac{\partial^2 n_c}{\partial u_{Ia} \partial u_{Ib}} \right]
+ D^\mathrm{ions}_{p p'}(\mathbf q),
$$

其中最后一项是离子 Ewald 能量的二阶导数。

### 波矢之间与波矢内部的对称性 { #symmetry-between-and-within-wave-vectors }

超胞的波矢中，由晶体对称操作或时间反演相联系的，只计算其中一个的矩阵。用 $S$ 转动原子和方向，就由 $D(\mathbf q)$ 得到 $D(S\mathbf q)$；此外 $D(-\mathbf q) = D(\mathbf q)^*$。如果几个对称像落在同一个波矢上，就取平均。

对一个波矢，满足 $S\mathbf q = \mathbf q + \mathbf G_0$ 的操作 $S$，与满足 $S\mathbf q = -\mathbf q + \mathbf G_0$ 并结合时间反演的操作，共同构成一个群。对 $\mathbf k$ 求和时，只取网格中在这个群下互不等价的波矢，$\mathbf k$ 与 $\pm S\mathbf k$ 算作一个，权重为它所在的星的权重。因此，每一步都要对密度的变化做对称化。设 $C$ 是 $S$ 对笛卡尔矢量的旋转，$\mathbf t$ 是相应的平移，$S$ 把原子 $J$ 变到平移了 $\mathbf L$ 的晶胞中的原子 $I$，则

$$
\Delta n^{Ia}(\mathbf G) = \frac{1}{N_S} \sum_S e^{i\mathbf q\cdot\mathbf L}\,
e^{-i(\mathbf q+\mathbf G)\cdot\mathbf t} \sum_b C_{ab}\,
\Delta n^{Jb}\!\left(C^{-1}(\mathbf G - \mathbf G_0)\right),
$$

结合时间反演时，取 $\Delta n^{Jb}(-C^{-1}(\mathbf G + \mathbf G_0))$ 的复共轭，与 Quantum ESPRESSO 的对称化相同。

Quantum ESPRESSO 沿群的不可约表示移动原子。MDAPY 则移动在群下互不等价的原子，每个原子使用保持它不动的操作，这些操作只混合这个原子的三个位移。然后像波矢之间的矩阵那样，把这些原子对应的 $D$ 的各行变换到其他原子。迭代时，由操作混合的几个位移，它们的势作为一个矢量一起混合。

### 自旋、超软赝势与 PAW { #spin-ultrasoft-pseudopotentials-and-paw }

共线自旋时，每种自旋有自己的能带、$\Delta n^p_\sigma$ 和 $\Delta V^p_{\mathrm{Hxc},\sigma}$。其中势的变化由两部分组成：两种自旋密度变化之和的 Hartree 势，以及两者共同引起的这种自旋的交换关联势变化，其中芯电荷的变化平分给两种自旋。上式中的因子 4 对每种自旋变为 2。在 $\mathbf q = 0$ 处，两种自旋的费米能级移动相同的量，使总电子数保持不变。

使用超软赝势时，能带按重叠算符 $S$ 正交归一，响应按 [Dal Corso (2001)](../reference/references.md#dalcorso2001) 的方法计算。方程有四处不同：

- 上面的方程中，$\varepsilon$ 旁边和投影算符中出现 $S$；
- $S$ 随原子移动，变化后的能带仍保持正交归一；
- 密度的变化包括能带变化引起的缀加电荷，以及随原子移动的缀加电荷；
- 投影子的强度随 $\Delta V^p_\mathrm{Hxc}$ 变化。

使用 PAW 数据集时（[Dal Corso 2010b](../reference/references.md#dalcorso2010b)），单中心强度也会变化，与各对投影子的占据数呈线性关系。它们的导数在基态处沿每个占据数用中心差分计算。

### 力常数 { #the-force-constants }

对含 $N_q$ 个晶胞的超胞，力常数为

$$
C_{Ia,Jb}(\mathbf R) = \frac{1}{N_q} \sum_{\mathbf q} D_{Ia,Jb}(\mathbf q)\, e^{-i\mathbf q\cdot\mathbf R}.
$$

<!-- translated from 78925b3f43d4 -->
