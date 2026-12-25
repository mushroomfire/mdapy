# 微扰理论声子 { #phonons-by-perturbation-theory }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

`phonons` 不用超胞即给出晶体的简谐[声子](../properties/phonons.md)：它计算自洽场能带对原子位移的响应，该位移按波矢 **q** 在晶胞间变化，无论 **q** 是多少，单个晶胞就能容纳它。能量对这类位移的二阶导数，即 **q** 处的动力学矩阵，在与超胞相容的每个波矢上求出，它们的 Fourier 求和就是该超胞的力常数，与 [`phonons`](../properties/phonons.md) 在超胞中移动原子得到的相同。这里的 `phonons` 是 `ElectronicStructure` 的一个方法，后者是 [`electronic_structure(system, dft)`](electronic-structure.md) 的结果；下面的 `structure` 就是这样一个对象。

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

![微扰理论给出的硅声子](images/electronic-phonons.png)

*PBE 下硅的声子，来自 4 × 4 × 4 晶胞中对称性无法相互联系的 8 个波矢处的动力学矩阵，以及它们的态密度。*

| 参数 | 默认值 | 含义 |
|---|---|---|
| `supercell` | — | 晶胞沿各矢量的重复数，一个或三个整数：动力学矩阵在波矢 (i/n₁, j/n₂, k/n₃) 处求出，力常数即该超胞的力常数 |
| `mesh` | 自洽场的网格 | 电子沿各倒格矢的波矢数，一个或三个整数，网格过 Γ 点 |
| `symmetry` | `True` | 利用晶体对称性和时间反演：只在它们无法与其他波矢联系起来的波矢处求动力学矩阵，且每个矩阵只用保持该波矢的操作无法相互联系的电子波矢和原子来计算 |

结果是 [`Phonons`](../properties/phonons.md#results)，与移动原子得到的一样：其力常数对两个原子对称，且对原子求和为零，因此晶体的平移不耗能量。金属使用其展宽：能带占据数也会响应，在 Γ 处费米能级随之响应。极性晶体用其介电响应做非解析修正，两者来自同一组能带：

<!-- skip-test -->
```python
silicon_carbide = primitive_cell(
    build_crystal("zincblende", 4.36, elements=["Si", "C"])
)
structure = electronic_structure(silicon_carbide, dft)
response = structure.dielectric(10)
polar = structure.phonons(4).with_dielectric(response.epsilon, response.born_charges)
```

自洽场的密度保持固定，它所欠缺的部分在力常数中以一阶出现，而能量只以二阶感受到它。因此 `phonons` 先从该密度继续迭代自洽场，直到密度变化小于 1e-12 eV，无论计算器的 `tolerance` 是多少；结构对象保留这个场，供之后的所有计算使用。步数很少，两个原子为 0.3 到 3 s。电子波矢取 `mesh` 的那些，以及对每个 **q**，平移 **q** 后的那些。金属的 `mesh` 必须是 `supercell` 的整数倍，否则两套网格不同，可能使频率变为虚频，`phonons` 会对此给出警告（[收敛](electron-phonon.md#convergence)）。开启 `symmetry` 时，保持 **q** 的晶体操作（它的[小群](../reference/glossary.md)）以及把 **q** 变到 −**q**（时间反演再变回来）的操作，只留下它们无法相互联系的电子波矢，并且只移动它们无法相互联系的原子，每个沿其三个方向移动：硅的 Γ 处，4 × 4 × 4 网格的 8 个波矢代替 64 个，一个原子代替两个。在 GPU 显存放得下时，各微扰一起求解。

磁性晶体使用共线自旋，即计算器中以数值给出的 `magmoms`：每个自旋在自己的势中响应，两者对总密度和磁化强度的变化都有响应，金属的费米能级对两个自旋是同一个。晶体操作中只使用那些把每个原子变到初始磁矩相同的原子的操作，因此反铁磁体保持其磁矩较低的对称性：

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

用超软赝势和 PAW 数据集时，密度有自己的截断能（计算器的 `ecutrho`），能带在其光滑网格上响应；这时 `symmetry` 只减少声子的波矢：每个波矢的动力学矩阵仍来自整个电子网格和每个原子，开销更大但结果相同。Γ 处的矩阵来自网格的一半，即 $\mathbf k$ 与 $-\mathbf k$ 中的一个，两者的能带互为复共轭。

### 分子与表面 { #molecules-and-surfaces }

在真空中，响应计算要求密度不在零附近摆动：在摆动处，按 $|n|^{-2/3}$ 增长的交换关联二阶导数无法描述任何大小的位移。氧的部分芯电荷在低密度截断能下就会如此（[力与密度网格](convergence.md#forces-and-the-grid-of-the-density)）。544 eV 下的三重态 O₂，Γ 处矩阵与力差分结果相差

| `ecutrho` | LDA (eV/Å²) | PBE (eV/Å²) |
|---|---|---|
| 4 `encut` | 1.0 | 3 到 5 |
| 6 `encut` | 0.1 | 0.2 到 0.3 |
| 8 `encut` | 1e-4 | 4e-3 |
| 12 `encut` | 6e-5 | 2e-4 |

当交换响应中超过 0.05 eV/Å² 的部分来自某一自旋密度为负、或原子移动 0.01 Å 时变号的点时，`phonons` 给出警告。这时应把 `ecutrho` 提高到 `encut` 的八倍或更高。

同一响应给出金属中电子与声子之间的矩阵元：[电声耦合](electron-phonon.md)。

用多进程的计算器（`comm`，由 `mpirun` 启动，每个进程一块 GPU）时，对称性无法相互联系的声子波矢在进程间分担：每个进程求出轮到自己的动力学矩阵，每个进程都得到同一个 `Phonons`。见[多 GPU 上的电子结构](gpus.md#the-electronic-structure-on-several-gpus)。

目前响应计算支持模守恒和超软赝势以及 PAW 数据集、LDA 或 GGA 泛函、无自旋或共线自旋，以及各方向都周期性的盒子。它在任何计算开始之前指名拒绝：旋量（非共线的 `magmoms`、`spin_orbit` 或 `spin_spiral`）、r2SCAN、HSE06、DFT+U（`hubbard`）、`constrain_moments`、`total_magnetization`、`excitation`、`charge` 和 `dipole_correction`。[移动原子](../properties/phonons.md)的声子接受任何能给出力的设置。

<a id="phonon-times"></a>
开销随对称性无法相互联系的声子波矢数增长：fcc 晶体的 2 × 2 × 2 晶胞为 3 个，4 × 4 × 4 为 8 个，6 × 6 × 6 为 16 个，而移动原子需要 8、64 和 216 个晶胞的超胞。以下是在一块 Tesla V100 上、自洽场之后的秒数，移动原子法的电子波矢是超胞折叠到同一网格上的那些：

| 晶体 | 晶胞 | 波矢数 | 微扰理论 | 移动原子 |
|---|---|---|---|---|
| 硅，450 eV，电子 6 × 6 × 6 | 2 × 2 × 2 | 3 | 3.2 | 1.2 (3 × 3 × 3) |
| | 3 × 3 × 3 | 4 | 8.9 | 8.5 (2 × 2 × 2) |
| | 4 × 4 × 4 | 8 | 19 | — |
| | 6 × 6 × 6 | 16 | 57 | — |
| 硅，218 eV，4 × 4 × 4 | 2 × 2 × 2 | 3 | 0.7 | 0.6 (2 × 2 × 2) |
| 铝，218 eV，6 × 6 × 6，展宽 | 2 × 2 × 2 | 3 | 1.0 | 0.3 (3 × 3 × 3) |
| 3C-SiC，327 eV，4 × 4 × 4 | 2 × 2 × 2 | 3 | 0.9 | 1.2 (2 × 2 × 2) |

450 eV 的硅即上面的例子（`tolerance=1e-9`）；两种方法的频率在那里相差 1e-3 THz，是 0.01 Å 位移的非谐部分。4 × 4 × 4 超胞的任何网格都无法折叠到 6 × 6 × 6 上，而 6 × 6 × 6 晶胞的 432 个原子放不进该节点的内存。小晶胞的小超胞用移动原子法更快；超胞越大，微扰理论越占优势。

## 定义 { #definition }

微扰理论声子沿用 [Baroni et al. (2001)](../reference/references.md#baroni2001)，对金属沿用 [de Gironcoli (1995)](../reference/references.md#degironcoli1995)，与 Quantum ESPRESSO 的 `ph.x` 相同。位于晶格矢量 $\mathbf R$ 的晶胞中原子 $J$ 移动 $u_{Jb}\, e^{i\mathbf q\cdot\mathbf R}$；动力学矩阵是一个晶胞能量的二阶导数，

$$
D_{Ia,Jb}(\mathbf q) = \frac{\partial^2 E}{\partial u^*_{Ia}\, \partial u_{Jb}}
= \sum_{\mathbf R} C_{Ia,Jb}(\mathbf R)\, e^{i\mathbf q\cdot\mathbf R},
$$

即力常数 $C$ 的 Fourier 求和。位移改变其原子的局域势、投影子和芯电荷，对每个原子和方向 $p = (J, b)$ 得到波矢为 $\mathbf q$ 的微扰 $\Delta V^p_\mathrm{bare}$ 和 $\Delta n^p_c$，它们把能带 $\psi_{\mathbf k v}$ 带到波矢 $\mathbf k + \mathbf q$：

$$
(H_{\mathbf k+\mathbf q} - \varepsilon_{\mathbf k v} + \alpha P_{\mathbf k+\mathbf q})\,
\Delta\psi^p_{\mathbf k v} = -\left(\tilde\theta_{\mathbf k v} - P_{\mathbf k v}\right)
\left(\Delta V^p_\mathrm{bare} + \Delta V^p_\mathrm{Hxc}\right) \psi_{\mathbf k v},
\qquad
\Delta n^p = \frac{4}{\Omega} \sum_{\mathbf k} w_{\mathbf k} \sum_v
u^*_{\mathbf k v}\, \Delta u^p_{\mathbf k v},
$$

$u$ 为周期部分。对绝缘体 $\tilde\theta = 1$，$P_{\mathbf k v}$ 是到 $\mathbf k + \mathbf q$ 占据带上的投影算符。有展宽时 $\tilde\theta_{\mathbf k v}$ 是能带的占据数，$P_{\mathbf k v} = \sum_m \beta_{vm} |\psi_{\mathbf k+\mathbf q, m}\rangle\langle\psi_{\mathbf k+\mathbf q, m}|$，带有 de Gironcoli 给每一对能带的权重 $\beta$，使费米能级附近的能带改变占据数，而不是除以它们能量的小差值；在 $\mathbf q = 0$ 处费米能级移动 $-\int\Delta n^p / N(\varepsilon_F)$，这把费米能级处的局域态密度乘以该移动加到 $\Delta n^p$ 上，从而保持电子数。$\Delta V^p_\mathrm{Hxc}$ 是 $\Delta n^p$ 的 Hartree 势 $4\pi\Delta n^p(\mathbf q+\mathbf G)/|\mathbf q+\mathbf G|^2$ 加上由 $\Delta n^p + \Delta n^p_c$ 引起的交换关联势变化，对它是线性的：即泛函对密度和对 $\sigma = |\nabla n|^2$ 的精确二阶导数，在网格的每个点上取值，梯度为波矢 $\mathbf q$ 的函数的梯度。$\Delta n^p$ 与 $\Delta V^p_\mathrm{Hxc}$ 相互依赖，像自洽场那样通过混合迭代到自洽。微扰、Hartree 势和梯度包含 $\mathbf q + \mathbf G$ 在密度截断能以内的平面波，即与 $\mathbf q$ 相容的超胞所含的那些。`ph.x` 按 $\mathbf G$ 截断，只有在收敛的 `ecutrho` 下两者才相同：按那种方式截断，铁在区边界处的矩阵（硬芯电荷、544 eV 下矩阵元高达 60 eV/Å²）与该超胞的结果相比，`ecutrho` 为截断能 4 倍时差 0.93 eV/Å²，6 倍时差 0.004（[与力的比较](verification.md#a-wave-vector)）。于是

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

最后一项是离子 Ewald 能的二阶导数。超胞中由晶体操作或时间反演相联系的波矢的矩阵由其中一个得出：$D(S\mathbf q)$ 由 $D(\mathbf q)$ 将原子和方向按 $S$ 旋转得到，$D(-\mathbf q) = D(\mathbf q)^*$；落在同一波矢上的各像取平均。

在单个波矢内，满足 $S\mathbf q = \mathbf q + \mathbf G_0$ 的操作 $S$，连同结合时间反演的满足 $S\mathbf q = -\mathbf q + \mathbf G_0$ 的操作，构成一个群。对 $\mathbf k$ 的求和遍历网格中该群无法相互联系的波矢（$\mathbf k$ 与 $\pm S\mathbf k$ 算作一个），每个按其星的权重计，密度变化在每一步都补成完整的：设 $C$ 为 $S$ 对笛卡儿矢量的旋转，$\mathbf t$ 为其平移，原子 $J$ 被变到平移了 $\mathbf L$ 的晶胞中的原子 $I$，

$$
\Delta n^{Ia}(\mathbf G) = \frac{1}{N_S} \sum_S e^{i\mathbf q\cdot\mathbf L}\,
e^{-i(\mathbf q+\mathbf G)\cdot\mathbf t} \sum_b C_{ab}\,
\Delta n^{Jb}\!\left(C^{-1}(\mathbf G - \mathbf G_0)\right),
$$

时间反演时取 $\Delta n^{Jb}(-C^{-1}(\mathbf G + \mathbf G_0))$ 的共轭，与 Quantum ESPRESSO 的对称化方式相同。这里不用不可约表示，而是移动该群无法相互联系的原子，每个都用保持它的操作，使一个原子的三个位移彼此变换；这些原子的 $D$ 的行随后像波矢间的矩阵那样搬运给其他原子。被这些操作混合的各位移的势作为一个矢量一起混合。

共线自旋时，每个自旋有自己的能带、$\Delta n^p_\sigma$ 和 $\Delta V^p_{\mathrm{Hxc},\sigma}$：两个变化合起来的 Hartree 势，以及各自旋由两者引起的交换关联势变化，每个自旋各含一半芯电荷变化；上面的因子 4 对每个自旋为 2，在 $\mathbf q = 0$ 处费米能级的一个移动使两者的电子数之和守恒。

用超软赝势时，能带在重叠算符 $S$ 下正交归一，响应按 [Dal Corso (2001)](../reference/references.md#dalcorso2001) 处理：$S$ 出现在 $\varepsilon$ 旁和上述方程的投影算符中，变化后的能带在 $S$ 随原子移动时保持正交归一，密度变化包含变化能带的缀加电荷以及随原子移动的缀加电荷，投影子强度随 $\Delta V^p_\mathrm{Hxc}$ 变化。PAW 数据集（[Dal Corso, 2010b](../reference/references.md#dalcorso2010b)）还有单中心强度的变化，它与投影子对的占据数呈线性关系，由场的单中心强度导数给出，即沿每个占据数做中心差分。

$N_q$ 个晶胞的超胞的力常数为

$$
C_{Ia,Jb}(\mathbf R) = \frac{1}{N_q} \sum_{\mathbf q} D_{Ia,Jb}(\mathbf q)\, e^{-i\mathbf q\cdot\mathbf R}.
$$

<!-- translated from eaee04cdd1f5 -->
