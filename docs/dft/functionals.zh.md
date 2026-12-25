# 赝势与泛函 { #pseudopotentials-and-functionals }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

[DFT 计算器](dft.md)从 UPF 文件读入赝势，除非 `functional` 指定了别的泛函，否则从中取交换关联泛函，并在 `hubbard` 要求时加上 Hubbard U。它求解的方程，以及如何得到力和应力，见末尾的[定义](#definition)。

## 赝势文件 { #pseudopotential-files }

`pseudopotentials` 是一个文件夹（每个元素一个文件，`Si.upf` 或一个 `Si_*.upf`），或把每个元素映射到其文件的字典；不给时使用环境变量 `MDAPY_PSEUDO_DIR` 指定的文件夹：

<!-- skip-test -->
```python
from mdapy.calculators import DFT

dft = DFT(600.0, pseudopotentials="pseudo-dojo/nc-sr-04_pbe_standard")
dft = DFT(
    600.0, pseudopotentials={"Fe": "Fe.pbe-spn-kjpaw_psl.1.0.0.UPF", "O": "O.upf"}
)
```

文件为 UPF 2 格式，模守恒、超软或 PAW，带有投影子、非线性芯修正的芯电荷，超软和 PAW 还带按角动量给出的缀加电荷（`q_with_l`，如新版 `ld1.x` 或 atompaw 生成的文件）；也接受 UPF 1 的模守恒或超软文件，如 GBRV 的，其缀加电荷像 Quantum ESPRESSO 那样在 `rinner` 以内作赝化。SSSP 1.3 的每个文件都能读取，其文件夹可直接作为 `pseudopotentials`。经过测试的有 PseudoDojo 的模守恒数据表、pslibrary 1.0.0 的超软和 PAW 文件、GBRV 的超软钨以及 atompaw 的镧。

### 带磁矩的铁 { #iron-with-moments }

**磁性铁请用 PAW 文件**，如 pslibrary 的 `Fe.pbe-spn-kjpaw_psl.1.0.0.UPF` 或 SSSP 1.3 的铁。PseudoDojo 的模守恒铁（nc-sr-04，PBE，standard）给出的铁磁 bcc 铁磁矩偏大（体积越大偏得越多），体模量偏小。PBE，七个体积，54 × 54 × 54 个 k 点，对照相同泛函、k 点和展宽的全电子程序 Elk：

| | 11.37 Å³ 处磁矩（μ<sub>B</sub>/原子） | 12.05 Å³ 处 | 体积（Å³/原子） | 体模量（GPa） |
|---|---:|---:|---:|---:|
| Elk | 2.168 | 2.267 | 11.362 | 192 |
| PAW，SSSP 1.3 的文件 | 2.165 | 2.263 | 11.386 | 194 |
| 模守恒，PseudoDojo standard | 2.248 | 2.449 | 11.460 | 162 |

提高截断能无济于事：40 和 60 hartree 时磁矩相同。原因在于该文件对轨道做平滑的半径。用同一生成器 ONCVPSP、把所有半径从 1.20–1.55 改为接近 1.0 bohr 生成的文件，在 a = 2.84 Å 处给出的磁矩与 PAW 相差在 0.002 μ<sub>B</sub> 以内，但需要约 80 hartree。SG15 的模守恒铁在那里为 2.25 μ<sub>B</sub>，而 PAW 为 2.18。FeGe 中偏高 7 %（[FeGe](verification.md#fege)）；FeCo、FeNi 和 Ni₃Fe 中偏高 1 到 2 %。

只接受模守恒文件的计算，如[自旋螺旋](spin-spirals.md)，仍可使用这个 PseudoDojo 文件：对比过的螺旋能量[仍然可靠](verification.md#iron-with-other-pseudopotentials-and-with-elk)，但除以磁矩得到的量则不然。

## 泛函 { #functionals }

泛函取赝势文件中的（同 Quantum ESPRESSO 的做法），除非 `functional` 指定别的，如 `DFT(600.0, functional="pbesol")`。可选 LDA（Perdew-Wang）、PBE 和 PBEsol，有无自旋均可。`"pbe_pw"` 是关联部分用 Perdew 和 Wang 论文中常数的 PBE，即 Quantum ESPRESSO 的 PBE，也是 PBE 赝势的默认值。`"pbe"` 用 libxc 的常数；两者的关联能相差约 1e-6，即 0.01 到 0.25 meV/原子。`"pbesol_pw"` 和 `"pbesol"` 同样是 PBEsol；PBEsol 计算可以用 PBE 赝势（如 Quantum ESPRESSO 的 `input_dft`），但 PBEsol 赝势更好。`"r2scan"` 是 meta-GGA r2SCAN（[见下文](#the-r2scan-meta-gga)），`"hse"` 是杂化泛函 HSE06（[见下文](#the-hse06-hybrid)）。`"lda_gdsmfb"` 和 `"kdt16"` 是[热电子](#free-energies-for-hot-electrons)的自由能。

## DFT+U { #dftu }

`hubbard` 给某元素指定其一个赝轨道的标签和以 eV 为单位的 U，如对镍的 3d 写 `DFT(600.0, hubbard={"Ni": ("3d", 6.0)})`。这是 [Dudarev 等 (1998)](../reference/references.md#dudarev1998) 的 DFT+U：对 Hubbard 原子和自旋求和的 E_U = Σ (U/2) Tr[n(1 − n)]，n 是 `hubbard` 中所指赝轨道在 Quantum ESPRESSO 原子投影子上的占据矩阵，赝轨道按原样使用，不做正交化（[Cococcioni 与 de Gironcoli 2005](../reference/references.md#cococcioni2005)）。与 Quantum ESPRESSO 读赝势时一样，文件中归一化（对超软或 PAW 要计交叠）偏离 1 超过 1e-6 的赝轨道会除以该归一化：pslibrary 带半芯的超软镍的 3d 要除以 1 + 1.3e-5，这一因子在占据数中计两次。占据数像 Quantum ESPRESSO 那样起步（先填多数自旋），并与密度一起混合；力和应力包含它们的贡献。U 依附于它的投影子：用别的程序拟合的值，如 VASP PAW 的球或 Quantum ESPRESSO 线性响应的正交化轨道拟合的值，不能直接搬用。对超软和 PAW 赝势，投影子为 S φ，即赝轨道乘以交叠算符，与 Quantum ESPRESSO 一致；力和应力因此包含 S φ 随周围原子投影子的变化。

对[非共线自旋](noncollinear.md)，占据矩阵是该轨道在两个自旋上的，是一个 2(2l + 1) 行的复 Hermitian 矩阵 N，E_U = (U/2) Tr[N − N N]，即 Quantum ESPRESSO 的非共线 DFT+U：没有自旋轨道耦合时能量与磁矩方向无关。有自旋轨道耦合时，N 的虚部包含轨道磁矩，全相对论赝势的轨道取 j = l − 1/2 和 l + 1/2 两者的平均，((l + 1) χ<sub>l+1/2</sub> + l χ<sub>l−1/2</sub>) / (2l + 1)，用于两个自旋，与 Quantum ESPRESSO 对磁化原子的做法一致；这时 `last["hubbard_occupations"]` 以 (2, 2, 2l + 1, 2l + 1) complex128 给出每个原子的 N，N[s, t] 是自旋 s 和 t 的块。目前自旋轨道耦合只支持模守恒赝势上的 DFT+U，因为超软赝势的交叠算符 S 会转动 S φ 的自旋。

## r2SCAN meta-GGA { #the-r2scan-meta-gga }

`functional="r2scan"` 采用 [Furness 等 (2020)](../reference/references.md#furness2020) 的 meta-GGA r2SCAN，除密度及其梯度外它还依赖能带的动能密度，即每个自旋的 τ = ½ Σ f |∇ψ|²。它对固体的键、晶格和形成能以及磁体的描述好于 PBE，代价是数倍开销：

<!-- skip-test -->
```python
from mdapy.calculators import DFT

dft = DFT(800.0, kspacing=0.2, functional="r2scan")
result = dft.compute(system, ("energy", "forces", "virial"))
```

该泛函即 libxc 的 `MGGA_X_R2SCAN` 和 `MGGA_C_R2SCAN`，为 GPU 重新编写：任意点上能量及其导数与 libxc 相差在 1e-11 和 1e-9 以内。τ 每步由能带得到并与密度一起混合，其残差计入 Pulay 混合的最小二乘中，与 Quantum ESPRESSO 的混合方式相同；哈密顿量增加 −½ ∇·(V<sub>τ</sub> ∇ψ)，V<sub>τ</sub> 是能量对 τ 的导数，每条能带要多做三对傅里叶变换，应力则增加 V<sub>τ</sub> 的部分。

**赝势。** 可用以 PBE 生成的模守恒赝势和 PAW 数据集，这也是 Quantum ESPRESSO 和 VASP 通常的做法：用 r2SCAN 生成的很少。非 PAW 数据集的超软赝势会被拒绝，因为其缀加电荷没有与之配套的动能密度。请改用同一库的 PAW 数据集。

- *PAW。* 球内能量每步都用 r2SCAN 重新计算，用全电子和光滑分波，其动能密度由 MDAPY 构造。文件中也没有芯的动能密度：MDAPY 重新求解数据集的芯轨道（每个数据集一次），由此得到它。芯仍是 PBE 下自由原子的。请用 pslibrary 的数据集：JTH 数据表的数据集按另一种补偿电荷计数方式生成，铜的误差约 0.03 Å（[具体数值](verification.md#quantum-espresso-on-the-same-input)）。
- *带芯电荷的模守恒赝势。* r2SCAN 需要芯的动能密度和芯密度。文件带有时（UPF 的 `PP_TAUMOD`，如 Quantum ESPRESSO）MDAPY 从中读取。多数文件只有密度：这时两者并不配套，计算器警告一次，PAW 数据集是更好的选择。对用 r2SCAN 生成赝势的硅，带它时晶格常数为 5.440 Å，不带为 5.446 Å。

meta-GGA 对网格比 GGA 敏感：整体平移所有原子会使能量略有变化，这样力之和是一个小的净力，像任何泛函一样被扣除（`last["net_force"]`；硅在 400 eV 时为 4e-7 hartree/bohr，700 eV 时为 1e-7）。更大的 `ecutrho` 使网格更细。

对真空中的分子配 PAW 数据集这一点很重要，其密度在球内变化很快。816 eV 的盒中 CO，当 `ecutrho` 取 `encut` 的 6 到 10 倍时，力与很细网格的结果相差 20 到 30 meV/Å、能量相差 9 到 15 meV；从 12 倍起分别为 10 meV/Å 和 0.7 meV 或更小；PBE 在 6 倍时就已是 1.5 meV/Å 和 0.05 meV。所以这样的分子请把 `ecutrho` 取为 `encut` 的 12 倍或以上。模守恒赝势保持默认的 4 倍（CO 为 3.7 meV/Å 和 0.2 meV，6 倍时为 0.6 和 0.003）。表面无需额外处理：铝的平板模型从 6 倍起，两种赝势下力偏差在 0.4 meV/Å 以内、能量在 0.4 meV 以内。

目前 r2SCAN 支持共线自旋或无自旋。DFT+U、自适应阻尼和混合精度对它与对 PBE 一样适用：τ 与 DFT+U 的占据数一起混合，单精度步中的 −½ ∇·(V<sub>τ</sub> ∇ψ) 也以单精度施加。[电子结构](electronic-structure.md)也支持它：其能带在自洽场的密度和动能密度下求解。

## HSE06 杂化泛函 { #the-hse06-hybrid }

`functional="hse"` 采用 [Heyd、Scuseria 与 Ernzerhof (2003)](../reference/references.md#heyd2003) 的杂化泛函 HSE06：短程交换的四分之一是能带的精确交换，以 erfc(ω r)/r 的形式屏蔽（ω = 0.106 1/bohr），其余为 PBE，因此带隙比 PBE 更接近实验。它可以只取 Γ 点（能带为实），或用 k 点网格，有无自旋均可：

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell：一个大的 System；silicon：硅晶体；两者沿 a、b、c 周期性
dft = DFT(500.0, kpoints=(1, 1, 1), functional="hse")
result = dft.compute(cell, ("energy", "forces"))  # 大晶胞，仅 Γ 点

dft = DFT(500.0, kpoints=(4, 4, 4), functional="hse")
result = dft.compute(silicon, ("energy", "virial"))  # 整个网格，64 个 k 点
```

占据带的精确交换由它们在密度网格上两两相乘的乘积构造，并按 [Lin (2016)](../reference/references.md#lin2016) 的方法压缩。首先用一个 PBE 自洽场起步。密度随后在这一交换的场中收敛，直到残差降到第一步的十分之一，再用能带重新构造交换，直到能带与交换一致：有带隙时约五到八次，k 点少的金属和部分填充的简并能级需要几十次或更多，因为每次交换引起的能带变化几乎与上一次一样大；`last["hybrid_steps"]` 给出次数。超过 `max_iterations` 步数三倍后仍未收敛的场抛出带最后能量值的 `CalculationFailed`：请增大 `max_iterations`，或当 `tolerance` 低于能量噪声时增大它（真空中的 O₂⁻ 离子约 5e-8 eV，任何步数都达不到）。低于约 3e-10 eV（1e-11 hartree）的 `tolerance` 可能达到交换的舍入误差，这时只是白费步数。在 Γ 点用模守恒赝势且 `tolerance` 为 3e-8 eV 或更大时，乘积及其势用单精度计算，但场的最后一次交换以及能量和应力用双精度，它们与全双精度的结果相差在场的容差之内。给 `restart=True` 时，原子位移（均方根）不超过 0.03 Å 的下一次计算从上一次的能带和交换起步，不做 PBE 场。能量是最后一组能带用其自身精确交换算出的值，`last["exchange_energy"]` 是其中精确交换的部分（eV），力和应力是它的导数（如何查看网格在其中留下的误差：[力与密度网格](convergence.md#forces-and-the-grid-of-the-density)）。在 k 点网格上，k 的每条能带与网格中每个 k' 的占据带交换，屏蔽相互作用取在 k − k' + **G** 处（Quantum ESPRESSO 的 q 网格与之相同），开销随 k 点数的平方增长。利用晶体对称性时，PBE 和 HSE06 的场只求解不可约 k 点，网格中其他每个 k' 处的能带，则取为其对应不可约点能带的像：按联系两者的操作在网格上旋转和平移，时间反演则取共轭。3 × 3 × 3 的硅求解 27 个 k 点中的 4 个，与整个网格的结果相差在 1e-13 hartree 以内；没有对称性或 `symmetry=False` 时，网格的每个 k 点都求解。不能把 FFT 网格点互相映射的操作在这里被排除：平移落在网格点之间的操作（原子偏离格点的晶体就有），以及混合两个网格点数不同的晶胞矢量的操作（如以 (a, 0) 和 (a/2, b/2) 给出的有心晶胞）。DFT+U 和[磁矩约束](constraints.md)对 HSE06 与对 PBE 一样适用，轨道占据数从 PBE 场带到下一步。非共线自旋和自旋轨道耦合在 k 点网格上支持它：每条能带是旋量，两条能带通过其旋量乘积（两个分量求和）交换。没有自旋轨道耦合时，磁矩沿任意轴的旋量给出与共线自旋相同的能量、力和应力，能量到 1e-9 hartree、力到 5e-7 hartree/bohr：旋量的 PBE 部分对方向取平均，短程交换则在该平均内切换其形式。旋量求解网格的每个 k 点，因为时间反演和晶体操作会把两个分量互相变换，且它不能用能带组。单精度的前几步（`precision="mixed"`）也把精确交换保持在单精度。超软赝势和 PAW 数据集支持 HSE06，有无自旋均可：两条能带的乘积要加上由其投影得到的缀加电荷，在以 **G** = 0 为心、能带截断能四倍的球上计算（即 Quantum ESPRESSO 为它们设定的 `ecutfock`），每条能带的交换给其投影子加上强度，力和应力既计入这些强度，也计入缀加电荷随原子的移动。在 PAW 原子的球内，价电子的交换取全电子分波减去赝分波，像 Quantum ESPRESSO 那样用裸 Coulomb 相互作用，单中心项取 HSE06 的半局域部分。硅和铝在 HSE06 相对 PBE 增加的部分上与 Quantum ESPRESSO 相差在 1e-12 hartree 以内，带自旋的三重态 Si₂ 分子相差在 2e-8 hartree 以内。利用对称性时它们求解不可约 k 点，每条能带像的投影在其自身波矢上计算。目前它们求解复能带（Γ 点处也如此），不支持旋量、DFT+U 和能带组。HSE06 的半局域部分比 PBE 更依赖密度网格，Quantum ESPRESSO 也如此（硅在每边 30 与 32 个点之间变化 1e-4 到 1e-3 hartree）：比较能量请用相同网格。PBE 的短程交换在密度梯度为零处（落在网格点上的原子和反演中心）并不为零，HSE06 保留它；Quantum ESPRESSO 跳过这样的点，就像它对 PBE 梯度修正的做法那样（后者在那里为零），因此它的 HSE06 能量取决于这些点是否在其网格上（每边 32 个点的金刚石硅，偏离这些点时变化 9.4e-3 hartree，而 PBE 为 4.7e-7）。金属采用展宽 `"gaussian"`、`"fermi-dirac"` 和 `"marzari-vanderbilt"`。`"methfessel-paxton"` 抛出 `InvalidParameter`：它的占据数可低至 −0.035，没有其他电子的自旋会得到符号错误的精确交换。给了 `comm` 时，自旋与 k 点的组合对像 PBE 那样在各池间分担（[多 GPU](gpus.md#many-gpus)），每个池为自身的交换在网格上持有每个 k 点的占据带，能带组的进程（如 Γ 点大晶胞）则分担能带的交换，各进程算自己那部分能带，各自持有全部占据带的完整副本。

### HSE06 能带 { #hse06-bands }

[`electronic_structure`](electronic-structure.md) 像其他泛函一样支持 HSE06，给出任意波矢（在自洽场网格上或之外）处的能带、态密度和投影：

<!-- skip-test -->
```python
from mdapy.properties.electronic import electronic_structure

dft = DFT(500.0, kpoints=(6, 6, 6), functional="hse", smearing="fixed")
structure = electronic_structure(silicon, dft)
bands = structure.band_structure("fcc", bands=8)
```

场的占据带保持不变，它们在场的整个网格上求和得到的精确交换作用于每个波矢的能带。没有任何插值。它们随场的网格收敛：硅（400 eV）在六个波矢处最低八条能带（能量从价带顶算起）与 10 × 10 × 10 网格的结果，4 × 4 × 4 时相差在 0.07 eV 以内，6 × 6 × 6 时 0.012 eV，8 × 8 × 8 时 0.002 eV。在 Tesla V100 上，6 × 6 × 6 的场耗时 22 s，51 个波矢的路径再加 28 s。

非共线自旋和自旋轨道耦合在 HSE06 下用模守恒赝势。`mesh_error` 和 `magnetic_anisotropy` 对它抛出 `InvalidParameter`，几个进程分担一个 k 点的能带时的能带计算也是如此。

## 热电子的自由能 { #free-energies-for-hot-electrons }

LDA、PBE 等是零温下电子的能量。[热电子](hot-electrons.md)之间交换减弱，关联随温度变化。有两个泛函考虑了这一点，即计算器 `electron_temperature` 下的交换关联自由能：

| `functional` | 内容 | 自旋 |
|---|---|---|
| `"lda_gdsmfb"` | 每一点密度下均匀电子气的自由能，取自 [Groth 等 (2017)](../reference/references.md#groth2017)，对若干自旋极化下电子气的量子蒙特卡罗结果拟合 | 任意 |
| `"kdt16"` | 还含密度梯度，取自 [Karasiev 等 (2018)](../reference/references.md#karasiev2018)；电子冷时为 PBE | 不支持 |

冷电子会用 PBE 的地方，请用 `"kdt16"`：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.phonons import primitive_cell

aluminium = primitive_cell(build_crystal("fcc", 3.91, elements="Al"))  # 3.0 g/cm³
dft = DFT(800.0, kpoints=(12, 12, 12), functional="kdt16",
          electron_temperature=50000.0)  # fmt: skip
result = dft.compute(aluminium, ("energy", "forces", "virial"))
result.entropy_term  # eV：-TS，含交换关联部分
dft.last["xc_entropy"]  # eV：仅该部分
```

自由能有自己的熵 −∂F<sub>xc</sub>/∂T，与占据数的熵并存。`entropy_term` 含两者，由它得到的[内能](warm-dense-matter.md#free-energy-and-internal-energy)和 [Hugoniot](../properties/shock-hugoniot.md) 也一样。

![冷、热电子泛函下热铝的压强](images/thermal-xc-aluminium.png)

*左：3.0 g/cm³ 的 fcc 铝压强随电子温度的变化，分别用 PBE 和与之对应的自由能泛函。右：泛函中的温度带来的改变，LDA 和 GGA（数据点，空心为超软赝势），以及 [Karasiev 等 (2018)](../reference/references.md#karasiev2018) 用 PAW 得到的同一量（曲线，从其图文件中读出）。[验证](verification.md#exchange-and-correlation-of-hot-electrons)比较了两者。*

关键是 T 与电子 Fermi 温度之比，铝在常密度下的 Fermi 温度为 135 000 K。图中压强在 60 000 到 70 000 K 时最多低 9 %，在 10 000 和 20 000 K 时高 2 到 5 %。比值很小时这些泛函趋于冷电子泛函。它们与 `"lda_pw"` 和 `"pbe"` 的差别在于底层均匀气体的拟合：在价电子密度（r<sub>s</sub> 为 2 到 20 bohr）处最多每电子 0.3 mHa，r<sub>s</sub> = 1 时为 1 mHa（无自旋）。冲击前状态以及任何要做减法的能量，请用同一泛函在低 `electron_temperature` 下计算。

两者支持模守恒和超软赝势以及混合精度，`"lda_gdsmfb"` 还支持自旋和非共线自旋。没有用它们生成的赝势：采用 LDA 或 PBE 的赝势。PAW 数据集、介电响应、微扰理论声子、电声耦合以及 `hot_electrons`（其计算器是基态的）不接受它们。

## 定义 { #definition }

- **平面波**：网格每个 k 点处动能不超过 `encut` 的平面波；由时间反演联系的 k 点只算一次。能带放在四倍截断能的 FFT 网格上，密度和势放在 `ecutrho` 的网格上，选法与 Quantum ESPRESSO 相同：沿每个矢量至少 2 m + 1 个点（m 是球内最大的 Miller 指数），因子只含 2、3 和 5，利用对称性时还要是其分数平移分母的倍数（金刚石中为 4）。当网格只有 Γ 点时（大晶胞），能带是实的：只保留一半平面波（另一半是它们的复共轭），用实数傅里叶变换和能带的实数乘积，结果相同而时间更短、内存减半。
- **超软赝势**求解带交叠算符 S = 1 + Σ |β⟩ q ⟨β| 的 H ψ = ε S ψ；每个原子投影子的强度每步随势变化，密度加上缀加电荷。
- **PAW** 在此之上加每个原子径向网格上的单中心项：由其投影子占据数得到的全电子和赝密度、它们的 Hartree 能和交换关联能，以及这些项给投影子添加的强度。占据数像 Quantum ESPRESSO 那样与密度一起混合。能量是 Quantum ESPRESSO 的总能量，不含冻结芯的能量。
- **自洽场：**能带用分块 Davidson 求解，起步为自由原子的赝轨道，密度起步为中性化的自由原子密度（文件中若是离子密度，如 GBRV 的 Ni 只含 18 个电子中的 16 个，缺的电子放入其最弥散的 s 赝轨道），并按 Pulay 方法在 Kresse 与 Furthmüller 的度规下配 Kerker 预条件混合，用最近 8 步（非共线自旋为 16 步，其磁矩一起缓慢转动）。不收敛的运行报错。给 `restart` 时，运行从上一次的能带（逐平面波）出发，密度为上一次密度中的自由原子部分从原位置移到现位置（`restart=True`，即 Quantum ESPRESSO 的 `pot_extrapolation='atomic'`）；`restart="second_order"` 时，密度减去自由原子部分后按前三次运行外推，d(t+1) = d(t) + α (d(t) − d(t−1)) + β (d(t−1) − d(t−2))，α 和 β 由原子位移拟合（只有一步历史时即原子外推（atomic）；两步时 α = 1，β = 0）。k 点、能带、自旋或原子数不同的运行冷启动，原子相对上一次移动超过 0.25 Å 的也一样：约 0.2 Å 以内重启少用一到四步，超过 0.3 Å 则不省步，有自旋时还可能收敛到另一解。从上一次出发而不收敛的运行会再次冷启动。
- **对称性：**由 spglib 在 1e-5 bohr 精度下找到保持原子、种类和初始磁矩的晶体操作。网格的 k 点约化为不可约点，k 等价于 R^T k 和 −k。输出密度是它在倒空间球上各像的平均，因此分数平移不必与 FFT 网格匹配；投影子占据数和 PAW 单中心强度用实球谐函数的旋转做平均，力和应力对各操作做平均。没有对称性的构型（训练集中的多数）在网格上只用时间反演计算。
- **力**带有 Quantum ESPRESSO 对尚未完全自洽密度的修正。仅由 FFT 网格留下的力平均值被扣除，保存在 `last["net_force"]`。
- **偶极修正**在每个密度的势上加锯齿势，计入它的能量、对离子的力，以及电荷分数位置固定时能量对应变的导数；对超软和 PAW 赝势，投影子强度和缀加电荷的应力也像感受其余势一样感受锯齿势。
- **维里**是保持平面波 Miller 指数的应变下能量的导数，Quantum ESPRESSO 和 VASP 的应力也是如此。固定截断能下的能量（如不同体积的标注），在更大的晶胞中要用更多平面波，其导数与维里相差不完备基组带来的 Pulay 应力（[Pulay 应力](convergence.md#the-pulay-stress)）。

<!-- translated from ca2ef1a79545 -->
