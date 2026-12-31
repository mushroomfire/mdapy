# 赝势与泛函

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

[DFT 计算](dft.md)能把材料描述得多好，取决于两个选择：代替原子核和内层电子的赝势，以及交换关联泛函。计算器从文件读取赝势，并使用生成赝势时所用的泛函，除非你用 `functional` 另选一个。用 `hubbard` 可以加入 Hubbard U。MDAPY 求解的方程见本页末尾的[定义](#definition)。

## 赝势文件 { #pseudopotential-files }

把 `pseudopotentials` 设为一个文件夹，其中每种元素一个文件；或者设为从元素到文件的字典。在文件夹中，硅的文件命名为 `Si.upf`、`Si_*.upf`、`Si.*.upf` 或 `Si-*.upf`，大小写均可。如果不设置，MDAPY 使用环境变量 `MDAPY_PSEUDO_DIR` 指定的文件夹：

<!-- skip-test -->
```python
from mdapy.calculators import DFT

dft = DFT(600.0, pseudopotentials="pseudo-dojo/nc-sr-04_pbe_standard")
dft = DFT(
    600.0, pseudopotentials={"Fe": "Fe.pbe-spn-kjpaw_psl.1.0.0.UPF", "O": "O.upf"}
)
```

MDAPY 可以读取以下文件：

- **UPF 2**：模守恒、超软或 PAW。如果文件含有非线性芯修正的芯电荷，就会使用。超软和 PAW 文件必须按角动量存储缀加电荷（`q_with_l`），较新的 `ld1.x` 或 atompaw 生成的文件都是这样。
- **UPF 1**：模守恒或超软，例如 GBRV 的文件。它们的缀加电荷在 `rinner` 以内做赝化，方法与 Quantum ESPRESSO 相同。
- **不含投影函数的 psp8**：ABINIT 格式的[局域赝势](#local-pseudopotentials)。这类文件要按元素逐个指定，因为在文件夹中只查找 UPF 文件。

SSSP 1.3 的所有文件都能读取，可以直接把它的文件夹用作 `pseudopotentials`。我们测试过 PseudoDojo 的模守恒赝势表、pslibrary 1.0.0 的超软和 PAW 文件、GBRV 的超软钨赝势，以及 atompaw 的镧。

### 局域赝势 { #local-pseudopotentials }

局域赝势对所有角动量的电子都相同，因此没有投影函数。它只对少数简单金属和半导体足够准确，但不使用轨道的方法需要它。[BLPS 库](https://github.com/PrincetonUniversity/BLPSLibrary)提供 Li、Mg、Al、Si、P、Ga、As、In 和 Sb 的这类文件，它们由晶体的电子密度得到。请从 `LDA/real` 或 `GGA/real` 文件夹下载。MDAPY 不附带这些文件，因为它们的许可证不允许分发修改过的副本：

<!-- skip-test -->
```python
dft = DFT(600.0, pseudopotentials={"Al": "al.lda.lps"})
```

用这个文件算得的 fcc 铝晶格常数为 3.967 Å，体积模量为 84 GPa（`"lda_pw"`，600 eV，16 × 16 × 16 的 k 点网格）。psp8 文件不含自由原子的电子密度，所以计算从高斯型原子密度开始，也不能使用 [`hirshfeld`](charges.md)。同一个库中 `.recpot` 格式的文件，以及含投影函数的 psp8 文件，都会被拒绝。后者可以在 PseudoDojo 找到相应的 UPF 文件。

### 带磁矩的铁 { #iron-with-moments }

**计算有磁性的铁时请使用 PAW 文件**，例如 pslibrary 的 `Fe.pbe-spn-kjpaw_psl.1.0.0.UPF` 或 SSSP 1.3 中的铁。PseudoDojo 的模守恒铁赝势（nc-sr-04，PBE，standard）会使铁磁性 bcc 铁的磁矩偏大，体积越大偏得越多，还会使体积模量偏小。下表把两者与全电子程序 Elk 做比较，泛函（PBE）、k 点和展宽都相同，由七个体积、54 × 54 × 54 的 k 点网格得到：

| | 11.37 Å³ 时的磁矩（μ<sub>B</sub>/原子） | 12.05 Å³ 时 | 体积（Å³/原子） | 体积模量 (GPa) |
|---|---:|---:|---:|---:|
| Elk | 2.168 | 2.267 | 11.362 | 192 |
| PAW，SSSP 1.3 的文件 | 2.165 | 2.263 | 11.386 | 194 |
| 模守恒，PseudoDojo standard | 2.248 | 2.449 | 11.460 | 162 |

提高截断能没有用，因为 40 和 60 hartree 时磁矩相同。误差来自赝势的截断半径，轨道在这个半径以内被平滑处理。我们用同一个生成程序 ONCVPSP 制作了一些文件，把所有半径从 1.20 到 1.55 bohr 改为 1.0 bohr 左右。在 a = 2.84 Å 时，它们的磁矩与 PAW 相差不到 0.002 μ<sub>B</sub>，但需要约 80 hartree 的截断能。在同样的晶格常数下，SG15 的模守恒铁赝势得到 2.25 μ<sub>B</sub>，而 PAW 为 2.18。误差还与化合物有关：FeGe 的磁矩偏大 7%（[FeGe](verification.md#fege)），FeCo、FeNi 和 Ni₃Fe 偏大 1% 到 2%。

有些功能只支持模守恒赝势，例如[自旋螺旋](spin-spirals.md)。这时仍然可以使用 PseudoDojo 的文件。自旋螺旋的能量[是正确的](verification.md#iron-with-other-pseudopotentials-and-with-elk)，但要除以磁矩的量不正确。

## 泛函 { #functionals }

默认使用赝势所用的泛函，与 Quantum ESPRESSO 相同。要用别的泛函，就写出名称，例如 `DFT(600.0, functional="pbesol")`：

| `functional` | 说明 |
|---|---|
| `"lda_pw"` | LDA，使用 Perdew 和 Wang 的关联能及其论文中的常数。LDA 赝势默认使用 |
| `"lda_pw_mod"` | 同上，但常数的位数更多，在 libxc 中称为 `LDA_C_PW_MOD` |
| `"pbe_pw"` | PBE，以 Perdew 和 Wang 的关联能及其论文中的常数为基础，与 Quantum ESPRESSO 相同。PBE 赝势默认使用 |
| `"pbe"` | PBE，以 `"lda_pw_mod"` 为基础，与 libxc 相同。两种 PBE 的差别约为关联能的 1e-6，即 0.01 到 0.25 meV/原子 |
| `"pbesol_pw"`、`"pbesol"` | PBEsol，同样有这两种形式 |
| `"r2scan"` | meta-GGA 泛函 r2SCAN，见[下文](#the-r2scan-meta-gga) |
| `"hse"` | 杂化泛函 HSE06，见[下文](#the-hse06-hybrid) |
| `"lda_gdsmfb"`、`"kdt16"` | 用于[热电子](#free-energies-for-hot-electrons)的自由能泛函 |

LDA、PBE 和 PBEsol 都可以考虑或不考虑自旋。可以用 PBE 赝势计算 PBEsol，就像 Quantum ESPRESSO 的 `input_dft` 那样，但使用专为 PBEsol 生成的赝势更好。

## DFT+U { #dftu }

DFT+U 加入一项能量，用来修正局域轨道（例如镍的 3d）中的电子。在 `hubbard` 中写明元素、该元素的一个赝轨道的名称和以 eV 为单位的 U，例如 `DFT(600.0, hubbard={"Ni": ("3d", 6.0)})`。

**不要直接搬用其他程序的 U 值。** U 的数值与确定它时所用的投影子有关。用 VASP 的 PAW 球拟合的值，或者用 Quantum ESPRESSO 线性响应的正交化轨道得到的值，都不能直接使用。

MDAPY 采用 [Dudarev 等 (1998)](../reference/references.md#dudarev1998) 的形式，E_U = Σ (U/2) Tr[n(1 − n)]，对所有带 U 的原子和自旋求和。占据数 n 属于 `hubbard` 指定的赝轨道，使用 Quantum ESPRESSO 的原子投影子，即未经正交化的赝轨道本身（[Cococcioni 和 de Gironcoli 2005](../reference/references.md#cococcioni2005)）。对超软和 PAW 赝势，投影子是 S φ，即赝轨道乘以重叠算符，也与 Quantum ESPRESSO 相同。力和应力包含所有这些项；使用 S φ 时，还包含它随邻近原子投影子的变化。

如果要与 Quantum ESPRESSO 比较，有两个细节需要注意：

- 如果文件中赝轨道的模与 1 相差超过 1e-6，就把轨道除以模。对超软和 PAW 文件，模中包含重叠算符。例如 pslibrary 含半芯态的超软镍赝势，3d 轨道要除以 1 + 1.3e-5，而占据数中轨道出现两次。
- 占据数的初始值先填满多数自旋，之后与密度一起混合。

对[非共线自旋](noncollinear.md)，一个轨道的占据数构成一个 2(2l + 1) 行的复厄米矩阵 N，包含两种自旋，E_U = (U/2) Tr[N − N N]，也与 Quantum ESPRESSO 相同。不考虑自旋轨道耦合时，能量与磁矩的方向无关。考虑时，N 的虚部描述轨道磁矩。这时全相对论赝势的轨道取 j = l − 1/2 和 l + 1/2 两个轨道的平均，((l + 1) χ<sub>l+1/2</sub> + l χ<sub>l−1/2</sub>) / (2l + 1)，两种自旋相同，与 Quantum ESPRESSO 对磁性原子的做法一致。`last["hubbard_occupations"]` 为每个原子保存 N，形状为 (2, 2, 2l + 1, 2l + 1) complex128，其中 N[s, t] 是自旋 s 和 t 的矩阵块。与自旋轨道耦合同时使用时，DFT+U 目前只支持模守恒赝势，因为超软赝势的重叠算符 S 会使 S φ 的两种自旋混合。

## r2SCAN meta-GGA { #the-r2scan-meta-gga }

r2SCAN 是 [Furness 等 (2020)](../reference/references.md#furness2020) 提出的 meta-GGA。除密度及其梯度外，它还使用能带的动能密度，每种自旋的 τ = ½ Σ f |∇ψ|²。它对固体中的化学键、晶格和形成能的描述比 PBE 更好，计算量是 PBE 的几倍。它对许多绝缘磁性材料也更准确。但对铁这样的金属磁体，它会使磁矩偏大：

<!-- skip-test -->
```python
from mdapy.calculators import DFT

dft = DFT(800.0, kspacing=0.2, functional="r2scan")
result = dft.compute(system, ("energy", "forces", "virial"))
```

**赝势。** 请使用由 PBE 生成的模守恒赝势或 PAW 数据集。Quantum ESPRESSO 和 VASP 也通常这样做，因为用 r2SCAN 生成的文件很少。不是 PAW 数据集的超软赝势不能使用，因为文件中没有与缀加电荷对应的动能密度。这时请改用同一个库的 PAW 数据集。

- *PAW。* 在每一步中，MDAPY 都用 r2SCAN 重新计算球内的能量，使用全电子分波和平滑分波以及它们的动能密度。文件中也没有芯电子的动能密度，所以 MDAPY 重新求解芯轨道，每个数据集一次。芯电子本身仍取自由原子的 PBE 结果。请使用 pslibrary 的数据集。JTH 表的数据集采用另一种方式计算补偿电荷，会使铜的晶格常数产生约 0.03 Å 的误差（[具体数值](verification.md#quantum-espresso-on-the-same-input)）。
- *带芯电荷的模守恒赝势。* r2SCAN 既需要芯电子的密度，也需要芯电子的动能密度。如果文件含有动能密度（UPF 的 `PP_TAUMOD`），MDAPY 就使用它，与 Quantum ESPRESSO 相同。大多数文件只有密度。这时两者不匹配，计算器会警告一次，改用 PAW 数据集更好。以用 r2SCAN 生成的硅赝势为例，计入这一项时晶格常数为 5.440 Å，不计入时为 5.446 Å。

**密度网格。** meta-GGA 对密度网格比 GGA 更敏感。如果所有原子一起移动，能量会略有变化，力的总和会有一个很小的非零值。与其他泛函一样，MDAPY 会减去所有原子受力的平均值，并存入 `last["net_force"]`（硅在 400 eV 时为 4e-7 hartree/bohr，700 eV 时为 1e-7）。增大 `ecutrho` 可以使网格更密。

- *真空中的分子，使用 PAW 数据集*：`ecutrho` 需要 `encut` 的 12 倍或更多，因为分子的密度在球内变化很快。以盒子中的 CO 为例，截断能 816 eV，与非常密的网格比较：`ecutrho` 为 `encut` 的 6 到 10 倍时，力的误差为 20 到 30 meV/Å，能量的误差为 9 到 15 meV。从 12 倍起，两者降到 10 meV/Å 和 0.7 meV 以下。PBE 在 6 倍时就只有 1.5 meV/Å 和 0.05 meV。
- *模守恒赝势*：可以保持默认的 4 倍。这时 CO 的误差为 3.7 meV/Å 和 0.2 meV，6 倍时为 0.6 meV/Å 和 0.003 meV。
- *表面*：不需要特别设置。以铝的平板模型为例，从 6 倍起，不论哪种赝势，误差都在 0.4 meV/Å 和 0.4 meV 以内。

**可以与哪些功能同时使用。** r2SCAN 可以不考虑自旋，也可以用于共线自旋，但还不支持非共线自旋。DFT+U、混合精度和[电子结构](electronic-structure.md)的用法与 PBE 相同。计算能带时，使用自洽计算得到的密度和动能密度。

**怎样计算。** 这个泛函就是 libxc 的 `MGGA_X_R2SCAN` 和 `MGGA_C_R2SCAN`，为 GPU 重新编写。在任何一点，能量与 libxc 相差不超过 1e-11，导数相差不超过 1e-9。每一步都由能带计算 τ，并用 Pulay 方法与密度一起混合，与 Quantum ESPRESSO 相同。哈密顿量增加一项 −½ ∇·(V<sub>τ</sub> ∇ψ)，其中 V<sub>τ</sub> 是能量对 τ 的导数。因此每条能带要多做三对傅里叶变换。应力也增加相应的一项。

## HSE06 杂化泛函 { #the-hse06-hybrid }

HSE06 是 [Heyd、Scuseria 和 Ernzerhof (2003)](../reference/references.md#heyd2003) 提出的杂化泛函。它把 PBE 短程交换的四分之一换成能带的精确交换，屏蔽形式为 erfc(ω r)/r，ω = 0.106 1/bohr。它得到的带隙比 PBE 更接近实验，但计算量大得多。它既可以只用 Γ 点，也可以用 k 点网格，考虑或不考虑自旋都行：

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell：一个大的 System；silicon：硅晶体；两者沿 a、b、c 都是周期性的
dft = DFT(500.0, kpoints=(1, 1, 1), functional="hse")
result = dft.compute(cell, ("energy", "forces"))  # 大晶胞，仅 Γ 点

dft = DFT(500.0, kpoints=(4, 4, 4), functional="hse")
result = dft.compute(silicon, ("energy", "virial"))  # 整个网格，64 个 k 点
```

**怎样收敛。** MDAPY 先用 PBE 完成一次自洽计算，由得到的能带构建精确交换。然后保持这个交换不变，让密度收敛，直到残差降到第一步的十分之一。接着由新的能带重新构建交换，如此反复，直到能带与交换一致。有带隙时，这大约需要五到八轮，`last["hybrid_steps"]` 记录轮数。如果是 k 点很少的金属，或者有部分占据的简并能级，可能需要几十轮甚至更多，因为每次新的交换对能带的改变几乎与上一次一样大。

**如果不收敛。** 走了 `max_iterations` 三倍的步数仍不收敛，就会抛出 `CalculationFailed`，并列出最后几步的能量。这时可以增大 `max_iterations`。如果 `tolerance` 小于能量的数值噪声，再多的步数也达不到，这时应当增大 `tolerance`。以真空中的 O₂⁻ 离子为例，噪声约为 5e-8 eV。`tolerance` 小于约 3e-10 eV（1e-11 hartree）时，可能达到精确交换的舍入误差，再减小只会白白增加步数。

**结果。** 能量由最后的能带及其自身的精确交换计算，`last["exchange_energy"]` 是其中精确交换的部分，单位 eV。力和应力是这个能量的导数。密度网格在力中留下的误差怎样检查，见[力与密度网格](convergence.md#forces-and-the-grid-of-the-density)。

**k 点带来的计算量。** k 点 k 处的每条能带要与网格中所有 k' 处的占据能带交换，所以精确交换的计算量随 k 点数的平方增长。交换所用的网格与能带的网格相同，相当于 Quantum ESPRESSO 中大小相等的 q 网格。有对称性时，MDAPY 只求解不可约 k 点，其他 k 点的能带通过旋转得到。以 3 × 3 × 3 网格上的硅为例，27 个 k 点只需求解 4 个，结果与求解整个网格相差不超过 1e-13 hartree。

**可以与哪些功能同时使用：**

- *展宽。* 金属可以使用 `"gaussian"`、`"fermi-dirac"` 和 `"marzari-vanderbilt"`。`"methfessel-paxton"` 会抛出 `InvalidParameter`，因为它的占据数会低到 −0.035，如果某种自旋没有其他电子，精确交换的符号就会出错。
- *DFT+U 和[约束磁矩](constraints.md)*的用法与 PBE 相同。
- *非共线自旋和自旋轨道耦合*可以用于 k 点网格，需要模守恒赝势。这时网格的每个 k 点都要求解，不能使用能带组。
- *超软赝势和 PAW 数据集*考虑或不考虑自旋都可以用，但目前还不能与非共线自旋、自旋轨道耦合、DFT+U 或能带组同时使用。
- *续算。* 设置 `restart=True` 时，如果原子相对于上一次计算的位移（均方根）不超过 0.03 Å，下一次计算就直接从已有的能带和交换开始，跳过 PBE。
- *多块 GPU。* 设置 `comm` 时，自旋与 k 点的组合像 PBE 一样由各进程分担（[使用多块 GPU](gpus.md#many-gpus)）。为计算自己那部分交换，每个进程池都保存所有 k 点的占据能带。在能带组中，各进程分担能带的交换计算，但每个进程都保存全部占据能带的完整数据。
- *单精度。* `precision="mixed"` 时，前面几步的精确交换也用单精度计算。即使不设置它，如果只用 Γ 点和模守恒赝势，且 `tolerance` 不小于 3e-8 eV，能带的乘积及其势仍用单精度计算。最后一次交换、能量和应力总是用双精度，与全程双精度的结果相差不超过收敛容差。

**在同样的网格上比较能量。** HSE06 中不属于精确交换的部分比 PBE 更依赖密度网格。以硅为例，网格每边从 30 个点增加到 32 个点，能量变化 1e-4 到 1e-3 hartree，Quantum ESPRESSO 也是如此。两个程序之间还有一处不同。在密度梯度为零的地方，即落在格点上的原子或反演中心处，PBE 的短程交换并不为零。MDAPY 计入这些点。Quantum ESPRESSO 跳过它们，所以它的 HSE06 能量与有没有这样的点有关：以每边 32 个点的金刚石结构硅为例，这些点离开格点后，每个晶胞的能量变化 9.4e-3 hartree（0.26 eV），而 PBE 只变化 4.7e-7 hartree。

### 精确交换怎样计算 { #how-the-exact-exchange-is-computed }

占据能带的精确交换由密度网格上所有能带两两相乘得到，再用 [Lin (2016)](../reference/references.md#lin2016) 的方法压缩。k 与 k' 处的能带之间的相互作用是波矢 k − k' + **G** 处的屏蔽相互作用。

- *对称性。* 没有求解的 k' 处的能带，由相应的不可约 k 点得到：在网格上旋转和平移，涉及时间反演时再取复共轭。如果对称操作不能把 FFT 网格的格点对应到格点上，就不能在这里使用。这包括平移落在格点之间的操作（例如原子偏离理想位置的晶体），以及把点数不同的两个晶胞矢量混合起来的操作（例如晶胞矢量为 (a, 0) 和 (a/2, b/2) 的有心晶胞）。没有对称性，或者设置 `symmetry=False` 时，每个 k 点都要求解。
- *旋量。* 两条能带通过旋量的乘积交换，对两个分量求和。整个网格都要求解，因为时间反演和晶体的对称操作会混合两个分量。不考虑自旋轨道耦合时，不论磁矩沿哪个方向，结果都与共线自旋一致，能量相差不超过 1e-9 hartree，力相差不超过 5e-7 hartree/bohr。这点差别来自 PBE 部分，它要对方向求平均，而短程交换在这个平均中的形式会改变。
- *超软和 PAW。* 两条能带的乘积要加上由投影得到的缀加电荷，所用的 **G** 空间球以 **G** = 0 为中心，截断能是能带的四倍，也就是 Quantum ESPRESSO 为这类赝势设定的 `ecutfock`。交换还会改变投影子的强度，力和应力都包含这一项。在 PAW 原子的球内，价电子的交换用未屏蔽的库仑相互作用计算，由全电子分波的结果减去赝分波的结果，与 Quantum ESPRESSO 相同；单中心项使用 HSE06 的半局域部分。这类计算使用复数能带，只用 Γ 点时也是如此。HSE06 相对于 PBE 增加的部分与 Quantum ESPRESSO 比较，硅和铝相差不超过 1e-12 hartree，考虑自旋的三重态 Si₂ 分子相差不超过 2e-8 hartree。

### HSE06 能带 { #hse06-bands }

[`electronic_structure`](electronic-structure.md) 用于 HSE06 时，用法与其他泛函相同。它可以计算任意波矢处的能带、态密度和投影，不论这个波矢是否在自洽计算的网格上：

<!-- skip-test -->
```python
from mdapy.properties.electronic import electronic_structure

dft = DFT(500.0, kpoints=(6, 6, 6), functional="hse", smearing="fixed")
structure = electronic_structure(silicon, dft)
bands = structure.band_structure("fcc", bands=8)
```

计算过程中没有任何插值。MDAPY 保留自洽计算的占据能带，把它们的精确交换对整个网格求和，再作用到每个新波矢处的能带上。因此，精度取决于自洽计算的网格。对 400 eV 的硅，我们比较了六个波矢处最低的八条能带，以价带顶为零点，以 10 × 10 × 10 网格为参照。4 × 4 × 4 网格的差别在 0.07 eV 以内，6 × 6 × 6 在 0.012 eV 以内，8 × 8 × 8 在 0.002 eV 以内。在 Tesla V100 上，6 × 6 × 6 网格的自洽计算用时 22 s，51 个波矢的路径再用 28 s。

`mesh_error` 和 `magnetic_anisotropy` 用于 HSE06 时会抛出 `InvalidParameter`。如果自洽计算时几个进程分担了同一个 k 点的能带，计算能带也会抛出这个错误。

## 热电子的自由能泛函 { #free-energies-for-hot-electrons }

LDA、PBE 和上面的其他泛函描述的是零温下的电子。[热电子](hot-electrons.md)之间的交换会减弱，关联也会改变。有两个泛函考虑了这一点，它们是计算器的 `electron_temperature` 下的交换关联自由能。

| `functional` | 说明 | 自旋 |
|---|---|---|
| `"lda_gdsmfb"` | 按每一点的密度取均匀电子气的自由能，来自 [Groth 等 (2017)](../reference/references.md#groth2017)，由几种自旋极化度下电子气的量子蒙特卡洛模拟拟合得到 | 任意 |
| `"kdt16"` | 还使用密度的梯度，来自 [Karasiev 等 (2018)](../reference/references.md#karasiev2018)；电子温度很低时回到 PBE | 不支持 |

如果冷电子的计算用 PBE，热电子就用 `"kdt16"`：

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

除了占据数的熵，这个自由能自身也有熵，即 −∂F<sub>xc</sub>/∂T。`entropy_term` 包含这两部分，由它得到的[内能](warm-dense-matter.md#free-energy-and-internal-energy)和[Hugoniot 曲线](../properties/shock-hugoniot.md)也是如此。

![分别用冷电子泛函和热电子泛函计算的热铝的压强](images/thermal-xc-aluminium.png)

*左：3.0 g/cm³ 的 fcc 铝的压强随电子温度的变化，分别使用 PBE 和与它对应的自由能泛函。右：泛函计入温度后压强改变多少，分别为 LDA 和 GGA。点是 MDAPY 的结果，空心点使用超软赝势。线是 [Karasiev 等 (2018)](../reference/references.md#karasiev2018) 用 PAW 得到的结果，从论文图片的文件中读出。两者的比较见[验证](verification.md#exchange-and-correlation-of-hot-electrons)。*

影响有多大，取决于 T 与电子费米温度之比。正常密度下铝的费米温度为 135 000 K。图中的压强在 60 000 到 70 000 K 时最多低 9%，在 10 000 和 20 000 K 时高 2% 到 5%。比值很小时，这两个泛函回到冷电子的泛函。但由于对均匀电子气的拟合不同，它们与 `"lda_pw"` 和 `"pbe"` 仍有微小差别：不考虑自旋时，在价电子的密度范围（r<sub>s</sub> 为 2 到 20 bohr）内每个电子最多 0.3 mHa，在 r<sub>s</sub> = 1 处为 1 mHa。

如果要计算能量差，例如冲击波前后两个态之差，就用同一个泛函计算所有的态，冷的态使用较低的 `electron_temperature`。

两个泛函都支持模守恒和超软赝势，也支持混合精度；`"lda_gdsmfb"` 还支持共线和非共线自旋。目前没有专为它们生成的赝势，请使用 LDA 或 PBE 的赝势。它们不能用于 PAW 数据集、介电响应、微扰理论的声子和电声耦合，也不能用于 `hot_electrons`，因为后者的计算器描述的是基态。

## 定义 { #definition }

- **平面波。** 在每个 k 点，能带用动能不超过 `encut` 的平面波展开。由时间反演相联系的两个 k 点只求解一次。能带使用四倍截断能对应的 FFT 网格，密度和势使用 `ecutrho` 对应的网格。网格的选取与 Quantum ESPRESSO 相同：沿每个矢量至少 2 m + 1 个点，其中 m 是球内最大的米勒指数，且点数只含因子 2、3 和 5。有对称性时，点数还必须是分数平移分母的倍数（金刚石结构为 4）。如果 Γ 是唯一的 k 点（大晶胞常常如此），能带就是实数。这时 MDAPY 只存储一半平面波，因为另一半是它们的复共轭；结果相同，时间更短，显存减半。
- **超软赝势**求解 H ψ = ε S ψ，其中重叠算符 S = 1 + Σ |β⟩ q ⟨β|。每个原子的投影子强度在每一步都随势更新，密度中加入缀加电荷。
- **PAW** 在每个原子的径向网格上加入单中心项，包括与投影子占据数对应的全电子密度和赝密度、它们的 Hartree 能和交换关联能，以及这些能量对投影子强度的贡献。占据数与密度一起混合，与 Quantum ESPRESSO 相同。能量与 Quantum ESPRESSO 的总能量定义相同，不含冻结芯的能量。
- **自洽计算。** 能带用块 Davidson 方法求解，从自由原子的赝轨道开始。密度从电中性的自由原子开始：如果文件中的密度属于离子，例如 GBRV 的 Ni 只有 18 个电子中的 16 个，缺少的电子就放入它最弥散的 s 赝轨道。密度混合使用 Pulay 方法、Kresse 和 Furthmüller 的度规以及 Kerker 预条件子，用到最近 8 步。非共线自旋用 16 步，因为磁矩会缓慢地一起转动。如果计算不收敛，就抛出错误。
- **续算。** 设置 `restart` 时，计算从上一次的密度和能带开始，能带逐个平面波沿用。`restart=True` 时，密度中的自由原子部分移到新的位置（相当于 Quantum ESPRESSO 的 `pot_extrapolation='atomic'`）。`restart="second_order"` 时，把密度减去自由原子部分，再用最近三次计算外推，d(t+1) = d(t) + α (d(t) − d(t−1)) + β (d(t−1) − d(t−2))，其中 α 和 β 根据原子位移拟合。只有一次计算时与 `True` 相同，有两次计算时 α = 1、β = 0。如果 k 点、能带数、自旋或原子数变了，或者有原子离上一次的位置超过 0.25 Å，计算就从自由原子开始。位移在约 0.2 Å 以内时，续算能节省一到四步；超过 0.3 Å 时没有节省，而且考虑自旋时可能落到另一个解。如果从上一次计算出发不能收敛，就改从自由原子重新开始。
- **对称性。** spglib 找出使原子位置、原子种类和初始磁矩都保持不变的晶体对称操作，容差为 1e-5 bohr。网格约化为不可约 k 点，其中 k 与 R^T k 和 −k 等价。输出密度在倒空间的球上对它的各个对称像求平均，所以分数平移不必与 FFT 网格匹配。投影子的占据数和 PAW 的单中心强度用实球谐函数的旋转矩阵求平均，力和应力对所有操作求平均。没有对称性的结构（训练集中大多如此）只用时间反演约化网格。
- **力**包含 Quantum ESPRESSO 对尚未完全自洽的密度所做的修正。力的平均值只来自 FFT 网格，MDAPY 会减去它，并存入 `last["net_force"]`。
- **偶极修正**对每个密度都在势中加入一个锯齿势，并计入它的能量、它对离子的力，以及在保持电荷分数坐标的应变下能量的导数。对超软和 PAW 赝势，锯齿势与势的其他部分一样，也计入投影子的强度和缀加电荷的应力。
- **维里**是在保持平面波米勒指数不变的应变下能量的导数，与 Quantum ESPRESSO 和 VASP 的应力相同。截断能固定时，晶胞越大，平面波越多，不同体积的标签能量就是这样。所以这些能量的导数与维里相差一项基组不完备引起的 Pulay 应力（[Pulay 应力](convergence.md#the-pulay-stress)）。

<!-- translated from 23220479646a -->
