---
hide:
  - toc
---

# 密度泛函理论

<p class="runs-on" markdown>**运行于** NVIDIA GPU，或配合 ROCm 的 AMD GPU · [验证方法](verification.md) · [所需条件与局限](#what-it-needs-and-its-limits)</p>

这一部分用平面波密度泛函理论计算电子。`DFT` 对象是一个[计算器](../simulation/potentials/calculators.md)：它为弛豫、分子动力学、声子和训练集给出能量、力和应力。`electronic_structure` 从同一基态给出电子本身的行为。

**从这里开始：**[第一个计算](first.md)从安装一直做到硅的能带；[DFT 计算器](dft.md)列出全部参数。

<div class="grid cards overview" markdown>

-   [![硅的价电子密度，位于相邻原子之间的键上](images/electronic-density.png)](#the-calculator)

    **[计算器](#the-calculator)**

    泛函、截断能与网格，能收敛的自洽场，日志，多 GPU。

-   [![铁原子周围的磁化强度，在立方胞中以曲面表示](images/electronic-magnetization.png)](#magnetism)

    **[磁性](#magnetism)**

    磁态、固定磁矩、自旋轨道耦合、螺旋、交换、各向异性。

-   [![硅沿布里渊区路径的能带，旁边是态密度](images/electronic-silicon.png)](#electronic-structure)

    **[电子结构](#electronic-structure)**

    能带与态密度、化学键、电荷、网格上的场。

-   [![硅的声子谱和旁边的态密度](images/electronic-phonons.png)](#phonons-and-response)

    **[声子与响应](#phonons-and-response)**

    无需超胞的声子、介电张量、电声耦合。

-   [![金刚石氮-空位中心的自旋密度，分布在空位周围的原子上](images/zero-field-nv.png)](#surfaces-and-defects)

    **[表面与缺陷](#surfaces-and-defects)**

    功函数、电荷态、光的吸收与发射、磁共振。

-   [![质子在铝中沿路径所受的力，及其阻止本领随能量的变化](images/stopping-power-aluminium.png)](#hot-electrons-and-fast-atoms)

    **[热电子与快原子](#hot-electrons-and-fast-atoms)**

    激光加热的金属、温稠密物质、电子阻止。

</div>

## 计算器 { #the-calculator }

<div class="features" markdown>

- **[DFT 计算器](dft.md)** 晶胞的能量、力和维里，用于标注训练集、弛豫晶胞或运行分子动力学。`DFT(encut, ...).compute`
- **[赝势与泛函](functionals.md)** 模守恒、超软和 PAW 赝势文件；LDA、PBE、PBEsol、r2SCAN 和 HSE06；DFT+U。`pseudopotentials`、`functional`、`hubbard`
- **[截断能、k 点及其误差](convergence.md)** 让两者收敛，修正 Pulay 应力，估计网格误差。`encut`、`kspacing`、`basis_correction`、`mesh_error`
- **[自洽场不收敛时](scf.md)** 先改什么，再改什么。`preconditioner`、`mixing`、`rescue`
- **[日志、标签与续算](logs.md)** 每次计算的步骤和参数写入文件；从先前的基态开始。`log`、`save`、`start`
- **[GPU、内存与精度](gpus.md)** 一个或多个晶胞分给多块 GPU；让大晶胞装进显存。`comm`、`precision`

</div>

## 磁性 { #magnetism }

<div class="features" markdown>

- **[磁态与初始磁矩](magnetism.md)** 以铁磁、亚铁磁或反铁磁态开始计算。`magmoms`
- **[约束磁矩](constraints.md)** 把每个原子的磁矩保持在某个值。`constrain_moments`
- **[固定总磁矩](fixed-moment.md)** 把晶胞的总磁矩保持在某个值：固定自旋磁矩曲线、缺陷的自旋态。`total_magnetization`
- **[非共线磁性与自旋轨道耦合](noncollinear.md)** 指向任意方向的磁矩，以及与电子运动耦合的自旋。矢量形式的 `magmoms`、`spin_orbit`
- **[自旋螺旋](spin-spirals.md)** 在原子自身的晶胞中计算任意波矢自旋螺旋的能量。`spin_spiral`
- **[交换相互作用](exchange.md)** 铁磁体的交换相互作用，以及它的自旋波和居里温度。`exchange`
- **[Dzyaloshinskii–Moriya 相互作用](dmi.md)** 针对没有反演对称性的铁磁体。`spiralization`
- **[磁各向异性](magnetic-anisotropy.md)** 磁化方向对应的能量。`magnetic_anisotropy`

</div>

## 电子结构 { #electronic-structure }

<div class="features" markdown>

- **[电子结构](electronic-structure.md)** 一个基态能给出什么，以及任意波矢处的能量。`electronic_structure`、`energies`
- **[能带与态密度](bands.md)** 沿路径、在网格上，以及某温度下的电子。`band_structure`、`dos`、`thermal`
- **[投影态密度](projections.md)** 每个原子每个轨道的占比和电子数。`projected_dos`、`populations`
- **[化学键、COHP 与 COOP](bonding.md)** 逐个态考察原子对成键有多强。`cohp`
- **[能带反折叠](unfolding.md)** 超胞能带在其原胞路径上的表示。`unfold`
- **[网格上的密度与势](fields.md)** 电荷密度、磁化强度、势和 ELF。`density`、`magnetization`、`elf`
- **[原子的电荷与磁矩](charges.md)** 用 Hirshfeld 权重、Bader 分割面和轨道投影得到。`hirshfeld`、`bader`

</div>

## 声子与响应 { #phonons-and-response }

<div class="features" markdown>

- **[微扰理论计算声子](dfpt.md)** 直接用晶体自身的晶胞计算其简谐声子。`phonons`
- **[Hessian 标签](hessian-labels.md)** 一个构型的能量二阶导数，以及其磁矩的变化，用于训练势函数。`DFT(hessian=True)`
- **[介电响应](dielectric.md)** 绝缘体的高频介电张量和 Born 有效电荷。`dielectric`
- **[光学谱](dielectric-function.md)** 光的折射率、反射率和吸收，热金属也适用。`dielectric_function`
- **[电声耦合](electron-phonon.md)** 金属的电声耦合：双温模型的 G、λ 和 α²F。`electron_phonon`

</div>

## 表面与缺陷 { #surfaces-and-defects }

<div class="features" markdown>

- **[平板、偶极与功函数](slabs.md)** 修正跨越真空层的电场，每个表面的功函数。`dipole_correction`、`work_function`
- **[带电晶胞](charged-cells.md)** 处于某电荷态的缺陷：增减电子。`charge`
- **[缺陷的激发态](excited-states.md)** 把一个电子移到另一能级，得到吸收、发射和零声子线。`excitation`
- **[零场分裂](zero-field-splitting.md)** 自旋 1 及以上体系的 D 和 E，来自电子的磁偶极相互作用。`zero_field_splitting`
- **[超精细张量](hyperfine.md)** 缺陷或自由基自旋周围所有原子核的超精细张量，使用 PAW 数据集。`hyperfine`
- **[带电缺陷](../properties/charged-defects.md)** 见性质部分：经晶胞尺寸修正的形成能和跃迁能级。`finite_size_correction`、`defect_formation_energy`
- **[缺陷发光](../properties/luminescence.md)** 见性质部分：含声子的发光和吸收带。`huang_rhys`

</div>

## 热电子与快原子 { #hot-electrons-and-fast-atoms }

<div class="features" markdown>

- **[热电子](hot-electrons.md)** 电子温度远高于原子温度：热容、压强、与原子的耦合。`electron_temperature`、`hot_electrons`
- **[冲击与温稠密物质](warm-dense-matter.md)** 强冲击波后方或行星深处的物质。`electron_temperature`、[`shock_hugoniot`](../properties/shock-hugoniot.md)
- **[由 TDDFT 计算电子阻止](electronic-stopping.md)** 实时计算快原子损失给电子的能量；实验性功能。`electronic_stopping`

</div>

## 一次自洽场计算 { #a-self-consistent-field }

每次计算（一次 `compute` 或 `electronic_structure` 调用）求解一个自洽场。图中各阶段旁边列出了作用于该阶段的 `DFT` 参数：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
    In["<b>System</b>：带元素信息的周期晶胞<br/><i>pseudopotentials · functional · encut · ecutrho · kpoints · kspacing · symmetry</i>"]
    In --> Start["<b>初始密度</b>：自由原子叠加，以及初始磁矩<br/><i>magmoms · start · restart</i>"]
    Start --> V["由密度得到<b>势</b><br/><i>functional · hubbard · dipole_correction · constrain_moments</i>"]
    V --> B["在 GPU 上求每个 k 点的<b>能带</b><br/><i>bands · precision · kernels · comm</i>"]
    B --> O["<b>占据数</b>和费米能级<br/><i>smearing · sigma</i>"]
    O --> N["<b>新密度</b>和磁化强度，并对称化<br/><i>symmetry · 前几步固定的磁矩</i>"]
    N --> M["新旧密度<b>混合</b><br/><i>mixing · magnetic_mixing · preconditioner · kerker</i>"]
    M --> Q{"变化小于<br/><i>tolerance</i>？"}
    Q -- "否" --> V
    Q -- "超过 max_iterations" --> X["CalculationFailed"]
    Q -- "是" --> R["<b>能量、力、应力</b><br/><i>basis_correction · hirshfeld · bader</i>"]
    R --> L["<b>result</b> · <b>last</b> · log · save"]
```

[自洽场不收敛时](scf.md)说明应该先改哪些参数。设置 `comm` 后，多块 GPU 分担一个晶胞的 k 点和自旋；当 GPU 数多于 k 点和自旋时，还会分担能带：见[多 GPU](gpus.md#many-gpus)。

## 所需条件与局限 { #what-it-needs-and-its-limits }

- **一块 GPU**：V100 及之后的 NVIDIA GPU 配合 MDAPY 的 GPU 部分（`pip install "mdapy[cuda12]"`），或配合 ROCm 的 AMD GPU：见[安装](../getting-started/installation.md)。没有 GPU 无法运行。
- **赝势**为 UPF 文件，例如 [PseudoDojo](http://www.pseudo-dojo.org) 或 [SSSP](https://www.materialscloud.org/discover/sssp) 的赝势，放在由 `MDAPY_PSEUDO_DIR` 或参数 `pseudopotentials` 指定的文件夹中。
- **规模**：最多几百个原子的晶胞可在一块 GPU 上运行，一个晶胞也可以分给多块 GPU（[性能](../performance/dft.md)）。
- **仅支持周期性晶胞**：分子或平板模型通过在周围加真空层来计算。
- **激发态**指[把一个电子移到另一能级](excited-states.md)得到的态，以及实时计算的[快原子周围](electronic-stopping.md)的电子，不是 GW；[光谱](dielectric-function.md)基于独立电子近似。
- **可信度**：[验证](verification.md)页面在相同输入下把它与另一个平面波程序以及全电子程序进行比较。

## 输出结果 { #what-comes-out }

`compute` 像所有计算器一样返回能量、力和维里，因此 DFT 结果可以用在势函数结果能用的任何地方：[能量最小化](../simulation/minimize.md)、[分子动力学](../simulation/running.md)、[性质计算](../properties/index.md)和[训练集](../mlip/index.md)。电子结构给出用于[绘图](../analysis/visualization/plots.md)的表和数组，以及用于[等值面](../analysis/isosurface.md)和文件的 `VolumetricField` 网格。示例[从 DFT 得到势函数](../examples/dft-potential.md)从结构到标签再到训练好的势函数走了一遍。

<!-- translated from 998e11c99a1c -->
