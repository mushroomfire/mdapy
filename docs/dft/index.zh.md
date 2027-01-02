---
hide:
  - toc
---

# 密度泛函理论

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md) · [需要什么，有哪些限制](#what-it-needs-and-its-limits)</p>

密度泛函理论从电子出发计算材料，不需要拟合势函数。如果手头的材料没有合适的势函数，或者要给机器学习势准备训练集，又或者想知道能带、电荷和磁矩，就可以用它。MDAPY 有自己编写的 DFT，采用平面波基组。

`DFT` 对象是一个[计算器](../simulation/potentials/calculators.md)，返回能量、力和应力，所以弛豫、分子动力学和声子计算可以像用势函数一样用它。要计算电子性质，就把同一个对象交给 `electronic_structure`。

**从这里开始：**[第一个计算](first.md)从安装讲起，一直做到硅的能带。[DFT 计算器](dft.md)解释每一个参数。

<div class="grid cards overview" markdown>

-   [![硅的价电子密度，集中在相邻原子之间的键上](images/electronic-density.png)](#the-calculator)

    **[计算器](#the-calculator)**

    设置一次计算，让它收敛，并在一块或多块 GPU 上运行。

-   [![铁原子周围的磁化强度，以立方晶胞中的等值面表示](images/electronic-magnetization.png)](#magnetism)

    **[磁性](#magnetism)**

    找出晶体的磁态，计算磁矩之间的耦合有多强。

-   [![硅沿布里渊区路径的能带，旁边是态密度](images/electronic-silicon.png)](#electronic-structure)

    **[电子结构](#electronic-structure)**

    计算能带和态密度，分析化学键，看电子分布在哪里。

-   [![硅的声子谱，旁边是态密度](images/electronic-phonons.png)](#phonons-and-response)

    **[声子与响应](#phonons-and-response)**

    不用超胞计算声子，以及材料对电场和光的响应。

-   [![金刚石中氮-空位色心的自旋密度，分布在空位周围的原子上](images/zero-field-nv.png)](#surfaces-and-defects)

    **[表面与缺陷](#surfaces-and-defects)**

    计算功函数和带电缺陷，以及缺陷的光学和磁学信号。

-   [![质子在铝中沿路径受到的力，以及阻止本领随能量的变化](images/stopping-power-aluminium.png)](#hot-electrons-lasers-and-fast-atoms)

    **[热电子、激光与快原子](#hot-electrons-lasers-and-fast-atoms)**

    研究激光加热的金属、温稠密物质，以及被电子减速的快原子。

</div>

## 计算器 { #the-calculator }

<div class="features" markdown>

- **[DFT 计算器](dft.md)** 计算晶胞的能量、力和维里，用于弛豫、分子动力学和训练集。`DFT(encut, ...).compute`
- **[赝势与泛函](functionals.md)** 可以读取哪些赝势文件，LDA、PBE、PBEsol、r2SCAN、HSE06 和 DFT+U 怎么选。`pseudopotentials`、`functional`、`hubbard`
- **[截断能、k 点及其误差](convergence.md)** 要达到所需的精度，截断能和 k 点要取多大，以及怎样修正 Pulay 应力。`encut`、`kspacing`、`basis_correction`、`mesh_error`
- **[自洽迭代不收敛怎么办](scf.md)** 先改哪个参数，不行再试什么。`preconditioner`、`mixing`、`rescue`
- **[日志、标签与续算](logs.md)** 通过日志文件了解计算进展，从以前算好的基态接着算。`log`、`save`、`start`
- **[GPU、显存与精度](gpus.md)** 用多块 GPU 分担一个或多个晶胞，让大晶胞放得进显存。`comm`、`precision`
- **[无轨道 DFT](orbital-free.md)** 只用电子密度，计算简单金属的几千个原子。`OrbitalFreeDFT`

</div>

## 磁性 { #magnetism }

<div class="features" markdown>

- **[磁态与初始磁矩](magnetism.md)** 从铁磁、亚铁磁或反铁磁的初始磁矩开始计算，找出材料的磁态。`magmoms`
- **[约束磁矩](constraints.md)** 指定每个原子的磁矩，计算这种状态的能量。`constrain_moments`
- **[固定总磁矩](fixed-moment.md)** 指定整个晶胞的总磁矩，用于计算固定自旋磁矩曲线和缺陷的自旋态。`total_magnetization`
- **[非共线磁性与自旋轨道耦合](noncollinear.md)** 磁矩可以指向任意方向，自旋可以与电子的轨道运动耦合。`magmoms` 用矢量给出，`spin_orbit`
- **[自旋螺旋](spin-spirals.md)** 不用超胞，计算任意波矢的自旋螺旋的能量。`spin_spiral`
- **[交换相互作用](exchange.md)** 铁磁体的磁矩之间耦合有多强，以及自旋波和居里温度。`exchange`
- **[所有磁性原子之间的交换作用](pair-exchange.md)** 用于晶胞中有几个磁性原子的反铁磁体、亚铁磁体和合金，只需一次自洽计算。`pair_exchange`
- **[Dzyaloshinskii–Moriya 相互作用](dmi.md)** 在没有反演对称性的铁磁体中，是这种相互作用让相邻磁矩彼此偏转。`spiralization`
- **[磁各向异性](magnetic-anisotropy.md)** 能量怎样随磁化方向变化。`magnetic_anisotropy`

</div>

## 电子结构 { #electronic-structure }

<div class="features" markdown>

- **[电子结构](electronic-structure.md)** 算好一个基态后能得到哪些量，以及怎样计算任意波矢处的能带能量。`electronic_structure`、`energies`
- **[能带与态密度](bands.md)** 沿路径计算能带，在网格上计算态密度，以及电子在某一温度下的性质。`band_structure`、`dos`、`thermal`
- **[投影态密度](projections.md)** 每个原子的各个轨道对一个态贡献多少，又占有多少电子。`projected_dos`、`populations`
- **[化学键、COHP 与 COOP](bonding.md)** 逐个态分析原子对之间的成键强弱。`cohp`
- **[能带反折叠](unfolding.md)** 把超胞的能带还原到原胞的路径上。`unfold`
- **[网格上的密度与势](fields.md)** 以三维数据的形式得到电荷密度、磁化强度、势和 ELF。`density`、`magnetization`、`elf`
- **[原子的电荷与磁矩](charges.md)** 每个原子分到多少电子，可以按 Hirshfeld 权重、Bader 分割面或轨道投影来划分。`hirshfeld`、`bader`
- **[精确交换与 RPA 能量](rpa.md)** 由全部能带计算小晶胞的能量，比 PBE 更准确，并包含层与层之间的吸引。`rpa`
- **[GW 准粒子能量](gw.md)** 计算半导体和绝缘体的带隙和能带，LDA 和 PBE 给出的带隙偏小。`gw`

</div>

## 声子与响应 { #phonons-and-response }

<div class="features" markdown>

- **[微扰理论计算声子](dfpt.md)** 直接用晶体自身的晶胞计算简谐声子。`phonons`
- **[Hessian 标签](hessian-labels.md)** 计算一个构型的能量二阶导数和磁矩的变化，用来训练势函数。`DFT(hessian=True)`
- **[介电响应](dielectric.md)** 计算绝缘体的高频介电张量和 Born 有效电荷。`dielectric`
- **[光学谱](dielectric-function.md)** 计算折射率、反射率和光吸收，也适用于电子温度很高的金属。`dielectric_function`
- **[有限动量的能量损失](energy-loss.md)** 计算 EELS 和 X 射线非弹性散射测到的等离激元和其他能量损失，考虑电子之间的相互响应。`energy_loss`
- **[电声耦合](electron-phonon.md)** 金属中的电子加热原子有多快：双温模型的 G，以及 λ 和 α²F。`electron_phonon`

</div>

## 表面与缺陷 { #surfaces-and-defects }

<div class="features" markdown>

- **[平板模型、偶极与功函数](slabs.md)** 修正真空层中的电场，得到每个表面的功函数。`dipole_correction`、`work_function`
- **[STM 图像](stm.md)** 扫描隧道显微镜在某个电压下看到的表面，以及两个能量之间的态的密度。`stm`、`local_dos`
- **[带电晶胞](charged-cells.md)** 增加或减少电子，计算处于某个电荷态的缺陷。`charge`
- **[缺陷的激发态](excited-states.md)** 把一个电子移到另一个能级，计算吸收、发射和零声子线。`excitation`
- **[零场分裂](zero-field-splitting.md)** 对自旋为 1 或更大的缺陷，由电子之间的磁偶极相互作用计算 D 和 E。`zero_field_splitting`
- **[超精细张量](hyperfine.md)** 缺陷或自由基的自旋与周围原子核怎样耦合，需要 PAW 数据集。`hyperfine`
- **[电场梯度](field-gradients.md)** 计算 NMR 中原子核的四极耦合和 穆斯堡尔谱线的分裂，需要 PAW 数据集。`field_gradients`
- **[带电缺陷](../properties/charged-defects.md)** 在性质部分：计算形成能和跃迁能级，并修正晶胞尺寸带来的误差。`finite_size_correction`、`defect_formation_energy`
- **[缺陷发光](../properties/luminescence.md)** 在性质部分：计算包含声子的发光带和吸收带。`huang_rhys`

</div>

## 热电子、激光与快原子 { #hot-electrons-lasers-and-fast-atoms }

<div class="features" markdown>

- **[热电子](hot-electrons.md)** 电子温度远高于原子温度时，计算热容、压强以及电子与原子的耦合。`electron_temperature`、`hot_electrons`
- **[冲击与温稠密物质](warm-dense-matter.md)** 计算强冲击波后方或行星深处的物质。`electron_temperature`、[`shock_hugoniot`](../properties/shock-hugoniot.md)
- **[由 TDDFT 计算电子阻止](electronic-stopping.md)** 用实时演化计算快原子传给电子多少能量（实验性功能）。`electronic_stopping`
- **[由 TDDFT 计算激光脉冲](laser-pulses.md)** 用实时演化计算晶体从飞秒脉冲吸收的能量，以及由瞬时脉冲得到的光谱（实验性功能）。`laser_excitation`、`kick_spectrum`

</div>

## 一次自洽计算 { #a-self-consistent-field }

每调用一次 `compute` 或 `electronic_structure`，就要做一次自洽计算。MDAPY 先用自由原子的电子密度作为初始密度，求出对应的势，再解出电子在这个势中的状态，得到改进后的密度，如此反复，直到变化小于 `tolerance`。下图画出了各个阶段，斜体是作用于该阶段的 `DFT` 参数：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
    In["<b>System</b>：带元素的周期性晶胞<br/><i>pseudopotentials · functional · encut · ecutrho · kpoints · kspacing · symmetry</i>"]
    In --> Start["<b>初始密度</b>：自由原子的密度，加上初始磁矩<br/><i>magmoms · start · restart</i>"]
    Start --> V["由密度计算<b>势</b><br/><i>functional · hubbard · dipole_correction · constrain_moments</i>"]
    V --> B["在 GPU 上求每个 k 点的<b>能带</b><br/><i>bands · precision · kernels · comm</i>"]
    B --> O["确定<b>占据数</b>和费米能级<br/><i>smearing · sigma</i>"]
    O --> N["计算<b>新的密度</b>和磁化强度，并对称化<br/><i>symmetry · 前几步固定的磁矩</i>"]
    N --> M["<b>混合</b>新旧密度<br/><i>mixing · magnetic_mixing · preconditioner · kerker</i>"]
    M --> Q{"变化小于<br/><i>tolerance</i>？"}
    Q -- "否" --> V
    Q -- "超过 max_iterations" --> X["CalculationFailed"]
    Q -- "是" --> R["计算<b>能量、力、应力</b><br/><i>basis_correction · hirshfeld · bader</i>"]
    R --> L["<b>result</b> · <b>last</b> · log · save"]
```

如果迭代不收敛，[自洽迭代不收敛怎么办](scf.md)会告诉你先改其中哪些参数。设置 `comm` 后，多块 GPU 分担一个晶胞的 k 点和自旋；GPU 的数量超过 k 点与自旋的组合数时，能带也会分给多块 GPU 计算，见[多 GPU](gpus.md#many-gpus)。

## 需要什么，有哪些限制 { #what-it-needs-and-its-limits }

- **GPU**，以及 MDAPY 的 GPU 部分。只有 CPU 时不能运行 DFT。哪些 GPU 可以用，见[安装](../getting-started/installation.md#on-a-gpu)。
- **赝势**，UPF 格式，例如 [PseudoDojo](http://www.pseudo-dojo.org) 或 [SSSP](https://www.materialscloud.org/discover/sssp) 的赝势。用环境变量 `MDAPY_PSEUDO_DIR` 或参数 `pseudopotentials` 告诉 MDAPY 它们在哪个文件夹。
- **体系大小。** 一块 GPU 最多能算几百个原子的晶胞，多块 GPU 可以分担一个晶胞。需要多长时间，见[性能](../performance/dft.md)。
- **只支持周期性晶胞。** 计算分子或平板模型时，要在周围加上真空层。
- **激发态**只有三种情况：[把一个电子移到另一个能级](excited-states.md)，用实时演化计算[快原子周围](electronic-stopping.md)或[激光脉冲中](laser-pulses.md)的电子，以及快电子和 X 射线的[能量损失](energy-loss.md)。不支持 GW，[光学谱](dielectric-function.md)采用独立电子近似。
- **准确性。** [验证](verification.md)页用相同的输入与另一个平面波程序对比，也与全电子程序对比。

## 输出结果 { #what-comes-out }

DFT 的结果与势函数的结果形式相同，所以用法也相同，可以用于[能量最小化](../simulation/minimize.md)、[分子动力学](../simulation/running.md)、[性质计算](../properties/index.md)和[训练集](../mlip/index.md)。电子结构的结果有两种：表格和数组可以直接[画图](../analysis/visualization/plots.md)，`VolumetricField` 网格数据可以画成[等值面](../analysis/isosurface.md)，也可以写入文件。[从 DFT 得到势函数](../examples/dft-potential.md)这个例子从准备结构、标注开始，一直做到训练出势函数。

<!-- translated from 7eea6528f684 -->
