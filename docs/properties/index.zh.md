---
hide:
  - toc
---

# 性质

这一部分计算材料的性质，每项只需一次调用。性质是以结构和计算器为参数的函数，几乎所有性质都接受任意计算器：MDAPY 的势函数、机器学习模型、[DFT](../dft/index.md) 或 LAMMPS。

有些性质来自静态计算：0 K 或准谐近似下的弛豫和位移原子上的力。下文标有 *MD* 的另一些自己运行[分子动力学](../simulation/index.md)，包含某温度下的全部非谐效应；各自的页面说明它们在哪里运行。

**从这里开始：**[弹性常数](elastic-constants.md)和[声子](phonons.md)，这是最常用的两项。能带、交换和磁各向异性等电子性质在 [DFT](../dft/index.md) 部分。

<div class="grid cards overview" markdown>

-   [![铜的一个晶界，一排风筝状结构单元，按中心对称参数着色](images/grain-boundary-energy.png)](#defects)

    **[缺陷](#defects)**

    空位、表面、层错、晶界、带电缺陷。

-   [![铜和钛沿各方向的杨氏模量](images/elastic-surfaces.png)](#elasticity)

    **[弹性](#elasticity)**

    静止和有限温度下晶体与薄片的弹性常数。

-   [![铜的声子谱和旁边的态密度](images/phonons.png)](#phonons)

    **[声子](#phonons)**

    声子谱、态密度、力常数、随温度的软化。

-   [![铜的热导率随温度的变化及其声子寿命](images/thermal-conductivity.png)](#thermal-conductivity)

    **[热导率](#thermal-conductivity)**

    由声子计算，或用分子动力学的三种方法。

-   [![铜镍相图，固相与液相之间的透镜形区域](images/phase-diagram.png)](#thermodynamics)

    **[热力学](#thermodynamics)**

    热膨胀、自由能、熔点、相图、冲击。

</div>

## 缺陷 { #defects }

<div class="features" markdown>

- **[缺陷能量](defect-energies.md)** 空位、表面、层错以及面内各种滑移的能量。`vacancy_formation_energy`、`interstitial_formation_energy`、`surface_energy`、`gamma_surface`
- **[Peierls–Nabarro 模型](peierls-nabarro.md)** 由滑移能量得到位错芯：其宽度，以及使其运动所需应力的数量级。`peierls_nabarro`
- **[晶界能](grain-boundary-energy.md)** 在立方和六方晶体中尝试多种结构，取能量最低者。`grain_boundary_energy`
- **[带电缺陷](charged-defects.md)** 经晶胞尺寸修正的形成能和跃迁能级。`finite_size_correction`、`defect_formation_energy`、`charge_transition_levels`
- **[缺陷发光](luminescence.md)** 光学跃迁的 Huang–Rhys 因子，以及其发光和吸收带。`huang_rhys`、`configuration_coordinate`
- **[弹性偶极子](elastic-dipole.md)** 点缺陷在周围晶体中留下的应力，以及它的弛豫体积。`elastic_dipole`
- **[激活体积](activation-volume.md)** 应力如何改变某事件的势垒。`activation_volume`
- **[有限温度下的层错](stacking-fault-temperature.md)** 层错的自由能。`stacking_fault_free_energy` · *MD*
- **[由过渡态理论计算速率](../simulation/transition-rates.md)** 见模拟部分：某事件（如空位跳跃）发生得多频繁。`vineyard_rate`

</div>

## 弹性 { #elasticity }

<div class="features" markdown>

- **[弹性常数](elastic-constants.md)** 0 K 下的弹性常数，含模量和沿各方向的刚度。`elastic_constants`
- **[有限温度下的弹性常数](thermal-elastic.md)** 准谐近似。`thermal_elastic_constants`
- **[由分子动力学计算弹性常数](md-elastic.md)** 包含全部非谐效应，并给出标准误差。`md_elastic_constants` · *MD*
- **[二维材料](sheets.md)** 石墨烯这类薄片有何不同。`young_modulus`

</div>

??? note "该用哪种弹性常数"

    | 调用 | 温度 | 包含 | 代价 | 适用场合 |
    |---|---|---|---|---|
    | `elastic_constants` | 0 K | 弛豫后的晶体 | 几次弛豫 | 初步数值，任意计算器，包括 DFT |
    | `thermal_elastic_constants` | 任意温度，准谐 | 热膨胀和简谐振动 | 多个应变下的声子 | 远低于熔点的晶体 |
    | `md_elastic_constants` | 单一温度，MD | 全部非谐效应，带标准误差 | 小应变下的长时间运行 | 高温、合金，以及检验其他方法 |

    低温下三者一致。接近熔点时，准谐弹性常数缺少分子动力学所包含的非谐软化。

## 声子 { #phonons }

<div class="features" markdown>

- **[声子](phonons.md)** 简谐声子谱、态密度和热力学量。`phonons`
- **[力常数](force-constants.md)** 由力拟合的二阶和三阶力常数。`force_constants`
- **[键刚度](bond-stiffness.md)** 沿化学键的弹簧，可给出元素任意排布的声子。`bond_stiffness`
- **[有限温度下的声子](thermal-phonons.md)** 由运动中的原子得到。`thermal_phonons` · *MD*

</div>

## 热导率 { #thermal-conductivity }

<div class="features" markdown>

- **[由声子计算](thermal-conductivity.md)** 弛豫时间近似，含三声子散射。`thermal_conductivity`
- **[Green–Kubo](green-kubo.md)** 由热流涨落计算，适用于晶体或液体。`green_kubo` · *MD*
- **[HNEMD](hnemd.md)** 晶体在小驱动场下。`hnemd` · *MD*
- **[NEMD](nemd.md)** 晶体置于冷热两个热浴之间。`nemd` · *MD*

</div>

`green_kubo` 和 `hnemd` 的热流需要能给出每个原子应力的势函数：EAM、对势、NEP、最多一个消息层的 MIRAP、Stillinger–Weber 或 Tersoff（`green_kubo` 也可用 LAMMPS）。

??? note "该用哪种热导率方法"

    | 调用 | 包含 | 代价 | 计算器 | 适用场合 |
    |---|---|---|---|---|
    | `thermal_conductivity` | 简谐声子的三声子散射，弛豫时间近似 | 两阶力常数，无需动力学 | 任意，通过其力常数 | 低温和中温下的晶体，按模式分解；量子占据数 |
    | `green_kubo` | 平衡态下的各阶非谐性 | 长时间运行和多个随机种子，积分收敛缓慢 | EAM、对势、NEP、最多一个消息层的 MIRAP、Stillinger–Weber 或 Tersoff；LAMMPS | 晶体和液体 |
    | `hnemd` | 各阶非谐性，场足够小以保持线性 | 每个方向一次运行，比 Green–Kubo 快 | EAM、对势、NEP、最多一个消息层的 MIRAP、Stillinger–Weber 或 Tersoff | 晶体 |
    | `nemd` | 各阶非谐性，跨有限长度 | 两个热浴之间的长盒子；其热导率随长度增大 | 任意 | 纳米结构和界面，长度依赖的热导率 |

    三种动力学方法都把原子当作经典粒子。在德拜温度以下，声子占据数是量子的，弛豫时间近似的热导率包含这一点，动力学方法则不包含。

## 热力学 { #thermodynamics }

<div class="features" markdown>

- **[准谐近似](quasi-harmonic.md)** 热膨胀、体模量、热容和 Gibbs 能。`quasi_harmonic`
- **[自由能](free-energy.md)** 经典原子固体或液体的自由能。`free_energy` · *MD*
- **[化学势差](chemical-potential.md)** 合金中两种元素的化学势差，用于计算包含短程有序的固溶体自由能。`chemical_potential_difference` · *MD*
- **[熔点](melting-point.md)** 用一个盒子中的两相共存确定。`melting_point` · *MD*
- **[冲击的 Hugoniot 曲线](shock-hugoniot.md)** 由已完成的定容分子动力学运行得到。`shock_hugoniot`
- **[二元相图](phase-diagram.md)** 由自由能随成分的变化得到。`binary_phase_diagram`
- **[压强–温度相图](pressure-temperature.md)** 单一元素的相图，由各相的自由能得到。`pressure_temperature_diagram`

</div>

热力学各项层层相依：先得到所需温度和压强下的自由能，再由它们得到相图。熔点则独立得到。

## 输出结果 { #what-comes-out }

这些调用位于 `mdapy.properties.defects`、`.elastic`、`.phonons`、`.transport` 和 `.thermodynamics` 中，按给出的结果命名。每个返回一个带数组和 polars 表的结果对象，可直接用于[绘图](../analysis/visualization/plots.md)和[拟合](../analysis/fitting/curve-fitting.md)。下列示例把几项性质放在一起计算：[弹性各向异性](../examples/elastic-anisotropy.md)、[缺陷能量](../examples/defect-energies.md)和[从 DFT 得到势函数](../examples/dft-potential.md)。

<!-- translated from 29f7056e2f6e -->
