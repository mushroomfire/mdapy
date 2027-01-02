---
hide:
  - toc
---

# 性质

这一部分计算材料的性质：刚度多大，怎样振动和导热，产生一个缺陷要多少能量，在什么温度熔化。每项性质对应一个函数，多数函数的输入是一个结构和一个[计算器](../simulation/potentials/calculators.md)。请先弛豫晶体；函数还需要的其他输入见各自的页面。几乎每个函数都能使用任意计算器：MDAPY 的势函数、机器学习模型、[DFT](../dft/index.md) 或 LAMMPS。

多数性质是静态计算的，由弛豫后的结构和原子位移后的受力得到，对应 0 K，或准谐近似下的某一温度。下文标有 *MD* 的函数会自己运行[分子动力学](../simulation/index.md)，耗时更长，但包含全部非谐效应。

**从这里开始：** [弹性常数](elastic-constants.md)和[声子](phonons.md)是最常用的两项性质。能带、交换和磁各向异性等电子性质在 [DFT](../dft/index.md) 部分。

<div class="grid cards overview" markdown>

-   [![铜的一个晶界，一排风筝形结构，按中心对称参数着色](images/grain-boundary-energy.png)](#defects)

    **[缺陷](#defects)**

    计算空位、表面、层错和晶界的能量，也包括带电缺陷。

-   [![铜和钛沿各方向的杨氏模量](images/elastic-surfaces.png)](#elasticity)

    **[弹性](#elasticity)**

    计算晶体和二维薄片在静止时、压强下或某一温度下的弹性常数。

-   [![铜的声子谱和旁边的态密度](images/phonons.png)](#phonons)

    **[声子](#phonons)**

    计算声子谱、态密度和力常数，以及它们随温度的变化。

-   [![铜的热导率随温度的变化，以及其声子的寿命](images/thermal-conductivity.png)](#thermal-conductivity)

    **[热导率与粘度](#thermal-conductivity)**

    计算材料的导热能力，以及液体流动的难易。

-   [![氟化锰的自旋波散射中子的强度](images/spin-waves.png)](#magnetism)

    **[磁性](#magnetism)**

    计算磁体的自旋波，以及中子能看到的部分。

-   [![铜镍相图，固相与液相之间的透镜形区域](images/phase-diagram.png)](#thermodynamics)

    **[热力学](#thermodynamics)**

    计算热膨胀、自由能、熔点和相图。

</div>

## 缺陷 { #defects }

<div class="features" markdown>

- **[缺陷能量](defect-energies.md)** 空位、间隙原子、表面或层错的能量，以及某个面内任意滑移的能量。`vacancy_formation_energy`、`interstitial_formation_energy`、`surface_energy`、`stacking_fault_energy`、`gamma_surface`
- **[Peierls–Nabarro 模型](peierls-nabarro.md)** 位错芯有多宽，大约多大的应力能使位错运动。`peierls_nabarro`
- **[用少量原子计算位错芯](flexible-boundary.md)** 在小圆柱中弛豫位错芯，结果如同它处在无限大的晶体中，例如用 DFT 计算。`relax_dislocation`
- **[晶界能](grain-boundary-energy.md)** 尝试一个晶界的多种结构，找出能量最低的一种。`grain_boundary_energy`
- **[晶界结构搜索](grain-boundary-search.md)** 在更大的晶胞中对随机初始结构退火，晶界处的原子数也可以变化。`grain_boundary_search`
- **[带电缺陷](charged-defects.md)** 半导体和绝缘体中缺陷的形成能和跃迁能级，经晶胞尺寸修正。`finite_size_correction`、`defect_formation_energy`、`charge_transition_levels`
- **[缺陷发光](luminescence.md)** 缺陷发射和吸收的光，及其 Huang–Rhys 因子。`huang_rhys`、`configuration_coordinate`
- **[正电子寿命](positron-lifetimes.md)** 正电子在晶体、空位或空洞中存活多久，实验用它鉴别缺陷。`positron_lifetime`、`positron_trapping`
- **[弹性偶极子](elastic-dipole.md)** 点缺陷怎样使周围的晶体变形，以及它的弛豫体积。`elastic_dipole`
- **[激活体积](activation-volume.md)** 应力怎样改变一个事件的势垒。`activation_volume`
- **[有限温度下的层错](stacking-fault-temperature.md)** 层错的自由能。`stacking_fault_free_energy` · *MD*
- **[由过渡态理论计算速率](../simulation/transition-rates.md)** 在“模拟”部分：一个事件（例如空位的跳跃）多久发生一次。`vineyard_rate`

</div>

## 弹性 { #elasticity }

<div class="features" markdown>

- **[弹性常数](elastic-constants.md)** 0 K 的弹性常数，以及各种模量和沿任意方向的刚度。`elastic_constants`
- **[压强下的弹性常数](elastic-pressure.md)** 晶体在多大的压强下失稳，以及三阶弹性常数。`pressure_elastic_constants`、`third_order_elastic_constants`
- **[有限温度下的弹性常数](thermal-elastic.md)** 采用准谐近似。`thermal_elastic_constants`
- **[由分子动力学计算弹性常数](md-elastic.md)** 包含全部非谐效应，并给出标准误差。`md_elastic_constants` · *MD*
- **[二维材料](sheets.md)** 计算石墨烯这样的二维薄片时有哪些不同。`young_modulus`

</div>

??? note "该用哪种弹性常数"

    | 函数 | 温度 | 包含什么 | 代价 | 适用场合 |
    |---|---|---|---|---|
    | `elastic_constants` | 0 K | 弛豫后的晶体 | 几次弛豫 | 初步估计，任意计算器都可以，包括 DFT |
    | `pressure_elastic_constants` | 0 K | 弛豫到各个压强的晶体 | 每个压强几次弛豫 | 压强或拉力下的声速、模量和稳定性 |
    | `third_order_elastic_constants` | 0 K | 静止晶体的有限应变 | 立方晶体 9 次弛豫，没有对称性时 45 次 | 非线性响应，以及弹性常数怎样随压强变化 |
    | `thermal_elastic_constants` | 任意，准谐近似 | 热膨胀和简谐振动 | 几个应变下的声子 | 远低于熔点的晶体 |
    | `md_elastic_constants` | 一个温度，在 MD 中 | 全部非谐效应，带标准误差 | 小应变下的长时间运行 | 高温、合金，以及检验另外两种方法 |

    晶体静止、温度很低时，`elastic_constants`、`thermal_elastic_constants` 和 `md_elastic_constants` 一致。接近熔点时，准谐近似的弹性常数偏高，因为它不包含非谐软化。

## 声子 { #phonons }

<div class="features" markdown>

- **[声子](phonons.md)** 简谐近似下的声子谱、态密度和热力学性质，以及各模式的对称性。`phonons`
- **[声子反折叠](phonon-unfolding.md)** 把合金或含缺陷晶体的声子放到理想小晶胞的路径上。`Phonons.unfold`
- **[力常数](force-constants.md)** 由原子受力拟合的二阶、三阶和四阶力常数。`force_constants`
- **[键刚度](bond-stiffness.md)** 每种键的刚度，由此可得元素任意排布时的声子。`bond_stiffness`
- **[有限温度下的声子](thermal-phonons.md)** 由分子动力学中原子的运动得到。`thermal_phonons` · *MD*
- **[自洽声子](self-consistent-phonons.md)** 按量子统计计算给定温度下的声子，也适用于静止时不稳定的晶体。`self_consistent_phonons`
- **[自由能曲率](free-energy-curvature.md)** 判断晶体在给定温度下是否稳定，找出二级相变发生的温度。`SelfConsistentPhonons.curvature`
- **[声子的线形](phonon-line-shapes.md)** 由三声子散射计算每个模式的线宽、频移和谱函数。`line_shapes`

</div>

## 热导率与粘度 { #thermal-conductivity }

<div class="features" markdown>

- **[由声子计算](thermal-conductivity.md)** 由三声子散射计算，采用弛豫时间近似。`thermal_conductivity`
- **[质量、边界与完整求解](heat-transport.md)** 同位素、合金、晶粒、四声子散射和极性晶体，完整的 Boltzmann 方程，以及相干贡献。`thermal_conductivity`
- **[Green–Kubo](green-kubo.md)** 由晶体或液体中热流的涨落计算。`green_kubo` · *MD*
- **[HNEMD](hnemd.md)** 由晶体在小驱动场下的热流计算。`hnemd` · *MD*
- **[NEMD](nemd.md)** 由高温热浴与低温热浴之间流过的热量计算。`nemd` · *MD*
- **[液体的粘度](viscosity.md)** 由应力的涨落计算剪切粘度和体积粘度。`viscosity` · *MD*

</div>

`green_kubo` 和 `hnemd` 需要能给出每个原子应力的势函数，即 EAM、对势、NEP、Stillinger–Weber、Tersoff 和最多一个消息层的 MIRAP 模型。`green_kubo` 还可以使用 LAMMPS。

??? note "该用哪种热导率方法"

    | 函数 | 包含什么 | 代价 | 计算器 | 适用场合 |
    |---|---|---|---|---|
    | `thermal_conductivity` | 三个简谐声子之间的散射，采用弛豫时间近似或求解完整的 Boltzmann 方程 | 二阶和三阶力常数，不需要动力学 | 任意 | 低温和中等温度下的晶体，以及每个声子的贡献 |
    | `green_kubo` | 平衡态下各阶非谐性 | 用许多随机数种子长时间运行，因为积分收敛很慢 | 上面列出的势函数，以及 LAMMPS | 晶体和液体 |
    | `hnemd` | 各阶非谐性，驱动场小到响应为线性 | 每个方向运行一次，比 Green–Kubo 快 | 上面列出的势函数 | 晶体 |
    | `nemd` | 各阶非谐性，长度有限 | 两个热浴之间的长盒子。热导率随其长度增大 | 任意 | 纳米结构和界面，以及热导率对长度的依赖 |

    三种分子动力学方法都把原子当作经典粒子。低于德拜温度时，声子服从量子统计，只有 `thermal_conductivity` 包含这一点。

## 磁性 { #magnetism }

<div class="features" markdown>

- **[自旋波](spin-waves.md)** 铁磁体、反铁磁体、倾斜结构或螺旋的磁振子，以及中子散射的强度。`spin_waves`
- **[交换相互作用](../dft/exchange.md)** 在 DFT 部分：铁磁体的磁矩之间耦合有多强，以及它的居里温度。`exchange`
- **[所有磁性原子之间的交换作用](../dft/pair-exchange.md)** 在 DFT 部分：同样的计算，用于反铁磁体和晶胞中有几个磁性原子的其他磁体。`pair_exchange`
- **[自旋蒙特卡洛](../simulation/spin-monte-carlo.md)** 在模拟部分：某一温度下的平均磁矩和各向异性。`spin_monte_carlo`

</div>

## 热力学 { #thermodynamics }

<div class="features" markdown>

- **[准谐近似](quasi-harmonic.md)** 热膨胀、体积模量、热容和 Gibbs 能。`quasi_harmonic`
- **[自由能](free-energy.md)** 由经典原子构成的固体或液体的自由能。`free_energy` · *MD*
- **[化学势差](chemical-potential.md)** 由已有的构型计算合金中两种元素的化学势之差。`chemical_potential_difference` · *MD*
- **[合金的相界](alloy-phase-boundaries.md)** 一个相的自由能随成分的变化，以及两相平衡时的成分随温度的变化。`alloy_free_energy`、`follow_phase_boundary` · *MD*
- **[插入法求化学势](insertion.md)** 溶解在固体或液体中的原子的化学势，以及它们所来自的气体的化学势，用来求溶解度。`insertion_chemical_potential`、`gas_chemical_potential` · *MD*
- **[熔点](melting-point.md)** 由同时含有晶体及其液体的盒子得到。`melting_point` · *MD*
- **[冲击的 Hugoniot 曲线](shock-hugoniot.md)** 由已经完成的定容分子动力学运行得到。`shock_hugoniot`
- **[二元相图](phase-diagram.md)** 由几种成分下的自由能得到。`binary_phase_diagram`
- **[压强–温度相图](pressure-temperature.md)** 单一元素的相图，由各相的自由能得到。`pressure_temperature_diagram`
- **[0 K 下的相稳定性](phase-stability.md)** 任意多种元素的化合物里哪些稳定，在什么化学势下稳定。
  `phase_stability`

</div>

计算相图时，先计算所需温度和压强下的自由能，再把它们传给相图函数。熔点的计算不需要自由能，因此可以用来检验自由能。

## 输出结果 { #what-comes-out }

这些函数在六个模块中：`mdapy.properties.defects`、`.elastic`、`.phonons`、`.transport`、`.magnetism` 和 `.thermodynamics`。每个函数返回一个结果对象，其中有 NumPy 数组和 polars 表格，可以[绘图](../analysis/visualization/plots.md)或[拟合](../analysis/fitting/curve-fitting.md)。

下面的示例把几项性质放在一起计算：[弹性各向异性](../examples/elastic-anisotropy.md)、[缺陷能量](../examples/defect-energies.md)和[从 DFT 得到势函数](../examples/dft-potential.md)。

<!-- translated from be2d6988cd43 -->
