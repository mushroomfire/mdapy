# 缺陷发光

`huang_rhys` 给出点缺陷的一次光学跃迁产生的声子，并由此给出其发光和吸收谱带，含零声子线及其声子边带。`configuration_coordinate` 只用能量在一维中给出同样的内容。两者接受任何程序或势函数的能量、结构、力和力常数；示例中的数据来自 [DFT](../dft/excited-states.md)。

64 个位置的立方晶胞中金刚石的带负电氮-空位色心：处于基态，以及把一个自旋向下电子移到更高能级（两个 e 轨道各占一半）。`center`、`options` 和 `halves` 取自[激发态](../dft/excited-states.md#the-nitrogen-vacancy-centre)。两个结构都经过弛豫，收敛得比只求能量时更严，基态的力常数由同一晶胞中原子位移后受到的力得到：

<!-- skip-test -->
```python
import numpy as np

from mdapy.calculators import DFT
from mdapy.io import write
from mdapy.properties.phonons import phonons
from mdapy.simulation import minimize

# center: 63 个原子；options 和 halves: 两个态的参数
ground_state = DFT(800.0, **options)
excited_state = DFT(800.0, excitation=halves, **options)
ground = minimize(center, ground_state, max_force=0.002).system
excited = minimize(ground, excited_state, max_force=0.002).system

# 两个态在同一结构（激发态结构）上的力
here = excited_state.compute(excited).forces
difference = here - ground_state.compute(excited).forces
write("ground.xyz", ground)
write("excited.xyz", excited.with_columns(force_difference=difference))

modes = phonons(ground, ground_state, supercell=1)  # 78 个位移
np.savez("ground.npz", force_constants=modes.force_constants)
```

这在一块 V100 上需要三分钟。用这些文件 [`ground.xyz`](luminescence/ground.xyz)、[`excited.xyz`](luminescence/excited.xyz) 和 [`ground.npz`](luminescence/ground.npz)，在任何计算机上：

<!-- files: luminescence -->
```python
import numpy as np

from mdapy.io import read
from mdapy.properties.defects import huang_rhys
from mdapy.visualization import plot

ground, excited = read("ground.xyz"), read("excited.xyz")
constants = np.load("ground.npz")["force_constants"]  # (63, 63, 3, 3)，单位 eV/Å²

coupling = huang_rhys(ground, constants, excited=excited)
coupling.total  # 1.50，Huang-Rhys 因子
coupling.delta_q  # 0.414 amu^(1/2) Å
strongest = coupling.partial.argmax()
coupling.energies[strongest], coupling.partial[strongest]  # 0.058 eV 和 0.75
coupling.debye_waller()  # 0.223

emission = coupling.luminescence(1.945)  # 以实测零声子线为中心
absorption = coupling.absorption(1.945)
emission.zero_phonon_weight  # 0.269
warm = coupling.luminescence(1.945, temperature=300)

with plot.style():
    fig, axes = plot.figure("double", 60, ncols=2)
    plot.huang_rhys_factors(coupling, ax=axes[0])
    plot.lineshape(emission, ax=axes[1], label="luminescence")
    plot.lineshape(absorption, ax=axes[1], label="absorption")
    axes[1].set_ylabel("intensity (1/eV)")
    axes[1].set_ylim(0, 12)  # 零声子线超出该范围
    axes[1].legend()
    plot.save(fig, "images/luminescence", formats=("png",))
```

![氮-空位色心的 Huang–Rhys 因子和谱带](images/luminescence.png)

*左：跃迁与晶胞声子的耦合，每个模式一根柱，以及谱函数（每个模式是一个 6 meV 的 Gauss 函数）。右：零声子线以下的发光和以上的吸收，吸收在该线处的峰被截去。*

这个谱带是 64 个位置和 PBE 的结果，只是示例，[并非实测的谱带](#the-size-of-the-cell)。

## 一维情形 { #in-one-dimension }

两个态在两个结构之间直线路径上的能量给出位形坐标图。`configuration_displacement` 构造该路径：

```python
from mdapy.properties.defects import (
    configuration_coordinate,
    configuration_displacement,
)

move = configuration_displacement(ground, excited)
move.delta_r, move.delta_q  # 0.118 Å 和 0.414 amu^(1/2) Å
fractions = np.linspace(-0.5, 1.5, 9)
path = move.along(fractions)  # 九个结构，用于 ground_state 和 excited_state

# 它们的能量（eV），减去弛豫后基态的能量
lower = [0.0315, 0.0078, 0.0, 0.0079, 0.0315, 0.0708, 0.1256, 0.1960, 0.2818]
upper = [2.0631, 1.9674, 1.8892, 1.8284, 1.7850, 1.7590, 1.7504, 1.7592, 1.7853]
diagram = configuration_coordinate(fractions * move.delta_q, lower, upper)
diagram.ground_quantum, diagram.excited_quantum  # 0.0782 和 0.0824 eV
diagram.huang_rhys_emission, diagram.huang_rhys_absorption  # 1.60 和 1.69
diagram.zero_phonon_line, diagram.vertical_emission  # 1.750 和 1.625 eV
band = diagram.luminescence(1.945)

with plot.style():
    fig, axes = plot.figure("double", 60, ncols=2)
    plot.configuration_coordinate(diagram, ax=axes[0])
    plot.lineshape(emission, ax=axes[1], label="all phonons")
    plot.lineshape(band, ax=axes[1], label="one coordinate")
    axes[1].set_ylim(0, 12)
    axes[1].legend()
    plot.save(fig, "images/luminescence-diagram", formats=("png",))
```

![位形坐标图及其谱带](images/luminescence-diagram.png)

*左：沿路径的能量（数据点）和拟合的抛物线。右：全部声子的谱带和沿路径的单个振子的谱带，后者的声子复制峰按其量子依次排列。*

一个振子代表使原子沿该路径运动的所有声子。它的量子是这些声子的某种平均 `coupling.effective_energy`，为 0.0784 eV：力常数和沿路径的能量是两次独立的计算，两者相差在 0.3 % 以内，用 `degree=4` 的多项式时在 0.2 % 以内。对强耦合（因子为 10 或更大），声子复制峰彼此重叠，谱带宽度大致正确；对像这里这样的弱耦合，声子边带需要全部声子。该图考虑了两个态曲率的不同，而 `huang_rhys` 不考虑。

## 需要给出什么 { #what-to-give }

**结构。** 原子顺序和盒子相同。所有原子整体平移或取其他周期镜像不改变任何结果：使用的是扣除按质量加权平均值后的位移，它的 ΔQ 最小。弛豫要收得紧，约 0.002 eV/Å：ΔQ 累加了所有原子的误差。

**力常数**，为含缺陷晶胞中基态的力常数（eV/Å²）：可以是 `phonons(ground, calculator, supercell=1)` 得到的 `Phonons`、`ForceConstants` 或数组。来自 phonopy 时，以缺陷晶胞为单胞、超胞取 1 × 1 × 1：

<!-- skip-test -->
```python
from mdapy.properties.phonons import read_force_constants

ground = read("POSCAR_ground")
coupling = huang_rhys(
    ground,
    read_force_constants("FORCE_CONSTANTS", ground, 1),
    excited=read("POSCAR_excited"),
)
```

力常数用较便宜的泛函即可：本方法所依据的论文采用 PBE 的力常数配合 HSE06 的结构（[Alkauskas et al. 2014](../reference/references.md#alkauskas2014)）。

**用力代替激发态结构。** 在简谐晶体中，同一结构上激发态的力减去基态的力，等于力常数乘以位移，给出相同的因子：

```python
by_forces = huang_rhys(ground, constants, force_difference=excited["force_difference"])
by_forces.total  # 1.48
```

应在激发态结构上取这些力。在那里，是基态以它自身的力常数把原子拉回，两种结果只因基态的非谐性而不同，这里为 2 %。在基态结构上，则是激发态在拉，用的是激发态的力常数：它们沿路径硬 10 %，因子与其平方成正比，结果为 1.88。力随距离衰减比位移快，因此也可以把它们代入更大晶胞的力常数。

**零声子线。** 取实测值，或两个弛豫结构的能量差，即该图的 `zero_phonon_line`，这里为 1.750 eV。两个态的零点能不同，两个函数都没有计入。

## 晶胞的尺寸 { #the-size-of-the-cell }

声子是含缺陷晶胞在 Γ 点的声子，在每个周期镜像中都相同。缺少长声学波：含该色心的 64 个位置金刚石最慢的模式为 58 meV，216 个位置的为 44 meV，它与零声子线之间什么都没有，而实测谱带正是在那里上升。`smearing` 掩盖了模式之间的空隙，但填不上这一段。

因子也随晶胞增大，因为位移延伸的范围超过晶胞的边长：

| 氮-空位色心，发光 | ΔQ，amu<sup>1/2</sup> Å | S |
|---|---:|---:|
| 64 个位置，PBE，Γ，同上 | 0.414 | 1.50 |
| 216 个位置，PBE，Γ，同样方法计算 | 0.576 | 2.46 |
| 64 个位置，HSE06，2 × 2 × 2 个 k 点（[Alkauskas et al. 2014](../reference/references.md#alkauskas2014)） | | 3.02 |
| 216 个位置，HSE06（同上） | | 3.27 |
| 512 个位置，PBE 和 HSE06（同上） | 0.62、0.71 | |
| 收敛值，直至 10648 个位置，PBE 和 HSE06（同上） | | 2.78、3.67 |
| 实测（同上） | | 3.85 ± 0.05 |

激发态只在 Γ 点计算，这是最小晶胞偏低的又一原因。论文中，从 512 个位置起，因子与收敛值相差在 1 % 以内；谱函数的形状则需要数千个位置。

要得到能与实测比较的谱带，需要大晶胞；要得到正确的耦合强度，需要杂化泛函。`huang_rhys` 接受任意原子数的矩阵，例如由晶体的力常数和缺陷周围的力常数拼成的矩阵；MDAPY 不负责拼装。

## 参数 { #parameters }

| 函数 | 参数 |
|---|---|
| `configuration_displacement(ground, excited)` | 两个态的弛豫结构 |
| `huang_rhys(ground, force_constants, *, excited=None, force_difference=None)` | 弛豫后的基态结构，带 `element` 或 `mass`；其晶胞中基态的力常数，为 `Phonons`、`ForceConstants`，或 (N, N, 3, 3) 或 (3N, 3N) 的数组（eV/Å²）；以及两者之一：激发态结构，或激发态减基态的 (N, 3) 力（eV/Å） |
| `configuration_coordinate(coordinates, ground_energies, excited_energies, *, degree=2)` | 路径上的位置（amu<sup>1/2</sup> Å）、两个态在这些位置的能量（eV），以及拟合多项式的次数，2 到 6；量子取极小值处曲率对应的值 |

两种结果的谱带方法 `luminescence` 和 `absorption`：

| 参数 | 默认值 | 含义 |
|---|---|---|
| `zero_phonon_line` | | 单位 eV；位形坐标图默认用自己的值 |
| `temperature` | 0 | 单位 K，跃迁前声子的温度 |
| `width` | 0.002 | 零声子线的半高全宽（eV），Lorentz 线型，它也展宽声子边带 |
| `smearing` | 0.006 | 代表每个模式的 Gauss 函数的标准差（eV）；n 个声子的为它的 √n 倍。取 0 时晶胞的模式保持尖锐 |

## 结果 { #results }

| 属性 | 类型 | 含义 |
|---|---|---|
| **`DisplacementResult`** | | |
| `displacement` | (N, 3) float64 | 各原子的位移（Å），可作为 `with_columns` 的一列 |
| `delta_r`, `delta_q` | float64 | 位移平方和的平方根（Å），以及计入质量的值（amu<sup>1/2</sup> Å） |
| `along(fractions)` | `System` 的列表 | 路径上的结构，0 为基态结构，1 为激发态结构 |
| **`HuangRhysResult`** | | |
| `energies`, `partial`, `q` | (3N − 3,) float64 | 各模式的量子（eV）、其 Huang–Rhys 因子，以及沿该模式的位移（amu<sup>1/2</sup> Å） |
| `vectors` | (3N − 3, N, 3) float64 | 各模式的极化矢量 |
| `total` | float64 | Huang–Rhys 因子，即 0 K 时的平均声子数 |
| `delta_q`, `relaxation_energy` | float64 | `q` 的长度，以及声子平均带走的能量（eV） |
| `effective_energy` | float64 | 沿该位移的振子的量子（eV） |
| `spectral_function(energies, *, smearing=0.006)` | (P,) float64 | 单位声子能量的因子（1/eV） |
| `debye_waller(temperature=0)` | float64 | 零声子线所占比例（不含光子能量因子） |
| `luminescence(...)`, `absorption(...)` | `LineshapeResult` | 谱带 |
| **`ConfigurationCoordinateResult`** | | |
| `ground_minimum`, `excited_minimum`, `delta_q` | float64 | 两个极小值及其间距（amu<sup>1/2</sup> Å） |
| `ground_quantum`, `excited_quantum` | float64 | 各态的量子（eV） |
| `zero_phonon_line`, `vertical_absorption`, `vertical_emission` | float64 | 单位 eV，由曲线得到 |
| `huang_rhys_absorption`, `huang_rhys_emission` | float64 | 各跃迁之后的弛豫能除以该跃迁终态的量子 |
| `residual` | float64 | 曲线的最大拟合偏差（eV） |
| `coordinates`, `ground_energies`, `excited_energies`, `ground_curve`, `excited_curve` | float64 | 所给数据，以及多项式系数（从常数项起） |
| `luminescence(...)`, `absorption(...)` | `LineshapeResult` | 谱带 |
| **`LineshapeResult`** | | |
| `energies`, `intensity` | (P,) float64 | 光子能量（eV），以及单位时间、单位能量发射的光子数或吸收截面（1/eV，积分为 1） |
| `spectral` | (P,) float64 | 同一量，但不含光子能量因子 |
| `debye_waller`, `zero_phonon_weight` | float64 | 零声子线在 `spectral` 和 `intensity` 中所占比例 |
| `kind`, `zero_phonon_line`, `temperature` | | 所请求的内容 |

许多探测器测量的是能量而非光子数，这样测得的谱带多一个光子能量因子。实测的零声子线权重是强度中的权重 `zero_phonon_weight`，在发光中它大于 e<sup>−S</sup>；比较时应让两者是同一种量。

## 未包含的内容 { #what-it-leaves-out }

- **两个态声子不同。** `huang_rhys` 两者都用基态的声子。这适合发光，因为发光终止于这些声子态；吸收终止于激发态的声子态。对吸收，应把弛豫后的激发态结构作为 `ground`，给出激发态的力常数，并把基态结构作为 `excited`；或与位形坐标图比较，它包含两个曲率。
- **Jahn-Teller 效应。** 占据两个 e 轨道之一的电子使原子在几个极小值之间运动，没有哪一个结构是该态的结构。两个轨道各占一半保持了对称性，并略去了该效应，本例和 [Alkauskas et al. (2014)](../reference/references.md#alkauskas2014) 中都是如此。
- **跃迁偶极矩对原子位置的依赖**（Condon 近似）及其大小：谱带是归一化的。
- **分子**，它既振动又转动：其转动不是振动，因而会被拒绝。

## 错误 { #errors }

在下列情况抛出 `InvalidParameter`：结构的盒子或原子不同；原子没有质量；`excited` 和 `force_difference` 同时给出或都未给出；力常数形状不对或不对称；以及力常数除三个平移外还有虚频或低于 0.1 meV 的模式：此时该结构不是它们的极小值。当曲线在路径附近没有极小值时，`configuration_coordinate` 抛出该异常。谱带方法在下列情况抛出该异常：零声子线、`width`、`smearing` 或 `temperature` 超出范围；`width` 过小以致谱带需要超过数百万个点；以及对位形坐标图，振子过软或位移过大以致其超过 600 个能级起作用。

## 定义 { #definition }

设 $\mathbf e_k$ 为基态的极化矢量，$\hbar\omega_k$ 为其量子，$\Delta\mathbf R$ 为从基态结构到激发态结构的位移，则

$$
q_k = \sum_i \sqrt{m_i}\, \mathbf e_{ki} \cdot \Delta\mathbf R_i
= \frac{1}{\omega_k^2} \sum_i \frac{\mathbf e_{ki} \cdot
(\mathbf F^e_i - \mathbf F^g_i)}{\sqrt{m_i}},
\qquad S_k = \frac{\omega_k q_k^2}{2\hbar}, \qquad S = \sum_k S_k,
$$

其中第二种形式是用力表示的（[Huang and Rhys 1950](../reference/references.md#huang1950)；[Alkauskas et al. 2014](../reference/references.md#alkauskas2014)）。跃迁的谱函数以声子带走的能量 $\varepsilon$ 为自变量，是生成函数的 Fourier 变换（[Lax 1952](../reference/references.md#lax1952)；[Kubo and Toyozawa 1955](../reference/references.md#kubo1955)）：

$$
A(\varepsilon) = \frac{1}{2\pi\hbar} \int e^{i\varepsilon t/\hbar - w|t|/2\hbar}\,
\exp\Big\{\sum_k S_k \Big[ \big((n_k + 1)\, e^{-i\omega_k t} + n_k\, e^{i\omega_k t}\big)
e^{-\sigma^2 t^2/2\hbar^2} - 2n_k - 1 \Big]\Big\}\, dt,
$$

$n_k$ 为该温度下的平均声子数，$w$ 为 `width`，$\sigma$ 为 `smearing`。光子能量 $E$ 处的发光正比于 $E^3 A(E_\text{ZPL} - E)$，吸收正比于 $E\, A(E - E_\text{ZPL})$。零声子线在 $A$ 中占 $\exp[-\sum_k S_k (2n_k + 1)]$。任何温度下 $\varepsilon$ 的平均值为 $\sum_k S_k \hbar\omega_k$，方差为 $\sum_k S_k [(\hbar\omega_k)^2 + \sigma^2] \coth(\hbar\omega_k / 2k_BT)$。

在一维中，两个态是量子为 $\hbar\Omega_i$ 和 $\hbar\Omega_f$、相距 $\Delta Q$ 的两个振子，谱带是对它们能级的重叠积分平方求和，其中初态第 $n$ 能级的项按其占据数加权：

$$
A(\varepsilon) = \sum_{mn} p_n\, |\langle m_f | n_i \rangle|^2\,
\delta\big(\varepsilon - m\hbar\Omega_f + n\hbar\Omega_i\big),
$$

每条谱线带有上述宽度。当两个量子相等且为 0 K 时，它们是 $e^{-S} S^m / m!$，即第一个公式在单一模式时的结果。另见[验证方法](../dft/verification.md#luminescence-of-defects)。

!!! quote "请引用"

    由全部声子得到谱带引用 [Alkauskas et al. (2014)](../reference/references.md#alkauskas2014)；[Alkauskas, McCluskey and Van de Walle (2016)](../reference/references.md#alkauskas2016) 解释了位形坐标图。

<!-- translated from 729b4165ae24 -->
