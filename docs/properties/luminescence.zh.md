# 缺陷发光

点缺陷发射或吸收光时，周围的原子移动到新的位置，一部分能量转移给声子。因此，光谱中有一条尖锐的零声子线，旁边还有一个宽的边带。有两个函数计算这样的光谱：

- `huang_rhys` 考虑晶胞的所有声子，给出跃迁与每个声子的耦合，以及发光带和吸收带。
- `configuration_coordinate` 用一个坐标描述原子的移动，只需要两个结构之间路径上的能量。

两者都接受任何程序或势函数给出的能量、结构、力和力常数。示例使用 MDAPY 的 [DFT](../dft/excited-states.md)。

示例中的缺陷是金刚石中带负电的氮-空位色心，使用 64 个格位的立方晶胞。在激发态中，一个自旋向下的电子被移到更高的能级，两个 e 轨道各占一半。`center`、`options` 和 `halves` 在[激发态](../dft/excited-states.md#the-nitrogen-vacancy-centre)中定义。两个结构都弛豫得比只计算能量时更严格。基态的力常数由同一晶胞中原子发生位移后的力得到：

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

在一块 V100 上需要三分钟。其余部分可以在任何计算机上由它写出的文件 [`ground.xyz`](luminescence/ground.xyz)、[`excited.xyz`](luminescence/excited.xyz) 和 [`ground.npz`](luminescence/ground.npz) 运行：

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

![氮-空位色心各声子的 Huang–Rhys 因子，以及发光带和吸收带](images/luminescence.png)

*左：跃迁与晶胞中各声子的耦合。每个竖条是一个模式的 Huang–Rhys 因子，曲线是它们的谱函数，每个模式用 6 meV 的高斯函数展宽。右：零声子线以下为发光，以上为吸收。零声子线处的峰被截断。*

这是使用 64 个格位和 PBE 的示例，它[不是实测的谱带](#the-size-of-the-cell)。

## 一维情形 { #in-one-dimension }

两个态沿两个结构之间直线路径的能量，构成位形坐标图。`configuration_displacement` 给出这条路径上的结构：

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

![位形坐标图，以及由所有声子和由一个坐标得到的谱带](images/luminescence-diagram.png)

*左：两个态沿路径的能量（点）和拟合的抛物线。右：由所有声子得到的发光带，以及由沿路径的单个振子得到的发光带。振子给出零声子线的一系列等间距重复峰。*

这里，一个振子代表所有使原子沿路径移动的声子。它的能量量子是这些声子能量量子的平均值，也可以由力常数计算，即 `coupling.effective_energy`，为 0.0784 eV。两种独立的计算相差不超过 0.3 %；使用 `degree=4` 的多项式时，相差不超过 0.2 %。

耦合很强，即 Huang–Rhys 因子不小于 10 时，重复峰合并在一起，谱带的宽度大致正确。像这里这样耦合较弱时，边带需要用所有声子计算。另一方面，位形坐标图包含两个态不同的曲率，而 `huang_rhys` 不包含。

## 需要给出什么 { #what-to-give }

**结构。** 两个结构的原子、原子顺序和盒子都相同。所有原子的共同平移或取不同的周期镜像都没有影响，因为会减去按质量加权的平均位移。请严格弛豫，到约 0.002 eV/Å，因为 ΔQ 累积所有原子的误差。

**力常数**是缺陷晶胞中基态的力常数，单位 eV/Å²。可以是 `phonons(ground, calculator, supercell=1)` 返回的 `Phonons`、`ForceConstants`，或数组。如果在 phonopy 中以缺陷晶胞为单胞、超胞为 1 × 1 × 1，可以这样读取：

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

力常数可以用较便宜的泛函计算。本页采用 [Alkauskas 等 (2014)](../reference/references.md#alkauskas2014) 的方法，他们就把 PBE 的力常数与 HSE06 的结构结合使用。

**用力代替激发态的结构。** 在简谐晶体中，同一结构下激发态的力减去基态的力，等于力常数乘以位移。因此，它们给出同样的因子：

```python
by_forces = huang_rhys(ground, constants, force_difference=excited["force_difference"])
by_forces.total  # 1.48
```

请在激发态的结构上计算这些力。在那里，只有基态把原子拉回去，因此两种结果的差别只来自基态的非谐性，这里为 2 %。在基态的结构上，拉动原子的是激发态，起作用的是激发态的力常数。激发态的力常数沿路径大 10 %，而因子随力常数的平方增大，因此结果会是 1.88。随着到缺陷的距离增大，力比位移衰减得更快。因此，也可以把这些力与更大晶胞的力常数结合使用。

**零声子线**取实测值，或两个弛豫后结构的能量差。后者是位形坐标图的 `zero_phonon_line`，这里为 1.750 eV。两个函数都不包含零点能，而两个态的零点能不同。

## 晶胞的尺寸 { #the-size-of-the-cell }

这里的声子是缺陷晶胞在 Γ 点的声子，因此每个周期镜像的振动方式都相同，并且缺少长波声学波。64 个格位时最慢的模式为 58 meV，216 个格位时为 44 meV。在这个模式与零声子线之间，计算的谱带是空的，而实测的谱带在那里上升。`smearing` 能填补各模式之间的空隙，但不能填补这一段。

Huang–Rhys 因子 S 也随晶胞增大，因为位移延伸到晶胞的边长以外：

| 氮-空位色心，发光 | ΔQ, amu<sup>1/2</sup> Å | S |
|---|---:|---:|
| 64 个格位，PBE，Γ，如上 | 0.414 | 1.50 |
| 216 个格位，PBE，Γ，用同样方法计算 | 0.576 | 2.46 |
| 64 个格位，HSE06，2 × 2 × 2 个 k 点（[Alkauskas 等 2014](../reference/references.md#alkauskas2014)） | | 3.02 |
| 216 个格位，HSE06（同上） | | 3.27 |
| 512 个格位，PBE 和 HSE06（同上） | 0.62, 0.71 | |
| 收敛值，最多 10648 个格位，PBE 和 HSE06（同上） | | 2.78, 3.67 |
| 实测（同上） | | 3.85 ± 0.05 |

64 个格位的因子较小还有一个原因：激发态只能在 Γ 点计算。在该论文中，从 512 个格位起，因子与收敛值相差不超过 1 %。谱函数的形状则需要数千个格位。

要把谱带与实测值比较，请使用大晶胞，并使用杂化泛函以得到正确的耦合强度。`huang_rhys` 接受任意原子数的力常数。可以把晶体的力常数与缺陷周围的力常数结合起来，但 MDAPY 没有完成这一步的函数。

## 参数 { #parameters }

| 函数 | 参数 |
|---|---|
| `configuration_displacement(ground, excited)` | 两个态弛豫后的结构 |
| `huang_rhys(ground, force_constants, *, excited=None, force_difference=None)` | `ground` 是弛豫后的基态结构，带有 `element` 或 `mass` 列。`force_constants` 是该晶胞中基态的力常数：`Phonons`、`ForceConstants`，或 (N, N, 3, 3) 或 (3N, 3N) 数组，单位 eV/Å²。请给出 `excited`（激发态结构）或 `force_difference`（激发态的力减去基态的力，(N, 3)，单位 eV/Å）中的一个 |
| `configuration_coordinate(coordinates, ground_energies, excited_energies, *, degree=2)` | `coordinates` 是路径上的位置，单位 amu<sup>1/2</sup> Å；两组能量是两个态在这些位置的能量，单位 eV。`degree` 是拟合多项式的次数，从 2 到 6。能量量子由极小值处的曲率得到 |

两种结果的 `luminescence` 和 `absorption` 方法有以下参数：

| 参数 | 默认值 | 含义 |
|---|---|---|
| `zero_phonon_line` | | 零声子线的能量，单位 eV。位形坐标图默认使用自己的值 |
| `temperature` | 0 | 跃迁前声子的温度，单位 K |
| `width` | 0.002 | 零声子线的半高全宽，单位 eV，线形为 Lorentz 函数。它也展宽边带 |
| `smearing` | 0.006 | 代替每个模式的高斯函数的标准差，单位 eV。对含 n 个声子的边带，宽度是它的 √n 倍。0 使各模式保持尖锐 |

## 结果 { #results }

| 属性 | 类型 | 含义 |
|---|---|---|
| **`DisplacementResult`** | | |
| `displacement` | (N, 3) float64 | 每个原子的位移，单位 Å，可以用 `with_columns` 加入体系 |
| `delta_r`、`delta_q` | float64 | 位移平方和的平方根，单位 Å；以及按质量加权的同一个量，单位 amu<sup>1/2</sup> Å |
| `along(fractions)` | `System` 的列表 | 路径上的结构，0 为基态结构，1 为激发态结构 |
| **`HuangRhysResult`** | | |
| `energies`、`partial`、`q` | (3N − 3,) float64 | 每个模式的能量量子，单位 eV；它的 Huang–Rhys 因子；以及沿它的位移，单位 amu<sup>1/2</sup> Å |
| `vectors` | (3N − 3, N, 3) float64 | 每个模式的极化矢量 |
| `total` | float64 | Huang–Rhys 因子，即 0 K 时平均产生的声子数 |
| `delta_q`、`relaxation_energy` | float64 | `q` 的长度，单位 amu<sup>1/2</sup> Å；以及声子平均带走的能量，单位 eV |
| `effective_energy` | float64 | 沿位移方向的单个振子的能量量子，单位 eV |
| `spectral_function(energies, *, smearing=0.006)` | (P,) float64 | 单位声子能量的 Huang–Rhys 因子，单位 1/eV |
| `debye_waller(temperature=0)` | float64 | 零声子线在谱函数中所占的比例，不含光子能量的因子 |
| `luminescence(...)`、`absorption(...)` | `LineshapeResult` | 谱带 |
| **`ConfigurationCoordinateResult`** | | |
| `ground_minimum`、`excited_minimum`、`delta_q` | float64 | 两个极小值的位置及其距离，单位 amu<sup>1/2</sup> Å |
| `ground_quantum`、`excited_quantum` | float64 | 每个态的能量量子，单位 eV |
| `zero_phonon_line`、`vertical_absorption`、`vertical_emission` | float64 | 两个极小值之间的能量，以及在基态极小值处和激发态极小值处两条曲线之间的能量，单位 eV |
| `huang_rhys_absorption`、`huang_rhys_emission` | float64 | 每种跃迁后的弛豫能除以末态的能量量子 |
| `residual` | float64 | 给出的能量与曲线的最大偏差，单位 eV |
| `coordinates`、`ground_energies`、`excited_energies`、`ground_curve`、`excited_curve` | float64 | 输入的数据，以及多项式的系数，常数项在最前 |
| `luminescence(...)`、`absorption(...)` | `LineshapeResult` | 谱带 |
| **`LineshapeResult`** | | |
| `energies`、`intensity` | (P,) float64 | 光子能量，单位 eV；以及谱带，单位 1/eV，积分为 1。谱带是单位时间、单位能量发射的光子数，或吸收截面 |
| `spectral` | (P,) float64 | 不含光子能量因子的谱带 |
| `debye_waller`、`zero_phonon_weight` | float64 | 零声子线在 `spectral` 中和在 `intensity` 中所占的比例 |
| `kind`、`zero_phonon_line`、`temperature` | | 计算时的设置 |

**与实验比较。** 许多探测器测量的是能量而不是光子数，这样的谱带多一个光子能量的因子。实测的零声子线权重是它在强度中所占的比例，因此请与 `zero_phonon_weight` 比较。对发光，它大于 e<sup>−S</sup>。

## 未包含的内容 { #what-it-leaves-out }

- **两个态不同的声子。** `huang_rhys` 对两个态都使用基态的声子。这适合发光，因为发光的末态是基态。吸收的末态是激发态。计算吸收时，请把激发态结构作为 `ground`，使用激发态的力常数，并把基态结构作为 `excited`。位形坐标图包含两个态各自的曲率，因此也能说明这有多大影响。
- **Jahn–Teller 效应。** 一个电子占据两个 e 轨道之一时，会使原子在几个极小值之间移动，因此没有单一的结构能代表这个态。每个轨道各放半个电子可以保持对称性，但不包含这种效应，本页和 [Alkauskas 等 (2014)](../reference/references.md#alkauskas2014) 都是如此。
- **跃迁偶极矩。** 忽略它对原子位置的依赖（Condon 近似）。它的大小没有计算，谱带是归一化的。
- **分子。** 分子可以转动，而转动不是振动，因此分子会被拒绝。

## 错误 { #errors }

以下情况 `huang_rhys` 和 `configuration_displacement` 抛出 `InvalidParameter`：

- 两个结构的盒子不同或原子不同，或某个原子没有质量；
- `excited` 和 `force_difference` 两个都给出，或都没有给出；
- 力常数的形状不对、不对称，或属于其他原子；
- 三个平移以外的某个模式为虚频或低于 0.1 meV，说明该结构不是极小值。

某条曲线在路径附近没有极小值，或 `degree` 不在 2 到 6 之间，或坐标数少于系数的个数时，`configuration_coordinate` 抛出该异常。某个参数超出范围，或 `width` 太小，使谱带需要超过约 140 万个点时，`luminescence` 和 `absorption` 抛出该异常。对位形坐标图的这两个方法，如果某个振子太软或两个态相距太远，需要超过 600 个能级，也抛出该异常。

## 定义 { #definition }

设 $\mathbf e_k$ 是基态声子的极化矢量，$\hbar\omega_k$ 是它们的能量量子，$\Delta\mathbf R$ 是从基态结构到激发态结构的位移。沿模式 $k$ 的位移及其 Huang–Rhys 因子为（[Huang 和 Rhys 1950](../reference/references.md#huang1950)；[Alkauskas 等 2014](../reference/references.md#alkauskas2014)）

$$
q_k = \sum_i \sqrt{m_i}\, \mathbf e_{ki} \cdot \Delta\mathbf R_i
= \frac{1}{\omega_k^2} \sum_i \frac{\mathbf e_{ki} \cdot
(\mathbf F^e_i - \mathbf F^g_i)}{\sqrt{m_i}},
\qquad S_k = \frac{\omega_k q_k^2}{2\hbar}, \qquad S = \sum_k S_k,
$$

其中 $m_i$ 是原子 $i$ 的质量。$q_k$ 的第二种形式使用激发态的力 $\mathbf F^e_i$ 和基态的力 $\mathbf F^g_i$。

谱函数 $A$ 给出声子带走能量 $\varepsilon$ 的概率。它是生成函数的 Fourier 变换（[Lax 1952](../reference/references.md#lax1952)；[Kubo 和 Toyozawa 1955](../reference/references.md#kubo1955)）：

$$
A(\varepsilon) = \frac{1}{2\pi\hbar} \int e^{i\varepsilon t/\hbar - w|t|/2\hbar}\,
\exp\Big\{\sum_k S_k \Big[ \big((n_k + 1)\, e^{-i\omega_k t} + n_k\, e^{i\omega_k t}\big)
e^{-\sigma^2 t^2/2\hbar^2} - 2n_k - 1 \Big]\Big\}\, dt,
$$

其中 $n_k$ 是该温度下的平均声子数，$w$ 是 `width`，$\sigma$ 是 `smearing`。光子能量为 $E$ 时，发光与 $E^3 A(E_\text{ZPL} - E)$ 成正比，吸收与 $E\, A(E - E_\text{ZPL})$ 成正比，其中 $E_\text{ZPL}$ 是零声子线的能量。

零声子线在 $A$ 中所占的比例为 $\exp[-\sum_k S_k (2n_k + 1)]$。不计 Lorentz 宽度时，$\varepsilon$ 的平均值在任何温度下都是 $\sum_k S_k \hbar\omega_k$，方差为 $\sum_k S_k [(\hbar\omega_k)^2 + \sigma^2] \coth(\hbar\omega_k / 2k_BT)$。

在一维情形中，两个态是能量量子分别为 $\hbar\Omega_i$（初态）和 $\hbar\Omega_f$（末态）的振子，极小值相距 $\Delta Q$。谱带是对初态振子的能级 $n$ 和末态振子的能级 $m$ 的求和：

$$
A(\varepsilon) = \sum_{mn} p_n\, |\langle m_f | n_i \rangle|^2\,
\delta\big(\varepsilon - m\hbar\Omega_f + n\hbar\Omega_i\big),
$$

其中 $p_n$ 是能级 $n$ 的占据概率。每条谱线都有上述的宽度。两个能量量子相等且温度为 0 K 时，权重为 $e^{-S} S^m / m!$，这就是只有一个模式时的第一个公式。见[验证方法](../dft/verification.md#luminescence-of-defects)。

!!! quote "请引用"

    由所有声子计算谱带请引用 [Alkauskas 等 (2014)](../reference/references.md#alkauskas2014)。[Alkauskas、McCluskey 和 Van de Walle (2016)](../reference/references.md#alkauskas2016) 解释了位形坐标图。

<!-- translated from 55be04f965bc -->
