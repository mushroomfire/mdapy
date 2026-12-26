# 准谐近似

晶体受热时膨胀多少，体积模量和热容怎样变化？`quasi_harmonic` 不用分子动力学就能回答这些问题。它在几个体积下计算[声子](phonons.md)，把振动自由能加到静态能量上。每个温度下，自由能最低的体积就是平衡体积。

这里 `potential` 是 Mishin 等人的铜 EAM 势函数。其他任何能给出能量和力的[计算器](../simulation/potentials/calculators.md)也可以使用：

<!-- skip-test -->
```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.properties.phonons import primitive_cell
from mdapy.properties.thermodynamics import quasi_harmonic
from mdapy.simulation import minimize

crystal = minimize(
    build_crystal("fcc", 3.615, elements="Cu"),
    potential,
    cell="full",
    max_stress=1e-4,
).system
result = quasi_harmonic(primitive_cell(crystal), potential, np.arange(0, 1001, 50))
result.volume  # 各温度下每原子 Å³
result.thermal_expansion / 3  # 线热膨胀系数，1/K
result.bulk_modulus  # GPa
result.heat_capacity  # C_P，每原子 eV/K
```

下面绘制铜的晶格参数（其立方晶胞有四个原子）和线热膨胀系数：

<!-- skip-test -->
```python
from mdapy.visualization import plot

t = result.temperatures
with plot.style():
    fig, (left, right) = plot.figure("double", ncols=2)
    left.plot(t, (4 * result.volume) ** (1 / 3), marker="o")
    left.set_xlabel("Temperature (K)")
    left.set_ylabel("Lattice parameter (Å)")
    right.plot(t, result.thermal_expansion / 3 * 1e6, marker="o")
    right.set_xlabel("Temperature (K)")
    right.set_ylabel(r"Linear thermal expansion ($10^{-6}$/K)")
    plot.save(fig, "images/quasi-harmonic", formats=("png",))
```

![铜的热膨胀](images/quasi-harmonic.png)

*左：铜的晶格参数。由于零点振动，0 K 时它已经略大于静态值 3.615 Å。右：线热膨胀系数。它从零开始上升，在德拜温度以上继续缓慢增大。*

**何时使用。** 准谐近似包含频率随体积的变化，但不包含其他非谐效应。它在远低于熔点的温度下很准确；在低温下比经典分子动力学更好，因为振动服从量子统计。接近熔点时，请使用分子动力学。

## 参数 { #parameters }

`quasi_harmonic(system, calculator, temperatures, *, volumes=None, pressures=None, pressure=0.0, supercell=None, mesh=20, displacement=0.01, max_force=1e-6, max_stress=1e-4, max_steps=5000, symmetry=None, electrons=False)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 晶体的晶胞，各方向都周期，或[二维薄片](sheets.md#quasi-harmonic-approximation)的晶胞，带有 `element` 或 `mass` 列。请先弛豫它；用原胞可以节省时间 |
| `calculator` | `Calculator` | | | 计算能量和力 |
| `temperatures` | (T,) float64 | | K | 温度，不能为负 |
| `volumes` | (V,) float64 | 0.97 到 1.09 的 9 个值 | | 在哪些体积下计算声子，以与 `system` 体积之比表示，至少五个 |
| `pressures` | (V,) float64 | | GPa | 代替 `volumes`：在这些压强下分别弛豫盒子和原子位置，至少五个，再在得到的体积下计算声子 |
| `pressure` | float64 | 0 | GPa | 要在哪个压强 $P$ 下计算性质 |
| `supercell` | int32、(3,) int32 或 (3, 3) int32 | | | 计算声子的超胞，与 [`phonons`](phonons.md#parameters) 相同。每个体积都用同样的超胞 |
| `mesh` | int32 或 (3,) int32 | 20 | | 计算振动自由能时，沿每个倒格矢的波矢数 |
| `displacement` | float64 | 0.01 | Å | 计算力常数时原子位移的大小 |
| `max_force` | float64 | 1e-6 | eV/Å | 每个体积下的弛豫在所有力都不超过它时停止 |
| `max_stress` | float64 | 1e-4 | GPa | 同时应力与目标值之差也不超过它 |
| `max_steps` | int32 | 5000 | | 每次弛豫的最大步数 |
| `symmetry` | bool 或 `None` | `None` | | 计算声子时是否利用晶体的对称性，与 [`phonons`](phonons.md#parameters) 相同。`None` 等同于 `True` |
| `electrons` | bool | `False` | | 是否计入越过费米能级激发的电子，见[下文](#electrons)。需要计算器 [`DFT`](../dft/dft.md) |

**体积。** 在每个体积下，盒子的形状和原子位置都弛豫，因此 hcp 等晶体在每个体积下都取最佳的 c/a。所有温度下的平衡体积都必须在这个范围内。对多数金属，默认范围直到熔点都足够宽。

**精度。** 体积模量来自对各体积的拟合曲线的曲率。使用默认的九个体积时，误差约为 1 %。

**用 DFT 计算。** 如果各体积使晶胞边长的变化不超过 5 %（默认设置就是如此），所有晶胞都使用 `system` 的 k 点网格，使能量可以相互比较。超过这个范围，或使用 `pressures` 时，每个晶胞使用由 `kspacing` 得到的网格。

## 结果 { #results }

`quasi_harmonic` 返回 `QuasiHarmonicResult`。所有值都按每个原子计，数组只读。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperatures` | (T,) float64 | K | 温度 |
| `pressure` | float64 | GPa | 压强 |
| `volume` | (T,) float64 | Å³ | 平衡体积 $V(T)$ |
| `gibbs_energy` | (T,) float64 | eV | Gibbs 能 $G(T, P)$ |
| `entropy` | (T,) float64 | eV/K | 熵 $S$ |
| `bulk_modulus` | (T,) float64 | GPa | 等温体积模量 $B_T$ |
| `thermal_expansion` | (T,) float64 | 1/K | 体热膨胀系数 $\alpha$。在立方晶体中，它的三分之一是线热膨胀系数 |
| `heat_capacity` | (T,) float64 | eV/K | 定压热容 $C_P$ |
| `volumes` | (V,) float64 | Å³ | 计算声子的各个体积 |
| `energies` | (V,) float64 | eV | 每个体积下的静态能量 |
| `free_energies` | (V, T) float64 | eV | 每个体积和温度下的振动自由能 |
| `cells` | `System` 的元组 | | 每个体积下弛豫后的晶胞，可用于计算[有限温度下的弹性常数](thermal-elastic.md) |
| `electronic_free_energies` | (V, T) float64 或 `None` | eV | 使用 `electrons` 时，每个体积和温度下被激发的电子的自由能 |

### 电子 { #electrons }

在金属中，加热还会使电子越过费米能级激发。这增加了熵和热容，也增加了热膨胀，因为电子的自由能依赖于体积。过渡金属的 d 带在费米能级处有许多态，因此这种效应在过渡金属中最大。使用 `electrons=True` 时，`quasi_harmonic` 由每个弛豫后晶胞的态密度计算[电子的热力学性质](../dft/bands.md#electrons-at-a-temperature)：

<!-- skip-test -->
```python
from mdapy.calculators import DFT

dft = DFT(500.0, kspacing=0.2, smearing="marzari-vanderbilt", sigma=0.1)
result = quasi_harmonic(primitive_cell(crystal), dft, np.arange(0, 1501, 100),
                        supercell=3, electrons=True)  # fmt: skip
result.electronic_free_energies  # 各体积和温度下每原子 eV
```

请使用 Marzari 和 Vanderbilt 的展宽，或 Methfessel 和 Paxton 的展宽。静态能量是 DFT 计算在其展宽下的自由能，用这两种展宽时接近 0 K 的能量。用 Fermi 和 Dirac 的展宽或高斯展宽时，它已经包含一部分电子自由能，这部分会被计算两次。

## 错误 { #errors }

以下情况 `quasi_harmonic` 抛出 `InvalidParameter`：

- 盒子既不是各方向都周期，也不是二维薄片的盒子；
- 某个温度为负；
- 同时给出 `volumes` 和 `pressures`，或给出的值少于五个；
- 对 `DFT` 以外的计算器使用 `electrons`；
- 弛豫在 `max_steps` 步内不收敛；
- 晶体在某个体积下有虚频；
- 某个温度下的平衡体积在给出的体积范围之外；
- 在各体积之间，有一对原子越过势函数的截断半径，使结果失真，见下文。

它还会抛出 [`phonons`](phonons.md#errors) 的错误。

### 越过截断半径 { #crossing-the-cutoff }

晶体膨胀时，一对原子的距离可能超出势函数的截断半径。如果势函数在那里不是平滑地趋于零，自由能就会跳变，对各体积的拟合也会失真。`quasi_harmonic` 在计算各体积的声子之前检查这一点。如果跳变太大，它抛出 `InvalidParameter`，错误信息说明这对原子在截断半径两侧的距离，以及跳变的大小。

这时可以采取以下两种做法之一：

- 选择 `volumes` 或 `pressures`，使它们都在这对原子越过截断半径的位置的同一侧；
- 使用在截断半径处平滑的势函数。

**怎样衡量跳变。** MDAPY 取这对原子最接近截断半径的晶胞，对它缩放，使这对原子刚好在截断半径以内和刚好在以外。分别从两侧把静态能量和最高温度下的振动自由能外推到截断半径，两侧之差就是跳变。把它与静态能量的二阶差分比较，差分的间隔为体积范围的八分之一，即默认九个体积的间隔。在同样的范围内增加体积没有帮助，因为跳变使拟合失真的程度不变。

限度为 2 %。低于它时，把各体积相对于该位置平移，结果的变化小于 1 %。高于它时，变化可能大得多：对下表中的势函数，热膨胀最多改变 35 %。表中的跳变对应默认的体积：

| 势函数 | 函数在截断半径处的行为 | 跳变与二阶差分之比 |
|---|---|---|
| Mishin 等人的 EAM（`Cu_mishin1.eam.alloy`） | 函数及其一阶和二阶导数都趋于零 | 0.2 % |
| `EAM.zhou` | 约为其最大值的 1e-6 | 1 % |
| NEP | 函数及其一阶导数趋于零 | 4 到 17 % |
| MIRAP，[CrCoNi](../examples/crconi.md#from-0-to-1000-k) 的模型 | 函数及其一阶导数趋于零 | 3 % |
| Foiles 等人的 EAM（`Cu_u3.eam`）、Mendelev 等人的 EAM（`Al_mm.eam.fs`） | 突然截断 | 8 到 33 % |

**使用 `EAM.zhou` 的铜。** fcc 金属的 Zhou 势函数在第五近邻壳层处截断，因此平衡体积附近的任何范围都会越过它。跳变随温度增大。此外，这种铜在体积比为 1.07 与 1.08 之间时变得不稳定，而默认范围包含这一区域。请给出从 0.97 到 1.07 的体积，这个范围大约到 500 K 都够用。从 1 开始的范围太窄，300 K 时跳变就已超过限度。温度更高时，请改用其他势函数。

## 定义 { #definition }

在每个温度 $T$ 下，对体积 $V$ 求下面函数的最小值：

$$
F(V, T) = E(V) + F_\mathrm{vib}(V, T) + F_\mathrm{el}(V, T) + PV,
$$

其中 $E$ 是静态能量，$F_\mathrm{vib}$ 是振动的简谐自由能，$P$ 是压强（`pressure`）。$F_\mathrm{el}$ 是电子的自由能，不使用 `electrons` 时为零。

各体积处的值用三阶 Birch–Murnaghan 形式拟合，即 $V^{-2/3}$ 的三次多项式。拟合曲线的最小值处就是平衡体积 $V(T)$，该处的值是 Gibbs 能 $G = F(V(T), T)$。由曲率得到体积模量 $B_T = V\,\partial^2F/\partial V^2$。

熵 $S = S_\mathrm{vib} + S_\mathrm{el}$ 以及振动和电子的定容热容 $C_V$ 用同样的方法拟合。由它们在 $V(T)$ 处的值得到体热膨胀系数 $\alpha$ 和定压热容 $C_P$：

$$
\alpha = \frac{1}{B_T}\left(\frac{\partial S}{\partial V}\right)_T, \qquad
C_P = C_V + T V B_T \alpha^2.
$$

<!-- translated from 9eef1eda0946 -->
