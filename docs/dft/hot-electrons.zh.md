# 热电子 { #hot-electrons }

<p class="runs-on" markdown>**运行于** NVIDIA GPU，或配合 ROCm 的 AMD GPU · [验证方法](verification.md#hot-electrons)</p>

飞秒激光脉冲或快离子会把金属的电子加热到数万开尔文，而原子仍是冷的。`DFT(electron_temperature=T)` 计算电子处于自身温度时的晶体，`hot_electrons` 则由这类自洽场得到[双温模型](../simulation/two-temperature.md)所需的量：电子热容及电子与原子的耦合系数（作为电子温度的数值表），同时给出电子的自由能、熵、化学势和压强：

<!-- skip-test -->
```python
import numpy as np

from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import hot_electrons
from mdapy.properties.phonons import primitive_cell
from mdapy.simulation.controls import TwoTemperature
from mdapy.visualization import plot

aluminium = primitive_cell(build_crystal("fcc", 4.04, elements="Al"))
dft = DFT(500.0, kpoints=(12, 12, 12))  # 基态
temperatures = np.array([1000.0, 2000.0, 5000.0, 10000.0, 20000.0, 50000.0])
hot = hot_electrons(
    aluminium, dft, temperatures, coupling_moment=185.9, mesh=24
)  # meV²

hot.heat_capacity / units.BOLTZMANN  # 每原子：1000 K 时 0.10，50 000 K 时 3.56
hot.electronic_pressure  # GPa：10 000 K 时 3.2，50 000 K 时 63
hot.coupling  # W/(m³ K)：1000 K 时 2.9e17，20 000 K 时 3.2e17
hot.consistency  # 不超过 1e-4：自洽场已收敛，能带数足够

# 双温模型所用的表
electrons = TwoTemperature(
    (1, 1, 40), hot.table("heat_capacity"), 237.0, hot.table("coupling")
)

fixed = hot.fixed_dos  # 用基态态密度得到的同样结果
with plot.style():
    fig, (left, right) = plot.figure("double", 60, ncols=2)
    kilo = temperatures / 1e3
    left.plot(kilo, hot.heat_capacity / units.BOLTZMANN, "o-", label="self-consistent")
    left.plot(kilo, fixed.heat_capacity / units.BOLTZMANN, "s--",
              label="fixed density of states")  # fmt: skip
    left.set_xlabel("electron temperature ($10^3$ K)")
    left.set_ylabel("heat capacity ($k_B$ per atom)")
    left.legend()
    right.plot(kilo, hot.coupling / 1e17, "o-")
    right.plot(kilo, fixed.coupling / 1e17, "s--")
    right.set_ylim(0.0, 4.0)
    right.set_xlabel("electron temperature ($10^3$ K)")
    right.set_ylabel("coupling ($10^{17}$ W m$^{-3}$ K$^{-1}$)")
    plot.save(fig, "images/hot-electrons-aluminium", formats=("png",))
```

![铝电子的热容和耦合系数](images/hot-electrons-aluminium.png)

*铝电子的热容以及它们与原子的耦合系数随电子温度的变化，PBE：分别由每个温度下的自洽场和基态的态密度得到。*

## 带热电子的计算器 { #the-calculator-with-hot-electrons }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `electron_temperature` | float64 | `None` | K | 电子温度，为正，最高 348 136 K（30 eV）；`None` 表示用 `smearing` 和 `sigma` 的展宽 |

给出 `electron_temperature` 后，占据数就是该温度下的 Fermi-Dirac 分布，即 `smearing="fermi-dirac"`、`sigma` 取 k<sub>B</sub>T，此时不给 `smearing` 和 `sigma`。`compute` 给出的能量是该温度下电子的自由能 E − TS（[Mermin 1965](../reference/references.md#mermin1965)），力和维里是它的导数（[Weinert 与 Davenport 1992](../reference/references.md#weinert1992)）：在[分子动力学](../simulation/index.md)或弛豫中按这些力运动的原子，守恒的是自由能与动能之和，而不是能量之和（[Wentzcovitch 等 1992](../reference/references.md#wentzcovitch1992)），因为保持在某一温度的电子与维持其温度的环境交换热量。结果还以 `entropy_term` 给出 −TS，`thermo` 给出[内能](warm-dense-matter.md#free-energy-and-internal-energy)。计算器在某个 `sigma` 下能计算的一切，在 `electron_temperature` 下同样能计算。

热电子占据到远高于费米能级的能带。不给 `bands` 时，计算器取的能带数要使最高能带的占据不超过满带的 1e-5，起点是按自由电子估算的晶胞内能量低于占据数降到该值处的态数；若自洽场显示最高能带的占据更多，就增加能带并重新开始，最多六次，每次在日志中写一行。从 10 eV（116 045 K）到 20 eV，1e-5 逐渐放宽到 1e-4，并保持此值；对 PAW 数据集仍保持 1e-5。同一批原子的后续计算直接采用上一次的能带数。`last` 包含：

| 键 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `bands` | int32 | | 本次计算每个 k 点和自旋的能带数 |
| `entropy` | float64 | eV | 电子的 −TS，任意展宽下都有：自由能减去能量 |
| `xc_entropy` | float64 | eV | `entropy` 中来自交换关联的部分，使用[依赖温度的泛函](functionals.md#free-energies-for-hot-electrons)时非零；否则为零 |
| `top_occupation` | float64 | | 最高能带的最大占据数，不超过 1e-5，20 eV 起无 PAW 时为 1e-4，除非给了 `bands` |
| `free_gas` | dict | | [能带之上的电子](#electrons-above-the-bands)的贡献，已计入结果：以 eV 为单位的 `free_energy`、`energy` 和 `entropy`（−TS），以 GPa 为单位的 `pressure`，以及 `electrons`，即气体中的电子数；不计入时为 `None` |

铝在 1 eV 时每原子需要 7 条能带，2 eV 时 12 条，5 eV 时 26 条，自洽场的开销随之增大。高于 5 eV（58 023 K）时计算器会给出警告：赝势把芯电子冻结，而这样的温度开始激发它们：请检查芯中保留的能级是否[足够深](warm-dense-matter.md#pseudopotentials)。高于 30 eV 时报错。

LDA、PBE 和其他泛函在任何 `electron_temperature` 下都是冷电子的泛函。`functional="kdt16"`（GGA）和 `"lda_gdsmfb"`（LDA）是电子温度下的[交换关联自由能](functionals.md#free-energies-for-hot-electrons)。

### 能带之上的电子 { #electrons-above-the-bands }

从 34 814 K（3 eV）起，本应占据最高能带之上的电子，按同一体积中自由电子气的形式加到能量、熵和压强上：即全部态的气体减去只占最低若干态（数目等于能带数）的气体。气体的电子数按如下条件确定：这样截断后的气体恰好具有自洽场的化学势（从自由态的底部算起）。束缚在原子上的电子不在其中，因此它不等于自洽场的电子数；密度和力仍是能带的。

加上自由气体后，缺失能带仍遗留的误差以占据数降到 1e-7 的能带结果为基准衡量：下表是 3.515 和 8.5 g/cm³ 的碳、2.7 和 5.4 g/cm³ 的铝以及 8.96 g/cm³ 的铜，含四个或八个偏离格点原子的晶胞、仅取 Γ 点的最大值：

| k<sub>B</sub>T (eV) | 能量（meV/原子） | 压强 | 不加自由气体 |
|---|---|---|---|
| 3 | 0.2 | 0.002 % | 0.5, 0.006 % |
| 5 | 1.3 | 0.010 % | 1.8, 0.012 % |
| 10 | 2.4 | 0.004 % | 8.6, 0.026 % |
| 20 | 15 | 0.016 % | 158, 0.21 % |
| 25 | 30 | 0.024 % | 203, 0.22 % |
| 30 | 27 | 0.019 % | 308, 0.20 % |

以上是模守恒赝势的结果；超软赝势的铝剩下的量相当。对某个碳的 PAW 数据集，20 eV 时最多会剩 59 meV/原子和 0.07 %：它的高能带不是自由电子的。因此 PAW 数据集取更多能带，使剩余最多 3 meV/原子和 0.005 %。

力是仅由能带给出的自由能的导数。在 20 eV 下对整个自由能做差分，得到的力与之相差在 0.002 eV/Å 以内（力最大达 64 eV/Å），压强相差在 0.014 % 以内；8.5 g/cm³ 的 32 个碳原子做 25 fs 动力学时，自由气体部分变化了 0.06 meV/原子，而 0.1 fs 的时间步长使守恒能量变化了 2.5。

对 `functional="hse"` 或 `"r2scan"`、`hubbard`、`charge`、`excitation`、`constrain_moments`、`dipole_correction`、自旋螺旋、自旋轨道耦合或非共线磁矩，该修正尚未经过检验。这时计算器给出警告、不加修正，并在任何温度下取能带直到 1e-5。

## 热容、压强与耦合系数 { #heat-capacity-pressure-and-coupling }

```text
hot_electrons(system, dft, temperatures, *, method="self-consistent",
              coupling_moment=None, mesh=None)
```

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 晶体，原子位置固定 |
| `dft` | `DFT` | | | 基态计算器，不带 `electron_temperature` |
| `temperatures` | (T,) float64 | | K | 电子温度，为正；`"self-consistent"` 时从 1000 K 到 113 769 K |
| `method` | str | `"self-consistent"` | | `"self-consistent"`：每个温度做一次自洽场；`"fixed-dos"`：所有温度都用基态的态密度 |
| `coupling_moment` | float64 | `None` | meV² | 电声谱函数的 λ⟨ω²⟩ 乘以 ħ²：给出后计算耦合系数 |
| `mesh` | int32 或 (3,) int32 | `None` | | 态密度沿各倒格矢方向的波矢数，与 [`thermal`](bands.md#electrons-at-a-temperature) 中一样 |

`"self-consistent"` 在每个温度下计算电子处于该温度的晶体的自洽场，并在比它高和低 2 % 的温度再各算一次，两者能量之差给出热容。能带、密度和势都随温度变化：例如镍的磁矩下降，到 12 000 K 时消失。`"fixed-dos"` 在每个温度都用基态的态密度，[`thermal`](bands.md#electrons-at-a-temperature) 也是如此，[Lin 等 (2008b)](../reference/references.md#lin2008b) 的数值表也是这样做出的：只需一个自洽场、任意多个温度，也是低于 1000 K 时的唯一办法，因为那里占据数在一个自洽场网格已分辨不出的能量宽度内下降。自洽结果以 `fixed_dos` 附带另一种结果，几乎不增加开销，两者一致之处说明基态的能带已经够用。

结果 `HotElectrons` 在每个温度下按每原子给出：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `method` | str | | `"self-consistent"` 或 `"fixed-dos"` |
| `temperatures` | (T,) float64 | K | 与给定值相同 |
| `free_energy`, `energy` | (T,) float64 | eV | 相对基态能量 |
| `entropy` | (T,) float64 | eV/K | |
| `heat_capacity` | (T,) float64 | eV/K | 定容 |
| `chemical_potential` | (T,) float64 | eV | 相对基态费米能级 |
| `volume` | float64 | Å³ | 每原子 |
| `pressure` | (T,) float64 | GPa | 电子处于各温度时晶胞的压强；`"fixed-dos"` 时为 `None` |
| `electronic_pressure` | (T,) float64 | GPa | `pressure` 减去基态压强；`"fixed-dos"` 时为 `None` |
| `coupling` | (T,) float64 | W/(m³ K) | 电声耦合系数；没有 `coupling_moment` 时为 `None` |
| `consistency` | (T,) float64 | | 由能量得到的热容与由熵得到的热容的相对差；`"fixed-dos"` 时为 `None` |
| `magnetization` | (T,) float64 | Bohr 磁子 | 晶胞的磁化强度，有自旋时；否则 `None` |
| `bands` | (T,) int32 | | 各自洽场的能带数；`"fixed-dos"` 时为 `None` |
| `fixed_dos` | `HotElectrons` | | `"self-consistent"` 时，用基态态密度得到的同样结果 |

`table(name)` 以温度与数值对的形式给出 `"heat_capacity"`（单位体积，J/(m³ K)）或 `"coupling"`（W/(m³ K)），供 [`TwoTemperature`](../simulation/two-temperature.md) 使用；它需要两个或更多温度。

`consistency` 对每个温度单独做检验。热容既是能量对温度的导数，也是熵对温度的导数乘以温度，只有自洽场收敛且能带足够时两者才相等：熵不像自由能那样，它对自洽场误差是一阶敏感的。小于 1e-3 的值说明自洽场已收敛；更大的值要求计算器取更小的 `tolerance`。

`chemical_potential` 从基态自洽场的费米能级算起，它带有该场的 k 点和展宽误差，铝在 8 与 12 的网格之间相差 0.17 eV；能量、热容和压强与它无关。

热电子的压强在几个电子伏时达几十 GPa，正是它使受短脉冲辐照的薄膜在原子升温之前就解体。`electronic_pressure` 是给定体积和原子位置下的值，在几千开尔文以下，它小于基态的 k 点和展宽所留下的压强差误差（例子中为 0.06 GPa）；某一电子温度下原子所受的力由计算器本身给出。

## 耦合系数 { #the-coupling }

耦合系数 G 是单位体积内、电子与原子温度每相差一开尔文时电子传给原子的功率。`hot_electrons` 按 [Lin 等 (2008b)](../reference/references.md#lin2008b) 的做法计算它，用到态密度 g、电子温度和化学势下的占据数 f，以及费米能级 ε<sub>F</sub>：

$$
G(T_e) = \frac{\pi \hbar k_B \, \lambda\langle\omega^2\rangle}{g(\varepsilon_F)}
\int g^2(\varepsilon) \left(-\frac{\partial f}{\partial \varepsilon}\right) d\varepsilon ,
$$

按晶胞单位体积计。低温时它就是 [Allen (1987)](../reference/references.md#allen1987) 的常数 π ħ k<sub>B</sub> λ⟨ω²⟩ g(ε<sub>F</sub>)，并随着电子到达能带中态数更多或更少的部分而变化（[Wang 等 1994](../reference/references.md#wang1994)）：铝中变化很小，铜和金在触及 d 带后增大数倍，镍和铂则减小。`"self-consistent"` 时态密度取各温度下自洽场的，ε<sub>F</sub> 取零温下能容纳其电子的能级。

`coupling_moment` 是 λ⟨ω²⟩，即电声谱函数的二阶矩，以能量平方表示。[`electron_phonon`](electron-phonon.md) 对它所支持的金属从第一性原理计算它；否则它来自电子弛豫的测量，或来自超导体的 λ 与声子均方频率。它整体缩放 G；Lin 等为铝发布的表对应于 185.9 meV²，每原子 16.6 Å³。该表达式对所有态（不论属于哪条能带）用同一个矩阵元，这是它在 s 电子与 d 电子耦合不同时的已知弱点：铜在 10 000 K 时给出的值高达正确值的 2.8 倍。[`electron_phonon`](electron-phonon.md) 的 `coupling` 带有每个能量处的矩阵元。

## 错误 { #errors }

| 错误 | 触发条件 |
|---|---|
| `InvalidParameter` | `electron_temperature` 不为正或高于 30 eV；同时给了 `smearing` 或 `sigma` |
| `InvalidParameter` | 依赖温度的泛函没有 `electron_temperature`，或用于 PAW 数据集、介电响应、微扰理论声子或电声耦合 |
| `InvalidParameter` | 该温度所需的能带数超过 `encut` 的平面波数 |
| `CalculationFailed` | 增加能带六次后最高能带的占据仍超过限值 |
| `InvalidParameter` | `hot_electrons`：`dft` 不是 `DFT`，或带 `electron_temperature` 或 `total_magnetization`（后者使两种自旋各有自己的费米能级）；未知的 `method`；温度不为正，或 `"self-consistent"` 时低于 1000 K；`coupling_moment` 不为正；`coupling_moment` 配合 `smearing="fixed"`，或费米能级处态密度为零 |
| `InvalidParameter` | `table`：未知名称、未计算的耦合系数、温度少于两个、数值不为正 |

`DFT` 在以下情况给出警告：高于 5 eV、给定的 `bands` 使最高能带的占据超过它自己会取的限值、能带之上的电子没有计入，以及能带高于 `encut` 的一半；`hot_electrons` 对 k<sub>B</sub>T 低于 0.2 eV 时只有一个 k 点的自洽场给出警告，因为其能级太少，不能当作态密度。

<!-- translated from 39d6a21a6654 -->
