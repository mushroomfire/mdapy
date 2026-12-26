# 热电子

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#hot-electrons)</p>

飞秒激光脉冲或快离子会把金属中的电子加热到几万开尔文，而这时原子还是冷的。`DFT(electron_temperature=T)` 计算电子有自己温度的晶体。

`hot_electrons` 在一系列温度下做这种计算，得到[双温模型](../simulation/two-temperature.md)需要的两个量：电子的热容，以及电子与原子的耦合，两者都整理成随电子温度变化的表格。它还返回电子的自由能、熵、化学势和压强：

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
hot.consistency  # 不超过 1e-4：自洽计算已收敛，能带数足够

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

![铝中电子的热容和耦合](images/hot-electrons-aluminium.png)

*用 PBE 计算的铝中电子的热容（左）以及电子与原子的耦合（右）随电子温度的变化。实线在每个温度下都做自洽计算，虚线由基态的态密度得到。*

## 用于热电子的计算器 { #the-calculator-with-hot-electrons }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `electron_temperature` | float64 | `None` | K | 电子温度，必须为正，最高 348 136 K（30 eV）；为 `None` 时，占据数由 `smearing` 和 `sigma` 决定 |

设置 `electron_temperature` 后，能带按这个温度下的费米-狄拉克分布占据。这相当于 `smearing="fermi-dirac"`、`sigma` 取 k<sub>B</sub>T，所以不要再设置 `smearing` 和 `sigma`。能使用展宽的计算也都能使用 `electron_temperature`，只有两个例外：从基态出发的 [`hot_electrons`](#heat-capacity-pressure-and-coupling)，以及[电子阻止](electronic-stopping.md)。

这时 `compute` 返回的能量是电子的自由能 E − TS（[Mermin 1965](../reference/references.md#mermin1965)），力和维里是它的导数（[Weinert 和 Davenport 1992](../reference/references.md#weinert1992)）。电子保持恒定温度时，会与周围环境交换热量。所以用这些力做[分子动力学](../simulation/index.md)时，守恒量是自由能加原子动能，而不是内能加原子动能（[Wentzcovitch 等 1992](../reference/references.md#wentzcovitch1992)）。结果中的 `entropy_term` 是 −TS，`thermo` 中有[内能](warm-dense-matter.md#free-energy-and-internal-energy)。

### 能带数 { #the-number-of-bands }

热电子会占据费米能级以上很高的能带。如果没有设置 `bands`，计算器会自动确定能带数，使最高能带的占据数不超过满带的 1e-5。它先由晶胞中自由电子的态数做估计。如果计算后发现最高能带的占据数仍超过 1e-5，就增加能带，从已经得到的密度接着计算；如果那次计算还没有收敛，就从头开始。能带最多增加五次，每次都在日志中写一行。下一次计算如果原子数和电子数相同，就直接使用上次找到的能带数。

从 10 eV（116 045 K）到 20 eV，这个上限从 1e-5 逐渐放宽到 1e-4，之后不再变化。使用 PAW 数据集时，上限在任何温度下都是 1e-5。

铝在 1 eV 时每个原子需要 7 条能带，2 eV 时 12 条，5 eV 时 26 条，计算量也随之增加。`last` 包含：

| 键 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `bands` | int32 | | 每个 k 点、每种自旋的能带数 |
| `entropy` | float64 | eV | 电子的 −TS，即自由能减去能量；使用任何展宽时都有 |
| `xc_entropy` | float64 | eV | 使用[依赖温度的泛函](functionals.md#free-energies-for-hot-electrons)时，`entropy` 中来自交换关联的部分；否则为零 |
| `top_occupation` | float64 | | 最高能带的最大占据数；没有设置 `bands` 时，低于上面所说的上限 |
| `free_gas` | dict | | [能带以上的电子](#electrons-above-the-bands)的贡献，已经计入结果：`free_energy`、`energy` 和 `entropy`（−TS）的单位是 eV，`pressure` 的单位是 GPa，`electrons` 是自由电子气的电子数；没有计入时为 `None` |

### 赝势和泛函的适用范围 { #limits-of-the-pseudopotentials-and-functionals }

赝势假定芯电子冻结，但温度非常高时，芯电子也会开始激发。因此，温度超过 5 eV（58 023 K）时，计算器会发出警告。这时要检查留在芯中的能级是否[足够深](warm-dense-matter.md#pseudopotentials)。超过 30 eV 时，计算器会抛出错误。

不论 `electron_temperature` 是多少，LDA、PBE 和大多数其他泛函描述的都是冷电子。例外是 `functional="kdt16"`（GGA）和 `"lda_gdsmfb"`（LDA），它们是电子温度下的[交换关联自由能](functionals.md#free-energies-for-hot-electrons)。

### 能带以上的电子 { #electrons-above-the-bands }

能带数有限，最高能带以上还有少量电子没有计算在内。从 3 eV（34 814 K）起，计算器用同样体积中的自由电子气估算这些电子对能量、熵和压强的贡献，并加到结果中。这部分贡献等于两种电子气之差：一种占据所有的态，另一种只占据最低的一些态，态的数目与能带数相同。

自由电子气不包括束缚在原子上的电子。它的电子数这样确定：只占据最低的那些态时，它的化学势与晶体相同，以自由态的底部为零点。密度和力仍然只由能带得到。

下表是加上这项修正后剩余的误差，最后一列是不加修正时的误差。参照计算的能带一直取到占据数为 1e-7。表中每个值都是以下几种情况中的最大误差：3.515 和 8.5 g/cm³ 的碳、2.7 和 5.4 g/cm³ 的铝、8.96 g/cm³ 的铜，晶胞有四个或八个原子，原子偏离平衡位置，只用 Γ 点和模守恒赝势：

| k<sub>B</sub>T (eV) | 能量（meV/原子） | 压强 | 不加自由电子气（meV/原子，压强） |
|---|---|---|---|
| 3 | 0.2 | 0.002% | 0.5，0.006% |
| 5 | 1.3 | 0.010% | 1.8，0.012% |
| 10 | 2.4 | 0.004% | 8.6，0.026% |
| 20 | 15 | 0.016% | 158，0.21% |
| 25 | 30 | 0.024% | 203，0.22% |
| 30 | 27 | 0.019% | 308，0.20% |

铝的超软赝势剩余的误差与此相当。PAW 数据集则不同，因为用 PAW 计算碳时，高能带与自由电子的能带不一样。如果上限取 1e-4，20 eV 时会剩下最多 59 meV/原子和 0.07% 的压强误差。所以使用 PAW 数据集时，上限保持 1e-5，能带更多，误差最多为 3 meV/原子和 0.005%。

力只是能带自由能的导数，不含自由电子气的部分。这一点影响很小：在 20 eV 时，由总自由能的差分得到的力最大为 64 eV/Å，与计算的力相差不超过 0.002 eV/Å，压强相差不超过 0.014%。我们对 8.5 g/cm³ 的 32 个碳原子做了 25 fs 的 MD，自由电子气的贡献只变化了 0.06 meV/原子，而 0.1 fs 的时间步长使守恒能量变化了 2.5 meV/原子。

以下设置还没有与这项修正一起测试过：`functional="hse"` 或 `"r2scan"`、`hubbard`、`charge`、`excitation`、`constrain_moments`、`dipole_correction`、自旋螺旋、自旋轨道耦合和非共线磁矩。使用这些设置时，计算器会发出警告，不加修正，并在任何温度下都保持 1e-5 的上限。

## 热容、压强与耦合 { #heat-capacity-pressure-and-coupling }

```text
hot_electrons(system, dft, temperatures, *, method="self-consistent",
              coupling_moment=None, mesh=None)
```

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 晶体，原子不移动 |
| `dft` | `DFT` | | | 用于基态的计算器，不设置 `electron_temperature` |
| `temperatures` | (T,) float64 | | K | 电子温度，必须为正；`"self-consistent"` 时从 1000 K 到 113 769 K |
| `method` | str | `"self-consistent"` | | `"self-consistent"`：每个温度都做自洽计算；`"fixed-dos"`：所有温度都用基态的态密度 |
| `coupling_moment` | float64 | `None` | meV² | 电声谱函数的 λ⟨ω²⟩ 乘以 ħ²；计算[耦合](#the-coupling)时必须设置，否则不计算耦合 |
| `mesh` | int32 或 (3,) int32 | `None` | | 计算态密度时沿每个倒格矢的波矢数，与 [`thermal`](bands.md#electrons-at-a-temperature) 相同 |

有两种方法：

- `"self-consistent"` 在每个温度下都做自洽计算，所以能带、密度和势都随温度变化。例如镍的磁矩随温度升高而减小，到 12 000 K 时已经消失。在每个温度的上下各 2% 处还要再做两次计算，由两次的能量之差得到热容。
- `"fixed-dos"` 在所有温度下都使用基态的态密度，与 [`thermal`](bands.md#electrons-at-a-temperature) 相同，[Lin 等 (2008b)](../reference/references.md#lin2008b) 的数据表也是这样计算的。不论有多少个温度，只需一次自洽计算。低于 1000 K 时只能用这种方法，因为占据数从一降到零的能量范围太窄，自洽计算的 k 点已经分辨不出来。

自洽方法的结果还附带另一种方法的结果 `fixed_dos`，几乎不增加开销。如果两者一致，说明用基态的能带就够了。

结果是一个 `HotElectrons`，能量、熵和热容都是每原子的值：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `method` | str | | `"self-consistent"` 或 `"fixed-dos"` |
| `temperatures` | (T,) float64 | K | 你设置的温度 |
| `free_energy`、`energy` | (T,) float64 | eV | 相对于基态能量 |
| `entropy` | (T,) float64 | eV/K | |
| `heat_capacity` | (T,) float64 | eV/K | 定容热容 |
| `chemical_potential` | (T,) float64 | eV | 相对于基态的费米能级 |
| `volume` | float64 | Å³ | 每原子体积 |
| `pressure` | (T,) float64 | GPa | 电子处于每个温度时晶胞的压强；`"fixed-dos"` 时为 `None` |
| `electronic_pressure` | (T,) float64 | GPa | `pressure` 减去基态的压强；`"fixed-dos"` 时为 `None` |
| `coupling` | (T,) float64 | W/(m³ K) | 电声耦合；没有设置 `coupling_moment` 时为 `None` |
| `consistency` | (T,) float64 | | 由能量得到的热容与由熵得到的热容的相对差；`"fixed-dos"` 时为 `None` |
| `magnetization` | (T,) float64 | Bohr 磁子 | 晶胞的磁矩；不考虑自旋或用 `"fixed-dos"` 时为 `None` |
| `bands` | (T,) int32 | | 每个温度的能带数；`"fixed-dos"` 时为 `None` |
| `fixed_dos` | `HotElectrons` | | 用 `"self-consistent"` 时，由基态态密度得到的同样这些量；否则为 `None` |

`table(name)` 返回一对数组，即温度和对应的值，可以直接传给 [`TwoTemperature`](../simulation/two-temperature.md)。名称可以是 `"heat_capacity"`（单位体积的热容，J/(m³ K)）或 `"coupling"`（W/(m³ K)）。表格至少需要两个温度。

**收敛性。** `consistency` 在每个温度下单独做检验。热容有两种算法：能量对温度的导数，以及温度乘以熵对温度的导数。只有计算已经收敛、能带足够多时，两者才一致，因为密度的误差对熵的影响是一阶的，对自由能的影响是二阶的。收敛的计算通常低于 1e-3。如果某个值更大，就减小计算器的 `tolerance`。

**化学势。** `chemical_potential` 以基态的费米能级为零点，所以带有这个能级由 k 点和展宽引起的误差。以铝为例，网格 8 和 12 的费米能级相差 0.17 eV。能量、热容和压强不受影响。

**压强。** 温度为几电子伏时，热电子的压强可达几十 GPa。短脉冲之后，原子还没有加热，薄膜就在这个压强的推动下膨胀。`electronic_pressure` 是体积和原子位置不变时的这部分压强。在几千开尔文以下，它小于基态压强中由 k 点和展宽引起的误差，在上面的例子中为 0.06 GPa。要计算原子受力，直接用 `DFT(electron_temperature=T)`。

## 耦合 { #the-coupling }

耦合 G 是电子与原子每相差一开尔文时，电子向原子传递的单位体积功率。`hot_electrons` 按 [Lin 等 (2008b)](../reference/references.md#lin2008b) 的方法计算 G，用到态密度 g、电子温度和化学势下的占据数 f，以及费米能级 ε<sub>F</sub>：

$$
G(T_e) = \frac{\pi \hbar k_B \, \lambda\langle\omega^2\rangle}{g(\varepsilon_F)}
\int g^2(\varepsilon) \left(-\frac{\partial f}{\partial \varepsilon}\right) d\varepsilon ,
$$

其中的量都按晶胞的单位体积计算。低温时，G 就是 [Allen (1987)](../reference/references.md#allen1987) 的常数 π ħ k<sub>B</sub> λ⟨ω²⟩ g(ε<sub>F</sub>)。温度升高后，电子会到达态密度更高或更低的能量范围，G 随之变化（[Wang 等 1994](../reference/references.md#wang1994)）：铝的变化很小；铜和金的 d 带被激发后，G 增大几倍；镍和铂的 G 减小。使用 `"self-consistent"` 时，g 是每个温度下计算的态密度，ε<sub>F</sub> 是电子在零温下填充这个态密度所达到的能级。

`coupling_moment` 是 λ⟨ω²⟩，即电声谱函数的二阶矩，以能量的平方表示。G 与它成正比。它有三种来源：

- 对 [`electron_phonon`](electron-phonon.md) 支持的金属，用它从第一性原理计算；
- 测量电子弛豫的快慢；
- 由超导体的 λ 和声子频率的均方值得到。

Lin 等发布的铝数据表相当于 185.9 meV²，每原子体积为 16.6 Å³。

这个公式对所有的态使用同一个矩阵元，不区分能带。如果金属的 s 电子和 d 电子耦合强度不同，这就是它已知的弱点，例如 10 000 K 的铜，结果是应有值的 2.8 倍。[`electron_phonon`](electron-phonon.md) 的 `coupling` 则使用每个能量处的矩阵元。

## 错误 { #errors }

| 错误 | 何时抛出 |
|---|---|
| `InvalidParameter` | `electron_temperature` 不是正数或超过 30 eV；或者同时设置了 `smearing` 或 `sigma` |
| `InvalidParameter` | 使用依赖温度的泛函但没有设置 `electron_temperature`；或者把这种泛函用于 PAW 数据集、介电响应、微扰理论的声子或电声耦合 |
| `InvalidParameter` | 这个温度需要的能带数超过 `encut` 的平面波数，应提高 `encut` |
| `CalculationFailed` | 能带增加五次后，最高能带的占据数仍超过上限 |
| `InvalidParameter` | `hot_electrons`：`dft` 不是 `DFT`，或者设置了 `electron_temperature` 或 `total_magnetization`（后者使两种自旋各有自己的费米能级）；`method` 未知；温度不是正数，或者用 `"self-consistent"` 时低于 1000 K 或高于 113 769 K；`coupling_moment` 不是正数；设置了 `coupling_moment`，但用的是 `smearing="fixed"`，或者费米能级处的态密度为零 |
| `InvalidParameter` | `table`：名称未知；没有计算耦合；不同的温度少于两个；有的值不是正数 |

`DFT` 在四种情况下发出警告：

- 温度超过 5 eV；
- 你设置的 `bands` 太少，最高能带的占据数超过计算器自己允许的上限；
- 没有计入[能带以上的电子](#electrons-above-the-bands)；
- 能带的能量超过 `encut` 的一半，应提高 `encut`。

如果自洽计算只有一个 k 点，且 k<sub>B</sub>T 低于 0.2 eV（2321 K），`hot_electrons` 会发出警告，因为能级太少，构不成态密度。

<!-- translated from 83e4c0aeeacd -->
