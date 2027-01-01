# 合金的相界

<p class="runs-on" markdown>**运行于** CPU 和 [GPU](../simulation/gpu.md)，使用 [EAM](../simulation/potentials/eam.md)、[NEP](../simulation/potentials/nep.md) 或 [MIRAP](../simulation/potentials/mirap.md) 势函数</p>

某个温度下，铜里能溶解多少银？有两个函数用来计算二元合金中两个相之间的这种相界。它们都在恒定压强下运行[分子动力学](../simulation/running.md)，其间[原子可以改变元素](../simulation/semi-grand-monte-carlo.md#changes-in-molecular-dynamics)，因此结果包含原子的振动、原子尺寸的差别和短程有序。

1. `alloy_free_energy` 在一个温度下计算一个相的自由能随成分的变化。有了两个相的曲线，就能用 `crossing` 求出它们在哪里平衡。
2. `follow_phase_boundary` 从这个平衡出发，推进到其他温度。它不再需要自由能，每个温度只需两段模拟。

下面以铜和银为例。两者晶体结构相同，却几乎不互溶。计算从两种元素在 600 K 的[自由能](free-energy.md)开始：

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.thermodynamics import (
    alloy_free_energy,
    follow_phase_boundary,
    free_energy,
)
from mdapy.simulation import minimize

potential = EAM.zhou(["Cu", "Ag"])
pair = ("Cu", "Ag")


def crystal(element, a):
    atoms = build_crystal("fcc", a, elements=element, repeat=5)
    return minimize(atoms, potential, cell="full", max_stress=1e-4).system


copper, silver = crystal("Cu", 3.61), crystal("Ag", 4.09)
options = dict(timestep=0.002, equilibration=10.0, duration=50.0, changes_every=10)


def solution(crystal, temperature, fractions):
    start = free_energy(crystal, potential, temperature, timestep=0.002, repeats=2)
    return alloy_free_energy(
        crystal, potential, temperature, fractions,
        elements=pair, free_energy=start, **options,
    )  # fmt: skip


rich_in_copper = solution(copper, 600.0, [0.01, 0.02])
rich_in_silver = solution(silver, 600.0, [0.98, 0.95, 0.92, 0.88, 0.84])
start = rich_in_copper.crossing(rich_in_silver)
start.fractions, start.chemical_potential  # 银的原子分数为 0.5 % 和 90.2 %, 0.6207 eV

boundary = follow_phase_boundary(
    start, potential, np.arange(600.0, 851.0, 50.0), **options
)
boundary.fractions[-1], boundary.fraction_errors[-1]  # 8.7 % 和 64.7 %，误差都是 0.6 %
```

在 600 K，铜能溶解 0.5 % 的银，银能溶解约 10 % 的铜。到 850 K，两侧的成分已经接近得多。每个相 500 个原子，用 Apple M5 的两个线程，全部计算需要 12 分钟。作为检验，在 800 K 重新计算了自由能：由两条曲线求得的平衡成分是含银 4.4 ± 0.2 % 和 72.1 ± 0.6 %，沿相界推进得到的是 4.8 ± 0.2 % 和 71.5 ± 0.5 %。

以成分为横轴、温度为纵轴，就画出了相图：

<!-- skip-test -->
```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    ax.fill_betweenx(boundary.temperatures, *boundary.fractions.T, color="0.9", lw=0)
    for x, error in zip(boundary.fractions.T, boundary.fraction_errors.T):
        ax.errorbar(x, boundary.temperatures, xerr=error, marker="o", color="C0")
    ax.set(xlim=(0, 1), xlabel="Fraction of Ag", ylabel="Temperature (K)")
    plot.save(fig, "images/alloy-phase-boundaries", formats=("png",))
```

![600 到 850 K 铜银混溶隙的两条边界](images/alloy-phase-boundaries.png)

*铜银的混溶隙，使用 `EAM.zhou` 的 EAM 势函数，从 600 K 往高温推进得到。在灰色区域，合金分成一个富铜的晶体和一个富银的晶体。这里只比较这两个晶体，所以图中看不到合金的熔化。标准误差小于数据点。*

## 该用哪个函数 { #which-function-for-what }

| 想得到 | 函数 |
|---|---|
| 晶体或液体的自由能随温度的变化，其中原子的元素不变 | [`free_energy`](free-energy.md) |
| 一个相的自由能随成分的变化，其中元素的分布处于平衡 | `alloy_free_energy` |
| 合金中两相平衡时的成分随温度的变化 | `follow_phase_boundary`，返回 `AlloyPhaseBoundary` |
| 由已有的自由能得到合金的相图 | [`binary_phase_diagram`](phase-diagram.md) |
| *单一*元素的两个相之间的边界，以压强和温度为坐标，即 `PhaseBoundary` | [`pressure_temperature_diagram`](pressure-temperature.md) |

## 起点的晶体 { #the-crystal-to-start-from }

`alloy_free_energy` 从一个完美晶体出发，它的自由能由你提供。这个晶体可以是纯元素，也可以是有序化合物，例如两种元素各占一个亚晶格的 CuZn。用 `free_energy` 计算它的自由能，不要设置 `mixing`。

第一段模拟紧挨着这个晶体，所用的化学势只让少数原子改变元素。MDAPY 数出这些原子，并假定它们互不影响，由此修正自由能。这些原子足够稀少时，这样做是准确的。它们所占的比例就是 `unlike`。在一个可以精确求解的有序格点模型中，这类原子占 0.3 % 时，自由能的误差为 0.0004 $k_\mathrm{B} T$；占 1 % 时为 0.002 $k_\mathrm{B} T$，在 600 K 相当于 0.1 meV。有些晶体中，错位的原子大多成对出现，即两个近邻互换了位置。这时 MDAPY 把每一对算了两次，占 1 % 时误差可达 0.005 $k_\mathrm{B} T$。超过 1 % 时，函数拒绝这个晶体。

- **纯元素晶体**：MDAPY 自己选择化学势，使大约 0.4 % 的原子改变元素。
- **有序晶体**：这个比例由温度决定。总有一些原子占错亚晶格，温度越高越多。如果函数拒绝了这个晶体，就换一个更低的温度作为起点，再沿相界往高温推进。

晶体至少要有 100 个原子，建议用 500 个以上。这个相在起点成分上必须能够存在。如果一个相只在相图中部稳定，既不能以纯元素存在，也不能以有序化合物存在，这里就没有可用的起点。

## 成分的选择 { #choosing-the-fractions }

- 从晶体出发，朝另一个相的方向取，并越过预计的边界。如果曲线不够长，`crossing` 的报错会说明哪个相还要往前算，以及平衡大约在哪个化学势附近。
- 在相邻两个成分之间，化学势去掉理想混合项后按直线处理。固溶体中，间隔取 2 到 5 % 就够了。在有序晶体的成分处，化学势会跳变。理想部分已经包含这个跳变，但开始时间隔仍应取 1 到 2 %。
- 在混溶隙内部，足够大的盒子中一个相会分成两个相。因为成分被固定，模拟不会因此中断，但曲线只用到这个相开始失稳的地方。
- 含量较少的元素至少保留 10 个原子，否则函数会给出警告。原子这么少时，固定成分得到的化学势约有 2 meV 的偏差。

## 沿相界推进 { #following-a-boundary }

在每个温度，`follow_phase_boundary` 用同一个化学势分别模拟两个相，不限制成分。它由两相的焓和成分预测下一个温度的化学势。每做完一对模拟，它就用积分算出两相离平衡还有多远，再修正化学势和成分，所以预测不准也不会累积误差。`corrections` 给出修正的大小。温度间隔取 50 K 一般就够小。如果修正达到几个 meV，就把间隔取得更小。

- **方向。** 两相的成分越接近，起点的误差影响越大。往成分差别变大的温度推进，这个影响减小；往成分趋于相同的温度推进，这个影响增大。
- **成分很接近的两个相。** 化学势的误差等于自由能的误差除以两相成分之差。如果两相共存区很窄，例如只有 5 % 宽，就要延长模拟。
- **混溶隙顶部附近**，成分对化学势非常敏感，因此成分的误差变大。两个成分无法区分时，函数给出警告并结束。
- **第三个相。** 计算中只有这两个相。即使某处第三个相更稳定，得到的仍是这两个相之间的边界。在给定温度下，取平衡时的化学势 $\mu$，$g - \mu x$ 最低的相是稳定相。第三个相的这个值可以用 `alloy_free_energy` 计算。

要检验一条相界，可以在它的另一端再算一次 `crossing`。

## 晶体失稳 { #when-a-crystal-is-lost }

模拟中晶体可能熔化，也可能变成另一种结构，此后得到的就是另一个相的数据。MDAPY 把每个原子的平均位置与它在晶体中的位置比较。如果原子的位移超过最近邻距离的 8 %（方均根，已扣除晶体的整体移动），或者盒子的形状改变超过 5 %，就认为晶体已经失稳。测试中，保持稳定的晶体直到接近熔点，这两个数一直低于 4 % 和 1 %。

如果一开始就失稳，两个函数都抛出 `CalculationFailed`。如果发生在后面，它们舍去余下的点并给出警告。原子通过扩散换到别的位置时，晶体也会被判为失稳，尽管它仍是同一个相。这只在接近熔点时发生。

如果给 `follow_phase_boundary` 的是元组，它不知道完美晶体是什么样，这时就与第一段模拟的平均位置比较。

## 参数 { #parameters }

`alloy_free_energy(crystal, potential, temperature, fractions, *, elements, free_energy,
pressure=0.0, timestep=0.001, equilibration=10.0, duration=50.0, changes_every=50, stiffness=5.0,
barostat="aniso", seed=1, progress=None, cancel=None)`

`follow_phase_boundary(coexistence, potential, temperatures, *, elements=None, pressure=None,
timestep=0.001, equilibration=10.0, duration=50.0, changes_every=50, barostat="aniso", seed=1,
progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `crystal` | `System` | | | 完美晶体，已经弛豫，带 `element` 列，盒子在每个方向都是周期性的 |
| `potential` | `EAM`、`NEP` 或 `MIRAP` | | | 势函数。`MIRAP` 不能带消息层、磁矩或成分专家 |
| `temperature` | float64 | | K | 温度，正数 |
| `fractions` | 类数组 | | | 第二种元素的原子分数，从晶体往外排列，都在晶体成分的同一侧，第一个至少相差 0.01 |
| `elements` | 2 个 str | | | 两种元素。原子分数是第二种元素的，化学势是第二种减去第一种的。`follow_phase_boundary` 只在给元组时需要它 |
| `free_energy` | float64 或 `FreeEnergyResult` | | eV | 晶体在该温度和压强下每个原子的自由能。如果给的是 [`free_energy`](free-energy.md) 的结果，它的 `error` 会计入误差 |
| `coexistence` | `AlloyCoexistence` 或元组 | | | 第一个温度下的平衡，由 `crossing` 得到。也可以是一个元组，依次为第一个相的原子、第二个相的原子和以 eV 为单位的化学势，这个化学势被当作精确值 |
| `temperatures` | 类数组 | | K | 各个温度，递增或递减。第一个是平衡所在的温度 |
| `pressure` | float64 | 0.0 | GPa | 压强。`follow_phase_boundary` 取 `AlloyCoexistence` 中的压强 |
| `timestep` | float64 | 0.001 | ps | 时间步长 |
| `equilibration` | float64 | 10.0 | ps | 每段模拟中平衡阶段的时长。固定成分时，如果化学势的初始猜测较差，平衡阶段会重复，最多五次 |
| `duration` | float64 | 50.0 | ps | 每段模拟用来求平均的时长 |
| `changes_every` | int32 | 50 | | 相邻两轮元素改变之间的步数。每轮抽取的改变次数是原子数的五分之一 |
| `stiffness` | float64 | 5.0 | eV | [固定成分](../simulation/semi-grand-monte-carlo.md#holding-the-fraction)的强度 |
| `barostat` | str | `"aniso"` | | 盒子怎样改变，`"iso"`、`"aniso"` 或 `"tri"`，与 [`MolecularDynamics.run`](../simulation/running.md) 相同 |
| `seed` | int32 | 1 | | 随机数种子，正数 |
| `progress`、`cancel` | | `None` | | 详见[进度与取消](../structures/parallelism.md) |

## 结果 { #results }

`alloy_free_energy` 返回 `AlloyFreeEnergy`。P 是点数，第一个点紧挨着完美晶体。所有数组都是只读的。

| 属性或方法 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `elements`、`temperature`、`pressure` | | K、GPa | 与输入相同 |
| `fractions` | (P,) float64 | | 每个点的平均原子分数 |
| `chemical_potentials`、`chemical_potential_errors` | (P,) float64 | eV | 第二种元素的化学势减去第一种的，及其标准误差 |
| `free_energy`、`free_energy_errors` | (P,) float64 | eV | 每个原子的自由能，包含元素的混合，及其标准误差 |
| `enthalpy` | (P,) float64 | eV | 每个原子的焓 |
| `unlike` | float64 | | 第一个点上，元素与完美晶体中不同的原子所占的比例 |
| `exchange_energy` | float64 | eV | 在有序晶体中，让两种元素的各一个原子互换位置所需的自由能，不含它们位置的熵。纯元素时为 0 |
| `crystal` | `System` | | 完美晶体 |
| `systems` | `System` 的元组 | | 每段模拟结束时的原子 |
| `crossing(other)` | `AlloyCoexistence` | | 与另一个相的平衡。如果有多个，取化学势最低的一个 |

`AlloyCoexistence` 包含 `elements`、`temperature`、`pressure`，以 eV 为单位的化学势 `chemical_potential` 及其误差 `chemical_potential_error`，两个相的原子分数 `fractions` 及其误差 `fraction_errors`，以及两个相的 `systems` 和 `crystals`。

`follow_phase_boundary` 返回 `AlloyPhaseBoundary`。T 是实际到达的温度数。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `elements`、`pressure` | | GPa | 平衡所对应的元素和压强 |
| `temperatures` | (T,) float64 | K | 各个温度 |
| `chemical_potentials`、`chemical_potential_errors` | (T,) float64 | eV | 平衡时的化学势，及其标准误差 |
| `fractions`、`fraction_errors` | (T, 2) float64 | | 每个相的原子分数，及其标准误差 |
| `enthalpies` | (T, 2) float64 | eV | 每个相中每个原子的焓 |
| `corrections` | (T,) float64 | eV | 平衡时的化学势减去模拟所用的预测值 |
| `systems` | 2 个 `System` 的元组 | | 结束时每个相的原子 |

误差由每段模拟内的涨落得到，每段分成十块，并包含前面各步的误差。它们不能说明元素的分布是否已经达到平衡。要检查这一点，可以换一个 `seed`，并加长 `equilibration`，再算一遍。

## 错误 { #errors }

遇到下面的情况，两个函数都抛出 `InvalidParameter`：

- `elements` 不是两种不同的元素，或者原子中有第三种元素；
- 相不是 `System`，原子少于 100 个，或者不是每个方向都有周期性；
- 势函数不是 EAM、NEP，也不是没有消息层、磁矩和成分专家的 MIRAP；
- `equilibration` 或 `duration` 短于 200 步，`changes_every` 大于平衡阶段的步数，或者其他选项无效。

`alloy_free_energy` 在下面的情况也抛出它：

- `fractions` 没有按顺序排列，分布在晶体成分的两侧，或者第一个与晶体成分相差不到 0.01；
- `free_energy` 对应另一个压强，或者不包含这个温度；
- 在完美晶体旁，会有超过 1 % 的原子是另一种元素。

两个相的 `elements`、`temperature` 或 `pressure` 不同，或者算过的成分没有到达平衡时，`crossing` 抛出它。

`temperatures` 不是递增或递减，或者第一个温度、`elements`、`pressure` 与平衡的不一致时，`follow_phase_boundary` 抛出它。

`MissingProperty` 表示某个相没有 `element` 列。`CalculationFailed` 表示晶体一开始就失稳，或者在第一个温度两个相的成分相同。

如果有三种元素，平衡的两个相就不止一个成分不同，边界不再是一条线，而是一片区域。这两个函数不处理这种情况。

## 方法 { #the-method }

设 $g$ 为每个原子的自由能，$h$ 为每个原子的焓，$x$ 为第二种元素的原子分数，$\mu$ 为它的化学势减去第一种元素的化学势，$\beta = 1 / k_\mathrm{B} T$，并且

$$
f = \beta (g - \mu x), \qquad \mathrm{d}f = h \, \mathrm{d}\beta - x \, \mathrm{d}(\beta \mu).
$$

在相同的 $\beta$ 和 $\mu$ 下，两个相的 $f$ 相等时达到平衡。这就是两条自由能曲线的公切线。

**起点。** 完美晶体的自由能为 $g_0$，原子分数为 $x_0$。如果其中一小部分原子改变了元素，所占比例为 $c$，并且它们互不影响，那么

$$
f = \beta (g_0 - \mu x_0) - c ,
$$

这是低温展开的第一项，[van de Walle 和 Asta (2002)](../reference/references.md#vandewalle2002asta) 把这种展开用于格点模型。

**沿成分方向。** 成分依次固定在各个目标值，测量化学势 $\mu(x)$。其中理想部分精确积分，其余部分用梯形法积分：

$$
g(x) = g(x_1) + \int_{x_1}^{x} \mu(x') \, \mathrm{d}x' .
$$

从纯元素晶体出发时，理想部分是 $k_\mathrm{B} T \ln(x / (1 - x))$。在有序晶体中，比例为 $x_0$ 的位置属于第二种元素。这时理想部分取互不影响的原子分布在这两类位置上的化学势 $k_\mathrm{B} T \ln u$：

$$
x = x_0 \frac{u}{u + 1 / w} + (1 - x_0) \frac{u}{u + w}, \qquad w = e^{E / 2 k_\mathrm{B} T},
$$

其中 $E$ 就是 `exchange_energy`，由完美晶体中的[虚拟换元](chemical-potential.md)计算。

**沿温度方向。** 差值 $D = f_2 - f_1$ 的变化由两段模拟的焓差 $\Delta h = h_2 - h_1$ 和成分差 $\Delta x = x_2 - x_1$ 决定。在相界上 $D = 0$，由此得到 Clausius–Clapeyron 方程：

$$
\frac{\mathrm{d}(\beta \mu)}{\mathrm{d}\beta} = \frac{\Delta h}{\Delta x} .
$$

[Kofke (1993)](../reference/references.md#kofke1993) 一边模拟两个相，一边积分这类方程。MDAPY 由前两个温度外推斜率，对两个相各模拟一次，再按模拟实际所用的条件用梯形法累加 $D$。平衡位于 $\beta \mu + D / \Delta x$。每个相的成分移到那里时，变化率由它的涨落得到，$N$ 个原子时为 $\mathrm{d}x / \mathrm{d}(\beta \mu) = N \langle (x - \langle x \rangle)^2 \rangle$。

!!! quote "请引用"
    从完美晶体出发的方法，引用 [van de Walle 和 Asta (2002)](../reference/references.md#vandewalle2002asta)；沿相界推进的方法，引用 [Kofke (1993)](../reference/references.md#kofke1993)；固定成分的模拟，引用 [Sadigh 等 (2012)](../reference/references.md#sadigh2012)。

<!-- translated from 1e1f03b4b53a -->
