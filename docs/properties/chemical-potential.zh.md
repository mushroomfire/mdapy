# 化学势差

<p class="runs-on" markdown>**运行环境** CPU 和 [GPU](../simulation/gpu.md)，使用 [EAM](../simulation/potentials/eam.md)、[NEP](../simulation/potentials/nep.md) 或 [MIRAP](../simulation/potentials/mirap.md) 势函数</p>

要把一种合金放进[相图](phase-diagram.md)，需要知道它的自由能，而且要包含短程有序的影响。`chemical_potential_difference` 计算自由能怎样随成分变化，也就是在成分固定的合金中，一种元素的化学势减去另一种元素的化学势。从某个[自由能](free-energy.md)已知的成分开始，对这个斜率积分，就得到固溶体的自由能。

函数读入合金的平衡构型。在每个构型中，它把两种元素的每个原子依次试着换成另一种元素，计算能量的变化。构型本身不变。

下面的例子是铜金原子数之比为 3:1 的晶体，温度为 1000 K。在分子动力学（MD）模拟中，用[蒙特卡洛（MC）交换原子](../simulation/swap-monte-carlo.md#swaps-in-molecular-dynamics)调整元素的排布：

```python
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM
from mdapy.properties.thermodynamics import chemical_potential_difference
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import SwapAtoms

potential = EAM.zhou(["Cu", "Au"])
alloy = random_alloy(
    build_crystal("fcc", 3.75, repeat=(6, 6, 6)), {"Cu": 0.75, "Au": 0.25}, seed=1
)
md = MolecularDynamics(alloy, potential, timestep=0.002)
md.velocities(1000.0, seed=1)
run = dict(
    ensemble="npt",
    temperature=1000.0,
    pressure=0.0,
    controls=SwapAtoms(every=20, swaps=1000, seed=1),
)
md.run(2000, **run)  # 达到平衡：晶格和元素排布
result = chemical_potential_difference(
    md.iterate(10000, save_every=250, **run), potential, ("Cu", "Au"), 1000.0
)
result.excess, result.error  # -0.799 和 0.001 eV，金减铜
result.forward, result.backward  # 只由一个方向得到：-0.799 和 -0.802 eV
result.effective  # 每个方向约有多少个变化决定平均值
```

把两个方向的能量变化画出来。两条曲线在能量变化等于自由能变化的地方相交。除了质量带来的一项，这就是要求的化学势差：

```python
import numpy as np

from mdapy.elements import atomic_masses
from mdapy.units import BOLTZMANN
from mdapy.visualization import plot

copper, gold = atomic_masses(["Cu", "Au"])
masses = 1.5 * BOLTZMANN * 1000.0 * np.log(copper / gold)
bins = np.linspace(-1.5, 0.5, 61)
with plot.style():
    fig, ax = plot.figure("single", 65)
    ax.hist(
        result.forward_changes.ravel(), bins, density=True, histtype="step",
        label="Cu becomes Au",
    )  # fmt: skip
    ax.hist(
        -result.backward_changes.ravel(), bins, density=True, histtype="step",
        label="Au becomes Cu, reversed",
    )  # fmt: skip
    ax.axvline(result.excess - masses, color="0.4", lw=0.8, ls="--")
    ax.set(xlabel="Change of the energy (eV)", ylabel="Density (1/eV)")
    ax.legend()
    plot.save(fig, "images/chemical-potential", formats=("png",))
```

![两个方向能量变化的直方图](images/chemical-potential.png)

*Cu-25Au 在 1000 K 下 21 个构型中的能量变化，每个构型 864 个原子。虚线是去掉质量项的 `excess`，它通过两条曲线的交点。*

## 固溶体的自由能 { #the-free-energy-of-a-solution }

成分为 $x$ 时，每个原子的自由能由三部分相加：起点成分 $x_0$ 处的自由能，`excess` 从 $x_0$ 到 $x$ 的积分，以及理想混合项的变化，因为 `excess` 不包含这一项。对于无序固溶体，计算若干个成分的 `excess`，再用一个多项式拟合即可。

下面用公开的 NEP89 模型（[Liang 等 2026](../reference/references.md#liang2026)）计算铜锌的 fcc 和 bcc 固溶体。它在 GPU 上需要几个小时，构建文档时不运行：

<!-- skip-test -->
```python
import numpy as np
from numpy.polynomial import Polynomial

from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import NEP
from mdapy.properties.thermodynamics import (
    binary_phase_diagram,
    chemical_potential_difference,
    free_energy,
)
from mdapy.simulation import MolecularDynamics, minimize
from mdapy.simulation.controls import SwapAtoms
from mdapy.units import BOLTZMANN

potential = NEP("nep89_20250409.txt", device="cuda")
pair = ("Cu", "Zn")
temperatures = np.arange(700.0, 1001.0, 50.0)


def equilibrium(atoms, temperature, mixed=True):
    """The dynamics after equilibration, and the options to go on with."""
    md = MolecularDynamics(atoms, potential, timestep=0.002)
    md.velocities(temperature, seed=1)
    swaps = SwapAtoms(every=100, swaps=len(atoms), seed=1) if mixed else None
    options = dict(
        ensemble="npt", temperature=temperature, pressure=0.0, controls=swaps
    )
    md.run(25_000, **options)
    return md, options


def excess(phase, a, x, temperature):
    atoms = build_crystal(phase, a, elements="Cu", repeat=(8, 8, 8))
    if x > 0:
        atoms = random_alloy(atoms, {"Cu": 1 - x, "Zn": x}, seed=1)
    md, options = equilibrium(atoms, temperature, mixed=x > 0)
    frames = md.iterate(100_000, save_every=1000, **options)
    return chemical_potential_difference(frames, potential, pair, temperature).excess


def mixing(x):
    return sum(y * np.log(y) for y in (x, 1 - x) if y > 0)


def solution(phase, a, fractions, start):
    """The free energies from that at the first fraction, at each temperature."""
    slopes = [[excess(phase, a, x, t) for x in fractions] for t in temperatures]
    whole = [Polynomial.fit(fractions, s, 3).integ(lbnd=fractions[0]) for s in slopes]
    ideal = BOLTZMANN * temperatures
    return {
        x: (
            temperatures,
            start + [w(x) for w in whole] + ideal * (mixing(x) - mixing(fractions[0])),
        )
        for x in fractions
    }


def relaxed(atoms):
    return minimize(atoms, potential, cell="full", max_stress=1e-2).system


# fcc，从纯铜出发
copper = relaxed(build_crystal("fcc", 3.63, elements="Cu", repeat=(8, 8, 8)))
start = free_energy(copper, potential, temperatures).free_energy
alpha = solution("fcc", 3.70, np.linspace(0.0, 0.4, 9), start)

# bcc，从 300 K 的有序 CuZn 出发，加热至无序
ordered = relaxed(build_crystal("cscl", 2.95, elements=["Cu", "Zn"], repeat=(8, 8, 8)))
heating = np.arange(300.0, 1001.0, 25.0)
enthalpy, atoms = [], ordered
for t in heating:
    md, options = equilibrium(atoms, t)
    md.run(50_000, **options)
    late = md.thermo["step"] > md.step - 50_000
    enthalpy.append(np.mean(md.thermo["total_energy"].to_numpy()[late]) / len(atoms))
    atoms = md.system
first = free_energy(ordered, potential, heating[0]).free_energy[0]
# G / T 的变化为 H d(1 / T)：对 1 / T 积分时，数值很大的原子能量部分是精确的
between = 0.5 * (np.array(enthalpy[1:]) + enthalpy[:-1])
steps = np.concatenate([[0.0], between * np.diff(1.0 / heating)])
gibbs = heating * (first / heating[0] + np.cumsum(steps))
start = gibbs[np.isin(heating, temperatures)]
beta = solution("bcc", 2.97, np.linspace(0.5, 0.4, 5), start)

# 锌只用来在成分 1 处封闭相图
zinc = relaxed(build_crystal("hcp", 2.66, elements="Zn", repeat=(8, 8, 5)))
far = {1.0: free_energy(zinc, potential, [400.0, 500.0])}
diagram = binary_phase_diagram(
    {"alpha": alpha, "beta": beta, "zinc": far}, temperatures, elements=pair, degree=3
)
[t for t in diagram.tie_lines if {t.first, t.second} == {"alpha", "beta"}]
```

做这类计算时，请检查下面几点：

- 在每个成分，`forward` 和 `backward` 在误差范围内一致；增加交换次数或延长模拟，`excess` 不变。
- 每段模拟直到结束，晶体结构都没有改变。例如，bcc 铜锌只在高温下稳定，而盒子太小或形状不能改变时，可能看不出它已经不稳定。
- 有序相要从完全有序的温度开始，因为 `free_energy` 不包含原子交换。升温和降温得到的焓应当相同，在有序消失的温度附近，温度点要取得密。
- 在有序相中，`excess` 在理想成分附近变化很陡。那里的成分要取得密，也不要用低次多项式拟合。
- `free_energy` 的 `mixing=True` 用于随机合金。不要把它的熵加到积分上，如果起点是升温后变为无序的，也不要加到起点上。

## 参数 { #parameters }

`chemical_potential_difference(frames, calculator, elements, temperature, *, blocks=10)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `frames` | `System` 的可迭代对象 | | | 在该温度下达到平衡的构型，成分都相同。可以来自 `MolecularDynamics.iterate`、保存的轨迹或 [`swap_monte_carlo`](../simulation/swap-monte-carlo.md)，函数逐个读取 |
| `calculator` | `EAM`、`NEP` 或 `MIRAP` | | | 产生这些构型的势函数。能量变化用双精度计算 |
| `elements` | 2 个 str | | | 元素 A 和 B。结果是 B 的化学势减去 A 的化学势。其中一种元素可以没有原子 |
| `temperature` | float64 | | K | 构型的温度，为正 |
| `blocks` | int32 | 10 | | 估计误差时，把相继的帧分成多少块，至少 2 块。帧数比块数少时，每帧一块 |

体系中可以有其他元素，它们的原子保持不变。用恒压模拟的构型，得到的是 Gibbs 能的斜率；用恒定体积模拟的构型，得到的是 Helmholtz 自由能的斜率。

## 结果 { #results }

`chemical_potential_difference` 返回 `ChemicalPotentialDifference`，其中的数组只读。F 是帧数，A 和 B 是两种元素的原子数。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `elements` | str 的元组 | | 元素 A 和 B |
| `temperature` | float64 | K | 温度 |
| `fraction` | float64 | | B 原子数除以 A 和 B 的原子总数 |
| `excess` | float64 | eV | 不含理想混合项的化学势差，由两个方向的变化得到 |
| `error` | float64 | eV | `excess` 的标准误差，只有一帧时为 NaN |
| `forward`、`backward` | float64 或 `None` | eV | 同一个差值，分别只由 A 变为 B 和只由 B 变为 A 得到。没有可以改变的原子时为 `None` |
| `forward_error`、`backward_error` | float64 或 `None` | eV | `forward` 和 `backward` 的标准误差 |
| `effective` | 2 个 float64 的元组 | | 每个方向大约有多少个变化决定平均值，没有变化时为 0 |
| `forward_changes` | (F, A) float64 | eV | 每帧中每个 A 原子变为 B 时的能量变化 |
| `backward_changes` | (F, B) float64 | eV | 每帧中每个 B 原子变为 A 时的能量变化 |

如果 B 原子的比例为 $x$，完整的化学势差是 `excess` 加上 $k_\mathrm{B} T \ln(x / (1 - x))$，其中 $k_\mathrm{B}$ 是玻尔兹曼常数，$T$ 是温度。它包含势函数中两种元素的自由原子的能量差。比较用同一个势函数计算的各相时，这一部分会抵消。

## 未收敛的情形 { #when-it-is-not-converged }

平均值由少数能量最低的变化决定。如果能量变化的分布宽度为 $\sigma$，大约需要 $e^{(\sigma / k_\mathrm{B} T)^2}$ 个独立的变化才能取到它们。宽度不超过约 2.5 $k_\mathrm{B} T$ 时没有困难，达到 4 $k_\mathrm{B} T$ 时就无法做到了。元素的尺寸相差很大、液体很致密或温度很低时，这个宽度都很大。

遇到下面的情况，函数会发出警告：

- 决定某个方向平均值的变化少于约 100 个；
- 两个方向之差超过误差的三倍，同时超过 1 meV，也超过 $10\, k_\mathrm{B} T$ 除以 A 和 B 的原子总数。

纯晶体只有一个方向，所以请把结果与成分相近的合金比较。`error` 只反映你提供的构型，看不出元素的排布是否还没有达到平衡。

## 开销 { #cost }

计算一帧的时间，大约等于平均每两个原子做一次交换的时间。使用 NEP 和 MIRAP 时，这相当于几步到几十步 MD。时间上很接近的帧几乎相同，所以每 500 到 1000 步取一帧就够了，模拟的时间只增加一点。

## 错误 { #errors }

遇到下面的情况，`chemical_potential_difference` 会抛出 `InvalidParameter`：

- 势函数不是 EAM、NEP 或 MIRAP；
- EAM 是平均原子势，或者 MIRAP 模型是磁性模型，带有消息层或成分专家；
- `elements` 不是两种不同的元素，势函数不包含其中某种元素，或者体系中两种元素都没有原子；
- 没有帧，或者各帧的成分不同；
- `frames` 是单个 `System`，而不是列表；
- `temperature` 或 `blocks` 无效。

如果某一帧没有 `element` 列，会抛出 `MissingProperty`。如果能量变化不是有限值，例如原子重叠，会抛出 `CalculationFailed`。

带成分专家的 MIRAP 模型按整个体系的成分混合它的网络，所以改变一个原子，所有原子的能量都会变。要在这里使用这种模型，训练时请把 `mole_experts` 设为 `False`。

## 方法 { #the-method }

$N_A$ 个 A 原子中有一个变为 B，所有原子的位置不变，势能的变化为 $\Delta U$。改变之前有 $N_B$ 个 B 原子，两种元素的原子质量为 $m_A$ 和 $m_B$，那么自由能 $F$ 的变化为

$$
F(N_A - 1, N_B + 1) - F(N_A, N_B) = -k_\mathrm{B} T \left[ \ln \frac{N_A}{N_B + 1}
+ \frac{3}{2} \ln \frac{m_B}{m_A}
+ \ln \left\langle e^{-\Delta U / k_\mathrm{B} T} \right\rangle \right],
$$

其中 $\langle \cdot \rangle$ 是对 A 原子和各个构型的平均。无论有多少原子，这个式子都严格成立。它也适用于恒压下的 Gibbs 能，因为体积和原子数都不变。第一项是理想混合项，另外两项合起来就是 `forward`。第二项来自动量，用的是元素的标准质量，即使体系有 `mass` 列也是如此。`backward` 用同样的方法由 B 变为 A 得到，符号相反。

`excess` 用 [Bennett (1976)](../reference/references.md#bennett1976) 的接受率方法把两个方向结合起来。它等于质量项加上满足下式的 $\Delta$：

$$
\sum_{A \to B} f\!\left( \ln \frac{n_A}{n_B} + \frac{\Delta U - \Delta}{k_\mathrm{B} T} \right)
= \sum_{B \to A} f\!\left( \ln \frac{n_B}{n_A} + \frac{\Delta U + \Delta}{k_\mathrm{B} T} \right),
\qquad f(y) = \frac{1}{1 + e^{y}},
$$

其中 $n_A$ 和 $n_B$ 是两个方向的变化个数。两个方向都能取到的变化，在这个方法中权重最大，所以结果不依赖任何一个分布末端的少数变化。这个方法假定两个方向的成分相差一个原子，而这里两个方向从同一个成分开始。由此留下的误差，大约是 `excess` 对成分的斜率除以原子数。

误差的估计方法是依次去掉每一块帧。试着改变元素的做法来自 [Sindzingre 等 (1987)](../reference/references.md#sindzingre1987)。[Trinkle (2025)](../reference/references.md#trinkle2025) 用它计算了三种元素的相图。

!!! quote "请引用"
    改变元素的做法请引用 [Sindzingre 等 (1987)](../reference/references.md#sindzingre1987)，结合两个方向的方法请引用 [Bennett (1976)](../reference/references.md#bennett1976)。

<!-- translated from cb7b6e4eed66 -->
