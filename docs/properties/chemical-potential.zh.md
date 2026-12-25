# 化学势差

<p class="runs-on" markdown>**运行位置** CPU 和 [GPU](../simulation/gpu.md)，配 [EAM](../simulation/potentials/eam.md)、[NEP](../simulation/potentials/nep.md) 或 [MIRAP](../simulation/potentials/mirap.md) 势函数</p>

`mdapy.properties.thermodynamics.chemical_potential_difference(frames, calculator,
elements, temperature, *, blocks=10)` 给出固定成分的合金中一种元素的化学势减去另一种元素的化学势。在平衡构型中，把两种元素的每个原子依次试作另一种元素：只计算能量的变化，不作任何改变。该差值是自由能对成分的斜率。从[自由能](free-energy.md)已知的某一成分出发积分，便得到固溶体的自由能（包含其短程有序），可用于[相图](phase-diagram.md)。

铜、金原子数之比为 3:1 的晶体，1000 K，动力学过程中由[原子交换](../simulation/swap-monte-carlo.md#swaps-in-molecular-dynamics)安排元素的排布：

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
    md.iterate(5000, save_every=250, **run), potential, ("Cu", "Au"), 1000.0
)
result.excess, result.error  # -0.800 和 0.003 eV，金减铜
result.forward, result.backward  # 只由一个方向得到：-0.801 和 -0.801 eV
result.effective  # 每个方向约有多少个变化决定平均值
```

两个方向的能量变化。两条曲线在能量变化等于自由能变化处相交，除质量项外，这就是所求的差值：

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

*Cu-25Au 在 1000 K 下 20 个构型（每个 864 个原子）中的能量变化。虚线是去掉质量项的 `excess`。*

## 固溶体的自由能 { #the-free-energy-of-a-solution }

成分 $x$ 处的每原子自由能等于起点 $x_0$ 处的自由能，加上 `excess` 的积分，再加上 `excess` 不包含的理想混合项。对无序固溶体，用一个多项式拟合若干成分处的 `excess` 就够了。下面用公开的 NEP89 模型（[Liang et al. (2026)](../reference/references.md#liang2026)）计算铜锌的 fcc 和 bcc 固溶体。这在 GPU 上需要数小时，构建文档时不运行：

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

这类计算中需要检查：

- 每个成分处 `forward` 和 `backward` 在误差内一致，且更多的交换或更长的运行不改变 `excess`。
- 每次运行直到结束，晶体都是所要的那一种：bcc 铜锌只在高温下稳定，而小盒子或形状受限的盒子会掩盖这一点。
- 有序相从它完全有序的温度出发，因为 `free_energy` 不考虑原子交换。加热和冷却时的焓相同，且在有序丧失处温度取得足够密。
- 相有序时，`excess` 在其理想成分附近变化很陡：在那里成分要取得密，且不能用低次多项式。
- `free_energy` 的 `mixing=True` 用于随机合金。不要把它加到积分上，也不要加到由加热变为无序的起点上。

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `frames` | `System` 的可迭代对象 | | | 该温度下、成分相同的平衡构型：来自 `MolecularDynamics.iterate`、保存的轨迹或 [`swap_monte_carlo`](../simulation/swap-monte-carlo.md) |
| `calculator` | `EAM`、`NEP` 或 `MIRAP` | | | 这些构型所用的势函数；能量变化以双精度计算 |
| `elements` | 2 个 str | | | A 和 B：结果为 B 减 A；其中一种可以没有原子 |
| `temperature` | float64 | | K | 构型的温度 |
| `blocks` | int32 | 10 | | 估计误差时由相继的帧组成的块数，最多每帧一块 |

可以有其他元素的原子，它们保持不变。恒压运行的帧给出 Gibbs 自由能的斜率，恒容运行的帧给出 Helmholtz 自由能的斜率。

## 结果 { #results }

`chemical_potential_difference` 返回一个 `ChemicalPotentialDifference`；数组是只读的。

| 属性 | 类型 | 含义 |
|---|---|---|
| `elements` | str 的元组 | A 和 B |
| `temperature` | float64 | 温度（K） |
| `fraction` | float64 | B 原子数与 A、B 原子总数之比 |
| `excess` | float64 | 不含理想混合项的差值（eV），由两个方向的变化得到 |
| `error` | float64 | 其标准误差（eV）；只有一帧时为 NaN |
| `forward`、`backward` | float64 或 None | 只由 A 变为 B、只由 B 变为 A 得到的同一量；没有该元素的原子时为 None |
| `forward_error`、`backward_error` | float64 或 None | 它们的标准误差（eV） |
| `effective` | float64 的元组 | 每个方向约有多少个变化决定其平均值 |
| `forward_changes` | (F, A) float64 | 每帧中每个 A 原子变为 B 时的能量变化（eV） |
| `backward_changes` | (F, B) float64 | 每个 B 原子变为 A 时的同一量 |

B 原子比例为 $x$ 的混合物中，完整的差值为 `excess` 加上 $k_\mathrm{B} T \ln(x / (1 - x))$。它包含势函数中两种自由原子的能量差，该项在同一势函数的各相之间相消。

## 未收敛的情形 { #when-it-is-not-converged }

平均值由少数能量最低的变化决定。能量变化的展宽为 $\sigma$ 时，约需 $e^{(\sigma / k_\mathrm{B} T)^2}$ 个独立的变化才能取到它们：展宽在约 2.5 $k_\mathrm{B} T$ 以内没有困难，达到 4 则无法做到。尺寸相差很大的元素、致密的液体和低温都使展宽变大。函数在下列情形给出警告：

- 决定某一方向平均值的变化少于约 100 个，或
- 两个方向之差超过其误差的三倍、超过 1 meV，且超过十倍 $k_\mathrm{B} T$ 除以原子数。

纯晶体只有一个方向：把它与相近的成分比较。`error` 只由给定的构型得到，无法反映未达到平衡的元素排布。

## 开销 { #cost }

一帧的开销约等于每两个原子做一次交换：用 NEP 和 MIRAP 时为几步到几十步分子动力学。相隔很近的帧几乎不带来新信息，因此每 500 到 1000 步取一帧就够了，给运行增加的开销很小。

## 错误 { #errors }

下列情形抛出 `InvalidParameter`：EAM、NEP 和 MIRAP 以外的势函数，带消息层、磁性或带成分专家的 MIRAP 模型，平均原子 EAM，元素不是两种不同的元素、势函数不含该元素或两种元素都没有原子，没有帧，各帧成分不同，用单个 `System` 代替列表，或温度、`blocks` 无效；帧没有元素时抛出 `MissingProperty`；能量变化不是有限值时抛出 `CalculationFailed`。

带成分专家的 MIRAP 模型按整个体系的成分混合其网络，因此一个原子的改变会改变所有原子的能量。要使用本方法，训练时把 `mole_experts` 设为 false。

## 方法 { #the-method }

记 $\Delta U$ 为 $N_A$ 个 A 原子之一在位置不变时变为 B 所引起的势能变化，自由能的变化为

$$
F(N_A - 1, N_B + 1) - F(N_A, N_B) = -k_\mathrm{B} T \left[ \ln \frac{N_A}{N_B + 1}
+ \frac{3}{2} \ln \frac{m_B}{m_A}
+ \ln \left\langle e^{-\Delta U / k_\mathrm{B} T} \right\rangle \right],
$$

对任意原子数都严格成立；恒压下的 Gibbs 自由能同样如此，因为体积和原子数都不改变。第一项是理想混合项，另外两项是 `forward`。第二项来自动量，用元素的质量，与 `free_energy` 相同。`backward` 是 B 原子变为 A 时的同一量，符号相反。

`excess` 用 [Bennett (1976)](../reference/references.md#bennett1976) 的接受率方法合并两个方向，即满足下式的 $\Delta$：

$$
\sum_{A \to B} f\!\left( \ln \frac{n_A}{n_B} + \frac{\Delta U - \Delta}{k_\mathrm{B} T} \right)
= \sum_{B \to A} f\!\left( \ln \frac{n_B}{n_A} + \frac{\Delta U + \Delta}{k_\mathrm{B} T} \right),
\qquad f(y) = \frac{1}{1 + e^{y}},
$$

其中 $n_A$ 和 $n_B$ 是两个方向的变化个数。它给两个方向都能取到的变化最大的权重，不依赖任一方向的尾部。该方法要求两个方向来自相差一个原子的两个成分，而这里两者来自同一成分，由此留下的误差约为 `excess` 的斜率除以原子数。

误差由依次去掉每一块帧得到。这种试探变化出自 [Sindzingre et al. (1987)](../reference/references.md#sindzingre1987)；[Trinkle (2025)](../reference/references.md#trinkle2025) 用它计算了三种元素的相图。

!!! quote "请引用"
    元素的试探变化引用 [Sindzingre et al. (1987)](../reference/references.md#sindzingre1987)，两个方向的平均引用 [Bennett (1976)](../reference/references.md#bennett1976)。

<!-- translated from 91d6d0f01356 -->
