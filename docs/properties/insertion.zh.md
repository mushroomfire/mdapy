# 插入法求化学势

<p class="runs-on" markdown>**运行环境** CPU，可用任何计算器；也可在 [GPU](../simulation/gpu.md) 上运行，使用 [EAM](../simulation/potentials/eam.md)、[NEP](../simulation/potentials/nep.md) 或 [MIRAP](../simulation/potentials/mirap.md) 势函数</p>

金属能从周围的气体中吸收多少氢？液体能溶解多少氦？当气体和材料中的化学势相等时，溶解的原子数就是答案。下面两个函数分别计算两边的化学势：

- `insertion_chemical_potential` 计算固体或液体中一种元素的化学势。它在平衡构型的随机位置试着多放一个原子，再对能量变化求平均。这是 [Widom (1963)](../reference/references.md#widom1963) 的方法。构型本身不变。
- `gas_chemical_potential` 计算给定温度和压强下理想气体中一个原子的化学势。

如果溶解的原子不止几个，或者随机位置很少放得下原子，就用[巨正则蒙特卡洛](../simulation/grand-canonical-monte-carlo.md)让原子出现和消失，它使用同样的化学势。

下面的例子是 110 K、50 bar 下液态氩中的氦，用 Lennard-Jones 势。先把氩晶体熔化，再让液体达到平衡：

```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import LennardJones
from mdapy.properties.thermodynamics import (
    gas_chemical_potential,
    insertion_chemical_potential,
)
from mdapy.simulation import MolecularDynamics
from mdapy.units import BOLTZMANN

potential = LennardJones({"Ar": (0.0103, 3.40), "He": (0.00088, 2.56)}, cutoff=8.5)
crystal = build_crystal("fcc", 5.9, elements="Ar", repeat=(4, 4, 4))
run = dict(ensemble="npt", temperature=110.0, pressure=0.005)
md = MolecularDynamics(crystal, potential, timestep=0.004)
md.velocities(220.0, seed=1)
md.run(3000, ensemble="npt", temperature=(220.0, 110.0), pressure=0.005)  # 熔化
md.run(3000, **run)

result = insertion_chemical_potential(
    md.iterate(5000, save_every=100, **run),
    potential,
    "He",
    110.0,
    trials=500,
    min_distance=1.8,
    seed=1,
)
result.excess, result.error  # -0.032 和 0.0005 eV

mu = gas_chemical_potential("He", 110.0, 0.005, energy=0.0)  # -0.059 eV
ratio = np.exp((mu - result.excess) / (BOLTZMANN * 110.0))  # 每个 Ar 对应 0.056 个 He
```

结果由少数低能量的插入决定。把全部能量变化画出来，再画出同样的能量变化按它们在平均值中的权重加权后的分布：

```python
from mdapy.visualization import plot

changes = result.changes[result.changes < 0.15]
weights = np.exp(-changes / (BOLTZMANN * 110.0))
bins = np.linspace(-0.03, 0.15, 61)
with plot.style():
    fig, ax = plot.figure("single", 62)
    ax.hist(changes, bins, density=True, histtype="step", label="insertions")
    ax.hist(
        changes, bins, weights=weights, density=True, histtype="step",
        label="with their weight",
    )  # fmt: skip
    ax.set(xlabel="Change of the energy (eV)", ylabel="Density (1/eV)")
    ax.legend()
    plot.save(fig, "images/insertion", formats=("png",))
```

![能量变化的直方图](images/insertion.png)

*在 256 个氩原子的 51 个构型中放入一个氦原子的能量变化。图中略去了高于 0.15 eV 的部分。平均值主要由 -0.015 eV 附近的插入决定。*

## 从化学势到溶解度 { #from-the-chemical-potential-to-the-solubility }

`chemical_potential` 是构型中现有原子数下的完整化学势，`excess` 去掉了依赖于这个数目的项。只要溶解的原子之间没有相互作用，$N$ 个其他原子中有 $n$ 个溶解原子时，它们的化学势就是

$$
\mu = \mu_\mathrm{excess} + k_\mathrm{B} T \ln \frac{n}{N} .
$$

令它等于气体中的化学势，解出 $n / N$，就像例子中那样。浓度更高时，溶解的原子会互相吸引或排斥。这时可以向已经含有一些溶解原子的构型中插入，或者使用[巨正则蒙特卡洛](../simulation/grand-canonical-monte-carlo.md)。

能量零点就是势函数的零点。如果 EAM 势在零密度处的嵌入能不为零，或者使用 NEP、MIRAP，单独一个原子的能量就不是零。这部分能量包含在 `chemical_potential` 和 `excess` 中，所以只能与同一个势函数得到的数值比较。

## 气体的化学势 { #gas }

`gas_chemical_potential` 需要一个静止分子的能量，用同一个势函数计算：

<!-- skip-test -->
```python
import numpy as np

from mdapy import Box, System
from mdapy.calculators import NEP
from mdapy.properties.thermodynamics import gas_chemical_potential
from mdapy.simulation import minimize

potential = NEP("nep89_20250409.txt")
molecule = System(
    box=Box(np.eye(3) * 12.0), positions=[[5, 6, 6], [5.74, 6, 6]], elements=["H", "H"]
)
energy = potential.compute(minimize(molecule, potential).system).energy  # -6.445 eV
gas_chemical_potential("H2", 900.0, 1e-4, energy)  # 1 bar 时为 -3.712 eV
```

能量来自你的势函数。振动和转动用分子的实测常数计算，见 [Huber 和 Herzberg (1979)](../reference/references.md#huber1979)，所以势函数不必准确描述它们。对氦、氖和氩，`energy` 是单个原子的能量。

气体按理想气体处理，在几十 bar 以内是很好的近似。压强更高时，真实气体的化学势与此不同。

**零点能。** 半个氢分子的零点能是 0.135 eV，默认计入。经典模拟中的原子没有零点能，而金属中的氢原子实际的振动零点能几乎相同：在镍的一个 EAM 模型中是 0.139 eV。尽管如此，只计入气体的零点能仍是更好的选择，因为在模拟的温度下，经典振动的自由能与量子振动几乎相等。在这个模型中，三个振动都是 0.0925 eV，量子自由能只高 0.038 eV（300 K）、0.020 eV（600 K）和 0.014 eV（900 K）。如果不计入气体的零点能，误差将是 -0.10 到 -0.12 eV。要把剩下的这一小部分也修正掉，先计算溶解原子各个振动的能量 $\hbar\omega$，再从气体的化学势中减去

$$
\sum_{i=1}^{3} \left[ \frac{\hbar\omega_i}{2}
+ k_\mathrm{B} T \ln\!\left(1 - e^{-\hbar\omega_i / k_\mathrm{B} T}\right)
- k_\mathrm{B} T \ln \frac{\hbar\omega_i}{k_\mathrm{B} T} \right] .
$$

只有与不含任何零点能的能量比较时，才设置 `zero_point=False`。

## 没有收敛的情况 { #when-it-is-not-converged }

Widom 方法需要这样的构型：材料中恰好有放得下这个原子的空间。许多金属中的氢，以及液体中的小原子，都满足这一点。较大的原子会把近邻推开，而没有这个原子的基体很少出现这样的位置。这时结果可能偏高，而 `error` 反映不出来。

我们用公开的 NEP89 模型，把只用插入的结果与结合两个方向的结果作了比较，后者还包括从已在原子周围弛豫的基体中移除原子：

| 原子 | 温度 (K) | 只用插入减去结合两个方向 (eV) | 决定平均值的插入次数 |
|---|---|---|---|
| Ni 中的 H | 600 | 0.000 | 91 |
| Pd 中的 H | 600 | 0.001 | 205 |
| Fe 中的 H | 600 | 0.012 | 44 |
| Fe 中的 H | 300 | 0.029 | 8 |
| Ni 中的 C | 1200 | -0.09 | 2 |
| Fe 中的 C | 1000 | 0.26 | 2 |
| Fe 中的 N | 1000 | 0.26 | 2 |
| Cu 中的 O | 1000 | 0.28 | 2 |

决定平均值的插入少于大约 100 次时，函数会发出警告。这时要增大 `trials`，并使用更多构型。如果结果一直下降，就改用 [`ExchangeAtoms`](../simulation/grand-canonical-monte-carlo.md#in-molecular-dynamics)：设定化学势，读出原子数。与基体原子一样大的原子，用这两种方法都无法放进致密的固体。

**选择 `min_distance`。** 离另一个原子比这个距离还近的插入算作不可能，不花计算时间。它必须小于溶解原子与近邻实际会达到的最近距离。对金属中的氢，取 1.2 到 1.4 Å 可以省去大部分计算。它还能让原子避开机器学习势的训练数据中从未有过的距离，在那里势函数可能返回低得离谱的能量。如果 `changes` 中权重最大的插入就处在这样的近距离，就把它增大。

## 参数 { #parameters }

`insertion_chemical_potential(frames, calculator, element, temperature, *, trials=None, min_distance=1.0, blocks=10, seed=0)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `frames` | `System` 的可迭代对象 | | | 组分相同、在该温度下平衡的构型，其中可以有这种元素的原子，也可以没有。可以来自 `MolecularDynamics.iterate` 或保存的轨迹，恒容或恒压均可，逐个读取 |
| `calculator` | `Calculator` | | | 产生这些构型的势函数。使用 EAM、NEP 或 MIRAP 时，只计算新原子周围的部分；使用其他计算器时，每次插入都要计算整个体系的能量 |
| `element` | str | | | 要插入的元素，例如 `"H"` |
| `temperature` | float64 | | K | 构型的温度，正数 |
| `trials` | int64 | `None` | | 每个构型中的插入次数；默认等于原子数，至少 100 |
| `min_distance` | float64 | 1.0 | Å | 离某个原子比这更近的插入[算作不可能](#when-it-is-not-converged)；使用 EAM、NEP 或 MIRAP 时不能超过截断半径 |
| `blocks` | int32 | 10 | | 估计误差时把连续的构型分成的段数，至少 2。构型少于段数时，每个构型为一段 |
| `seed` | int64 | 0 | | 随机位置的种子，不能为负 |

`gas_chemical_potential(gas, temperature, pressure, energy, *, zero_point=True)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `gas` | str | | | `"H2"`、`"N2"`、`"O2"`、`"He"`、`"Ne"` 或 `"Ar"` |
| `temperature` | float64 | | K | 温度，正数 |
| `pressure` | float64 | | GPa | 压强，正数；1 bar 是 10⁻⁴ GPa |
| `energy` | float64 | | eV | 模拟所用的势函数中，一个静止分子在能量最低处的能量，或者单个原子的能量 |
| `zero_point` | bool | `True` | | 是否计入分子的[零点能](#gas) |

它返回每个原子的化学势，单位 eV，是分子化学势的一半。

## 结果 { #results }

`insertion_chemical_potential` 返回 `InsertionChemicalPotential`，其中的数组是只读的。F 是构型数，T 是每个构型中的插入次数。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `element` | str | | 插入的元素 |
| `temperature` | float64 | K | 温度 |
| `atoms` | int64 | | 构型中这种元素的原子数 $n$ |
| `chemical_potential` | float64 | eV | 完整化学势，介于 $n$ 和 $n + 1$ 个原子之间 |
| `excess` | float64 或 `None` | eV | `chemical_potential` 减去 $k_\mathrm{B} T \ln((n + 1) / N)$，$N$ 是其他原子的数目。没有其他原子时为 `None` |
| `error` | float64 | eV | 两者的标准误差；只有一个构型时为 NaN |
| `effective` | float64 | | 大约有多少次插入决定平均值 |
| `changes` | (F, T) float64 | eV | 每次插入的能量变化；离某个原子比 `min_distance` 更近时为无穷大 |

## 错误 { #errors }

`insertion_chemical_potential` 在下列情况下抛出 `InvalidParameter`：

- 势函数没有这种元素，或者带有磁矩；
- 没有构型，或者各构型的组分不同；
- `frames` 是单个 `System`，而不是列表；
- 某个选项超出范围，例如 `min_distance` 大于势函数的截断半径。

构型没有 `element` 列时抛出 `MissingProperty`，所有插入的能量都不是有限值时抛出 `CalculationFailed`。气体未知，或者数值不是有限的正数时，`gas_chemical_potential` 抛出 `InvalidParameter`；`energy` 可以为负。

## 方法 { #the-method }

体积 $V$ 中有 $n$ 个原子的一种元素，完整化学势是

$$
\mu = -k_\mathrm{B} T \ln \left[ \frac{1}{(n + 1) \Lambda^3}
\left\langle V e^{-\Delta U / k_\mathrm{B} T} \right\rangle \right],
\qquad \Lambda = \frac{h}{\sqrt{2 \pi m k_\mathrm{B} T}} ,
$$

其中 $\Delta U$ 是多放一个原子的能量变化，$m$ 是它的质量，$\langle \cdot \rangle$ 是对随机位置和构型的平均。$V$ 在平均号之内，所以这个式子在恒容和恒压下都成立。$\Lambda$ 的部分来自动量，这里计入，与 [`free_energy`](free-energy.md) 和 [`chemical_potential_difference`](chemical-potential.md) 一样。体系有 `mass` 列时，质量取自这一列。

误差的估计方法是依次去掉一段构型，重新计算。

对压强为 $p$ 的双原子分子气体，

$$
\mu = \tfrac{1}{2} \left[ E + k_\mathrm{B} T \ln \frac{p \Lambda^3}{k_\mathrm{B} T}
- k_\mathrm{B} T \ln q \right] .
$$

$E$ 是 `energy`，$\Lambda$ 用分子的质量计算。$q$ 是对分子的电子基态、振动和转动求和，包含非谐性和振动与转动的耦合，其中的能量从能量最低处算起，所以含有零点能。298.15 K、1 bar 下的熵是：H<sub>2</sub> 130.6 J/(mol K)，N<sub>2</sub> 191.6，O<sub>2</sub> 205.1，与表列值相差不到 0.1。与这些表一样，不计原子核自旋本身的状态数。

!!! quote "请引用"
    插入方法请引用 [Widom (1963)](../reference/references.md#widom1963)，分子常数请引用 [Huber 和 Herzberg (1979)](../reference/references.md#huber1979)。

<!-- translated from 880aacf84b99 -->
