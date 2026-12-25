# 二元相图

`mdapy.properties.thermodynamics.binary_phase_diagram(phases, temperatures)` 由各相的[自由能](free-energy.md)给出两种元素的相图：在每个温度下，各成分处的稳定相位于自由能的下凸包上。

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import NEP
from mdapy.simulation import minimize
from mdapy.properties.thermodynamics import binary_phase_diagram, free_energy

potential = NEP("nep.txt")
temperatures = np.arange(900.0, 2101.0, 25.0)
solid, liquid = {}, {}
for x in (0.0, 0.25, 0.5, 0.75, 1.0):
    a = 3.63 * (1 - x) + 3.52 * x
    atoms = random_alloy(
        build_crystal("fcc", a, repeat=(8, 8, 8)), {"Cu": 1 - x, "Ni": x}, seed=7
    )
    atoms = minimize(atoms, potential, cell="full", max_stress=1e-2).system
    options = dict(switching=50, scan=200, repeats=2)
    solid[x] = free_energy(atoms, potential, temperatures, mixing=0 < x < 1, **options)
    liquid[x] = free_energy(
        atoms,
        potential,
        temperatures[::-1],
        phase="liquid",
        equilibration=15,
        melt_temperature=2800,
        **options,
    )

diagram = binary_phase_diagram(
    {"fcc": solid, "liquid": liquid},
    np.arange(1100.0, 1701.0, 5.0),
    elements=("Cu", "Ni"),
    degree=3,
)
diagram.phases_at(1400.0, 0.5)  # 稳定相，一个或两个
diagram.tie_lines[0]  # 哪两相，处于什么成分
```

用 `plot.phase_diagram` 画出相图，由连接线给两相共存区上色，并画出最宽的连接线：

<!-- skip-test -->
```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    plot.phase_diagram(diagram, ax=ax)
    ties = diagram.tie_lines
    ax.fill_betweenx(
        [t.temperature for t in ties],
        [t.first_fraction for t in ties],
        [t.second_fraction for t in ties],
        color="0.88",
        lw=0,
    )
    widest = max(ties, key=lambda t: t.second_fraction - t.first_fraction)
    ax.plot([widest.first_fraction, widest.second_fraction], [widest.temperature] * 2,
            color="0.4", lw=0.8)  # fmt: skip
    ax.annotate(
        "liquid + fcc",
        (widest.second_fraction, widest.temperature),
        (0.62, 1380),
        arrowprops=dict(arrowstyle="->", lw=0.6),
    )
    plot.save(fig, "images/phase-diagram", formats=("png",))
```

![Cu-Ni 相图](images/phase-diagram.png)

*用 UNEP16 模型（[Song et al. (2024)](../reference/references.md#song2024)；[Wu et al. (2026)](../reference/references.md#wu2026torchnep)）的铜和镍，五个成分、2048 个原子，用同一模型在 LAMMPS 中计算：透镜形区域以下在所有成分处都是固溶体，与实验一致。该模型给出的元素熔点低于实验值：铜为 1220 K（实验 1358 K），镍为 1590 K（实验 1728 K）。*

两条线是液相线（其上合金全部为液体）和固相线（其下全部为晶体）。两者之间（透镜内），液体与晶体共存：合金自由能最低的状态是液相线成分的液体与固相线成分的晶体的混合物（即该温度连接线的两端），其相对量由杠杆定律给出。在最宽的连接线上（1435 K），40 % Ni 的合金是 35.5 % Ni 的液体和 44.8 % Ni 的晶体，各占一半。单一元素对压强和温度的相图中没有与这一区域对应的部分：在那里两相只在一条线上共存；而在固定压强下有两种元素时，成分是多出的一个变量，两相在每个温度下的一段成分范围内共存。只有纯元素在单一温度熔化，即两条线相交处。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `phases` | mapping | | | 对每个相，按第二种元素的成分给出其自由能：每个为 [`FreeEnergyResult`](free-energy.md#results)，或 (T,) 温度（K）与 (T,) 自由能（每原子 eV）的二元组 |
| `temperatures` | array_like | | K | 相图的温度 |
| `elements` | 2 个 str | `("A", "B")` | | 元素，用于标注 |
| `points` | int32 | 1001 |  | 0 到 1 的成分点数 |
| `degree` | int32 | 4 |  | 多项式的最高次数 |

只有一个成分的相是该成分的化合物。有多个成分的相是其最低与最高成分之间的固溶体（或溶液）：在每个温度下，自由能减去理想混合的自由能是成分的多项式，在其次数允许范围内尽量通过给定点。超出其温度范围的自由能沿直线延伸；那里的相通常是已经被另一相取代的相，例如超过晶体保持晶态的温度之后的晶体。

自由能必须包含混合熵：[`free_energy`](free-energy.md) 对液体自动给出，对随机固溶体用 `mixing=True`。固溶体中的短程有序（动力学无法达到）不计入；由带原子交换的运行得到的[化学势差](chemical-potential.md)则包含它。所有自由能必须处于同一压强。

对任意元素数目、由形成能得到的 0 K 相图，见 [pymatgen](https://pymatgen.org) 的 `PhaseDiagram`，某一温度下的自由能可作为条目的能量给它。

## 结果 { #results }

`binary_phase_diagram` 返回一个 `BinaryPhaseDiagram`；数组是只读的。

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `elements` | str 的元组 | 两种元素；成分指第二种的比例 |
| `phases` | str 的元组 | 各相的名称 |
| `temperatures` | (T,) float64 | 温度（K） |
| `fractions` | (X,) float64 | 第二种元素的比例 |
| `stable` | (T, X) int64 | 单一稳定相在 `phases` 中的索引，两相共存处为 -1 |
| `tie_lines` | `TieLine` 的元组 | 平衡中的每对相 |
| `phases_at(temperature, fraction)` | str 的元组 | 相图中最接近温度处的一个或两个稳定相 |

`TieLine` 含 `temperature`（K）、`first` 和 `second`（两相，第一个成分较低）以及 `first_fraction` 和 `second_fraction`。

`plot.phase_diagram(result, *, ax=None, labels=True)` 画出连接线端点随温度的变化，并在每个相单独稳定区域的中部标出其名称。

## 定义 { #definition }

记 $G_p(x, T)$ 为相 $p$ 在第二种元素比例 $x$ 处的每原子自由能，$T$ 下的稳定相是所有 $G_p(x, T)$ 对 $x$ 的下凸包上的相。凸包上两点间的直线段是一条连接线：两种元素化学势都相同的两相。溶液相有

$$
G(x, T) = \sum_k a_k(T) x^k + k_B T \left[ x \ln x + (1 - x) \ln (1 - x) \right],
$$

即次数不超过 `degree` 的 $x$ 的多项式（系数 $a_k(T)$ 在每个温度拟合）加上理想混合自由能，$k_B$ 为 Boltzmann 常数。

## 错误 { #errors }

当没有相、某相没有自由能、成分超出范围、没有覆盖成分 0 或 1 的相、自由能的数值个数与温度个数不同，或温度、`points`、`degree`、`elements` 无效时，`binary_phase_diagram` 抛出 `InvalidParameter`。成分超出范围时，`phases_at` 抛出该异常。

<!-- translated from 38627455bfe8 -->
