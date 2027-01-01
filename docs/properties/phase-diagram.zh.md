# 二元相图

`binary_phase_diagram` 说明二元合金在每个成分和温度下哪些相稳定。你需要给出各相在几个成分下的[自由能](free-energy.md)。它求出哪里只有一相稳定，哪里两相共存。

示例是铜和镍，有五个成分下的固体和液体：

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

`plot.phase_diagram` 绘制相界。下面的代码还为两相共存的区域填色，并标出其中最宽的连接线：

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

![铜和镍的相图，液体与 fcc 晶体在一个狭窄的透镜形区域内共存](images/phase-diagram.png)

*使用 UNEP16 模型（[Song 等 (2024)](../reference/references.md#song2024)；[Wu 等 (2026)](../reference/references.md#wu2026torchnep)）的铜镍相图，每个成分 2048 个原子。自由能用同一模型在 LAMMPS 中计算。在填色的透镜形区域以下，合金在所有成分下都是固溶体，与实验一致。这个模型中两种元素的熔化温度都低于实验值：铜为 1220 K，实验为 1358 K；镍为 1590 K，实验为 1728 K。*

## 怎样看相图 { #reading-the-diagram }

上面的线是液相线，在它以上合金全部为液体。下面的线是固相线，在它以下合金全部为固体。在两者之间的透镜形区域内，成分不同的液体和晶体共存。它们的成分是该温度下连接线的两个端点，各自的量由杠杆定则得到。例如，最宽的连接线在 1435 K。在那里，含 40 % Ni 的合金约一半是含 35.5 % Ni 的液体，一半是含 44.8 % Ni 的晶体。

单一元素在固定压强下只在一个温度熔化，因此两条线在纯元素处相交。合金多了成分这个变量，所以它的两相在一段温度范围内共存。

## 参数 { #parameters }

`binary_phase_diagram(phases, temperatures, *, elements=("A", "B"), points=1001, degree=4)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `phases` | 映射 | | | 每个相的名称，对应一个从第二种元素的分数到该处自由能的映射。自由能是 [`FreeEnergyResult`](free-energy.md#results)，或一对数组：(T,) 温度，单位 K，和 (T,) 自由能，单位 eV/原子 |
| `temperatures` | array_like | | K | 相图的温度 |
| `elements` | 2 个 str | `("A", "B")` | | 元素的名称，用于标注 |
| `points` | int32 | 1001 |  | 从 0 到 1 取多少个分数，至少 3 个 |
| `degree` | int32 | 4 |  | 以分数为变量的多项式的最高次数 |

**化合物和固溶体、溶液。** 只有一个分数的相是该成分的化合物。有几个分数的相，在最小分数与最大分数之间是可以连续改变成分的固溶体或溶液。在这些分数之间，它的自由能是分数的多项式加上理想混合的自由能。分数 0 和 1 处都必须至少有一个相。

**混合熵。** 给出的自由能必须包含混合熵。[`free_energy`](free-energy.md) 对液体自动包含它，对无规固溶体则需要设置 `mixing=True`。动力学不能在固溶体中产生短程有序，因此不包含短程有序的影响。[`alloy_free_energy`](alloy-phase-boundaries.md) 则包含它。如果只有两个相，那一页还可以直接计算它们之间的边界。

**压强。** 所有自由能必须在相同的压强下。函数不检查这一点。

**温度。** 在自身的温度范围以外，自由能沿最后五个点的拟合直线外推。只在一个温度下给出的自由能取为常数。在这样的温度下，这个相通常已经不如其他相稳定，例如远高于熔点的晶体。

如果要由形成能得到任意多种元素在 0 K 的相图，请使用 [pymatgen](https://pymatgen.org) 的 `PhaseDiagram`。也可以把某一温度下的自由能作为各条目的能量交给它。

## 结果 { #results }

`binary_phase_diagram` 返回 `BinaryPhaseDiagram`。所有数组都只读。

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `elements` | str 的元组 | 两种元素。分数指第二种元素的分数 |
| `phases` | str 的元组 | 各相的名称 |
| `temperatures` | (T,) float64 | 温度，单位 K |
| `fractions` | (X,) float64 | 第二种元素的分数 |
| `stable` | (T, X) int64 | 稳定相在 `phases` 中的索引，两相共存处为 -1 |
| `tie_lines` | `TieLine` 的元组 | 处于平衡的各对相，按温度和分数排列 |
| `phases_at(temperature, fraction)` | str 的元组 | 在相图中最接近的温度下，稳定的一个或两个相 |

`TieLine` 包含 `temperature`（单位 K）、两个相的名称 `first` 和 `second`，以及它们的分数 `first_fraction` 和 `second_fraction`。第一个相的分数较小。同一固溶体或溶液分离为两种成分时，两个名称相同。

`plot.phase_diagram(result, *, ax=None, labels=True)` 绘制连接线的端点随温度的变化。它把每个相的名称写在只有该相稳定的区域中间。

## 错误 { #errors }

以下情况 `binary_phase_diagram` 抛出 `InvalidParameter`：

- 没有相，或某个相没有自由能；
- 某个分数不在 0 到 1 之间，或分数 0 或 1 处没有任何相；
- 某个自由能不是每个温度对应一个值；
- `temperatures`、`points`、`degree` 或 `elements` 无效。

分数不在 0 到 1 之间时，`phases_at` 抛出该异常。

## 定义 { #definition }

设 $G_p(x, T)$ 是相 $p$ 中每个原子的自由能，其中 $x$ 是第二种元素的分数。在每个温度下，把所有 $G_p(x, T)$ 对 $x$ 作图，位于下凸包上的相就是稳定相。凸包上两点之间的直线段是一条连接线，它的两个相中，两种元素的化学势分别相等。固溶体或溶液的自由能为

$$
G(x, T) = \sum_k a_k(T) x^k + k_B T \left[ x \ln x + (1 - x) \ln (1 - x) \right],
$$

其中 $k_B$ 是 Boltzmann 常数。第二项是理想混合的自由能。第一项是多项式，系数 $a_k(T)$ 在每个温度下由给出的自由能拟合得到。多项式的次数为 `degree`；如果分数的个数减一更小，就取后者。

<!-- translated from 2456a35f666f -->
