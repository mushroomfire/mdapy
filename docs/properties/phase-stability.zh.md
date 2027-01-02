# 0 K 下的相稳定性 { #stability-of-phases-at-0-k }

`phase_stability` 回答的问题是：在 0 K 下，一个合金体系里的哪些化合物彼此之间是稳定的，元素个数不限。你给出各化合物的能量，它返回每个化合物高出下凸包多少、会分解成哪些相，以及稳定相能够存在的化学势范围，后者可以用于计算[缺陷](charged-defects.md)的形成能。两种元素随温度变化的情况见[二元相图](phase-diagram.md)。

## 由结构和势函数计算 { #from-structures-and-a-potential }

先弛豫每个晶体，再把弛豫后的体系交给函数。它从 `element` 列读取元素，从 `info["energy"]` 读取整个晶胞的能量，[`minimize`](../simulation/minimize.md) 会写入这一项。例子使用 Cheng、Ma 和 Sheng 的 Al-Zr-Cu 势函数，请从[作者的页面](https://sites.google.com/site/eampotentials/table/zrcual)下载 `ZrCuAl.lammps.eam`。

<!-- skip-test -->
```python
from mdapy.build import build_crystal, build_from_space_group
from mdapy.calculators import EAM
from mdapy.properties.thermodynamics import phase_stability
from mdapy.simulation import minimize

potential = EAM("ZrCuAl.lammps.eam")
al2cu = build_from_space_group(
    "I4/mcm", ["Cu", "Al"], [(0, 0, 0.25), (0.158, 0.658, 0)], a=6.07, c=4.87
)
cuzr2 = build_from_space_group(
    "I4/mmm", ["Cu", "Zr"], [(0, 0, 0), (0, 0, 1 / 3)], a=3.22, c=11.18
)
crystals = {
    "Al": build_crystal("fcc", 4.05, elements="Al"),
    "Cu": build_crystal("fcc", 3.61, elements="Cu"),
    "Zr": build_crystal("hcp", 3.23, c=5.15, elements="Zr"),
    "Al2Cu": al2cu,
    "AlCu3": build_crystal("d0_3", 5.85, elements=("Cu", "Al")),
    "CuZr": build_crystal("cscl", 3.26, elements=("Cu", "Zr")),
    "CuZr2": cuzr2,
    "Al3Zr": build_crystal("d0_22", 3.9, c=9.0, elements=("Al", "Zr")),
    "Al2Zr": build_crystal("c14", 5.28, c=8.75, elements=("Zr", "Al")),
    "AlZr3": build_crystal("l1_2", 4.39, elements=("Zr", "Al")),
    "Cu2ZrAl": build_crystal("l2_1", 6.22, elements=("Cu", "Zr", "Al")),
}
relaxed = {
    name: minimize(crystal, potential, cell="full", max_stress=0.1).system
    for name, crystal in crystals.items()
}
result = phase_stability(relaxed)
result.table()
```

用这个势函数时，列表里除 Al<sub>3</sub>Zr 外的化合物都在凸包上。Al<sub>3</sub>Zr 比凸包每个原子高 0.022 eV，会分解成 Al 和 Al<sub>2</sub>Zr。这些只是该势函数对这些结构的结果，没有放进列表的结构不会参与比较。使用其他计算器（包括 DFT）时，用 `system.with_info(energy=calculator.compute(system, ("energy",)).energy)` 自己写入能量。

!!! warning

    所有能量必须用同一种方法、同样的设置计算。把不同势函数、泛函或截断能的结果混在一起，得到的凸包没有意义。

## 直接给出能量 { #from-energies }

也可以不传体系，而是传一个二元组：成分，以及这些原子的总能量（eV）。每种元素都需要有自己的纯元素条目。如果手头只有形成能，就把纯元素的能量设为 0。下面用的是上面那次计算经过舍入的形成能：

```python
from mdapy.properties.thermodynamics import phase_stability

# 名称：成分和每个原子的形成能（eV）
known = {
    "Al": ({"Al": 1}, 0.0),
    "Cu": ({"Cu": 1}, 0.0),
    "Zr": ({"Zr": 1}, 0.0),
    "Al2Cu": ({"Al": 2, "Cu": 1}, -0.169),
    "AlCu3": ({"Al": 1, "Cu": 3}, -0.203),
    "CuZr": ({"Cu": 1, "Zr": 1}, -0.137),
    "CuZr2": ({"Cu": 1, "Zr": 2}, -0.095),
    "Al3Zr": ({"Al": 3, "Zr": 1}, -0.323),
    "Al2Zr": ({"Al": 2, "Zr": 1}, -0.459),
    "AlZr3": ({"Al": 1, "Zr": 3}, -0.265),
    "Cu2ZrAl": ({"Al": 1, "Cu": 2, "Zr": 1}, -0.282),
}
entries = {
    name: (composition, energy * sum(composition.values()))
    for name, (composition, energy) in known.items()
}
result = phase_stability(entries)

result.above_hull[result.names.index("Al3Zr")]  # 每个原子 0.021 eV
result.decomposition("Al3Zr")  # 四分之一的原子成为 Al，其余成为 Al2Zr
result.decomposition({"Al": 1, "Cu": 1, "Zr": 1})  # 该成分处的各相
```

两种或三种元素时，可以用 `plot.convex_hull` 画出凸包：

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    plot.convex_hull(result, ax=ax)
    plot.save(fig, "images/phase-stability", formats=("png",))
```

![Al-Cu-Zr 成分三角形，可以平衡共存的相之间有连线](images/phase-stability.png){ width="65%" }

*Al、Cu 和 Zr 的成分三角形。每个黑点是一个稳定相，连线连接可以共存的两个相。彩色的点是位于凸包上方的 Al<sub>3</sub>Zr。*

## 某个相的化学势 { #chemical-potentials-of-a-phase }

一个稳定相只有在没有别的相比它更有利时才能存在。这把各元素的化学势限制在一个区域内，`stability_region` 返回这个区域的顶点。在每个顶点上，该相与那里列出的其他相共存。

```python
region = result.stability_region("Cu2ZrAl")
for potentials, phases in zip(region.relative, region.coexisting):
    print(potentials.round(3), phases)
region.rich("Al")  # Al 最富时的化学势（eV）

with plot.style():
    fig, ax = plot.figure("single")
    plot.stability_region(region, ax=ax)
    plot.save(fig, "images/stability-region", formats=("png",))
```

![Al 和 Zr 化学势平面上 Cu2ZrAl 的稳定区](images/stability-region.png){ width="60%" }

*使 Cu<sub>2</sub>ZrAl 稳定的 Al 和 Zr 化学势（相对于纯元素），Cu 的化学势由这两者确定。每条边上标出越过这条边后会形成的相。*

计算缺陷形成能时，把某个顶点传给 [`defect_formation_energy`](charged-defects.md)，例如 `defect_formation_energy(perfect, defect, e_perfect, e_defect, region.rich("Al"))`，这样化学势与你的能量处于同一标度。研究掺杂时，把掺杂元素的化合物也放进条目里，掺杂元素化学势最高的顶点对应它的固溶极限。

相里不含的元素，其化学势没有下限。区域在 `lowest` 处截断（默认相对纯元素 -10 eV），位于截断处的顶点 `bounded` 为 False。

## 参数 { #parameters }

| 调用 | 含义 |
|---|---|
| `phase_stability(entries)` | `entries` 把每个名称对应到一个带 `element` 和 `info["energy"]`（整个晶胞，eV）的 `System`，或一个二元组：成分（元素到原子数的映射）和这些原子的能量（eV） |
| `result.decomposition(which)` | `which` 是条目名称或一个成分 |
| `result.hull_energy(composition)` | 最优相混合物的形成能（eV/atom） |
| `result.stability_region(name, *, lowest=-10.0)` | `name` 是一个稳定条目，`lowest` 是相对纯元素的化学势（eV） |
| `region.rich(element)` | `element` 化学势最高的顶点 |
| `plot.convex_hull(result, *, ax=None, labels=True, above=None)` | 两种或三种元素。高出凸包超过 `above`（eV/atom）的条目不画 |
| `plot.stability_region(region, *, ax=None, axes=None)` | 三种元素。`axes` 是两个坐标轴对应的元素 |

这里的能量对应 0 K、零压。要在某一温度或压强下比较，请改用自由能或焓，气体的可以由 [`gas_chemical_potential`](insertion.md) 得到。MDAPY 不对 DFT 能量做任何修正，例如 O<sub>2</sub> 分子的修正。

## 结果 { #results }

`phase_stability` 返回 `PhaseStability`。所有数组都是只读的，顺序与条目相同。

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `elements` | tuple of str | 元素，按字母顺序 |
| `names` | tuple of str | 各条目的名称 |
| `fractions` | (M, n) float64 | 各元素的原子分数 |
| `energy` | (M,) float64 | 能量（eV/atom） |
| `references` | (n,) float64 | 每种纯元素的最低能量（eV/atom） |
| `formation_energy` | (M,) float64 | 能量减去纯元素的能量（eV/atom） |
| `above_hull` | (M,) float64 | 凸包上方能量（eV/atom），稳定条目为 0 |
| `without_composition` | (M,) float64 | 相对于去掉该成分后所建凸包的能量（eV/atom），稳定化合物为负值 |
| `stable` | (M,) bool | 条目是否在凸包上。高出凸包不超过 1e-8 eV/atom 的也算 |
| `decompositions` | tuple of dict of str to float64 | 分解得到的稳定相，以及每个相中的原子分数 |
| `table()` | polars.DataFrame | 每个条目一行 |

`without_composition` 也称为分解能（[Bartel 2022](../reference/references.md#bartel2022)）。对纯元素，以及没有稳定条目的成分，它等于 `above_hull`。

`StabilityRegion` 包含以下内容：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `phase`, `phases` | str, tuple of str | 你指定的名称，以及与它成分相同的所有稳定条目 |
| `elements` | tuple of str | 元素 |
| `fractions` | (n,) float64 | 该相的原子分数 |
| `vertices` | (V, n) float64 | 化学势（eV），与输入能量同一标度 |
| `relative` | (V, n) float64 | 相对纯元素的化学势 |
| `coexisting` | tuple of tuple of str | 每个顶点上处于平衡的相 |
| `bounded` | (V,) bool | 相中不含的元素取 `lowest` 处为 False |
| `lowest` | float64 | 对不含元素的截断值（eV） |
| `chemical_potentials` | tuple of dict of str to float64 | 每个顶点一个 |
| `rich(element)` | dict of str to float64 | `element` 最富的顶点。有多个时，按字母顺序依次取其他元素化学势最高者 |

## 错误 { #errors }

没有任何条目，某个条目、成分或能量无效，或者某种元素缺少纯元素条目时，`phase_stability` 抛出 `InvalidParameter`。体系缺少 `element` 列或 `info["energy"]` 时抛出 `MissingProperty`。条目名称不存在或该条目不稳定，`lowest` 不是负数，或它高于整个区域时，`stability_region` 抛出 `InvalidParameter`。元素个数不符时，`plot.convex_hull` 和 `plot.stability_region` 也抛出该异常，这时请用 `table()` 和 `chemical_potentials`。

## 定义 { #definition }

设 $x_i$ 是条目 $i$ 的原子分数，$f_i$ 是其每个原子的形成能。成分 $b$ 处的凸包能量是各条目混合物所能达到的最低能量：

$$
H(b) = \min_{w \ge 0} \sum_j w_j f_j \quad \text{with} \quad \sum_j w_j x_j = b .
$$

凸包上方能量为 $f_i - H(x_i)$。稳定相 $p$ 存在时，相对纯元素的化学势 $\mu$ 满足

$$
x_p \cdot \mu = f_p, \qquad x_q \cdot \mu \le f_q \text{ for every other stable phase } q.
$$

MDAPY 用单纯形法求解第一个问题，用双重描述法求出第二个问题的顶点。由计算能量构建相图的做法源自 [Ong 等 (2008)](../reference/references.md#ong2008)。

<!-- translated from ce7e9c14398b -->
