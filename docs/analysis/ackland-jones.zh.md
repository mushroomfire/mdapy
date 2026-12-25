# Ackland–Jones 分析

`AcklandJonesAnalysis` 根据每个原子到各近邻的化学键之间夹角的分布，给出其周围的晶体结构：fcc、hcp、bcc、二十面体或 other。

```python
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.identify import AcklandJonesAnalysis

# 由 5 x 5 x 5 个立方晶胞构成的 bcc 铁
system = build_crystal("bcc", 2.866, elements="Fe", repeat=(5, 5, 5))

result = AcklandJonesAnalysis().compute(system)
result.counts()  # {'other': 0, 'fcc': 0, 'hcp': 0, 'bcc': 250, 'ico': 0}
```

用于一个弛豫过的铁多晶：

```python
from mdapy.build import build_crystal, build_polycrystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize
from mdapy.visualization import render

grains = build_polycrystal(
    build_crystal("bcc", 2.866, elements="Fe"),
    mp.Box(50.0),
    5,
    seed=4,
    min_distance=1.6,
)
grains = minimize(grains, EAM.zhou(["Fe"]), max_force=0.05, max_steps=300).system
structures = AcklandJonesAnalysis().compute(grains)
render(
    grains,
    "images/ackland-jones.png",
    color=structures,
    width=800,
    height=600,
    legend=True,
)
```

![铁多晶的 Ackland-Jones 分析](images/ackland-jones.png)

*短时间弛豫后的五个 bcc 铁晶粒（琥珀色）。晶界上的原子可能被判为任意类型，大多是 other（白色），但也有 fcc（蓝色）、hcp（红色）和 ico（绿色）：该分析只看化学键之间的夹角，并不知道晶粒的存在。*

## 参数 { #parameters }

`AcklandJonesAnalysis()` 没有参数。`compute(system, *, neighbors=None, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的参数。给定的近邻列表必须包含每个原子的 14 个最近邻。

## 结果 { #results }

返回 [`StructureResult`](index.md#results)，类型与[共近邻分析](cna.md#results)相同：`other`、`fcc`、`hcp`、`bcc` 和 `ico`。

## 错误 { #errors }

当近邻列表不包含 14 个最近邻时，`compute` 抛出 `InvalidParameter`。

## 定义 { #definition }

该分析取原子的 14 个最近邻。记 $r_0^2$ 为最近 6 个近邻距离平方的平均值，$n_0$ 和 $n_1$ 分别为距离小于 $\sqrt{1.45}\, r_0$ 和 $\sqrt{1.55}\, r_0$ 的近邻数。$n_0$ 根键两两之间夹角的余弦归入八个区间，区间边界为 −1、−0.945、−0.915、−0.755、−0.195、0.195、0.245、0.795 和 1，各区间的计数记为 $\chi_0, \dots, \chi_7$。与理想结构的偏差为

$$
\begin{aligned}
\delta_\mathrm{bcc} &= \frac{0.35\, \chi_4}{\chi_5 + \chi_6 - \chi_4}, \\
\delta_\mathrm{cp} &= \Big|1 - \frac{\chi_6}{24}\Big|, \\
\delta_\mathrm{fcc} &= \frac{0.61}{6} \big(|\chi_0 + \chi_1 - 6| + \chi_2\big), \\
\delta_\mathrm{hcp} &= \frac{1}{12} \big(|\chi_0 - 3| + |\chi_0 + \chi_1 + \chi_2 + \chi_3 - 9|\big),
\end{aligned}
$$

其中，当 $\chi_0 = 7$ 时 $\delta_\mathrm{bcc} = 0$，当 $\chi_0 = 6$ 时 $\delta_\mathrm{fcc} = 0$，当 $\chi_0 \le 3$ 时 $\delta_\mathrm{hcp} = 0$，当 $\chi_5 + \chi_6 = \chi_4$ 时排除 bcc。随后按下表自上而下依次判断原子的类型：

| 条件 | 类型 |
|---|---|
| $\chi_7 > 0$ | `other` |
| $\chi_4 < 3$ | 当 $11 \le n_1 \le 13$ 时为 `ico`，否则为 `other` |
| $\delta_\mathrm{bcc} \le \delta_\mathrm{cp}$ | 当 $n_1 \ge 11$ 时为 `bcc`，否则为 `other` |
| $11 \le n_1 \le 12$ | 当 $\delta_\mathrm{fcc} < \delta_\mathrm{hcp}$ 时为 `fcc`，否则为 `hcp` |
| 其他情况 | `other` |

这些是原始实现的规则，LAMMPS 在 `legacy yes` 时按此运行。近邻少于 6 个的原子记为 `other`，例如没有周期方向且原子数少于 7 的体系。

## 另见 { #see-also }

- LAMMPS [`compute ackland/atom`](https://docs.lammps.org/compute_ackland_atom.html)。

!!! quote "请引用"
    [Ackland and Jones (2006)](../reference/references.md#ackland2006)。

<!-- translated from 79aac9affbca -->
