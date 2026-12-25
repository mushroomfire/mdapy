# Ackland–Jones 分析

Ackland–Jones 分析根据原子与各个近邻之间的键的夹角，识别它周围的晶体结构。它把 fcc、hcp、bcc 和二十面体原子与其他原子区分开。在 MDAPY 中它是 `AcklandJonesAnalysis` 类：

```python
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.identify import AcklandJonesAnalysis

# 由 5 x 5 x 5 个立方晶胞构成的 bcc 铁
system = build_crystal("bcc", 2.866, elements="Fe", repeat=(5, 5, 5))

result = AcklandJonesAnalysis().compute(system)
result.counts()  # {'other': 0, 'fcc': 0, 'hcp': 0, 'bcc': 250, 'ico': 0}
```

在我们的测试中，bcc 晶体的原子沿每个轴随机位移 0.1 Å，[共近邻分析](cna.md)仍能识别 99.9 % 的原子，Ackland–Jones 分析只能识别 64 %。因此，它主要用来与用过它的工作比较。

下面的例子分析弛豫后的铁多晶：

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
grains = minimize(grains, EAM.zhou(["Fe"]), max_force=0.05).system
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

*短时间弛豫后的五个 bcc 铁晶粒（琥珀色）。晶界上的原子可能是任何类型。大多数是 other（白色），但也有一些是 fcc（蓝色）、hcp（红色）或 ico（绿色），因为这种分析只看每个原子的键与键之间的夹角。*

## 参数 { #parameters }

`AcklandJonesAnalysis()` 没有参数。

`compute(system, *, neighbors=None, progress=None, cancel=None)` 的参数是[所有分析共有的](index.md#parameters)。如果传入近邻列表，它必须包含每个原子的 14 个最近邻。

## 结果 { #results }

`compute` 返回 [`StructureResult`](index.md#results)，类型与[共近邻分析](cna.md#results)相同：`other`、`fcc`、`hcp`、`bcc` 和 `ico`。它的列是 `ackland_jones_structure`。

## 错误 { #errors }

如果近邻列表不属于这个体系，或者没有包含每个原子的 14 个最近邻，`compute` 会抛出 `InvalidParameter`。

## 定义 { #definition }

这种分析取原子的 14 个最近邻。$r_0^2$ 是其中最近的 6 个的距离平方的平均值。$n_0$ 是距离小于 $\sqrt{1.45}\, r_0$ 的近邻数，$n_1$ 是距离小于 $\sqrt{1.55}\, r_0$ 的近邻数。

最近的 $n_0$ 根键两两构成夹角。这些夹角的余弦分到八个区间里，区间的边界是 −1、−0.945、−0.915、−0.755、−0.195、0.195、0.245、0.795 和 1。各区间中的夹角数是 $\chi_0, \dots, \chi_7$。由它们得到与理想结构的偏差：

$$
\begin{aligned}
\delta_\mathrm{bcc} &= \frac{0.35\, \chi_4}{\chi_5 + \chi_6 - \chi_4}, \\
\delta_\mathrm{cp} &= \Big|1 - \frac{\chi_6}{24}\Big|, \\
\delta_\mathrm{fcc} &= \frac{0.61}{6} \big(|\chi_0 + \chi_1 - 6| + \chi_2\big), \\
\delta_\mathrm{hcp} &= \frac{1}{12} \big(|\chi_0 - 3| + |\chi_0 + \chi_1 + \chi_2 + \chi_3 - 9|\big).
\end{aligned}
$$

有四种例外：$\chi_0 = 7$ 时，$\delta_\mathrm{bcc} = 0$；$\chi_0 = 6$ 时，$\delta_\mathrm{fcc} = 0$；$\chi_0 \le 3$ 时，$\delta_\mathrm{hcp} = 0$；$\chi_5 + \chi_6 = \chi_4$ 时，除非 $\chi_0 = 7$，否则原子不是 bcc。

原子的类型由下表中第一个成立的条件决定：

| 条件 | 类型 |
|---|---|
| $\chi_7 > 0$ | `other` |
| $\chi_4 < 3$ | 当 $11 \le n_1 \le 13$ 时为 `ico`，否则为 `other` |
| $\delta_\mathrm{bcc} \le \delta_\mathrm{cp}$ | 当 $n_1 \ge 11$ 时为 `bcc`，否则为 `other` |
| $11 \le n_1 \le 12$ | 当 $\delta_\mathrm{fcc} < \delta_\mathrm{hcp}$ 时为 `fcc`，否则为 `hcp` |
| 其他情况 | `other` |

这些是原始实现的规则，LAMMPS 设 `legacy yes` 时也用这些规则。近邻少于 6 个的原子是 `other`。只有当体系没有周期方向且不到 7 个原子时才会这样。

## 另见 { #see-also }

- LAMMPS 中同样的分析是 [`compute ackland/atom`](https://docs.lammps.org/compute_ackland_atom.html)。

!!! quote "请引用"
    [Ackland and Jones (2006)](../reference/references.md#ackland2006)。

<!-- translated from 832ddbcaf2e2 -->
