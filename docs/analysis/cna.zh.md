# 共近邻分析

`CommonNeighborAnalysis` 给出每个原子周围的晶体结构：fcc、hcp、bcc、二十面体或 other。

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.identify import CommonNeighborAnalysis

# 由 4 x 4 x 4 个立方晶胞构成的 fcc 铜
a = 3.615
system = build_crystal("fcc", a, elements="Cu", repeat=(4, 4, 4))

result = CommonNeighborAnalysis().compute(system)  # 自适应
result.counts()  # {'other': 0, 'fcc': 256, 'hcp': 0, 'bcc': 0, 'ico': 0}
system = system.with_columns(result)  # 列 cna_structure

fixed = CommonNeighborAnalysis(cutoff=0.854 * a).compute(system)  # 传统方法
```

在多晶中，不是 fcc 的原子标出晶界：

```python
from mdapy.build import build_crystal, build_polycrystal
from mdapy.visualization import render, write_png

copper = build_crystal("fcc", 3.615, elements="Cu")
grains = build_polycrystal(copper, mp.Box(60.0), 6, seed=4)
structures = CommonNeighborAnalysis().compute(grains)
whole = render(grains, color=structures, width=600, height=600, legend=True)
fcc = structures.structure == 1
boundaries = render(
    grains, atoms=~fcc, color=structures, width=600, height=600, legend=True
)
write_png("images/cna.png", np.hstack([whole, boundaries]))
```

![多晶的共近邻分析](images/cna.png)

*刚构建好的六晶粒铜多晶，按结构着色：fcc 蓝色，other 白色。右：去掉 fcc 原子后的同一体系，剩下晶界网络。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | `None` | Å | 近邻以及近邻之间化学键的截断半径；不给时每个原子有自己的截断半径（自适应分析） |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的参数。给定的近邻列表必须达到截断半径；不给截断半径时，必须包含每个原子的 14 个最近邻。

## 结果 { #results }

返回 [`StructureResult`](index.md#results)，类型为

| 索引 | 名称 | 默认颜色 |
|---|---|---|
| 0 | `other` | 白色 |
| 1 | `fcc` | 浅蓝 |
| 2 | `hcp` | 红色 |
| 3 | `bcc` | 琥珀色 |
| 4 | `ico` | 绿色 |

## 错误 { #errors }

截断半径不为正时，构造函数抛出 `InvalidParameter`；近邻列表不适用时 `compute` 抛出该异常。

## 定义 { #definition }

从原子到其某个近邻的每根键得到一个由三个数组成的标记：两个原子的公共近邻数、这些公共近邻之间的键数，以及这些键构成的最大连通组中的键数。有 12 个近邻的原子，当 12 个标记都是 (4, 2, 1) 时为 fcc，六个 (4, 2, 1) 和六个 (4, 2, 2) 时为 hcp，全部是 (5, 5, 5) 时为二十面体。有 14 个近邻的原子，当八个标记是 (6, 6, 6)、六个是 (4, 4, 4) 时为 bcc。任何其他原子为 `other`。

不给 `cutoff` 时，分析是自适应的：每个原子由其最近邻确定自己的截断半径，因此受应变或高温的任意晶格常数的晶体都无需参数。判断 fcc、hcp 和二十面体有序时，取 12 个最近邻 $r_1 \le \dots \le r_{12}$ 和截断半径

$$
r_c = \frac{1 + \sqrt 2}{2}\, \frac{1}{12} \sum_{j=1}^{12} r_j ,
$$

即 fcc 第一、第二壳层的中间处；不长于 $r_c$ 的近邻以及它们之间的键才计入。当这样得不到 fcc、hcp 或二十面体时，对 bcc 取 14 个最近邻和

$$
r_c = \frac{1 + \sqrt 2}{2}\, \frac{1}{14}
\Big(\frac{2}{\sqrt 3} \sum_{j=1}^{8} r_j + \sum_{j=9}^{14} r_j\Big).
$$

给 `cutoff` 时为传统分析，原子的近邻是距离小于截断半径的原子，且原子必须恰好有 12 或 14 个近邻；近邻之间的键由同一截断半径判定。对晶格常数 $a$，位于 fcc 第一、第二壳层之间的截断半径为 $0.854\,a$；bcc 的 14 个近邻是其前两个壳层，位于第二、第三壳层之间的截断半径为 $1.207\,a$。

在没有周期方向且原子数少于 15 的体系中，每个原子的近邻是所有其他原子。

## 另见 { #see-also }

- LAMMPS [`compute cna/atom`](https://docs.lammps.org/compute_cna_atom.html)，传统分析。

!!! quote "请引用"
    [Honeycutt and Andersen (1987)](../reference/references.md#honeycutt1987) 和 [Faken and Jónsson (1994)](../reference/references.md#faken1994)；自适应分析另引 [Stukowski (2012)](../reference/references.md#stukowski2012)。

<!-- translated from eb8919d4a3a5 -->
