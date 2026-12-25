# 共近邻分析

共近邻分析（CNA）判断每个原子周围是哪种晶体结构：fcc、hcp、bcc、二十面体，或者都不是（“other”）。要在金属里找晶粒、晶界、层错和其他缺陷，通常第一步就是做共近邻分析。在 MDAPY 中用 `CommonNeighborAnalysis` 这个类来做，多数情况下不用设置任何参数：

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

在多晶里，不是 fcc 的原子标出了晶界的位置。下面的例子先画出全部原子，再在旁边只画出不是 fcc 的原子：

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

*由六个晶粒组成的铜多晶，还没有弛豫。左：全部原子，fcc 为蓝色，other 为白色。右：去掉 fcc 原子，只剩下晶界构成的网络。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | `None` | Å | 两个原子相距多远以内算作近邻。不给出时，每个原子各自确定截断半径（自适应分析） |

一般不需要给出 `cutoff`，除非要与使用固定截断半径的程序比较。晶体有应变、温度很高，或者晶格常数取任何值，自适应分析都适用。如果确实要指定截断半径，应该让它落在两个近邻壳层之间。对晶格常数 $a$，可以取：

- fcc 取 $0.854\,a$，在第一和第二壳层之间；
- bcc 取 $1.207\,a$，在第二和第三壳层之间。

`compute(system, *, neighbors=None, progress=None, cancel=None)` 的参数是[所有分析共有的](index.md#parameters)。如果传入近邻列表，它的截断半径不能小于分析用的截断半径；没有指定截断半径时，列表必须包含每个原子的 14 个最近邻。

## 结果 { #results }

`compute` 返回一个 [`StructureResult`](index.md#results)，其中的 `structure` 用下面的编号记录每个原子的结构：

| 编号 | 名称 | 默认颜色 |
|---|---|---|
| 0 | `other` | 白色 |
| 1 | `fcc` | 浅蓝 |
| 2 | `hcp` | 红色 |
| 3 | `bcc` | 琥珀色 |
| 4 | `ico` | 绿色 |

## 错误 { #errors }

如果截断半径不是正数，创建分析对象时会抛出 `InvalidParameter`。如果传入的近邻列表不属于这个体系，或者范围不够，`compute` 会抛出同样的错误。

## 定义 { #definition }

这种分析看的是一个原子的近邻之间怎样成键。两个原子的距离小于截断半径，就算成键。原子与它的每个近邻之间有一根键，每根键用三个数来标记：

1. 这两个原子有多少个共同的近邻；
2. 这些共同近邻之间有多少根键；
3. 这些键中连在一起的最大一组有多少根键。

根据一个原子所有键的标记，就能判断它的结构：

| 结构 | 近邻数 | 标记 |
|---|---:|---|
| fcc | 12 | 12 个 (4, 2, 1) |
| hcp | 12 | 6 个 (4, 2, 1) 和 6 个 (4, 2, 2) |
| 二十面体 | 12 | 12 个 (5, 5, 5) |
| bcc | 14 | 8 个 (6, 6, 6) 和 6 个 (4, 4, 4) |

其他情况都是 `other`。

**给出 `cutoff` 时**，做的是传统分析，距离小于截断半径的原子都是近邻。近邻必须正好是 12 个或 14 个，否则这个原子就是 `other`。

**不给出 `cutoff` 时**，做的是自适应分析，每个原子的截断半径由它到各个最近邻的距离确定。MDAPY 先判断是不是 fcc、hcp 或二十面体，取 12 个最近邻，距离为 $r_1 \le \dots \le r_{12}$，截断半径为

$$
r_c = \frac{1 + \sqrt 2}{2}\, \frac{1}{12} \sum_{j=1}^{12} r_j ,
$$

正好在 fcc 第一和第二壳层的中间。如果这几种结构都不是，MDAPY 再判断是不是 bcc，取 14 个最近邻，也就是 bcc 的前两个壳层，截断半径为

$$
r_c = 1.207\, \frac{1}{14}
\Big(\frac{2}{\sqrt 3} \sum_{j=1}^{8} r_j + \sum_{j=9}^{14} r_j\Big).
$$

系数 1.207 是 $(1 + \sqrt 2)/2$ 的舍入值，与 OVITO 相同。两次判断中，这 12 个或 14 个近邻里的两个原子相距不超过 $r_c$，就算成键。近邻到中心原子本身的距离不作检查。

如果一个小团簇不到 15 个原子，又没有周期方向，每个原子就凑不齐 14 个近邻。这时自适应分析会把其他所有原子都当作近邻。

## 另见 { #see-also }

- LAMMPS 的 [`compute cna/atom`](https://docs.lammps.org/compute_cna_atom.html) 做的是传统分析。

!!! quote "请引用"
    [Honeycutt and Andersen (1987)](../reference/references.md#honeycutt1987) 和 [Faken and Jónsson (1994)](../reference/references.md#faken1994)。使用自适应分析时，还要引用 [Stukowski (2012)](../reference/references.md#stukowski2012)。

<!-- translated from 26c269d3de32 -->
