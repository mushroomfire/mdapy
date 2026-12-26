# 配位数

`CoordinationNumber` 统计每个原子在某个截断半径（或每对元素各自的截断半径）内的近邻数，给出总数和按元素分的数目。

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import CoordinationNumber
from mdapy.build import build_crystal

# 由 4 x 4 x 4 个立方晶胞构成的 CsCl 型有序 CuZn 晶体
system = build_crystal("cscl", 2.95, elements=["Cu", "Zn"], repeat=(4, 4, 4))

result = CoordinationNumber(cutoff=3.2).compute(system)
result.coordination  # 每个原子都是 14：8 个异类近邻和 6 个同类近邻
result.partial["Zn"]  # 元素为 Zn 的近邻数
unlike = CoordinationNumber(cutoffs={("Cu", "Zn"): 2.7}).compute(system)
system = system.with_columns(result)  # coordination, coordination_Cu, ...
```

对颗粒而言，配位数显示出晶面、棱和角：

```python
from mdapy.build import build_crystal
from mdapy.visualization import render

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(12, 12, 12))
center = crystal.box.matrix.diagonal() / 2
inside = np.linalg.norm(crystal["positions"] - center, axis=1) < 18.0
particle = crystal.filter(inside).with_box(mp.Box(12 * 3.615, pbc=False))

coordination = CoordinationNumber(cutoff=3.0).compute(particle).coordination
render(particle, "images/coordination.png", color=coordination, colormap="labels",
       box=False, width=800, height=700, legend="coordination")  # fmt: skip
```

![铜颗粒的配位数](images/coordination.png)

*从铜中切出的半径 18 Å 的球，每种近邻数用一种颜色。内部为 12，(111) 面为 9，(100) 面为 8，棱和角上的原子更少。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | `None` | Å | 距离小于它的是近邻 |
| `cutoffs` | dict of (str, str) to float64 | `None` | Å | 代替 `cutoff`：每对元素 `(a, b)` 一个截断半径，顺序任意；未给出的元素对不算近邻 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的参数。给定的近邻列表必须达到最大的截断半径；不给时，近邻在找到的同时即被计数，不保存。分项计数和 `cutoffs` 需要 `element` 列。

## 结果 { #results }

返回 `CoordinationResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `coordination` | (N,) int64 | 每个原子的近邻数；对应的列为 `coordination` |
| `partial` | dict of str to (N,) int64 | 按元素给出的每种元素的近邻数；列名为 `coordination_<element>` |

## 错误 { #errors }

`cutoff` 和 `cutoffs` 没有恰好给出一个、截断半径不为正、元素未知或 `cutoffs` 为空时，构造函数抛出 `InvalidParameter`；近邻列表不适用时 `compute` 抛出该异常，给 `cutoffs` 而没有 `element` 列时抛出 `MissingProperty`。

## 定义 { #definition }

原子的近邻是距离小于其元素对截断半径的其他原子和周期镜像。

## 另见 { #see-also }

- OVITO [Coordination analysis](https://docs.ovito.org/reference/pipelines/modifiers/coordination_analysis.html)。
- LAMMPS [`compute coord/atom`](https://docs.lammps.org/compute_coord_atom.html)。

<!-- translated from c5f229e7a131 -->
