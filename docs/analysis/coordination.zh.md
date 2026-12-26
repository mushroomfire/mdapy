# 配位数

原子的配位数是它在截断半径以内有多少个近邻。表面和缺陷处的配位数比晶体内部小；在合金中，按元素分别计数，可以看出哪些元素更喜欢彼此相邻。在 MDAPY 中它是 `CoordinationNumber` 类。所有原子可以用同一个截断半径，也可以为每对元素分别指定截断半径：

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import CoordinationNumber
from mdapy.build import build_crystal

# 由 4 x 4 x 4 个立方晶胞构成的 CsCl 型有序 CuZn 晶体
system = build_crystal("cscl", 2.95, elements=["Cu", "Zn"], repeat=(4, 4, 4))

result = CoordinationNumber(cutoff=3.2).compute(system)
result.coordination  # 每个原子都是 14：8 个异种近邻和 6 个同种近邻
result.partial["Zn"]  # 元素为 Zn 的近邻数
unlike = CoordinationNumber(cutoffs={("Cu", "Zn"): 2.7}).compute(system)
system = system.with_columns(result)  # coordination, coordination_Cu, ...
```

在颗粒上，配位数能显示出晶面、棱和角：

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

*从铜中切出的半径 18 Å 的球，每种近邻数用一种颜色。内部的原子有 12 个近邻，(111) 晶面上的有 9 个，(100) 晶面上的有 8 个。棱和角上的原子有 5 到 7 个。有 10 或 11 个近邻的原子紧挨在表面之下，或者在台阶旁边。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | `None` | Å | 距离小于它的原子是近邻 |
| `cutoffs` | dict，从 (str, str) 到 float64 | `None` | Å | 代替 `cutoff`，为每对元素 `(a, b)` 指定一个截断半径，顺序任意；没有给出的元素对永远不算近邻 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 的参数是[所有分析共有的](index.md#parameters)。如果传入近邻列表，它的截断半径不能小于分析中最大的截断半径。按元素计数和 `cutoffs` 都需要 `element` 列。

## 结果 { #results }

`compute` 返回 `CoordinationResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `coordination` | (N,) int64 | 每个原子的近邻数；它的列是 `coordination` |
| `partial` | dict，从 str 到 (N,) int64 | 每种元素的近邻各有多少个；列是 `coordination_<element>` |

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- `cutoff` 和 `cutoffs` 都没有给出，或者两个都给出了；
- 某个截断半径不为正；
- `cutoffs` 为空，或者其中有未知的元素。

如果近邻列表不合适，`compute` 会抛出 `InvalidParameter`。如果使用了 `cutoffs`，而体系没有 `element` 列，则抛出 `MissingProperty`。

## 定义 { #definition }

原子的近邻，是距离小于截断半径的其他原子和周期镜像，包括这个原子自己的镜像。使用 `cutoffs` 时，截断半径取这两种元素的值。

## 另见 { #see-also }

- OVITO 的 [Coordination analysis](https://docs.ovito.org/reference/pipelines/modifiers/coordination_analysis.html) 做同样的计数。
- LAMMPS 中是 [`compute coord/atom`](https://docs.lammps.org/compute_coord_atom.html)。

<!-- translated from b7b234705820 -->
