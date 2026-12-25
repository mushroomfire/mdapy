# 环统计

`RingStatistics` 找出成键网络（如二氧化硅、非晶硅、碳或冰）中的环：由化学键构成、经过互不相同原子的闭合路径，其中任意两个原子沿网络走都不比沿环走更近，即 Franzblau 的最短路径环。它给出每个环、每种大小的环数，以及每个原子所在的环数。

```python
import numpy as np
from mdapy.analysis import RingStatistics
from mdapy.build import build_crystal
from mdapy.visualization import colormap, render

# 带一个 Stone-Wales 缺陷的石墨烯：一根键转过 90 度
sheet = build_crystal("graphene", 2.46, c=10.0, elements="C", repeat=(8, 8, 1))
x = sheet["positions"].copy()
middle = sheet.box.matrix.sum(axis=0) / 2
first = int(np.argmin(np.linalg.norm(x[:, :2] - middle[:2], axis=1)))
second = int(np.argsort(np.linalg.norm(x - x[first], axis=1))[1])
center = (x[first] + x[second]) / 2
turn = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
x[[first, second]] = center + (x[[first, second]] - center) @ turn.T
defect = sheet.with_columns(positions=x)

rings = RingStatistics(8, cutoff=1.7).compute(defect)
rings.counts  # [0, 0, 0, 0, 0, 2, 60, 2, 0]：两个五元环，两个七元环
rings.atoms[0], rings.sizes[0]  # 第一个环的原子及其大小
defect = defect.with_columns(rings)  # 每个原子所在的环数

mesh, ring = rings.polygons(defect)  # 每个环对应一个扇形三角形组
size = rings.sizes[ring]
named = {f"{n} atoms": colormap([n], "coolwarm", (5, 7))[0] for n in (5, 6, 7)}
render(defect, "images/rings.png", radius=0.35, bonds=1.7, mesh=mesh,
       mesh_color=colormap(size, "coolwarm", (5, 7)), view="top", box=False,
       legend=named, width=860, height=520)  # fmt: skip
```

![Stone–Wales 缺陷的环](images/rings.png)

*带 Stone–Wales 缺陷的石墨烯中的环，按大小着色：转过的键在六元环之间形成两个五元环（蓝色）和两个七元环（红色）。*

## 参数 { #parameters }

`RingStatistics(max_size=8, *, min_size=3, cutoff=None, cutoffs=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `max_size` | int32 | 8 | | 最大的环，至多 36 |
| `min_size` | int32 | 3 | | 最小的环，至少 3 |
| `cutoff` | float64 | `None` | Å | 距离小于它的原子成键 |
| `cutoffs` | dict of (str, str) to float64 | `None` | Å | 每对元素 `(a, b)` 的键长上限，顺序任意；未给出的元素对不成键，同[团簇](clusters.md) |

不给 `cutoff` 或 `cutoffs` 时，化学键取体系[拓扑](../structures/topology.md)中的键（如 LAMMPS data 文件中的键），每根键连接两个原子的最近周期镜像。`compute(system, *, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的参数。耗时随从每个原子出发、长度不超过最大环一半的路径数增长：一千个原子的金刚石中，找大小不超过 12 的环需要十分之一秒。

## 结果 { #results }

返回 `RingResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `atoms` | (M, max_size) int64 | 每个环上按顺序排列的原子，从索引最小的原子开始，朝其两个近邻中索引较小者方向；末尾之后填 -1 |
| `shifts` | (M, max_size, 3) int32 | 环中每个原子相对第一个原子所在的周期镜像，因此 `positions[atoms] + shifts @ box.matrix` 给出完整的环 |
| `sizes` | (M,) int64 | 每个环的原子数 |
| `counts` | (max_size + 1,) int64 | 每种大小的环数 |
| `per_atom` | (N,) int64 | 每个原子所在的环数；对应的列为 `rings` |

环按其第一个原子、其次按大小、再按原子排序。`polygons(system)` 返回环的 `TriangleMesh`（围绕每个环中心的扇形三角形），以及每个三角形所属的环，用于 `render(mesh=..., mesh_color=...)`。

## 错误 { #errors }

大小不是满足 3 ≤ `min_size` ≤ `max_size` ≤ 36 的整数，同时给出 `cutoff` 和 `cutoffs`，或 `cutoffs` 为空时，`RingStatistics` 抛出 `InvalidParameter`；不给截断半径而体系拓扑中没有化学键，或给 `cutoffs` 而体系没有元素列时，`compute` 抛出 `MissingProperty`。

## 定义 { #definition }

环是经过互不相同原子的化学键闭合路径，原子以其周期镜像区分，因此无论盒子多小，绕过周期盒子一圈的路径都不是环。当环上任意两个原子之间在整个网络中最短路径的键数等于沿环较短的键数时，n 原子环是最短路径环：

$$
d(i, j) = \min(|k_i - k_j|,\; n - |k_i - k_j|)
$$

其中 $i$、$j$ 是位于 $n$ 原子环第 $k_i$、$k_j$ 位置的原子，$d(i, j)$ 是网络中两者之间最短路径的键数。有捷径（两个原子之间经网络别处有更短路径）的环实际上是两个较小的环，予以舍弃。当两个原子由若干条长度相同的路径连接时，其中任意两条构成的环都是最短路径环：例如立方体的各个面和绕其体对角线的四个六元环；两个原子由三条长度为三根键的路径连接时，得到三个六原子环。其他定义在这类情形下有所不同：OVITO 的查找环保留其中一部分，而本原环（primitive ring）或强环（strong ring）保留得更少。

每个环从其索引最小的原子出发寻找：从它开始对网络做广度优先搜索（每个周期镜像中的每个原子各为一个节点），给出长度不超过最大环一半的所有最短路径；2k 原子环是到达 k 键远处某原子、且没有其他公共原子的两条这样的路径，2k + 1 原子环是到达 k 键远处某根键两端的两条路径，仅当环上没有任何两个原子之间存在捷径时保留。

## 另见 { #see-also }

- OVITO [Find rings](https://docs.ovito.org/reference/pipelines/modifiers/find_rings.html)。
- [团簇分析](clusters.md)，化学键定义相同。

!!! quote "请引用"
    [Franzblau (1991)](../reference/references.md#franzblau1991)。

<!-- translated from 53a02a016018 -->
