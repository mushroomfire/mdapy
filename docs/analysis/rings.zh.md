# 环统计

在二氧化硅、非晶硅、碳或冰这样的成键网络中，原子会构成环：从一个原子出发，沿着键一个接一个地走，最后回到这个原子的闭合路径。环的大小描述最近邻以外的网络结构。例如，晶体硅和石墨烯中只有六元环，而玻璃中有多种大小的环。

在 MDAPY 中，`RingStatistics` 类找出这些环。它统计 Franzblau 定义的最短路径环：环上任意两个原子，沿整个网络走都不会比沿环走更近。结果包含每一个环、每种大小的环数，以及每个原子在多少个环中：

```python
import numpy as np
from mdapy.analysis import RingStatistics
from mdapy.build import build_crystal
from mdapy.visualization import colormap, render

# 带一个 Stone-Wales 缺陷的石墨烯：一个键转过 90 度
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

mesh, ring = rings.polygons(defect)  # 每个环由一组围绕中心的三角形画成
size = rings.sizes[ring]
named = {f"{n} atoms": colormap([n], "coolwarm", (5, 7))[0] for n in (5, 6, 7)}
render(defect, "images/rings.png", radius=0.35, bonds=1.7, mesh=mesh,
       mesh_color=colormap(size, "coolwarm", (5, 7)), view="top", box=False,
       legend=named, width=860, height=520)  # fmt: skip
```

![Stone–Wales 缺陷的环](images/rings.png)

*带有 Stone–Wales 缺陷的石墨烯中的环，按大小着色。转过的那个键使六元环之间出现两个五元环（蓝色）和两个七元环（红色）。*

## 参数 { #parameters }

`RingStatistics(max_size=8, *, min_size=3, cutoff=None, cutoffs=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `max_size` | int32 | 8 | | 最大的环，最多 36 |
| `min_size` | int32 | 3 | | 最小的环，至少 3 |
| `cutoff` | float64 | `None` | Å | 距离小于它的原子成键 |
| `cutoffs` | dict，从 (str, str) 到 float64 | `None` | Å | 每对元素 `(a, b)` 的键长，顺序任意；没有给出的元素对永远不成键，与[团簇分析](clusters.md)相同 |

如果 `cutoff` 和 `cutoffs` 都不给出，MDAPY 就使用体系的[拓扑](../structures/topology.md)中的键，例如 LAMMPS 的 data 文件中的键。每个键连接它的两个原子最近的周期镜像。

`compute(system, *, progress=None, cancel=None)` 的 `progress` 和 `cancel` 与[所有分析](index.md#parameters)的相同。它不接受近邻列表。

**计算量。** 耗时随路径的数量增加，这里指从每个原子出发、长度不超过最大环一半的路径。对于 1000 个原子的金刚石，用 10 个核时，找出不超过 8 个原子的环约需 0.02 s，不超过 12 个原子的需要零点几秒，不超过 14 个原子的约需 2 s。

## 结果 { #results }

`compute` 返回 `RingResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `atoms` | (M, max_size) int64 | 每个环的原子，沿环排列，从索引最小的原子开始，走向它的两个近邻中索引较小的那个；最后一个原子之后是 -1 |
| `shifts` | (M, max_size, 3) int32 | 环上每个原子相对第一个原子的周期镜像，所以 `positions[atoms] + shifts @ box.matrix` 就是完整的环 |
| `sizes` | (M,) int64 | 每个环的原子数 |
| `counts` | (max_size + 1,) int64 | 每种大小的环数 |
| `per_atom` | (N,) int64 | 每个原子在多少个环中；它的列是 `rings` |

环先按第一个原子排序，再按大小，最后按其他原子排序。

要画出这些环，可以调用 `polygons(system)`。它返回一个 `TriangleMesh`，其中每个环由一组围绕中心的三角形构成，同时返回每个三角形属于哪个环。像例子中那样，把它们传给 `render(mesh=..., mesh_color=...)`。

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- `min_size` 或 `max_size` 不是整数，或者不满足 3 ≤ `min_size` ≤ `max_size` ≤ 36；
- `cutoff` 和 `cutoffs` 两个都给出了；
- 某个截断半径不为正；
- `cutoffs` 为空，或者其中有未知的元素。

如果没有给出截断半径，而体系的拓扑中又没有键，`compute` 会抛出 `MissingProperty`。如果使用了 `cutoffs`，而体系没有 `element` 列，它也抛出该异常。

## 定义 { #definition }

环是由键构成、经过互不相同的原子的闭合路径。一个原子的两个周期镜像算作不同的原子。因此，绕周期性盒子一圈的路径不是环，无论盒子多小。

把 $n$ 个原子的环上的原子沿环编号，原子 $i$ 的位置是 $k_i$。如果对环上任意两个原子 $i$ 和 $j$ 都有

$$
d(i, j) = \min(|k_i - k_j|,\; n - |k_i - k_j|)
$$

这个环就是最短路径环。这里 $d(i, j)$ 是整个网络中两者之间的最短路径有多少个键，右边是沿环的两个方向中较少的键数。如果网络的其他地方有一条连接这两个原子的更短的路径，这条捷径就把环分成两个更小的环，原来的环不计入。

**几条长度相同的路径。** 两个原子之间可以有几条最短路径。其中任意两条，只要没有其他共同的原子，就构成一个最短路径环，前提是其他原子之间也没有捷径。在立方体中，两个相对的顶角相隔三个键；除了六个面以外，立方体还有四个这样的六元环。在我们的测试中，OVITO 找到的环与此相同，只是默认不给出三个原子的环。其他定义，例如本原环（primitive ring）或强环（strong ring），保留的环更少。

**怎样找到环。** MDAPY 从每个环中索引最小的原子出发寻找这个环。从这个原子做广度优先搜索，得到长度不超过最大环一半的所有最短路径。$2k$ 个原子的环由两条路径构成，它们通往同一个原子，这个原子与起点相隔 $k$ 个键。$2k + 1$ 个原子的环也由两条路径构成，它们分别通往一个键的两端，两端与起点都相隔 $k$ 个键。这两条路径不能有其他共同的原子。最后，如果环上任意两个原子之间都没有捷径，MDAPY 就保留这个环。

## 另见 { #see-also }

- [团簇分析](clusters.md)找出由同样的键连在一起的原子。
- OVITO 中同样的分析是 [Find rings](https://docs.ovito.org/reference/pipelines/modifiers/find_rings.html)。

!!! quote "请引用"
    [Franzblau (1991)](../reference/references.md#franzblau1991)。

<!-- translated from 6640d8e73c93 -->
