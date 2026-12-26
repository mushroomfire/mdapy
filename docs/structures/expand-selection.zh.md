# 扩展选区

`mdapy.neighbor.expand_selection` 把所选原子的近邻也选进来，和 OVITO 的 expand selection 修改器一样。近邻可以是截断半径以内的原子，可以是固定个数的最近原子，也可以是和所选原子成键的原子。这一步可以重复，从而选到近邻的近邻。

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.neighbor import expand_selection

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))
center = [int(np.argmin(np.linalg.norm(crystal["positions"] - 10.8, axis=1)))]
first = expand_selection(crystal, center, cutoff=3.0)  # 该原子及其 12 个近邻
second = expand_selection(crystal, center, cutoff=3.0, iterations=2)  # 55 个原子
nearest = expand_selection(crystal, center, num_neighbors=12)  # 同样的 13 个
upper = expand_selection(crystal, crystal["positions"][:, 2] > 15, cutoff=3.0)  # 掩码
```

下面把晶体剖开，显示中间一个原子周围的两个壳层：

```python
from mdapy.visualization import render

shell = np.zeros(len(crystal), dtype=np.int32)  # 0：其他原子
shell[second] = 1
shell[first] = 2
shell[center] = 3
colors = np.array(
    [
        [0.86, 0.86, 0.86],  # 其他
        [0.55, 0.63, 0.80],  # 第二壳层
        [0.40, 0.76, 0.65],  # 第一壳层
        [0.84, 0.15, 0.16],  # 该原子
    ]
)
lower = crystal["positions"][:, 2] < 10.9
render(
    crystal.filter(lower),
    "images/expand-selection.png",
    color=colors[shell[lower]],
    view="top",
    width=900,
    height=600,
    legend=dict(zip(["others", "second shell", "first shell", "the atom"], colors)),
)
```

![一个原子周围的两个壳层](images/expand-selection.png)

*晶体的下半部分，从上方看，剖面通过中间的原子（红色）。它周围是最近邻（绿色）和第二步加入的原子（蓝色）。*

## 参数 { #parameters }

`expand_selection(system, atoms, *, cutoff=None, num_neighbors=None, bonds=False, iterations=1)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 原子和盒子 |
| `atoms` | (N,) bool 或索引 | | | 从哪些原子开始 |
| `cutoff` | float64 | | Å | 如果一个原子与某个所选原子的距离小于这个值，就加入它 |
| `num_neighbors` | int32 | | | 每个所选原子加入这么多个最近邻 |
| `bonds` | bool | `False` | | 加入通过[拓扑](topology.md)中的键与所选原子相连的原子 |
| `iterations` | int32 | 1 | | 选区扩大多少次。每次都加入目前所有选中原子的近邻。为 0 时，选区不变 |

`cutoff`、`num_neighbors` 和 `bonds` 必须给一个，而且只能给一个。用前两个时，也会跨过周期边界寻找近邻，和[近邻列表](neighbor.md)一样。

## 结果 { #results }

这个函数返回一个布尔掩码，每个原子一个值，原来选中的和新加入的原子都为真。

使用 `num_neighbors` 时，一个原子必须是某个所选原子的最近邻之一，才会加入。如果只是某个所选原子是它的最近邻之一，它不会加入。OVITO 也是这样。

## 错误 { #errors }

遇到下面的情况，`expand_selection` 会抛出 [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter)：

- `cutoff`、`num_neighbors` 和 `bonds` 不是正好给了一个；
- `iterations` 为负，或者不是整数；
- `atoms` 不是这个体系的掩码或原子索引；
- [`NeighborList.build`](neighbor.md#building) 不接受给定的截断半径或近邻数。

如果设置了 `bonds` 而体系没有化学键，会抛出 [`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty)。

## 另见 { #see-also }

- OVITO 对应的修改器是 [expand selection](https://www.ovito.org/manual/reference/pipelines/modifiers/expand_selection.html)。
- [选择与排序原子](selecting.md)介绍怎样作最初的选择。

<!-- translated from be07cffb4527 -->
