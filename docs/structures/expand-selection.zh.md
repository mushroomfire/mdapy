# 扩展选区

`mdapy.neighbor.expand_selection` 按近邻扩大所选的原子集合：加入距某个选中原子在截断半径内的原子、每个选中原子的最近邻，或与某个选中原子成键的原子，可按要求重复若干次，做法与 OVITO 的 expand selection 修改器相同。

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

中间一个原子周围的两个壳层，剖开显示：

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

*从上方看晶体的下半部分，在中间原子处剖开。*

## 参数 { #parameters }

`expand_selection(system, atoms, *, cutoff=None, num_neighbors=None, bonds=False, iterations=1)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 原子和盒子 |
| `atoms` | (N,) bool 或索引 | | | 选中的原子 |
| `cutoff` | float64 | | Å | 加入距某个选中原子小于此距离的原子 |
| `num_neighbors` | int32 | | | 加入每个选中原子的 `num_neighbors` 个最近邻 |
| `bonds` | bool | `False` | | 按[拓扑](topology.md)中的键，加入与某个选中原子成键的原子 |
| `iterations` | int32 | 1 | | 选区扩大的次数，每次加入当前所有选中原子的近邻；0 表示保持不变 |

`cutoff`、`num_neighbors` 和 `bonds` 三者恰好给一个。近邻跨周期边界查找，使用 MDAPY 的[近邻列表](neighbor.md)。

## 结果 { #results }

每个原子一个值的布尔掩码：原来选中的原子和加入的原子。用 `num_neighbors` 时，一个原子当它是某个选中原子的最近邻之一时加入，反过来则不算，与 OVITO 相同。某一步没有加入任何原子时，选区即提前停止扩大。

## 错误 { #errors }

当 `cutoff`、`num_neighbors` 和 `bonds` 没有恰好给一个，`iterations` 不是整数或为负，`atoms` 不是该体系的掩码或索引，以及截断半径和近邻数不符合 [`NeighborList.build`](neighbor.md#building) 的要求时，`expand_selection` 抛出 [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter)；给 `bonds` 而体系没有键时抛出 [`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty)。

## 另见 { #see-also }

- OVITO 的 [expand selection](https://www.ovito.org/manual/reference/pipelines/modifiers/expand_selection.html)。
- [选择与排序原子](selecting.md)。

<!-- translated from 5bd36ad2c619 -->
