# 重叠原子

`mdapy.neighbor.find_overlapping` 选出与另一原子距离小于某个值的原子，即结构拼接处发生冲突的原子。默认情况下它选出应删除的原子：尽可能少删，使得不再有距离这么近的原子对。`keep_one=False` 时它选出与其他原子重叠的每个原子，以便查看它们在哪里。

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.neighbor import find_overlapping
from mdapy.transform import affine, combine

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(12, 12, 1))
center = crystal.box.matrix.sum(axis=0) / 2
inside = np.linalg.norm((crystal["positions"] - center)[:, :2], axis=1) < 14
c, s = np.cos(np.radians(25)), np.sin(np.radians(25))
rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
grain = affine(crystal.filter(inside), rotation, center - rotation @ center, box=False)
merged = combine(crystal.filter(~inside), grain)  # 晶粒旋转 25°

too_close = find_overlapping(merged, 2.0)  # 晶粒的 16 个原子
every = find_overlapping(merged, 2.0, keep_one=False)  # 36 个，晶体和晶粒的原子都有
cleaned = merged.filter(~too_close)  # 不再有距离小于 2 Å 的两个原子
```

`find_overlapping` 选出的晶粒原子：

```python
from mdapy.visualization import assign_color, render

grain_atoms = np.arange(len(merged)) >= len(merged) - len(grain)
shown = assign_color(merged, "#9ecae1")
shown = assign_color(shown, "#fdae6b", atoms=grain_atoms)
shown = assign_color(shown, "#d62728", atoms=too_close)
render(shown, "images/overlapping.png", view="top", width=600, height=600)
```

![晶体中一个旋转的晶粒，其中与晶体过近的原子为红色](images/overlapping.png)

*沿 z 方向看到的铜：晶体（蓝色）、其中旋转 25° 的晶粒（橙色），以及晶粒中与晶体某原子距离小于 2 Å 的原子（红色）。*

## 参数 { #parameters }

`find_overlapping(system, distance, *, keep_one=True, molecules=False, atoms=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 原子和盒子 |
| `distance` | float64 | | Å | 距离小于它的两个原子算重叠 |
| `keep_one` | bool | `True` | | 只选出应删除的原子，见下；`False` 选出与其他原子重叠的每个原子 |
| `molecules` | bool | `False` | | 把 `molecule` 列的分子视为整体：同一分子的原子彼此不算重叠，一个分子的原子一起被选中；分子号为 0 的原子单独计 |
| `atoms` | (N,) bool 或索引 | 全部 | | 参与考虑的原子；其余原子既不算重叠，也不会被选中 |

距离跨周期边界度量，使用 MDAPY 的[近邻列表](neighbor.md)；位置重合的原子算重叠。

为使删除尽可能少，与其他原子重叠数最少的原子优先保留，索引小的先于索引大的，每个保留下来的原子删除与它重叠的原子。三个原子排成一行、只有相邻者重叠时，去掉中间那个；一个原子与另外四个彼此不重叠的原子重叠时，去掉这个原子。与自身周期镜像重叠的原子也去掉。对大量原子，找出真正的最少删除数太难，这一规则与之接近。

## 结果 { #results }

每个原子一个值的布尔掩码。`keep_one` 时，删除选中的原子后不再有距离小于 `distance` 的原子对；对彼此都重叠的每一组原子（例如一个原子的多个副本）保留一个，即索引最小的那个。对一串原子，若每个只与下一个的距离小于 `distance`，则隔一个选中一个，两端保留。OVITO 在每组中随机保留一个原子，因此它选出的原子可能与这里不同，但每组中选出的个数相同。

## 错误 { #errors }

当 `atoms` 不是该体系的掩码或索引，以及距离不符合 [`NeighborList.build`](neighbor.md#building) 的要求时，抛出 [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter)。

## 另见 { #see-also }

- OVITO 的 [find overlapping particles](https://docs.ovito.org/reference/pipelines/modifiers/find_overlapping_particles.html)。
- [扩展选区](expand-selection.md)、[选择原子](selecting.md#masks)。

<!-- translated from 56f3aea19331 -->
