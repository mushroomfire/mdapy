# 重叠原子

把两个结构拼在一起时，总有一些原子靠得太近。`mdapy.neighbor.find_overlapping` 可以把它们找出来。默认情况下，它选出应当删除的原子：数量尽可能少，而剩下的原子两两之间的距离都不小于给定值。使用 `keep_one=False` 时，它选出所有与别的原子靠得太近的原子，可以看出两个结构在哪里重叠。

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

下面画出 `find_overlapping` 在晶粒中选出的原子：

```python
from mdapy.visualization import assign_color, render

grain_atoms = np.arange(len(merged)) >= len(merged) - len(grain)
shown = assign_color(merged, "#9ecae1")
shown = assign_color(shown, "#fdae6b", atoms=grain_atoms)
shown = assign_color(shown, "#d62728", atoms=too_close)
render(shown, "images/overlapping.png", view="top", width=600, height=600)
```

![晶体中一个旋转的晶粒，其中与晶体过近的原子为红色](images/overlapping.png)

*沿 z 方向看到的铜：晶体（蓝色），其中转过 25° 的晶粒（橙色），以及晶粒中离晶体的某个原子不到 2 Å 的原子（红色）。*

## 参数 { #parameters }

`find_overlapping(system, distance, *, keep_one=True, molecules=False, atoms=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 原子和盒子 |
| `distance` | float64 | | Å | 两个原子的距离小于这个值，就算重叠 |
| `keep_one` | bool | `True` | | 是否只选出要删除的原子（见[结果](#results)）。为 `False` 时，选出所有与别的原子重叠的原子 |
| `molecules` | bool | `False` | | 是否保持分子完整。分子由 `molecule` 列给出，同一个分子里的原子不算重叠，而且总是一起选中。分子编号为 0 的原子单独处理 |
| `atoms` | (N,) bool 或索引 | 全部 | | 只考虑这些原子，其他原子一律忽略，也不会选中 |

距离也跨过周期边界计算，和[近邻列表](neighbor.md)一样。位置完全相同的两个原子也算重叠。

## 结果 { #results }

这个函数返回一个布尔掩码，每个原子一个值。

**使用 `keep_one=True` 时**，删除选中的原子之后，不会再有距离小于 `distance` 的原子对。对大体系来说，要找出真正最少的删除数量太费时间，所以 MDAPY 用一个简单的规则来接近它。它依次检查有重叠的原子，重叠数最少的在前，数目相同时索引最小的在前。轮到的原子如果还在，就保留它，并删除与它重叠的原子。与自己的周期镜像重叠的原子总是删除，除非设置了 `molecules`。

几个例子：

- 一组原子全都互相重叠时，例如同一个原子的几个副本，保留索引最小的那个。
- 三个原子排成一行，只有相邻的重叠时，删除中间那个。
- 一个原子与另外四个重叠，而这四个互不重叠时，只删除这一个。
- 在更长的一串原子里，如果只有相邻的重叠，并且沿着这一串依次编号，就删除一半，否则最多删除三分之二。

一组原子全都互相重叠时，OVITO 随机保留一个。所以它选出的原子可能和 MDAPY 不同，但数目一样。另外，OVITO 从不把一个原子和它自己的周期镜像算作重叠。

## 错误 { #errors }

如果 `atoms` 不是这个体系的掩码或原子索引，或者 [`NeighborList.build`](neighbor.md#building) 不接受给定的距离，`find_overlapping` 会抛出 [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter)。如果设置了 `molecules` 而体系没有 `molecule` 列，会抛出 [`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty)。

## 另见 { #see-also }

- OVITO 对应的修改器是 [find overlapping particles](https://docs.ovito.org/reference/pipelines/modifiers/find_overlapping_particles.html)。
- [扩展选区](expand-selection.md)加入所选原子的近邻，[掩码](selecting.md#masks)之间可以互相组合。

<!-- translated from 586755d578d0 -->
