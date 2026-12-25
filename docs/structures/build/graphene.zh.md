# 晶界上的石墨烯

`add_graphene` 在多晶的晶界上放置石墨烯，多晶由 [`build_polycrystal`](polycrystals.md) 构建。它用一层或多层石墨烯覆盖晶粒之间的面，可以覆盖所有的面，也可以只覆盖一部分。

```python
from mdapy.build import add_graphene, build_crystal, build_polycrystal

copper = build_polycrystal(build_crystal("fcc", 3.615, elements="Cu"), 60.0, 6, seed=1)
composite = add_graphene(copper, layers=2, coverage=0.6, seed=2)
composite.table["element"].value_counts()  # Cu 和 C
```

下一个例子比较三种情况：每个晶界上一层，每个晶界上两层，以及一半的晶界面积上一层。它画出 10 Å 厚的切片，并用[多面体模板匹配](../../analysis/ptm.md)给原子着色，这种方法也能识别石墨烯：

```python
import numpy as np
from mdapy.identify import PolyhedralTemplateMatching
from mdapy.visualization import render, write_png

ptm = PolyhedralTemplateMatching(("fcc", "hcp", "bcc", "graphene"))
pictures = []
for layers, coverage in ((1, 1.0), (2, 1.0), (1, 0.5)):
    composite = add_graphene(copper, layers=layers, coverage=coverage, seed=2)
    structures = ptm.compute(composite)
    middle = np.abs(composite["positions.y"] - 30.0) < 5.0
    pictures.append(
        render(
            composite,
            atoms=middle,
            color=structures,
            view="front",
            legend=True,
            width=600,
            height=460,
        )
    )
write_png("images/graphene.png", np.hstack(pictures))
```

![铜多晶晶界上的石墨烯](images/graphene.png)

*含有六个晶粒的铜多晶的切片，晶界上有石墨烯：每个晶界上一层（左），两层（中），以及一半的晶界面积上一层（右）。晶粒内部的铜是 fcc，碳是石墨烯，但各片石墨烯边缘的碳显示为“其他”。紧挨着碳的铜也显示为“其他”，因为它们的一些近邻已被删除，好腾出空间。弛豫后，这道间隙就会合上。*

## 参数 { #parameters }

`mdapy.build.add_graphene(polycrystal, *, layers=1, coverage=1.0, clearance=3.0, bond=1.42, spacing=3.35, seed=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `polycrystal` | `System` | | | `build_polycrystal` 构建的多晶，带有 `info["seeds"]` 和 `grain` 列 |
| `layers` | int32 | 1 | | 每个面上的石墨烯层数；各层按 AB 堆垛，以这个面为中心 |
| `coverage` | float64 | 1 | | 要覆盖的晶界面积的比例，从 0 到 1 |
| `clearance` | float64 | 3.0 | Å | 多晶中与某个碳原子的距离小于这个值的原子会被删除；默认值大约是石墨烯与铜之间的距离 |
| `bond` | float64 | 1.42 | Å | 碳–碳键的长度 |
| `spacing` | float64 | 3.35 | Å | 石墨烯层之间的距离 |
| `seed` | int64 或 `numpy.random.Generator` | | | 随机种子，用于选择面和石墨烯的取向 |

这里的面是指两个晶粒的 Voronoi 胞的公共面。每个面上放一片平的石墨烯，它在面内的取向和平移都是随机的，并裁剪成这个面的形状。

- **覆盖率。** 按随机顺序整面整面地覆盖，直到达到 `coverage` 给出的比例。因此，实际覆盖的面积可能比要求的大一些。
- **边缘处的多层石墨烯。** 在两个面相交的地方，不在面正中的层到两个面之间的平分面为止。两个面上的层在那里相接，不会互相穿过。
- **接缝。** 在几个面相交的地方，各片石墨烯之间不成键。如果不同面上的两个碳原子相距不到 0.85 倍键长，就去掉其中一个。

## 结果 { #results }

结果中先是多晶剩下的原子，然后是碳原子，碳原子的 `grain` 是 −1。盒子、拓扑和 `info` 与多晶的相同。

碳原子也有多晶的其他列，填法与 [`combine`](combine.md) 相同：质量是碳的质量，类型是单独的一种，id 从最大的编号往后接着编，其余的列填零。

如果没有覆盖任何面，`add_graphene` 返回多晶本身。`coverage=0` 时，或者多晶只有一个晶粒时，就是这样。

## 错误 { #errors }

- `MissingProperty`：体系没有 `info["seeds"]`，或者没有 `grain` 列。
- `InvalidParameter`：`layers` 小于一，`coverage` 不在 0 到 1 之间，或者某个长度不为正。

<!-- translated from 59cea2596105 -->
