# 晶界上的石墨烯

`mdapy.build.add_graphene(polycrystal, *, layers=1, coverage=1.0,
clearance=3.0, bond=1.42, spacing=3.35, seed=None)` 在 [`build_polycrystal`](polycrystals.md) 生成的多晶的晶界上放置石墨烯：在两个晶粒之间的每个面上，或其中一部分面上，放一层或多层。

```python
from mdapy.build import add_graphene, build_crystal, build_polycrystal

copper = build_polycrystal(build_crystal("fcc", 3.615, elements="Cu"), 60.0, 6, seed=1)
composite = add_graphene(copper, layers=2, coverage=0.6, seed=2)
composite.table["element"].value_counts()  # Cu 和 C
```

每个晶界一层、两层，以及在一半晶界面积上一层，各自通过 10 Å 厚的切片观察，原子按[多面体模板匹配](../../analysis/ptm.md)着色（它能识别石墨烯）：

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

*带石墨烯的六晶粒铜多晶：每个晶界一层（左）、两层（中），以及一半晶界面积上一层（右）。晶粒内部的铜为 fcc，碳为石墨烯；与碳相邻的铜是“其他”类型，因为为腾出空间移除了它的一些近邻，直到弛豫使间隙闭合。*

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `polycrystal` | `System` | | | `build_polycrystal` 生成的多晶，带 `info["seeds"]` 和 `grain` 列 |
| `layers` | int32 | 1 | | 每个面上石墨烯层数，AB 堆垛并以该面为中心 |
| `coverage` | float64 | 1 | | 晶界面积被覆盖的比例，0 到 1 |
| `clearance` | float64 | 3.0 | Å | 距碳原子小于此值的多晶原子被移除，约为石墨烯到铜的距离 |
| `bond` | float64 | 1.42 | Å | 石墨烯的碳–碳键长 |
| `spacing` | float64 | 3.35 | Å | 石墨烯层间距 |
| `seed` | int64 或 `numpy.random.Generator` | | | 所选面和石墨烯取向的种子 |

两个晶粒之间的每个面（即它们的 Voronoi 胞的公共面）用一片平的石墨烯覆盖一次，石墨烯绕该面法向随机旋转、在面内随机平移，并裁剪到该面的范围；两个面相交处，偏离中面的层终止在两面之间的中分面相交的位置，使两个面上的层在那里相接。`coverage` 小于 1 时，按随机顺序整面覆盖，直到达到该比例的晶界面积。在面相交处，后放面上距先放面碳原子小于 0.85 倍键长的碳原子被略去：各片以边缘相接，不跨片成键。

## 结果 { #results }

先是剩下的多晶原子，然后是碳原子，它们的 `grain` 为 −1；盒子和 `info` 取自多晶。碳原子按 [`combine`](combine.md) 的填充方式获得多晶的其他列：碳的质量、自己的类型、接着编号的 id，其他处为零。没有覆盖任何面时，返回多晶本身。

## 错误 { #errors }

体系没有 `info["seeds"]` 或 `grain` 列时，`add_graphene` 抛出 `MissingProperty`；层数少于一层、覆盖度超出 0 到 1、长度不为正时抛出 `InvalidParameter`。

<!-- translated from 92a266d38915 -->
