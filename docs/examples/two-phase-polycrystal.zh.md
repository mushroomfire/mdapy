# fcc 与 bcc 晶粒组成的多晶

`build_polycrystal` 用同一种晶体填充每个晶粒。要得到两相晶粒，可用相同的种子点和取向构建两次多晶，每种晶体一次：两者的晶粒完全相同，每个晶粒可以从任一个中选取。本页构建由铜（fcc）和钽（bcc）晶粒组成的纳米复合材料，删除两相相接处距离过近的原子，并用共近邻分析检查每个晶粒。

## 同样的晶粒构建两次 { #the-same-grains-twice }

```python
import numpy as np
import polars as pl
import mdapy as mp
from mdapy.build import build_crystal, build_polycrystal, random_rotations

box = mp.Box(100.0)
grains = 8
seeds = np.random.default_rng(7).random((grains, 3)) * 100.0
rotations = random_rotations(grains, seed=8)

copper = build_crystal("fcc", 3.615, elements="Cu")
tantalum = build_crystal("bcc", 3.303, elements="Ta")
fcc = build_polycrystal(copper, box, seeds, orientations=rotations)
bcc = build_polycrystal(tantalum, box, seeds, orientations=rotations)
```

两者都带有 `grain` 列，编号与种子点一致。从铜多晶中取 0 到 3 号晶粒，其余晶粒取自钽多晶，然后合并两张表：

```python
in_copper = [0, 1, 2, 3]
table = pl.concat(
    [
        fcc.table.filter(pl.col("grain").is_in(in_copper)),
        bcc.table.filter(~pl.col("grain").is_in(in_copper)),
    ]
)
composite = mp.System(table=table, box=fcc.box)
```

## 距离过近的原子 { #atoms-too-close }

在同一个多晶内部，`build_polycrystal` 已经删除了相邻晶粒间距离过近的原子。在铜晶粒与钽晶粒相接处，两种晶体是分别构建的，因此两者的原子可能重叠。像 `build_polycrystal` 那样，用 [`find_overlapping`](../structures/overlapping.md) 删除尽可能少的原子，使任意两个原子的距离不小于铜最近邻距离的 0.7 倍：

```python
from mdapy.neighbor import find_overlapping

too_close = find_overlapping(composite, 0.7 * 3.615 / np.sqrt(2))
composite = composite.filter(~too_close)
too_close.sum(), len(composite)  # 删除 672 个原子，剩 66 678 个
```

## 每个晶粒的结构 { #the-structure-of-each-grain }

共近邻分析能区分 fcc 和 bcc。将结果作为一列附加到体系上，再用 polars 统计每个晶粒中各结构的数目：

```python
from mdapy.identify import CommonNeighborAnalysis

cna = CommonNeighborAnalysis().compute(composite)
labelled = composite.with_columns(cna)
counts = (
    labelled.table.group_by("grain", "element")
    .agg(
        atoms=pl.len(),
        fcc=(pl.col("cna_structure") == 1).mean(),
        bcc=(pl.col("cna_structure") == 3).mean(),
    )
    .sort("grain")
)
print(counts)
```

铜晶粒中 fcc 约占 70 %，钽晶粒中 bcc 约占 70 %；其余是晶界处的原子，它们的近邻与两种结构都不匹配。

## 图像 { #a-picture }

按结构给原子着色，并把盒子切掉一半以查看内部：

```python
from mdapy.visualization import render

front = composite["positions"][:, 0] < 50.0
render(
    composite,
    "images/composite.png",
    atoms=front,
    color=cna,
    width=1200,
    height=900,
    legend=True,
)
render(
    composite,
    "images/composite-elements.png",
    atoms=front,
    width=1200,
    height=900,
    legend=True,
)
```

| 按结构：fcc 为蓝色，bcc 为琥珀色，其他为白色 | 按元素 |
|---|---|
| ![按结构着色的晶粒](images/composite.png) | ![按元素着色的晶粒](images/composite-elements.png) |

做模拟之前，应使用针对这两种元素构造的势函数弛豫该复合材料（见[能量最小化](../simulation/minimize.md)）：两相之间的界面会发生重排，重排程度强烈依赖于势函数。

## 另见 { #see-also }

- [多晶与孪晶](../structures/build/polycrystals.md)和[重叠原子](../structures/overlapping.md)。
- [能量最小化](../simulation/minimize.md)和[共近邻分析](../analysis/cna.md)。
- [渲染](../analysis/visualization/rendering.md)。

下一篇：[六边形排布的柱状晶粒](columnar-polycrystal.md)。

<!-- translated from dbe614f5afb4 -->
