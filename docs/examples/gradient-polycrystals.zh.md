# 梯度多晶

在梯度多晶中，晶粒尺寸沿一个方向变化，就像表面经过变形的金属。给出沿某个盒子矢量的一组晶粒尺寸，[`gradient_seeds`](../structures/build/polycrystals.md#gradient-polycrystals) 就为 [`build_polycrystal`](../structures/build/polycrystals.md) 放置相应的种子点。一个列表可以描述任意的尺寸分布。

本页先在柱状铜多晶中构建三种分布，因为其中的晶粒容易看清，再构建一个三维的梯度多晶。

## 三种分布 { #three-profiles }

`sizes` 中的每一对数值是沿盒子矢量的位置（0 到 1 的分数）和该处的晶粒尺寸（单位 Å）。在这些位置之间，尺寸线性变化。两对数值描述从一侧开始的梯度。三对数值描述两侧细晶、中间粗晶的分布，两侧的梯度可以不同。

柱体沿 [110]。绕这个轴，只相差一个小角度的晶粒对很少，因此几乎每条晶界都看得见：

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal, build_polycrystal, gradient_seeds
from mdapy.identify import CommonNeighborAnalysis
from mdapy.visualization import render, write_png

rows = build_crystal(
    "fcc", 3.615, elements="Cu", orientation=[(0, 0, 1), (1, -1, 0), (1, 1, 0)]
)
box = mp.Box([400.0, 120.0, 1.0])
profiles = {
    "one side": [(0, 15), (1, 60)],
    "both sides": [(0, 15), (0.5, 60), (1, 15)],
    "two gradients": [(0, 15), (0.25, 60), (1, 30)],
}
pictures = []
for sizes in profiles.values():
    seeds = gradient_seeds(box, sizes, axis="x", columns="z", seed=1)
    grains = build_polycrystal(rows, box, seeds, seed=1)
    cna = CommonNeighborAnalysis().compute(grains)
    pictures.append(
        render(grains, color=cna, view="top", box=False, width=1200, height=380)
    )
write_png("images/gradient-polycrystals.png", np.vstack(pictures))
```

![三种梯度多晶](images/gradient-polycrystals.png)

*柱状铜多晶：填满晶粒的 fcc 原子为蓝色，晶界原子为白色，少数 hcp 原子为红色。上：晶粒从左到右逐渐变大。中：两侧细晶，中间粗晶。下：左侧梯度陡，右侧梯度缓，两端的晶粒尺寸不同。*

## 三维情形 { #in-three-dimensions }

不使用 `columns` 时，种子点填满整个盒子。这时晶粒尺寸是与晶粒体积相同的球的直径，而在柱状多晶中，它是与晶粒面积相同的圆的直径：

```python
copper = build_crystal("fcc", 3.615, elements="Cu")
box = mp.Box([80.0, 80.0, 240.0])
seeds = gradient_seeds(box, [(0, 20), (0.5, 50), (1, 20)], seed=1)
graded = build_polycrystal(copper, box, seeds, seed=1)
len(seeds), len(graded)  # 103 个晶粒，122207 个原子
cna = CommonNeighborAnalysis().compute(graded)
render(
    graded,
    "images/gradient-3d.png",
    atoms=cna.structure != 1,
    color="white",
    view=(0.25, -1.0, 0.25),
    up=(1.0, 0.0, 0.0),
    width=1200,
    height=500,
)
```

![梯度多晶的晶界](images/gradient-3d.png)

*只显示晶界处的原子，z 向右。两端的晶粒尺寸为 20 Å，晶界密集；中间的晶粒尺寸为 50 Å，晶界稀疏。*

## 自由表面 { #free-surfaces }

多晶的盒子是周期性的，因此一端的晶粒与另一端的晶粒相接。如果分布在两端的尺寸相同，这没有影响；否则细晶与粗晶之间会有一条晶界。如果想要的是自由表面，就取消盒子沿梯度方向的周期性：

```python
surfaces = graded.with_box(mp.Box(graded.box.matrix, pbc=(True, True, False)))
```

## 另见 { #see-also }

- [多晶与孪晶](../structures/build/polycrystals.md)。
- [共近邻分析](../analysis/cna.md)和[渲染](../analysis/visualization/rendering.md)。

下一篇：[多晶石墨烯](graphene-polycrystal.md)。

<!-- translated from edbe0da08eb4 -->
