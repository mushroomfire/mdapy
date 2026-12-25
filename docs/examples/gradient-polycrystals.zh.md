# 梯度多晶

梯度多晶中晶粒尺寸沿一个方向变化，就像表面经过变形的金属。[`gradient_seeds`](../structures/build/polycrystals.md#gradient-polycrystals) 根据沿某一盒子矢量给出的一组晶粒尺寸，生成供 [`build_polycrystal`](../structures/build/polycrystals.md) 使用的种子点，因此一个列表就能描述任意的尺寸分布曲线。本页先在铜的柱状晶中构建三种分布（这样晶粒容易看清），再构建一个填满盒子的分布。

## 三种分布 { #three-profiles }

`sizes` 中的每一对数值是沿盒子矢量的位置（以 0 到 1 的分数表示）和该处的晶粒尺寸（单位 Å），两点之间线性变化。单侧梯度用两对数值；三对数值可以给出两侧细晶、中间粗晶的分布，每一侧各有自己的梯度。

沿 [110] 的柱状晶中，取向只差一个小角度的晶粒对很少，因此几乎每条晶界都能显示出来：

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

*柱状铜多晶，晶粒内的原子为蓝色，晶界原子为白色。上：左侧细晶，向右逐渐变粗。中：两侧细晶，中间粗晶。下：左侧梯度陡，右侧梯度缓，两端的晶粒尺寸不同。*

## 三维情形 { #in-three-dimensions }

不给 `columns` 时，种子点填满整个盒子，晶粒尺寸指与晶粒体积相同的球的直径：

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

*仅显示晶界原子，z 轴向右：两端晶粒尺寸为 20 Å，晶界密集；中间晶粒尺寸为 50 Å，晶界稀疏。*

## 自由表面 { #free-surfaces }

多晶的盒子是周期性的，因此在盒子两端，最前面的晶粒与最后面的晶粒相接：这适合两端尺寸相同的分布；否则会在细晶和粗晶之间形成一条晶界。若要自由表面，就沿梯度方向把盒子打开：

```python
surfaces = graded.with_box(mp.Box(graded.box.matrix, pbc=(True, True, False)))
```

## 另见 { #see-also }

- [多晶与孪晶](../structures/build/polycrystals.md)。
- [共近邻分析](../analysis/cna.md)和[渲染](../analysis/visualization/rendering.md)。

下一篇：[多晶石墨烯](graphene-polycrystal.md)。

<!-- translated from 8989048bc80a -->
