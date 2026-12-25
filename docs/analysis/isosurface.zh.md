# 等值面与体素

`isosurface` 给出盒子上某个网格场穿过某一数值处的曲面，例如沿三个盒子矢量分箱的原子性质：高密度区域、某一元素区域或大应变区域的边界。`voxel_faces` 显示网格本身，即把盒子各面上的网格单元着色。

```python
import numpy as np
from mdapy.analysis import SpatialBinning, isosurface
from mdapy.build import build_crystal
from mdapy.visualization import colormap, render, voxel_faces

# 含十二个半径 8 Å 球形铜析出相的镍
nickel = build_crystal("fcc", 3.55, elements="Ni", repeat=(16, 16, 16))
box = nickel.box
centers = np.random.default_rng(3).random((12, 3))
step = box.to_fractional(nickel["positions"])[:, None, :] - centers
step -= np.round(step)
inside = (np.linalg.norm(step @ box.matrix, axis=-1) < 8).any(axis=1)
alloy = nickel.with_columns(
    element=np.where(inside, "Cu", "Ni"), copper=inside.astype(float)
)

# 14 x 14 x 14 个单元中的铜比例，以及它等于一半处
fraction = SpatialBinning("copper", 14, axes=(0, 1, 2)).compute(alloy)
surface = isosurface(fraction.values, box, 0.5)  # 一个 TriangleMesh
surface.area  # Å²

render(alloy, "images/isosurface.png", atoms=[], mesh=surface, mesh_color="#c8a24a",
       width=600, height=600)  # fmt: skip
faces, values = voxel_faces(fraction.values, box)
render(alloy, "images/voxels.png", atoms=[], mesh=faces,
       mesh_color=colormap(values, "viridis", (0, 1)), width=600, height=600)  # fmt: skip
```

![铜析出相的表面](images/isosurface.png){ width="49%" }
![盒子各面上的铜比例](images/voxels.png){ width="49%" }

*左：铜比例为一半处的曲面，它包裹着析出相，在穿过盒子面处被截断，并从对面移入。右：盒子各面上单元的铜比例，从无（紫色）到全部（黄色），析出相在此处被盒子面切开。*

## 参数 { #parameters }

`isosurface(values, box, level)` 和 `voxel_faces(values, box)`

| 名称 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `values` | (na, nb, nc) float64 | | 网格单元中心处的场值，该网格把盒子沿 a、b、c 分为 na、nb、nc 个单元，例如 `SpatialBinning(..., axes=(0, 1, 2)).compute(system).values` |
| `box` | `Box` | | 被网格划分的盒子 |
| `level` | float64 | 同场 | 曲面上的数值 |

场值必须是有限的：没有原子的分箱中某性质的平均值为 NaN，可用 `np.nan_to_num`，或以总和或密度代替平均值来解决。

## 结果 { #results }

`isosurface` 返回 [`TriangleMesh`](surface-mesh.md#results)，即曲面的三角形，其法向指向数值较低处，即从高于该值的区域内部指向外部；它穿过盒子的周期边界，在非周期的盒子矢量方向上止于最外层单元中心。它的 `area` 是以 Å² 为单位的面积。当场没有穿过该值时，网格为空。

`voxel_faces` 返回盒子六个面的 `TriangleMesh`（每个面上每个单元两个三角形），以及每个三角形所在单元的值；`colormap(values, name, value_range)` 把它们变为颜色，`render(mesh=..., mesh_color=...)` 绘制它们，如同 OVITO 显示体素网格。

## 错误 { #errors }

当场值不是由有限数值构成的三维网格时，两者都抛出 `InvalidParameter`；给定的数值不是有限值时 `isosurface` 也抛出该异常。

## 定义 { #definition }

场的采样点位于单元中心；每八个相邻采样点之间（沿周期盒子矢量时也跨越边界）构成对偶网格的一个立方体。每个立方体切成六个四面体，它们共享从角 (0, 0, 0) 到 (1, 1, 1) 的对角线，相邻立方体切法相同，因此它们的面吻合。高于该值的采样点为内部。在角点部分在内、部分在外的每个四面体中，曲面穿过内外角点之间的每条棱，位置是沿棱线性变化的场等于该值处：当有一个角点单独位于一侧时为一个三角形，当两个角点在内时为两个。相邻四面体在公共棱上共享穿越点，因此曲面是没有缝隙的整体；当高于该值的区域没有触及非周期的盒子面时，曲面是闭合的。与 marching cubes 不同，四面体划分不会出现有歧义的情形。

## 另见 { #see-also }

- [空间分箱](spatial-binning.md)，它给出网格。
- [表面网格](surface-mesh.md)，原子本身构成的固体的表面。
- [渲染](visualization/rendering.md#parameters)。

<!-- translated from 4aeb35a8ee36 -->
