# 等值面与体素

等值面是场等于某个给定值的曲面，这个值就是等值面的值（level）。它显示的是单个原子显示不出的区域形状，例如高密度的区域、某一元素富集的区域或大应变的区域。场定义在盒子的网格上，例如把原子的某个性质在沿三个盒子矢量划分的区间中取平均。

在 MDAPY 中，函数 `isosurface` 计算这个曲面。函数 `voxel_faces` 显示网格本身，把它画成盒子各面上的彩色单元。下面的例子由局部的铜含量找出镍中的铜析出相：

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
![盒子各面上的铜含量](images/voxels.png){ width="49%" }

*左：铜含量为一半处的曲面，它包围析出相。曲面穿过盒子的面时在那里切断，再从对面继续。右：盒子各面上单元的铜含量，从纯镍（紫色）到纯铜（黄色），黄色处是盒子的面切过析出相的地方。*

## 参数 { #parameters }

`isosurface(values, box, level)` 和 `voxel_faces(values, box)`

| 名称 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `values` | (na, nb, nc) float64 | | 场在网格单元中心处的值。网格把盒子沿 a、b 和 c 分成 na、nb 和 nc 个单元，例如 `SpatialBinning(..., axes=(0, 1, 2)).compute(system).values` |
| `box` | `Box` | | 网格所划分的盒子 |
| `level` | float64 | 与场相同 | 曲面上场的值 |

这些值必须是有限的。如果某个区间中没有原子，性质的平均值就是 NaN。请用 `np.nan_to_num` 替换它，或者用总和或密度代替平均值。

## 结果 { #results }

`isosurface` 返回 [`TriangleMesh`](surface-mesh.md#results)，包含曲面的三角形。法向指向值较低的一侧，即从高于这个值的区域指向外面。曲面跨过盒子的周期边界继续延伸。沿非周期的盒子矢量，它止于最外层单元的中心。属性 `area` 是面积（Å²）。如果场没有穿过这个值，网格就是空的。

`voxel_faces` 返回两个对象：一个是盒子六个面的 `TriangleMesh`，每个面上的每个单元有两个三角形；另一个是每个三角形所在单元的值。`colormap(values, name, value_range)` 把这些值转换为颜色，`render(mesh=..., mesh_color=...)` 画出这些面，与 OVITO 显示体素网格的方式相同。

## 错误 { #errors }

如果给出的值不是由有限数值组成的三维网格，两个函数都会抛出 `InvalidParameter`。如果等值面的值不是有限的，`isosurface` 也会抛出该异常。

## 定义 { #definition }

所用的方法是 marching tetrahedra：

1. **对偶网格。** 场的值位于各单元的中心。八个相邻的中心是对偶网格中一个立方体的顶点。沿周期性的盒子矢量，也有跨过边界的立方体。
2. **四面体。** 每个立方体切成六个四面体，它们共用从顶点 (0, 0, 0) 到 (1, 1, 1) 的对角线。相邻的立方体切法相同，所以它们的面彼此吻合。
3. **交点。** 场高于等值面的值的顶点在内部。如果一个四面体内外两侧都有顶点，那么曲面穿过每条连接内外顶点的棱，交点是沿棱线性变化的场等于这个值的地方。一侧只有一个顶点时，得到一个三角形；两个顶点在内部时，得到两个三角形。

相邻的四面体共用公共棱上的交点，所以曲面没有缝隙。只要高于这个值的区域没有到达盒子的非周期面，曲面就是闭合的。与 marching cubes 的立方体不同，四面体没有歧义的情况。

## 另见 { #see-also }

- [空间分箱](spatial-binning.md)计算这些网格。
- [表面网格](surface-mesh.md)找出由原子构成的固体的表面。
- [渲染](visualization/rendering.md#parameters)说明怎样画网格。

<!-- translated from ec441543a389 -->
