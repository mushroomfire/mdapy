# 配位多面体 { #coordination-polyhedra }

`CoordinationPolyhedra` 构建某些原子的近邻的凸包，与 OVITO 的配位多面体相同：钙钛矿中钛周围氧的八面体、硅酸盐中的四面体。这些多面体作为一个供 [`render`](rendering.md) 使用的三角形网格给出，并带每个的体积。

```python
import numpy as np
from mdapy.analysis import CoordinationPolyhedra
from mdapy.build import build_crystal
from mdapy.visualization import render

srtio3 = build_crystal(
    "perovskite", 3.905, elements=["Sr", "Ti", "O"], repeat=(3, 3, 3)
)
titanium = np.asarray(srtio3["element"]) == "Ti"
octahedra = CoordinationPolyhedra(2.2).compute(srtio3, atoms=titanium)
octahedra.volumes  # 27 个八面体，4/3 (a/2)³ = 9.92 Å³

# 八面体为蓝色，锶和氧画成小原子
strontium = np.asarray(srtio3["element"]) == "Sr"
render(
    srtio3,
    "images/polyhedra.png",
    atoms=~titanium,
    radius=np.where(strontium, 0.9, 0.45),
    mesh=octahedra.mesh,
    mesh_color="#4f86c6",
    mesh_alpha=0.85,
    view=(-1.0, -0.6, -0.45),
    width=600,
    height=600,
    legend=True,
)
```

![钙钛矿的八面体](images/polyhedra.png)

*SrTiO₃ 重复 3 × 3 × 3 次：TiO₆ 八面体（蓝色）、其顶角的氧（红色）以及它们之间的锶（绿色）。位于盒子面上原子周围的八面体完整地伸出盒外。`mesh_color` 也接受每个三角形一种颜色，如各自所属原子的颜色，`colors[octahedra.atoms[octahedra.owners]]`。*

## 参数 { #parameters }

`CoordinationPolyhedra(cutoff=None, *, num_neighbors=None, bonds=False)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | | Å | 比它近的近邻 |
| `num_neighbors` | int32 | | | 这么多个最近邻 |
| `bonds` | bool | `False` | | 与每个原子成键的原子，按[拓扑](../../structures/topology.md)中的键，与 OVITO 相同 |

三者恰好给一个。`compute(system, *, atoms=None)` 在布尔掩码或索引指定的原子周围构建多面体，默认全部原子。近邻通过 MDAPY 的[近邻列表](../../structures/neighbor.md)跨周期边界查找；每个多面体都围绕其原子完整构建，即使伸出盒外。处于同一平面的近邻构成一个面，再分割成三角形。

## 结果 { #results }

返回 `CoordinationPolyhedraResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `mesh` | `TriangleMesh` | 每个多面体的三角形，从外部看为逆时针；其顶点是紧邻该原子的近邻 |
| `atoms` | (M,) int64 | 每个多面体中心的原子 |
| `owners` | (F,) int64 | 每个三角形所属的多面体，是 `atoms` 中的索引 |
| `volumes` | (M,) float64 | 每个多面体的体积（Å³）；近邻少于四个或共面时为 0 |

## 错误 { #errors }

`cutoff`、`num_neighbors` 和 `bonds` 没有恰好给一个时，`CoordinationPolyhedra` 抛出 `InvalidParameter`；原子不是体系的掩码或索引时，以及 [`NeighborList.build`](../../structures/neighbor.md#building) 拒绝的情况下，`compute` 抛出 `InvalidParameter`；给 `bonds` 但体系没有键时抛出 `MissingProperty`。

<!-- translated from 6b884cba123e -->
