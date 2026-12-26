# 配位多面体 { #coordination-polyhedra }

许多晶体最容易理解为多面体的堆积，例如钙钛矿中钛周围的氧八面体，或硅酸盐中的四面体。一个原子的配位多面体是它的近邻的凸包。`CoordinationPolyhedra` 把这些多面体构建为一个三角形网格，由 [`render`](rendering.md) 画出，并计算每个多面体的体积。

下面的例子构建并画出 SrTiO₃ 的 TiO₆ 八面体：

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

*重复 3 × 3 × 3 次的 SrTiO₃。TiO₆ 八面体为蓝色，顶点是氧（红色），八面体之间是锶（绿色）。盒子面上的原子周围的八面体是完整的，会伸出盒子。*

要给每个多面体单独着色，请用 `mesh_color` 给出每个三角形的颜色。例如，`colors[octahedra.atoms[octahedra.owners]]` 是每个多面体中心原子的颜色。

## 参数 { #parameters }

`CoordinationPolyhedra(cutoff=None, *, num_neighbors=None, bonds=False)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | | Å | 使用距离小于该值的近邻 |
| `num_neighbors` | int32 | | | 使用这么多个最近邻 |
| `bonds` | bool | `False` | | 使用与每个原子成键的原子，键取自[拓扑](../../structures/topology.md)，与 OVITO 相同 |

三者只给出一个。

`compute(system, *, atoms=None)` 在布尔掩码或索引所选的原子周围构建多面体，默认是全部原子。它用 MDAPY 的[近邻列表](../../structures/neighbor.md)跨过周期边界寻找近邻。每个多面体都是完整的，即使它伸出盒子。位于同一平面的近邻构成一个面，这个面再切成三角形。

## 结果 { #results }

`compute` 返回 `CoordinationPolyhedraResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `mesh` | `TriangleMesh` | 所有多面体的三角形，从外面看是逆时针方向；顶点是近邻的周期镜像中靠近中心原子的那些 |
| `atoms` | (M,) int64 | 每个多面体中心原子的索引 |
| `owners` | (F,) int64 | 每个三角形所属的多面体，是 `atoms` 中的索引 |
| `volumes` | (M,) float64 | 每个多面体的体积（Å³）；近邻少于四个，或都在同一平面时为 0 |

## 错误 { #errors }

如果 `cutoff`、`num_neighbors` 和 `bonds` 不是只给出一个，构造函数会抛出 `InvalidParameter`。如果 `atoms` 不是体系的掩码或索引，`compute` 会抛出该异常；[`NeighborList.build`](../../structures/neighbor.md#building) 抛出它的情况，在这里也一样。如果使用 `bonds` 而体系没有键，则抛出 `MissingProperty`。

<!-- translated from f227e1e22f60 -->
