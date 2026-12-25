# Voronoi 分析

`VoronoiAnalysis` 把空间划分成原子的 Voronoi 胞（即离某个原子比离任何其他原子都近的区域），给出每个胞的体积和配位数，需要时还给出它的各个面、Voronoi 指数和作为多面体的形状。

```python
import numpy as np
from mdapy.analysis import VoronoiAnalysis
from mdapy.build import build_crystal

# 由 5 x 5 x 5 个立方晶胞构成的 fcc 晶体，原子位移约 0.05 Å
crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(5, 5, 5))
shake = np.random.default_rng(0).normal(scale=0.05, size=(len(crystal), 3))
system = crystal.with_columns(positions=crystal["positions"] + shake)

voronoi = VoronoiAnalysis(relative_face_threshold=0.01, edge_threshold=0.5)
result = voronoi.compute(system)
result.volume  # Å³，平均为 a³/4 = 11.66
result.coordination  # 每个原子为 12
system = system.with_columns(result)  # voronoi_volume, ..., cavity_radius

# 各个面：每个面对面的原子、面积和棱数
faces = VoronoiAnalysis(relative_face_threshold=0.01, edge_threshold=0.5, faces=True)
result = faces.compute(system)
result.index(6)  # 有 3、4、5、6 条棱的面数：[0, 12, 0, 0]

shapes = VoronoiAnalysis(polyhedra=True).compute(system).polyhedra
shapes.vertices  # Å，每个胞的顶点
```

fcc 和 bcc 中一个原子的胞，连同各面对面的近邻，以及随机堆积原子的胞，按 voro++ 的方式绘制：每个面是经过其顶点的闭合折线，由[渲染器](visualization/rendering.md)画成细管：

```python
import mdapy as mp
from mdapy.build import add_interstitials
from mdapy.visualization import render, write_png


def faces(cells, i):
    """The faces of the cell of atom i, each a closed line through its corners."""
    lines = []
    for f in range(cells.face_offsets[i], cells.face_offsets[i + 1]):
        corners = cells.corners[cells.corner_offsets[f] : cells.corner_offsets[f + 1]]
        lines.append(cells.vertices[np.append(corners, corners[0])])
    return lines


blue, yellow, gray = (0.36, 0.62, 0.82), (0.95, 0.88, 0.52), (0.82, 0.82, 0.82)
look = dict(line_color=blue, box=False, style="shiny", width=600, height=600)
pictures = []
for crystal, reach in (
    (build_crystal("fcc", 3.6, elements="Cu", repeat=(3, 3, 3)), 2.6),
    (build_crystal("bcc", 2.87, elements="Fe", repeat=(4, 4, 4)), 2.9),
):
    cells = VoronoiAnalysis(polyhedra=True).compute(crystal).polyhedra
    middle = crystal.box.matrix.diagonal() / 2
    i = int(np.argmin(np.linalg.norm(crystal["positions"] - middle, axis=1)))
    apart = crystal.box.minimum_image(crystal["positions"] - crystal["positions"][i])
    distance = np.linalg.norm(apart, axis=1)
    pictures.append(
        render(
            crystal,
            atoms=distance < reach,
            color=np.where((distance < 0.1)[:, None], yellow, gray),
            radius=np.where(distance < 0.1, 0.5, 0.3),
            lines=faces(cells, i),
            line_radius=0.07,
            view=[1, 0.6, 0.45],
            **look,
        )
    )

# 随机放置 320 个原子，任意两个不近于 2.3 Å，盒子非周期
empty = mp.System(np.zeros((0, 3)), mp.Box(18.0, pbc=False), elements=[])
packed = add_interstitials(empty, "Ar", 320, min_distance=2.3, seed=3)
cells = VoronoiAnalysis(polyhedra=True).compute(packed).polyhedra
edges = [face for i in range(len(packed)) for face in faces(cells, i)]
pictures.append(
    render(packed, color=yellow, radius=0.9, lines=edges, line_radius=0.14, **look)
)
write_png("images/voronoi.png", np.hstack(pictures))
```

![fcc、bcc 和随机原子的 Voronoi 胞](images/voronoi.png)

*左：fcc 中一个原子的胞，菱形十二面体，12 个面各位于到一个最近邻（灰色）的中点处。中：bcc 中为截角八面体，朝第一近邻的 8 个六边形和朝第二近邻的 6 个正方形。右：非周期盒子中随机堆积的 320 个原子，盒子面封闭了最外层的胞。*

`render(system, polyhedra=cells)` 则把显示出的所有原子的胞画成实体，面按其原子的颜色或按棱数着色；见[渲染](visualization/rendering.md#parameters)。

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `face_threshold` | float64 | 0 | Å² | 面积不超过它的面不计 |
| `relative_face_threshold` | float64 | 0 | | 面积占其胞表面积比例不超过它的面不计；从 0 到小于 1 |
| `edge_threshold` | float64 | 0 | Å | 短于它的棱不计，计入的棱少于三条的面不计 |
| `faces` | bool | `False` | | 同时给出每个胞中计入的面，以及每个面对面的原子、面积和棱数 |
| `polyhedra` | bool | `False` | | 同时给出每个胞的形状 |

不给 `faces` 时，每个胞的面在得出体积和配位数后即被计数并丢弃，因此计算占用的内存不随面数增长：每个原子约 14 个面，保存它们所需内存是结果其余部分的好几倍。

`compute(system, *, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的 `progress` 和 `cancel`，但不接收近邻列表：每个胞的近邻按胞的需要向外搜索。任何两个原子不能位于同一位置。非周期方向由盒子面封闭，需要时向外移到能包含所有原子处。

阈值用于去掉热运动在完美晶体中超过四个胞共享的顶点处（如 fcc）产生的小面和短棱；它们不改变体积、半径和形状。面对面的原子也是一种[近邻列表](../structures/neighbor.md#voronoi-neighbors)，用 `NeighborList.build(system, voronoi=True)` 和相同的阈值构建。

## 结果 { #results }

返回 `VoronoiResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `volume` | (N,) float64 | 每个胞的体积（Å³）；对应的列为 `voronoi_volume` |
| `coordination` | (N,) int64 | 计入的、与其他原子共享的面数；对应的列为 `voronoi_coordination` |
| `radius` | (N,) float64 | 每个原子到其胞最远顶点的距离（Å）；对应的列为 `cavity_radius` |
| `offsets` | (N + 1,) int64 | 原子 `i` 计入的面为 `offsets[i]:offsets[i + 1]`；给 `faces` 时有，否则为 `None` |
| `j` | (F,) `mdapy.index_dtype` | 每个面对面的原子，盒子壁为 −1；给 `faces` 时有 |
| `shifts` | (F, 3) int8 | 该原子的周期镜像；给 `faces` 时有 |
| `areas` | (F,) float64 | 每个面的面积（Å²）；给 `faces` 时有 |
| `edges` | (F,) int32 | 每个面计入的棱数；给 `faces` 时有 |
| `index(largest=8)` | (N, largest − 2) int64 | Voronoi 指数：与其他原子共享的、具有 3、4、…、`largest` 条棱的面数；给 `faces` 时有 |
| `polyhedra` | `VoronoiPolyhedra` or `None` | 胞的形状，给 `polyhedra=True` 时有 |

面像[近邻列表](../structures/neighbor.md)的原子对那样列出：从原子 `i` 到面对面原子的矢量为 `x[j] - x[i] + shifts @ box.matrix`。

盒子壁是紧邻它们的原子的胞的面，在面列表中 `j` = −1，但它们不是近邻：`coordination`、`index` 和 Voronoi 近邻只计与原子共享的面。OVITO 和 LAMMPS 在配位数和 Voronoi 指数中也计入壁，因此对紧邻壁的原子它们的值更大。

`VoronoiPolyhedra` 保存每个胞的每个面（包括不计入的面），使每个胞都是闭合多面体，例如用于绘制：

| 属性 | 类型 | 含义 |
|---|---|---|
| `vertices` | (V, 3) float64 | 胞的顶点（Å），每个胞有自己的一套；胞可能伸出盒子 |
| `vertex_offsets` | (N + 1,) int64 | 原子 `i` 的胞的顶点为 `vertex_offsets[i]:vertex_offsets[i + 1]` |
| `face_offsets` | (N + 1,) int64 | 原子 `i` 的胞的面为 `face_offsets[i]:face_offsets[i + 1]` |
| `corner_offsets` | (F + 1,) int64 | 面 `f` 的角为 `corners[corner_offsets[f]:corner_offsets[f + 1]]` |
| `corners` | (C,) int64 | 每个角对应的顶点，从胞外看为逆时针 |
| `j` | (F,) `mdapy.index_dtype` | 每个面对面的原子，盒子壁为 −1 |
| `areas` | (F,) float64 | 每个面的面积（Å²） |

```python
f = shapes.face_offsets[0]  # 原子 0 的胞的第一个面
loop = shapes.corners[shapes.corner_offsets[f] : shapes.corner_offsets[f + 1]]
polygon = shapes.vertices[loop]  # 按顺序排列的顶点
```

## 错误 { #errors }

阈值为负或 `relative_face_threshold` 为 1 或更大时，构造函数抛出 `InvalidParameter`；两个原子位置相同时 `compute` 抛出该异常，`largest` 小于 3 时 `index` 抛出该异常。

## 定义 { #definition }

位于 $\mathbf r_i$ 的原子 $i$ 的 Voronoi 胞是离它比离任何其他原子或周期镜像都近的点的集合，

$$
V_i = \{\, \mathbf x : \lvert \mathbf x - \mathbf r_i \rvert \le
\lvert \mathbf x - \mathbf r_j - \mathbf s H \rvert
\text{ for every } (j, \mathbf s) \ne (i, \mathbf 0) \,\},
$$

其中 $H$ 是以晶格矢量为行的矩阵，$\mathbf s$ 是三个整数组成的行，表示原子 $j$ 的周期镜像 $\mathbf r_j + \mathbf s H$（非周期方向只能取零），$\mathbf x$ 为胞中的点。它是凸多面体，其面位于到近邻一半处的平面上，或在非周期方向的盒子壁上。当面的面积 $A$ 和棱满足

$$
A > \max(A_\text{min},\; f\, S_i) \quad\text{and}\quad
\#\{\text{edges of length} \ge \ell_\text{min}\} \ge 3 ,
$$

时该面计入，其中 $A_\text{min}$ 为 `face_threshold`，$f$ 为 `relative_face_threshold`，$\ell_\text{min}$ 为 `edge_threshold`，$S_i$ 为胞的表面积（含壁）。配位数是与原子共享的计入面数，Voronoi 指数 $\langle n_3, n_4, n_5, \dots \rangle$ 是其中计入的棱数为 3、4、5、… 的面数。半径即到胞最远顶点的距离，也就是以胞的某顶点为中心、内部没有原子的最大球的半径。

| 晶体 | 胞 | 面 | 体积 |
|---|---|---|---|
| fcc | 菱形十二面体 | 12 个菱形 | $a^3/4$ |
| bcc | 截角八面体 | 6 个正方形，8 个六边形 | $a^3/2$ |
| hcp | 梯形-菱形十二面体 | 12 个四边形 | $\sqrt 2\, a^3 / 2$ |
| 立方金刚石 | | 12 个三角形，4 个六边形 | $a^3/8$ |

!!! quote "请引用"
    [Voronoi (1908)](../reference/references.md#voronoi1908)。

## 另见 { #see-also }

- [团簇连接](voronoi-connections.md)：玻璃中的二十面体如何共享原子。
- OVITO [Voronoi analysis](https://docs.ovito.org/reference/pipelines/modifiers/voronoi_analysis.html)。
- LAMMPS [`compute voronoi/atom`](https://docs.lammps.org/compute_voronoi_atom.html)。

<!-- translated from 3827de02cb0f -->
