# Voronoi 分析

一个原子的 Voronoi 胞，是空间中离这个原子比离其他任何原子都近的区域。胞的体积就是这个原子占据的空间。与它隔着面相对的原子是它的近邻，所以不需要截断半径就能得到配位数。各个面分别有几条棱，由此得到 Voronoi 指数，它描述玻璃或液体中原子周围的环境。

在 MDAPY 中它是 `VoronoiAnalysis` 类。它计算每个胞的体积和配位数，还可以按需要给出胞的各个面、Voronoi 指数和多面体形状：

```python
import numpy as np
from mdapy.analysis import VoronoiAnalysis
from mdapy.build import build_crystal

# 由 5 x 5 x 5 个立方晶胞构成的 fcc 晶体，原子偏移约 0.05 Å
crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(5, 5, 5))
shake = np.random.default_rng(0).normal(scale=0.05, size=(len(crystal), 3))
system = crystal.with_columns(positions=crystal["positions"] + shake)

voronoi = VoronoiAnalysis(relative_face_threshold=0.01, edge_threshold=0.5)
result = voronoi.compute(system)
result.volume  # Å³，平均为 a³/4 = 11.66
result.coordination  # 每个原子都是 12
system = system.with_columns(result)  # voronoi_volume, ..., cavity_radius

# 还要给出各个面：面另一侧的原子、面的面积和棱数
faces = VoronoiAnalysis(relative_face_threshold=0.01, edge_threshold=0.5, faces=True)
result = faces.compute(system)
result.index(6)  # 有 3、4、5、6 条棱的面数：[0, 12, 0, 0]

shapes = VoronoiAnalysis(polyhedra=True).compute(system).polyhedra
shapes.vertices  # Å，每个胞的顶点
```

下一个例子画出 fcc 和 bcc 中一个原子的胞和它的近邻，以及随机堆积的原子的胞。每个面画成一条经过各顶点的闭合线，由[渲染器](visualization/rendering.md)画成管：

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

# 随机放置 320 个原子，两两相距不小于 2.3 Å，盒子不是周期性的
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

*左：fcc 原子的胞是菱形十二面体，它的 12 个面分别位于这个原子与 12 个最近邻（灰色）的正中间。中：bcc 原子的胞是截角八面体，8 个六边形朝向第一近邻，6 个正方形朝向第二近邻。右：在非周期性盒子中随机堆积的 320 个原子的胞，外层的胞由盒子的面封闭。*

要把所有原子的胞画成实体，可以用 `render(system, polyhedra=cells)`。面按它所属的原子着色，也可以按棱数着色，见[渲染](visualization/rendering.md#parameters)。

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `face_threshold` | float64 | 0 | Å² | 面积不超过它的面不计入 |
| `relative_face_threshold` | float64 | 0 | | 面积占胞表面积的比例不超过它的面不计入；从 0 到小于 1 |
| `edge_threshold` | float64 | 0 | Å | 比它短的棱不计入；计入的棱少于三条的面也不计入 |
| `faces` | bool | `False` | | 同时给出每个胞中计入的面，以及每个面另一侧的原子、面的面积和棱数 |
| `polyhedra` | bool | `False` | | 同时给出每个胞的形状 |

`compute(system, *, progress=None, cancel=None)` 的 `progress` 和 `cancel` 与[所有分析](index.md#parameters)的相同。它不接受近邻列表，因为它会按每个胞的需要确定搜索近邻的范围。两个原子不能在同一位置。

**非周期性盒子。** 在非周期方向上，胞由盒子的面封闭。如果有原子在盒子之外，这些面会向外移动，直到包含所有原子。

**阈值。** 在 fcc 等一些完美晶体中，有的顶点由四个以上的胞共有。热运动会使这样的顶点分裂，产生小的面和短的棱，它们会被算作多余的近邻。这三个阈值把它们排除在计数之外，但不改变体积、半径和形状。

**内存。** 一个胞约有 14 个面。对于第一个例子中的晶体，存储这些面占用的内存大约是其他结果的十倍。如果体系很大，而且只需要体积和配位数，就不要打开 `faces`。

隔着面相对的原子也可以作为[近邻列表](../structures/neighbor.md#voronoi-neighbors)用于其他分析。用 `NeighborList.build(system, voronoi=True)` 构建这样的列表，阈值与这里的相同。

## 结果 { #results }

`compute` 返回 `VoronoiResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `volume` | (N,) float64 | 每个胞的体积（Å³）；它的列是 `voronoi_volume` |
| `coordination` | (N,) int64 | 与其他原子共有、并且计入的面有多少个；它的列是 `voronoi_coordination` |
| `radius` | (N,) float64 | 每个原子到它的胞最远顶点的距离（Å）；它的列是 `cavity_radius` |
| `offsets` | (N + 1,) int64 | 原子 `i` 计入的面是 `offsets[i]:offsets[i + 1]`；使用 `faces` 时才有，否则为 `None` |
| `j` | (F,) `mdapy.index_dtype` | 每个面另一侧的原子，盒子的壁为 −1；使用 `faces` 时才有 |
| `shifts` | (F, 3) int8 | 该原子的周期镜像；使用 `faces` 时才有 |
| `areas` | (F,) float64 | 每个面的面积（Å²）；使用 `faces` 时才有 |
| `edges` | (F,) int32 | 每个面计入的棱有多少条；使用 `faces` 时才有 |
| `index(largest=8)` | (N, largest − 2) int64 | Voronoi 指数：与其他原子共有的面中，有 3、4、…、`largest` 条棱的各有多少个；使用 `faces` 时才有 |
| `polyhedra` | `VoronoiPolyhedra` 或 `None` | 各个胞的形状，使用 `polyhedra=True` 时才有 |

面的排列方式与[近邻列表](../structures/neighbor.md)中的原子对相同：从原子 `i` 到面另一侧原子的矢量是 `x[j] - x[i] + shifts @ box.matrix`。

**盒子的壁。** 在非周期性盒子中，紧挨着壁的原子有一个面就是壁，它的 `j` = −1。壁不是近邻，所以 `coordination`、`index` 和 Voronoi 近邻只计入与原子共有的面。OVITO 和 LAMMPS 把壁也计入，所以对紧挨着壁的原子，它们的值更大。

使用 `polyhedra=True` 时，结果中还有一个 `VoronoiPolyhedra`。它包含每个胞的每个面，也包括低于阈值的面，所以每个胞都是可以画出来的闭合多面体：

| 属性 | 类型 | 含义 |
|---|---|---|
| `vertices` | (V, 3) float64 | 各个胞的顶点（Å），每个胞有自己的一组；胞可以伸出盒子 |
| `vertex_offsets` | (N + 1,) int64 | 原子 `i` 的胞的顶点是 `vertex_offsets[i]:vertex_offsets[i + 1]` |
| `face_offsets` | (N + 1,) int64 | 原子 `i` 的胞的面是 `face_offsets[i]:face_offsets[i + 1]` |
| `corner_offsets` | (F + 1,) int64 | 面 `f` 的角是 `corners[corner_offsets[f]:corner_offsets[f + 1]]` |
| `corners` | (C,) int64 | 每个角对应的顶点，从胞外看按逆时针排列 |
| `j` | (F,) `mdapy.index_dtype` | 每个面另一侧的原子，盒子的壁为 −1 |
| `areas` | (F,) float64 | 每个面的面积（Å²） |

```python
f = shapes.face_offsets[0]  # 原子 0 的胞的第一个面
loop = shapes.corners[shapes.corner_offsets[f] : shapes.corner_offsets[f + 1]]
polygon = shapes.vertices[loop]  # 它的各个角，按顺序排列
```

## 错误 { #errors }

如果某个阈值为负，或者 `relative_face_threshold` 不小于 1，构造函数会抛出 `InvalidParameter`。如果两个原子在同一位置，`compute` 会抛出该异常。如果计算结果时没有设 `faces=True`，或者 `largest` 小于 3，`index` 会抛出该异常。

## 定义 { #definition }

原子 $i$ 位于 $\mathbf r_i$，它的 Voronoi 胞是离它比离其他任何原子或周期镜像都近的点 $\mathbf x$ 的集合：

$$
V_i = \{\, \mathbf x : \lvert \mathbf x - \mathbf r_i \rvert \le
\lvert \mathbf x - \mathbf r_j - \mathbf s H \rvert
\text{ for every } (j, \mathbf s) \ne (i, \mathbf 0) \,\},
$$

这里 $H$ 是以盒子矢量为行的矩阵，$\mathbf s$ 是由三个整数组成的行，在非周期方向上为零。原子 $j$ 的周期镜像 $\mathbf s$ 位于 $\mathbf r_j + \mathbf s H$。

胞是凸多面体。它的面位于这个原子与各近邻正中间的平面上，在非周期方向上也可能位于盒子的壁上。一个面的面积 $A$ 和它的棱满足下式时，这个面才计入：

$$
A > \max(A_\text{min},\; f\, S_i) \quad\text{and}\quad
\#\{\text{edges of length} \ge \ell_\text{min}\} \ge 3 ,
$$

其中 $A_\text{min}$ 是 `face_threshold`，$f$ 是 `relative_face_threshold`，$\ell_\text{min}$ 是 `edge_threshold`，$S_i$ 是胞的表面积，包括壁。

配位数是计入的面中与原子共有的面有多少个。Voronoi 指数 $\langle n_3, n_4, n_5, \dots \rangle$ 给出这些面中，计入的棱为 3、4、5、… 条的各有多少个。

半径是原子到它的胞最远顶点的距离。以这个顶点为中心、以这个距离为半径的球内没有原子，而且在以胞的各顶点为中心的这类球中，它是最大的。

下面是晶格常数为 $a$ 的完美晶体的胞，hcp 取理想的 c/a：

| 晶体 | 胞 | 面 | 体积 |
|---|---|---|---|
| fcc | 菱形十二面体 | 12 个菱形 | $a^3/4$ |
| bcc | 截角八面体 | 6 个正方形，8 个六边形 | $a^3/2$ |
| hcp | 梯形-菱形十二面体 | 12 个四边形 | $\sqrt 2\, a^3 / 2$ |
| 立方金刚石 | | 12 个三角形，4 个六边形 | $a^3/8$ |

!!! quote "请引用"
    [Voronoi (1908)](../reference/references.md#voronoi1908)。

## 另见 { #see-also }

- [团簇连接](voronoi-connections.md)说明玻璃中的二十面体怎样共有原子。
- OVITO 中同样的分析是 [Voronoi analysis](https://docs.ovito.org/reference/pipelines/modifiers/voronoi_analysis.html)。
- LAMMPS 中是 [`compute voronoi/atom`](https://docs.lammps.org/compute_voronoi_atom.html)。

<!-- translated from 6611bc89129e -->
