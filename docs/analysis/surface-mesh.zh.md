# 表面网格

原子是一个个点，但很多问题问的是它们构成的固体：颗粒的表面积、空洞的体积、泡沫的孔隙率。表面网格可以回答这些问题。它是经过最外层原子的三角形网格，把固体与空白区域分开，例如颗粒的外部、平板模型上方的真空，或者晶体中的空洞和孔隙。

在 MDAPY 中它是 `SurfaceMesh` 类，使用 alpha-shape 方法：探针球进不去的空间属于固体。用 `regions=True` 时，它还把固体和空白部分分成连通的区域，找出其中的空洞，并计算每个区域的体积和面积。

下面的例子在铜晶体中挖出三个空洞，并测量它们：

```python
import numpy as np
from mdapy.analysis import SurfaceMesh
from mdapy.build import build_crystal

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(14, 14, 14))
box = crystal.box
keep = np.ones(len(crystal), dtype=bool)
# 半径为 7、5 和 6 Å 的空洞，最后一个位于盒子的一角
for center, radius in [
    ((0.3, 0.3, 0.5), 7.0),
    ((0.7, 0.65, 0.4), 5.0),
    ((0, 0, 0), 6.0),
]:
    away = box.minimum_image(crystal["positions"] - np.array(center) @ box.matrix)
    keep &= np.linalg.norm(away, axis=1) > radius
system = crystal.filter(keep)

result = SurfaceMesh(radius=4.0, regions=True, surface=True).compute(system)
result.area  # Å²，1504：空洞的壁
result.solid_volume  # Å³，盒子 129631 中的 126360
regions = result.regions
voids = regions.voids  # 各面都封闭的空区域：[1, 2, 3]
regions.volume[voids]  # Å³，[1181, 598, 1492]
regions.area[voids]  # Å²，[536, 319, 649]
result.mesh  # TriangleMesh(166 vertices, 320 triangles, periodic)
system = system.with_columns(result)  # surface：位于其上的 166 个原子
```

在非周期性的盒子中，颗粒被外部包围，外部是一个没有尽头的空区域：

```python
from mdapy import Box

block = build_crystal("fcc", 3.615, elements="Cu", repeat=(10, 10, 10))
middle = block.box.matrix.sum(axis=0) / 2
ball = block.filter(np.linalg.norm(block["positions"] - middle, axis=1) < 15)
particle = ball.with_box(Box(block.box.matrix, pbc=False))

outside = SurfaceMesh(regions=True).compute(particle)
outside.regions.exterior  # [True, False]：周围空间，然后是颗粒
outside.regions.volume  # Å³，[inf, 12062]
outside.area  # Å²，2570，经过外层原子中心
```

[渲染器](visualization/rendering.md)画出各个空洞，每个用一种颜色，并画出颗粒平滑前后的表面：

```python
from mdapy.visualization import render, write_png

colors = np.array([(0.84, 0.37, 0.0), (0.0, 0.45, 0.7), (0.0, 0.62, 0.45)])
empty = regions.faces[:, 1]  # 每个三角形外侧的空区域
pictures = [
    render(
        system,
        atoms=np.zeros(len(system), dtype=bool),
        mesh=result.mesh,
        mesh_color=colors[np.searchsorted(voids, empty)],
        width=500,
        height=500,
    )
]
for smoothing in (0, 8):
    mesh = SurfaceMesh(smoothing=smoothing).compute(particle).mesh
    pictures.append(
        render(particle, radius=0.5, mesh=mesh, box=False, width=500, height=500)
    )
write_png("images/surface-mesh.png", np.hstack(pictures))
```

![铜中的空洞和颗粒的表面](images/surface-mesh.png)

*左：三个空洞。位于盒子一角的那个被盒子的面切开，出现在全部八个角上。中：铜颗粒的表面，它经过外层原子的中心；原子画得很小。右：同一表面经过 8 步平滑之后。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `radius` | float64 | 4 | Å | 探针球的半径；它应大于近邻之间的距离，并且必须小于你要寻找的空洞 |
| `smoothing` | int32 | 8 | | 平滑的步数；平滑使网格变得圆滑，不改变各体积 |
| `regions` | bool | `False` | | 同时把固体和空白部分分成连通的区域，并找出空洞 |
| `surface` | bool | `False` | | 同时标记表面上的原子 |

`compute(system, *, progress=None, cancel=None)` 的 `progress` 和 `cancel` 与[其他分析](index.md#parameters)相同，但它不接受近邻列表。任何两个原子都不能位于同一位置。沿非周期方向，盒子外面是空的。

**探针的半径。** 小的探针能进入小的缝隙。如果它小于完美晶体中原子之间最大的缝隙，这些缝隙就算作空的。在 fcc、bcc、hcp 和金刚石结构中，半径大于近邻之间的距离就总是足够的。如果它与空洞一样大，空洞就被填满。

**平滑。** 各区域的体积和面积与平滑无关，网格的面积与平滑有关。

## 结果 { #results }

`compute` 返回 `SurfaceMeshResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `mesh` | `TriangleMesh` | 表面，法向指向固体外面 |
| `atoms` | (V,) int64 | 网格的每个顶点处的原子的索引 |
| `area` | float64 | 表面的面积，单位为 Å² |
| `solid_volume` | float64 | 固体的体积，单位为 Å³ |
| `regions` | `SurfaceRegions` 或 `None` | 各个区域，用 `regions=True` 时才有 |
| `surface` | (N,) bool 或 `None` | 每个原子是否在表面上，用 `surface=True` 时才有；写入 `surface` 列 |

`SurfaceRegions` 描述 R 个区域：

| 属性 | 类型 | 含义 |
|---|---|---|
| `solid` | (R,) bool | 每个区域是否为固体 |
| `volume` | (R,) float64 | 每个区域的体积，单位为 Å³；外部为无穷大 |
| `area` | (R,) float64 | 每个区域周围的表面的面积，单位为 Å² |
| `exterior` | (R,) bool | 该区域是否为原子周围的空白区域，它延续到非周期盒子的外面；有这样的区域时，它是第一个 |
| `periodic` | (R,) bool | 该区域是否跨过周期边界与自身的镜像相连，因而没有尽头，例如平板模型上方的真空 |
| `faces` | (F, 2) int64 | 网格的每个三角形两侧的固体区域和空区域。同一平面内的原子构成的扁平碎片没有体积，不算区域，记为 -1 |
| `voids` | (K,) int64 | 既不是外部、也不是周期性的空区域的索引，它们四面都被固体封闭 |

在周期性的盒子中，各区域的体积之和等于盒子的体积。平板模型上方的真空在 OVITO 中也叫空洞，在这里它是 `periodic` 的，不在 `voids` 中。

### 三角网格 { #triangle-meshes }

`mdapy.analysis.TriangleMesh` 保存任意的三角形网格，也包括跨过周期边界的网格：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `vertices` | (V, 3) float64 | 顶点的位置，单位为 Å |
| `faces` | (F, 3) int64 | 每个三角形的三个顶点，从法向所指的一侧看为逆时针 |
| `shifts` | (F, 3, 3) int8 或 `None` | 每个角的周期镜像：三角形 f 的第 k 个角位于 `vertices[faces[f, k]] + shifts[f, k] @ box.matrix` |
| `box` | `Box` 或 `None` | 周期镜像所用的盒子 |
| `corners()` | (F, 3, 3) float64 | 每个三角形的三个角，单位为 Å，三角形不会被盒子切开 |
| `areas` | (F,) float64 | 每个三角形的面积，单位为 Å² |
| `area` | float64 | 总面积，单位为 Å² |
| `normals` | (F, 3) float64 | 每个三角形的单位法向；没有面积的三角形为零 |
| `pieces()` | (T, 3, 3) float64、(T,) int64 | 在盒子的周期面处切开并移入盒子的三角形，以及每一块所属的三角形的索引 |

`TriangleMesh(vertices, faces, shifts=None, box=None)` 创建一个网格。它与 `Box` 一样，创建后不能修改。`render(system, mesh=...)` 画出网格的 `pieces()`。`mesh_color` 是一种颜色，或每个三角形一种颜色；`mesh_alpha` 是不透明度。

```python
mesh = result.mesh
corners = mesh.corners()  # (F, 3, 3) Å，每个三角形完整
mesh.normals  # (F, 3) 指向固体之外：指向空洞内
pieces, triangle = mesh.pieces()  # 在盒子内，用于在别处绘制
```

## 错误 { #errors }

`radius` 不为正，或者 `smoothing` 不是非负整数时，构造函数抛出 `InvalidParameter`。周期性的盒子太短，使原子在剖分的一个单元中遇到自身的周期镜像时，`compute` 抛出它；请先复制体系。两个原子处于同一位置时也会抛出它。

遇到下面的情况，`TriangleMesh` 会抛出 `InvalidParameter`：

- 某个数组的形状不对；
- 某个顶点不是有限数；
- 某个面引用了不存在的顶点；
- 给出了 `shifts` 而没有给盒子。

## 定义 { #definition }

**固体。** Delaunay 剖分把原子（包括周期镜像）之间的空间分成四面体。通过四面体四个角的球内没有原子。这个球的半径 $R$ 小于探针的半径 $r$ 时，这个四面体是固体，

$$
R < r ,
$$

其他四面体以及剖分以外的空间是空的。固体就是原子的 alpha shape，它的体积是其中各四面体的体积之和。

**表面。** 表面由固体四面体与空四面体之间的面组成，法向指向空的一侧。表面的顶点是其上的原子。当表面的几层经过同一个原子时，例如两个孔隙在一个原子处相接，网格中每一层各有一个顶点。

**区域。** 共面的固体四面体构成一个区域，空的四面体也是这样。与自身的周期镜像相遇的区域没有尽头。只沿一条线相接的孔隙是不同的区域，因为探针不能从中通过。两个空区域的表面沿一条棱相遇时，OVITO 也把它们合并，因此在孔隙很多的固体中，它找到的空区域更少、更大。在随机去掉 30 % 和 50 % 原子的 fcc 中，它找到 28 个和 12 个，MDAPY 找到 38 个和 79 个。

**平滑。** 平滑使每个顶点 $\mathbf x$ 向它沿网格的棱相邻的 $n$ 个顶点的平均位置移动，

$$
\mathbf x \leftarrow \mathbf x + \frac{\lambda}{n} \sum_{k=1}^{n}
(\mathbf x_k - \mathbf x) ,
$$

每一步先用 $\lambda = 0.5$ 做一次，再用 $\mu = 1/(0.1 - 1/\lambda) \approx -0.53$ 代替 $\lambda$ 做一次。这是 Taubin 的方法，系数与 OVITO 相同。它使网格变得圆滑，而不使它收缩。

**完美晶体。** 完美晶体的剖分不是唯一的。例如，四个原子构成的正方形可以沿任一条对角线分成两个三角形。因此 MDAPY 先把原子随机移动至多 $10^{-4}$ Å，每次运行用的都是同样的位移，由它们决定所有这样的情形。无论怎样选择，面积和体积都相同。在 OVITO 作了另一种选择的地方，平滑后的网格可能与它的不同。

!!! quote "请引用"
    [Edelsbrunner 和 Mücke (1994)](../reference/references.md#edelsbrunner1994) 以及 [Stukowski (2014)](../reference/references.md#stukowski2014)；使用平滑时还有 [Taubin (1995)](../reference/references.md#taubin1995)。

## 另见 { #see-also }

- OVITO 中相同的分析是 [Construct surface mesh](https://docs.ovito.org/reference/pipelines/modifiers/construct_surface_mesh.html) 的 alpha-shape 方法。
- [Voronoi 分析](voronoi.md)测量单个原子周围的空白区域。
- [团簇分析](clusters.md)找出成群的原子。

<!-- translated from 8c146c4fc06b -->
