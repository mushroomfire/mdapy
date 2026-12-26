# 表面网格

`SurfaceMesh` 找出原子所构成固体的表面：颗粒的外表面、平板模型的两个面、晶体中空洞和孔隙的壁。表面是经过外层原子的三角形网格，用 alpha-shape 方法求得：探针球进不去的空间是固体。给 `regions=True` 时，还把固体和空的空间分成连通区域（其中包括空洞），并给出每个区域的体积和面积。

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

非周期盒子中的颗粒被外部区域包围，这是一个无边界的空区域：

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

各空洞分别着色，颗粒的原始和平滑后表面，由[渲染器](visualization/rendering.md)绘制：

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

*左：三个空洞；位于盒子一角的那个被盒子面切开，在全部八个角上可见。中：铜颗粒经过外层原子中心的表面，原子画得很小。右：同一表面经过 8 步平滑。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `radius` | float64 | 4 | Å | 探针球半径；大于近邻间距、小于要寻找的空洞 |
| `smoothing` | int32 | 8 | | 网格平滑步数，使其形状变圆滑而体积保持不变 |
| `regions` | bool | `False` | | 同时把固体和空的空间分成区域，并找出空洞 |
| `surface` | bool | `False` | | 同时标记表面上的原子 |

`compute(system, *, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的 `progress` 和 `cancel`，但不接收近邻列表。任何两个原子不能位于同一位置。非周期盒子之外是空的空间。

较小的探针能钻进较小的缝隙：小于近邻间距的探针会把晶体原子之间的缝隙看作空的，大到空洞那样的探针则会把空洞填满。区域的体积和面积与平滑无关；网格的面积与之有关。

## 结果 { #results }

返回 `SurfaceMeshResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `mesh` | `TriangleMesh` | 表面，其法向指向固体之外 |
| `atoms` | (V,) int64 | 网格每个顶点处的原子 |
| `area` | float64 | 表面面积（Å²） |
| `solid_volume` | float64 | 固体体积（Å³） |
| `regions` | `SurfaceRegions` or `None` | 区域，给 `regions=True` 时有 |
| `surface` | (N,) bool or `None` | 每个原子是否在表面上，给 `surface=True` 时有；对应的列为 `surface` |

`SurfaceRegions`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `solid` | (R,) bool | 每个区域是否为固体 |
| `volume` | (R,) float64 | 每个区域的体积（Å³）；外部区域为无穷大 |
| `area` | (R,) float64 | 每个区域周围的表面面积（Å²） |
| `exterior` | (R,) bool | 该区域是否为非周期盒子之外、原子周围的空空间；存在时为第一个区域 |
| `periodic` | (R,) bool | 该区域是否跨过周期边界进入自身的镜像、无边界地延伸，如平板模型上方的真空 |
| `faces` | (F, 2) int64 | 网格每个三角形两侧的固体区域和空区域；由同一平面内原子构成的扁平碎片没有体积，不算区域，记为 -1 |
| `voids` | (K,) int64 | 既不是外部也不是周期性的空区域：各面都被固体封闭 |

周期盒子中各区域的体积相加等于盒子体积。OVITO 把平板模型上方的真空也称作空洞；这里它是 `periodic` 的，不在 `voids` 之中。

### 三角网格 { #triangle-meshes }

`TriangleMesh`（也是 `mdapy.analysis.TriangleMesh`）可保存任意三角形网格，包括跨周期边界的：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `vertices` | (V, 3) float64 | 顶点位置（Å） |
| `faces` | (F, 3) int64 | 每个三角形的顶点，从法向所指一侧看为逆时针 |
| `shifts` | (F, 3, 3) int8 or `None` | 每个角的周期镜像：三角形 f 的第 k 个角位于 `vertices[faces[f, k]] + shifts[f, k] @ box.matrix` |
| `box` | `Box` or `None` | 周期镜像所用的盒子 |
| `corners()` | (F, 3, 3) float64 | 每个三角形的角点（Å），每个三角形都完整 |
| `areas` | (F,) float64 | 每个三角形的面积（Å²） |
| `area` | float64 | 面积之和 |
| `normals` | (F, 3) float64 | 每个三角形的单位法向，无面积者为零 |
| `pieces()` | (T, 3, 3) float64, (T,) int64 | 在盒子周期面处切开并移入盒内的三角形，以及每一片所属的三角形 |

`TriangleMesh(vertices, faces, shifts=None, box=None)` 创建一个网格；与 `Box` 一样不可修改。`render(system, mesh=...)` 按其 `pieces()` 绘制它，`mesh_color` 为一种颜色或每个三角形一种，`mesh_alpha` 为不透明度。

```python
mesh = result.mesh
corners = mesh.corners()  # (F, 3, 3) Å，每个三角形完整
mesh.normals  # (F, 3) 指向固体之外：指向空洞内
pieces, triangle = mesh.pieces()  # 在盒子内，用于在别处绘制
```

## 错误 { #errors }

`radius` 不为正、`smoothing` 不是不小于 0 的整数时，构造函数抛出 `InvalidParameter`；周期盒子太短，以致原子在剖分的一个单元中遇到自身周期镜像时，`compute` 抛出该异常（请先复制体系）；两个原子位于同一位置时也抛出该异常。数组形状错误、顶点不是有限值、面引用不存在的顶点，以及给出周期镜像而没有盒子时，`TriangleMesh` 抛出该异常。

## 定义 { #definition }

原子（含周期镜像）被剖分成其 Delaunay 剖分的四面体：没有原子位于任一四面体四个角点的外接球内部。当该球半径 $R$ 小于探针半径 $r$，

$$
R < r ,
$$

时四面体为固体，其他四面体以及剖分之外的空间为空：即原子的 alpha shape。表面由固体四面体与空四面体之间的面组成，朝向使法向指向空侧；其顶点是面上的原子，经过该原子的每一片表面各有一个顶点，例如两个孔隙在一个原子处接触时。固体体积是其四面体体积之和。共享面的固体四面体构成一个区域，空四面体也一样；在另一个周期镜像中遇到自身的区域无限延伸。OVITO 在两个空区域的表面沿一条棱相接时也把它们合并，因此在孔隙率很高的固体中它找到的空区域更少更大：在随机去掉 30 % 和 50 % 原子的 fcc 中，OVITO 为 28 和 12 个，MDAPY 为 38 和 79 个。仅沿一条线接触的孔隙在这里是分开的，因为没有探针能从两者之间通过。

平滑使每个顶点 $\mathbf x$ 向网格棱上其 $n$ 个近邻的平均位置移动，

$$
\mathbf x \leftarrow \mathbf x + \frac{\lambda}{n} \sum_{k=1}^{n}
(\mathbf x_k - \mathbf x) ,
$$

每一步先取 $\lambda = 0.5$ 做一次，再取 $\mu = 1/(0.1 - 1/\lambda) \approx -0.53$ 做一次，使网格变圆滑而不收缩（Taubin），系数与 OVITO 相同。

完美晶体的剖分不是唯一的：正方形的四个原子可沿任一对角线分成两个三角形。原子先随机移动至多 $10^{-4}$ Å（每次方式相同），从而确定每个这类选择。面积和体积对两种选择相同；平滑后的网格可能与 OVITO 的不同，因为 OVITO 做了另一种选择。

!!! quote "请引用"
    [Edelsbrunner and Mücke (1994)](../reference/references.md#edelsbrunner1994) 和 [Stukowski (2014)](../reference/references.md#stukowski2014)；使用平滑时另引 [Taubin (1995)](../reference/references.md#taubin1995)。

## 另见 { #see-also }

- OVITO [Construct surface mesh](https://docs.ovito.org/reference/pipelines/modifiers/construct_surface_mesh.html) 的 alpha-shape 方法。
- [Voronoi 分析](voronoi.md)用于单个原子周围的空隙，[团簇分析](clusters.md)用于原子组。

<!-- translated from de3c4fb0fad4 -->
