# 渲染 { #rendering }

一张结构图应当清楚地显示原子，用颜色表达含义，并且好到可以放进论文。`mdapy.visualization.render` 用光线追踪由体系画出这样的图，不需要窗口，也不需要别的程序。它把原子画成球，还可以画出键、盒子、Voronoi 胞、表面、位错线和矢量，并带有环境光遮蔽、阴影和轮廓线。

下面的例子先画出一个按结构着色的多晶，再只画它的晶界：

```python
import mdapy as mp
from mdapy.build import build_crystal, build_polycrystal
from mdapy.identify import CommonNeighborAnalysis
from mdapy.visualization import render

copper = build_crystal("fcc", 3.615, elements="Cu")
grains = build_polycrystal(copper, mp.Box(60.0), 6, seed=1)
structures = CommonNeighborAnalysis().compute(grains)

image = render(grains, color=structures, width=800, height=600)  # (600, 800, 4)
boundaries = render(
    grains, atoms=structures.structure != 1, color=structures, style="flat"
)
```

五种样式决定光照和表面。下一段代码用每种样式画出同一个体系：

```python
import numpy as np
from mdapy.visualization import write_png

pictures = [
    render(grains, color=structures, style=style, width=400, height=400, device="auto")
    for style in ("bright", "matte", "fast", "shiny", "flat")  # STYLES 保存这些名称
]
blank = np.full_like(pictures[0], 255)
rows = [np.hstack(pictures[:3]), np.hstack([*pictures[3:], blank])]
write_png("images/styles.png", np.vstack(rows))
```

![各种样式](images/styles.png)

*按共近邻分析着色的多晶，用五种样式画出。上：bright（默认）、matte 和 fast。下：shiny 和 flat。*

要用自己的球、圆柱和多边形组合一张图，请用 [`Scene`](#scenes)。

## 参数 { #parameters }

`render(system, path=None, *, atoms=None, color=None, colormap="viridis",
value_range=None, representation="spheres", radius=None, bonds=None,
bond_radius=None, box=True,
box_radius=None, box_color="black", polyhedra=None, polyhedra_alpha=0.6,
polyhedra_color="atom", polyhedra_edges=None, mesh=None, mesh_color="#aacffa",
mesh_alpha=1.0, dislocations=None, dislocation_radius=0.5, dislocation_color="family",
burgers_vectors=False, burgers_scale=3.0, burgers_radius=0.3,
burgers_color=(0.7, 0.7, 0.7), vectors=None, vector_scale=1.0,
vector_radius=0.5, vector_color="#ed733f", vector_alignment="base",
lines=None, line_radius=0.1, line_color=(0.6, 0.6, 0.6), wrap_lines=False, legend=False,
**options)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `path` | str 或路径对象 | `None` | | 要写出的 PNG 文件 |
| `atoms` | 掩码或索引 | 全部 | | 要画的原子 |
| `color` | | `color` 列，否则按元素 | | 原子的颜色，见[原子的颜色](#colors-of-the-atoms) |
| `colormap` | str | `"viridis"` | | `COLORMAPS` 之一，它把数值变成[颜色](#colormaps) |
| `value_range` | (float64, float64) | 有限值的范围 | | 色图两端对应的值 |
| `representation` | str | `"spheres"` | | 原子和键的画法，取[各种画法](#representations-and-bonds)之一；它决定 `radius`、`bonds` 和 `bond_radius` 的默认值 |
| `radius` | float32、(N,) float32 或 str | `radius` 列，否则由画法决定 | Å | 原子的半径，或元素半径的种类：`"display"`、`"covalent"` 或 `"vdw"` |
| `bonds` | float64、`NeighborList`、`"covalent"` 或 `"topology"` | 由画法决定 | Å | 要画的键：距离小于截断半径的原子之间的键、列表中各原子对之间的键、共价键，或体系拓扑中的键，例如来自 data 文件或 [`create_bonds`](../../structures/build/bonds.md) 的键 |
| `bond_radius` | float32 | 由画法决定 | Å | 键的半径 |
| `box`、`box_radius` | bool，float32 | `True`，0.1 × 半径 | Å | 是否画出盒子的棱，以及棱的半径 |
| `box_color` | 颜色 | `"black"` | | 盒子的棱的颜色 |
| `polyhedra` | `VoronoiPolyhedra` | `None` | | 所画原子的 [Voronoi 胞](../voronoi.md) |
| `polyhedra_alpha` | float32 | 0.6 | | 胞的不透明度 |
| `polyhedra_color` | str | `"atom"` | | 面的颜色：`"atom"` 取所属原子的颜色，`"edges"` 按面的棱数着色 |
| `polyhedra_edges` | float32 | 0.05 × 半径 | Å | 胞的棱的半径；0 表示不画 |
| `mesh` | `TriangleMesh` | `None` | | 一个表面，例如[表面网格](../surface-mesh.md)的表面。跨过周期边界的三角形在边界处切开，外面的部分出现在对面 |
| `mesh_color` | 颜色或 (F, 3) float32 | 浅蓝色 | | 一种颜色，或每个三角形一种 |
| `mesh_alpha` | float32 | 1 | | 表面的不透明度 |
| `dislocations` | `DislocationResult` | `None` | | 位错线，例如[位错分析](../dislocations.md)得到的，画成管，在盒子的周期面处切开 |
| `dislocation_radius` | float32 | 0.5 | Å | 管的半径 |
| `dislocation_color` | | `"family"` | | `"family"` 用每条线的 Burgers 矢量所属族的颜色；`"character"` 按每一段与其 Burgers 矢量的夹角，用 coolwarm 从螺型（0°）的蓝色到刃型（90°）的红色；或单一颜色 |
| `burgers_vectors` | bool | `False` | | 同时画出每条线在空间中的 Burgers 矢量，画成从线的中点出发的箭头 |
| `burgers_scale` | float32 | 3 | | 这些箭头的长度，以 Burgers 矢量为单位 |
| `burgers_radius` | float32 | 0.3 | Å | 这些箭头的箭杆半径 |
| `burgers_color` | 颜色或 `"family"` | 浅灰色 | | 这些箭头共用的颜色，或每条线的颜色 |
| `vectors` | str、(N, 3) 或 (N,) float32 | `None` | | 每个所画原子的[箭头](#vectors)：有三个分量的列，例如 `displacement`、`velocities` 或 `forces`，或一个数组。每个原子只有一个数值时，例如共线计算存在 `magmoms` 中的磁矩，画成沿 z 的箭头 |
| `vector_scale` | float32 | 1 | | 箭头的长度，以矢量为单位；负值使箭头反向 |
| `vector_radius` | float32 | 0.5 | Å | 箭头的箭杆半径 |
| `vector_color` | 颜色或 `"atom"` | 橙色 | | 箭头共用的颜色，或每个原子的颜色 |
| `vector_alignment` | str | `"base"` | | 箭头的哪一点位于原子处：`base`、`center` 或 `head` |
| `lines` | (M, T, 3) float32 或 (T, 3) float32 的列表 | `None` | Å | 折线，例如 [`trajectory_lines`](../trajectory-lines.md) 的路径 |
| `line_radius`、`line_color` | float32，颜色或每条线一种颜色 | 0.1，灰色 | Å | 线的半径和颜色 |
| `wrap_lines` | bool | `False` | | 在盒子的周期面处切开这些线，并把外面的部分画在对面 |
| `legend` | bool、str 或映射 | `False` | | 场景左侧的[图例](#legends) |

### 画法和键 { #representations-and-bonds }

| 画法 | 原子 | 键 |
|---|---|---|
| `spheres` | 显示半径 | 无；给出 `bonds` 时半径为 0.15 Å |
| `ball_and_stick` | van der Waals 半径的四分之一 | 共价键，半径 0.15 Å |
| `space_filling` | van der Waals 半径 | 无 |
| `licorice` | 与键一样粗 | 共价键，半径 0.2 Å |

**半径。** 显示半径与 OVITO 相同，OVITO 没有包含的元素用共价半径。共价半径取自 [Cordero 等 (2008)](../../reference/references.md#cordero2008)，其中没有的元素用 1.5 Å。van der Waals 半径取自 [Alvarez (2013)](../../reference/references.md#alvarez2013)，其中没有的元素用 2 Å。

**键。** 距离小于共价半径之和加 0.45 Å 的两个原子之间有共价键，与 Jmol 相同。函数 `covalent_bonds(system)` 返回这些键。键的每一半用它那一端的原子的颜色。连到周期镜像的键只画出靠近各原子的那一半，因此没有东西伸出盒子。

### 原子的颜色 { #colors-of-the-atoms }

`color` 可以是

- `None`，用体系的 `color` 列，它由 [`color_coding`、`color_by_type` 和 `assign_color`](colors.md) 写入；没有这一列时用 MDAPY 的[元素的颜色](colors.md#the-colors-of-elements)；
- 单一颜色：`"#rrggbb"`、`"red"` 这样的名称，或三个从 0 到 1 的数；
- (N, 3) 颜色；
- 由色图变成颜色的数值：一列、`"positions.z"` 这样的分量、由各列组成的表达式，或 (N,) 数组；
- 结构分析的结果，例如 [`CommonNeighborAnalysis`](../cna.md) 的结果，用其中各结构的颜色。

### 色图 { #colormaps }

`colormap(values, name="viridis", value_range=None)` 返回数值的 (N, 3) 颜色。`COLORMAPS` 包含各色图的名称：

- rainbow（OVITO 的默认色图）、viridis、magma、jet、hot、blue_white_red 和 gray 与 OVITO 的 color coding 相同；viridis 和 magma 使用它的 256 色表；
- plasma 和 coolwarm 是 MDAPY 自己的；
- `labels` 用于离散的值，例如团簇、层或晶粒。

`render(system, color="grain", colormap="labels", legend=True)` 是 `labels` 的用法。各个值按递增顺序取十二种 `LABEL_COLORS` 之一。第十三个值又用第一种颜色。这种色图不接受 `value_range`。它的图例列出各个值和它们的颜色，最多十二个值。

### 图例 { #legends }

图例由 matplotlib 画在场景左侧单独的一栏中：

- `True` 列出所画原子的结构或元素，以及它们的颜色。对于一列或 (N,) 数值，则画出带数值的色条。
- 字符串的作用相同，并以这个字符串为标题。
- 从名称到颜色的映射生成包含这些条目的图例。

### 尺寸、相机和样式 { #size-camera-and-style }

`options` 是 `Scene.render` 的参数：

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `width`、`height` | int32 | 1200，900 | 图的尺寸，单位为像素 |
| `view` | str 或 (3,) float32 | `"iso"` | `top`、`bottom`、`front`、`back`、`left`、`right`、`iso`，或相机观察的方向 |
| `up` | (3,) float32 | 由视角决定 | 图中向上的方向 |
| `perspective`、`fov` | bool，float32 | `False`，30 | 是否使用透视相机，以及它的竖直视角，单位为度 |
| `zoom` | float32 | 1 | 放大倍数；为 1 时场景充满整张图 |
| `focus` | (3,) float32 | 场景的中心 | 位于图中心的点，单位为 Å |
| `span` | float32 | 整个场景 | 在焦点处从图的底部到顶部的长度，单位为 Å，代替 `zoom`。它与 `focus` 一起决定图中显示的区域 |
| `style` | str | `"bright"` | 下面的样式之一 |
| `background` | 颜色或 `None` | `"white"` | 背景；`None` 使背景透明 |
| `device` | str | `"cpu"` | `"cpu"`、`"gpu"`，或 `"auto"`，即有 GPU 时用 GPU，见[在 GPU 上](#on-the-gpu) |
| `progress`、`cancel` | | `None` | 见[并行](../../structures/parallelism.md#progress-and-cancellation) |

| 样式 | 外观 |
|---|---|
| `fast` | 快速，像 OVITO 的视口：有环境光、一个来自观察者的光和左上方的宽高光，没有遮蔽和阴影 |
| `matte` | 哑光的球，像 OVITO 的 Tachyon 渲染器的图：明亮的天空被环境光遮蔽压暗，来自观察者的弱光投下清晰的阴影 |
| `bright` | 像 `matte`，但在天空被挡住的地方稍亮一些，使晶体的各个面几乎按你给出的颜色显示原子 |
| `shiny` | 带金属光泽的亮球，像 OVITO 的 OSPRay 渲染器的图：光来自天空和宽大的主光，在原子之间反射一次，阴影柔和，高光很小；比 `matte` 慢约三倍 |
| `flat` | 单一的颜色，每个原子有轮廓线，像 ASE 画原子那样；适合小体系 |

### 样式的设置 { #settings-of-a-style }

样式的任何设置都可以按名称修改，例如 `render(system, style="flat", outline_width=2)`。`style_settings(style)` 以字典返回一种样式的所有设置。

| 设置 | 含义 |
|---|---|
| `ambient` | 环境光的强度；使用 `bounces` 时是天空的亮度 |
| `base_light` | 每个表面都得到的光，无论被什么挡住 |
| `diffuse` | 两个光源的漫反射光的强度 |
| `key`、`fill`、`fill_intensity` | 指向主光和补光的方向，以及补光的强度。方向的三个分量是向右、向上和朝向观察者 |
| `specular`、`shininess`、`highlight` | 高光的强度、锐度，以及指向它的光源的方向，默认为主光的方向 |
| `metalness` | 从 0 到 1；金属的漫反射光较少，高光带有颜色 |
| `srgb` | 像 OVITO 的渲染器那样直接用 sRGB 颜色计算光照，而不用线性光；对比更强 |
| `ao_samples`、`ao_distance`、`ao_strength` | 环境光遮蔽的光线数、原子在多远（Å）以内产生遮蔽，以及强度。这个距离在 `matte` 和 `bright` 中为无穷大，在其他样式中为半径中位数的 3 倍 |
| `shadows`、`shadow_strength` | 是否有阴影，以及阴影有多暗 |
| `light_size` | 主光的角半径，单位为弧度；0 是点光源，越宽的光源阴影越柔和 |
| `flat` | 用单一的颜色画，不计算光照；环境光遮蔽仍会使颜色变暗，除非同时设置 `ao_samples=0` |
| `toon_levels` | 漫反射光舍入到几个等级；0 表示不舍入 |
| `outline_width`、`outline_depth`、`outline_color` | 轮廓线的宽度，单位为像素，最大 100；产生轮廓线的最小深度差，单位为 Å；以及轮廓线的颜色 |
| `fog` | 在场景最远处混入的背景颜色的比例 |
| `supersample` | 每个像素沿每个轴的光线数 |
| `samples` | 每个子像素的光线数，第一条穿过中心，其余穿过随机的点；数目越多，柔和阴影和全局光照越平滑 |
| `bounces` | 全局光照的反射次数；0 表示不使用 |

全局光照用自己的方式计算光。`bounces` 大于 0 时，例如在 `shiny` 中，这些设置不起作用：`base_light`、`fill`、`fill_intensity`、环境光遮蔽的三个设置、`shadows`、`shadow_strength`、`flat` 和 `toon_levels`。如果仍然设置了其中某一个，会给出警告。

`light_size` 为正的主光，在所有带阴影的样式中投下柔和的阴影。`fast` 和 `flat` 没有阴影。在 `fast` 中，`shadows=True` 打开阴影。在 `flat` 中，还需要 `flat=False`。每个像素的光线很少时，柔和的阴影看起来有颗粒。增大 `samples` 可以得到更平滑的图，所用的时间按比例增加。

## 在 GPU 上 { #on-the-gpu }

`device="gpu"` 在 GPU 上追踪光线。MDAPY 使用各个系统的原生接口：

- **Linux** 使用 Vulkan。它的加载器和驱动随 NVIDIA、AMD 和 Intel 的显卡驱动一起安装。从源码构建时需要 Vulkan 的头文件，见[安装](../../getting-started/installation.md#pictures-on-the-gpu)。
- **Windows** 使用系统自带的 Direct3D 12。
- **macOS** 使用 Metal。

`gpu_available()` 返回是否有 GPU。在 CPU 上运行的驱动不算在内，例如没有 GPU 的虚拟机中的驱动，因为在那里 MDAPY 的线程更快。这时 `device="auto"` 就使用这些线程。

**光线追踪单元。** 如果 GPU 有光线追踪单元，MDAPY 就使用它们。在 Linux 和 Windows 上，它们见于 NVIDIA RTX、AMD Radeon RX 6000 及更新的型号和 Intel Arc，这些单元追踪所有光线。在 macOS 上，它们见于 M3 及更新的芯片，这些单元追踪遮蔽和阴影的光线。环境变量 `MDAPY_GPU_RAY_TRACING=0` 关闭它们。

**相同的图。** GPU 使用与 CPU 相同的随机样本和相同的精度。两者的图相同，只在少数边缘处有舍入误差。

一百万个原子在 1920 × 1080 下所用的时间为

| 设备 | matte | shiny |
|---|---|---|
| Apple M5，GPU | 0.3 s | 1.6 s |
| 同上，不用光线追踪单元 | 0.9 s | 2.2 s |
| Apple M5，CPU | 3.9 s | 11.2 s |
| NVIDIA RTX A2000 | 0.4 s | 1.0 s |
| 同上，不用光线追踪单元 | 1.2 s | 2.8 s |
| Intel Core i5-12600K，CPU | 4.2 s | 11.8 s |
| NVIDIA RTX 4060 Laptop | 0.2 s | 0.5 s |
| 同上，不用光线追踪单元 | 0.7 s | 1.5 s |
| AMD Ryzen 9 7945HX，CPU | 2.3 s | 7.4 s |

```python
from mdapy.visualization import gpu_available

device = "gpu" if gpu_available() else "cpu"
picture = render(grains, color=structures, device=device)
```

## 分子 { #molecules }

对于有机分子，请选择带键的画法。MDAPY 由元素找出共价键。下面的例子用三种画法画出苯：

```python
import numpy as np

# 苯：C-C 1.39 Å，C-H 1.09 Å
angles = np.arange(6) * np.pi / 3
ring = np.stack([np.cos(angles), np.sin(angles), np.zeros(6)], axis=1)
benzene = mp.System(
    np.vstack([1.39 * ring, 2.48 * ring]), elements=["C"] * 6 + ["H"] * 6
)
drawn = {
    representation: render(
        benzene,
        representation=representation,
        box=False,
        view=(0.3, 0.6, -1.0),
        style="shiny",
        width=520,
        height=400,
        device="auto",
        legend=True,
    )
    for representation in ("ball_and_stick", "licorice", "space_filling")
}
write_png("images/molecules.png", np.hstack(list(drawn.values())))
```

![分子](images/molecules.png)

*用 ball_and_stick、licorice 和 space_filling 三种画法画出的苯，样式为 shiny。*

## 矢量 { #vectors }

`vectors` 为每个原子的矢量画一个箭头，例如它的位移、速度或力。下面的例子把一个额外的原子放在铜的八面体间隙处，使能量最小化，并画出这个原子所在平面内各原子的位移：

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize

a = 3.615
crystal = build_crystal("fcc", a, elements="Cu", repeat=(9, 9, 9))
site = np.array([4.5, 4.0, 4.0]) * a  # 立方晶胞一条棱的中点
start = mp.System(np.vstack([crystal["positions"], site]), crystal.box, elements="Cu")
relaxed = minimize(start, EAM.zhou(["Cu"]), max_force=1e-4).system
moved = relaxed["positions"] - start["positions"]
start = start.with_columns(displacement=moved)

distance = np.linalg.norm(start["positions"] - site, axis=1)
plane = np.abs(start["positions.z"] - site[2]) < 0.5
render(
    start,
    "images/vectors.png",
    atoms=plane & (distance < 10.5),
    color=np.linalg.norm(moved, axis=1),
    value_range=(0, 0.2),
    legend="displacement (Å)",
    radius=0.3,
    vectors="displacement",
    vector_scale=5,
    vector_radius=0.08,
    vector_color="atom",
    view="top",
    box=False,
    width=800,
    height=700,
)
```

![额外原子周围的位移](images/vectors.png)

*铜原子在一个额外原子周围的位移，额外原子位于一个 (001) 面的中央。箭头从原来的位置出发，长度是位移的五倍，颜色表示长度。这个平面内的四个最近邻向外移动 0.44 Å，次近邻移动 0.13 Å，其他原子移动得更少。*

这些箭头与 OVITO 的矢量显示在普通着色（normal，相对于 flat）下的箭头相似。箭杆的半径为 `vector_radius`，即 OVITO 的箭头宽度。箭头尖的宽度是这个半径的 2.5 倍，长度是它的 4.5 倍。比箭头尖还短的箭头只是一个圆锥，宽度按比例缩小。OVITO 默认画朝向观察者的平面箭头。零矢量没有箭头，没有画出的原子也没有。

[振动与磁结构](vibrations-and-moments.md)用这种方法画出声子的位移和磁矩。

## 场景 { #scenes }

`Scene` 是你用球、圆柱和多边形搭建的图：

```python
import numpy as np
from mdapy.visualization import Scene

scene = Scene()
scene.add_spheres([[0, 0, 0], [2.5, 0, 0]], 1.0, [[0.8, 0.5, 0.2], [0.2, 0.5, 0.8]])
scene.add_cylinders([[0, 0, 0]], [[2.5, 0, 0]], 0.3, (0.5, 0.5, 0.5))
scene.add_triangles([[[-2, -2, -1.5], [4, -2, -1.5], [1, 3, -1.5]]], "gray", alpha=0.5)
picture = scene.render(width=400, height=300, style="shiny", view="front")
```

| 方法 | 添加 |
|---|---|
| `add_spheres(centers, radii, colors, *, ids=None)` | 球 |
| `add_cylinders(starts, ends, radii, colors, *, ids=None)` | 没有端面的圆柱 |
| `add_triangles(vertices, colors, *, alpha=1.0, ids=None)` | (T, 3, 3) 三角形，两面都可见，不透明或透明 |
| `add_polygons(vertices, corner_offsets, corners, colors, *, alpha=1.0, ids=None)` | 凸多边形，数据的排列与 `VoronoiPolyhedra` 相同 |
| `add_box(box, *, radius=0.15, color="black")` | 盒子的十二条棱 |

轮廓线把 `ids` 不同的物体分开。下面的函数有助于搭建场景：

- `write_png(path, image)` 写出 uint8 图，(H, W, 4) RGBA 或 (H, W, 3) RGB。
- `voxel_faces(values, box)` 把网格的单元作为盒子各面上的三角形返回，用于 `mesh`，见[等值面与体素](../isosurface.md)。
- `colormap(values, name, value_range)`、`element_colors(elements)` 和 `element_radii(elements, kind="display")` 返回 `render` 所用的颜色和半径。

## 在 notebook 中 { #in-a-notebook }

`render` 以数组返回图。`show_image` 在 Jupyter 这样的 notebook 中显示它，不需要保存文件。它也接受 PNG 或 JPEG 文件。`width` 设置在页面上的宽度，单位为像素。这个函数需要 IPython。

<!-- skip-test -->
```python
from mdapy.visualization import render, show_image

show_image(render(system))
show_image("picture.png", width=400)
```

## 结果 { #results }

`render` 和 `Scene.render` 返回 (height, width, 4) 的 uint8 数组，其中是 sRGB 的 RGBA 像素，各行从上到下排列。结果与线程数无关。

## 错误 { #errors }

遇到下面的情况，本页的函数会抛出 `InvalidParameter`：

- 样式、视角、色图、颜色或选项未知；
- 某个选项超出范围，例如 `zoom` 不为正，或 `outline_width` 大于 100；
- 宽度或高度不为正，或超过下面的限制；
- 某个数组的形状不对；
- 某个不透明度不在 0 到 1 之间；
- 某个多边形的角少于三个；
- 某个 id 为负；
- `atoms` 不是有效的掩码或索引；
- 使用了 `device="gpu"`，而没有 GPU。

使用 `bonds="topology"` 而体系的拓扑中没有键时，`render` 抛出 `MissingProperty`。

**限制。** 图的每边最多 8192 像素，`supersample` 乘以这个边长最多 16384。更大的图可能耗尽内存。一张 8192 × 8192 像素的图在 `supersample=2` 时约占 5 GB，边长每增加一倍，占用变为四倍。

## 定义 { #definition }

**光线。** 每个像素从正交相机或透视相机追踪 `supersample`² × `samples` 条光线。物体的层次包围盒用来找到最近的交点。一个像素的各条光线先取平均，再叠加到背景上，并转换为 sRGB。

**交点处的光。** 物体的颜色取线性 RGB（使用 `srgb` 时按给出的值），乘以下面各项之和：

- `base_light`；
- 环境光，以环境光遮蔽加权。这个权重是 `ao_samples` 条光线中，在 `ao_distance` 以内没有碰到任何东西的比例。这些光线绕法线按余弦加权分布：`ao_samples` 个等权的环中各有一条，相邻两环之间转过一个黄金角；
- 主光的漫反射光，被它的阴影减弱，阴影由指向光源上随机一点的光线决定；
- 补光的漫反射光。

然后加上 Phong 高光：来自 `highlight` 的光绕法线镜面反射到观察者。金属反射 1 − 0.6 `metalness` 的漫反射光，高光带有颜色，OVITO 的光栅化渲染器就是这样近似金属的。

**透明和轮廓线。** 透明的三角形加上自己的颜色，光线继续前进。如果相邻的物体比某个物体近 `outline_depth` 以上，就在后者的像素上画轮廓线。任何物体旁边的背景像素上也画轮廓线。

**全局光照。** `bounces` 大于 0 时，每个子像素的光线由 `samples` 条路径代替。第一条从它所占的那部分像素的中心出发，其余的穿过其中随机的点。在每个表面处，路径依次做下面的事：

1. 加上主光的光，在大小为 `light_size` 的圆盘上取样，途中的任何东西都会挡住它。
2. 沿绕法线按余弦加权的一个方向继续前进。一个子像素的各条路径的第一个方向分布在等权的环上。
3. 如果离开场景，就加上天空的光，其亮度为 `ambient`。否则到达下一个表面，它的光乘以它遇到过的各表面的颜色。这样至多再经过 `bounces` 个表面。

这样，不用环境光遮蔽，阴影也变得柔和，角落也变暗，颜色还会映到相邻的表面上。样本数越多，噪声越小。

<!-- translated from 8e5114de7a45 -->
