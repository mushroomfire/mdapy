# 渲染 { #rendering }

`mdapy.visualization.render` 用光线追踪绘制体系：原子画成球，可选键、盒子、Voronoi 胞、表面、位错和矢量箭头，带环境光遮蔽、阴影和轮廓线，共五种样式。`Scene` 接受任意球、圆柱和多边形，用于手工绘图。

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

*五种样式绘制的按共近邻分析着色的多晶。上：bright（默认）、matte 和 fast。下：shiny 和 flat。*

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
| `path` | str or path | `None` | | 要写出的 PNG 文件 |
| `atoms` | mask or indices | 全部 | | 显示的原子 |
| `color` | | `color` 列，否则按元素 | | 原子的颜色，见下文 |
| `colormap` | str | `"viridis"` | | `COLORMAPS` 之一，用于数值：[见下文](#colormaps) |
| `value_range` | (float64, float64) | 有限值范围 | | 色图两端对应的值 |
| `representation` | str | `"spheres"` | | 原子和键的画法，见下文；它决定 `radius`、`bonds` 和 `bond_radius` 的默认值 |
| `radius` | float32, (N,) float32 or str | `radius` 列，否则由画法决定 | Å | 原子半径，或元素半径：`"display"`、`"covalent"` 或 `"vdw"` |
| `bonds` | float64, `NeighborList`, `"covalent"` or `"topology"` | 由画法决定 | Å | 比某截断半径近的原子之间的键、某列表中的原子对、共价键，或体系拓扑中的键（如数据文件中的，或 [`create_bonds`](../../structures/build/bonds.md) 的） |
| `bond_radius` | float32 | 由画法决定 | Å | |
| `box`, `box_radius` | bool, float32 | `True`, 0.1 × 半径 | Å | 盒子的棱 |
| `box_color` | color | `"black"` | | 它们的颜色 |
| `polyhedra` | `VoronoiPolyhedra` | `None` | | 所显示原子的 [Voronoi 胞](../voronoi.md) |
| `polyhedra_alpha` | float32 | 0.6 | | 它们的不透明度 |
| `polyhedra_color` | str | `"atom"` | | 面按其原子着色，或用 `"edges"` 按棱数着色 |
| `polyhedra_edges` | float32 | 0.05 × 半径 | Å | 胞棱的半径，0 为不画 |
| `mesh` | `TriangleMesh` | `None` | | 一个表面，如[表面网格](../surface-mesh.md)的；跨周期边界的三角形在边界处切开，盒外部分从对面移入 |
| `mesh_color` | color or (F, 3) float32 | 浅蓝 | | 一种颜色，或每个三角形一种 |
| `mesh_alpha` | float32 | 1 | | 它的不透明度 |
| `dislocations` | `DislocationResult` | `None` | | 位错线，如[位错分析](../dislocations.md)的：按 Burgers 矢量族着色的管，在盒子周期面处切开 |
| `dislocation_radius` | float32 | 0.5 | Å | 管的半径 |
| `dislocation_color` | | `"family"` | | `"family"`，每条线的 Burgers 矢量族的颜色；`"character"`，每一段与其 Burgers 矢量的夹角，用 coolwarm 从螺型（0°）的蓝色到刃型（90°）的红色；或一种颜色 |
| `burgers_vectors` | bool | `False` | | 同时从每条线的中点沿其空间 Burgers 矢量画一个箭头 |
| `burgers_scale` | float32 | 3 | | 箭头长度，以 Burgers 矢量为单位 |
| `burgers_radius` | float32 | 0.3 | Å | 箭杆半径 |
| `burgers_color` | color or `"family"` | 浅灰 | | 箭头的一种颜色，或每条线自身的颜色 |
| `vectors` | str or (N, 3) float32 | `None` | | 每个显示原子的箭头：三分量的列（如 `displacement`、`velocities` 或 `forces`）或矢量；[见下文](#vectors) |
| `vector_scale` | float32 | 1 | | 箭头长度，以矢量为单位；负值使其反向 |
| `vector_radius` | float32 | 0.5 | Å | 箭杆半径 |
| `vector_color` | color or `"atom"` | 橙色 | | 箭头的一种颜色，或每个原子的颜色 |
| `vector_alignment` | str | `"base"` | | 箭头位于原子处的点：`base`、`center` 或 `head` |
| `lines` | (M, T, 3) float32 or (T, 3) float32 列表 | `None` | Å | 折线，如 [`trajectory_lines`](../trajectory-lines.md) 的路径 |
| `line_radius`, `line_color` | float32, color or a color for each line | 0.1, 灰色 | Å | 它们的半径和颜色 |
| `wrap_lines` | bool | `False` | | 在盒子周期面处切开折线，把盒外部分从对面移入 |
| `legend` | bool, str or mapping | `False` | | 左侧单独一栏的图例，场景在其旁取景，由 matplotlib 绘制：`True` 给出所显示原子的结构或元素名称及颜色，或某列或 (N,) 数值的色条（带数值和色图）；字符串同上，并以它为标题；映射给出自定的名称和颜色 |

| 画法 | 原子 | 键 |
|---|---|---|
| `spheres` | 显示半径 | 无；给了时半径 0.15 Å |
| `ball_and_stick` | van der Waals 半径的四分之一 | 共价键，半径 0.15 Å |
| `space_filling` | van der Waals 半径 | 无 |
| `licorice` | 与键一样粗 | 共价键，半径 0.2 Å |

`color` 可以是：`None`，取体系的 `color` 列（由 [`color_coding`、`color_by_type` 和 `assign_color`](colors.md) 设置），没有时取元素颜色；单一颜色（`"#rrggbb"`、名称如 `"red"`，或三个 0 到 1 的数）；(N, 3) 颜色；某列、分量（如 `"positions.z"`）、对各列的表达式或 (N,) 数值，经色图着色；或结构识别结果（如 [`CommonNeighborAnalysis`](../cna.md) 的），用其颜色。[元素的颜色](colors.md#the-colors-of-elements)是 MDAPY 自己的。它们的显示半径是 OVITO 的，OVITO 未给出的元素取共价半径；共价半径取自 [Cordero et al. (2008)](../../reference/references.md#cordero2008)，van der Waals 半径取自 [Alvarez (2013)](../../reference/references.md#alvarez2013)，没有该值的元素分别取 1.5 Å 和 2 Å。共价键 `covalent_bonds(system)` 连接距离小于两者共价半径之和加 0.45 Å 的原子，与 Jmol 相同。键画成两半，各取其原子的颜色；与周期镜像的键只画靠近各原子的那一半，因此没有东西伸出盒外。

### 色图 { #colormaps }

`colormap(values, name="viridis", value_range=None)` 给出数值的 (N, 3) 颜色；`COLORMAPS` 保存名称。rainbow（OVITO 的默认）、viridis、magma、jet、hot、blue_white_red 和 gray 按 OVITO 的 color coding 计算，viridis 和 magma 来自其 256 色表；plasma 和 coolwarm 是 MDAPY 自己的。

`labels` 用于离散值，如团簇、层或晶粒：`render(system, color="grain", colormap="labels", legend=True)`。每个值按递增顺序取 `LABEL_COLORS` 之一，超过第十二个后颜色重新开始。它不接受 `value_range`，图例列出各值及其颜色，至多十二个。

`options` 即 `Scene.render` 的选项：

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `width`, `height` | int32 | 1200, 900 | 像素尺寸 |
| `view` | str or (3,) float32 | `"iso"` | `top`、`bottom`、`front`、`back`、`left`、`right`、`iso`，或一个观察方向 |
| `up` | (3,) float32 | 由视角决定 | 图片中向上的方向 |
| `perspective`, `fov` | bool, float32 | `False`, 30 | 透视相机及其竖直视角（度） |
| `zoom` | float32 | 1 | 对已取景填满图片的场景的放大倍数 |
| `focus` | (3,) float32 | 场景中心 | 图片中心处的点（Å） |
| `span` | float32 | 取景的场景 | 焦点处图片自下而上显示的长度（Å），取代取景和 `zoom`：配合 `focus` 即视口所显示的区域 |
| `style` | str | `"bright"` | 下列样式之一 |
| `background` | color or `None` | `"white"` | `None` 为透明 |
| `device` | str | `"cpu"` | `"cpu"`、`"gpu"`，或 `"auto"`（有 GPU 时用 GPU）；见下文 |
| `progress`, `cancel` | | `None` | 同[并行](../../structures/parallelism.md#progress-and-cancellation) |

| 样式 | 外观 |
|---|---|
| `fast` | 快速，同 OVITO 的视口：环境光部分、一个来自观察者的光和一个左上方的宽高光，既无遮蔽也无阴影 |
| `matte` | 哑光球，同 OVITO 的 Tachyon 渲染器图片：明亮的天空被环境光遮蔽压暗，来自观察者的弱光带清晰阴影 |
| `bright` | 光更多的哑光球：`matte` 在天空被挡处稍亮，使晶体各面几乎按给定颜色呈现原子颜色 |
| `shiny` | 带金属光泽的亮面球，仿 OVITO 的 OSPRay 渲染器图片：来自天空和一个大面积主光的光在原子间反弹一次，柔和阴影和小高光；比 `matte` 慢约三倍 |
| `flat` | 纯色，每个原子描边，同 ASE 画原子的方式；用于小体系 |

样式的任何设置都可按名称更改：`ambient`、`diffuse`、`specular`、`shininess`、`metalness`（0 到 1：金属的漫反射较少，高光带颜色）、`key`、`highlight` 和 `fill`（指向主光、高光光源（默认为主光）和补光的方向：右、上、朝向观察者）、`fill_intensity`、`base_light`（无论什么遮挡，每个表面都受到的光）、`srgb`（像 OVITO 的渲染器那样按给定的 sRGB 颜色打光，而不是按线性光：对比更强）、`ao_samples`、`ao_distance`（Å，默认为半径中位数的 3 倍）、`ao_strength`、`shadows`、`shadow_strength`、`flat`、`toon_levels`、`outline_width`（像素，至多 100）、`outline_depth`（Å）、`outline_color`、`fog`、`supersample`（沿每个轴每像素的光线数）、`samples`（每子像素的光线数，第一条过其中心，其余在其中任意位置：数目越多，柔和阴影和全局光照越平滑）、`light_size`（主光的角半径，弧度，0 为点光源，越大阴影越柔和），以及用于全局光照的 `bounces`（0 为不用）。`style_settings(style)` 以字典给出某样式的全部设置。

## 柔和阴影 { #soft-shadows }

张角为 `light_size` 弧度的主光在所有样式中都投射柔和阴影。它们由每个像素的光线采样，光线少时显得颗粒感重：提高 `samples` 使图片更平滑，时间代价随之增长。

## 在 GPU 上 { #on-the-gpu }

给 `device="gpu"` 时光线在 GPU 上追踪：macOS 上用 Metal，Windows 上用系统自带的 Direct3D 12，Linux 上用 Vulkan，其加载器和驱动随 NVIDIA、AMD 和 Intel 的显卡驱动提供（从源码构建需要 Vulkan 的头文件，见[安装](../../getting-started/installation.md#pictures-on-the-gpu)）。`gpu_available()` 表明是否有 GPU。运行在 CPU 上的驱动（如没有 GPU 的虚拟机中）不算：MDAPY 自己的线程在那里追踪更快，因此 `device="auto"` 用它们。带光线追踪单元的 GPU 会使用它们：Linux 和 Windows 上 NVIDIA RTX、AMD Radeon RX 6000 及更新型号和 Intel Arc 用于每条光线；macOS 上 M3 及更新型号用于遮蔽和阴影光线。环境变量 `MDAPY_GPU_RAY_TRACING=0` 关闭它们。图片与 CPU 上的相同，使用相同精度的相同随机样本，仅在少数边缘处有舍入差别。100 万原子、1920 × 1080：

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

有机分子用由元素确定的共价键绘制：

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

*shiny 样式下 ball_and_stick、licorice 和 space_filling 三种画法的苯。*

## 矢量 { #vectors }

沿每个原子某个矢量（如位移、速度或力）画箭头：这里是铜中一个额外原子（放在八面体间隙位后弛豫）周围原子的位移，位于该原子所在平面内。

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

*铜中位于中心的额外原子周围原子的位移（放大五倍），从原子原来的位置画起，颜色表示其长度：该 (001) 面内的四个最近邻向外移动 0.44 Å，次近邻移动 0.13 Å，其余更少。*

箭头即 OVITO 矢量显示在法向着色下的箭头：半径为 `vector_radius`（即 OVITO 的箭头宽度）的箭杆，以及宽为该半径 2.5 倍、长为 4.5 倍的箭头尖；长度短于箭头尖的箭头只画一个按比例缩窄的圆锥。OVITO 默认画朝向观察者的平面箭头。零矢量和未显示的原子没有箭头。

## 场景 { #scenes }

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
| `add_cylinders(starts, ends, radii, colors, *, ids=None)` | 无端盖的圆柱 |
| `add_triangles(vertices, colors, *, alpha=1.0, ids=None)` | (T, 3, 3) 三角形，两面可见，不透明或半透明 |
| `add_polygons(vertices, corner_offsets, corners, colors, *, alpha=1.0, ids=None)` | 凸多边形，采用 `VoronoiPolyhedra` 的布局 |
| `add_box(box, *, radius=0.15, color="black")` | 盒子的十二条棱 |

轮廓线分隔 `ids` 不同的图元。`write_png(path, image)` 写出图片（(H, W, 4) RGBA 或 (H, W, 3) RGB uint8）；`voxel_faces(values, box)` 把盒子上网格的单元作为其各面上的三角形给出，用于 `mesh`（见[等值面与体素](../isosurface.md)）；`colormap(values, name, value_range)`、`element_colors(elements)` 和 `element_radii(elements, kind="display")` 给出 `render` 使用的颜色和半径。

## 在 notebook 中 { #in-a-notebook }

`render` 返回图片，`show_image` 在 Jupyter 等 notebook 中显示它，无需保存文件。它也接受 PNG 或 JPEG 文件，`width` 设置页面上的宽度（像素）。它需要 IPython。

<!-- skip-test -->
```python
from mdapy.visualization import render, show_image

show_image(render(system))
show_image("picture.png", width=400)
```

## 结果 { #results }

(height, width, 4) 的 uint8 数组，sRGB 的 RGBA 像素，行从上到下，任意线程数下相同。

## 错误 { #errors }

样式、视角、色图、颜色或选项未知，尺寸不为正或超过下面的限制，数组形状错误，不透明度超出 [0, 1]，多边形少于三个角点，id 为负或原子掩码无效时抛出 `InvalidParameter`；取消时抛出 `Cancelled`。

图片边长至多 8192 像素，`supersample` 乘以该边长至多 16384，因为更大的图片会耗尽内存：8192 × 8192 像素且 `supersample=2` 约占 5 GB，边长每增加一倍占用增加四倍。

## 定义 { #definition }

每个像素从正交或透视相机向图元的层次包围盒追踪 `supersample`² × `samples` 条光线；经过透镜时，每条光线从透镜上一个随机点出发，并经过从透镜中心发出的光线与清晰平面的交点。在最近的交点处，图元颜色（线性 RGB，给 `srgb` 时按给定值）由以下几部分照亮：`base_light`；按环境光遮蔽加权的环境光项（遮蔽为 `ao_samples` 条光线中，在 `ao_distance` 以内没有击中任何东西而离开的比例；方向按绕法线的余弦加权分布，`ao_samples` 个等权环中各一条，相邻环间旋转黄金角）；主光的漫反射光（用指向光源上一个随机点的阴影减弱）和补光的漫反射光；以及一个 Phong 高光，即来自 `highlight` 的光绕法线镜面反射向观察者。金属反射 1 − 0.6 `metalness` 的漫反射光并给高光着色，这是 OVITO 光栅化器对金属的近似。半透明三角形叠加其颜色并让光线继续前进。轮廓线画在与另一图元相邻、且该图元至少近 `outline_depth` 的像素上，或与背景相邻处。像素的各光线在背景之上取平均，转为 sRGB。

当 `bounces` 大于 0 时，`fill`、`fill_intensity`、`base_light`、`flat`、`toon_levels` 以及 `ao_` 和 `shadow` 开头的设置不起作用，给出时会有警告：每条光线改为追踪 `samples` 条路径，第一条过其像素部分的中心，其余在其中任意位置。在每个表面，路径累加主光的光（在 `light_size` 宽的圆盘上采样，被途中任何东西挡住），然后转向绕法线的余弦加权方向（一个子像素各路径的第一次转向分布在等权环上）：若离开场景则累加天空（亮度 `ambient`），否则继续到下一个表面（此时它的光已带上所经各表面的颜色），至多再经过 `bounces` 个表面。无需环境光遮蔽，阴影就会变柔、角落变暗，颜色会渗到近邻上；噪声随样本数增加而减小。

<!-- translated from 87d198bb8b59 -->
