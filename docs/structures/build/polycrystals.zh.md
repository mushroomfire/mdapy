# 多晶与孪晶

`build_polycrystal` 用晶粒填满一个周期盒子。每个晶粒在盒子里有一个种子点。晶胞重复成晶体，转到这个晶粒的取向，再填满这个种子点的 Voronoi 胞，就成了一个晶粒。`twin_lamellae` 搭建由孪晶片层组成的晶体。把它作为结构单元，得到的就是带孪晶的晶粒。

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal, build_polycrystal, rotations_about, twin_lamellae

copper = build_crystal("fcc", 3.615, elements="Cu")
grains = build_polycrystal(copper, mp.Box(80.0), 8, seed=1)
grains.table["grain"]  # 每个原子所属的晶粒

# 带孪晶的晶粒：每个片层有六个 (111) 面
layers = build_crystal(
    "fcc", 3.615, elements="Cu", orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)]
)
twinned = build_polycrystal(twin_lamellae(layers, 6), mp.Box(80.0), 8, seed=1)

# 沿 [111] 的柱状晶粒，按六方图案排列，相邻晶粒相差 20° 或 40°
d = 40.0
places = [(i, k) for i in range(3) for k in range(2)]
seeds = [[(i + k / 2) * d, k * d * np.sqrt(3) / 2, 0.0] for i, k in places]
turns = rotations_about("z", [20.0 * ((i - k) % 3) for i, k in places])
box = mp.Box([3 * d, d * np.sqrt(3), 1.0])
columns = build_polycrystal(layers, box, seeds, orientations=turns)
```

下面画出这三个多晶，依次按晶粒着色、按结构着色，以及沿柱轴方向看、按晶粒着色：

```python
from mdapy.identify import CommonNeighborAnalysis
from mdapy.transform import replicate
from mdapy.visualization import render, write_png

size = {"width": 600, "height": 600}
boundaries = CommonNeighborAnalysis().compute(twinned)
by_grain = render(grains, color="grain", colormap="labels", **size, legend=True)
twins = render(
    twinned, atoms=boundaries.structure != 1, color=boundaries, **size, legend=True
)
tiled = replicate(columns, (1, 2, 1))
from_above = render(
    tiled,
    color="grain",
    colormap="labels",
    view="top",
    width=700,
    height=600,
    legend=True,
)
write_png("images/polycrystals.png", np.hstack([by_grain, twins, from_above]))
```

![多晶](images/polycrystals.png)

*左：八个晶粒。中：带孪晶的晶粒，去掉了 fcc 原子，剩下的是晶界（白色）和孪晶界（红色）。[共近邻分析](../../analysis/cna.md)把孪晶界识别为 hcp。右：从上方看到的柱状晶粒，沿 y 重复两次，以显示六方图案。*

## 二维晶粒 { #two-dimensional-grains }

二维薄片就是只有一层厚的[柱状多晶](#parameters)。结构单元要用正交盒子，例如石墨烯，x 和 y 沿面内的两个方向，z 方向是真空。多晶的盒子沿 z 不能比结构单元长：

```python
sheet = build_crystal(
    "graphene",
    2.46,
    c=10.0,
    elements="C",
    orientation=[(1, -1, 0, 0), (1, 1, -2, 0), (0, 0, 0, 1)],
)
flakes = build_polycrystal(
    sheet, mp.Box([120.0, 120.0, 1.0]), 7, min_distance=1.2, seed=4
)
flakes.box.lengths  # 120、120 和 10 Å
```

[石墨烯多晶](../../examples/graphene-polycrystal.md)用势函数弛豫晶界，并显示其中的碳环。

## 分子 { #molecules }

如果结构单元有 `molecule` 列，分子会保持完整。分子的中心在哪个晶粒里，它就属于哪个晶粒；分子靠得太近时，去掉的也是整个分子。拓扑中的键和键角会保留。每个分子的长度必须小于结构单元盒子的一半。[分子多晶](../../examples/molecular-polycrystal.md)就这样搭建了冰的多晶。

## 梯度多晶 { #gradient-polycrystals }

在梯度多晶里，晶粒尺寸沿一个方向变化，例如表面经过变形的金属。`gradient_seeds` 返回这种多晶的种子点。在 `sizes` 中列出沿某个盒子矢量的位置（0 到 1 之间的分数）和那里的晶粒尺寸。两个位置之间，尺寸线性变化，所以可以描述任意的分布：

```python
from mdapy.build import gradient_seeds

box = mp.Box([80.0, 80.0, 240.0])
seeds = gradient_seeds(box, [(0, 20), (0.5, 50), (1, 20)], seed=1)
graded = build_polycrystal(copper, box, seeds, seed=1)
len(seeds), len(graded)  # 103 个晶粒，122207 个原子
```

[梯度多晶](../../examples/gradient-polycrystals.md)搭建了从一侧开始、从两侧开始，以及有两种不同斜率的梯度。

![三个梯度多晶](../../examples/images/gradient-polycrystals.png)

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `box` | `Box` 或 (3, 3) float64 | | Å | 多晶的盒子 |
| `sizes` | (K, 2) float64 | | —, Å | 沿盒子矢量的位置，从 0 到 1 递增，以及每个位置的晶粒尺寸。晶粒尺寸是同体积球的直径 |
| `axis` | int32 或 str | `2` | | 晶粒尺寸沿哪个盒子矢量变化，写成 0、1、2 或 `"x"`、`"y"`、`"z"` |
| `columns` | int32 或 str | `None` | | 对柱状多晶，柱轴沿哪个盒子矢量。这时种子点都在一个平面内，晶粒尺寸是同面积圆的直径 |
| `seed` | int64 或 `numpy.random.Generator` | `None` | | 决定种子点的随机位置 |

`gradient_seeds` 返回种子点的位置，是 (G, 3) 的 `float64` 数组，单位 Å，供 `build_polycrystal` 使用。晶粒数由尺寸决定。沿盒子矢量，种子点的疏密使每一段里的晶粒数正好符合那里的尺寸。在横向上，每个种子点尝试 16 个随机位置，取其中离别的种子点最远的一个，这个距离是相对晶粒尺寸而言的。所以，同一高度的晶粒大小相当均匀，和给定的直径相差约 10 % 以内。

盒子沿梯度方向也是周期的。如果 0 和 1 处的尺寸不同，第一批和最后一批晶粒就会隔着这个边界相接，它们的尺寸介于两者之间。

如果 `sizes` 不是由数对组成的列表，位置不是从 0 到 1 递增，某个晶粒尺寸不是正数，或者梯度沿着柱轴，`gradient_seeds` 会抛出 `InvalidParameter`。

## 参数 { #parameters }

`build_polycrystal(unit, box, grains, *, orientations=None, min_distance=None, seed=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `unit` | `System` | | | 每个晶粒的晶体，盒子是周期的，可以是晶胞，也可以是其他任何周期排列。电荷等其他列会保留，但 id、速度，以及计算器给出的力、能量和维里除外 |
| `box` | `Box` 或 (3, 3) float64 | | Å | 多晶的盒子，在每个方向都是周期的，也可以只给晶格矢量 |
| `grains` | int32 或 (G, 3) float64 | | Å | 晶粒数，这时种子点随机放置；或者直接给出种子点的位置 |
| `orientations` | (G, 3, 3) float64 | 随机 | | 把 `unit` 转到每个晶粒取向的矩阵 |
| `min_distance` | float64 | 0.7 × `unit` 中的最近距离 | Å | 两个原子之间的最小距离。比这更近的原子会去掉，而且尽可能少去，和 [`find_overlapping`](../overlapping.md) 一样。如果结构单元由分子组成，默认值只考虑不同分子之间的距离 |
| `seed` | int64 或 `numpy.random.Generator` | `None` | | 决定种子点的随机位置和晶粒的随机取向 |

**柱状多晶。** 如果盒子沿某个轴不比 `unit` 的盒子长，多晶就是柱状的。它的种子点都在一个平面内，每个晶粒沿这个轴贯穿整个盒子，而且只绕这个轴旋转。盒子沿这个轴的长度取 `unit` 的长度。两个盒子都必须是正交的。

**旋转。** `random_rotations(count, *, seed=None)` 返回在所有取向上均匀分布的旋转。`rotations_about(axis, angles)` 返回绕同一个轴的旋转，角度以度为单位，用于柱状多晶的晶粒。

**孪晶。** `twin_lamellae(cell, layers)` 需要一个周期晶体，它的第三个盒子矢量沿 z，原子分布在垂直于 z 的等间距平面上，例如 z 沿 [111] 的 fcc。`layers` 是每个片层的原子面数，至少为 2。

## 结果 { #results }

`build_polycrystal` 返回卷回盒内的原子，其中的 `grain` 列按种子点的顺序给晶粒编号。`info["seeds"]` 是种子点的 (G, 3) 位置，[`add_graphene`](graphene.md) 用它来寻找晶界。在每个晶粒里，`unit` 的第一个原子位于种子点上。在分子多晶里，分子从 1 开始编号，`image` 列说明怎样把被盒子切开的分子拼起来。

其他列原样复制。列中的矢量，例如磁矩，不会随晶粒一起旋转。`unit` 的 `info` 不保留。

晶粒可能很大，以至于和自己的周期镜像相接。镜像相对它平移了一个盒子矢量，而这个矢量一般不是旋转后晶体的晶格矢量，所以那里也有一个晶界。

`twin_lamellae` 返回两个片层，共 2 × `layers` 个原子面，盒子的 x 和 y 矢量与 `cell` 相同。相邻的两个片层以它们之间的平面为镜面，互为镜像。在 fcc 里，这个平面就是共格孪晶界。周期盒子让片层沿 z 不断重复。原子保留 `cell` 的各列，例如质量、类型和电荷，但不保留速度、id、分子编号、镜像标志和计算器给出的结果。

## 错误 { #errors }

遇到下面的情况，`build_polycrystal` 会抛出 `InvalidParameter`：

- 结构单元或盒子不是在每个方向都是周期的，或者结构单元没有原子；
- 晶粒数小于一，或者种子点数组的形状不是 (G, 3)；
- 取向数组的形状不对，或者其中有的矩阵不是旋转矩阵；
- `min_distance` 为负；
- 盒子沿两个轴都不比结构单元长；
- 在柱状多晶中，某个盒子不是正交的，或者某个旋转不是绕柱轴的；
- 结构单元有拓扑而没有 `molecule` 列，或者拓扑中的某一项连接了两个分子。

遇到下面的情况，`twin_lamellae` 会抛出这个异常：

- 晶胞不是周期的，第三个矢量不沿 z，或者前两个矢量不在 xy 平面内；
- 原子不在等间距的平面上；
- 晶胞带有拓扑；
- `layers` 不是至少为二的整数。

## 另见 { #see-also }

- [晶界](grain-boundaries.md)一次搭建一个晶界。
- [晶界上的石墨烯](graphene.md)把石墨烯放进多晶。
- 示例中搭建了[梯度多晶](../../examples/gradient-polycrystals.md)、[石墨烯多晶](../../examples/graphene-polycrystal.md)和[分子多晶](../../examples/molecular-polycrystal.md)。
- atomsk 的 [`--polycrystal`](https://atomsk.univ-lille.fr/doc/en/mode_polycrystal.html) 也搭建 Voronoi 多晶，但默认保留靠得太近的原子。

<!-- translated from de5b06e78a61 -->
