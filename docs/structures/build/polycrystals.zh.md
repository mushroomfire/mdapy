# 多晶与孪晶

`build_polycrystal` 用晶粒填满周期盒子，每个晶粒是某个晶胞的晶体经旋转后填满其种子点的 Voronoi 胞；`twin_lamellae` 生成由孪晶片层构成的晶体，把它作为结构单元即得到孪晶化的晶粒。

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal, build_polycrystal, rotations_about, twin_lamellae

copper = build_crystal("fcc", 3.615, elements="Cu")
grains = build_polycrystal(copper, mp.Box(80.0), 8, seed=1)
grains.table["grain"]  # 每个原子所属的晶粒

# 孪晶化的晶粒：六个 (111) 面的片层
layers = build_crystal(
    "fcc", 3.615, elements="Cu", orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)]
)
twinned = build_polycrystal(twin_lamellae(layers, 6), mp.Box(80.0), 8, seed=1)

# 沿 [111] 的柱状晶粒，按六方图案排列，相邻晶粒相差 20°
d = 40.0
places = [(i, k) for i in range(3) for k in range(2)]
seeds = [[(i + k / 2) * d, k * d * np.sqrt(3) / 2, 0.0] for i, k in places]
turns = rotations_about("z", [20.0 * ((i - k) % 3) for i, k in places])
box = mp.Box([3 * d, d * np.sqrt(3), 1.0])
columns = build_polycrystal(layers, box, seeds, orientations=turns)
```

按晶粒、按结构着色，以及沿柱轴方向观察：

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

*左：八个晶粒。中：去掉 fcc 原子后的孪晶化晶粒，只剩晶界（白色）和孪晶界（红色，经[共近邻分析](../../analysis/cna.md)为 hcp）。右：从上方看到的柱状晶粒，沿 y 重复两次以显示六方图案。*

## 二维晶粒 { #two-dimensional-grains }

二维薄片是厚度为一层的柱状多晶。结构单元需要正交盒子，例如 x 和 y 沿面内两个方向、z 方向带真空的石墨烯，并且多晶盒子沿 z 不长于结构单元：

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

[石墨烯多晶](../../examples/graphene-polycrystal.md)用势函数弛豫晶界并展示其中的环。

## 分子 { #molecules }

结构单元带 `molecule` 列时，分子保持完整：分子归属于包含其中心的晶粒，过近的原子按整个分子移除，拓扑的键和键角保留。[分子多晶](../../examples/molecular-polycrystal.md)用这种方式构建冰的多晶。

## 梯度多晶 { #gradient-polycrystals }

在梯度多晶中，晶粒尺寸沿一个方向变化，如表面经过变形的金属：`gradient_seeds` 给出生成它的种子点。`sizes` 列出沿盒子矢量的位置（0 到 1 的分数）及该处的晶粒尺寸，两点之间线性插值，因此一个列表可以描述任意分布：

```python
from mdapy.build import gradient_seeds

box = mp.Box([80.0, 80.0, 240.0])
seeds = gradient_seeds(box, [(0, 20), (0.5, 50), (1, 20)], seed=1)
graded = build_polycrystal(copper, box, seeds, seed=1)
len(seeds), len(graded)  # 103 个晶粒，122207 个原子
```

[梯度多晶](../../examples/gradient-polycrystals.md)构建从一侧、从两侧以及带两种不同斜率的梯度。

![三个梯度多晶](../../examples/images/gradient-polycrystals.png)

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `box` | `Box` 或 (3, 3) float64 | | Å | 多晶的盒子 |
| `sizes` | (K, 2) float64 | | —, Å | 沿盒子矢量的位置（从 0 到 1 递增）及各处的晶粒尺寸 |
| `axis` | int32 或 str | `2` | | 尺寸沿其变化的盒子矢量，为 0、1、2 或 `"x"`、`"y"`、`"z"` |
| `columns` | int32 或 str | `None` | | 柱状多晶中柱轴所沿的盒子矢量：种子点位于一个平面内，晶粒尺寸为面积相同的圆的直径 |
| `seed` | int64 或 `numpy.random.Generator` | `None` | | 随机种子点 |

`gradient_seeds` 返回 (G, 3) 的 `float64` 位置（Å），供 `build_polycrystal` 使用。晶粒数由尺寸要求决定。沿盒子矢量，每个种子点占其中相等的一份，因此每个切片都有其尺寸所要求的晶粒数；在横向上，每个种子点取 16 个随机位置中离其他点最远的一个，因此晶粒大小接近均匀。当 `sizes` 不是数对、位置不是从 0 到 1 递增、晶粒尺寸不为正，或梯度沿柱方向时，它抛出 `InvalidParameter`。

## 参数 { #parameters }

`build_polycrystal(unit, box, grains, *, orientations=None, min_distance=None, seed=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `unit` | `System` | | | 每个晶粒的晶体，置于周期盒子中：一个晶胞或任意周期排列；其他列（如电荷）保留，但计算器的力、能量和维里不保留 |
| `box` | `Box` 或 (3, 3) float64 | | Å | 多晶的盒子，每个方向都周期 |
| `grains` | int32 或 (G, 3) float64 | | Å | 种子点随机放置时的晶粒数，或种子点位置 |
| `orientations` | (G, 3, 3) float64 | 随机 | | 每个晶粒从 `unit` 坐标轴到盒子坐标轴的旋转 |
| `min_distance` | float64 | 0.7 × `unit` 中的最近距离 | Å | 任意两个原子都不会比此值更近，移除的原子尽可能少，同 [`find_overlapping`](../overlapping.md) |
| `seed` | int64 或 `numpy.random.Generator` | `None` | | 随机种子点和取向 |

当盒子沿某轴不长于 `unit` 的盒子时，多晶为柱状：种子点位于一个平面内，每个晶粒贯穿该轴，盒子沿该轴取 `unit` 的长度，晶粒只绕该轴旋转。此时两个盒子都必须正交。`random_rotations(count, *, seed=None)` 给出在所有取向上均匀分布的旋转。

`rotations_about(axis, angles)` 给出绕同一轴、角度以度为单位的旋转，用于柱状多晶的晶粒。

`twin_lamellae(cell, layers)` 接受第三个盒子矢量沿 z、原子位于垂直于 z 的等间距面上的周期晶体（例如 z 沿 [111] 的 fcc），以及每个片层的面数，至少为 2。

## 结果 { #results }

`build_polycrystal` 返回带 `grain` 列（编号与种子点一致）、卷回盒内的原子，以及 `info["seeds"]` 中 (G, 3) 的种子点位置，[`add_graphene`](graphene.md) 据此找到晶界。`unit` 的第一个原子位于每个晶粒的种子点上。与自身周期镜像相接的晶粒，遇到的是平移了一个盒子矢量的副本，它一般不是旋转后晶体的晶格矢量，因此那里也形成晶界。

`twin_lamellae` 返回两个片层，共 2 × `layers` 个面，x 和 y 方向同 `cell` 的盒子；相邻片层关于它们之间的面互为镜像，该面是 fcc 的共格孪晶界，盒子沿 z 周期重复它们。原子保留其各列，如质量、类型和电荷，但不保留速度、id、分子编号、镜像标志和计算器给出的结果。

## 错误 { #errors }

下列情况下 `build_polycrystal` 抛出 `InvalidParameter`：结构单元或盒子不是周期的；晶粒数少于一；种子点形状不是 (G, 3)；取向形状不对或不是旋转；柱状多晶的旋转不是绕其轴；盒子沿两个轴都不长于结构单元；柱状时盒子非正交；最小距离为负；结构单元有拓扑而无 `molecule` 列，或拓扑项跨分子。`twin_lamellae` 在晶胞非周期、第三个矢量不沿 z 或前两个不在 xy 平面内、原子不位于等间距面上、晶胞带有拓扑，或 `layers` 不是至少为二的整数时抛出。

## 另见 { #see-also }

- [晶界](grain-boundaries.md)，一次一个晶界。
- [晶界上的石墨烯](graphene.md)。
- [梯度多晶](../../examples/gradient-polycrystals.md)、[石墨烯多晶](../../examples/graphene-polycrystal.md)和[分子多晶](../../examples/molecular-polycrystal.md)。

- atomsk 的 [`--polycrystal`](https://atomsk.univ-lille.fr/doc/en/mode_polycrystal.html)。

<!-- translated from b7da1480685d -->
