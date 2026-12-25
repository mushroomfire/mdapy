# 六边形排布的柱状晶粒

在柱状多晶中，每个晶粒都沿一个轴贯穿盒子，晶界是平行于该轴的平面。这样的多晶几乎是二维的，因此可以很薄，模拟起来很快。如果种子点位于三角点阵上，晶粒就是正六边形。

本页构建柱轴沿 [111] 的铜柱状多晶，旋转各晶粒，使每条晶界都是大角晶界，然后弛豫原子。

## 沿柱轴的结构单元 { #the-unit-along-the-columns }

柱体沿 z 方向，因此结构单元的 [111] 方向沿 z。绕 [111] 旋转 120° 后 fcc 不变，旋转 60° 则得到它的孪晶。

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal, build_polycrystal

a = 3.615
unit = build_crystal(
    "fcc", a, elements="Cu", orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)]
)
unit.box.matrix[2, 2]  # 6.26 Å，三个 (111) 面
```

## 三角点阵上的种子点 { #seeds-on-a-triangular-lattice }

$d \times d\sqrt{3}$ 的矩形包含间距为 $d$ 的三角点阵的两个格点。把它重复 3 × 2 次，得到十二个宽 40 Å 的晶粒：

```python
d = 40.0
cells = (3, 2)
pair = np.array([[0.0, 0.0, 0.0], [d / 2, d * np.sqrt(3) / 2, 0.0]])
seeds = np.vstack(
    [
        pair + [i * d, j * d * np.sqrt(3), 0.0]
        for i in range(cells[0])
        for j in range(cells[1])
    ]
)
len(seeds)  # 12
```

## 绕柱轴旋转 { #turns-about-the-column-axis }

每个晶粒绕 z 旋转各自的角度。由于 fcc 旋转 120° 后看起来不变，两个晶粒最多相差 60°，相差 60° 时互为孪晶。如果相差小于约 15°，晶界就只是一排分立的位错。

三角点阵的格点可以分成三类，使任意两个相邻格点都不同类。给这三类分别取角度 0°、20° 和 40°，再给每个晶粒加上一个小的随机角度，这样每条晶界都是大角晶界。

```python
from mdapy.build import rotations_about

family = [
    (i - k) % 3 for i in range(cells[0]) for j in range(cells[1]) for k in range(2)
]
rng = np.random.default_rng(3)
angles = 20.0 * np.array(family) + rng.uniform(-2.0, 2.0, len(seeds))
rotations = rotations_about("z", angles)
```

盒子沿 z 不比结构单元长，因此得到的是柱状多晶。`build_polycrystal` 把盒子沿 z 的长度设为结构单元的长度，每个晶粒都贯穿它。

```python
box = mp.Box([cells[0] * d, cells[1] * d * np.sqrt(3), 1.0])
columns = build_polycrystal(unit, box, seeds, orientations=rotations)
len(columns), columns.box.matrix[2, 2]  # 8531 个原子，6.26 Å
```

## 弛豫 { #relax }

用 Zhou 等人的铜 EAM 势函数弛豫原子位置：

```python
from mdapy.calculators import EAM
from mdapy.simulation import minimize

result = minimize(columns, EAM.zhou(["Cu"]), max_force=0.05)
relaxed = result.system
result.converged  # True
```

## 每条晶界都是大角晶界 { #every-boundary-is-of-high-angle }

如果一个晶粒中的某个原子在另一个晶粒中有近邻，这两个晶粒就相接。它们的取向差是两者角度之差；由于 [111] 轴的对称性，相差 120° 的整数倍视为相同：

```python
grain = relaxed.table["grain"].to_numpy()
nl = mp.NeighborList.build(relaxed, 3.0)
across = grain[nl.i] < grain[nl.j]
pairs = np.stack([grain[nl.i][across], grain[nl.j][across]], axis=1)
pairs = np.unique(pairs, axis=0)  # 每对相接的晶粒，只计一次
turn = np.abs(angles[pairs[:, 0]] - angles[pairs[:, 1]]) % 120.0
misorientation = np.minimum(turn, 120.0 - turn)
len(pairs)  # 36：每个晶粒与另外六个相接
misorientation.min(), misorientation.max()  # 17.2 度和 42.6 度
```

## 图像 { #a-picture }

沿柱体方向观察，原子分别按结构和按晶粒着色：

```python
from mdapy.identify import CommonNeighborAnalysis
from mdapy.visualization import render

cna = CommonNeighborAnalysis().compute(relaxed)
cna.counts()  # 大部分为 fcc；晶界处为 "other"
render(
    relaxed,
    "images/columns.png",
    color=cna,
    view="top",
    width=1200,
    height=900,
    legend=True,
)
render(
    relaxed,
    "images/grains.png",
    color="grain",
    colormap="labels",
    view="top",
    width=1200,
    height=900,
    legend=True,
)
```

| 按结构：fcc 为蓝色，hcp 为红色，bcc 为琥珀色，其他为白色 | 按晶粒 |
|---|---|
| ![按结构着色的柱状晶粒](images/columns.png) | ![按晶粒着色的柱状晶粒](images/grains.png) |

弛豫之后，所有晶界都仍然存在，其中大多数是连续的白色原子线。线上的缺口是晶体连续的地方，大多出现在只相差约 20° 的晶粒之间。

## 另见 { #see-also }

- [多晶与孪晶](../structures/build/polycrystals.md)和[能量最小化](../simulation/minimize.md)。
- [EAM](../simulation/potentials/eam.md)。
- [共近邻分析](../analysis/cna.md)和[渲染](../analysis/visualization/rendering.md)。

下一篇：[梯度多晶](gradient-polycrystals.md)。

<!-- translated from dc3e1070046d -->
