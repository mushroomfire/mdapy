# 弯曲与扭转

`bend` 把薄片、平板模型或纳米线弯到圆柱的一段弧上，`twist` 让各个横截面绕一根轴转动。两者都只按几何关系移动原子。需要用结果的能量之前，先用势函数弛豫。

## 弯曲与卷曲 { #bending }

盒子沿某一方向的长度会变成一段圆弧，圆心角由你指定。中性面默认位于厚度的正中间，长度保持不变。下面把一条石墨烯卷成管：

```python
from mdapy.build import build_crystal
from mdapy.transform import bend, orthogonal_cell, replicate, twist

graphene = orthogonal_cell(build_crystal("graphene", 2.46, c=10.0, elements="C"))
sheet = replicate(graphene, (10, 4, 1))  # 沿 x 长 24.6 Å，周期性
tube = bend(sheet, 360)  # 沿 x 弯曲，轴沿 y
curved = bend(sheet, 120)  # 三分之一个圆
```

拓扑不变。跨过薄片周期边界的键仍然连着原来那两个原子，即使弯曲角小于 360°、两端已经分开也是如此。这种情况下，应当弯完再建键。

盒子的矢量要沿 x、y、z。`along` 是被弯曲的方向，`axis` 是圆柱轴的方向，第三个方向是厚度方向。默认 `along="x"`、`axis="y"`，厚度沿 z。角度为正时两端向 +z 弯，为负时向 −z 弯。

记 $\theta$ 为以弧度表示的角度，$L$ 为盒子沿 `along` 的长度，$R = L/\theta$。到中性面 $h_0$ 的高度为 $h$ 的原子落在半径 $R - (h - h_0)$ 的圆上。所以沿弧方向的距离缩放为原来的 $1 - (h - h_0)/R$ 倍，沿轴向和厚度方向的距离不变。应变从中性面到两个表面线性增大。

弯曲之后，盒子只在 `axis` 方向可能保持周期性，而且原来是周期的才行。另外两个方向上，盒子比原子的范围宽 `vacuum`。弯到 360° 时，周期性薄片首尾闭合，结果和[纳米管](nanotubes.md)一样。沿 `along` 方向不是周期性的薄片，只要两端还不会相碰，可以弯任意角度。

## 扭转 { #twisting }

`twist` 让每个原子绕一根轴转动，转角与它到盒子底部的高度成正比。给定的角度是整个盒子长度 $L$ 上的总转角，距轴 $r$ 处的剪切应变是 $\theta r/L$。

```python
import mdapy as mp
from mdapy.build import build_crystal

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(4, 4, 20))
wire = crystal.with_box(mp.Box(crystal.box.matrix, pbc=(False, False, True)))
twisted = twist(wire, 90)  # 在 72.3 Å 上扭 90°
back = twist(twisted, -90)
```

不给 `center` 时，轴过原子的平均位置。结构没有旋转对称性时，要撤销扭转，两次调用应给同一个 `center`。

扭转后的结构在垂直于轴的方向上不再是周期性的。沿轴方向只有当角度是 360° 的整数倍时才保持周期性，因为其他转角与盒子上方的周期镜像对不上。周期性结构的原子会先卷回盒内。如果横截面有旋转对称性，而且这个角度正好是它的对称操作，可以自己把轴向改回周期性：`system.with_box(mp.Box(system.box.matrix, system.box.origin, pbc=(False, False, True)))`。

## 示意图 { #picture }

```python
import numpy as np
from mdapy.transform import create_bonds
from mdapy.visualization import render, write_png

options = dict(box=False, width=380, height=380)
pictures = [
    render(
        create_bonds(bend(sheet, angle), 1.6),
        bonds="topology",
        representation="ball_and_stick",
        view=(0.25, 0.9, -0.35),
        **options,
    )
    for angle in (120, 240, 360)
]
side = (-1.0, 0.25, -0.15)
pictures += [render(s, view=side, **options) for s in (wire, twisted)]
write_png("images/bending.png", np.hstack(pictures))
```

![弯曲和卷成管的石墨烯条带，以及扭转前后的铜纳米线](images/bending.png)

*从左到右：弯 120°、弯 240°、卷到 360° 的石墨烯条带，扭转前和扭转 90° 后的铜纳米线。*

## 参数 { #parameters }

`mdapy.transform.bend(system, angle, *, along="x", axis="y", neutral=None, vacuum=10.0, vectors=("velocities", "forces", "displacement"))`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 原子，盒子矢量沿 x、y、z；见 [`orthogonal_cell`](orthogonal-cell.md) |
| `angle` | float64 | | 度 | 圆弧的角度，从 −360 到 360 |
| `along` | int32 或 str | `"x"` | | 被弯曲的方向 |
| `axis` | int32 或 str | `"y"` | | 圆柱轴的方向 |
| `neutral` | float64 | 原子范围的中间 | Å | 中性面在厚度方向上的坐标 |
| `vacuum` | float64 | 10 | Å | 垂直于轴的方向上，新盒子比原子范围宽多少 |
| `vectors` | str 序列 | `velocities`, `forces`, `displacement` | | 随原子一起转动的矢量列 |

`mdapy.transform.twist(system, angle, *, axis="z", center=None, vectors=("velocities", "forces", "displacement"))`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 原子，盒子沿 `axis` 的矢量垂直于另外两个矢量 |
| `angle` | float64 | | 度 | 整个盒子长度上的总转角，可以超过 360 |
| `axis` | int32 或 str | `"z"` | | 扭转轴 |
| `center` | (3,) float64 | 原子的平均位置 | Å | 轴经过的一个点 |
| `vectors` | str 序列 | `velocities`, `forces`, `displacement` | | 随原子一起转动的矢量列 |

## 结果 { #results }

两个函数都返回一个新的 `System`，原子和顺序都不变。`vectors` 中每个原子的矢量随该原子的转动一起转，所以速度相对局部坐标系的方向不变。要让磁矩也一起转动，在 `vectors` 中加上 `magmoms`。其他列、拓扑和 `info` 不变，只有不再是周期性的方向上镜像标志会变为 0。角度为 0 时返回原来的体系本身。

## 错误 { #errors }

遇到下面的情况，两个函数都会抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)：角度不是有限数；方向不是 x、y、z；盒子矢量的朝向不符合上面的要求；`vectors` 中的某一列不是每个原子三个数。遇到下面的情况，`bend` 也会抛出：

- `along` 和 `axis` 是同一个方向，或者 `vacuum` 不是正数；
- 角度超出 ±360°；
- 有原子位于曲率中心处或越过了中心，也就是半径 $L/\theta$ 相对厚度太小；
- 沿 `along` 不是周期性的体系，两端会相碰。

## 另见 { #see-also }

- [仿射变换](affine.md)让所有原子一起做同样的平移、旋转和应变。

<!-- translated from aa5bdce1afe6 -->
