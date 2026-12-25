# 插值 { #interpolation }

`mdapy.fitting.Spline` 过一条直线上各点的数值作三次样条，`GridSpline` 过矩形网格上的数值作样条：经过每个数值、一阶和二阶导数连续的曲线或曲面，用于求点间数值、斜率、曲率和积分。

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.fitting import Spline

# 八个晶格常数下铜的每原子能量
potential = EAM.zhou(["Cu"])
a = np.linspace(3.45, 3.80, 8)
energy = np.array(
    [
        potential.compute(build_crystal("fcc", s, elements="Cu"), ("energy",)).energy
        / 4
        for s in a
    ]
)

curve = Spline(a, energy)
fine = np.linspace(3.45, 3.80, 3501)
best = fine[np.argmin(curve(fine))]  # Å，3.615
curve(best)  # eV，-3.540
curve(best, 2)  # eV/Å²，7.09：最小值处的曲率
curve.integral(3.5, 3.7)  # eV Å
curve(3.9)  # NaN：数据点范围之外没有值
```

`Spline` 可以一次处理过相同点的多条曲线，即 `y` 的各列；此时它的值多一个轴。

## 参数 { #parameters }

`Spline(x, y, *, boundary="not-a-knot", slopes=None, extrapolate=False)`：

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `x` | (n,) float64 | | 数据点，严格递增，两个或更多 |
| `y` | (n,) or (n, m) float64 | | 各点的数值，或 m 条曲线的 |
| `boundary` | str | `"not-a-knot"` | 两端的条件，`BOUNDARIES` 之一：`"not-a-knot"`，第二个和倒数第二个点处三阶导数连续；`"natural"`，二阶导数为零；`"clamped"`，一阶导数由 `slopes` 给出；`"periodic"`，首末数值相等的周期曲线 |
| `slopes` | (2,) or (2, m) float64 | `None` | 两端的一阶导数，用于 `"clamped"` |
| `extrapolate` | bool | `False` | 把两端的三次曲线延续到数据点之外；否则该处的值为 NaN，`"periodic"` 时按周期重复 |

`GridSpline(x, y, z, *, boundary="not-a-knot", extrapolate=False)`：

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `x`, `y` | (nx,) and (ny,) float64 | | 沿两个轴的数据点，各自严格递增，两个或更多 |
| `z` | (nx, ny) float64 | | 网格上的数值 |
| `boundary` | str or (str, str) | `"not-a-knot"` | 沿每个轴的条件，同 `Spline`，但没有 `"clamped"`；随网格重复的曲面用 `"periodic"` |
| `extrapolate` | bool | `False` | 同 `Spline` |

用 `"not-a-knot"` 时，三个或四个点给出一条三次曲线或抛物线，两个点给出直线。

## 结果 { #results }

| 方法或属性 | 返回 |
|---|---|
| `Spline(at, derivative=0)` | float64 值，或 1 到 3 阶导数，位于任意形状的点处，m 条曲线时后接 (m,) |
| `Spline.integral(start, end)` | float64 或 (m,) float64，从 start 到 end 的积分 |
| `GridSpline(x, y, *, dx=0, dy=0)` | 各点处的 float64 值或导数，x 和 y 一起广播 |
| `x`, `y`, `boundary` | 给定的点、数值和条件 |

晶格平移上的能量曲面随晶格的晶胞重复；这类数值的一个粗周期网格即可给出整个曲面：

```python
from mdapy.fitting import GridSpline
from mdapy.visualization import plot

# 正方晶胞平移上的能量：9 乘 9 网格，最后一行和
# 最后一列与第一行、第一列相同
x = y = np.linspace(0.0, 1.0, 9)
z = np.cos(2 * np.pi * x)[:, None] ** 2 + 0.5 * np.sin(2 * np.pi * y)[None, :] ** 2
surface = GridSpline(x, y, z, boundary="periodic")
fine = np.linspace(0.0, 2.0, 201)  # 两个晶胞
fx, fy = np.meshgrid(fine, fine, indexing="ij")
with plot.style():
    fig, (left, right) = plot.figure("double", 70, ncols=2)
    left.pcolormesh(x, y, z.T, shading="nearest")
    left.set_title("9 × 9 values")
    right.pcolormesh(fine, fine, surface(fx, fy).T, shading="gouraud")
    right.set_title("the periodic spline, two cells")
    for ax in (left, right):
        ax.set_aspect("equal")
        ax.set_xlabel("shift along x")
    left.set_ylabel("shift along y")
    plot.save(fig, "images/interpolation", formats=("png",))
```

![一个粗周期网格和经过它的样条](images/interpolation.png)

## 错误 { #errors }

点不严格递增或不是有限值、数值形状不对、边界未知、缺少斜率或形状不对、周期数值两端不同、导数阶数超出范围，以及不外推的样条的积分限超出数据点时，抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)。

## 定义 { #definition }

在相邻点之间的每个区间上样条是一条三次曲线。各三次曲线在每个点处数值、一阶和二阶导数相等，剩下两个条件可以选择，由 `boundary` 设定。`GridSpline` 是沿 y 的样条再沿 x 作的样条：它在网格每个点处取给定的值，沿网格任意一条线即是过那些值的 `Spline`。

## 另见 { #see-also }

- [曲线拟合](curve-fitting.md)：从带噪声的数值附近穿过，而不经过它们。

<!-- translated from f5a3a6074185 -->
