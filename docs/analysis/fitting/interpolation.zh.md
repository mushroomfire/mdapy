# 插值 { #interpolation }

只知道一个量在某些点处的值时，用插值可以计算这些点之间的值，例如在少数几个 DFT 计算的晶格常数之间求能量。三次样条是通过每个已知值的光滑曲线，它的一阶和二阶导数连续。由它还可以得到斜率、曲率和积分。

在 `mdapy.fitting` 中，`Spline` 对一条线上各点的值插值，`GridSpline` 对矩形网格上的值插值。下面的例子在八个晶格常数之间对铜的能量插值：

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

一个 `Spline` 可以包含共用同一组 x 的几条曲线。请把它们作为 `y` 的各列给出。这时，样条的值会多出一个轴。

## 参数 { #parameters }

`Spline(x, y, *, boundary="not-a-knot", slopes=None, extrapolate=False)`：

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `x` | (n,) float64 | | 各点，严格递增，两个或更多 |
| `y` | (n,) 或 (n, m) float64 | | 各点处的值，或 m 条曲线的值 |
| `boundary` | str | `"not-a-knot"` | 两端的条件，`BOUNDARIES` 之一：`"not-a-knot"` 使三阶导数在第二个点和倒数第二个点处连续；`"natural"` 使两端的二阶导数为零；`"clamped"` 使用 `slopes` 中的一阶导数；`"periodic"` 得到周期性的曲线，首尾两个值必须相等 |
| `slopes` | (2,) 或 (2, m) float64 | `None` | 两端的一阶导数，只用于 `"clamped"` |
| `extrapolate` | bool | `False` | 在各点的范围以外，延续第一段和最后一段三次多项式。否则那里的值为 NaN；对于 `"periodic"`，则是周期性重复的曲线的值 |

`GridSpline(x, y, z, *, boundary="not-a-knot", extrapolate=False)`：

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `x`、`y` | (nx,) 和 (ny,) float64 | | 两个轴上的各点，都严格递增，每个轴两个或更多 |
| `z` | (nx, ny) float64 | | 网格上的值 |
| `boundary` | str 或 (str, str) | `"not-a-knot"` | 两个轴共用的条件，或每个轴各一个，与 `Spline` 相同，但没有 `"clamped"`；`"periodic"` 用于以网格为周期重复的曲面 |
| `extrapolate` | bool | `False` | 与 `Spline` 相同 |

使用 `"not-a-knot"` 时，四个点得到一条三次曲线，三个点得到一条抛物线，两个点得到一条直线。

## 结果 { #results }

| 方法或属性 | 返回 |
|---|---|
| `Spline(at, derivative=0)` | 各点 `at` 处的 float64 值，或它们的 1 到 3 阶导数。结果的形状与 `at` 相同；有 m 条曲线时，后面再加上 (m,) |
| `Spline.integral(start, end)` | 从 start 到 end 的积分，是一个 float64；有 m 条曲线时是 (m,) float64 |
| `GridSpline(x, y, *, dx=0, dy=0)` | 各点处的 float64 值或导数，x 和 y 按广播规则配合 |
| `x`、`y`、`boundary` | 你给出的点、值和条件 |

## 周期性的曲面 { #a-periodic-surface }

有些曲面以一个晶胞为周期重复，例如晶体的一半相对另一半平移时的能量。这时，一个稀疏的周期性网格上的值就足以得到整个曲面：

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

![稀疏的周期性网格和通过它的样条](images/interpolation.png)

*能量随正方形晶胞中的平移的变化。左：9 × 9 个值。右：通过它们的周期性样条，画出两个晶胞。*

## 错误 { #errors }

遇到下面的情况，样条会抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)：

- 各点不是严格递增的，或者不是有限的；
- 值的形状不对；
- 边界条件未知；
- `"clamped"` 没有给出 `slopes`，对其他边界条件给出了它，或者它的形状不对；
- 周期性样条的首尾两个值不同；
- 导数的阶数超出范围；
- 积分的端点超出各点的范围，而样条不外推。

## 定义 { #definition }

在相邻两点之间的每个区间上，样条是一个三次多项式。在每个点处，相邻的两个三次多项式的值、一阶导数和二阶导数都相等。这样还剩下两个自由条件，由 `boundary` 决定。

`GridSpline` 先沿 y 作样条，再对它们沿 x 作样条。它在网格的各点处通过给定的值。在网格的任一条线上，它等于通过这条线上各值的 `Spline`。

## 另见 { #see-also }

- [曲线拟合](curve-fitting.md)得到的曲线从有噪声的值附近经过，而不是通过它们。

<!-- translated from 09acba8f7f9a -->
