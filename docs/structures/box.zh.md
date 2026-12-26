# 模拟盒子

一个 `Box` 包括三个晶格矢量、一个角点的位置，以及每个方向是不是周期的。盒子本身不会改变，凡是要改变它的操作，都返回一个新盒子。

```python
import numpy as np
from mdapy import Box

box = Box([10.0, 10.0, 12.0])  # 正交盒子
hexagonal = Box.from_lengths_angles(2.5, 2.5, 4.0, gamma=120.0)
slab = Box(np.diag([10.0, 10.0, 30.0]), pbc=[True, True, False])

positions = np.array([[11.0, -1.0, 5.0], [3.0, 4.0, 25.0]])
wrapped, image = box.wrap(positions)
# wrapped: [[1, 9, 5], [3, 4, 1]]   image: [[1, -1, 0], [0, 0, 2]]
box.minimum_image([[9.0, 0.0, 0.0]])  # [[-1, 0, 0]]
```

## 创建盒子 { #creating-a-box }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `matrix` | float64、(3,) float64 或 (3, 3) float64 | | Å | 盒子的大小和形状。一个数表示立方体，三个数表示正交盒子。(3, 3) 数组可以表示任意形状的盒子，每一**行**是一个晶格矢量，依次为 **a**、**b**、**c**。 |
| `origin` | (3,) float64 | (0, 0, 0) | Å | 三个晶格矢量的起点，也就是盒子的一个角。 |
| `pbc` | bool 或 (3,) bool | `True` | | 沿 **a**、**b**、**c** 是否周期。 |

还可以用下面的方式创建盒子：

| 构造方法 | 含义 |
|---|---|
| `Box.from_lengths_angles(a, b, c, alpha=90, beta=90, gamma=90, origin, pbc)` | 由边长（Å）和夹角（度）创建（alpha 在 **b** 与 **c** 之间，beta 在 **a** 与 **c** 之间，gamma 在 **a** 与 **b** 之间）。** a** 沿 x 轴，**b** 在 xy 平面内。 |
| `Box.from_lammps(lo, hi, tilt=(0, 0, 0), pbc)` | 由 LAMMPS 的边界 `(xlo, ylo, zlo)`、`(xhi, yhi, zhi)` 和倾斜因子 `(xy, xz, yz)` 创建。 |
| `Box.enclosing(positions, padding=1.0)` | 包住一组原子的非周期正交盒子，用于分子和团簇。 |

如果晶格矢量中有的数值不是有限数、形状不对或线性相关，或者 `origin`、`pbc` 无效，`Box` 会抛出 [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter)。

## 属性 { #properties }

| 名称 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `matrix` | (3, 3) float64 | Å | 晶格矢量，每行一个。 |
| `origin` | (3,) float64 | Å | 盒子的角点，即三个矢量的起点。 |
| `pbc` | (3,) bool | | 每个方向是否周期。 |
| `inverse` | (3, 3) float64 | 1/Å | `matrix` 的逆矩阵。 |
| `volume` | float64 | Å³ | 体积。 |
| `lengths` | (3,) float64 | Å | **a**、**b**、**c** 的长度。 |
| `angles` | (3,) float64 | 度 | 夹角 alpha、beta、gamma。 |
| `thickness` | (3,) float64 | Å | 每一对相对的面之间的距离。 |
| `is_orthogonal` | bool | | 晶格矢量是否分别沿 +x、+y、+z 方向。 |

这些数组都是只读的。用 `==` 比较两个盒子时，所有数值完全相同才算相等。要在一定容差内比较，用 `box.allclose(other)`。

## 坐标 { #coordinates }

| 方法 | 返回 |
|---|---|
| `to_fractional(positions)` | 分数坐标：以晶格矢量为单位，从 `origin` 算起。 |
| `to_cartesian(fractional)` | 位置，单位 Å。 |
| `wrap(positions)` | `(wrapped, image)`：沿周期方向卷回盒内的位置，以及整数的镜像标志。 |
| `minimum_image(vectors)` | 每个位移矢量的最短周期镜像。 |
| `to_lammps()` | LAMMPS 要求的受限三斜形式的盒子，以及位置和其他矢量需要做的旋转。 |

## 约定 { #conventions }

把晶格矢量作为矩阵 \(H\) 的各行，位置 \(\mathbf r\) 的分数坐标就是 \(\mathbf s = (\mathbf r - \mathbf r_0) H^{-1}\)，其中 \(\mathbf r_0\) 是原点。

**卷回盒内**（wrapping）就是沿周期方向把一个位置移进盒子。镜像标志 \(\mathbf n = \lfloor \mathbf s \rfloor\) 说明这个位置原来在盒子的哪个周期镜像里，沿其他方向为零。卷回后的位置沿周期方向满足 \(0 \le s_i < 1\)，原来的位置是 \(\mathbf r = \mathbf r_\text{wrapped} + \mathbf n H\)，只差舍入误差。

一个矢量的**最小镜像**（minimum image）是它最短的周期镜像。盒子无论什么形状，倾斜得多厉害，`minimum_image` 都能找到它。

晶格矢量 \(i\) 方向的**厚度**（thickness），是另外两个矢量所张成的那两个面之间的距离。

**LAMMPS 形式。** LAMMPS 要求 **a** 沿 +x 方向，**b** 在 xy 平面内，对角元为正：\(H' = \begin{pmatrix} l_x & 0 & 0\\ xy & l_y & 0\\ xz & yz & l_z \end{pmatrix}\)。`to_lammps()` 把盒子旋转成这种形式，\(H' = HQ\)。结果包括边界 `lo` 和 `hi`、倾斜因子 `tilt`，以及矩阵 \(Q\)，即 `rotation`。位置、速度和其他所有矢量也要同样旋转：\(\mathbf v\) 变成 \(\mathbf v Q\)。

如果盒子已经是这种形式，就不再旋转，\(Q\) 是单位矩阵。LAMMPS 不接受左手系的晶格矢量，所以遇到这种盒子，`to_lammps()` 会先交换 **b** 和 **c**，把它们变成右手系，描述的仍然是同一个晶格。

<!-- translated from cac98b54b5ed -->
