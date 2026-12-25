# 模拟盒子

`Box` 描述模拟盒子：三个晶格矢量、一个角点的位置，以及每个方向是否周期。盒子从不改变；会改变它的操作返回一个新盒子。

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
| `matrix` | float64、(3,) float64 或 (3, 3) float64 | | Å | 一个数给出立方体；三个数给出正交盒子；(3, 3) 数组给出一般盒子，其各**行**是晶格矢量 **a**、**b**、**c**。 |
| `origin` | (3,) float64 | (0, 0, 0) | Å | 晶格矢量出发处的角点位置。 |
| `pbc` | bool 或 (3,) bool | `True` | | 沿 **a**、**b**、**c** 的周期性。 |

其他构造方法：

| 构造方法 | 含义 |
|---|---|
| `Box.from_lengths_angles(a, b, c, alpha=90, beta=90, gamma=90, origin, pbc)` | 以 Å 为单位的边长和以度为单位的夹角（alpha 在 **b** 与 **c** 之间，beta 在 **a** 与 **c** 之间，gamma 在 **a** 与 **b** 之间）。**a** 沿 x 轴，**b** 在 xy 平面内。 |
| `Box.from_lammps(lo, hi, tilt=(0, 0, 0), pbc)` | LAMMPS 的边界 `(xlo, ylo, zlo)`、`(xhi, yhi, zhi)` 和倾斜因子 `(xy, xz, yz)`。 |
| `Box.enclosing(positions, padding=1.0)` | 包围一组位置的非周期正交盒子，用于分子和团簇。 |

晶格矢量含非有限值或线性相关时抛出 [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter)。

## 属性 { #properties }

| 名称 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `matrix` | (3, 3) float64 | Å | 晶格矢量，每行一个。 |
| `origin` | (3,) float64 | Å | 盒子的角点。 |
| `pbc` | (3,) bool | | 周期性。 |
| `inverse` | (3, 3) float64 | 1/Å | `matrix` 的逆。 |
| `volume` | float64 | Å³ | 体积。 |
| `lengths` | (3,) float64 | Å | **a**、**b**、**c** 的长度。 |
| `angles` | (3,) float64 | 度 | alpha、beta、gamma。 |
| `thickness` | (3,) float64 | Å | 每对相对面之间的距离。 |
| `is_orthogonal` | bool | | 晶格矢量是否分别沿 +x、+y、+z 方向。 |

这些数组是只读的。当所有值完全相同时，两个盒子用 `==` 比较相等；`box.allclose(other)` 在容差范围内比较两个盒子。

## 坐标 { #coordinates }

| 方法 | 返回 |
|---|---|
| `to_fractional(positions)` | 以晶格矢量为单位、相对于 `origin` 的坐标。 |
| `to_cartesian(fractional)` | 以 Å 为单位的位置。 |
| `wrap(positions)` | `(wrapped, image)`：沿周期方向映射进盒子的位置，以及整数镜像标志。 |
| `minimum_image(vectors)` | 每个位移矢量的最短周期镜像。 |
| `to_lammps()` | LAMMPS 受限三斜形式的盒子，以及需要施加于位置和其他矢量的旋转。 |

## 约定 { #conventions }

以晶格矢量为矩阵 \(H\) 的行时，位置 \(\mathbf r\) 的分数坐标为 \(\mathbf s = (\mathbf r - \mathbf r_0) H^{-1}\)，其中 \(\mathbf r_0\) 是原点。

**卷回盒内**（wrapping）给出沿周期方向的镜像标志 \(\mathbf n = \lfloor \mathbf s \rfloor\)，使卷回后的位置满足 \(0 \le s_i < 1\) 且 \(\mathbf r = \mathbf r_\text{wrapped} + \mathbf n H\)。把一个位置平移整数个晶格矢量再卷回，得到与原来完全相同的数值。

**最小镜像**（minimum image）对倾斜因子不超过相应边长一半的任何盒子返回每个矢量的最短周期镜像，这也是 LAMMPS 采用的限制。

**厚度**（thickness）是不被晶格矢量 \(i\) 穿过的两个面之间的距离。

**LAMMPS 形式。** LAMMPS 要求 **a** 沿 +x 方向、**b** 在 xy 平面内，且对角元为正：\(H' = \begin{pmatrix} l_x & 0 & 0\\ xy & l_y & 0\\
xz & yz & l_z \end{pmatrix}\)。`to_lammps()` 返回 \(H'\) 以及满足 \(H' = HQ\) 的旋转 \(Q\)；每个矢量 \(\mathbf v\)（包括位置和速度）变为 \(\mathbf v Q\)。已经是这种形式的盒子原样返回，\(Q\) 为单位矩阵。对于 LAMMPS 不接受的左手系晶格矢量，`to_lammps()` 通过交换 **b** 和 **c** 将其变为右手系，描述的仍是同一晶格。

<!-- translated from 3d0d37e112f8 -->
