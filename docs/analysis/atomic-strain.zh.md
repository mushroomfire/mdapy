# 原子应变

`AtomicStrain` 度量每个原子从参考构型到当前构型的局部变形：von Mises 剪应变和体应变，需要时还给出应变张量和非仿射位移 $D^2_\text{min}$。

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import AtomicStrain
from mdapy.build import build_crystal

a = 3.615
reference = build_crystal("fcc", a, elements="Cu", repeat=(4, 4, 4))

# 晶体连同盒子一起剪切 2 %
shear = np.array([[1, 0.02, 0], [0, 1, 0], [0, 0, 1]])
current = reference.with_box(
    mp.Box(reference.box.matrix @ shear.T), scale_positions=True
)

strain = AtomicStrain(reference, cutoff=3.0)
result = strain.compute(current)
result.shear  # von Mises 剪应变，这里每个原子都相同
current = current.with_columns(result)  # shear_strain, volumetric_strain

# 同时给出应变张量和非仿射位移
result = AtomicStrain(reference, 3.0, strain_tensor=True, d2min=True).compute(current)
result.strain_tensor[0]  # 第一个原子的 (3, 3)

# 多帧相对同一个参考构型：只搜索一次参考构型的近邻
neighbors = mp.NeighborList.build(reference, 3.0)
strain = AtomicStrain(reference, cutoff=3.0, neighbors=neighbors)
```

绕轴扭转的铜棒，离轴越远剪切越大：

```python
from mdapy.build import build_crystal
from mdapy.visualization import render

crystal = build_crystal("fcc", a, elements="Cu", repeat=(10, 10, 20))
center = crystal.box.matrix.diagonal() / 2
p = crystal["positions"] - center
rod = crystal.filter(np.hypot(p[:, 0], p[:, 1]) < 15)
rod = rod.with_box(mp.Box(crystal.box.matrix, pbc=False))

p = rod["positions"] - center
angle = 0.004 * p[:, 2]  # 弧度，沿轴递增
twisted = rod.with_columns(positions=center + np.column_stack([
    p[:, 0] * np.cos(angle) - p[:, 1] * np.sin(angle),
    p[:, 0] * np.sin(angle) + p[:, 1] * np.cos(angle),
    p[:, 2],
]))  # fmt: skip
shear = AtomicStrain(rod, cutoff=3.0).compute(twisted).shear
render(twisted, "images/atomic-strain.png", atoms=p[:, 1] < 0, color=shear, colormap="plasma",
       box=False, view=(0.5, -1, -0.3), width=900, height=600, legend="shear strain")  # fmt: skip
```

![扭转棒中的剪应变](images/atomic-strain.png)

*沿轴剖开的棒：von Mises 剪应变从轴上的零（深色）增大到表面处的约 0.03（黄色），即扭转率 0.004 rad/Å 乘以到轴距离所得值的一半。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `reference` | `System` | | | 参考构型，原子与待比较的体系相同：两者都有 `id` 列时按该列匹配，否则按相同的顺序匹配 |
| `cutoff` | float64 | | Å | 参考构型中距离小于它的近邻定义近邻矢量 |
| `affine` | bool | `False` | | 在参考盒子中度量当前矢量，从而去掉盒子的均匀变形 |
| `strain_tensor` | bool | `False` | | 同时给出每个原子的应变张量 |
| `d2min` | bool | `False` | | 同时计算每个原子的非仿射平方位移 |
| `neighbors` | `NeighborList` | `None` | | 参考构型中至少到 `cutoff` 以内的近邻，用于每个构型；不给时，`compute` 每次在计算过程中自行搜索 |

`compute(system, *, progress=None, cancel=None)` 接收当前构型：即参考构型中的原子，每个原子的移动小于盒子的一半。位置可以卷回盒内。

## 结果 { #results }

返回 `StrainResult`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `shear` | (N,) float64 | | von Mises 剪应变 $\eta_\text{s}$，参考近邻未张成三维时为 NaN；对应的列为 `shear_strain` |
| `volumetric` | (N,) float64 | | 体应变 $\operatorname{tr}\eta / 3$；对应的列为 `volumetric_strain` |
| `strain_tensor` | (N, 3, 3) float64 | | Green–Lagrange 应变 $\eta$，给 `strain_tensor` 时有，否则为 `None` |
| `d2min` | (N,) float64 | Å² | 非仿射平方位移 $D^2_\text{min}$，给 `d2min` 时有，否则为 `None`；对应的列为 `d2min` |

## 错误 { #errors }

截断半径不为正时，构造函数抛出 `InvalidParameter`；体系的原子数或周期方向与参考构型不同，或 id 重复时，`compute` 抛出该异常；某个原子的 id 在参考构型中不存在时抛出 [`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty)。

## 定义 { #definition }

原子 $i$ 的近邻是参考构型中距离小于截断半径的原子（含周期镜像），位于矢量 $\mathbf d^0_j$ 处。它们的当前矢量 $\mathbf d_j$ 由各原子的位移得到：位移在分数坐标中取最近周期镜像，在当前盒子中换算，给 `affine` 时在参考盒子中换算。变形梯度使 $\sum_j |\mathbf d_j - F \mathbf d^0_j|^2$ 最小：

$$
F = \Big(\sum_j \mathbf d_j \mathbf d^{0\,T}_j\Big)\Big(\sum_j \mathbf d^0_j \mathbf d^{0\,T}_j\Big)^{-1},
\qquad
\eta = \tfrac{1}{2}(F^T F - I),
$$

其中 $I$ 为单位张量，$\eta$ 为 Green–Lagrange 应变张量，沿坐标轴的分量为 $\eta_{xx}, \eta_{xy}, \dots$。von Mises 剪应变 $\eta_\text{s}$ 和非仿射平方位移 $D^2_\text{min}$ 为

$$
\eta_\text{s} = \sqrt{\eta_{xy}^2 + \eta_{xz}^2 + \eta_{yz}^2
+ \tfrac{1}{6}\big[(\eta_{xx}-\eta_{yy})^2 + (\eta_{yy}-\eta_{zz})^2 + (\eta_{xx}-\eta_{zz})^2\big]},
\qquad
D^2_\text{min} = \sum_j |\mathbf d_j - F\mathbf d^0_j|^2 .
$$

## 另见 { #see-also }

- OVITO [Atomic strain](https://docs.ovito.org/reference/pipelines/modifiers/atomic_strain.html)。

!!! quote "请引用"
    [Shimizu et al. (2007)](../reference/references.md#shimizu2007)；$D^2_\text{min}$ 另引 [Falk and Langer (1998)](../reference/references.md#falk1998)。

<!-- translated from 00f90cd55a83 -->
