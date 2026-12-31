# 原子应变

原子应变衡量从参考构型到当前构型，每个原子周围的环境变形了多少。由此可以看出材料在哪里屈服：滑移面、剪切带和缺陷周围的区域，剪应变都很突出。在 MDAPY 中它是 `AtomicStrain` 类。

它计算每个原子的 von Mises 剪应变和体应变，还可以按需要计算应变张量和非仿射位移 $D^2_\text{min}$。后者衡量原子的运动中，无法用均匀变形解释的部分：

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

# 许多帧与同一个参考构型比较时，只搜索一次它的近邻
neighbors = mp.NeighborList.build(reference, 3.0)
strain = AtomicStrain(reference, cutoff=3.0, neighbors=neighbors)
```

把铜棒绕轴扭转后，离轴越远，剪应变越大：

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

*沿轴剖开的棒，按 von Mises 剪应变着色。应变从轴上的零（深色）增大到表面处的将近 0.03（黄色）。它等于扭转率 0.004 rad/Å 乘以到轴的距离，再除以二。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `reference` | `System` | | | 参考构型，原子与要比较的体系相同：两者都有 `id` 列时按它对应，否则顺序必须相同 |
| `cutoff` | float64 | | Å | 在参考构型中，距离小于它的近邻用来定义近邻矢量 |
| `affine` | bool | `False` | | 在参考盒子中度量当前的矢量，从而去掉盒子的均匀变形 |
| `strain_tensor` | bool | `False` | | 同时给出每个原子的应变张量 |
| `d2min` | bool | `False` | | 同时计算每个原子的非仿射平方位移 |
| `neighbors` | `NeighborList` | `None` | | 参考构型的近邻列表，截断半径不小于 `cutoff`，用于每个构型；不传入时，每次 `compute` 都重新搜索近邻 |

`compute(system, *, progress=None, cancel=None)` 接受当前构型，它的原子与参考构型相同。位置可以卷回盒内，但相对参考构型，每个原子移动的距离必须小于盒子的一半。

## 结果 { #results }

`compute` 返回 `StrainResult`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `shear` | (N,) float64 | | von Mises 剪应变 $\eta_\text{s}$，参考构型中的近邻没有张成三维空间时为 NaN；它的列是 `shear_strain` |
| `volumetric` | (N,) float64 | | 体应变 $\operatorname{tr}\eta / 3$，对同样的原子为 NaN；它的列是 `volumetric_strain` |
| `strain_tensor` | (N, 3, 3) float64 | | Green–Lagrange 应变 $\eta$，使用 `strain_tensor` 时才有，否则为 `None` |
| `d2min` | (N,) float64 | Å² | 非仿射平方位移 $D^2_\text{min}$，使用 `d2min` 时才有，否则为 `None`；它的列是 `d2min` |

## 错误 { #errors }

如果 `cutoff` 不为正，或者近邻列表不属于参考构型，或者列表的截断半径小于 `cutoff`，构造函数会抛出 `InvalidParameter`。`compute` 会抛出：

- `InvalidParameter`：体系与参考构型的原子数或周期方向不同；
- `InvalidParameter`：需要按 id 对应原子，而 id 有重复；
- [`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty)：某个原子的 id 不在参考构型中，这个异常同时也是 `InvalidParameter`。

## 定义 { #definition }

原子 $i$ 的近邻，是在参考构型中与它的距离小于截断半径的原子，包括周期镜像。在参考构型中，它们相对原子 $i$ 的矢量是 $\mathbf d^0_j$。当前的矢量 $\mathbf d_j$ 由各原子的位移得到。每个位移都用分数坐标取到最近的周期镜像，并在当前盒子中度量；使用 `affine` 时，则在参考盒子中度量。

变形梯度 $F$ 是把旧矢量最好地映射到新矢量的矩阵，它使 $\sum_j |\mathbf d_j - F \mathbf d^0_j|^2$ 最小：

$$
F = \Big(\sum_j \mathbf d_j \mathbf d^{0\,T}_j\Big)\Big(\sum_j \mathbf d^0_j \mathbf d^{0\,T}_j\Big)^{-1},
\qquad
\eta = \tfrac{1}{2}(F^T F - I),
$$

这里 $I$ 是单位矩阵，$\eta$ 是 Green–Lagrange 应变张量，它沿坐标轴的分量是 $\eta_{xx}, \eta_{xy}, \dots$。von Mises 剪应变 $\eta_\text{s}$ 和非仿射平方位移 $D^2_\text{min}$ 为

$$
\eta_\text{s} = \sqrt{\eta_{xy}^2 + \eta_{xz}^2 + \eta_{yz}^2
+ \tfrac{1}{6}\big[(\eta_{xx}-\eta_{yy})^2 + (\eta_{yy}-\eta_{zz})^2 + (\eta_{xx}-\eta_{zz})^2\big]},
\qquad
D^2_\text{min} = \sum_j |\mathbf d_j - F\mathbf d^0_j|^2 .
$$

## 另见 { #see-also }

- [弹性应变](elastic-strain.md)不需要参考构型，就能给出每个原子处晶格的应变。
- OVITO 中同样的分析是 [Atomic strain](https://docs.ovito.org/reference/pipelines/modifiers/atomic_strain.html)。

!!! quote "请引用"
    [Shimizu 等 (2007)](../reference/references.md#shimizu2007)；使用 $D^2_\text{min}$ 时，引用 [Falk 和 Langer (1998)](../reference/references.md#falk1998)。

<!-- translated from 778718d15565 -->
