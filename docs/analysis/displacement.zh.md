# 原子位移

原子位移表示每个原子相对参考构型（例如模拟的第一帧）中的位置移动了多远、朝哪个方向移动。由此可以看出，变形时、滑动的表面附近或缺陷周围，哪些原子移动了。在 MDAPY 中它是 `AtomicDisplacement` 类。它按 id 对应原子，跨过周期边界时取最近的镜像：

```python
import numpy as np
from mdapy.analysis import AtomicDisplacement
from mdapy.build import build_crystal

reference = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 16))
reference = reference.with_columns(id=np.arange(1, len(reference) + 1))

# 绕 z 扭转的晶体：每一层转过一个随 z 增大的角度
center = reference.box.matrix.diagonal()[:2] / 2
x = reference["positions"]
angle = 0.2 * x[:, 2] / reference.box.matrix[2, 2]
c, s = np.cos(angle), np.sin(angle)
turned = x.copy()
turned[:, 0] = center[0] + c * (x[:, 0] - center[0]) - s * (x[:, 1] - center[1])
turned[:, 1] = center[1] + s * (x[:, 0] - center[0]) + c * (x[:, 1] - center[1])
twisted = reference.with_columns(positions=turned)

result = AtomicDisplacement(reference).compute(twisted)
result.displacement  # (N, 3) Å
result.magnitude  # Å，顶部远离轴处最大
twisted = twisted.with_columns(result)  # displacement, displacement_magnitude
```

```python
from mdapy.visualization import render

render(
    twisted,
    "images/displacement.png",
    color="displacement_magnitude",
    colormap="plasma",
    view=[1, -1, 0.6],
    width=500,
    height=600,
    legend="displacement (Å)",
)
```

![扭转晶体的位移](images/displacement.png)

*扭转的晶体，按位移的长度着色。位移在底部为零，随高度和到轴的距离增大。*

## 参数 { #parameters }

`AtomicDisplacement(reference, *, minimum_image=True, affine=False)`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `reference` | `System` | | 参考构型 |
| `minimum_image` | bool | `True` | 沿每个周期方向，取参考位置离原子最近的周期镜像 |
| `affine` | bool | `False` | 先把当前位置映射到参考盒子中，从而去掉盒子的均匀变形 |

`compute(system)` 接受当前构型。如果两个体系都有 `id` 列，原子就按它对应，顺序可以任意。这时体系也可以只包含参考构型中的一部分原子。没有 id 时，两个体系的原子和顺序都必须相同。

使用 `minimum_image=True` 时，原子移动的距离必须小于盒子的一半，因为只考虑最近的镜像。如果路径更长，请使用展开后的位置，并设 `minimum_image=False`。

## 结果 { #results }

`compute` 返回 `AtomicDisplacementResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `displacement` | (N, 3) float64 | 每个原子的位移（Å），按体系中的顺序排列；它的列是 `displacement` |
| `magnitude` | (N,) float64 | 位移的长度（Å）；它的列是 `displacement_magnitude` |

## 错误 { #errors }

遇到下面的情况，`compute` 会抛出 `InvalidParameter`：

- 某个原子的 id 不在参考构型中，这个异常同时也是 [`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty)，与其他使用参考构型的分析相同；
- 两个体系之一中有重复的 id；
- 两个体系的原子数不同，又不是按 id 对应。

## 定义 { #definition }

原子的位移是 $\mathbf u = \mathbf x - \mathbf x_0$，其中 $\mathbf x$ 是它当前的位置，$\mathbf x_0$ 是它在参考构型中的位置。

使用 `affine` 时，先把当前位置映射到参考盒子中：$\mathbf x \to (\mathbf x - \mathbf o) H^{-1} H_0 + \mathbf o_0$。这里 $H$ 和 $H_0$ 分别是以当前盒子和参考盒子的矢量为行的矩阵，$\mathbf o$ 和 $\mathbf o_0$ 是这两个盒子的原点。

使用 `minimum_image` 时，把 $\mathbf u$ 沿各周期矢量的分数坐标舍入到最近的整数，再减去这些整数。

## 另见 { #see-also }

- OVITO 中同样的分析是 [Displacement vectors](https://docs.ovito.org/reference/pipelines/modifiers/displacement_vectors.html)，也有最近镜像和仿射映射这两个选项。
- [均方位移](msd.md)把轨迹中各原子的位移取平均。
- [原子应变](atomic-strain.md)衡量每个原子周围相对参考构型的变形。

<!-- translated from edbb7c227acb -->
