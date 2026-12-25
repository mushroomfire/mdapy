# 原子位移

`AtomicDisplacement` 给出每个原子相对参考构型中位置的位移，原子按 id 匹配，跨周期边界时取最近镜像。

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

*按位移长度着色的晶体：底部为零，随高度和到轴距离增大。*

## 参数 { #parameters }

`AtomicDisplacement(reference, *, minimum_image=True, affine=False)`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `reference` | `System` | | 参考构型 |
| `minimum_image` | bool | `True` | 沿每个周期方向取参考位置离原子最近的周期镜像 |
| `affine` | bool | `False` | 在参考盒子中度量：先把当前位置映射到其中，从而去掉盒子的均匀变形 |

`compute(system)` 接收当前构型。两个体系都有 `id` 列时按该列匹配原子，顺序任意；没有 id 时，两者的原子必须相同且顺序相同。

## 结果 { #results }

返回 `AtomicDisplacementResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `displacement` | (N, 3) float64 | 每个原子的位移（Å），按体系中的顺序；对应的列为 `displacement` |
| `magnitude` | (N,) float64 | 其长度（Å）；对应的列为 `displacement_magnitude` |

## 错误 { #errors }

当某原子的 id 不在参考构型中、两个体系之一有重复的 id，或在没有 id 时两个体系的原子数不同，`compute` 抛出 `InvalidParameter`。

## 定义 { #definition }

原子的位移为 $\mathbf u = \mathbf x - \mathbf x_0$，其中 $\mathbf x_0$ 是它在参考构型中的位置。给 `affine` 时，先把 $\mathbf x$ 映射到参考盒子中：$\mathbf x \to (\mathbf x - \mathbf o) H^{-1} H_0 + \mathbf o_0$，其中 $H$、$H_0$ 是以盒子矢量为行的矩阵，$\mathbf o$、$\mathbf o_0$ 是原点。给 `minimum_image` 时，把 $\mathbf u$ 沿周期矢量的分数坐标舍入到最近整数，再减去这些整数。

## 另见 { #see-also }

- OVITO [Displacement vectors](https://docs.ovito.org/reference/pipelines/modifiers/displacement_vectors.html)，可带或不带最小镜像以及到参考构型的仿射映射。
- 轨迹上的[均方位移](msd.md)，以及相对参考构型的[原子应变](atomic-strain.md)。

<!-- translated from b08b051d4522 -->
