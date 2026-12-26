# 仿射变换

用 `mdapy.transform.affine` 可以平移、旋转、剪切或缩放一个体系，和 OVITO 的 affine transformation 修改器一样。变换作用于原子、它们的速度等矢量，以及盒子。

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.transform import affine

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))
shear = [[1.0, 0.3, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
sheared = affine(crystal, shear)  # x 增加 0.3 y；盒子随原子一起剪切
angle = np.radians(45)
turn = [
    [np.cos(angle), -np.sin(angle), 0],
    [np.sin(angle), np.cos(angle), 0],
    [0, 0, 1],
]
turned = affine(crystal, turn, translation=(10.0, 0.0, 0.0))  # 绕 z 轴旋转，然后平移
top = crystal["positions"][:, 2] > 10
moved = affine(crystal, np.eye(3), (0.0, 0.0, 3.0), box=False, atoms=top)
```

下面画出原来的晶体，以及剪切和旋转之后的样子：

```python
from mdapy.visualization import render, write_png

pictures = [
    render(system, width=500, height=500, view="top")
    for system in (crystal, sheared, turned)
]
write_png("images/affine.png", np.hstack(pictures))
```

![剪切和旋转后的晶体](images/affine.png)

*沿 z 方向看到的铜。左：原来的晶体。中：沿 x 方向剪切，位移为 y 的 0.3 倍。右：绕 z 轴旋转 45°。盒子跟着原子一起变。*

## 参数 { #parameters }

`affine(system, matrix, translation=(0, 0, 0), *, box=True, vectors=("velocities", "forces", "displacement"), atoms=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 要变换的体系 |
| `matrix` | (3, 3) float64 | | | 线性部分 $M$，作用在笛卡尔列矢量上 |
| `translation` | (3,) float64 | 零 | Å | 平移 $\mathbf t$ |
| `box` | bool | `True` | | 盒子是否一起变换 |
| `vectors` | str 序列 | `velocities`, `forces`, `displacement` | | 要用 $M$ 变换的矢量列。体系里没有的列会跳过 |
| `atoms` | (N,) bool 或索引 | 所有原子 | | 要移动的原子，它们的矢量也一起变换 |

## 结果 { #results }

`affine` 返回一个新的 `System`：

- 每个要移动的原子，位置 $\mathbf x$ 变成 $M\mathbf x + \mathbf t$。
- 对这些原子，`vectors` 各列中的每个矢量 $\mathbf v$ 变成 $M\mathbf v$，不受平移影响。
- `box=True` 时，晶格矢量变成 $M\mathbf a$、$M\mathbf b$ 和 $M\mathbf c$，原点变成 $M\mathbf o + \mathbf t$。即使只移动一部分原子，盒子也会这样变。移动的原子分数坐标不变，镜像标志仍然有效。
- 其他列、拓扑和 `info` 不变。

旋转之后，如果在 `vectors` 中写上 `magmoms` 列，例如 `vectors=("velocities", "forces", "displacement", "magmoms")`，其中的磁矩也会一起转动。`info` 中的 `stress` 或 `virial` 以及张量列仍然沿用旧的坐标轴。

如果知道的是新盒子而不是变换矩阵，用 `system.with_box(box, scale_positions=True)`。这样，原子在给定的盒子里保持原来的分数坐标。

## 错误 { #errors }

遇到下面的情况，`affine` 会抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)：

- `matrix` 不是 (3, 3)，或者有的数值不是有限数；盒子要一起变换，而矩阵是奇异的；
- `translation` 不是三个有限的数；
- `atoms` 不是这个体系的掩码或原子索引；
- `vectors` 中的某一列不是每个原子三个数。

## 另见 { #see-also }

- OVITO 对应的修改器是 [affine transformation](https://www.ovito.org/manual/reference/pipelines/modifiers/affine_transformation.html)。
- [周期复制与镜像](transform.md)把原子平移整数个晶格矢量。

<!-- translated from e58f00ceacc6 -->
