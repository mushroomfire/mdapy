# 仿射变换

`mdapy.transform.affine` 平移、旋转、剪切或缩放一个体系：它的原子、原子携带的矢量和它的盒子，做法与 OVITO 的 affine transformation 修改器相同。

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

剪切后和旋转后的晶体：

```python
from mdapy.visualization import render, write_png

pictures = [
    render(system, width=500, height=500, view="top")
    for system in (crystal, sheared, turned)
]
write_png("images/affine.png", np.hstack(pictures))
```

![剪切和旋转后的晶体](images/affine.png)

*沿 z 方向看到的铜：构建时的状态、x 方向沿 y 剪切 0.3，以及绕 z 轴旋转 45°；盒子跟随原子。*

## 参数 { #parameters }

`affine(system, matrix, translation=(0, 0, 0), *, box=True, vectors=("velocities", "forces", "displacement"), atoms=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 要变换的体系 |
| `matrix` | (3, 3) float64 | | | 线性部分 $M$，作用于笛卡尔列矢量 |
| `translation` | (3,) float64 | 零 | Å | 平移 $\mathbf t$ |
| `box` | bool | `True` | | 盒子是否也变换 |
| `vectors` | str 序列 | `velocities`, `forces`, `displacement` | | 随 $M$ 一起旋转的矢量列（体系中存在时） |
| `atoms` | (N,) bool 或索引 | 所有原子 | | 移动的原子，连同其矢量 |

## 结果 { #results }

一个新的 `System`：

- 移动原子的每个位置 $\mathbf x$ 变为 $M\mathbf x + \mathbf t$；
- `vectors` 中各列的每个矢量 $\mathbf v$ 变为 $M\mathbf v$，不加平移；
- 给 `box` 时，无论哪些原子移动，晶格矢量都变为 $M\mathbf a$、$M\mathbf b$ 和 $M\mathbf c$，原点变为 $M\mathbf o + \mathbf t$，因此移动原子的分数坐标保持不变，它们的镜像标志仍按同样的晶格矢量计数；
- 其他列、拓扑和 `info` 原样保留。旋转之后，给出 `vectors=("velocities", "forces", "displacement", "magmoms")` 时 `magmoms` 中的磁矩也随之转动，但 `info` 中的 `stress` 或 `virial` 以及张量列仍在原来的坐标轴中。

要把盒子变换为给定形状而原子保持分数坐标，用 `system.with_box(box, scale_positions=True)`。

## 错误 { #errors }

当矩阵不是 (3, 3) 的有限数、盒子一起变换时矩阵奇异、平移不是三个有限数、移动的原子不是该体系的掩码或索引，以及 `vectors` 中某列并非每个原子三个数时，`affine` 抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)。

## 另见 { #see-also }

- OVITO 的 [affine transformation](https://www.ovito.org/manual/reference/pipelines/modifiers/affine_transformation.html)。
- [周期复制与镜像](transform.md)。

<!-- translated from 6092672cdba3 -->
