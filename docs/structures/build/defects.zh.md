# 点缺陷、层错与表面

`add_vacancies`、`add_interstitials` 和 `substitute` 制造点缺陷；`slip` 移动某平面以上的原子，用于层错；`add_vacuum` 撑大盒子加入真空，得到带两个表面的平板：即计算空位形成能、层错能和表面能所需的构型。

```python
import numpy as np
from mdapy.build import (
    add_interstitials,
    add_vacancies,
    add_vacuum,
    build_crystal,
    slip,
    substitute,
)

a = 3.615
copper = build_crystal("fcc", a, elements="Cu", repeat=(4, 4, 4))
vacancy = add_vacancies(copper, atoms=[0])
octahedral = add_interstitials(copper, "Cu", positions=[[a / 2, a / 2, a / 2]])
hydrogen = add_interstitials(copper, "H", 10, min_distance=1.5, seed=1)
nickel = substitute(copper, "Ni", 5, seed=2)

# 本征层错：在 (111) 面上滑移 1/6 [11-2]
layers = build_crystal(
    "fcc",
    a,
    elements="Cu",
    orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
    repeat=(4, 6, 6),
)
fault = slip(layers, [a / np.sqrt(6), 0, 0])
slab = add_vacuum(layers, 15.0)  # 两个 (111) 表面
```

按结构类型显示：

```python
from mdapy.identify import CommonNeighborAnalysis
from mdapy.visualization import render, write_png

cna = CommonNeighborAnalysis()
vacancies = add_vacancies(
    build_crystal("fcc", a, elements="Cu", repeat=(8, 8, 8)), 6, seed=3
)
around = cna.compute(vacancies)
pictures = [
    render(
        vacancies,
        atoms=around.structure != 1,
        color=around,
        width=500,
        height=500,
        legend=True,
    ),
    render(
        fault,
        color=cna.compute(fault),
        view="front",
        width=500,
        height=500,
        legend=True,
    ),
    render(
        slab, color=cna.compute(slab), view="front", width=500, height=500, legend=True
    ),
]
write_png("images/defects.png", np.hstack(pictures))
```

![点缺陷和面缺陷](images/defects.png)

*左：铜中的六个空位，由每个空位周围失去 fcc 序的十二个近邻显示，其他原子隐藏。中：本征层错，fcc（蓝色）中两个 hcp 序的 (111) 面（红色），沿 y 方向看。右：平板，(111) 表面（白色）面向真空。*

## 参数 { #parameters }

| 函数 | 参数 |
|---|---|
| `add_vacancies(system, count=None, *, atoms=None, seed=None)` | 随机移除 `count` 个原子，或移除以索引或布尔掩码给出的 `atoms` |
| `substitute(system, element, count=None, *, atoms=None, seed=None)` | 随机的 `count` 个原子或给出的 `atoms` 变为 `element` |
| `add_interstitials(system, element, count=None, *, positions=None, min_distance=1.0, seed=None, attempts=1000)` | 在 (M, 3) 的 `positions`（单位 Å）处放置 `element` 原子，或在随机位置放置 `count` 个原子，每个距任意原子至少 `min_distance` Å；每个原子尝试 `attempts` 个随机位置 |
| `slip(system, displacement, *, height=None, axis=2)` | 盒子矢量 `axis` 的分数坐标 `height`（默认 0.5）处平面以上的原子移动 `displacement`（Å，沿该平面） |
| `add_vacuum(system, thickness, *, axis=2)` | 盒子矢量 `axis` 加长 `thickness` Å |

`axis` 为 0、1、2 或 `"x"`、`"y"`、`"z"`。`seed` 是整数或 `numpy.random.Generator`；同一种子给出同样的选择。

## 结果 { #results }

每个函数返回一个新的 [`System`](../system.md)：

- `add_vacancies` 保持其余原子的顺序。
- `substitute` 保留每个原子；没有元素的体系得到 `"X"`。
- `add_interstitials` 把新原子放在其他原子之后；它们的其他列取自第一个原子，但 `id` 从最大值接着编号。
- `slip` 移动原子；若该轴是周期的，盒子矢量随原子一起移动，使盒子中只有一个滑移面，而不会在盒子重复处出现第二个。
- `add_vacuum` 保持周期性。轴为周期时，它按整个盒子矢量把原子移入盒内，`image` 列随之更新，得到的平板有两个面向厚度为 `thickness` 的真空的表面；轴非周期时，原子都不移动。

## 错误 { #errors }

元素未知、个数与原子（或位置）同时给出或都未给、个数超出范围、索引重复或无效、掩码长度错误、尝试 `attempts` 次后仍放不下间隙原子、位移离开该平面、轴未知，或厚度、距离为负时，它们抛出 `InvalidParameter`。

## 另见 { #see-also }

- [表面与滑移系](slip-systems.md)：常见表面和滑移系的取向、它们的能量，以及金刚石的 shuffle 面和 glide 面。

<!-- translated from 49773172098b -->
