# 点缺陷、层错与表面

要计算空位、层错或表面的能量，就要把含有它的晶体和完美晶体作比较。下面这些函数用来搭建有缺陷的晶体：

- `add_vacancies`、`add_interstitials` 和 `substitute` 产生点缺陷。
- `slip` 移动某个平面以上的原子，从而产生层错。
- `add_vacuum` 把盒子加长，让晶体变成有两个表面的平板模型。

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

# 内禀层错：在 (111) 面上滑移 1/6 [11-2]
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

下面画出其中三种结构，按[共近邻分析](../../analysis/cna.md)着色：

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

*左：铜中的六个空位。只画出每个空位的十二个近邻，它们不再是 fcc。中：沿 y 方向看到的内禀层错，fcc（蓝色）中有两个 hcp 的 (111) 面（红色）。右：平板模型，它的 (111) 表面（白色）朝向真空。*

## 参数 { #parameters }

| 函数 | 作用 |
|---|---|
| `add_vacancies(system, count=None, *, atoms=None, seed=None)` | 随机去掉 `count` 个原子，或者去掉指定的 `atoms`（索引或布尔掩码） |
| `substitute(system, element, count=None, *, atoms=None, seed=None)` | 把随机的 `count` 个原子，或者指定的 `atoms`，换成 `element` |
| `add_interstitials(system, element, count=None, *, positions=None, min_distance=1.0, seed=None, attempts=1000)` | 加入 `element` 原子，可以放在 (M, 3) 的 `positions` 处（单位 Å），也可以在随机位置放 `count` 个。随机位置离其他任何原子都至少有 `min_distance` Å，每个原子最多尝试 `attempts` 个位置 |
| `slip(system, displacement, *, height=None, axis=2)` | 把一个平面以上的原子移动 `displacement`，它是平面内的一个矢量，单位 Å。这个平面位于盒子矢量 `axis` 的分数坐标 `height`（默认 0.5）处，另外两个盒子矢量在平面内 |
| `add_vacuum(system, thickness, *, axis=2)` | 把盒子矢量 `axis` 加长 `thickness` Å |

`axis` 可以是 0、1、2 或 `"x"`、`"y"`、`"z"`。`seed` 是整数或 `numpy.random.Generator`，种子相同，选择也相同。

## 结果 { #results }

每个函数都返回一个新的 [`System`](../system.md)：

- `add_vacancies` 不改变其余原子的顺序。
- `substitute` 不改变任何原子的顺序。如果体系没有元素，其他原子的元素是 `"X"`。质量和类型跟着元素改变，和 [`random_alloy`](alloys.md#results) 一样。
- `add_interstitials` 把新原子放在其他原子后面。它们的 `mass` 是自己元素的质量，`id` 从最大的往后编号。如果这种元素在体系里正好只有一个 `type`，新原子就用这个类型，否则去掉 `type` 列。其他数值列都填 0，所以它们没有电荷和速度，但它们是 `movable` 的。文本列则取第一个原子的值。
- `slip` 不改变原子的顺序。如果这个轴是周期的，盒子矢量会随原子一起移动。这样，晶体只在一个平面上滑移，不会在盒子重复的地方出现第二个滑移面。
- `add_vacuum` 不改变周期性。如果这个轴是周期的，它先把所有原子移进盒内；体系有 `image` 列时，这一列也随之更新。这样得到的平板模型有两个表面，都在盒子的边界上，隔着真空相对。两个表面的最外层沿盒子矢量方向的距离，是 `thickness` 再加上一个层间距。如果有一层原子正好在边界上，其中略低于边界的原子会移到另一个表面上去，弛豫过的晶体或高温下的晶体就会这样，所以要先平移晶体。如果这个轴不是周期的，原子都留在原处，表面也就不一定在盒子的边界上。

## 错误 { #errors }

遇到下面的情况，这些函数会抛出 `InvalidParameter`：

- 不认识的元素或轴；
- `count` 和 `atoms`，或者 `count` 和 `positions`，两个都给了，或者一个也没有给；
- `count` 超出范围，索引重复或超出范围，或者掩码的长度不对；
- 尝试 `attempts` 次后，仍然找不到放间隙原子的位置；
- `slip` 的位移不在平面内；
- `thickness` 或 `min_distance` 为负。

## 另见 { #see-also }

- [表面与滑移系](slip-systems.md)列出了常见表面和滑移系的取向、它们的能量，以及金刚石的 shuffle 面和 glide 面。

<!-- translated from 3e61cb320447 -->
