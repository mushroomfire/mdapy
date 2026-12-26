# 合并原子体系

`combine` 把一个体系的原子加到另一个体系中，做法同 OVITO 的 combine datasets：溶质周围的溶剂、平板上的吸附物、靶上方的入射粒子。

```python
import numpy as np
from mdapy.build import add_vacuum, build_crystal
from mdapy.transform import combine
from mdapy.visualization import render

# 一块铜平板和其上方的一个小金团簇
slab = add_vacuum(build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 4)), 20.0)
gold = build_crystal("fcc", 4.078, elements="Au", repeat=(2, 2, 2))
center = slab.box.matrix.sum(axis=0) / 2
above = gold.with_columns(
    positions=gold["positions"] - gold["positions"].mean(axis=0) + center + [0, 0, 10]
)
both = combine(slab, above)  # 平板的盒子，金原子排在铜原子之后
render(
    both,
    "images/combine.png",
    view=(0.3, -1.0, 0.25),
    width=600,
    height=500,
    legend=True,
)
```

![铜平板上方的金团簇](images/combine.png)

*来自一个 fcc 金立方体的 32 个金原子，加在铜平板上方，使用平板的盒子。*

## 参数 { #parameters }

`combine(system, other)`

| 名称 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 保留其原子和盒子 |
| `other` | `System` | 按其位置追加在后面的原子；它的盒子不使用 |

要合并两条轨迹的帧，应逐帧合并，与 OVITO 以一条轨迹作为第二个数据源时的做法相同：

<!-- skip-test -->
```python
from mdapy.io import read_trajectory

frames = [
    combine(a, b)
    for a, b in zip(read_trajectory("solute.dump"), read_trajectory("solvent.dump"))
]
```

## 结果 { #results }

一个 `System`，含 `system` 的原子、其后是 `other` 的原子，使用 `system` 的盒子：

| 内容 | 合并方式 |
|---|---|
| 列 | 两者中任一方有的列，`system` 的在前；一方没有的列用零值填充：0、false、空文本、元素 X，列表等其他类型填缺失值；一方是整数、另一方是浮点数时变为浮点数 |
| `mass` | 一方有质量而另一方没有时，取另一方原子的元素质量 |
| `movable` | 一方有该列而另一方没有时，另一方的原子取真，即可以移动 |
| `type` | 一方有类型而另一方没有时，另一方的每个原子取其元素在有类型一方中的类型；对该方没有的元素，取接着编号的新类型；双方都有类型而同一编号在 `system` 和 `other` 中代表不同元素时，`other` 中该类型的原子改用其元素在 `system` 中的类型，或新类型 |
| `image` | `other` 的镜像标志以它自己盒子的矢量计数：沿两个盒子相同的矢量保留，沿其他矢量为 0；位置保持给定的值，不展开 |
| `id` | 任一方有 id 时，`system` 的原子保留其 id（没有时从 1 起编号），追加的原子从最大 id 起按顺序接着编号，无论它们原来的 id |
| `molecule` | `other` 中大于 0 的分子号加上 `system` 的最大分子号；0（不属于任何分子）保持为 0 |
| 拓扑 | 两者的键、键角、二面角和反常二面角，`other` 的项移到它的原子上；类型保持原样 |
| info | 取 `system` 的，但去掉 `energy` 和 `virial`，它们已不再描述这些原子 |

OVITO 对分子号 0 也做偏移，使 `other` 中不属于任何分子的原子加入 `system` 的某个分子；它按名称匹配粒子类型，这里元素的匹配方式与之一样。它用 0 填充缺失的质量，并在 `system` 没有 id 时给其原子 id 0。

## 错误 { #errors }

当某列在两者中的类型无法合并（如一方是文本、另一方是数值），或一方有质量而另一方既没有质量也没有元素时，`combine` 抛出 `InvalidParameter`。

<!-- translated from 0cf5b45ffcae -->
