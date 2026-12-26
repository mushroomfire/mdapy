# 合并原子体系

`combine` 把一个体系的原子加到另一个体系里，和 OVITO 的 combine datasets 修改器一样。可以用它在溶质周围加上溶剂，在平板模型上加上吸附物，或者在靶的上方加上入射粒子。

```python
import numpy as np
from mdapy.build import add_vacuum, build_crystal
from mdapy.transform import combine
from mdapy.visualization import render

# 铜平板模型和其上方的一个小金团簇
slab = add_vacuum(build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 4)), 20.0)
gold = build_crystal("fcc", 4.078, elements="Au", repeat=(2, 2, 2))
center = slab.box.matrix.sum(axis=0) / 2
above = gold.with_columns(
    positions=gold["positions"] - gold["positions"].mean(axis=0) + center + [0, 0, 10]
)
both = combine(slab, above)  # 平板模型的盒子，金原子排在铜原子之后
render(
    both,
    "images/combine.png",
    view=(0.3, -1.0, 0.25),
    width=600,
    height=500,
    legend=True,
)
```

![铜平板模型上方的金团簇](images/combine.png)

*一个由 32 个原子组成的 fcc 金立方体，加在铜平板模型上方，用的是平板模型的盒子。*

## 参数 { #parameters }

`combine(system, other)`

| 名称 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 第一个体系，结果使用它的盒子 |
| `other` | `System` | 第二个体系，它的原子按自己的位置加进来，盒子不使用 |

要合并两条轨迹，就逐帧合并。如果 OVITO 的第二个数据源是轨迹，它也是这样做的：

<!-- skip-test -->
```python
from mdapy.io import read_trajectory

frames = [
    combine(a, b)
    for a, b in zip(read_trajectory("solute.dump"), read_trajectory("solvent.dump"))
]
```

## 结果 { #results }

`combine` 返回一个 `System`，盒子是 `system` 的。原子先是 `system` 的，然后是 `other` 的：

| 内容 | 合并的方式 |
|---|---|
| 列 | 结果包括两个体系的所有列，`system` 的列在前。如果一个体系缺少某一列，它的原子在这一列填零值：0、false、空文本或元素 X；列表等其他类型填缺失值。只有 `movable` 填的是真，所以没有这一列的体系，原子都可以移动。如果某一列在一个体系里是整数，在另一个里是浮点数，就变成浮点数 |
| `mass` | 如果只有一个体系有质量，另一个体系的原子取各自元素的质量 |
| `type` | 如果只有一个体系有类型，另一个体系的原子按元素取这个体系里的类型。如果这个体系里没有这种元素，或者这种元素有好几个类型，就给它一个新类型，编号接在最大的类型之后。如果两个体系都有类型，而同一个编号在两者中代表不同的元素，`other` 中这个编号的原子就改用它们的元素在 `system` 中的类型，或者用一个新类型 |
| `id` | 只要有一个体系有 id，`system` 的原子就保留自己的 id，没有的话从 1 开始编号。加进来的原子不管原来的 id 是什么，都按顺序从最大的 id 往后编号 |
| `molecule` | `other` 的分子编号都加上 `system` 的最大编号。0 表示不属于任何分子，保持为 0 |
| `image` | `other` 的镜像标志按它自己的盒子矢量计数。沿两个盒子共有的矢量，标志保留；沿其他矢量，标志设为 0。位置保持给定的值，不会展开 |
| 拓扑 | 结果包括两个体系的键、键角、二面角和反常二面角，类型不变。`other` 的各项连接的仍然是原来那些原子 |
| info | 保留 `system` 的全局值，但 `energy`、`virial` 和 `entropy_term` 除外，因为它们已经不能描述现在的原子 |

OVITO 按名称匹配粒子类型，就像 MDAPY 按元素匹配一样。它有三点不同。第一，它给分子编号 0 也加上同样的数，所以 `other` 中不属于任何分子的原子，会归入 `system` 的某个分子。第二，它用 0 填充缺少的质量。第三，如果 `system` 没有 id，它给这些原子的 id 都是 0。

## 错误 { #errors }

遇到下面的情况，`combine` 会抛出 `InvalidParameter`：

- 某一列在两个体系里的类型无法合并，例如一个是文本，另一个是数值；
- 只有一个体系有质量，而另一个体系没有可以用来查质量的元素。

<!-- translated from e217e79577bd -->
