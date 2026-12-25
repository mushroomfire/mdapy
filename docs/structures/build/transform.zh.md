# 周期复制与镜像

`mdapy.transform` 中有三个函数处理周期盒子。`replicate` 沿周期方向重复一个体系，和 LAMMPS 的 `replicate` 一样。`wrap` 把盒外的原子移回盒内。`unwrap` 正好相反：假如原子从来没有卷回过，它会在哪里，就把它放到哪里。

```python
import mdapy as mp
from mdapy.transform import replicate, unwrap, wrap

box = mp.Box([[4.0, 0, 0], [1.0, 4.0, 0], [0, 0, 4.0]])
system = mp.System([[0.5, 0.5, 0.5], [3.9, 2.0, 2.0]], box, elements="Cu")
system = system.with_columns(id=[1, 2], image=[[0, 0, 0], [-1, 0, 0]])

bigger = replicate(system, (2, 3, 1))  # 12 个原子，id 为 1 到 12
bigger.box.matrix  # 各行为 2a、3b 和 c
inside = wrap(system)  # 分数坐标在 [0, 1) 内，镜像标志已更新
moved = unwrap(system)  # 第二个原子位于 x = -0.1，镜像标志为零
```

`replicate` 先沿 **a** 给副本编号。为了说明这一点，下面把只有两个原子的石墨烯晶胞重复 4 × 3 次，并按编号给每个副本着色：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.visualization import render

cell = build_crystal("graphene", 2.46, c=10.0, elements="C")
sheet = replicate(cell, (4, 3, 1))
copy = np.arange(len(sheet)) // len(cell)  # 每个原子所属的副本
render(
    sheet,
    "images/replicate.png",
    color=copy,
    colormap="labels",
    representation="ball_and_stick",
    view="top",
    legend="copy",
    width=900,
    height=560,
)
```

![石墨烯晶胞的副本](images/replicate.png)

*从上方看石墨烯片，每个副本一种颜色。副本 0 在原点，接下来的副本沿 **a** 依次排在它的右侧，后面几行沿 **b** 排在上方。*

## 参数 { #parameters }

| 函数 | 名称 | 类型 | 含义 |
|---|---|---|---|
| `replicate(system, repeat)` | `repeat` | int32 或 (3,) int32 | 沿 **a**、**b**、**c** 的副本数，至少为 1。只有沿周期方向才能大于 1 |
| `wrap(system)` | | | |
| `unwrap(system)` | | | 需要 `image` 列 |

每个函数都返回一个新的 `System`。

## 结果 { #results }

### replicate { #replicate }

新盒子的晶格矢量是 $n_a\mathbf a$、$n_b\mathbf b$ 和 $n_c\mathbf c$，原点不变，其中 $n_a$、$n_b$ 和 $n_c$ 是各方向的副本数（`repeat`）。

- **原子的顺序。** 设原体系有 $N$ 个原子。沿 **a** 第 $i$ 个、沿 **b** 第 $j$ 个、沿 **c** 第 $l$ 个的副本（都从 0 数起），编号是 $k = i + n_a (j + n_b l)$。它的原子是第 $kN$ 行到第 $kN + N - 1$ 行，顺序和原体系一样。
- **位置。** 副本中的原子平移 $i\mathbf a + j\mathbf b + l\mathbf c$。没有 `image` 列时，不再卷回盒内。有这一列时，MDAPY 从未卷回的位置出发，把平移后的原子卷回新盒子，并设置新的镜像标志。所以，只要一个分子按未卷回的位置是完整的，它在每个副本里也是完整的。
- **id 和分子。** 副本 $k$ 中原子的 `id`，等于原来的值加上 $k$ 乘以最大的 `id`。大于 0 的 `molecule` 编号也这样改变；0 表示不属于任何分子，保持为 0。
- **拓扑。** 有 `image` 列时，副本 $k$ 的键、键角、二面角和反常二面角连接的都是副本 $k$ 的原子。这就要求镜像标志能让成键的原子彼此相邻。如果晶体的键跨过边界，镜像标志通常做不到这一点，所以要先去掉 `image` 列。没有这一列时，一项中的每个原子都取离该项第一个原子最近的那个位置。因此，如果一个键跨过原盒子的周期边界，它连接的就是相邻两个副本中的原子。
- **其他内容。** 其他列直接复制。`info` 会保留，但 `energy`、`virial` 和 `entropy_term` 除外，因为它们描述的是整个原体系。

### wrap 和 unwrap { #wrap-and-unwrap }

`wrap` 把每个原子平移整数个晶格矢量，使它沿周期方向的分数坐标落在 $[0, 1)$ 内。如果有 `image` 列，也会一起更新，所以未卷回的位置不变。

`unwrap` 在每个位置上加上镜像标志与晶格矢量的乘积，再把镜像标志清零。

这两个函数都不改变拓扑。

## 错误 { #errors }

如果 `repeat` 不是一个或三个正整数，或者沿非周期方向大于 1，`replicate` 会抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)。如果没有 `image` 列，`unwrap` 会抛出 [`MissingProperty`](../../reference/api/utilities.md#mdapy.errors.MissingProperty)。

## 另见 { #see-also }

- LAMMPS 的 [replicate](https://docs.lammps.org/replicate.html) 在 LAMMPS 脚本里做同样的事。

<!-- translated from 7879c3b8e9cb -->
