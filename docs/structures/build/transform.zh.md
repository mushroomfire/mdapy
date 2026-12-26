# 周期复制与镜像

`mdapy.transform.replicate` 沿周期方向把体系的副本并排放置，做法同 LAMMPS 的 `replicate`；`wrap` 把原子移入盒子，`unwrap` 把它们放到未卷回的位置。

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

副本先沿 **a** 编号。一个含两个原子的石墨烯晶胞复制 4 × 3 次，每个副本按编号着色：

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

*从上方看，每个副本一种颜色：副本 0 在原点，沿 **a** 的后续副本在其右侧，沿 **b** 的副本行在上方。*

## 参数 { #parameters }

| 函数 | 名称 | 类型 | 含义 |
|---|---|---|---|
| `replicate(system, repeat)` | `repeat` | int32 或 (3,) int32 | 沿 **a**、**b**、**c** 的副本数，至少为 1；只能在周期方向大于 1 |
| `wrap(system)` | | | |
| `unwrap(system)` | | | 需要 `image` 列 |

每个函数返回一个新的 `System`。

## 结果 { #results }

`replicate` 给出位于晶格矢量为 $n_a\mathbf a$、$n_b\mathbf b$、$n_c\mathbf c$、原点不变的盒子中的副本：

- 记 $n_a$、$n_b$、$n_c$ 为沿各矢量的副本数（`repeat`），$N$ 为原体系原子数，副本 $(i, j, l)$（沿 **a** 第 $i$ 个、沿 **b** 第 $j$ 个、沿 **c** 第 $l$ 个，从 0 起）的编号为 $k = i + n_a (j + n_b l)$，因此沿 **a** 的副本变化最快；它的原子是第 $kN$ 到 $kN + N - 1$ 行，顺序同原体系。
- 它的各个 `id` 是原体系的 id 加上 $k$ 乘以最大 `id`。大于 0 的 `molecule` 号同样偏移；0（不属于分子）保持为 0。
- 镜像标志使分子保持完整时，副本 $k$ 的键、键角、二面角和反常二面角连接副本 $k$ 的原子。没有 `image` 列，或镜像标志使某个键长于其两原子最近镜像的距离时（如卷回后标志为零，或没有端点的链），每一项连接离其第一个原子最近的镜像，它们可能在相邻的副本中。
- 有 `image` 列时，每个原子放在其未卷回位置平移 $i\mathbf a + j\mathbf b + l\mathbf c$ 处，再卷回新盒子，从而得到新的镜像标志，因此在未卷回位置中完整的分子在每个副本中都完整。没有该列时，原子平移 $i\mathbf a + j\mathbf b + l\mathbf c$ 而不卷回。
- 其他列复制。描述原体系的 `energy` 和 `virial` 从 `info` 中去掉；其余保留。

`wrap` 把每个原子平移整数个晶格矢量，使其沿周期方向的分数坐标位于 $[0, 1)$ 内；`image` 列按同样的矢量改变，因此未卷回位置保持原处。

`unwrap` 把每个原子放到其未卷回位置，即位置加上镜像标志乘以晶格矢量，并把镜像标志置零。

两者都不改变拓扑。

## 错误 { #errors }

`repeat` 不是一个或三个正整数，或在非周期方向大于 1 时，`replicate` 抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)。没有 `image` 列时，`unwrap` 抛出 [`MissingProperty`](../../reference/api/utilities.md#mdapy.errors.MissingProperty)。

## 另见 { #see-also }

- LAMMPS 的 [replicate](https://docs.lammps.org/replicate.html)。

<!-- translated from 4270d059cd38 -->
