# 团簇连接

`VoronoiConnections` 找出选定原子周围的团簇（如金属玻璃中的二十面体）如何连接：通过共享的顶点、棱或面，或相互穿插；以及这些连接构成的网络。Voronoi 胞本身用 [Voronoi 分析](voronoi.md)，按原子间距离连接的原子用[团簇分析](clusters.md)。

这里的势函数 [`EAM.zhou`](../simulation/potentials/eam.md#potentials-of-zhou-johnson-and-wadley) 并未针对这种合金拟合，只是用来演示这些函数的用法。

```python
import numpy as np
from mdapy.analysis import VoronoiConnections
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics

# 一小块 Cu64Zr36 玻璃：在 2000 K 熔化，8 ps 内冷却到 300 K
alloy = build_crystal("bcc", 3.2, repeat=(8, 8, 8))
alloy = random_alloy(alloy, {"Cu": 0.64, "Zr": 0.36}, seed=1)
with MolecularDynamics(alloy, EAM.zhou(["Cu", "Zr"]), timestep=0.002) as md:
    md.velocities(2000, seed=1)
    md.run(1500, ensemble="npt", temperature=2000, pressure=0.0)
    md.run(4000, ensemble="npt", temperature=(2000, 300), pressure=0.0)
    glass = md.system

connections = VoronoiConnections()  # 二十面体 <0, 0, 12, 0>
result = connections.compute(glass)
result.centers.sum()  # 1024 个原子中约 40 个二十面体
result.counts  # {'vertex': ..., 'edge': ..., ..., 'interpenetrating': ...}
result.sizes  # 每个网络中的二十面体数，从大到小
result.spanning  # 网络是否贯穿整个盒子
result.members.mean()  # 处于二十面体中的原子比例，含壳层
```

相互穿插的二十面体，一个网络中的用一种颜色，每两个中心之间画一根细杆：

```python
from mdapy.analysis import CoordinationPolyhedra
from mdapy.visualization import colormap, render

inner = VoronoiConnections(network="interpenetrating").compute(glass)
shown = inner.centers.copy()
shown[inner.centers] = inner.sizes[inner.cluster[inner.centers]] > 1
colors = colormap(inner.cluster, "labels")
shells = CoordinationPolyhedra(num_neighbors=12).compute(glass, atoms=shown)

pairs = np.array(inner.kinds)[inner.kind] == "interpenetrating"
i, j = inner.pairs[pairs].T
end = glass["positions"][j] + inner.shifts[pairs] @ glass.box.matrix
render(
    glass,
    "images/voronoi-connections.png",
    atoms=shown,
    color=colors,
    radius=0.6,
    mesh=shells.mesh,
    mesh_color=colors[shells.atoms[shells.owners]],
    mesh_alpha=0.35,
    lines=list(np.stack([glass["positions"][i], end], axis=1)),
    line_radius=0.2,
    line_color=(0.2, 0.2, 0.2),
    width=800,
    height=700,
)
```

![玻璃中相互穿插二十面体构成的网络](images/voronoi-connections.png)

*1024 个原子的玻璃中与另一个二十面体相互穿插的二十面体，按网络着色：中心之间以细杆相连，其壳层伸出周期盒子之外。其他原子不显示。*

## 网络是否超出偶然？ { #is-a-network-more-than-chance }

占玻璃相当大部分的十来个原子的团簇，无论位于何处都会相互接触，因此一个大网络（即使贯穿整个盒子）本身并不说明有序。应与同样数目、随机抽取的原子比较，用 `centers` 代替指数来指定中心：

```python
rng = np.random.default_rng(0)
drawn = np.zeros(len(glass), dtype=bool)
drawn[rng.choice(len(glass), result.centers.sum(), replace=False)] = True
chance = connections.compute(glass, centers=drawn)
chance.counts, chance.sizes  # 与二十面体的结果比较
```

[Leocmach and Tanaka (2012)](../reference/references.md#leocmach2012) 在硬球体系中发现：它们的不完美二十面体网络像随机挑选的粒子一样发生渗流。

## 参数 { #parameters }

`VoronoiConnections(index=(0, 0, 12, 0), *, network=("vertex", "edge", "face",
"four", "interpenetrating"), face_threshold=0.0, relative_face_threshold=0.0,
edge_threshold=0.0)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `index` | sequence of int32 | `(0, 0, 12, 0)` | | 中心的 Voronoi 指数：具有 3、4、5、… 条棱的面数；省略的数为零 |
| `network` | sequence of str | 全部五种 | | 把中心连成网络的连接类型；无论它取什么，每种类型都会被找出并计数 |
| `face_threshold`, `relative_face_threshold`, `edge_threshold` | float64 | 0 | Å², , Å | 不计的面和棱，同 [Voronoi 分析](voronoi.md#parameters) |

`compute(system, *, centers=None, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的 `progress` 和 `cancel`，不接收近邻列表。`centers`（(N,) bool）代替指数来指定中心：某种元素的原子、几种指数的原子或随机抽取的原子。

## 结果 { #results }

返回 `VoronoiConnectionsResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `centers` | (N,) bool | 原子是否为中心 |
| `pairs` | (P, 2) int64 | 每个连接的两个中心，索引小者在前；每个连接只列一次 |
| `shifts` | (P, 3) int64 | 第二个中心的周期镜像：两者之间的矢量为 `x[j] - x[i] + shifts @ box.matrix` |
| `shared` | (P,) int64 | 同时处于两个壳层中的原子数 |
| `kind` | (P,) int8 | 每个连接的类型，是 `kinds` 中的索引 |
| `kinds` | tuple of str | `("vertex", "edge", "face", "four", "interpenetrating")`；`np.array(result.kinds)[result.kind]` 给出每个连接的类型名 |
| `counts` | dict of str to int64 | 每种类型的连接数，每个计一次：一个中心平均有 2 × `counts` / `centers.sum()` 个 |
| `cluster` | (N,) int64 | 每个中心所在的网络，按大小从大到小从 0 编号，没有连接的中心自成一个网络；其他原子为 −1；对应的列为 `cluster` |
| `sizes` | (clusters,) int64 | 每个网络中的中心数 |
| `spanning` | (clusters,) bool | 网络是否与自身的周期镜像相连，即贯穿整个盒子 |
| `members` | (N,) bool | 原子是否为中心或在某个中心的壳层中 |

## 错误 { #errors }

指数含负数或没有任何面、`network` 中类型未知，以及 [Voronoi 分析](voronoi.md#errors)拒绝的阈值，构造函数抛出 `InvalidParameter`；`centers` 不是原子的布尔掩码，或两个原子位置相同时，`compute` 抛出该异常。

## 定义 { #definition }

中心的壳层是其 [Voronoi 胞](voronoi.md#definition)中计入的各面对面的原子。当两个中心的壳层共享原子，或一个位于另一个的壳层中时，两者相连：

| 类型 | 两个中心 | 共享的原子数 |
|---|---|---|
| `interpenetrating` | 互为近邻：两者之间的面至少对其中一个计入 | 任意；两个二十面体为 5 |
| `vertex` | 不是近邻 | 1 |
| `edge` | 不是近邻 | 2 |
| `face` | 不是近邻 | 3 |
| `four` | 不是近邻 | 4 个或更多；二十面体之间少见 |

原子的不同周期镜像视为不同原子。这些类型取自 [Soklaski et al. (2013)](../reference/references.md#soklaski2013)；[Ding et al. (2015)](../reference/references.md#ding2015) 仅按共享原子数（一到四个）对玻璃中的第二近邻分类。

在立方 Laves 相 C15（如 Cu<sub>2</sub>Mg）中，较小一类原子中的每一个都是二十面体的中心，有 6 个相互穿插的近邻，并以顶点连接 18 个、以棱连接 6 个、以面连接 12 个其他二十面体。

在像 Soklaski 等人那样以 1 K/ps 冷却、用同一势函数、在 300 K 下统计的玻璃中，Cu<sub>50</sub>Zr<sub>50</sub> 有 29 ± 1 % 的原子处于二十面体中，Cu<sub>64</sub>Zr<sub>36</sub> 有 57 ± 1 %（各 8 个 2000 原子样本，标准误差）；他们由 3 个样本给出约 28 % 和 53 %。

!!! quote "请引用"
    [Soklaski et al. (2013)](../reference/references.md#soklaski2013)。

## 另见 { #see-also }

- [Voronoi 分析](voronoi.md)：胞、胞的面和指数。
- [团簇分析](clusters.md)：按距离连接的原子。

<!-- translated from 65e690036b8a -->
