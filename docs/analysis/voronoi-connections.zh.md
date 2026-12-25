# 团簇连接

在许多金属玻璃中，有些原子是二十面体的中心：这样的原子有十二个近邻，在它的 [Voronoi 胞](voronoi.md)中表现为十二个面，每个面有五条棱。这些二十面体常常互相连接。两个二十面体可以共用一个顶点、一条棱或一个面，也可以互相穿插，这时每个中心都在另一个的壳层中。这些连接把它们连成网络。

在 MDAPY 中，`VoronoiConnections` 类找出这些连接和网络，既可以用于二十面体，也可以用于其他任何 Voronoi 指数的团簇。如果要按原子之间的距离分组，请使用[团簇分析](clusters.md)。

这个例子制备一小块玻璃。所用的势函数 [`EAM.zhou`](../simulation/potentials/eam.md#potentials-of-zhou-johnson-and-wadley) 并不是为这种合金拟合的，这里只用来演示函数的用法：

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
result.centers.sum()  # 1024 个原子中有大约 25 到 40 个二十面体，每次运行不同
result.counts  # {'vertex': ..., 'edge': ..., ..., 'interpenetrating': ...}
result.sizes  # 每个网络中的二十面体数，从大到小
result.spanning  # 网络是否贯穿整个盒子
result.members.mean()  # 处于二十面体中的原子比例，含壳层
```

下一个例子画出互相穿插的二十面体。每个网络用一种颜色，每两个相连的中心之间画一根杆：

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

![玻璃中互相穿插的二十面体构成的网络](images/voronoi-connections.png)

*1024 个原子的玻璃中互相穿插的二十面体，按网络着色。小球是它们的中心，由杆相连；半透明的多面体是它们的壳层，伸到了周期性盒子之外。其他原子没有画出。*

## 网络是不是偶然形成的？ { #is-a-network-more-than-chance }

由十来个原子构成的团簇，如果占了玻璃的相当一部分，那么无论它们在哪里，都常常互相接触。因此，一个大的网络，即使贯穿整个盒子，本身也不能说明玻璃是有序的。请把它与随机抽取的同样多的原子周围的网络作比较。这样的原子可以用 `centers` 传入，代替指数：

```python
rng = np.random.default_rng(0)
drawn = np.zeros(len(glass), dtype=bool)
drawn[rng.choice(len(glass), result.centers.sum(), replace=False)] = True
chance = connections.compute(glass, centers=drawn)
chance.counts, chance.sizes  # 用来与二十面体的结果比较
```

[Leocmach and Tanaka (2012)](../reference/references.md#leocmach2012) 对硬球做过这种比较。他们发现，不完美二十面体构成的网络，与随机挑选的粒子构成的网络以同样的方式逾渗。

## 参数 { #parameters }

`VoronoiConnections(index=(0, 0, 12, 0), *, network=("vertex", "edge", "face",
"four", "interpenetrating"), face_threshold=0.0, relative_face_threshold=0.0,
edge_threshold=0.0)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `index` | int32 序列 | `(0, 0, 12, 0)` | | 中心的 Voronoi 指数：有 3、4、5、… 条棱的面各有多少个；没有写出的数为零 |
| `network` | str 序列 | 全部五种 | | 哪些类型的连接把中心连成网络；不论怎样选，所有类型都会找出并计数 |
| `face_threshold`、`relative_face_threshold`、`edge_threshold` | float64 | 0 | Å²、无、Å | 哪些面和棱不计入，与 [Voronoi 分析](voronoi.md#parameters)相同 |

`compute(system, *, centers=None, progress=None, cancel=None)` 的 `progress` 和 `cancel` 与[所有分析](index.md#parameters)的相同。它不接受近邻列表。`centers` 是 (N,) bool，用来直接选定中心，代替指数，例如某种元素的原子、具有几种指数之一的原子，或者随机抽取的原子。

## 结果 { #results }

`compute` 返回 `VoronoiConnectionsResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `centers` | (N,) bool | 原子是不是中心 |
| `pairs` | (P, 2) int64 | 每个连接的两个中心，索引小的在前；每个连接只列出一次 |
| `shifts` | (P, 3) int64 | 第二个中心的周期镜像：两个中心之间的矢量是 `x[j] - x[i] + shifts @ box.matrix` |
| `shared` | (P,) int64 | 同时在两个壳层中的原子数 |
| `kind` | (P,) int8 | 每个连接的类型，是 `kinds` 中的索引 |
| `kinds` | str 元组 | `("vertex", "edge", "face", "four", "interpenetrating")`；`np.array(result.kinds)[result.kind]` 给出每个连接的类型名称 |
| `counts` | dict，从 str 到 int64 | 每种类型的连接有多少个，每个只计一次：一个中心平均有 2 × `counts` / `centers.sum()` 个 |
| `cluster` | (N,) int64 | 每个中心所属的网络，从 0 开始按从大到小编号；没有连接的中心自成一个网络；其他原子为 −1；它的列是 `cluster` |
| `sizes` | (clusters,) int64 | 每个网络中的中心数 |
| `spanning` | (clusters,) bool | 网络是否与自己的周期镜像相连，也就是贯穿整个盒子 |
| `members` | (N,) bool | 原子是不是中心，或者是否在某个中心的壳层中 |

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- `index` 中有负数，或者一个面也没有；
- `network` 为空，或者包含未知的类型；
- 某个阈值是 [Voronoi 分析](voronoi.md#errors)不接受的。

如果 `centers` 不是原子的布尔掩码，或者两个原子在同一位置，`compute` 会抛出该异常。

## 定义 { #definition }

中心的壳层，由它的 [Voronoi 胞](voronoi.md#definition)中计入的那些面另一侧的原子构成。如果两个中心的壳层有共用的原子，或者一个中心在另一个的壳层中，它们就是相连的。下表列出连接的类型：

| 类型 | 两个中心 | 共用的原子数 |
|---|---|---|
| `interpenetrating` | 互为近邻：两者之间有一个面，至少对其中一个中心是计入的 | 任意；两个二十面体为 5 |
| `vertex` | 不是近邻 | 1 |
| `edge` | 不是近邻 | 2 |
| `face` | 不是近邻 | 3 |
| `four` | 不是近邻 | 4 或更多；在二十面体之间很少见 |

这里，一个原子的两个周期镜像算作不同的原子。这些类型就是 [Soklaski et al. (2013)](../reference/references.md#soklaski2013) 的类型。[Ding et al. (2015)](../reference/references.md#ding2015) 对玻璃中的第二近邻只按共用的原子数分类，从一个到四个。

**一个数目已知的例子。** 在立方 Laves 相 C15（例如 Cu<sub>2</sub>Mg）中，较小的那种元素的每个原子都是二十面体的中心。它与另外 6 个二十面体互相穿插，与 18 个共用一个顶点，与 6 个共用一条棱，与 12 个共用一个面。

**与已发表的玻璃比较。** 我们用 Soklaski 等人的势函数，以 1 K/ps 的速率冷却他们研究过的成分的玻璃，并在 300 K 下统计二十面体。每种成分取 8 个 2000 原子的样品，在 Cu<sub>50</sub>Zr<sub>50</sub> 中有 29 ± 1 % 的原子属于二十面体，在 Cu<sub>64</sub>Zr<sub>36</sub> 中有 57 ± 1 %（平均值和标准误差）。Soklaski 等人由 3 个样品给出约 28 % 和 53 %。

!!! quote "请引用"
    [Soklaski et al. (2013)](../reference/references.md#soklaski2013)。

## 另见 { #see-also }

- [Voronoi 分析](voronoi.md)给出各个胞，以及它们的面和指数。
- [团簇分析](clusters.md)按原子之间的距离把原子连在一起。

<!-- translated from d751ab9a77a5 -->
