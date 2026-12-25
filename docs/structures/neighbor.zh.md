# 近邻列表

`NeighborList` 保存任意盒子中的原子对（包括周期镜像）：距离小于截断半径的每一对、每个原子的最近邻，或 Voronoi 胞共享一个面的原子。分析和计算器通过关键字 `neighbors=` 接受一个近邻列表，因此列表可以构建一次后共享：它适用于位置相同、盒子相同的任何体系，无论其他列是什么。

```python
import numpy as np
import mdapy as mp

rng = np.random.default_rng(0)
box = mp.Box([[10.0, 0, 0], [2.0, 9.0, 0], [-1.0, 1.0, 11.0]])
system = mp.System(box.to_cartesian(rng.random((200, 3))), box, elements="Ar")

nl = mp.NeighborList.build(system, cutoff=4.0)
nl.counts  # 每个原子的近邻数
nl.i, nl.j, nl.shifts  # 原子对
nl.distances, nl.vectors
shorter = nl.within(3.0)  # 无需重新搜索

twelve = mp.NeighborList.build(system, num_neighbors=12)
twelve.distances.reshape(-1, 12)  # 由近到远

faces = mp.NeighborList.build(system, voronoi=True)
faces.areas  # Å²，每对原子共享的面
```

## 构建 { #building }

`NeighborList.build(system, cutoff=None, *, num_neighbors=None, voronoi=False, face_threshold=0, relative_face_threshold=0, edge_threshold=0, progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 原子和盒子 |
| `cutoff` | float64 | | Å | 构建距离小于它的每一对，须为正 |
| `num_neighbors` | int32 | | | 构建每个原子的 `num_neighbors` 个最近邻，须为正 |
| `voronoi` | bool | `False` | | 构建每个原子的 [Voronoi 近邻](#voronoi-neighbors) |
| `face_threshold`, `relative_face_threshold`, `edge_threshold` | float64 | 0 | Å², , Å | 与 `voronoi` 一起使用，决定哪些面计入，同 [Voronoi 分析](../analysis/voronoi.md#parameters) |
| `progress` | callable | `None` | | 以 `progress(done, total)` 调用，见[并行](parallelism.md#progress-and-cancellation) |
| `cancel` | `CancelToken` | `None` | | 中止搜索 |

`cutoff`、`num_neighbors` 和 `voronoi` 三者恰好给一个。

任何盒子都可以：三斜的、左手系的、只在某些方向周期的，以及比截断半径或比到最远近邻的距离更薄的盒子。此时一个原子会看到同一近邻的多个镜像，以及它自身的镜像，每个都单独成对；小周期晶胞中的单个原子也有完整的列表。

在下列情况下，`build` 抛出 [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter)：

- `cutoff`、`num_neighbors` 和 `voronoi` 没有恰好给一个，或 `cutoff`、`num_neighbors` 不是正数（`num_neighbors` 须为整数）；
- 某个阈值为负，`relative_face_threshold` 为 1 或更大，或未用 `voronoi` 却给了阈值；
- 用 `voronoi` 时两个原子处在同一位置；
- 没有周期方向的体系原子数不超过 `num_neighbors`；
- 某一对相距超过 127 个盒子，这来自远在盒子之外的位置，例如长时间扩散后未卷回的坐标；先用 [`Box.wrap`](box.md) 把它们卷回盒内；
- 原子只占它们所跨空间的极小一部分，使搜索耗时过长，例如一百万个原子分成若干团、各团在每个方向上相距超过一微米，或集中为一团处于宽度超过一微米的周期盒子中。应单独分析每一团，或使用更小的盒子。

## 内容 { #contents }

| 属性 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 构建该列表时所用的体系 |
| `offsets` | (N + 1,) int64 | 原子 `i` 的原子对为 `offsets[i]:offsets[i + 1]` |
| `j` | (P,) `mdapy.index_dtype` | 每对中的第二个原子 |
| `shifts` | (P, 3) int8 | `j` 的周期镜像：沿非周期方向为零 |
| `distances` | (P,) float64 | 距离（Å） |
| `areas` | (P,) float64 或 `None` | 在 Voronoi 近邻列表中为每对所共享面的面积（Å²）；否则为 `None` |
| `cutoff` | float64 | 每一对的距离都小于它（Å）；对最近邻和 Voronoi 近邻，是最大距离并略微放大 |
| `num_neighbors` | int32 或 `None` | 最近邻列表中每个原子的对数，否则为 `None` |
| `voronoi` | bool | 列表是否保存 Voronoi 近邻 |

这些数组是只读的。`mdapy.index_dtype` 是 int32，在以 [64 位原子索引](../getting-started/installation.md#64-bit-atom-indices)构建的 MDAPY 中为 int64。列表只保存这些数组，int32 索引时每对 15 字节；`i` 和 `vectors`（见下）在访问时计算，不保存。从原子 `i` 到原子 `j` 的镜像的矢量为

$$
\mathbf{r}_{ij} = \mathbf{x}_j - \mathbf{x}_i + \mathbf{n}_{ij} \mathbf{H},
$$

其中 $\mathbf{n}_{ij}$ 是 `shifts`，$\mathbf{H}$ 是以晶格矢量为行的盒子矩阵；位置按存储值取用，无论是否在盒内。两种列表用同样的方式计算距离，因此同一对原子在两种列表中的距离逐位相同。

在截断半径列表中，每一对都按两个方向各出现一次。一个原子的各对按取决于位置、盒子和截断半径的顺序排列，与线程数无关，直到某个分析把最近的排到前面（见下文）。在最近邻列表中，每个原子有 `num_neighbors` 对，由近到远；距离相同的对先按 `j`、再按镜像排序，因此完美晶体中等距的近邻有确定的顺序。在这种列表中，`j` 可能在 `i` 的最近邻中，而 `i` 不在 `j` 的最近邻中。

## Voronoi 近邻 { #voronoi-neighbors }

`voronoi=True` 时，一个原子的近邻是其 [Voronoi 胞](../analysis/voronoi.md)各面对面的原子（包括周期镜像），每个计入的面对应一对，面的面积在 `areas` 中。在非周期方向封闭盒子的壁面不算近邻。一个面是否计入，对它两侧的两个原子分别判定：给 `relative_face_threshold`（它取决于每个胞的表面积）时，一对原子可能只出现在其中一个原子的列表中；不给时每一对都按两个方向出现，面积相同。一个原子各对的顺序只取决于位置和盒子。

Voronoi 近邻列表可交给接受它的分析，例如 `voronoi=True` 的 [Steinhardt 参数](../analysis/steinhardt.md)；基于截断半径内近邻或最近邻的分析拒绝它，因为它两者都不包含。

## 交给分析的列表 { #lists-given-to-analyses }

用 `neighbors=` 传给分析的列表在原处读取，不做复制。基于截断半径内近邻的分析接受截断半径相同或更长的列表，略去比它自身截断半径更远的对。

基于每个原子 k 个最近邻的分析接受每个原子至少有 k 对的列表。对截断半径列表，第一个这类分析会在列表本身中把每个原子最近的 k 对排到前面，顺序同最近邻列表：每个原子的对不变，只是顺序改变，`j`、`shifts` 和 `distances` 一起改变。列表记住已排好的个数，因此之后需要同样多或更少近邻的分析直接使用，需要更多的分析再多排几个。此时，对一个原子各对求浮点数之和（例如截断半径内的 Steinhardt 参数），其末几位可能与同一列表此前的结果不同。最近邻列表本来就是这个顺序。应在分析之后而不是之前读取列表的数组。

同一时间只有一个内核读取列表，排序时则没有任何内核读取它，因此在多个线程中运行的分析可以共享一个列表。

## 方法 { #methods }

| 名称 | 返回 |
|---|---|
| `counts` | 每个原子的对数，(N,) int64 |
| `i` | 每对的第一个原子，(P,) `mdapy.index_dtype`，每次访问时由 `offsets` 生成的新数组 |
| `vectors` | 矢量 $\mathbf{r}_{ij}$（Å），(P, 3) float64，每次访问时由位置和 `shifts` 计算的新数组 |
| `within(cutoff)` | 距离小于某个更小截断半径的对，保持原顺序，不重新搜索；对它自身的截断半径返回列表本身。对最近邻列表，它返回截断半径内的列表，但截断半径不能超过各原子到自己最后一个近邻的距离中最小的那个；再大就会缺少原子对，因此抛出 `InvalidParameter`。Voronoi 近邻列表不支持此操作。 |
| `sorted()` | 同样的对，每个原子的按距离排序，距离相同的按原子、再按镜像排序，同最近邻列表；Voronoi 近邻列表保留其面积 |
| `fits(system)` | 列表是否适用于某体系：构建它时所用的体系，或位置相同且盒子相同的任何体系 |
| `len(nl)` | 对数 P |

这些数组可直接用于 NumPy，例如对每个原子的近邻求和，或查看某个原子的各对：

```python
weights = np.exp(-nl.distances)
per_atom = np.bincount(nl.i, weights=weights, minlength=len(system))

pairs = slice(nl.offsets[5], nl.offsets[6])
nl.j[pairs], nl.distances[pairs]  # 原子 5 的近邻

ordered = nl.sorted()
nearest = ordered.j[ordered.offsets[:-1][nl.counts > 0]]  # 每个原子最近的近邻
```

原子 5 的 12 个最近邻，其中一些跨过倾斜盒子的周期边界：

```python
from mdapy.visualization import render

near = twelve.j[twelve.offsets[5] : twelve.offsets[6]]
colors = np.full((len(system), 3), 0.8)
colors[near] = [0.95, 0.6, 0.1]  # 近邻，橙色
colors[5] = [0.85, 0.15, 0.1]  # 该原子，红色
radius = np.full(len(system), 0.25)
radius[near] = 0.55
radius[5] = 0.8
render(
    system,
    "images/neighbor.png",
    color=colors,
    radius=radius,
    width=800,
    height=600,
    legend={
        "the atom": (0.85, 0.15, 0.1),
        "its neighbors": (0.95, 0.6, 0.1),
        "others": (0.8, 0.8, 0.8),
    },
)
```

![一个原子的近邻](images/neighbor.png)

*三斜盒子的 200 个原子中，原子 5（红色）及其 12 个最近邻（橙色）。靠近对面的橙色原子是跨过周期边界的近邻：它的镜像（图中未画出）就在原子 5 旁边。*

<!-- translated from 21956e22a6f0 -->
