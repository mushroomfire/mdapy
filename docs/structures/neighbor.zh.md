# 近邻列表

`NeighborList` 包含一个体系中所有的近邻原子对，周期镜像也算在内。什么样的原子算近邻，可以自己选：截断半径以内的所有原子，固定个数的最近原子，或者 Voronoi 胞共面的原子。

分析和计算器会自己寻找近邻。如果有几个计算要用同样的近邻，可以只构建一次列表，再用关键字 `neighbors=` 传给它们。只要位置和盒子都相同，一个列表就适用，其他列是什么都没有关系。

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
| `cutoff` | float64 | | Å | 寻找距离小于这个值的所有原子对，必须为正 |
| `num_neighbors` | int32 | | | 每个原子找这么多个最近邻，必须为正 |
| `voronoi` | bool | `False` | | 寻找每个原子的 [Voronoi 近邻](#voronoi-neighbors) |
| `face_threshold`, `relative_face_threshold`, `edge_threshold` | float64 | 0 | Å², , Å | 与 `voronoi` 一起使用，忽略小的面和短的边，和 [Voronoi 分析](../analysis/voronoi.md#parameters)一样 |
| `progress` | callable | `None` | | 以 `progress(done, total)` 的形式调用（见[并行](parallelism.md#progress-and-cancellation)） |
| `cancel` | `CancelToken` | `None` | | 取消搜索 |

`cutoff`、`num_neighbors` 和 `voronoi` 必须给一个，而且只能给一个。

任何盒子都可以用：三斜的，左手系的，只在某些方向周期的，或者比截断半径还薄的。在很薄的盒子里，一个原子会遇到同一个近邻的好几个镜像，还会遇到自己的镜像，每个镜像都单独算一对。所以，即使小的周期晶胞里只有一个原子，它的近邻也是齐全的。

遇到下面的情况，`build` 会抛出 [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter)：

- `cutoff`、`num_neighbors` 和 `voronoi` 一个也没有给，或者给了不止一个；`cutoff` 或 `num_neighbors` 不是正数。`num_neighbors` 还必须是整数。
- 某个阈值为负，`relative_face_threshold` 大于或等于 1，或者没有用 `voronoi` 却给了阈值。
- 使用 `voronoi` 时，有两个原子位置相同。
- 体系没有周期方向，而且原子数不超过 `num_neighbors`。
- 某一对原子相隔超过 127 个盒子。原子位置远在盒子之外时会这样，例如长时间扩散后没有卷回的坐标。先用 [`wrap`](build/transform.md) 把它们卷回盒内。
- 原子只占据了所跨空间的极小一部分，搜索会花太长时间。例如，一百万个原子分成两团，沿 x、y、z 三个方向同时相距超过一微米；或者集中成一团，放在宽度超过一微米的周期盒子里。如果这样分成十几团，搜索可以运行，但可能要花几分钟。这时应当单独分析每一团，或者改用更小的盒子。

## 内容 { #contents }

| 属性 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 构建列表时所用的体系 |
| `offsets` | (N + 1,) int64 | 原子 `i` 的原子对是 `offsets[i]:offsets[i + 1]` |
| `j` | (P,) `mdapy.index_dtype` | 每一对的第二个原子 |
| `shifts` | (P, 3) int8 | `j` 的周期镜像，沿非周期方向为零 |
| `distances` | (P,) float64 | 每一对的距离，单位 Å |
| `areas` | (P,) float64 或 `None` | 在 Voronoi 近邻列表中，是每一对共用的面的面积，单位 Å²；在其他列表中为 `None` |
| `cutoff` | float64 | 一个以 Å 为单位的距离，每一对的距离都小于它。对最近邻和 Voronoi 近邻，它是最大距离再略微放大 |
| `num_neighbors` | int32 或 `None` | 在最近邻列表中，是每个原子有多少个原子对；在其他列表中为 `None` |
| `voronoi` | bool | 是不是 Voronoi 近邻列表 |

这些数组都是只读的。`mdapy.index_dtype` 是 int32；如果 MDAPY 是用 [64 位原子索引](../getting-started/installation.md#64-bit-atom-indices)构建的，则是 int64。使用 int32 索引时，`j`、`shifts` 和 `distances` 每对共占 15 字节，`areas` 每对再占 8 字节。`i` 和 `vectors` 是[属性](#methods)，每次读取时才计算，不会保存下来。

从原子 `i` 到原子 `j` 的镜像的矢量是

$$
\mathbf{r}_{ij} = \mathbf{x}_j - \mathbf{x}_i + \mathbf{n}_{ij} \mathbf{H},
$$

其中 $\mathbf{n}_{ij}$ 是 `shifts`，$\mathbf{H}$ 是盒子矩阵，它的每一行是一个晶格矢量。原子位置按保存的数值使用，不管是不是在盒内。各种列表计算距离的方法相同，所以同一对原子在每种列表里的距离完全一样。

**在按截断半径构建的列表中**，每一对都按两个方向各出现一次。一个原子的各对怎样排列，取决于位置、盒子和截断半径，和线程数无关。之后某个分析可能会[把最近的几对排到前面](#lists-given-to-analyses)。

**在最近邻列表中**，每个原子有 `num_neighbors` 对，由近到远排列。距离相同的对先按 `j`、再按镜像排序，所以在完美晶体中，等距的近邻也有确定的顺序。一对原子可能只按一个方向出现：`j` 可以是 `i` 的最近邻之一，而 `i` 不是 `j` 的最近邻之一。

## Voronoi 近邻 { #voronoi-neighbors }

使用 `voronoi=True` 时，如果两个原子的 [Voronoi 胞](../analysis/voronoi.md)有共用的面，它们就是近邻，周期镜像也算在内。每个计入的面对应一对原子，`areas` 是这个面的面积。沿非周期方向，Voronoi 胞到盒子的壁面为止，这些壁面不算近邻。

哪些面要计入，由几个阈值决定，而且对每个胞单独判断。`relative_face_threshold` 和胞的表面积有关，所以用了它之后，一对原子可能只出现在其中一个原子的列表里。不用它时，每一对都按两个方向各出现一次，面积相同。一个原子的各对怎样排列，只取决于位置和盒子。

Voronoi 近邻列表可以传给使用这种近邻的分析，例如 `voronoi=True` 的 [Steinhardt 参数](../analysis/steinhardt.md)。需要截断半径以内的近邻，或者需要最近邻的分析，不接受它。

## 交给分析的列表 { #lists-given-to-analyses }

用 `neighbors=` 传入的列表，分析会直接读取，不做复制。列表里要有什么，取决于分析的种类：

- 使用截断半径以内近邻的分析，要求列表的截断半径不小于分析所用的截断半径。更远的原子对会略去。
- 使用 k 个最近邻的分析，要求列表中每个原子至少有 k 对。最近邻列表和按截断半径构建的列表都可以。

在第二种情况下，按截断半径构建的列表会发生变化：分析把每个原子最近的 k 对排到前面，顺序和最近邻列表一样。每个原子仍然是原来那些对，`j`、`shifts` 和 `distances` 的顺序一起改变。列表会记住已经排好了多少对，所以之后的分析只有在需要更多近邻时，才会再次排序。

这有两个后果。第一，要在分析之后读取列表的数组，不要在分析之前读取。第二，对一个原子的各对求和时，例如计算截断半径以内的 Steinhardt 参数，排序前后结果的最后几位可能不同，因为相加的顺序变了。

几个线程里的分析可以共用一个列表，因为同一时刻只有一个分析在读取它或给它排序。

## 方法 { #methods }

| 名称 | 返回 |
|---|---|
| `counts` | (N,) int64，每个原子有多少个原子对 |
| `i` | (P,) `mdapy.index_dtype`，每一对的第一个原子，每次访问都生成新数组 |
| `vectors` | (P, 3) float64，矢量 $\mathbf{r}_{ij}$，单位 Å，每次访问都生成新数组 |
| `within(cutoff)` | 这个列表中距离小于某个更小截断半径的原子对，顺序不变，也不重新搜索。对按截断半径构建的列表，如果给的就是它自己的截断半径，返回列表本身；给的截断半径更大，就抛出 `InvalidParameter`。对最近邻列表，先看每个原子到它最后一个近邻的距离，截断半径不能超过其中最小的一个，否则会缺少原子对，也抛出这个异常；得到的是按截断半径构建的列表。Voronoi 近邻列表总是抛出这个异常。 |
| `sorted()` | 由同样的原子对组成的列表，每个原子的各对按最近邻列表的顺序排列。Voronoi 近邻列表会保留面积 |
| `fits(system)` | 列表是否适用于某个体系，也就是这个体系的位置和盒子是否都与列表的相同 |
| `len(nl)` | 原子对的数目 P |

这些数组可以直接用 NumPy 处理。例如，可以对每个原子的近邻求和，或者查看某一个原子的各对：

```python
weights = np.exp(-nl.distances)
per_atom = np.bincount(nl.i, weights=weights, minlength=len(system))

pairs = slice(nl.offsets[5], nl.offsets[6])
nl.j[pairs], nl.distances[pairs]  # 原子 5 的近邻

ordered = nl.sorted()
nearest = ordered.j[ordered.offsets[:-1][nl.counts > 0]]  # 每个原子最近的近邻
```

下图显示原子 5 的 12 个最近邻，其中有几个在倾斜盒子的周期边界另一侧：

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

*三斜盒子里有 200 个原子，图中标出了原子 5（红色）和它的 12 个最近邻（橙色）。靠近盒子其他面的橙色原子，是隔着周期边界的近邻：它们各有一个周期镜像紧挨着原子 5，图中没有画出。*

<!-- translated from 2236e3d7b69a -->
