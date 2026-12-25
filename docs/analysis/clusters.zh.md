# 团簇分析

团簇分析找出由键连在一起的原子组，例如纳米颗粒、液滴、析出相或分子。两个原子的距离小于截断半径就算成键，跨过周期边界也算。在 MDAPY 中它是 `ClusterAnalysis` 类。

它还可以按需要计算各团簇的质心和回转半径，并给出所有团簇都不被周期边界截断的原子位置：

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import ClusterAnalysis

# 30 Å 盒子中相距很远的两组原子
rng = np.random.default_rng(0)
positions = np.vstack([rng.random((20, 3)) * 4, rng.random((10, 3)) * 4 + 15])
system = mp.System(positions, mp.Box(30.0), elements="Cu")

result = ClusterAnalysis(cutoff=3.0).compute(system)
result.sizes  # 每个团簇的原子数，从大到小
system = system.with_columns(result)  # 列 'cluster'

clusters = ClusterAnalysis(cutoff=3.0, unwrap=True, center_of_mass=True, gyration=True)
result = clusters.compute(system)
result.center_of_mass, result.radius_of_gyration  # Å，每个团簇的值
whole = system.with_columns(
    positions=result.unwrapped
)  # 没有团簇被边界截断
```

下一个例子画出一些铜颗粒，其中有的互相接触，每个团簇用一种颜色：

```python
from mdapy.build import build_crystal
from mdapy.visualization import render

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(22, 22, 22))
rng = np.random.default_rng(3)
centers, radii = rng.uniform(15, 65, (9, 3)), rng.uniform(5, 10, 9)
distance = np.linalg.norm(crystal["positions"][:, None] - centers, axis=2)
particles = crystal.filter((distance < radii).any(axis=1))

found = ClusterAnalysis(cutoff=3.0).compute(particles)
found.sizes  # [396, 364, 322, 220, 79, 60, 48]：九个球，七个团簇
render(particles, "images/clusters.png", color=found.cluster, colormap="labels",
       box=False, width=800, height=600, legend="cluster")  # fmt: skip
```

![团簇](images/clusters.png)

*从铜晶体中切出的九个球构成七个团簇。互相重叠的球，或者相距小于截断半径 3 Å 的球，连成一个团簇。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | `None` | Å | 距离小于它的原子成键 |
| `cutoffs` | dict，从 (str, str) 到 float64 | `None` | Å | 代替 `cutoff`，为每对元素 `(a, b)` 指定一个键长，顺序任意；没有给出的元素对永远不成键 |
| `unwrap` | bool | `False` | | 同时给出所有团簇都不被周期边界截断的原子位置 |
| `center_of_mass` | bool | `False` | | 同时计算每个团簇的质量和质心 |
| `gyration` | bool | `False` | | 同时计算每个团簇的回转张量和回转半径 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 的参数是[所有分析共有的](index.md#parameters)。如果传入近邻列表，它的截断半径不能小于分析中最大的截断半径。`cutoffs` 需要 `element` 列。

计算质心、回转张量和回转半径时，质量取自 `mass` 列。没有这一列时，使用元素的质量；连元素也没有时，每个原子的质量都取 1。

## 结果 { #results }

`compute` 返回 `ClusterResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `cluster` | (N,) int64 | 每个原子所属的团簇，从 0 开始按团簇从大到小编号，大小相同的按第一个原子的先后排列；它的列是 `cluster` |
| `sizes` | (clusters,) int64 | 每个团簇的原子数 |
| `spanning` | (clusters,) bool | 团簇是否与自己的周期镜像相连，也就是贯穿盒子 |
| `unwrapped` | (N, 3) float64 | 所有团簇都不被周期边界截断的位置（Å），每个团簇的第一个原子留在原位；使用 `unwrap` 时才有，否则为 `None` |
| `masses` | (clusters,) float64 | 每个团簇的质量（amu），没有质量时是它的原子数；使用 `center_of_mass` 时才有，否则为 `None` |
| `center_of_mass` | (clusters, 3) float64 | 每个团簇的质心（Å）；使用 `center_of_mass` 时才有，否则为 `None` |
| `radius_of_gyration` | (clusters,) float64 | 每个团簇的回转半径 $R_g$（Å）；使用 `gyration` 时才有，否则为 `None` |
| `gyration_tensor` | (clusters, 3, 3) float64 | 每个团簇的回转张量 $G$（Å²）；使用 `gyration` 时才有，否则为 `None` |

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- `cutoff` 和 `cutoffs` 都没有给出，或者两个都给出了；
- 某个截断半径不为正；
- `cutoffs` 为空，或者其中有未知的元素。

如果近邻列表不合适，`compute` 会抛出 `InvalidParameter`。如果使用了 `cutoffs`，而体系没有 `element` 列，则抛出 `MissingProperty`。

## 定义 { #definition }

两个原子的距离小于截断半径时成键；使用 `cutoffs` 时，截断半径取这两种元素的值。两个原子之间如果有一串键相连，它们就属于同一个团簇。没有键的原子自成一个团簇。

展开后的位置让每个团簇的第一个原子留在原处，其他原子都移到与其成键原子相邻的那个周期镜像处。设 $\mathbf u_i$ 是这些位置，$m_i$ 是团簇中各原子的质量，$M$ 是团簇的质量，则质心 $\mathbf c$、回转张量 $G$ 和回转半径 $R_g$ 为

$$
\mathbf c = \frac{1}{M} \sum_i m_i \mathbf u_i , \qquad
G = \frac{1}{M} \sum_i m_i (\mathbf u_i - \mathbf c)(\mathbf u_i - \mathbf c)^T , \qquad
R_g = \sqrt{\operatorname{tr} G} .
$$

**贯穿盒子的团簇。** 贯通整个盒子的网络或层，与自己的周期镜像成键。这样的团簇，无论怎样放置都会被截断。它展开后的位置、质心、回转张量和回转半径取决于沿键遍历的顺序，没有物理意义。这些团簇的 `spanning` 为 `True`。

## 另见 { #see-also }

- OVITO 中同样的分析是 [Cluster analysis](https://docs.ovito.org/reference/pipelines/modifiers/cluster_analysis.html)。
- LAMMPS 中是 [`compute cluster/atom`](https://docs.lammps.org/compute_cluster_atom.html)。

<!-- translated from de3f5313c352 -->
