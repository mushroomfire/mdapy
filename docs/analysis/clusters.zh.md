# 团簇分析

`ClusterAnalysis` 找出由化学键连接的原子组（包括跨周期边界的连接），需要时还给出使每个团簇不被边界截断的原子位置，以及质心和回转半径。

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

若干铜颗粒，有些相互接触，每个团簇用不同颜色：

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

*从晶体中切出的九个球构成七个团簇：在 3 Å 截断半径内重叠或接触的球合为一个。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | `None` | Å | 距离小于它的原子成键 |
| `cutoffs` | dict of (str, str) to float64 | `None` | Å | 代替 `cutoff`：每对元素 `(a, b)` 一个键长上限，顺序任意；未给出的元素对不成键 |
| `unwrap` | bool | `False` | | 同时给出没有团簇被周期边界截断的原子位置 |
| `center_of_mass` | bool | `False` | | 同时计算每个团簇的质量和质心 |
| `gyration` | bool | `False` | | 同时计算每个团簇的回转张量和回转半径 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的参数。给定的近邻列表必须达到最大的截断半径；不给时，化学键在找到的同时即被使用，不保存。`cutoffs` 需要 `element` 列。质量取 `mass` 列，否则取元素的质量，再否则每个原子记为 1。

## 结果 { #results }

返回 `ClusterResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `cluster` | (N,) int64 | 每个原子所属的团簇，按原子数从大到小从 0 编号，原子数相同时按各团簇第一个原子的顺序；对应的列为 `cluster` |
| `sizes` | (clusters,) int64 | 每个团簇的原子数 |
| `spanning` | (clusters,) bool | 团簇是否与自身的周期镜像相连，即贯穿盒子 |
| `unwrapped` | (N, 3) float64 | 没有团簇被周期边界截断的位置（Å），每个团簇的第一个原子保持原位；给 `unwrap` 时有，否则为 `None` |
| `masses` | (clusters,) float64 | 每个团簇的质量（amu），没有质量时为其原子数；给 `center_of_mass` 时有，否则为 `None` |
| `center_of_mass` | (clusters, 3) float64 | 每个团簇的质心（Å）；给 `center_of_mass` 时有，否则为 `None` |
| `radius_of_gyration` | (clusters,) float64 | 每个团簇的回转半径 $R_g$（Å）；给 `gyration` 时有，否则为 `None` |
| `gyration_tensor` | (clusters, 3, 3) float64 | 每个团簇的回转张量 $G$（Å²）；给 `gyration` 时有，否则为 `None` |

## 错误 { #errors }

`cutoff` 和 `cutoffs` 没有恰好给出一个、截断半径不为正、元素未知或 `cutoffs` 为空时，构造函数抛出 `InvalidParameter`；近邻列表不适用时 `compute` 抛出该异常，给 `cutoffs` 而没有 `element` 列时抛出 `MissingProperty`。

## 定义 { #definition }

两个原子的距离小于其元素对的截断半径时成键；团簇是由化学键连通的极大原子集合。没有键的原子自成一个团簇。

展开后的位置保持每个团簇第一个原子不动，其他原子放在与其成键原子相邻的周期镜像处。记 $\mathbf u_i$ 为这些位置，$m_i$ 为质量为 $M$ 的团簇中各原子的质量，则

$$
\mathbf c = \frac{1}{M} \sum_i m_i \mathbf u_i , \qquad
G = \frac{1}{M} \sum_i m_i (\mathbf u_i - \mathbf c)(\mathbf u_i - \mathbf c)^T , \qquad
R_g = \sqrt{\operatorname{tr} G} .
$$

与自身周期镜像相连的团簇，例如贯通的网络或穿过盒子的层，没有不被截断的位置：它展开后的位置、质心和回转量取决于遍历化学键的顺序，`spanning` 会标记它。

## 另见 { #see-also }

- OVITO [Cluster analysis](https://docs.ovito.org/reference/pipelines/modifiers/cluster_analysis.html)。
- LAMMPS [`compute cluster/atom`](https://docs.lammps.org/compute_cluster_atom.html)。

<!-- translated from b3356f76ef47 -->
