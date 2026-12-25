# Steinhardt 参数

`SteinhardtParameters` 给出每个原子的键取向序参量 $q_l$，它能区分晶体、液体和玻璃；可取原始值或对近邻平均后的值，近邻可按数目、按距离或按 Voronoi 胞确定，可选按 Voronoi 面的面积加权；给 `solid` 时，它还根据化学键共有的有序程度区分类固体原子和类液体原子。

```python
import numpy as np
from mdapy.analysis import SteinhardtParameters
from mdapy.build import build_crystal

# 由 3 x 3 x 3 个立方晶胞构成的 fcc 铜
system = build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3))

result = SteinhardtParameters(degrees=(4, 6), num_neighbors=12).compute(system)
result[6]  # 每个原子的 q6：fcc 中为 0.574524
averaged = SteinhardtParameters(cutoff=3.0, average=True).compute(system)
weighted = SteinhardtParameters(voronoi=True, weighted=True).compute(system)
system = system.with_columns(result)  # 列 q4 和 q6
```

即使原子扰动 0.15 Å，平均后的参数仍能区分各结构：

```python
from mdapy.build import build_crystal
from mdapy.visualization import plot

rng = np.random.default_rng(0)
crystals = {
    "fcc": build_crystal("fcc", 3.615, elements="Cu", repeat=(5, 5, 5)),
    "hcp": build_crystal("hcp", 3.21, elements="Mg", repeat=(6, 6, 4)),
    "bcc": build_crystal("bcc", 2.87, elements="Fe", repeat=(6, 6, 6)),
}
with plot.style():
    fig, ax = plot.figure("single")
    for name, crystal in crystals.items():
        shaken = crystal.with_columns(
            positions=crystal["positions"] + rng.normal(0, 0.15, (len(crystal), 3))
        )
        neighbors = 14 if name == "bcc" else 12  # bcc：前两个壳层
        q = SteinhardtParameters(
            degrees=(4, 6), num_neighbors=neighbors, average=True
        ).compute(shaken)
        ax.scatter(q[4], q[6], s=2, alpha=0.6, label=name)
    ax.set_xlabel(r"$\bar q_4$")
    ax.set_ylabel(r"$\bar q_6$")
    ax.legend(frameon=False, markerscale=4)
    plot.save(fig, "images/steinhardt", formats=("png",))
```

![扰动晶体的平均 Steinhardt 参数](images/steinhardt.png)

*三种晶体的每个原子画成一个点：fcc、hcp 和 bcc 落在分开的点云中，同 [Lechner and Dellago (2008)](../reference/references.md#lechner2008)。*

给 `solid` 时，每个原子得到类固体键的数目（即连接到那些 6 阶球谐函数与本原子几乎平行的近邻的键），至少有 7 根时为类固体：下面的铜上半部分像液体一样无序，下半部分像高温下那样有扰动：

```python
from mdapy.visualization import render

melt = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 12))
upper = melt["positions"][:, 2] > 22.0
shake = (
    rng.normal(0, 0.1, (len(melt), 3))
    + rng.normal(0, 0.6, (len(melt), 3)) * upper[:, None]
)
melt = melt.with_columns(positions=melt["positions"] + shake)

phases = SteinhardtParameters(solid=True).compute(melt)
phases.solid  # 类固体原子为 True
phases.solid_bonds  # 它们的类固体键数，共 12 根
melt = melt.with_columns(phases)  # 列 q4、q6、solid 和 solid_bonds

side = [0, -1, 0.15]
render(
    melt,
    "images/steinhardt-solid.png",
    color=phases.solid_bonds,
    value_range=(0, 12),
    view=side,
    legend="solid bonds",
)
```

![类固体和类液体原子](images/steinhardt-solid.png)

*每个原子的类固体键数，从 0（深色）到 12（黄色）：晶体中全为 12，无序的一半中很少，界面处（下面的界面跨过周期边界）有几层介于两者之间。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `degrees` | sequence of int32 | (4, 6) | | 阶数 $l$，0 到 20 |
| `num_neighbors` | int32 | `None` | | 最近邻个数；当它、`cutoff` 和 `voronoi` 都未给出时取 12 |
| `cutoff` | float64 | `None` | Å | 改为以距离小于它的原子为近邻 |
| `voronoi` | bool | `False` | | 改为以共享 [Voronoi 胞](voronoi.md)面的原子为近邻 |
| `weighted` | bool | `False` | | 与 `voronoi` 一起使用，按面积对每个近邻加权 |
| `average` | bool | `False` | | 对 $q_{lm}$ 在原子及其近邻上取平均 |
| `solid` | bool | `False` | | 同时统计每个原子的类固体键并判别类固体原子 |
| `solid_degree` | int32 | 6 | | 给 `solid` 时，键的球谐函数的阶数 $l$ |
| `bond_threshold` | float64 | 0.7 | | 给 `solid` 时，两原子球谐函数的归一化内积超过它时该键为类固体键 |
| `min_solid_bonds` | int32 | 7 | | 给 `solid` 时，类固体键至少有这么多时原子为类固体 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的参数。给定的近邻列表必须达到截断半径、包含每个原子的 `num_neighbors` 个最近邻，或者在给 `voronoi` 时是一个 [Voronoi 近邻](../structures/neighbor.md#voronoi-neighbors)列表，由它的阈值选取面；不给时，胞的每个面都算。非周期盒子的壁不算近邻。

## 结果 { #results }

返回 `SteinhardtResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `degrees` | tuple of int32 | 阶数 |
| `q` | (N, degrees) float64 | 每个原子的 $q_l$，每个阶数一列；没有近邻的原子为 0 |
| `average` | bool | 参数是否经过平均 |
| `result[l]` | (N,) float64 | $l$ 阶参数 |
| `solid_bonds` | (N,) int32 | 给 `solid` 时为每个原子的类固体键数，否则为 `None` |
| `solid` | (N,) bool | 给 `solid` 时为每个原子是否类固体，否则为 `None` |

它的列是 `q4`、`q6`、…，选项按此顺序体现在列名中：`q6_average`、`q6_voronoi`、`q6_average_voronoi`、`q6_voronoi_weighted`；给 `solid` 时还有 `solid` 和 `solid_bonds`。

## 错误 { #errors }

阶数不在 0 到 20 之间、`num_neighbors`、`cutoff` 和 `voronoi` 中给出多于一个、这两个数值之一不为正、给 `weighted` 而不给 `voronoi`、`solid_degree` 不是 0 到 20 的整数、`bond_threshold` 在 −1 到 1 之外，或 `min_solid_bonds` 不是不小于 0 的整数时，构造函数抛出 `InvalidParameter`；近邻列表不适用，或给 `voronoi` 时两个原子位置相同时，`compute` 抛出该异常；访问未计算的阶数时 `result[l]` 抛出该异常。

## 定义 { #definition }

对原子 $i$ 的 $N_b(i)$ 个近邻 $j$，记 $\hat{\mathbf r}_{ij}$ 为指向 $j$ 的方向，$Y_{lm}$ 为球谐函数，则

$$
q_{lm}(i) = \frac{1}{N_b(i)} \sum_{j} Y_{lm}(\hat{\mathbf r}_{ij}), \qquad
q_l(i) = \sqrt{\frac{4\pi}{2l + 1} \sum_{m=-l}^{l} \lvert q_{lm}(i) \rvert^2 } .
$$

给 `weighted` 时，每个近邻按它与原子 $i$ 共享面的面积 $A_{ij}$ 计权，这样极小位移即可产生或消失的小面贡献很小：

$$
q_{lm}(i) = \frac{1}{\sum_j A_{ij}} \sum_{j} A_{ij}\, Y_{lm}(\hat{\mathbf r}_{ij}) .
$$

给 `average` 时，每个原子的 $q_{lm}$ 先在原子及其近邻上取平均，这样能更清晰地区分晶体结构：

$$
\bar q_{lm}(i) = \frac{1}{N_b(i) + 1} \Big( q_{lm}(i) + \sum_{j} q_{lm}(j) \Big),
$$

$\bar q_l$ 按 $q_l$ 的方式由它们构成，平均本身不加权。完美晶格的值：

| 晶格 | 近邻 | $q_4$ | $q_6$ |
|---|---|---|---|
| fcc | 12，或 Voronoi | 0.190941 | 0.574524 |
| hcp | 12，或 Voronoi | 0.097222 | 0.484762 |
| bcc | 8 | 0.509175 | 0.628539 |
| bcc | 14，或 Voronoi | 0.036369 | 0.510688 |
| bcc | Voronoi，加权 | 0.224025 | 0.566940 |
| 二十面体 | 12 | 0 | 0.663325 |

给 `solid` 时，当原子 $i$ 与其近邻 $j$ 的 $l$ = `solid_degree` 阶球谐函数指向相近时，两者之间的键为类固体键：

$$
d_l(i, j) = \frac{\operatorname{Re} \sum_{m=-l}^{l} q_{lm}(i)\, q_{lm}(j)^*}
{\sqrt{\sum_m \lvert q_{lm}(i) \rvert^2} \sqrt{\sum_m \lvert q_{lm}(j) \rvert^2}}
> d_c ,
$$

$d_c$ = `bond_threshold`，用原始（未平均）的 $q_{lm}$，近邻和权重同上；至少有 `min_solid_bonds` 根这种键的原子为类固体（[ten Wolde et al. 1996](../reference/references.md#tenwolde1996)）。对 $l = 6$，$d_c = 0.7$ 和 6 到 8 根键适用于 fcc 和 bcc 晶体（[Filion et al. 2010](../reference/references.md#filion2010)）；在完美晶体中每根键都是类固体键，$d_6 = 1$。没有近邻的原子没有键。

## 另见 { #see-also }

- [键取向关联](bond-orientational-correlation.md)：化学键取向在多大范围内相似。
- OVITO [Steinhardt parameters](https://docs.ovito.org/reference/pipelines/modifiers/steinhardt_parameters.html)。
- LAMMPS [`compute orientorder/atom`](https://docs.lammps.org/compute_orientorder_atom.html)。
- freud [`SolidLiquid`](https://freud.readthedocs.io/en/latest/modules/order.html#freud.order.SolidLiquid)，相同的类固体键和原子。

!!! quote "请引用"
    [Steinhardt et al. (1983)](../reference/references.md#steinhardt1983)；使用 `average` 时另引 [Lechner and Dellago (2008)](../reference/references.md#lechner2008)；使用 `weighted` 时另引 [Mickel et al. (2013)](../reference/references.md#mickel2013)；使用 `solid` 时另引 [ten Wolde et al. (1996)](../reference/references.md#tenwolde1996)。

<!-- translated from 562ebb302211 -->
