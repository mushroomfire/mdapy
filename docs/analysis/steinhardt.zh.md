# Steinhardt 参数

Steinhardt 参数 $q_l$ 描述一个原子与各近邻之间的键在空间中怎样排列。它们与晶体的取向无关，每种晶体结构都有自己的值，所以可以用来区分晶体、液体和玻璃。在 MDAPY 中它是 `SteinhardtParameters` 类：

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

这个类有下面的选项：

- 近邻可以按个数、按距离或按 Voronoi 胞来选。Voronoi 近邻还可以按面的面积加权。
- `average` 对每个原子和它的近邻取平均，原子有振动时，这样能更好地区分各种晶体结构。
- `solid` 比较成键原子周围的环境，从而区分类固体原子和类液体原子。

在下面的例子中，三种晶体的原子都沿每个轴随机偏移 0.15 Å（标准差）。取平均后的参数仍然能区分这些结构：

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

*扰动后的晶体取平均后的参数，每个点代表一个原子。fcc、hcp 和 bcc 的原子落在三片分开的点云中，与 [Lechner and Dellago (2008)](../reference/references.md#lechner2008) 一致。*

使用 `solid` 时，MDAPY 计算每个原子有多少个类固体键。如果一个键的两个原子周围环境的取向几乎相同，这个键就是类固体键；取向用 6 阶球谐函数衡量。至少有 7 个这种键的原子是类固体原子。在下面的例子中，铜晶体的上半部分像液体一样无序，下半部分的原子像在高温下一样偏移：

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
phases.solid_bonds  # 它们的类固体键数（每个原子共 12 个键）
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

*每个原子的类固体键数，从 0（深色）到 12（黄色）。晶体内部的每个原子都有 12 个。在无序的那一半，多数原子一个也没有。晶体在两个界面处最外面的一层介于两者之间，有 6 到 11 个。下面的界面位于周期边界处。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `degrees` | int32 序列 | (4, 6) | | 阶数 $l$，从 0 到 20 |
| `num_neighbors` | int32 | `None` | | 取多少个最近邻；它、`cutoff` 和 `voronoi` 都没有给出时取 12 |
| `cutoff` | float64 | `None` | Å | 改为以距离小于它的原子为近邻 |
| `voronoi` | bool | `False` | | 改为把 [Voronoi 胞](voronoi.md)与它有公共面的原子当作近邻 |
| `weighted` | bool | `False` | | 与 `voronoi` 一起使用，按面的面积给每个近邻加权 |
| `average` | bool | `False` | | 把 $q_{lm}$ 对原子和它的近邻取平均 |
| `solid` | bool | `False` | | 同时计算每个原子有多少个类固体键，并判断哪些是类固体原子 |
| `solid_degree` | int32 | 6 | | 与 `solid` 一起使用，键的球谐函数的阶数 $l$ |
| `bond_threshold` | float64 | 0.7 | | 与 `solid` 一起使用，两个原子的球谐函数的归一化乘积超过它时，这个键是类固体键 |
| `min_solid_bonds` | int32 | 7 | | 与 `solid` 一起使用，类固体键不少于这么多个的原子是类固体原子 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 的参数是[所有分析共有的](index.md#parameters)。如果传入近邻列表，它必须与近邻的选法相符：

- 使用 `num_neighbors` 时，它必须包含每个原子的这么多个最近邻。
- 使用 `cutoff` 时，它的截断半径不能小于这个值。
- 使用 `voronoi` 时，它必须是 [Voronoi 近邻](../structures/neighbor.md#voronoi-neighbors)的列表。这时由列表的阈值决定哪些面计入。不传入列表时，胞的每个面都计入。

非周期性盒子的壁永远不是近邻。

## 结果 { #results }

`compute` 返回 `SteinhardtResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `degrees` | int32 元组 | 各个阶数 |
| `q` | (N, degrees) float64 | 每个原子的 $q_l$，每个阶数一列；没有近邻的原子为 0 |
| `average` | bool | 参数是否取过平均 |
| `result[l]` | (N,) float64 | $l$ 阶的参数 |
| `solid_bonds` | (N,) int32 | 使用 `solid` 时，每个原子的类固体键数；否则为 `None` |
| `solid` | (N,) bool | 使用 `solid` 时，每个原子是不是类固体原子；否则为 `None` |

各列名为 `q4`、`q6` 等。选项按下面的顺序加在列名后面：`q6_average`、`q6_voronoi`、`q6_average_voronoi`、`q6_voronoi_weighted`。使用 `solid` 时，还有 `solid` 和 `solid_bonds` 两列。

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- `degrees` 为空，或者某个阶数不在 0 到 20 之间；
- `num_neighbors`、`cutoff` 和 `voronoi` 给出了不止一个；
- `num_neighbors` 小于 1，或者 `cutoff` 不为正；
- 使用了 `weighted`，却没有使用 `voronoi`；
- `solid_degree` 不是 0 到 20 的整数；
- `bond_threshold` 不在 −1 到 1 之间；
- `min_solid_bonds` 不是大于或等于 0 的整数。

遇到下面的情况，`compute` 会抛出 `InvalidParameter`：

- 近邻列表不合适；
- 使用 `num_neighbors` 时，体系没有周期方向，而且原子数不超过 `num_neighbors`；
- 使用 `voronoi` 时，两个原子在同一位置。

如果没有计算过阶数 $l$，`result[l]` 会抛出该异常。

## 定义 { #definition }

原子 $i$ 有 $N_b(i)$ 个近邻 $j$。设 $\hat{\mathbf r}_{ij}$ 是从 $i$ 到 $j$ 的方向，$Y_{lm}$ 是球谐函数，它的参数为

$$
q_{lm}(i) = \frac{1}{N_b(i)} \sum_{j} Y_{lm}(\hat{\mathbf r}_{ij}), \qquad
q_l(i) = \sqrt{\frac{4\pi}{2l + 1} \sum_{m=-l}^{l} \lvert q_{lm}(i) \rvert^2 } .
$$

**加权。** 使用 `weighted` 时，每个近邻的权重是它与原子 $i$ 共有的面的面积 $A_{ij}$。原子只要移动一点点，就可能多出或少掉一个很小的面。加权之后，这样的面对结果的影响很小：

$$
q_{lm}(i) = \frac{1}{\sum_j A_{ij}} \sum_{j} A_{ij}\, Y_{lm}(\hat{\mathbf r}_{ij}) .
$$

**取平均。** 使用 `average` 时，先把每个原子的 $q_{lm}$ 对这个原子和它的近邻取平均，不加权。然后由 $\bar q_{lm}$ 得到 $\bar q_l$，方法与由 $q_{lm}$ 得到 $q_l$ 相同：

$$
\bar q_{lm}(i) = \frac{1}{N_b(i) + 1} \Big( q_{lm}(i) + \sum_{j} q_{lm}(j) \Big),
$$

下面是完美晶格的 $q_l$ 值：

| 晶格 | 近邻 | $q_4$ | $q_6$ |
|---|---|---|---|
| fcc | 12，或 Voronoi | 0.190941 | 0.574524 |
| hcp | 12，或 Voronoi | 0.097222 | 0.484762 |
| bcc | 8 | 0.509175 | 0.628539 |
| bcc | 14，或 Voronoi | 0.036370 | 0.510688 |
| bcc | Voronoi，加权 | 0.224025 | 0.566940 |
| 二十面体 | 12 | 0 | 0.663325 |

**类固体原子。** 使用 `solid` 时，MDAPY 比较原子 $i$ 与它的近邻 $j$ 的球谐函数，阶数为 $l$ = `solid_degree`。两者几乎平行时，这个键是类固体键：

$$
d_l(i, j) = \frac{\operatorname{Re} \sum_{m=-l}^{l} q_{lm}(i)\, q_{lm}(j)^*}
{\sqrt{\sum_m \lvert q_{lm}(i) \rvert^2} \sqrt{\sum_m \lvert q_{lm}(j) \rvert^2}}
> d_c ,
$$

这里 $d_c$ 是 `bond_threshold`。$q_{lm}$ 按上面选定的近邻和权重计算，总是用没有取平均的值。一个原子至少有 `min_solid_bonds` 个这样的键，就是类固体原子（[ten Wolde et al. 1996](../reference/references.md#tenwolde1996)）。

在完美的 fcc 或 hcp 晶体中，每个键的 $d_6 = 1$；在 bcc 中，使用 `num_neighbors=14` 时也是如此。取 $l = 6$ 和 $d_c = 0.7$ 时，下限取 6 到 8 个键适合 fcc 和 bcc 晶体（[Filion et al. 2010](../reference/references.md#filion2010)）。没有近邻的原子没有键。

## 另见 { #see-also }

- [键取向关联](bond-orientational-correlation.md)给出键的取向在多远的范围内保持一致。
- OVITO 中同样的参数是 [Steinhardt parameters](https://docs.ovito.org/reference/pipelines/modifiers/steinhardt_parameters.html)。
- LAMMPS 中是 [`compute orientorder/atom`](https://docs.lammps.org/compute_orientorder_atom.html)。
- freud 用 [`SolidLiquid`](https://freud.readthedocs.io/en/latest/modules/order.html#freud.order.SolidLiquid) 找到同样的类固体键和类固体原子。

!!! quote "请引用"
    [Steinhardt et al. (1983)](../reference/references.md#steinhardt1983)；使用 `average` 时，还要引用 [Lechner and Dellago (2008)](../reference/references.md#lechner2008)；使用 `weighted` 时，还要引用 [Mickel et al. (2013)](../reference/references.md#mickel2013)；使用 `solid` 时，还要引用 [ten Wolde et al. (1996)](../reference/references.md#tenwolde1996)。

<!-- translated from 46757f74d08e -->
