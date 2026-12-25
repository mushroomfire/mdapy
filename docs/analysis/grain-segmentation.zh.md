# 晶粒分割 { #grain-segmentation }

`GrainSegmentation` 找出多晶的晶粒。晶粒是一组晶格取向几乎相同的晶体原子，每个原子的取向由[多面体模板匹配](ptm.md)计算。结果中有每个晶粒的大小、取向、质心和半径。方法与 OVITO 的 Grain segmentation 相同。

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal, build_polycrystal
from mdapy.identify import GrainSegmentation

# 铜的八个晶粒，原子位移约 0.04 Å
copper = build_crystal("fcc", 3.615, elements="Cu")
grains = build_polycrystal(copper, mp.Box(60.0), 8, seed=2)
shake = np.random.default_rng(0).normal(0, 0.04, (len(grains), 3))
grains = grains.with_columns(positions=grains["positions"] + shake)

result = GrainSegmentation().compute(grains)
result.count  # 8
result.sizes  # [2885, 2666, ..., 1353] 个原子，大致从大到小
result.orientation[0]  # 最大晶粒的平均晶格取向，(x, y, z, w)
result.center[0], result.radius_of_gyration[0]  # Å
grains = grains.with_columns(result)  # 列 grain，-1 表示不属于任何晶粒

# 沿取向差最小的键合并，至多 3 度
tree = GrainSegmentation(3.0, method="spanning_tree").compute(grains)
```

两幅图可以帮助检查结果：一幅给原子按所属的晶粒着色，另一幅画出团簇的合并和选定的阈值。

```python
from mdapy.visualization import plot, render

names = [f"grain {k}: {n} atoms" for k, n in enumerate(result.sizes)]
render(
    grains,
    "images/grain-segmentation.png",
    color=result.atom_colors(),
    legend=dict(zip(names, result.colors)),
    width=1000,
    height=600,
)

with plot.style():
    fig, ax = plot.figure("single")
    ax.scatter(np.log(result.merge_distance), result.merge_size, s=4)
    ax.axvline(result.threshold, color="0.5", linestyle="--")
    ax.set_xlabel("Log merge distance")
    ax.set_ylabel("Merge size (atoms)")
    ax.set_yscale("log")
    plot.save(fig, "images/grain-merges", formats=("png",))
```

![铜多晶的晶粒](images/grain-segmentation.png)

*例子中的八个晶粒，各用一种颜色。晶界上的原子已经归入最近的晶粒。*

![团簇的合并](images/grain-merges.png)

*分析过程中团簇的合并，只画出两个团簇都至少有 20 个原子的合并。团簇越大，合并时的距离越大。所有这些合并都发生在晶粒内部，因为这里晶粒之间的取向差大于 4°，没有键连接两个晶粒。虚线是阈值，也就是符合这个趋势的合并中最大的距离。*

## 参数 { #parameters }

`GrainSegmentation(threshold=None, *, method="graph", min_grain_size=100, stacking_faults=True, adopt_orphans=True, structures=("fcc", "hcp", "bcc"), rmsd_cutoff=0.1)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `threshold` | float64 | `None` | | 对于 `"graph"`，是团簇能够合并的最大合并距离的对数，默认根据合并的情况自动选取；对于 `"spanning_tree"`，是以度为单位的最大取向差，必须给出 |
| `method` | str | `"graph"` | | `"graph"` 对键构成的图做节点对采样来合并团簇；`"spanning_tree"` 沿取向差最小的键合并 |
| `min_grain_size` | int64 | 100 | atoms | 更小的团簇不算晶粒 |
| `stacking_faults` | bool | `True` | | 层错和孪晶界的原子（fcc 中的 hcp、立方金刚石中的六方金刚石，或者反过来）归入周围的晶粒 |
| `adopt_orphans` | bool | `True` | | 不属于任何晶粒的原子归入沿键最近的晶粒 |
| `structures`、`rmsd_cutoff` | | | | [多面体模板匹配](ptm.md)的参数，没有传入它的结果时使用 |

`structures` 必须包含晶粒的结构，例如 hcp 晶粒需要 `"hcp"`，硅的晶粒需要 `"cubic_diamond"`。在两种方法中，团簇都不会沿取向差达到 4° 的键合并，因此对于生成树，大于 4° 的阈值不会改变结果。

`compute(system, *, ptm=None, neighbors=None, progress=None, cancel=None)` 有[所有分析共有的参数](index.md#parameters)。如果已经有这个体系的 [`PTMResult`](ptm.md)，可以作为 `ptm` 传入；它必须来自 `PolyhedralTemplateMatching(template_neighbors=True)`。沿每个周期方向，盒子的宽度必须大于最长的键的两倍。

## 结果 { #results }

`compute` 返回 `GrainResult`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `grain` | (N,) int64 | | 每个原子所属的晶粒，是下面各数组中的索引；-1 表示不属于任何晶粒 |
| `sizes` | (G,) int64 | atoms | 每个晶粒的原子数。与 OVITO 相同，先按大小给晶粒排序，再由 `adopt_orphans` 加入其余原子，所以一个晶粒最后可能比它前一个略大 |
| `structure` | (G,) int8 | | 每个晶粒的结构类型，是 `names` 中的索引 |
| `names` | str 元组 | | [多面体模板匹配](ptm.md)的各结构类型 |
| `orientation` | (G, 4) float64 | | 晶格的平均取向，与原子的取向一样是四元数 (x, y, z, w) |
| `center` | (G, 3) float64 | Å | 质心，位于盒内 |
| `radius` | (G,) float64 | Å | 以质心为球心、能包含整个晶粒的最小球的半径 |
| `radius_of_gyration` | (G,) float64 | Å | 晶粒的回转半径 |
| `colors` | (G, 3) float64 | | 每个晶粒一种互不相同的颜色，RGB 取值 0 到 1 |
| `atom_colors(*, ungrouped=(0.8, 0.8, 0.8))` | (N, 3) float64 | | 每个原子所属晶粒的颜色，不属于任何晶粒的原子为 `ungrouped` |
| `threshold` | float64 | | 实际使用的阈值：合并距离的对数，生成树时以度为单位 |
| `merge_distance`、`merge_size` | (M,) float64 | ，原子数 | 两个团簇都至少有 20 个原子的合并，按距离排序：合并距离（生成树时以度为单位）和较小团簇的原子数 |
| `count` | int32 | | 晶粒数 |

`system.with_columns(result)` 添加列 `grain`。

如果体系有 `mass` 列，质心和回转半径按质量加权。如果晶粒通过周期边界与自身相连，它就没有明确的质心。这时它的质心和半径取决于取了各个原子的哪个周期镜像。

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- `method` 是未知的；
- 方法是 `"spanning_tree"`，但没有给出 `threshold`，或者它不是正数；
- `threshold` 不是有限值；
- `min_grain_size` 不是正整数；
- `structures` 或 `rmsd_cutoff` 无效，条件与[多面体模板匹配](ptm.md#errors)相同。

遇到下面的情况，`compute` 会抛出 `InvalidParameter`：

- `PTMResult` 属于另一个体系，即原子数、位置或盒子不同；
- 计算 `PTMResult` 时没有设 `template_neighbors=True`；
- 近邻列表不属于这个体系，或者没有包含每个原子的 18 个最近邻；
- 盒子沿某个周期方向太小，容不下这些键。这时应该先复制体系。

## 定义 { #definition }

**键与取向差。** 多面体模板匹配给出每个原子的结构和晶格取向。每个原子与它的模板中的近邻成键，没有结构的原子与它的 8 个最近邻成键。一根键的取向差，是把一个原子的晶格转到另一个原子的晶格所需的最小角度，其中考虑了晶格的对称性。只有两个原子的结构相同时，它才有定义。

**层错。** 设 `stacking_faults=True` 时，MDAPY 比较 fcc 和 hcp 原子的数目。数目较少的那种结构的原子，取共格界面另一侧近邻的结构和等价取向。这个过程从取向差最小的键开始，逐个原子向外扩展。立方和六方金刚石也这样处理。

**合并。** 开始时，每个原子自成一个团簇。然后，团簇沿取向差小于 4° 的键合并。每次合并时，先把其中一个团簇的取向转到最近的等价取向，再把两个团簇的取向相加。两种方法的区别在于合并的顺序和合并的距离：

- `"graph"` 把键看作一张图的边。边的权重是 $\exp(-\theta^2/3)$，其中 $\theta$ 是键的取向差，以度为单位。节点对采样（[Bonald et al. 2018](../reference/references.md#bonald2018)）每次合并距离 $w_a w_b / w_{ab}$ 最小的一对团簇 $a$ 和 $b$。这里 $w_a$ 和 $w_b$ 是两个团簇的权重，$w_{ab}$ 是它们之间的边的权重。
- `"spanning_tree"` 与构造最小生成树一样，按取向差从小到大处理各根键。合并的距离就是这根键的取向差（[Panzarino and Rupert 2014](../reference/references.md#panzarino2014)）。

**自动选取阈值。** 对于 `"graph"`，MDAPY 用最小绝对偏差法给各次合并拟合一条直线：合并距离的对数随合并大小的对数的变化。合并大小是两个团簇大小的调和平均。有些合并高出直线不到 1.5 倍中位偏差，阈值就是这些合并中最大的距离。

**晶粒。** 阈值以内的合并保留下来。至少有 `min_grain_size` 个原子的团簇就是晶粒，从最大的开始编号。设 `adopt_orphans=True` 时，其余的原子称为孤儿原子（[Hoffrogge and Barrales-Mora 2017](../reference/references.md#hoffrogge2017)）。对于每个孤儿原子，沿键找到离它最近的晶粒原子，它就归入那个晶粒。

MDAPY 使用单精度的原子取向，因为 OVITO 就是这样保存的。

!!! quote "请引用"
    多面体模板匹配请引用 [Larsen et al. (2016)](../reference/references.md#larsen2016)，节点对采样请引用 [Bonald et al. (2018)](../reference/references.md#bonald2018)。

<!-- translated from 33a12ac08b62 -->
