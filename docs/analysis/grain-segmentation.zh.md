# 晶粒分割 { #grain-segmentation }

`GrainSegmentation` 找出多晶中的晶粒：晶格取向几乎相同的晶体原子组。取向由[多面体模板匹配](ptm.md)给出，做法与 OVITO 的 Grain segmentation 相同，同时给出晶粒的质心和半径。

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

每个原子按其晶粒着色，以及团簇的各次合并和所选的阈值：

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

*八个晶粒，各用一种颜色；边界上的原子已归入最近的晶粒。*

![团簇的合并](images/grain-merges.png)

*原子数都不少于 20 的两个团簇之间的合并，越大的团簇在越大的距离处合并。它们全部发生在晶粒内部：这里晶粒之间的取向差超过 4°，因此没有键连接其中两个晶粒。阈值（虚线）是符合该趋势的合并中最大的距离；取向差小于 4° 的不同晶粒或亚晶粒之间若有合并，会明显地落在阈值之外。*

## 参数 { #parameters }

`GrainSegmentation(threshold=None, *, method="graph", min_grain_size=100,
stacking_faults=True, adopt_orphans=True, structures=("fcc", "hcp", "bcc"),
rmsd_cutoff=0.1)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `threshold` | float64 | `None` | | `"graph"`：保留的合并中最大的对数合并距离，默认从合并中选取；`"spanning_tree"`：最大取向差，必须给出 |
| `method` | str | `"graph"` | | `"graph"`：对键图做节点对采样；`"spanning_tree"`：沿取向差最小的键合并 |
| `min_grain_size` | int64 | 100 | atoms | 更小的团簇不算晶粒 |
| `stacking_faults` | bool | `True` | | 层错和孪晶界上的原子（fcc 中的 hcp、立方金刚石中的六方金刚石，或反之）归入周围的晶粒 |
| `adopt_orphans` | bool | `True` | | 不属于任何晶粒的原子归入沿其键最近的晶粒 |
| `structures`, `rmsd_cutoff` | | | | [多面体模板匹配](ptm.md)的同名参数，在没有给出它的结果时用于做匹配 |

生成树的阈值以度为单位。结构类型必须包含晶粒的结构：由 hcp 原子构成的晶粒需要 `"hcp"`，硅的晶粒需要 `"cubic_diamond"`。

`compute(system, *, ptm=None, neighbors=None, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的参数，以及一个供复用的、由该体系做 `PolyhedralTemplateMatching(template_neighbors=True)` 得到的 [`PTMResult`](ptm.md)；沿周期方向，盒子宽度至少为键长的两倍。

## 结果 { #results }

返回 `GrainResult`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `grain` | (N,) int64 | | 每个原子所属的晶粒，是下面各数组中的索引；-1 表示没有 |
| `sizes` | (G,) int64 | atoms | 每个晶粒的原子数；晶粒在 `adopt_orphans` 添加不属于任何晶粒的原子之前按大小排序（与 OVITO 相同），因此某个晶粒最终可能比前一个略大 |
| `structure` | (G,) int8 | | 每个晶粒的结构类型，是 `names` 中的索引 |
| `names` | str 元组 | | [多面体模板匹配](ptm.md)的各结构类型 |
| `orientation` | (G, 4) float64 | | 平均晶格取向，四元数 (x, y, z, w)，与原子的相同 |
| `center` | (G, 3) float64 | Å | 质心，位于盒内 |
| `radius` | (G,) float64 | Å | 以质心为球心、能包含整个晶粒的最小球的半径 |
| `radius_of_gyration` | (G,) float64 | Å | |
| `colors` | (G, 3) float64 | | 每个晶粒一种互不相同的颜色，RGB 取值 0 到 1 |
| `atom_colors(*, ungrouped=(0.8, 0.8, 0.8))` | (N, 3) float64 | | 每个原子所属晶粒的颜色，不属于任何晶粒的原子为 `ungrouped` |
| `threshold` | float64 | | 所用的阈值：对数合并距离，生成树时为度 |
| `merge_distance`, `merge_size` | (M,) float64 | , atoms | 按顺序排列的原子数都不少于 20 的两个团簇之间的合并：合并距离（生成树时为度）和较小团簇的原子数 |
| `count` | int32 | | 晶粒数 |

`with_columns(result)` 添加列 `grain`。有 `mass` 列时质心按它加权。经周期边界与自身相连的晶粒没有质心：它的中心和半径取决于其中哪些原子恰好被一起展开。

## 错误 { #errors }

方法未知、生成树没有正的阈值、阈值不是有限值，或最小尺寸不是正整数时，构造函数抛出 `InvalidParameter`；模板匹配结果缺少近邻或属于别的体系（原子数、位置或盒子不同），以及盒子对键长来说太短时，`compute` 抛出该异常。

## 定义 { #definition }

多面体模板匹配给每个原子一个结构类型和一个晶格取向。每个原子与其模板的近邻成键，没有结构的原子与其 8 个最近邻成键。一条键的取向差是把一个原子的晶格转到另一个原子的晶格所需的最小角度（对保持晶格不变的各旋转取最小）；它只对同一结构的原子有定义。给 `stacking_faults` 时，fcc 与 hcp（立方与六方金刚石）中较少的那种结构的原子，从取向差最小的键开始逐个取得其跨共格界面近邻的结构和等价取向。

团簇从单个原子出发，沿取向差小于 4° 的键合并长大，每次合并把另一个团簇的取向（旋转到最近的等价取向）加入团簇中：

- `"graph"`：键是一张图的边，权重为 $\exp(-\theta^2/3)$，$\theta$ 为键的取向差（度）；节点对采样（[Bonald et al. 2018](../reference/references.md#bonald2018)）合并距离 $w_a w_b / w_{ab}$ 最小的一对团簇 $a$、$b$，其中 $w$ 为团簇及它们之间各边的权重，该值即合并距离。自动阈值用最小绝对偏差法以直线拟合合并距离的对数与合并尺寸（两个团簇大小的调和平均）的对数，并保留到最后一个位于该直线上方不超过 1.5 倍中位偏差处的合并为止。
- `"spanning_tree"`：像最小生成树那样，按取向差从小到大取键；合并距离即其键的取向差（[Panzarino and Rupert 2014](../reference/references.md#panzarino2014)）。

阈值以内的合并构成团簇；原子数不少于 `min_grain_size` 的团簇即为晶粒，从最大的起编号。其余原子，即孤儿原子（[Hoffrogge and Barrales-Mora 2017](../reference/references.md#hoffrogge2017)），归入沿键最近原子所在的晶粒。原子取向以单精度进入计算，与 OVITO 保存它们的方式相同。

!!! quote "请引用"
    多面体模板匹配引 [Larsen et al. (2016)](../reference/references.md#larsen2016)，节点对采样引 [Bonald et al. (2018)](../reference/references.md#bonald2018)。

<!-- translated from 9c0e3c85d4fa -->
