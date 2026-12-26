# 面缺陷

`PlanarFaults` 找出 fcc 晶体中的层错和共格孪晶界，并估计它们的面积。这些缺陷上的原子，周围的结构与 hcp 相似，可以用[多面体模板匹配](ptm.md)识别。再根据这些类 hcp 原子怎样堆垛，就能判断它们属于哪种缺陷。OVITO 的 Identify fcc planar faults 用的是同样的方法。

```python
import numpy as np
from mdapy.build import build_crystal, slip
from mdapy.identify import PlanarFaults
from mdapy.transform import replicate

# z 沿 [111] 的 fcc 铜，某一平面以上滑移 a/6 [11-2]
a = 3.615
cell = build_crystal(
    "fcc", a, elements="Cu", orientation=[(1, -1, 0), (1, 1, -2), (1, 1, 1)]
)
crystal = replicate(cell, (6, 4, 8))
faulted = slip(crystal, [0, a / np.sqrt(6), 0], height=0.51)

result = PlanarFaults().compute(faulted)
result.counts()["intrinsic stacking fault"]  # 96：两层，每层 48 个原子
result.areas()["intrinsic stacking fault"]  # 271.6 Å²，盒子的截面积
faulted = faulted.with_columns(result)  # planar_fault
```

下面的例子让选定的 (111) 面以上的晶体滑移，在同一个晶体里构造一个内禀层错、一个外禀层错和一个孪晶：

```python
from mdapy.visualization import render

crystal = replicate(cell, (6, 4, 20))  # 60 个 (111) 面
b = [0, a / np.sqrt(6), 0]
faults = slip(crystal, b, height=10.5 / 60)  # 内禀层错
for plane in (25.5, 26.5):  # 外禀层错：两个相邻平面
    faults = slip(faults, b, height=plane / 60)
for plane in range(6):  # 六层厚的孪晶：连续六个平面
    faults = slip(faults, b, height=(40.5 + plane) / 60)

found = PlanarFaults(extrinsic=True).compute(faults)
colors = np.asarray(found.colors)[found.fault]
render(
    faults,
    "images/planar-faults.png",
    color=colors,
    view="left",
    width=760,
    height=900,
    legend=dict(zip(found.names, found.colors)),
)
```

![面缺陷](images/planar-faults.png)

*三种面缺陷，沿 x 观察。从下往上：内禀层错（红色，两层）、外禀层错（橙色，两层，中间隔一层 fcc），以及孪晶两侧的两个共格孪晶界（蓝色）。在孪晶内部，原子列向另一侧倾斜。*

## 参数 { #parameters }

`PlanarFaults(structures=("fcc", "hcp", "bcc"), *, rmsd_cutoff=0.1, extrinsic=False)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `structures` | str 的可迭代对象 | `("fcc", "hcp", "bcc")` | | 多面体模板匹配要寻找的结构，必须包含 fcc 和 hcp |
| `rmsd_cutoff` | float64 | 0.1 | | 与最佳模板的 RMSD 大于它的原子是 `other`；0 表示不设截断 |
| `extrinsic` | bool | `False` | | 还寻找外禀层错；否则它们算作两个共格孪晶界 |

`compute(system, *, ptm=None, neighbors=None, progress=None, cancel=None)` 有[所有分析共有的参数](index.md#parameters)。它自己会做多面体模板匹配。如果已经有同一体系的 `PTMResult`，可以作为 `ptm` 传入；计算它时必须设 `template_neighbors=True`。

## 结果 { #results }

`compute` 返回 `PlanarFaultResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `fault` | (N,) int8 | 每个原子的类型，是 `names` 中的索引 |
| `names` | str 元组 | `non-hcp`、`other hcp`、`intrinsic stacking fault`、`coherent twin boundary` 和 `multilayer stacking fault`（编号与 OVITO 相同），以及 `extrinsic stacking fault` |
| `colors` | (3,) float64 元组 | 每种类型的默认颜色 |
| `interatomic_distance` | (N,) float64 | 每个原子所匹配晶格中最近邻间距（Å） |
| `counts()` | dict of str to int64 | 每种类型的原子数 |
| `areas()` | dict of str to float64 | 内禀层错、共格孪晶界和外禀层错的面积（Å²） |

它的列是 `planar_fault`。

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- `structures` 没有包含 fcc 和 hcp，或者包含未知的名称；
- `rmsd_cutoff` 是负数。

遇到下面的情况，`compute` 会抛出 `InvalidParameter`：

- `PTMResult` 的原子数与体系不同，或者计算它时没有设 `template_neighbors=True`；
- 近邻列表不属于这个体系，或者没有包含每个原子的 18 个最近邻。

## 定义 { #definition }

**堆垛中的近邻。** 类 hcp 原子的基面是 fcc 晶体的一个 {111} 面，它在基面内有六个近邻，在基面上方和下方各有三个。一上一下的两个类 hcp 原子，如果基面平行，就算互相堆叠。只要没有原子同时位于两者的基面内，就是这种情况。

**第一遍。** MDAPY 根据三种近邻给每个类 hcp 原子分类：基面内的类 hcp 近邻、上下方与它堆叠的类 hcp 近邻，以及上下方的 fcc 近邻。

- **内禀层错**只在一侧有堆叠的类 hcp 近邻，由两层类 hcp 原子组成。
- **共格孪晶界**没有堆叠的类 hcp 近邻，在基面内至少有一个类 hcp 近邻，而且两侧都有 fcc 近邻。它只有一层。
- **多层层错**在两侧都有堆叠的类 hcp 近邻，由三层或更多层组成。
- 其余的原子是 **other hcp**，也就是不属于任何面缺陷的类 hcp 原子。

**第二遍。** 接着，MDAPY 按索引的顺序再处理一遍类 hcp 原子，与 OVITO 相同，并且边处理边修正类型：

- 对于孪晶界原子或 `other hcp` 原子，如果它在基面内的类 hcp 近邻中有层错原子而没有孪晶界原子，它就变为层错原子。
- 对于 `other hcp` 原子，如果这些近邻中有孪晶界原子而没有层错原子，它就变为孪晶界原子。
- 多层层错原子上下方的近邻中，层错原子变为多层层错原子。

因此，在缺陷的边缘，也就是不全位错旁边，得到的类型可能与原子的顺序有关。

**外禀层错。** 外禀层错是在堆垛中多出一层。它看起来像一个两层厚的孪晶，两层类 hcp 原子之间只有一层 fcc 原子。设 `extrinsic=True` 时，最后还有一遍处理，找出紧挨着这种单层 fcc 原子的孪晶界原子。这一层中的 fcc 原子，在上下两层中有六个类 hcp 近邻，在本层中有六个 fcc 近邻。如果孪晶界原子的上方或下方有一个 fcc 近邻，而这个 fcc 近邻的这两种近邻都至少有五个，这个孪晶界原子就属于外禀层错。这一遍读取的是前两遍得到的类型，所以与原子的顺序无关。

**面积。** 在 {111} 面内，每个原子的面积是 $\tfrac{\sqrt3}{2}d^2$，其中 $d$ 是它的原子间距。内禀层错有两层原子，孪晶界有一层，外禀层错有两层：

$$
A_\mathrm{ISF} = \frac{\sqrt3}{4}\sum_{i \in \mathrm{ISF}} d_i^2, \qquad
A_\mathrm{TB} = \frac{\sqrt3}{2}\sum_{i \in \mathrm{TB}} d_i^2, \qquad
A_\mathrm{ESF} = \frac{\sqrt3}{4}\sum_{i \in \mathrm{ESF}} d_i^2 .
$$

**相邻平面上的缺陷。** 不同的缺陷紧挨在一起时，看起来可能一样。例如，多层层错可能是相邻平面上的几个层错或孪晶界。

## 另见 { #see-also }

- [多面体模板匹配](ptm.md)找出类 hcp 原子。
- OVITO 中同样的分析是 [Identify fcc planar faults](https://docs.ovito.org/reference/pipelines/modifiers/identify_fcc_planar_faults.html)。

<!-- translated from 5a9981111712 -->
