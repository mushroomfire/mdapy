# 面缺陷

`PlanarFaults` 根据[多面体模板匹配](ptm.md)在 fcc 晶体 {111} 面中找到的类 hcp 原子，找出 fcc 晶体的面缺陷（层错和共格孪晶界）并估计其面积，与 OVITO 的 Identify fcc planar faults 相同。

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

通过在选定的 (111) 面以上做滑移，在一个晶体中构造内禀层错、外禀层错和孪晶：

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

*沿 x 观察。自下而上：内禀层错（红色，两层）、外禀层错（橙色，两层之间隔一层 fcc），以及孪晶两侧的两个共格孪晶界（蓝色），孪晶中的原子排向相反方向倾斜。*

## 参数 { #parameters }

`PlanarFaults(structures=("fcc", "hcp", "bcc"), *, rmsd_cutoff=0.1, extrinsic=False)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `structures` | iterable of str | `("fcc", "hcp", "bcc")` | | 多面体模板匹配要寻找的结构，须包含 fcc 和 hcp |
| `rmsd_cutoff` | float64 | 0.1 | | 偏离最佳模板超过它的原子记为 other；0 表示不设阈值 |
| `extrinsic` | bool | `False` | | 同时寻找外禀层错，否则它们表现为两个共格孪晶界 |

`compute(system, *, ptm=None, neighbors=None, progress=None, cancel=None)` 运行多面体模板匹配，或接收同一体系上已用 `template_neighbors=True` 计算过的 `PTMResult`；`neighbors`、`progress` 和 `cancel` 与[所有分析](index.md#parameters)相同。

## 结果 { #results }

返回 `PlanarFaultResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `fault` | (N,) int8 | 每个原子的类型，是 `names` 中的索引 |
| `names` | tuple of str | `non-hcp`、`other hcp`、`intrinsic stacking fault`、`coherent twin boundary` 和 `multilayer stacking fault`（编号与 OVITO 相同），以及 `extrinsic stacking fault` |
| `colors` | tuple of (3,) float64 | 每种类型的默认颜色 |
| `interatomic_distance` | (N,) float64 | 每个原子所匹配晶格中最近邻间距（Å） |
| `counts()` | dict of str to int64 | 每种类型的原子数 |
| `areas()` | dict of str to float64 | 内禀层错、共格孪晶界和外禀层错的面积（Å²） |

对应的列为 `planar_fault`。

## 错误 { #errors }

要寻找的结构不含 fcc 和 hcp，或 RMSD 阈值为负时，构造函数抛出 `InvalidParameter`；`PTMResult` 来自另一个体系或不含按模板顺序排列的近邻时，`compute` 抛出该异常。

## 定义 { #definition }

类 hcp 原子在其基面（即 fcc 晶体的某个 {111} 面）内有六个近邻，上方和下方各有三个。两个上下相邻的类 hcp 原子是堆叠的，其基面彼此平行，除非有某个原子同时位于两者的基面内。每个类 hcp 原子先按其基面内的类 hcp 近邻、堆叠在其上下的类 hcp 近邻以及上下方的 fcc 近邻来分类：

- 仅一侧有堆叠的类 hcp 近邻：**内禀层错**，两层类 hcp 原子；
- 没有堆叠的类 hcp 近邻，基面内至少有一个类 hcp 近邻，且两侧都有 fcc 近邻：**共格孪晶界**，一层；
- 两侧都有堆叠的类 hcp 近邻：**多层层错**，三层或更多；
- 否则为 **other hcp**，即不属于任何面缺陷的类 hcp 原子。

接着按原子索引顺序对类 hcp 原子做第二遍处理（与 OVITO 相同），并在过程中修改类型：类 hcp 基面近邻中包含层错原子而不含孪晶界原子的孪晶界原子或 other 原子变为层错原子，反之亦然；堆叠在多层层错原子上的层错原子变为多层层错原子。因此，缺陷边缘（靠近不全位错处）的原子可能取决于原子的顺序。

给 `extrinsic` 时，最后一遍处理把两个类 hcp 原子层之间单层 fcc 原子旁的孪晶界原子判为**外禀层错**：即某个孪晶界原子的上方或下方有一个 fcc 近邻，该近邻至少有五个类 hcp 近邻和五个 fcc 近邻，就像一个 fcc 原子在其上下两层中有六个类 hcp 近邻、在本层中有六个 fcc 近邻那样。外禀层错（即在堆垛序列中插入一层）正是这样一个两层的孪晶。这一遍读取的是前几遍留下的类型，不依赖原子的顺序。

{111} 面中一个原子所占面积为 $\tfrac{\sqrt3}{2}d^2$，$d$ 为原子间距；层错是两层原子，孪晶界一层，外禀层错两层：

$$
A_\mathrm{ISF} = \frac{\sqrt3}{4}\sum_{i \in \mathrm{ISF}} d_i^2, \qquad
A_\mathrm{TB} = \frac{\sqrt3}{2}\sum_{i \in \mathrm{TB}} d_i^2, \qquad
A_\mathrm{ESF} = \frac{\sqrt3}{4}\sum_{i \in \mathrm{ESF}} d_i^2 .
$$

相邻的不同种类缺陷可能看起来相同：多层层错可能是相邻平面上的若干层错或孪晶界。

## 另见 { #see-also }

- [多面体模板匹配](ptm.md)，它找出类 hcp 原子。
- OVITO [Identify fcc planar faults](https://docs.ovito.org/reference/pipelines/modifiers/identify_fcc_planar_faults.html)。

<!-- translated from d07a6ce26e10 -->
