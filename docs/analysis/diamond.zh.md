# 金刚石结构

`DiamondStructure` 在硅、锗、碳及其他四面体成键的晶体中区分立方金刚石与六方金刚石（lonsdaleite），在这类晶体中对四个最近邻做共近邻分析得不出任何信息。

```python
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.identify import DiamondStructure

# 由 3 x 3 x 3 个晶胞构成的立方金刚石硅
system = build_crystal("diamond", 5.431, elements="Si", repeat=(3, 3, 3))

result = DiamondStructure().compute(system)
result.counts()["cubic_diamond"]  # 216
```

用于一个硅多晶：

```python
from mdapy.build import build_crystal, build_polycrystal
from mdapy.visualization import render

grains = build_polycrystal(
    build_crystal("diamond", 5.431, elements="Si"), mp.Box(60.0), 6, seed=4
)
structures = DiamondStructure().compute(grains)
render(
    grains, "images/diamond.png", color=structures, width=1100, height=640, legend=True
)
```

![硅多晶的金刚石结构分析](images/diamond.png)

*刚构建好的六个硅晶粒：立方金刚石为青绿色，其第一和第二近邻为两种更浅的色调。只有当第二近邻也有序时原子才是立方金刚石；晶界上紧邻晶粒的原子是晶粒的近邻，其余为白色。*

## 参数 { #parameters }

`DiamondStructure()` 没有参数。`compute(system, *, neighbors=None, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的参数。给定的近邻列表必须包含每个原子的 4 个最近邻。

## 结果 { #results }

返回 [`StructureResult`](index.md#results)，类型为

| 索引 | 名称 | 默认颜色 |
|---|---|---|
| 0 | `other` | 白色 |
| 1 | `cubic_diamond` | 青绿 |
| 2 | `cubic_diamond_first_neighbor` | 浅青绿 |
| 3 | `cubic_diamond_second_neighbor` | 淡青绿 |
| 4 | `hexagonal_diamond` | 橙色 |
| 5 | `hexagonal_diamond_first_neighbor` | 浅橙 |
| 6 | `hexagonal_diamond_second_neighbor` | 淡橙 |

类型及其编号与 OVITO 相同。

## 错误 { #errors }

当近邻列表不包含 4 个最近邻，或没有周期方向的体系原子数少于 5 时，`compute` 抛出 `InvalidParameter`。

## 定义 { #definition }

原子的第一近邻是其 4 个最近邻。其中每一个又有自己的 4 个最近邻，其中之一必须是该原子本身；否则该原子为 `other`。每个第一近邻的另外三个最近邻合起来给出该原子的 12 个第二近邻，它们在立方金刚石中构成 fcc 壳层，在六方金刚石中构成 hcp 壳层。以它们平均距离的 $\frac{1+\sqrt 2}{2}$ 倍为截断半径，对这 12 个原子做共近邻分析来判定：fcc 为 `cubic_diamond`，hcp 为 `hexagonal_diamond`。然后按体系中的顺序逐个原子处理：仍为 `other` 且位于某个金刚石原子 4 个最近邻之列的原子成为其第一近邻（按该原子是立方还是六方金刚石）；处理完所有第一近邻后，仍为 `other` 且位于某个第一近邻 4 个最近邻之列的原子成为同一类型的第二近邻。按顺序最先到达某原子的那个决定其类型。

!!! quote "请引用"
    [Maras et al. (2016)](../reference/references.md#maras2016)。

<!-- translated from 2ab2cf171114 -->
