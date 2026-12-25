# 金刚石结构

金刚石结构分析在硅、锗、碳和其他以四面体方式成键的晶体中，区分立方金刚石和六方金刚石（lonsdaleite）。[共近邻分析](cna.md)做不到这一点，因为在这两种结构中，一个原子的四个最近邻构成同样的四面体。两者只在第二近邻上不同，这种分析看的正是第二近邻。在 MDAPY 中它是 `DiamondStructure` 类：

```python
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.identify import DiamondStructure

# 由 3 x 3 x 3 个晶胞构成的立方金刚石硅
system = build_crystal("diamond", 5.431, elements="Si", repeat=(3, 3, 3))

result = DiamondStructure().compute(system)
result.counts()["cubic_diamond"]  # 216
```

下面的例子分析硅多晶：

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

*六个硅晶粒，还没有弛豫。立方金刚石是青绿色，它的第一和第二近邻是两种更浅的颜色。只有第二近邻也有序时，原子才算立方金刚石。因此，晶界上紧挨着晶粒的原子算作第一或第二近邻，晶界的其余部分是 other（白色）。*

## 参数 { #parameters }

`DiamondStructure()` 没有参数。

`compute(system, *, neighbors=None, progress=None, cancel=None)` 的参数是[所有分析共有的](index.md#parameters)。如果传入近邻列表，它必须包含每个原子的 4 个最近邻。

## 结果 { #results }

`compute` 返回 [`StructureResult`](index.md#results)，类型如下，编号与 OVITO 相同：

| 编号 | 名称 | 默认颜色 |
|---|---|---|
| 0 | `other` | 白色 |
| 1 | `cubic_diamond` | 青绿 |
| 2 | `cubic_diamond_first_neighbor` | 浅青绿 |
| 3 | `cubic_diamond_second_neighbor` | 淡青绿 |
| 4 | `hexagonal_diamond` | 橙色 |
| 5 | `hexagonal_diamond_first_neighbor` | 浅橙 |
| 6 | `hexagonal_diamond_second_neighbor` | 淡橙 |

它的列是 `diamond_structure`。

## 错误 { #errors }

遇到下面的情况，`compute` 会抛出 `InvalidParameter`：

- 近邻列表不属于这个体系，或者没有包含每个原子的 4 个最近邻；
- 体系没有周期方向，而且不到 5 个原子。

## 定义 { #definition }

原子的第一近邻是它的 4 个最近邻。每个第一近邻又有自己的 4 个最近邻，其中一个必须是这个原子本身，否则这个原子是 `other`。每个第一近邻剩下的三个最近邻，合起来就是这个原子的 12 个第二近邻。它们在立方金刚石中构成 fcc 壳层，在六方金刚石中构成 hcp 壳层。

对这 12 个原子做共近邻分析，就能判断结构，截断半径取它们平均距离的 $\frac{1+\sqrt 2}{2}$ 倍。如果它们是 fcc，这个原子就是 `cubic_diamond`；如果是 hcp，就是 `hexagonal_diamond`。

然后再处理两遍，标记金刚石原子周围的原子：

1. 如果一个原子仍是 `other`，又是某个金刚石原子的 4 个最近邻之一，它就成为第一近邻，立方还是六方与那个金刚石原子相同。
2. 如果一个原子仍是 `other`，又是某个第一近邻的 4 个最近邻之一，它就成为同一种类的第二近邻。

两遍都按体系中的顺序处理原子。如果一个原子既与立方金刚石相邻，又与六方金刚石相邻，就由最先处理到它的那个原子决定。

!!! quote "请引用"
    [Maras et al. (2016)](../reference/references.md#maras2016)。

<!-- translated from ca879ea0e2da -->
