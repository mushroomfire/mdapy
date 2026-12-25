# 共享近邻列表

每个分析都会自行搜索它需要的近邻。如果对同一体系做几个分析，而它们需要相同的近邻，就可以省去重复的搜索：只构建一个[近邻列表](../structures/neighbor.md)，用 `neighbors=` 传给每个分析。本页说明这样做什么时候划算，什么时候不划算。

体系是含 108 000 个铜原子的晶体。原子的随机位移代表室温下的振动：

```python
import time
import numpy as np
from mdapy.build import build_crystal
from mdapy import NeighborList

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(30, 30, 30))
rng = np.random.default_rng(0)
system = crystal.with_columns(
    positions=crystal["positions"] + rng.normal(0.0, 0.1, (len(crystal), 3))
)


def timed(work):
    """The result of work() and how long it took, in ms."""
    start = time.perf_counter()
    result = work()
    return result, 1000 * (time.perf_counter() - start)
```

## 金属用一个列表 { #one-list-for-a-metal }

金属的结构分析考察约 5 Å 以内的近邻。有的用每个原子最近的 12 到 18 个近邻，有的用某一截断半径以内的全部近邻。一个截断半径为 5 Å 的列表就能满足所有这些分析。

按最近邻做的分析会把列表排序一次，使每个原子最近的原子对排在前面，然后从那里读取。带截断半径的分析只读取比自己的截断半径更近的原子对。两类分析都不复制列表，每个结果都与不用列表时相同。

```python
from mdapy.analysis import (
    BondAngleDistribution,
    CoordinationNumber,
    RadialDistributionFunction,
    SteinhardtParameters,
)
from mdapy.identify import (
    AcklandJonesAnalysis,
    CentroSymmetryParameter,
    CommonNeighborAnalysis,
    PolyhedralTemplateMatching,
)

metal = [
    CommonNeighborAnalysis(),  # 最近的 14 个
    AcklandJonesAnalysis(),  # 最近的 14 个
    PolyhedralTemplateMatching(),  # 最近的 18 个
    CentroSymmetryParameter(12),
    SteinhardtParameters((4, 6), num_neighbors=12),
    CommonNeighborAnalysis(3.086),  # 截断半径以内
    CoordinationNumber(3.086),
    BondAngleDistribution(cutoff=3.086, bins=180),
    RadialDistributionFunction(5.0, bins=200),
]
alone, before = timed(lambda: [a.compute(system) for a in metal])


def shared_metal():
    nl = NeighborList.build(system, 5.0)
    return [a.compute(system, neighbors=nl) for a in metal]


shared, after = timed(shared_metal)
for one, other in zip(alone, shared):
    for name, value in vars(one).items():
        if isinstance(value, np.ndarray):
            assert np.array_equal(value, vars(other)[name])  # 结果相同
print(f"{before:.0f} ms alone, {after:.0f} ms with one list")
```

不用列表时，每个分析边计算边搜索近邻，不存储原子对。用列表时，搜索只做一次，各分析只读取结果。列表必须包含分析所需的全部近邻。例如，如果列表中某个原子的原子对少于 18 个，用最近 18 个近邻的分析就会拒绝这个列表。

构建列表的代价与一个分析的搜索差不多，因为它要存储每一个原子对。把最近的原子对排到前面，代价约为它的三分之一。因此像这里这样做许多分析时，一个列表是划算的。只做两三个分析时，让每个分析自行搜索差不多一样快。

## Voronoi 近邻 { #voronoi-neighbors }

Voronoi 剖分的代价远高于截断半径内的搜索，因此使用 Voronoi 近邻的分析从共享列表中获益最大。这个例子由 Voronoi 胞的面计算三种 Steinhardt 参数：

```python
voronoi = [
    SteinhardtParameters((4, 6), voronoi=True),
    SteinhardtParameters((4, 6), voronoi=True, weighted=True),
    SteinhardtParameters((4, 6), voronoi=True, weighted=True, average=True),
]
_, before = timed(lambda: [a.compute(system) for a in voronoi])


def shared_voronoi():
    nl = NeighborList.build(system, voronoi=True)
    return [a.compute(system, neighbors=nl) for a in voronoi]


_, after = timed(shared_voronoi)
print(f"{before:.0f} ms alone, {after:.0f} ms with one list")
```

下表的时间是在一个有两颗 Intel Xeon Gold 6248 处理器（共 40 核）的节点上用 40 个线程测得的。每个时间都是三次运行中最短的一次，共用一个列表的时间包括构建列表和排序：

| 分析 | 原子数 | 各自单独 | 全部共用一个列表 |
|---|---:|---:|---:|
| 金属的九个分析，一个 5 Å 以内的列表 | 108 000 | 231 ms | 142 ms |
| 同上 | 2 048 000 | 3.67 s | 2.31 s |
| 同上，但不含多面体模板匹配 | 4 000 000 | 4.16 s | 2.16 s |
| 基于 Voronoi 近邻的三个分析 | 108 000 | 501 ms | 182 ms |

对 4 000 000 个原子，构建列表需要 0.47 s，把每个原子最近的 14 个近邻排到前面需要 0.15 s。之后，中心对称参数用时从 0.51 s 降到 0.08 s，径向分布函数用时从 0.34 s 降到 0.06 s。多面体模板匹配的大部分时间花在匹配模板上，列表不能缩短这部分时间。

有了近邻列表，也可以在 NumPy 中自行计算对原子对的求和，方法见[近邻列表](../structures/neighbor.md#methods)。

## 一个列表对应同一批原子 { #one-list-the-same-atoms }

一个体系只要具有构建列表时的原子位置和盒子，列表就对它有效。它可以是原体系本身、增加了列的副本，也可以是从同一文件重新读入的体系。如果原子移动了，或者盒子变了，就需要新的列表，分析会拒绝旧列表。要检查列表对某个体系是否有效，调用 `nl.fits(system)`：

```python
from mdapy.errors import InvalidParameter

nl = NeighborList.build(system, 5.0)
cna = CommonNeighborAnalysis().compute(system, neighbors=nl)
labelled = system.with_columns(cna)  # 同一批原子，多了一列
csp = CentroSymmetryParameter(12).compute(labelled, neighbors=nl)
nl.fits(labelled)  # True

shifted = system.with_columns(positions=system["positions"] + [0.1, 0.0, 0.0])
nl.fits(shifted)  # False
try:
    CommonNeighborAnalysis().compute(shifted, neighbors=nl)
except InvalidParameter as error:
    print(error)  # the neighbor list was built for other positions or another box
```

[能量最小化](../simulation/minimize.md)在各步之间保留自己的列表。这个列表的范围略超出计算器的截断半径，因此只有当某个原子移动得足够远、需要重新搜索时，才会重新搜索。

## 另见 { #see-also }

- [近邻列表](../structures/neighbor.md)和[能量最小化](../simulation/minimize.md)。
- [共近邻分析](../analysis/cna.md)、[径向分布函数](../analysis/rdf.md)和[配位数](../analysis/coordination.md)。
- [Steinhardt 参数](../analysis/steinhardt.md)。

下一篇：[用 MPI 在多个进程上运行 LAMMPS](mpi.md)。

<!-- translated from 5a2278ea6471 -->
