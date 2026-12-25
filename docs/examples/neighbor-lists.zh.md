# 共享近邻列表

每个分析都会自行找出它需要的近邻。当同一体系的多个分析需要相同的近邻时，只构建一次[近邻列表](../structures/neighbor.md)并用 `neighbors=` 传给每个分析，就能省去重复搜索。本页说明什么时候这样做划算，什么时候不划算。

体系是含 108 000 个铜原子的晶体，原子做随机位移，幅度相当于室温下的情形：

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

金属结构的各种分析考察的是约 5 Å 以内的近邻：每个原子最近的 12 到 18 个近邻，或某一截断半径以内的近邻。一个 5 Å 以内的列表就能满足全部分析。按最近邻做的分析会先把每个原子最近的原子对排到列表前面（只排一次），再从那里读取；按截断半径做的分析读取比其截断半径近的原子对。两类分析都不复制列表，每个结果与单独做该分析时相同。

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

不用列表时，每个分析边计算边寻找所需近邻，不存储原子对；用列表时，搜索只做一次，各分析只需读取。列表必须包含每个分析所需的近邻：如果某个原子在列表中的原子对不足，按最近 18 个近邻做的分析会拒绝该列表。

构建列表的代价大约相当于一个分析的搜索，因为它要存储每一个原子对；把最近邻排到前面的代价是它的三分之一。像这里这样，一个列表供许多分析使用是划算的；如果只有两三个分析，边计算边找近邻差不多一样快。

## Voronoi 近邻 { #voronoi-neighbors }

Voronoi 剖分的代价远高于截断半径内的搜索，因此基于 Voronoi 近邻的分析从共享列表中获益最大。这里对晶胞各个面计算三种 Steinhardt 参数：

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

在两颗 Intel Xeon Gold 6248（共 40 核）的节点上用 40 线程运行，计时包含每个列表的构建和排序，取三次中最好的一次：

| 分析 | 原子数 | 各自单独 | 全部共用一个列表 |
|---|---:|---:|---:|
| 金属的九个分析，一个 5 Å 以内的列表 | 108 000 | 231 ms | 142 ms |
| 同上 | 2 048 000 | 3.67 s | 2.31 s |
| 同上，但不含多面体模板匹配 | 4 000 000 | 4.16 s | 2.16 s |
| 基于 Voronoi 近邻的三个分析 | 108 000 | 501 ms | 182 ms |

4 000 000 个原子时，构建列表需 0.47 s，把每个原子最近的 14 个近邻排到前面需 0.15 s；之后中心对称参数只需 0.08 s，单独计算需 0.51 s；径向分布函数只需 0.06 s，单独计算需 0.34 s。多面体模板匹配的大部分时间花在匹配模板上，列表缩短不了这部分。

带截断半径的列表也是用 NumPy 自行对原子对求和的途径，见[近邻列表](../structures/neighbor.md#methods)。

## 一个列表对应同一批原子 { #one-list-the-same-atoms }

一个列表可用于任何具有其构建时所用位置和盒子的体系：该体系本身、增加了数据列的体系，或从同一文件重新读入的体系。原子移动了或盒子变了就需要新的列表；分析会拒绝旧列表。`nl.fits(system)` 可判断是否适用。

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
    print(error)  # 近邻列表是针对其他位置或其他盒子构建的
```

[能量最小化](../simulation/minimize.md)在各步之间保留自己的列表，在计算器的截断半径之外留有余量，只有当某个原子移动得足够远、需要重新搜索时才重新搜索。

## 另见 { #see-also }

- [近邻列表](../structures/neighbor.md)和[能量最小化](../simulation/minimize.md)。
- [共近邻分析](../analysis/cna.md)、[径向分布函数](../analysis/rdf.md)和[配位数](../analysis/coordination.md)。
- [Steinhardt 参数](../analysis/steinhardt.md)。

下一篇：[用 MPI 在多个进程上运行 LAMMPS](mpi.md)。

<!-- translated from e815d931facc -->
