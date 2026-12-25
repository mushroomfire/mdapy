# Warren–Cowley 参数

`WarrenCowley` 度量合金的化学短程有序：每种元素的近邻中另一种元素是比合金整体更富还是更贫，可按最近邻或按壳层逐层统计。

```python
import numpy as np
from mdapy.analysis import WarrenCowley
from mdapy.build import build_crystal

# 由 4 x 4 x 4 个立方晶胞构成的 CsCl 型有序 CuZn 晶体
system = build_crystal("cscl", 2.95, elements=["Cu", "Zn"], repeat=(4, 4, 4))

order = WarrenCowley(num_neighbors=8).compute(system)
order["Cu", "Zn"]  # -1：Cu 的每个近邻都是 Zn
order.alpha  # 行和列按原子序数排列

# 壳层：先是 8 个最近邻，再是其后 6 个；或按截断半径划分
shells = WarrenCowley(num_neighbors=(8, 6)).compute(system)
shells["Cu", "Zn"]  # [-1, 1]：Cu 周围先是 Zn，然后是 Cu
shells["Cu", "Zn", 1]  # 1.0，仅第二壳层
shells.alpha.shape  # (2, 2, 2)：壳层、行、列
same = WarrenCowley(cutoff=(2.7, 3.3)).compute(system)
```

有序晶体与元素被打乱的同一批原子，在 bcc 晶格的前四个壳层上对比：

```python
from mdapy.visualization import plot, render

render(
    system, "images/warren-cowley-b2.png", radius=0.8, view=[1, 0.5, 0.35], legend=True
)

rng = np.random.default_rng(1)
shuffled = system.with_columns(element=rng.permutation(system["element"]))
shells = (8, 6, 12, 24)
ordered = WarrenCowley(num_neighbors=shells).compute(system)
random = WarrenCowley(num_neighbors=shells).compute(shuffled)

with plot.style():
    fig, ax = plot.figure("single")
    k = np.arange(1, 5)
    ax.plot(k, ordered["Cu", "Zn"], "o-", label="CsCl order")
    ax.plot(k, random["Cu", "Zn"], "s-", label="shuffled")
    ax.axhline(0, color="0.5", linewidth=0.8)
    ax.set_xticks(k)
    ax.set_xlabel("Shell")
    ax.set_ylabel("Warren–Cowley α of Zn around Cu")
    ax.legend()
    plot.save(fig, "images/warren-cowley", formats=("png",))
```

![CsCl 型有序的 CuZn](images/warren-cowley-b2.png){ width="49%" }
![按壳层的 Warren–Cowley 参数](images/warren-cowley.png){ width="49%" }

*左：CsCl 型有序的 CuZn，Cu 为橙色，Zn 为灰紫色。右：Cu 周围 Zn 按壳层的有序度，只含 Zn 的壳层为 −1，只含 Cu 的壳层为 1；元素打乱后保持在 0 附近。*

单个壳层的参数，所有元素对一次给出，以带数值的矩阵表示：

```python
from mdapy.build import random_alloy

ordered = build_crystal("l1_2", 3.75, elements=["Cu", "Au"], repeat=(6, 6, 6))
sites = build_crystal("fcc", 3.6, repeat=(12, 12, 12))
alloy = random_alloy(sites, {"Co": 1, "Cr": 1, "Fe": 1, "Ni": 1}, seed=1)

with plot.style():
    fig, (left, right) = plot.figure("double", 62, ncols=2)
    plot.warren_cowley(WarrenCowley(num_neighbors=12).compute(ordered), ax=left)
    plot.warren_cowley(WarrenCowley(num_neighbors=12).compute(alloy), ax=right)
    plot.save(fig, "images/warren-cowley-matrix", formats=("png",))
```

![矩阵形式的 Warren–Cowley 参数](images/warren-cowley-matrix.png)

*左：L1<sub>2</sub> 有序的 Cu<sub>3</sub>Au，其中 Au 周围只有 Cu，因此 Au–Au 参数为 1。右：无序 CoCrFeNi，每个元素对都接近 0。对于多个壳层的参数，用 `shell` 选择要画的壳层；见[绘图](visualization/plots.md)。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 or sequence of float64 | `None` | Å | 距离小于它的是近邻；递增的截断半径构成壳层，每层从前一个截断半径到它自己的截断半径 |
| `num_neighbors` | int32 or sequence of int32 | `None` | | 代替 `cutoff`，最近邻个数；序列表示依次由这么多个最近邻构成的壳层，如 fcc 中的 (12, 6, 24) |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的参数；体系需要 `element` 列。给定的近邻列表必须达到截断半径，或包含每个原子的 `num_neighbors` 个最近邻。

## 结果 { #results }

返回 `WarrenCowleyResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `elements` | tuple of str | 元素，按原子序数排列 |
| `alpha` | (n, n) float64 | $\alpha_{ab}$，第 $a$ 行第 $b$ 列；某元素的原子没有近邻时为 NaN；有壳层时为 (shells, n, n) |
| `result[a, b]` | float64 | 一个参数；有壳层时为各壳层组成的数组 |
| `result[a, b, shell]` | float64 | 一个壳层的参数 |

## 错误 { #errors }

`cutoff` 和 `num_neighbors` 没有恰好给出一个、其值不为正、截断半径不递增或近邻数不是整数时，构造函数抛出 `InvalidParameter`；近邻列表不适用时 `compute` 抛出该异常，没有 `element` 列时抛出 `MissingProperty`；元素不在体系中时 `result[a, b]` 抛出 `InvalidParameter`，对单个壳层的参数调用 `result[a, b, shell]` 也抛出该异常。

## 定义 { #definition }

$$
\alpha_{ab} = 1 - \frac{p(b \mid a)}{x_b},
$$

其中 $p(b \mid a)$ 是元素 $a$ 所有原子的近邻中元素 $b$ 原子所占比例，$x_b$ 是 $b$ 在体系中的比例；对某个壳层，近邻即该壳层的近邻。无序合金中它为 0，相互吸引的元素对为负，相互排斥的元素对为正；在取 8 个近邻的 CsCl 结构中，异类元素间 $\alpha_{ab} = -1$，同类元素间为 1。

!!! quote "请引用"
    [Cowley (1950)](../reference/references.md#cowley1950)。

<!-- translated from 23fcbeac73f4 -->
