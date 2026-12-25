# Warren–Cowley 参数

Warren–Cowley 参数衡量合金的化学短程有序。它们说明，在一种元素的近邻中，另一种元素比在整个合金中更多还是更少。在随机合金中，参数为 0；两种元素喜欢彼此相邻时为负，互相避开时为正。

在 MDAPY 中它是 `WarrenCowley` 类。它对最近邻计算这些参数，也可以对每个近邻壳层分别计算：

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

下一个例子在 bcc 晶格的前四个壳层上，把有序的晶体与打乱元素之后的同一批原子作比较：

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
![各壳层的 Warren–Cowley 参数](images/warren-cowley.png){ width="49%" }

*左：CsCl 型有序的 CuZn，Cu 为橙色，Zn 为灰紫色。右：各壳层中 Cu 周围 Zn 的参数。在有序的晶体中，只含 Zn 的壳层为 −1，只含 Cu 的壳层为 1。元素打乱之后，它保持在 0 附近，这里偏离不超过约 0.1。*

`plot.warren_cowley` 把一个壳层中所有元素对的参数画成矩阵，并标出数值：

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

*左：L1<sub>2</sub> 有序的 Cu<sub>3</sub>Au。Au 的最近邻都是 Cu，所以 Au–Au 的参数为 1。右：随机的 CoCrFeNi 合金，所有元素对的参数都接近 0。*

如果结果中有几个壳层，用 `shell` 选择要画哪一个，见[绘图](visualization/plots.md)。

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 或 float64 序列 | `None` | Å | 距离小于它的原子是近邻；给出一系列递增的截断半径时，每两个相邻的截断半径之间是一个壳层，第一个壳层从 0 开始 |
| `num_neighbors` | int32 或 int32 序列 | `None` | | 代替 `cutoff`，取多少个最近邻；给出序列时，是每个壳层的近邻数，例如 fcc 中的 (12, 6, 24) |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 的参数是[所有分析共有的](index.md#parameters)。体系需要 `element` 列。如果传入近邻列表，它的截断半径不能小于最大的 `cutoff`，或者它必须包含每个原子在所有壳层中的最近邻。

## 结果 { #results }

`compute` 返回 `WarrenCowleyResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `elements` | str 元组 | 各种元素，按原子序数排列 |
| `alpha` | (n, n) float64 | 第 $a$ 行第 $b$ 列是 $\alpha_{ab}$，$n$ 是元素数；如果某种元素的原子没有近邻，它那一行为 NaN；要求按壳层计算时为 (shells, n, n) |
| `result[a, b]` | float64 | 一对元素的参数；要求按壳层计算时，是各壳层的值组成的数组 |
| `result[a, b, shell]` | float64 | 按壳层计算时，一个壳层的参数，壳层从 0 开始编号 |

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- `cutoff` 和 `num_neighbors` 都没有给出，或者两个都给出了；
- 某个截断半径不为正，或者各截断半径不是递增的；
- 某个近邻数不是整数，或者小于 1。

如果近邻列表不合适，`compute` 会抛出 `InvalidParameter`。如果体系没有 `element` 列，则抛出 `MissingProperty`。如果体系中没有其中某种元素，`result[a, b]` 会抛出 `InvalidParameter`。如果结果没有壳层，`result[a, b, shell]` 会抛出该异常。

## 定义 { #definition }

元素 $a$ 和 $b$ 的参数为

$$
\alpha_{ab} = 1 - \frac{p(b \mid a)}{x_b},
$$

这里 $p(b \mid a)$ 是元素 $a$ 的所有原子的近邻中，元素 $b$ 的原子所占的比例，$x_b$ 是 $b$ 在体系中的比例。对于一个壳层，只计入这个壳层中的近邻。

在取 8 个近邻的 CsCl 结构中，异种元素之间 $\alpha_{ab}$ 为 −1，同种元素之间为 1。

!!! quote "请引用"
    [Cowley (1950)](../reference/references.md#cowley1950)。

## 另见 { #see-also }

- [亚晶格有序](sublattice-order.md)衡量 bcc 合金的长程有序。

<!-- translated from 7df2643c46b7 -->
