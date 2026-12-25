# 键长分布

`BondLengthDistribution` 统计拓扑中化学键的长度，给出总分布以及每对元素的分布，与 OVITO 的键长分布相同。化学键来自文件（如 LAMMPS data 文件）或 [`create_bonds`](../structures/build/bonds.md)。

```python
import numpy as np
from mdapy.analysis import BondLengthDistribution
from mdapy.build import build_crystal
from mdapy.transform import create_bonds

# 金刚石晶格上的硅锗合金，原子随机扰动 0.05 Å
alloy = build_crystal("diamond", 5.53, elements="Si", repeat=(4, 4, 4))
rng = np.random.default_rng(0)
alloy = alloy.with_columns(
    element=rng.choice(["Si", "Ge"], size=len(alloy)),
    positions=alloy["positions"] + rng.normal(0, 0.05, (len(alloy), 3)),
)
bonded = create_bonds(alloy, 2.8)

lengths = BondLengthDistribution(cutoff=2.8, bins=60).compute(bonded)
lengths.length, lengths.counts  # 区间中心（Å），每个区间内的键数
lengths.bond_lengths  # 每根键的长度
lengths.pair("Si", "Ge")  # Si-Ge 键
```

总分布及其三个元素对的分布：

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(lengths.length, lengths.counts, color="black", label="all")
    for a, b in [("Si", "Si"), ("Si", "Ge"), ("Ge", "Ge")]:
        ax.plot(lengths.length, lengths.pair(a, b), label=f"{a}–{b}")
    ax.set_xlim(2.0, 2.8)
    ax.set_xlabel("Bond length (Å)")
    ax.set_ylabel("Bonds")
    ax.legend(frameon=False)
    plot.save(fig, "images/bond-lengths", formats=("png",))
```

![扰动 SiGe 合金的键长](images/bond-lengths.png)

*公共晶格上 2.39 Å 的键，因随机扰动而展宽；随机合金中 Si–Ge 键的数目是 Si–Si 键或 Ge–Ge 键的两倍。*

## 参数 { #parameters }

`BondLengthDistribution(cutoff=None, bins=100)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | `None` | Å | 区间的上限；更长的键不计入。默认为最长的键 |
| `bins` | int32 | 100 | | 0 到截断半径之间等宽区间的个数 |

`compute(system)` 接收拓扑中带有化学键的体系。每根键量到第二个原子的最近周期镜像。分项计数需要 `element` 列。

## 结果 { #results }

返回 `BondLengthResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `length` | (bins,) float64 | 区间中心（Å） |
| `edges` | (bins + 1,) float64 | 区间边界（Å） |
| `counts` | (bins,) int64 | 每个区间内的键数 |
| `density` | (bins,) float64 | 归一化的计数，对长度（Å）积分为 1 |
| `bond_lengths` | (bonds,) float64 | 每根键的长度，按拓扑中的顺序 |
| `partial` | dict of (str, str) to (bins,) int64 | 每对元素 `(a, b)` 的计数，按原子序数 `a` 不排在 `b` 之后；各项相加等于 `counts` |
| `pair(a, b)` | (bins,) int64 | 该元素对的计数，`a` 和 `b` 顺序任意 |

## 错误 { #errors }

区间少于一个或截断半径不为正时，构造函数抛出 `InvalidParameter`；体系没有化学键时 `compute` 抛出 `MissingProperty`；元素对没有计数时 `pair` 抛出 `InvalidParameter`。

## 定义 { #definition }

位于 $\mathbf r_i$ 和 $\mathbf r_j$ 的原子 $i$ 与 $j$ 之间的键长为 $l = \lvert \mathbf{r}_j - \mathbf{r}_i \rvert$，差值取最近周期镜像，计入区间 $\lfloor l / \Delta l \rfloor$，$\Delta l$ 为截断半径除以区间数。

## 另见 { #see-also }

- [键角分布](bond-angles.md)。
- OVITO [Bond length distribution](https://docs.ovito.org/reference/pipelines/modifiers/bond_length_distribution.html)。

<!-- translated from 891d6affa6b8 -->
