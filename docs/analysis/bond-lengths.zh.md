# 键长分布

键长分布表示体系中的键有多长，以及键长相差多大。它使用体系的[拓扑](../structures/topology.md)中的键。这些键来自文件，例如 LAMMPS 的 data 文件，或者来自 [`create_bonds`](../structures/build/bonds.md)。如果要统计所有原子之间的距离，不论是否成键，请使用[径向分布函数](rdf.md)。

在 MDAPY 中它是 `BondLengthDistribution` 类。它给出所有键的键长分布，也分别给出每对元素的分布：

```python
import numpy as np
from mdapy.analysis import BondLengthDistribution
from mdapy.build import build_crystal
from mdapy.transform import create_bonds

# 金刚石晶格上的硅锗合金，原子随机偏移 0.05 Å
alloy = build_crystal("diamond", 5.53, elements="Si", repeat=(4, 4, 4))
rng = np.random.default_rng(0)
alloy = alloy.with_columns(
    element=rng.choice(["Si", "Ge"], size=len(alloy)),
    positions=alloy["positions"] + rng.normal(0, 0.05, (len(alloy), 3)),
)
bonded = create_bonds(alloy, 2.8)

lengths = BondLengthDistribution(cutoff=2.8, bins=60).compute(bonded)
lengths.length, lengths.counts  # 区间中心（Å），每个区间内的键数
lengths.bond_lengths  # 每个键的长度
lengths.pair("Si", "Ge")  # Si-Ge 键
```

下面画出总的分布和三对元素各自的分布：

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

*随机 SiGe 合金中的键长，原子偏移约 0.05 Å。所有原子都在同一个晶格上，所以每对元素的键长都分布在 2.39 Å 附近。Si–Ge 键的数量约为 Si–Si 键或 Ge–Ge 键的两倍，因为两种元素是随机混合的。*

## 参数 { #parameters }

`BondLengthDistribution(cutoff=None, bins=100)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | `None` | Å | 区间的上端；比它长的键不计入；默认是最长的键的长度 |
| `bins` | int32 | 100 | | 从 0 到截断长度等分成多少个区间 |

`compute(system)` 接受拓扑中有键的体系。每对元素的计数需要 `element` 列。

## 结果 { #results }

`compute` 返回 `BondLengthResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `length` | (bins,) float64 | 各区间的中心（Å） |
| `edges` | (bins + 1,) float64 | 各区间的边界（Å） |
| `counts` | (bins,) int64 | 每个区间中有多少个键 |
| `density` | (bins,) float64 | 归一化后的计数，对长度（以 Å 为单位）的积分为 1 |
| `bond_lengths` | (bonds,) float64 | 每个键的长度，按拓扑中的顺序排列 |
| `partial` | dict，从 (str, str) 到 (bins,) int64 | 每对元素 `(a, b)` 的计数，`a` 的原子序数不大于 `b` 的；它们相加等于 `counts`；没有 `element` 列时为空 |
| `pair(a, b)` | (bins,) int64 | 这对元素的计数，`a` 和 `b` 的顺序任意 |

## 错误 { #errors }

如果 `bins` 小于 1，或者 `cutoff` 不为正，构造函数会抛出 `InvalidParameter`。如果体系没有键，`compute` 会抛出 `MissingProperty`。如果结果中没有这两种元素的计数，`pair` 会抛出 `InvalidParameter`。

## 定义 { #definition }

原子 $i$ 和 $j$ 位于 $\mathbf r_i$ 和 $\mathbf r_j$，它们之间的键长是 $l = \lvert \mathbf{r}_j - \mathbf{r}_i \rvert$，其中第二个原子取最近的周期镜像。

长度 $l$ 计入区间 $\lfloor l / \Delta l \rfloor$，其中 $\Delta l$ 是截断长度除以区间数。长度恰好等于截断长度的键计入最后一个区间。

## 另见 { #see-also }

- [键角分布](bond-angles.md)统计键之间的角度。
- OVITO 中同样的分析是 [Bond length distribution](https://docs.ovito.org/reference/pipelines/modifiers/bond_length_distribution.html)。

<!-- translated from 69442e82e56b -->
