# 化学物种

`ChemicalSpecies` 根据元素半径或手动给定的键长找出体系中的分子（由化学键连接的原子组）及其化学式；并统计轨迹中每种化学式的分子数随帧的变化，例如反应产物的生成。

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import ChemicalSpecies

# 20 Å 盒子中的两个水分子和一个二氧化碳分子
water = np.array([[0, 0, 0.119], [0, 0.763, -0.477], [0, -0.763, -0.477]])
co2 = np.array([[0, 0, 0], [0, 0, 1.16], [0, 0, -1.16]])
positions = np.vstack([water + 2, water + 8, co2 + 14])
system = mp.System(
    positions, mp.Box(20.0), elements=["O", "H", "H"] * 2 + ["C", "O", "O"]
)

result = ChemicalSpecies().compute(system)
result.formulas  # ['H2O', 'H2O', 'CO2']
result.counts()  # 化学式和数目：H2O 2，CO2 1
system = system.with_columns(result)  # 列 'molecule'，从 1 开始

# 用范德华半径，即 VMD 和 OVITO 的成键方式
vdw = ChemicalSpecies("vdw").compute(system)
```

一个含三类共 64 个分子的盒子，每类分子用一种颜色：

```python
from mdapy.visualization import render

methane = np.array([[0, 0, 0], [0.629, 0.629, 0.629], [-0.629, -0.629, 0.629],
                    [-0.629, 0.629, -0.629], [0.629, -0.629, -0.629]])  # fmt: skip
kinds = [
    (water, ["O", "H", "H"]),
    (co2, ["C", "O", "O"]),
    (methane, ["C", "H", "H", "H", "H"]),
]
rng = np.random.default_rng(0)
grid = (
    np.stack(np.meshgrid(*[np.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 3) * 5.0
    + 2.5
)
positions, elements = [], []
for center in grid:  # 每个格点附近放一个随机种类、随机取向的分子
    shape, names = kinds[rng.integers(3)]
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    positions.append(shape @ turn.T + center + rng.normal(0, 0.6, 3))
    elements += names
gas = mp.System(np.vstack(positions), mp.Box(20.0), elements=elements)

found = ChemicalSpecies().compute(gas)
found.counts()  # CH4 28，CO2 19，H2O 17
kind = np.asarray(found.formulas)[found.molecule - 1]
palette = {"H2O": [0.2, 0.5, 0.9], "CO2": [0.9, 0.4, 0.2], "CH4": [0.3, 0.75, 0.4]}
render(gas, "images/species.png", color=np.array([palette[k] for k in kind]),
       representation="ball_and_stick", width=800, height=700, legend=palette)  # fmt: skip
```

![气体中找到的分子](images/species.png)

*水为蓝色，二氧化碳为橙色，甲烷为绿色：每个原子取其分子化学式的颜色。*

## 参数 { #parameters }

`ChemicalSpecies(radii="covalent", *, scale=None, tolerance=None, cutoffs=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `radii` | str or dict of str to float64 | `"covalent"` | Å | 每种元素的半径：`"covalent"` 为共价半径，`"vdw"` 为范德华半径，或按元素给出，如 `{"H": 0.4, "O": 0.7}` |
| `scale` | float64 | `"vdw"` 时 0.6，否则 1 | | 两个原子半径之和的系数 |
| `tolerance` | float64 | `"covalent"` 时 0.45，否则 0 | Å | 加到其上的长度 |
| `cutoffs` | dict of (str, str) to float64 | `None` | Å | 代替半径，按元素对 `(a, b)`（顺序任意）给出键长上限；0 表示该元素对不成键 |

当两个原子的距离小于 $s(r_i + r_j) + t$（$r$ 为各自半径，$s$ 为系数，$t$ 为容差），或小于其元素对的截断半径时成键。现成的规则有两种：

- `"covalent"`（默认）：共价半径加 0.45 Å，即 Jmol 和 OpenBabel 的规则，也是 MDAPY 在[图片](visualization/rendering.md)中绘制化学键的规则；
- `"vdw"`：范德华半径的 0.6 倍，无容差，且两个氢原子从不成键，即 VMD 的规则，以及 OVITO 的 *Create bonds* 在范德华模式下的规则。VMD 和 OVITO 有各自的半径表，因此它们的键可能与这里不同。为 `("H", "H")` 给出截断半径则氢原子之间重新可以成键，如 H<sub>2</sub> 分子。

两种规则都不计氢键和其他接触。按元素给出半径时，默认系数为 1、无容差：距离小于半径之和的原子成键。

`compute(system, *, neighbors=None, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的参数；`neighbors` 必须达到最长的键。`bond_lengths(elements)` 给出每对元素的键长上限。

`count(frames)` 计算每一帧，给出每帧中每种化学式分子数的表：一个 `frame` 列和每种化学式一列，最常见的排在前面。

## 结果 { #results }

返回 `SpeciesResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `molecule` | (N,) int64 | 每个原子所在的分子，按原子数从大到小从 1 编号，相同时按其第一个原子 |
| `formulas` | (M,) str | 每个分子的化学式 |
| `sizes` | (M,) int64 | 每个分子的原子数 |
| `counts()` | polars `DataFrame` | `formula` 和 `count`，最常见的排在前面 |

对应的列为 `molecule`，即 LAMMPS data 文件的分子 ID。化学式按 Hill 顺序：先碳，再氢，然后其他元素按字母顺序；没有碳时全部按字母顺序，因此氨写作 `H3N`，氯化钠写作 `ClNa`；异构体化学式相同。

## 错误 { #errors }

半径、元素或元素对未知，半径不为正，系数不为正，容差或截断半径为负时，构造函数抛出 `InvalidParameter`；没有 `element` 列时 `compute` 抛出 `MissingProperty`，遇到没有半径的元素（如 `"X"`）且截断半径未覆盖其元素对时抛出 `InvalidParameter`。

## 定义 { #definition }

分子是由化学键连接的原子[团簇](clusters.md)，也包括跨周期边界的连接。共价半径取自 [Cordero et al. (2008)](../reference/references.md#cordero2008)，范德华半径取自 [Alvarez (2013)](../reference/references.md#alvarez2013)，两者都在 [`mdapy.elements`](../reference/elements.md) 中。

<!-- translated from f261da2387dd -->
