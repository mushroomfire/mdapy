# 化学物种

在发生反应的体系中，例如火焰或受冲击的炸药，常常要知道每一时刻有哪些分子。这个分析找出体系中的分子，即由化学键连接的原子组，以及它们的化学式。对于一条轨迹，它统计每种化学式的分子数，从中可以看到产物的生成。

在 MDAPY 中它是 `ChemicalSpecies` 类。它根据元素的半径或你给出的键长判断哪些原子成键。下面的例子有两个水分子和一个二氧化碳分子：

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

下面的例子在一个有三种共 64 个分子的盒子中找出分子，每种分子用一种颜色画出：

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

![在气体中找到的分子](images/species.png)

*由水（蓝色）、二氧化碳（橙色）和甲烷（绿色）组成的气体。原子的颜色表示它所在分子的化学式。*

## 参数 { #parameters }

`ChemicalSpecies(radii="covalent", *, scale=None, tolerance=None, cutoffs=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `radii` | str，或由 str 到 float64 的字典 | `"covalent"` | Å | 每种元素的半径：`"covalent"` 是共价半径，`"vdw"` 是范德华半径，也可以按元素给出自己的半径，例如 `{"H": 0.4, "O": 0.7}` |
| `scale` | float64 | `"vdw"` 时为 0.6，否则为 1 | | 乘在两个原子半径之和上的系数 |
| `tolerance` | float64 | `"covalent"` 时为 0.45，否则为 0 | Å | 加在乘以系数后的半径之和上的长度 |
| `cutoffs` | 由 (str, str) 到 float64 的字典 | `None` | Å | 各元素对 `(a, b)` 的键长，两个元素的顺序任意，用来代替半径；0 表示这对元素从不成键 |

两个原子的距离小于 $s(r_i + r_j) + t$ 时成键，其中 $r$ 是它们的半径，$s$ 是系数，$t$ 是容差。如果这对元素给出了截断半径，就改用截断半径。内置的规则有两种：

- **`"covalent"`** 是默认规则，使用共价半径之和加 0.45 Å。Jmol 和 OpenBabel 使用同样的规则，MDAPY 在[图片](visualization/rendering.md)中画的键也是如此。
- **`"vdw"`** 使用范德华半径之和的 0.6 倍，没有容差，并且两个氢原子之间从不成键。这是 VMD 的规则，也是 OVITO 的 *Create bonds* 在范德华模式下的规则。VMD 和 OVITO 有各自的半径表，所以它们的键可能与这里不同。要使氢原子之间能够成键，例如在 H<sub>2</sub> 分子中，请给出 `("H", "H")` 的截断半径。

两种规则都不包括氢键和其他接触。使用自己的半径时，默认的系数为 1、容差为 0，所以距离小于半径之和的原子成键。

`compute(system, *, neighbors=None, progress=None, cancel=None)` 的参数与[其他分析](index.md#parameters)相同。`neighbors` 必须达到最长的键长。体系需要有 `element` 列。

另有两个方法，用于选择成键条件和处理轨迹：

- `bond_lengths(elements)` 返回每对元素的键长。
- `count(frames)` 分析每一帧，返回一个表，给出每种化学式的分子数。表中有 `frame` 列，每种化学式各占一列，最多的排在前面。

## 结果 { #results }

`compute` 返回 `SpeciesResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `molecule` | (N,) int64 | 每个原子所在的分子；分子从 1 开始编号，由大到小排列，大小相同时按第一个原子排列 |
| `formulas` | (M,) str | 每个分子的化学式 |
| `sizes` | (M,) int64 | 每个分子的原子数 |
| `counts()` | polars `DataFrame` | 有 `formula` 和 `count` 两列的表，最多的化学式排在前面 |

写入的列是 `molecule`，也就是 LAMMPS 的 data 文件中的分子 ID。

化学式按 Hill 顺序书写：先写碳，再写氢，然后按字母顺序写其他元素。没有碳时，所有元素按字母顺序排列，所以氨是 `H3N`，氯化钠是 `ClNa`。同分异构体的化学式相同。

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- `radii` 是 `"covalent"` 和 `"vdw"` 以外的字符串；
- `radii` 或 `cutoffs` 中有未知的元素；
- 某个半径或系数不是正数；
- 容差或某个截断半径是负数。

如果体系没有 `element` 列，`compute` 会抛出 `MissingProperty`。如果某种元素没有半径，例如 `"X"`，它会抛出 `InvalidParameter`，除非已经给出这种元素参与的所有元素对的截断半径。

## 定义 { #definition }

分子是由键连接的原子组成的[团簇](clusters.md)，连接也可以跨过周期边界。共价半径取自 [Cordero et al. (2008)](../reference/references.md#cordero2008)，范德华半径取自 [Alvarez (2013)](../reference/references.md#alvarez2013)。两者都在 [`mdapy.elements`](../reference/elements.md) 中。

<!-- translated from 6c60fd368d7c -->
