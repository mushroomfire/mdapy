# 原子体系

`System` 是一个原子构型：一张每个原子一行的表、一个[模拟盒子](box.md)、能量等全局信息，对分子还有由键、键角、二面角和反常二面角组成的可选[拓扑](topology.md)。MDAPY 的每个分析、构建器、读取器和计算器都接收并返回原子体系。

```python
import numpy as np
import polars as pl
import mdapy as mp

water = mp.System(
    positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
    box=mp.Box(10.0),
    elements=["O", "H", "H"],
    info={"energy": -14.2},
)
print(water)
# System: 3 atoms (H2 O)
#   box:      10 × 10 × 10 Å, orthogonal, periodic x y z
#   columns:  positions (3), element
#   info:     energy = -14.2
water["positions"]  # 位置的 (3, 3) NumPy 数组，只读
water.table  # 逐原子表，一个 polars DataFrame
```

原子体系从不改变。`with_columns`、`filter` 和 `sort` 等方法返回一个新体系，旧体系保持原样；见[修改原子体系](changing.md)和[选择与排序原子](selecting.md)。

## 创建原子体系 { #creating-a-system }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `positions` | (N, 3) float64 | | Å | 位置。`positions` 和 `table` 二者给其一。 |
| `box` | `Box` 或晶格矢量 | 包围原子的非周期盒子 | Å | 模拟盒子；一个数或三个数给出正交的周期盒子。 |
| `table` | polars DataFrame | | | 逐原子表，含 `positions` 列，每个原子 3 个数。 |
| `elements` | str 或 N 个 str | | | 化学符号；只给一个符号时用于所有原子。 |
| `types` | int32 或 (N,) int32 | | | 原子类型，从 1 开始；只给一个值时用于所有原子。 |
| `info` | mapping | `{}` | | 全局信息，例如 `energy` (eV)、`virial` (eV)、`timestep`。 |
| `topology` | `Topology` | `None` | | 键、键角、二面角和反常二面角，见[拓扑](topology.md)。 |

可以像上面那样从位置创建，也可以从已经含有这些列的表创建：

```python
table = pl.DataFrame(
    {
        "positions": pl.Series(
            [[0.0, 0.0, 0.0], [1.8, 1.8, 0.0]], dtype=pl.Array(pl.Float64, 3)
        ),
        "element": ["Cu", "Ni"],
        "velocities": [[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
    }
)
pair = mp.System(table=table, box=mp.Box(3.6))
```

大多数原子体系用 [`mdapy.io.read`](io.md) 从文件读入，或来自[结构构建器](build/crystals.md)，它们以同样的方式返回体系。

传给原子体系的数组会被复制，因此之后再改这些数组不会改变体系。未给出的盒子包围所有原子，并且是非周期的。

## 列 { #columns }

表中每个原子一行，列数任意。具有标准名称的列有固定的类型。每当设置这些列时（创建体系时，以及通过 `with_columns` 和 `with_table`），它们都会转换为该类型，因此 MDAPY 的其余部分可以依赖这一点：

| 列 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `positions` | (3,) float64 | Å | 位置，必需 |
| `velocities` | (3,) float64 | Å/ps | 速度 |
| `forces` | (3,) float64 | eV/Å | 力 |
| `element` | element | | 化学符号 |
| `type` | int32 | | 原子类型，从 1 开始 |
| `id` | int64 | | 原子标识符 |
| `molecule` | int64 | | 分子标识符 |
| `mass` | float64 | amu | 质量 |
| `charge` | float64 | e | 电荷 |
| `image` | (3,) int32 | | 周期镜像标志 |
| `movable` | (3,) bool | | 原子是否可以沿 x、y、z 移动 |

会改变数值的转换将报错。数值较小的 `int64` 镜像标志会变为 `int32`，`1.0` 会变为类型 1，但 `1.5` 作为类型、`2**40` 作为镜像标志、`movable` 中的 `2` 都不合适，每个原子的值的个数不对也不行。标准列不得有缺失值，位置、速度、力、质量和电荷必须是有限值，质量须为正，类型至少为 1。其他列一律原样保留：数值、布尔值、文本和数值数组，例如[多面体模板匹配](../analysis/ptm.md)的 `ptm_orientation`。[术语表](../reference/glossary.md#per-atom-properties)列出了 MDAPY 自己写入的列。

`element` 列保存化学符号；其底层是原子序数，因此元素按文本比较，按原子序数排序：

```python
water.table["element"].to_list()  # ['O', 'H', 'H']
water.table["element"].to_physical().to_list()  # [8, 1, 1]
```

## 读取数据 { #reading-data }

| 名称 | 含义 |
|---|---|
| `system["name"]` | 某一列、某一分量或某个表达式的值，每个原子一个，为只读的 NumPy 数组；`system["positions"]` 是以 Å 为单位的 (N, 3) 位置，不做复制。 |
| `table` | 逐原子表，一个 polars DataFrame。 |
| `box` | [`Box`](box.md)。 |
| `info` | 全局信息，只读的映射。 |
| `topology` | [`Topology`](topology.md)，或 `None`。 |
| `len(system)` | 原子数。 |

### 按名称取值 { #values-by-name }

`system["name"]` 以 NumPy 数组给出每个原子的值。名称可以是一列、写作 `column.component` 的数组列分量，或基于各列的表达式，写法与 [`filter` 的条件](selecting.md#conditions-as-text)相同：

```python
from mdapy.build import build_crystal

alloy = build_crystal("fcc", 3.6, elements="Cu", repeat=(3, 3, 3))
alloy = alloy.with_columns(
    element=np.where(np.arange(len(alloy)) % 4 == 0, "Ni", "Cu"),
    charge=np.linspace(-1.0, 1.0, len(alloy)),
)
alloy["charge"]  # (108,) float64
alloy["positions.z"].max()  # 最大的 z
alloy["positions"]  # (108, 3)
alloy["sqrt(positions.x**2 + positions.y**2)"]  # 到 z 轴的距离
alloy["element"]  # ['Ni', 'Cu', 'Cu', ...]
```

| 名称 | 示例 | 给出 |
|---|---|---|
| 一列 | `"charge"`、`"element"`、`"positions"` | 该列的值，(N,)；数组列为 (N, k) |
| 一个分量 | `"positions.z"`、`"velocities.x"`、`"group.1"` | 单个分量，(N,) |
| 一个表达式 | `"positions.x**2 + positions.y**2"`、`"charge > 0"` | 每个原子的值，(N,) |

分量的命名与条件中相同：3 个值时为 `x`、`y`、`z`，4 个值时为 `x`、`y`、`z`、`w`，9 个值时按行为 `xx` 到 `zz`，任意个数时用从 0 开始的索引。对没有缺失值的数值，列或分量直接在原处读取，不做复制；表达式则需要计算。这些数组是只读的，因此不能通过它们改变体系。

每一列都这样读取，位置也不例外：原子体系没有与某一列对应的属性，因此每一列都用同样的方式读取和修改，即通过 `system["name"]` 和 [`with_columns`](changing.md)。原子体系只能用名称索引：原子用 [`filter`、`gather` 和 `sort`](selecting.md) 来选取，而且体系不是可以循环遍历的原子序列。

### 表 { #the-table }

其他内容都从表中读取。它是一个 polars DataFrame，polars 的所有操作都适用，例如按元素计数和求平均：

```python
alloy.table.group_by("element").agg(pl.len(), pl.col("charge").mean())
alloy.table["positions"].arr.get(2).max()  # 最大的 z，按 polars 的写法
```

这个表是体系自身那张表的副本：修改它不会改变体系。要得到修改后的体系，见[修改原子体系](changing.md)。

## 打印原子体系 { #printing-a-system }

`print(system)` 给出几行摘要：

```text
System: 108 atoms (Cu81 Ni27)
  box:      10.8 × 10.8 × 10.8 Å, orthogonal, periodic x y z
  columns:  positions (3), element, charge
  info:     energy = -3.54, timestep = 1000
  topology: 2 bonds, 1 angle
```

- 原子数和元素，数目最多的元素排在最前；
- 盒子：正交盒子给出各边长，原点不为零时给出原点；三斜盒子给出 **a**、**b**、**c** 的长度和它们之间的夹角；以及周期方向；
- 各列，数组列在括号中注明分量数；
- 全局信息（如有）：数值和短文本给出其值，数组给出其形状；
- 拓扑（如有）：每类项的数目。

## 错误 { #errors }

输入不一致时，构造函数抛出 [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter)：`positions` 和 `table` 都未给出或同时给出，位置的形状不是 (N, 3) 或含非有限值，未知的化学符号，类型小于 1，标准列中有缺失值，值不适合标准列的类型，或拓扑索引超出原子数。

<!-- translated from 8108f621ebeb -->
