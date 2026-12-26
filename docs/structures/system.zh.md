# 原子体系

一个 `System` 就是一个原子构型。它包括一张每个原子一行的表、一个[模拟盒子](box.md)，以及能量等全局值。对于分子，还可以带上由键、键角、二面角和反常二面角组成的[拓扑](topology.md)。MDAPY 的分析、结构构建、文件读取和计算器，用的都是原子体系。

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

原子体系本身不会改变。`with_columns`、`filter`、`sort` 等方法都返回一个新体系，原来的保持不变，详见[修改原子体系](changing.md)和[选择与排序原子](selecting.md)。

## 创建原子体系 { #creating-a-system }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `positions` | (N, 3) float64 | | Å | 原子位置。`positions` 和 `table` 只能给一个。 |
| `box` | `Box` 或晶格矢量 | 包围原子的非周期盒子 | Å | 模拟盒子。只写一个数或三个数时，得到正交的周期盒子。 |
| `table` | polars DataFrame | | | 每个原子一行的表，要有 `positions` 列，每个原子 3 个数。 |
| `elements` | str 或 N 个 str | | | 化学符号。只写一个时，所有原子都用它。 |
| `types` | int32 或 (N,) int32 | | | 原子类型，从 1 开始。只写一个值时，所有原子都用它。 |
| `info` | mapping | `{}` | | 全局值，例如 `energy` (eV)、`virial` (eV)、`timestep`。 |
| `topology` | `Topology` | `None` | | 键、键角、二面角和反常二面角（[拓扑](topology.md)）。 |

可以像上面那样给出原子位置，也可以给出一张已经有这些列的表：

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

不过更常见的做法，是用 [`mdapy.io.read`](io.md) 从文件读入，或者用[结构构建函数](build/crystals.md)来搭建。

MDAPY 会复制传入的数组，之后再改这些数组，不会影响体系。如果不给盒子，体系会得到一个包住所有原子的非周期盒子，最外侧的原子到盒子的面有 1 Å 的距离。

## 列 { #columns }

表里每个原子一行，列数不限。下面这些列有标准名称，类型是固定的。不管是创建体系，还是用 `with_columns` 或 `with_table` 设置这些列，MDAPY 都会把它们转换成表中的类型：

| 列 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `positions` | (3,) float64 | Å | 位置，必须有 |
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

如果转换会改变数值，就会报错。例如，数值不大的 `int64` 镜像标志可以转成 `int32`，类型 `1.0` 可以转成 1；而类型写成 `1.5`，镜像标志写成 `2**40`，或者 `movable` 里出现 `2`，都会被拒绝，每个原子的数值个数不对也一样。此外，标准列还要满足这些条件：

- 不能有缺失值；
- 位置、速度、力、质量和电荷必须是有限值；
- 质量必须为正；
- 类型至少为 1。

其他列按你给的原样保存，可以是数值、布尔值、文本，也可以是数值数组，例如[多面体模板匹配](../analysis/ptm.md)的 `ptm_orientation`。MDAPY 自己会写入哪些列，见[术语表](../reference/glossary.md#per-atom-properties)。

`element` 列显示的是化学符号，实际存的是原子序数。所以比较元素时用文本，排序时则按原子序数：

```python
water.table["element"].to_list()  # ['O', 'H', 'H']
water.table["element"].to_physical().to_list()  # [8, 1, 1]
```

## 读取数据 { #reading-data }

| 名称 | 含义 |
|---|---|
| `system["name"]` | 一列、一个分量或一个表达式的值，每个原子一个，是只读的 NumPy 数组。`system["positions"]` 返回 (N, 3) 的位置，单位 Å，不复制数据。 |
| `table` | 每个原子一行的表，是 polars DataFrame。 |
| `box` | [`Box`](box.md)。 |
| `info` | 全局值，只读的映射。 |
| `topology` | [`Topology`](topology.md)，或 `None`。 |
| `len(system)` | 原子数。 |

### 按名称取值 { #values-by-name }

`system["name"]` 返回一个 NumPy 数组，每个原子一个值。名称可以是一列，可以是数组列的一个分量（写成 `column.component`），也可以是由各列组成的表达式，写法和 [`filter` 的条件](selecting.md#conditions-as-text)一样：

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

| 名称 | 示例 | 返回 |
|---|---|---|
| 一列 | `"charge"`、`"element"`、`"positions"` | 该列的值，(N,)；数组列为 (N, k) |
| 一个分量 | `"positions.z"`、`"velocities.x"`、`"group.1"` | 单个分量，(N,) |
| 一个表达式 | `"positions.x**2 + positions.y**2"`、`"charge > 0"` | 每个原子的值，(N,) |

分量的名称也和条件里一样。每个原子有 3 个值时是 `x`、`y`、`z`，有 4 个值时是 `x`、`y`、`z`、`w`，有 9 个值时按行依次是 `xx` 到 `zz`。不管有几个值，都可以用从 0 开始的索引。

读取没有缺失值的数值列或它的分量时，不复制数据；表达式则要先计算。返回的数组是只读的，不能通过它们修改体系。

包括位置在内，所有列都用这种方式读取，用 [`with_columns`](changing.md) 修改，没有 `system.positions` 这样的属性。`system["name"]` 里的名称指的总是列，不是原子。要挑选原子，用 [`filter`、`gather` 或 `sort`](selecting.md)；原子体系也不能像原子列表那样循环遍历。

### 表 { #the-table }

其他需要都可以通过这张表来完成。它是 polars DataFrame，polars 的所有操作都能用，例如按元素计数、求平均：

```python
alloy.table.group_by("element").agg(pl.len(), pl.col("charge").mean())
alloy.table["positions"].arr.get(2).max()  # 最大的 z，按 polars 的写法
```

`system.table` 是一份副本，改动它不会影响体系。要得到修改后的体系，见[修改原子体系](changing.md)。

## 打印原子体系 { #printing-a-system }

`print(system)` 用几行文字概括一个体系：

```text
System: 108 atoms (Cu81 Ni27)
  box:      10.8 × 10.8 × 10.8 Å, orthogonal, periodic x y z
  columns:  positions (3), element, charge
  info:     energy = -3.54, timestep = 1000
  topology: 2 bonds, 1 angle
```

其中包括：

- 原子数和各种元素，数目最多的排在最前；
- 盒子和它的周期方向。正交盒子显示三条边长，原点不为零时也显示原点；三斜盒子显示 **a**、**b**、**c** 的长度和它们之间的夹角；
- 各列的名称，数组列在括号里注明有几个分量；
- 全局值（如果有）：数值和短文本直接显示，数组只显示形状；
- 拓扑（如果有）：每一类各有多少项。

## 错误 { #errors }

遇到下面几种情况，构造函数会抛出 [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter)：

- `positions` 和 `table` 都没有给，或者都给了；
- 给了 `elements` 或 `types`，而表里已经有这一列；
- 位置的形状不是 (N, 3)，或者有的数值不是有限数；
- 某一列的数值个数不对；
- 化学符号不认识，或者类型小于 1；
- 标准列里有缺失值，或者有不符合其类型的值；
- 拓扑里的原子索引超出了原子数。

<!-- translated from b131627ef4e2 -->
