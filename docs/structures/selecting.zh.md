# 选择与排序原子

如果只想处理体系中的一部分原子，或者想让全部原子换一种顺序，可以用下面的方法生成一个新体系：

| 方法 | 保留 | 顺序 |
|---|---|---|
| `filter(*conditions, **equal)` | 满足所有条件的原子 | 保持原来的顺序 |
| `gather(atoms)` | 给定索引的原子 | 按给定的顺序 |
| `sort(*by, descending=False)` | 全部原子 | 按列的值 |

`filter`、`gather` 和 `sort` 的名称和含义都与 polars 相同。还有第四个方法 `where`，它接受的条件和 `filter` 一样，但返回的不是新体系，而是这些原子的[掩码](#masks)。

```python
import numpy as np
import polars as pl
import mdapy as mp
from mdapy.build import build_crystal

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))
crystal = crystal.with_columns(
    element=np.where(np.arange(len(crystal)) % 4 == 0, "Ni", "Cu"),
    id=np.arange(len(crystal), 0, -1),
)

nickel = crystal.filter(element="Ni")
upper = crystal.filter("positions.z > 10")
core = crystal.filter("(positions.x - 10.8)**2 + (positions.y - 10.8)**2 < 25")
first_ten = crystal.gather(np.arange(10))
by_id = crystal.sort("id")
```

新体系的盒子和全局值与原来相同，原来的体系不变。键、键角等[拓扑](topology.md)项跟着各自的原子走：MDAPY 会给它们重新编号，某一项只要有一个原子没有保留下来，这一项就会去掉。

## filter { #filter }

`filter` 保留满足所有条件的原子，顺序不变。条件有四种写法：

| 条件 | 示例 |
|---|---|
| 文本：由各列组成的 Python 表达式 | `"positions.z > 10 and element == 'Cu'"` |
| 用关键字写出某一列和它必须等于的值 | `element="Ni"`、`type=2` |
| polars 表达式 | `pl.col("charge") > 0` |
| 布尔 NumPy 数组，每个原子一个值 | `system["positions"][:, 2] > 10` |

如果给出几个条件，原子必须全部满足：

```python
upper_nickel = crystal.filter("positions.z > 10", element="Ni")
same = crystal.filter("positions.z > 10 and element == 'Ni'")
assert len(upper_nickel) == len(same)
```

不给条件时，`filter` 保留所有原子。缺失值（例如从文件读入的列中的空值（null））不满足任何条件，所以有缺失值的原子不会保留。

和 NumPy 一样，与 NaN 比较的结果为假，只有 `!=` 例外。因此，`v > 2` 和 `v < 2` 都不会选中 `v` 为 NaN 的原子，而 `not v < 2` 会选中它们。在 polars 表达式中，NaN 大于任何数，所以 `pl.col("v") > 2` 会选中这些原子。

### 文本形式的条件 { #conditions-as-text }

在文本形式的条件里，名称指的是列。MDAPY 用 Python 自带的解析器读取文本，把它转换成 polars 表达式。因此它和 polars 一样快，其中的内容也不会当作 Python 代码执行。

条件之所以要写成文本，是因为 Python 无法把 `positions.z > 10` 本身传给 MDAPY：MDAPY 还没有看到它，Python 就已经先做了比较。

**列**直接写名称，例如 `charge`、`type` 或 `element`。如果名称不是合法的 Python 名称，例如含有空格或括号，或者以数字开头，就要像 pandas 那样放在反引号里（键盘上 1 左边的键）：`` `Shear Strain` > 0.1 ``。

这种情况很少见。MDAPY 自己的列都是合法的 Python 名称，来自 OVITO 的列会改成带下划线的小写名称，LAMMPS 的 `c_stress[1]` … `c_stress[6]` 这样的列会合并成一个数组列 `c_stress`。只有条件里才需要反引号，`system["Shear Strain"]` 和 `sort("Shear Strain")` 直接写原名。

数组列的**分量**写成 `column.component`，可以用分量的名称，也可以用从 0 开始的索引：

| 分量数 | 名称 | 示例 |
|---|---|---|
| 3 | `x`, `y`, `z` | `positions.z`, `velocities.x`, `forces.y`, `image.z` |
| 4 | `x`, `y`, `z`, `w` | `orientation.w` |
| 9 | `xx`, `xy`, `xz`, `yx`, `yy`, `yz`, `zx`, `zy`, `zz`，按行排列的 3 × 3 张量 | `atomic_virials.xy` |
| 任意个数 | `0`, `1`, … | `positions.2`, `group.1` |

有 6 个分量的列只有索引，没有名称，因为分量的顺序取决于数据来源。LAMMPS 写出的逐原子应力按 xx、yy、zz、xy、xz、yz 排列，而 Voigt 顺序是 xx、yy、zz、yz、xz、xy。MDAPY 自己用 9 个分量保存逐原子张量。

**值**可以是数值、`True` 和 `False`，也可以是引号里的文本，例如 `'Cu'` 或 `"Cu"`。元素用化学符号来比较。

可以用的**运算符和函数**有：

| 类别 | 写法 | 示例 |
|---|---|---|
| 比较 | `==`, `!=`, `<`, `<=`, `>`, `>=`；可像 Python 中那样连写 | `0 < positions.z < 10` |
| 逻辑 | `and`, `or`, `not` | `type == 1 or not charge > 0` |
| 成员关系 | `in`, `not in` 某个列表 | `element in ['Cu', 'Ni']` |
| 算术 | `+`, `-`, `*`, `/`, `//`, `%`, `**`（幂） | `positions.x**2 + positions.y**2 < 25` |
| 函数 | `abs`, `sqrt`, `exp`, `log`, `log10`, `sin`, `cos`, `tan`, `arcsin`, `arccos`, `arctan`, `floor`, `ceil`, `round` | `abs(velocities.z) > 2` |

也可以像 pandas 那样，用 `&`、`|` 和 `~` 表示与、或、非。它们的优先级比比较运算高，所以每个比较都要加括号：`(type == 1) | (charge > 0)`。

同样的表达式也可以用来取值。例如，`system["positions.x**2 + positions.y**2"]` 会为每个原子算出这个数（见[按名称取值](system.md#values-by-name)）。

更多例子：

```python
sphere = crystal.filter(
    "sqrt((positions.x - 10.8)**2 + (positions.y - 10.8)**2 + (positions.z - 10.8)**2) < 6"
)
slab = crystal.filter("4 <= positions.z < 8")
fast = crystal.with_columns(
    velocities=np.random.default_rng(0).normal(0, 1, (len(crystal), 3))
).filter("velocities.x**2 + velocities.y**2 + velocities.z**2 > 4")
corners = crystal.filter("floor(positions.x / 3.615) % 2 == 0", element="Cu")
```

下面画出其中四种选择，每一种都画在整个晶体的盒子里：

```python
from mdapy.visualization import render, write_png

size = {"width": 400, "height": 400}
pictures = [render(part, legend=True, **size) for part in (nickel, core, sphere, slab)]
write_png("images/selecting.png", np.hstack(pictures))
```

![选区](images/selecting.png)

*从左到右：镍原子，即晶体中每四个原子里的一个；沿 z 方向、半径 5 Å 的圆柱 `core`；半径 6 Å 的球 `sphere`；z = 4 到 8 Å 之间的平板 `slab`。*

### 掩码和 polars 表达式 { #masks-and-polars-expressions }

如果一个条件要同时用到多个原子，例如到所有原子中心的距离，可以用 NumPy 算出布尔掩码：

```python
center = crystal["positions"].mean(axis=0)
distance = np.linalg.norm(crystal["positions"] - center, axis=1)
middle = crystal.filter(distance < 5.0)
```

polars 表达式可以使用 polars 的全部功能，例如用 `arr.get` 取出矢量的一个分量：

```python
upper = crystal.filter(pl.col("positions").arr.get(2) > 10)
```

## 掩码 { #masks }

`where` 接受的条件和 `filter` 相同。它返回一个布尔掩码，标出满足条件的原子，但不生成新体系。分析、`render` 和 `reduce` 的 `atoms` 参数都可以用这样的掩码，掩码之间可以用 `&`、`|` 和 `~` 组合：

```python
nickel_mask = crystal.where(element="Ni")  # (N,) bool
upper_mask = crystal.where("positions.z > 10")
both = nickel_mask & upper_mask
others = ~both
assert (crystal.filter(both)["positions"] == crystal["positions"][both]).all()
```

`where()` 不带条件时，所有原子都为真。

## gather { #gather }

`gather` 按给定的顺序返回给定索引的原子。索引是原子在表中的行号，从 0 开始，负数从末尾往前数。它和 `id` 列无关。每个原子只能出现一次。

```python
last = crystal.gather([-1])
order = np.random.default_rng(1).permutation(len(crystal))
shuffled = crystal.gather(order)
back = shuffled.gather(np.argsort(order))  # 恢复原来的顺序
assert back.table.equals(crystal.table)
```

`gather` 不接受布尔掩码，掩码要交给 `filter`。

## sort { #sort }

`sort` 按一列或几列的值给全部原子排序：

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `*by` | 列名、`column.component` 或 polars 表达式 | | 排序依据。第一个依据相等的原子按第二个排序，依此类推 |
| `descending` | bool，或每个依据一个 bool | `False` | 是否从大到小排序 |

```python
by_id = crystal.sort("id")
by_height = crystal.sort("positions.z")
layers = crystal.sort("positions.z", "positions.x", descending=[True, False])
by_element = crystal.sort("element")  # 按原子序数：先是 Ni (28)，然后是 Cu (29)
```

所有依据都相等的原子保持原来的顺序，所以再排一次，结果也一样。元素按原子序数排序，不按字母顺序。NaN 视为大于任何数，所以排在最后；使用 `descending=True` 时排在最前。

## 选择或重排之后 { #after-selecting-or-reordering }

分析得到的逐原子结果，每个原子一个值，顺序就是计算时那个体系的原子顺序。[近邻列表](neighbor.md)也按同样的顺序排列。选出一部分原子或者改变顺序之后，这两者就都对不上了。

所以要在选择或重排之前，先用 `with_columns` 把结果加到体系里，这样每个值就会一直跟着自己的原子：

```python
from mdapy.identify import CommonNeighborAnalysis

structure = CommonNeighborAnalysis().compute(crystal)
labelled = crystal.with_columns(structure).sort("id")
labelled.table["cna_structure"]  # 按新的顺序
```

近邻列表只适用于构建它时的那些原子。如果 `filter`、`gather` 或 `sort` 改变了原子或它们的顺序，`nl.fits(new)` 就是假，把这个列表传给分析会抛出 `InvalidParameter`。这时要为新体系重新构建列表，或者干脆不传，让分析自己去找近邻。

```python
nl = mp.NeighborList.build(crystal, 3.0)
nl.fits(crystal)  # True
nl.fits(crystal.sort("id"))  # False：原子顺序不同
```

## 错误 { #errors }

这些方法会抛出 [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter)，错误信息会说明哪里不对：

| 原因 | 信息 |
|---|---|
| 未知的列 | `no column 'charge'; the columns are positions, element, id` |
| 不认识的化学符号 | `unknown chemical symbol 'Cuu' (symbols are written as 'Cu')` |
| 数组列未指定分量 | `positions has 3 components; write one of positions.0, positions.1, positions.2, positions.x, positions.y, positions.z` |
| 未知的分量 | `stress has no component 'xx'; write one of stress.0, …` |
| 不是 Python 表达式的文本 | `cannot read the condition 'type >': invalid syntax` |
| 条件不支持的写法 | `Subscript is not supported in the condition 'positions[0] > 0'` |
| 条件的结果不是真或假 | `'type + 1' does not give true or false for each atom` |
| 长度或类型错误的掩码 | `a mask must hold 864 booleans, got int64 of shape (864,)` |
| 索引超出范围、重复或不是整数 | `atom index out of range for 864 atoms`, `atom indices must not repeat` |
| `sort` 没有给出排序依据 | `give a column to sort by` |

<!-- translated from c4ffeb31a3a4 -->
