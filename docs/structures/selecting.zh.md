# 选择与排序原子

有三个方法，可以用一个体系的部分原子，或全部原子的另一种排列顺序，构成一个新体系：

| 方法 | 保留 | 顺序 |
|---|---|---|
| `filter(*conditions, **equal)` | 满足每个条件的原子 | 保持原顺序 |
| `gather(atoms)` | 给定索引的原子 | 按给定顺序 |
| `sort(*by, descending=False)` | 全部原子 | 按列的值 |

这些名称及其含义与 polars 一致：`filter` 按条件保留行，`gather` 按索引取行，`sort` 对行排序。`where` 以[掩码](#masks)给出满足 `filter` 条件的原子。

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

每个方法都返回一个盒子和全局信息相同的新体系；原来的体系不变。键、键角和其他[拓扑](topology.md)项跟随各自的原子：它们被重新编号，若某一项的某个原子被去掉，该项也随之去除。

## filter { #filter }

`filter` 保留满足所给每个条件的原子，顺序不变。条件是下列之一：

| 条件 | 示例 |
|---|---|
| 写成基于各列的 Python 表达式的条件 | `"positions.z > 10 and element == 'Cu'"` |
| 以关键字给出某列及其必须等于的值 | `element="Ni"`、`type=2` |
| polars 表达式 | `pl.col("charge") > 0` |
| 每个原子一个值的布尔 NumPy 数组 | `system["positions"][:, 2] > 10` |

多个条件必须全部满足：

```python
upper_nickel = crystal.filter("positions.z > 10", element="Ni")
same = crystal.filter("positions.z > 10 and element == 'Ni'")
assert len(upper_nickel) == len(same)
```

不给条件时，`filter` 保留所有原子。值缺失的原子（例如从文件读入的某列中的空值）不满足条件。与 NumPy 一样，除 `!=` 外，与 NaN 的比较都为假：`v > 2` 和 `v < 2` 都不选 `v` 为 NaN 的原子，而 `not v < 2` 会选中它们。在 polars 表达式中，NaN 大于任何数，因此 `pl.col("v") > 2` 会选中它们。

### 文本形式的条件 { #conditions-as-text }

写成文本的条件是一个 Python 表达式，其中的名字是列。它由 Python 自身的解析器读取并转成 polars 表达式，因此和 polars 一样快，而且其中没有任何内容作为 Python 代码执行。

之所以需要文本，是因为 `positions.z > 10` 这样的条件无法直接在 Python 中写出：在 MDAPY 看到它之前，Python 就会先计算 `"z" > 10`。

**列**按名称书写，如 `charge`、`type`、`element`。不是合法 Python 名字的名称（例如含空格、含括号或以数字开头）要放在反引号中（键盘上 1 左边的键），与 pandas 相同：`` `Shear Strain` > 0.1 ``。很少需要这样做：MDAPY 的列都是 Python 名字，来自 OVITO 的列变为带下划线的小写名字，LAMMPS 的 `c_stress[1]` … `c_stress[6]` 这样的列变为一个数组列 `c_stress`。在表达式之外不需要反引号：`system["Shear Strain"]` 直接按原名读取该列。

数组列的**分量**写作 `column.component`，用名称或从 0 开始的索引：

| 分量数 | 名称 | 示例 |
|---|---|---|
| 3 | `x`, `y`, `z` | `positions.z`, `velocities.x`, `forces.y`, `image.z` |
| 4 | `x`, `y`, `z`, `w` | `orientation.w` |
| 9 | `xx`, `xy`, `xz`, `yx`, `yy`, `yz`, `zx`, `zy`, `zz`，按行排列的 3 × 3 张量 | `atomic_virials.xy` |
| 任意个数 | `0`, `1`, … | `positions.2`, `group.1` |

6 个分量的列没有分量名称，只有索引：分量顺序取决于数据来源（LAMMPS 按 xx、yy、zz、xy、xz、yz 写出逐原子应力；Voigt 顺序是 xx、yy、zz、yz、xz、xy）。MDAPY 自身以 9 个分量保存逐原子张量。

**值**：数值、`True` 和 `False`，以及引号中的文本 `'Cu'` 或 `"Cu"`。元素按其符号比较。

**运算符和函数**：

| 类别 | 写法 | 示例 |
|---|---|---|
| 比较 | `==`, `!=`, `<`, `<=`, `>`, `>=`；可像 Python 中那样连写 | `0 < positions.z < 10` |
| 逻辑 | `and`, `or`, `not` | `type == 1 or not charge > 0` |
| 成员关系 | `in`, `not in` 某个列表 | `element in ['Cu', 'Ni']` |
| 算术 | `+`, `-`, `*`, `/`, `//`, `%`, `**`（幂） | `positions.x**2 + positions.y**2 < 25` |
| 函数 | `abs`, `sqrt`, `exp`, `log`, `log10`, `sin`, `cos`, `tan`, `arcsin`, `arccos`, `arctan`, `floor`, `ceil`, `round` | `abs(velocities.z) > 2` |

`&`、`|` 和 `~` 也表示与、或、非，和 pandas 中一样，但它们的结合优先级高于比较运算，因此每个比较都需要加括号：`(type == 1) | (charge > 0)`。

同样的表达式也能用来取值：`system["positions.x**2 + positions.y**2"]` 是每个原子的值，见[按名称取值](system.md#values-by-name)。

更多示例：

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

下面是其中四个选区，各自画在整个晶体的盒子中：

```python
from mdapy.visualization import render, write_png

size = {"width": 400, "height": 400}
pictures = [render(part, legend=True, **size) for part in (nickel, core, sphere, slab)]
write_png("images/selecting.png", np.hstack(pictures))
```

![选区](images/selecting.png)

*从左起：镍原子，即晶体中每第四个原子；沿 z 方向、半径 5 Å 的圆柱 `core`；半径 6 Å 的球 `sphere`；z = 4 到 8 Å 之间的平板 `slab`。*

### 掩码和 polars 表达式 { #masks-and-polars-expressions }

当一个条件需要同时用到不止一个原子（例如到其他原子的距离）时，可以使用 NumPy 计算出的布尔掩码：

```python
center = crystal["positions"].mean(axis=0)
distance = np.linalg.norm(crystal["positions"] - center, axis=1)
middle = crystal.filter(distance < 5.0)
```

polars 表达式可以用到 polars 的全部功能，例如用 `arr.get` 取矢量的分量：

```python
upper = crystal.filter(pl.col("positions").arr.get(2) > 10)
```

## 掩码 { #masks }

`where` 接受与 `filter` 相同的条件，以布尔掩码给出满足条件的原子，不生成新体系。分析、`render` 和 `reduce` 通过掩码只处理部分原子（它们的 `atoms` 参数），掩码之间用 `&`、`|` 和 `~` 组合：

```python
nickel_mask = crystal.where(element="Ni")  # (N,) bool
upper_mask = crystal.where("positions.z > 10")
both = nickel_mask & upper_mask
others = ~both
assert (crystal.filter(both)["positions"] == crystal["positions"][both]).all()
```

不带条件的 `where()` 对每个原子都为真。

## gather { #gather }

`gather` 按给定顺序取出给定索引的原子。索引从 0 开始；负数从末尾倒数；每个原子只能给一次。

```python
last = crystal.gather([-1])
order = np.random.default_rng(1).permutation(len(crystal))
shuffled = crystal.gather(order)
back = shuffled.gather(np.argsort(order))  # 恢复原来的顺序
assert back.table.equals(crystal.table)
```

布尔掩码应交给 `filter`；把掩码传给 `gather` 时，它会给出这一提示。

## sort { #sort }

`sort` 按列的值对全部原子排序：

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `*by` | 列名、`column.component` 或 polars 表达式 | | 排序键：第一个键相等的原子按第二个键排序，依此类推 |
| `descending` | bool，或每个键一个 bool | `False` | 从大到小排序 |

```python
by_id = crystal.sort("id")
by_height = crystal.sort("positions.z")
layers = crystal.sort("positions.z", "positions.x", descending=[True, False])
by_element = crystal.sort("element")  # 按原子序数：先是 Ni (28)，然后是 Cu (29)
```

键相等的原子保持原有顺序，因此排序结果可重复。元素按原子序数排序，而不是按字母顺序。NaN 视为大于任何数：排在最后，`descending=True` 时排在最前。

## 选择或重排之后 { #after-selecting-or-reordering }

分析的逐原子结果以及[近邻列表](neighbor.md)，按照计算时所用体系的原子顺序，每个原子对应一项。

在选择或重排之前，先用 `with_columns` 把结果附到体系上，它就会跟随各自的原子：

```python
from mdapy.identify import CommonNeighborAnalysis

structure = CommonNeighborAnalysis().compute(crystal)
labelled = crystal.with_columns(structure).sort("id")
labelled.table["cna_structure"]  # 按新的顺序
```

近邻列表只适用于构建它时的那些原子。`filter`、`gather` 或 `sort` 之后，`nl.fits(new)` 为假，拿到该列表的分析会抛出 `InvalidParameter`；应为新体系构建新的列表。没有给列表的分析自行查找近邻，不受影响。

```python
nl = mp.NeighborList.build(crystal, 3.0)
nl.fits(crystal)  # True
nl.fits(crystal.sort("id"))  # False：原子顺序不同
```

## 错误 { #errors }

这三个方法抛出 [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter)，并说明出了什么问题：

| 原因 | 信息 |
|---|---|
| 未知的列 | `no column 'charge'; the columns are positions, element, id` |
| 未知的化学符号 | `unknown chemical symbol 'Cuu' (symbols are written as 'Cu')` |
| 数组列未指定分量 | `positions has 3 components; write one of positions.0, positions.1, positions.2, positions.x, positions.y, positions.z` |
| 未知的分量 | `stress has no component 'xx'; write one of stress.0, …` |
| 不是 Python 表达式的文本 | `cannot read the condition 'type >': invalid syntax` |
| 条件不支持的写法 | `Subscript is not supported in the condition 'positions[0] > 0'` |
| 条件的结果不是真或假 | `'type + 1' does not give true or false for each atom` |
| 长度或类型错误的掩码 | `a mask must hold 864 booleans, got int64 of shape (864,)` |
| 索引超出范围、重复或不是整数 | `atom index out of range for 864 atoms`, `atom indices must not repeat` |
| `sort` 没有给键 | `give a column to sort by` |

<!-- translated from a19dd99f5bbf -->
