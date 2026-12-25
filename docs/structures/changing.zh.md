# 修改原子体系

原子体系从不改变。要改动什么，就用下列方法之一生成一个新体系；旧体系保持原样。本页先介绍这些方法，然后说明新体系与旧体系共享什么、复制什么，以及为什么没有任何东西能原地修改体系。

```python
import copy
import numpy as np
import polars as pl
from mdapy.build import build_crystal

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(10, 10, 10))
charged = crystal.with_columns(charge=0.0)
moved = crystal.with_columns(positions=crystal["positions"] + [0.5, 0.0, 0.0])
strained = crystal.with_box(crystal.box.matrix * 1.01, scale_positions=True)
labelled = crystal.with_info(energy=-3.54, label="perfect")
"charge" in crystal.table.columns  # False：crystal 保持原样
```

## 方法 { #the-methods }

| 方法 | 生成的体系带有 |
|---|---|
| `with_columns(*exprs, **named)` | 添加或替换的列，位置也可以：polars 表达式或 Series、NumPy 数组、用于所有原子的单个值，或分析的结果 |
| `with_box(box, *, scale_positions=False)` | 另一个盒子，或原点和周期性不变、晶格矢量不同的盒子；`scale_positions=True` 时原子保持分数坐标，随盒子一起变形 |
| `with_info(values, /, **updates)` | 不同的全局信息：`values` 替换全部，`{}` 清空；然后 `updates` 添加或替换条目，`None` 删除某一条 |
| `with_topology(topology)` | 另一个拓扑，传 `None` 时没有拓扑 |
| `with_table(table)` | 同样原子、同样顺序的另一张表，用于 polars 对整个表的操作 |
| `select(*columns)`、`drop(*columns)`、`rename(names)` | 只保留某些列，按给定顺序；去掉某些列；重命名列 |
| `filter`、`gather`、`sort` | 部分原子，或按另一种顺序排列的全部原子；见[选择与排序原子](selecting.md) |

`with_columns`、`select`、`drop`、`rename`、`filter` 和 `sort` 的名称和含义与 polars 一致：前四个作用于列，后两个作用于行，即原子。

`with_columns` 也接受在表上计算的 polars 表达式：

```python
doubled = charged.with_columns(
    pl.col("charge") + 1.0, height=pl.col("positions").arr.get(2)
)
```

也接受分析的结果，把其逐原子的值添加为列：

```python
from mdapy.identify import CommonNeighborAnalysis

with_structure = crystal.with_columns(CommonNeighborAnalysis().compute(crystal))
with_structure.table["cna_structure"].dtype  # Int8
```

结果的列按方法和选项命名，如 `cna_structure`、`ptm_rmsd` 或 `q6_average_voronoi`，因此几种分析可以并存。同一种分析用不同数值运行（例如两个截断半径）时，用你自己起的名字，这些名字会成为前缀：

```python
from mdapy.analysis import CoordinationNumber
from mdapy.identify import PolyhedralTemplateMatching

several = crystal.with_columns(
    CommonNeighborAnalysis().compute(crystal),
    PolyhedralTemplateMatching().compute(crystal),
    near=CoordinationNumber(cutoff=3.0).compute(crystal),
    far=CoordinationNumber(cutoff=4.0).compute(crystal),
)
several.table.columns  # ..., cna_structure, ptm_structure, near_coordination, far_coordination
```

没有逐原子值的结果（如径向分布函数）不会添加任何列，并会发出警告：它的值要从其属性读取。

一次调用中给同一列两个值是错误的。之后的调用会替换该列，例如对新的一帧再次运行同一分析时。

`with_table` 用于 polars 对整个表的、没有专门方法的操作，例如与保存在别处的值做连接：

```python
numbered = crystal.with_columns(id=np.arange(1, len(crystal) + 1))
measured = pl.DataFrame({"id": [2, 1], "stress": [1.5, 0.5]})
joined = numbered.with_table(
    numbered.table.join(measured, on="id", how="left", maintain_order="left")
)
joined["stress"][:3]  # 0.5、1.5，以及未测量原子的 NaN
```

它无法判断新表中原子是否仍是原来的顺序：拓扑按行引用原子，因此重排原子要用 `sort` 或 `gather`（它们会对拓扑重新编号），删除某些原子要用 `filter`。

### 列 { #columns }

`select` 按给定顺序保留给出的列，并计算以 polars 表达式给出的列；`drop` 删除列；`rename` 给列起新名字。位置总是保留：不选它、删除它或重命名它都会报错。

```python
analysed = with_structure.with_columns(charge=0.0, csp=0.0)
written = analysed.select("element", "positions", "cna_structure")  # 用于写文件
lean = analysed.drop("csp", "charge")
standard = analysed.with_columns(q=0.1).drop("charge").rename({"q": "charge"})
```

列被重命名为标准名称（如 `charge` 或 `type`）时，按该标准列检查：`type` 必须是从 1 起的整数。

### 全局信息 { #global-information }

`with_info` 添加、替换或删除条目，或在给出映射时替换全部条目：

```python
labelled.with_info(energy=-3.60)  # energy 被替换，label 保留
labelled.with_info(label=None)  # label 被删除
labelled.with_info({})  # 什么都不剩
labelled.with_info({"source": "relaxed"}, step=10)  # 只有 source 和 step
```

`filter`、`gather` 和 `sort` 原样保留全局信息。`filter` 之后其中某些内容可能不再成立，例如整个体系的能量；不成立时应清除或替换：

```python
upper = labelled.filter("positions.z > 18").with_info({})
```

## 哪些共享，哪些复制 { #what-is-shared-and-what-is-copied }

体系的数据存放在它的列中。新体系是一张新表，其列就是旧体系的列，发生变化的列除外：

- 不变的列是**共享**的：两个体系指向同一块内存，不复制任何数据；
- 变化的列是**新**的：只有它们占用新内存；
- 通过构造函数或这些方法传给体系的数组会**复制**一次，因此之后修改这些数组不会改变体系。

```python
np.shares_memory(charged["positions"], crystal["positions"])  # True：共享
np.shares_memory(moved["positions"], crystal["positions"])  # False：新的位置
np.shares_memory(strained["positions"], crystal["positions"])  # False：缩放后的位置
np.shares_memory(labelled["positions"], crystal["positions"])  # True：只改了 info
```

| 操作 | 新内存 |
|---|---|
| `with_info`、`with_topology`、`with_box`、`select`、`drop`、`rename` | 无，但 `select` 计算的列除外 |
| `with_box(box, scale_positions=True)` | 位置 |
| `with_columns(...)` | 添加或替换的列 |
| `filter`、`gather`、`sort` | 保留下来的各行（每一列都是如此），因为它们不再是旧表中连续的一块 |
| `system.table`、`system["positions"]` | 无 |

因此，通过移动一个体系的原子生成的各帧，元素、类型和其他不变的列只保存一份，每帧保存一份位置的副本：

```python
rng = np.random.default_rng(0)
x = crystal["positions"]
frames = [
    crystal.with_columns(positions=x + rng.normal(0.0, 0.05, x.shape))
    for _ in range(10)
]
```

生成新体系时，MDAPY 只检查发生变化的列：新的盒子或新的全局值不会引起对表的任何处理，新的位置要检查是否有限，新的 `type` 列要检查是否至少为 1。传给 `with_table` 的新表则整表检查。

## del 做了什么 { #what-del-does }

`del system` 删除的是一个名字，而不是数据。只要任何体系或从中读出的任何数组还在使用某一列，它就留在内存中，并随最后一个使用者一起释放。由另一个体系生成的体系不依赖于它：每个体系对它共享的列都持有自己的引用。

```python
crystal2 = build_crystal("fcc", 3.615, elements="Cu", repeat=(10, 10, 10))
charged2 = crystal2.with_columns(charge=0.0)  # 共享位置
del crystal2
len(charged2)  # 4000：charged2 完整无缺，位置仍在使用
```

当某一列不再被任何东西使用时，其内存才释放：删除一个体系会释放只有它拥有的列，而由它生成的体系、或生成它的体系仍在共享的列都不会释放。[近邻列表](neighbor.md)持有构建它时所用的体系，`system["name"]` 得到的数组保留它所指向的列。

## 浅拷贝还是深拷贝 { #shallow-or-deep-copies }

从内存上看，新体系是旧体系的浅拷贝，因为它指向同样的列；但从行为上看它如同深拷贝，因为两个体系都无法修改这些列。修改体系总是意味着生成一个新体系，所以共享的内容永远不会被写入。

因此没有复制方法。`copy.copy` 和 `copy.deepcopy` 返回体系本身，就像对 Python 元组那样，而不是花内存去做一个永远不会不同的副本：

```python
copy.deepcopy(crystal) is crystal  # True
```

要用 NumPy 修改数值，先复制数组，修改副本，再用它生成新体系：

```python
x = crystal["positions"].copy()  # 可写的副本
x[:, 0] += 0.1
shifted = crystal.with_columns(positions=x)
```

## 其他进程 { #other-processes }

原子体系、盒子、拓扑和三角形网格可以用 pickle 序列化，因此可以传给其他进程（例如 `ProcessPoolExecutor` 的工作进程），传回时仍和送出时一样不可修改：

```python
from concurrent.futures import ProcessPoolExecutor
from mdapy.identify import CommonNeighborAnalysis
from mdapy.io import read_trajectory


def fcc_atoms(system):
    return int((CommonNeighborAnalysis().compute(system).structure == 1).sum())


if __name__ == "__main__":
    frames = list(read_trajectory("melt.dump"))
    with ProcessPoolExecutor() as pool:
        print(list(pool.map(fcc_atoms, frames)))
```

不过，pickle 并不是文件格式：一个版本的 MDAPY 生成的 pickle 在另一版本中可能无法载入。保存体系请用 [`mdapy.io.write`](io.md)。

## 为什么没有任何东西原地修改体系 { #why-nothing-changes-a-system-in-place }

访问体系的每一条途径给出的都是无法修改它的对象：

- `system["name"]` 给出只读的 NumPy 数组；列和分量的数组是表的视图，不能设为可写：

  ```python
  try:
      crystal["positions"][0, 0] = 1.0
  except ValueError as error:
      print(error)  # assignment destination is read-only
  ```

- `table` 是共享各列的副本。polars 的列是写时复制的：修改某列的一个值，或对副本添加、替换、删除列，只为这个副本分配新内存。

  ```python
  table = crystal.table
  table.insert_column(0, pl.Series("tag", np.zeros(len(crystal))))
  "tag" in crystal.table.columns  # False
  ```

- `info` 是一个只读映射，保存的是所给值的只读副本；`Box` 和 `Topology` 同样不能改变。
- 体系不接受新属性，也不允许替换任何属性：

  ```python
  try:
      crystal.positions_backup = None
  except AttributeError as error:
      print(error)  # a System cannot be changed; ...
  ```

体系的内部成员名称以两个下划线开头，不属于其接口：刻意访问它们的代码知道自己在做什么，MDAPY 中没有任何内容依赖它。

正因如此，MDAPY 可以共享而不复制。为某个体系构建的[近邻列表](neighbor.md)适用于位置和盒子相同的任何体系，例如只是多了几列的体系；给定参考构型的分析（例如[原子应变](../analysis/atomic-strain.md)）对它比较的每个构型都沿用同一个参考构型；体系可以同时被多个线程读取。如果体系创建后还能改变，这一切都不会成立。

<!-- translated from 1785d5088603 -->
