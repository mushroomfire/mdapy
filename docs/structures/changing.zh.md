# 修改原子体系

原子体系本身不会改变。要改动什么，就用下面的某个方法生成一个新体系，旧的体系保持原样。本页先介绍这些方法，再说明新体系和旧体系共享哪些数据，最后解释为什么体系不可能被原地修改。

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

| 方法 | 新体系有 |
|---|---|
| `with_columns(*exprs, **named)` | 新加的或替换后的列，原子位置也可以这样替换。可以给 polars 表达式或 Series、NumPy 数组、所有原子共用的一个值，或者分析的结果 |
| `with_box(box, *, scale_positions=False)` | 另一个盒子。如果只给晶格矢量，原点和周期性不变。`scale_positions=True` 时，原子的分数坐标不变，所以会随盒子一起变形 |
| `with_info(values, /, **updates)` | 另一组全局值。`values` 替换全部全局值，`{}` 则全部清空。然后 `updates` 添加或替换单个条目，值为 `None` 时删除该条目 |
| `with_topology(topology)` | 另一个拓扑；给 `None` 时没有拓扑 |
| `with_table(table)` | 另一张表，原子和它们的顺序都不变 |
| `select(*columns)`、`drop(*columns)`、`rename(names)` | `select` 只留下写出的列，并按写出的顺序排列；`drop` 留下除此以外的所有列；`rename` 给列换上新名称 |
| `filter`、`gather`、`sort` | 一部分原子，或者换了顺序的全部原子（见[选择与排序原子](selecting.md)） |

`with_columns`、`select`、`drop`、`rename`、`filter` 和 `sort` 的名称和含义都与 polars 相同。前四个处理列，后两个处理行，在这里一行就是一个原子。

`with_columns` 也接受 polars 表达式，它们根据表中的数据计算：

```python
doubled = charged.with_columns(
    pl.col("charge") + 1.0, height=pl.col("positions").arr.get(2)
)
```

还可以直接给它分析的结果，其中的逐原子值会添加为列：

```python
from mdapy.identify import CommonNeighborAnalysis

with_structure = crystal.with_columns(CommonNeighborAnalysis().compute(crystal))
with_structure.table["cna_structure"].dtype  # Int8
```

结果中的列按方法和选项命名，例如 `cna_structure`、`ptm_rmsd` 或 `q6_average_voronoi`，所以几种分析的结果可以放在一起。如果同一种分析用不同的数值做了两次，例如用了两个截断半径，就给每个结果起一个名字，这个名字会成为列名的前缀：

```python
from mdapy.analysis import CoordinationNumber
from mdapy.identify import PolyhedralTemplateMatching

several = crystal.with_columns(
    CommonNeighborAnalysis().compute(crystal),
    PolyhedralTemplateMatching().compute(crystal),
    near=CoordinationNumber(cutoff=3.0).compute(crystal),
    far=CoordinationNumber(cutoff=4.0).compute(crystal),
)
several.table.columns  # ..., cna_structure, ..., ptm_structure, ..., near_coordination, far_coordination
```

如果结果里没有每个原子的值，例如径向分布函数，就不会添加列，MDAPY 会给出警告。这种结果的值要从它的属性里读取。

如果一次调用给同一列两个值，就会报错。后一次调用则会替换这一列，例如对新的一帧再做一次同样的分析时。

有些 polars 操作要处理整张表，又没有对应的方法，例如和保存在别处的数据做连接，这时用 `with_table`：

```python
numbered = crystal.with_columns(id=np.arange(1, len(crystal) + 1))
measured = pl.DataFrame({"id": [2, 1], "stress": [1.5, 0.5]})
joined = numbered.with_table(
    numbered.table.join(measured, on="id", how="left", maintain_order="left")
)
joined["stress"][:3]  # 0.5、1.5，以及未测量原子的 NaN
```

`with_table` 无法判断新表里的原子是不是还按原来的顺序排列。拓扑是按行号引用原子的，所以改变顺序要用 `sort` 或 `gather`，去掉一部分原子要用 `filter`，这些方法会给拓扑重新编号。

### 列 { #columns }

`select` 留下写出的列，按写出的顺序排列，并计算用 polars 表达式给出的列。`drop` 删除列，`rename` 给列改名。原子体系必须有位置，所以不选位置、删除位置或给它改名都会报错。

```python
analysed = with_structure.with_columns(charge=0.0, csp=0.0)
written = analysed.select("element", "positions", "cna_structure")  # 用于写文件
lean = analysed.drop("csp", "charge")
standard = analysed.with_columns(q=0.1).drop("charge").rename({"q": "charge"})
```

如果一列得到了标准名称，例如 `charge` 或 `type`，就会像其他[标准列](system.md#columns)一样接受检查。例如，`type` 必须是从 1 开始的整数。

### 全局信息 { #global-information }

`with_info` 可以添加、替换或删除单个条目。如果给它一个映射，就会替换全部条目：

```python
labelled.with_info(energy=-3.60)  # energy 被替换，label 保留
labelled.with_info(label=None)  # label 被删除
labelled.with_info({})  # 什么都不剩
labelled.with_info({"source": "relaxed"}, step=10)  # 只有 source 和 step
```

`filter`、`gather` 和 `sort` 原样保留全局值。用 `filter` 去掉一部分原子后，有些全局值可能不再正确，例如整个体系的能量。这时应当清空或替换它们：

```python
upper = labelled.filter("positions.z > 18").with_info({})
```

## 哪些共享，哪些复制 { #what-is-shared-and-what-is-copied }

体系的数据都在它的列里。新体系有一张新表，但只有改变了的列才是新的：

- 没有改变的列是**共享**的。两个体系使用同一块内存，不复制数据。
- 改变了的列是**新**的，只有它们需要新的内存。
- 通过构造函数或上面这些方法传给体系的 NumPy 数组会**复制**一次，之后再改这些数组，体系不受影响。

```python
np.shares_memory(charged["positions"], crystal["positions"])  # True：共享
np.shares_memory(moved["positions"], crystal["positions"])  # False：新的位置
np.shares_memory(strained["positions"], crystal["positions"])  # False：缩放后的位置
np.shares_memory(labelled["positions"], crystal["positions"])  # True：只改了 info
```

| 操作 | 新占用的内存 |
|---|---|
| `with_info`、`with_topology`、`with_box`、`select`、`drop`、`rename` | 无，除非 `select` 要计算某些列 |
| `with_box(box, scale_positions=True)` | 原子位置 |
| `with_columns(...)` | 添加或替换的列 |
| `filter`、`gather`、`sort` | 每一列，大小由保留下来的原子决定 |
| `system.table`、`system["positions"]` | 无 |

所以，如果通过移动一个体系的原子生成很多帧，元素、类型和其他不变的列，所有帧加在一起也只需要一份，每一帧只有位置要占用内存：

```python
rng = np.random.default_rng(0)
x = crystal["positions"]
frames = [
    crystal.with_columns(positions=x + rng.normal(0.0, 0.05, x.shape))
    for _ in range(10)
]
```

MDAPY 也只检查改变了的部分。换盒子或全局值时，不需要处理表；换位置时，要检查它们是不是有限值；换 `type` 列时，要检查它是不是至少为 1。`with_table` 则会检查整张新表。

## del 做了什么 { #what-del-does }

`del system` 删除的是一个名称，不是数据。只要还有体系在使用某一列，或者还有从体系读出的数组在使用它，这一列就留在内存里。哪个体系先创建并不重要，因为每个体系都直接引用共享的列。

```python
crystal2 = build_crystal("fcc", 3.615, elements="Cu", repeat=(10, 10, 10))
charged2 = crystal2.with_columns(charge=0.0)  # 共享位置
del crystal2
len(charged2)  # 4000：charged2 完整无缺，位置仍在使用
```

所以，删除一个体系，只会释放没有和其他体系共享的列。有两种情况会让数据在内存里留得比预想的久：[近邻列表](neighbor.md)会保留构建它时所用的体系，由 `system["name"]` 得到的数组会保留它所在的列。

## 浅拷贝还是深拷贝 { #shallow-or-deep-copies }

从内存上看，新体系是旧体系的浅拷贝，因为它们引用同样的列。从行为上看，它又像深拷贝，因为哪个体系都不能修改这些列。

所以 MDAPY 没有提供复制体系的方法。`copy.copy` 和 `copy.deepcopy` 直接返回体系本身，就像对一个由数字组成的 Python 元组那样，因为副本永远不可能和它不同：

```python
copy.deepcopy(crystal) is crystal  # True
```

要用 NumPy 修改数值，先复制数组，修改这个副本，再用它生成新体系：

```python
x = crystal["positions"].copy()  # 可写的副本
x[:, 0] += 0.1
shifted = crystal.with_columns(positions=x)
```

## 其他进程 { #other-processes }

原子体系、盒子、拓扑和三角形网格都可以用 pickle 序列化。所以可以把它们传给其他进程，例如 `ProcessPoolExecutor` 的工作进程，也可以再传回来，它们仍然是不可修改的：

```python
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

from mdapy.identify import CommonNeighborAnalysis
from mdapy.io import read_trajectory


def fcc_atoms(system):
    return int((CommonNeighborAnalysis().compute(system).structure == 1).sum())


if __name__ == "__main__":
    frames = list(read_trajectory("melt.dump"))
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(mp_context=context) as pool:
        print(list(pool.map(fcc_atoms, frames)))
```

为什么要用 `spawn` 启动进程，见[多个进程](parallelism.md#many-processes)。

不要把 pickle 当作文件格式，因为某个版本的 MDAPY 生成的 pickle，换一个版本可能就读不了。保存体系要用 [`mdapy.io.write`](io.md)。

## 为什么体系不会被原地修改 { #why-nothing-changes-a-system-in-place }

从体系读出的任何东西，都不能用来修改这个体系：

- `system["name"]` 返回只读的 NumPy 数组。对数值列和它的分量，这个数组是表的视图，而且不能改成可写的：

  ```python
  try:
      crystal["positions"][0, 0] = 1.0
  except ValueError as error:
      print(error)  # assignment destination is read-only
  ```

- `table` 是一份副本，和体系共享各列。polars 的列是写时复制的：修改一个值，或者添加、替换、删除一列，改变的都只是这份副本。

  ```python
  table = crystal.table
  table.insert_column(0, pl.Series("tag", np.zeros(len(crystal))))
  "tag" in crystal.table.columns  # False
  ```

- `info` 是只读的映射，其中的数组、列表和映射都是只读的副本。`Box` 和 `Topology` 也不能改变。
- 不能给体系添加属性，也不能替换已有的属性：

  ```python
  try:
      crystal.positions_backup = None
  except AttributeError as error:
      print(error)  # a System cannot be changed; ...
  ```

体系的内部属性以两个下划线开头，不属于它的接口。

正因为体系不会改变，MDAPY 才能共享数据而不用复制：

- [近邻列表](neighbor.md)适用于位置和盒子都相同的所有体系，例如只是多了几列的体系。
- 需要参考构型的分析，例如[原子应变](../analysis/atomic-strain.md)，会保留参考构型，并用它和每一个构型比较。
- 几个线程可以同时读取一个体系。

<!-- translated from ae4e7e426a33 -->
