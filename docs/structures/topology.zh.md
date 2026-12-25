# 拓扑

`Topology` 包含分子体系的键、键角、二面角和反常二面角。读取保存了化学键的文件（例如 LAMMPS data 文件）时会得到它，创建体系时也可以自己给出。没有化学键的体系不需要拓扑。

```python
import polars as pl
import mdapy as mp

water = mp.System(
    positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
    box=mp.Box(10.0),
    elements=["O", "H", "H"],
    topology=mp.Topology(bonds=[[0, 1], [0, 2]], angles=[[1, 0, 2]]),
)
water.topology.bonds  # 含两个键的 polars DataFrame
len(water.topology)  # 共 3 项
```

## 拓扑项 { #terms }

拓扑有四张表：`bonds`、`angles`、`dihedrals` 和 `impropers`，每一项分别有 2、3、4 和 4 个原子。每张表都可以用一个 (M, k) 的原子索引数组给出，这时所有项的类型都是 1。要指定类型，就给一个 polars DataFrame，包含下面这些列：

| 列 | 类型 | 含义 |
|---|---|---|
| `atoms` | (k,) int64 | 这一项的原子，用体系的表中的行号表示，从 0 开始。 |
| `type` | int32 | 这一项的类型，从 1 开始。没有这一列时，类型都是 1。 |
| `type_label` | str，可选 | 类型的名称，例如 `"O-H"`。 |

还可以加上其他列，MDAPY 会保留它们。原子的顺序和 LAMMPS 一致：键角的第二个原子是中心原子，二面角的原子沿着链排列，反常二面角中四个原子的顺序则取决于 LAMMPS 的 improper style。

```python
labelled = mp.Topology(
    bonds=pl.DataFrame(
        {"atoms": [[0, 1], [0, 2]], "type": [1, 1], "type_label": ["O-H", "O-H"]}
    ),
    angles=[[1, 0, 2]],
)
labelled.bonds["type_label"].to_list()  # ['O-H', 'O-H']
```

| 名称 | 含义 |
|---|---|
| `bonds`、`angles`、`dihedrals`、`impropers` | 四张表中的一张，是共享各列的副本 |
| `tables()` | 由四张表组成的字典 |
| `len(topology)` | 各类项加在一起的总数 |
| `max_atom_index()` | 所有项中最大的原子索引；一项也没有时为 -1 |
| `remap(mapping)` | 原子重新编号后的拓扑。`mapping[old]` 是原子的新索引，-1 表示去掉这个原子，含有它的项也随之去掉 |

## 拓扑跟随原子 { #topology-follows-the-atoms }

拓扑用表中的行号来引用原子，所以行变了，拓扑也要跟着变。[`filter`、`gather` 和 `sort`](selecting.md) 会自动完成这件事：原子全部保留下来的项重新编号，其余的项去掉：

```python
oxygen = water.filter(element="O")
len(oxygen.topology)  # 0：两个键和键角都失去了氢原子
reordered = water.gather([2, 1, 0])
reordered.topology.bonds["atoms"].to_list()  # [[2, 1], [2, 0]]
```

和原子体系一样，拓扑本身不会改变。`remap` 返回一个新的拓扑，体系的各种方法返回一个新的体系。

## 错误 { #errors }

遇到下面的情况，`Topology` 会抛出 [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter)：

- 表的形状或类型不对，或者有缺失值；
- 原子索引为负，或者一项里同一个原子出现了两次；
- 类型小于 1。

如果拓扑引用了体系里没有的原子，体系会抛出这个异常。

<!-- translated from 10d55917bf80 -->
