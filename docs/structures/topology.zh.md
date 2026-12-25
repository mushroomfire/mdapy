# 拓扑

`Topology` 保存分子体系的键、键角、二面角和反常二面角。一个体系有一个拓扑或没有拓扑；拓扑来自 LAMMPS data 文件和其他保存化学键的格式，或在创建体系时给出。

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

拓扑有四张表：`bonds`、`angles`、`dihedrals` 和 `impropers`，每项分别含 2、3、4 和 4 个原子。每张表可以给为原子索引的 (M, k) 数组（类型全部为 1），或含下列列的 polars DataFrame：

| 列 | 类型 | 含义 |
|---|---|---|
| `atoms` | (k,) int64 | 原子索引：体系表中的行，从 0 开始。 |
| `type` | int32 | 项的类型，从 1 开始；未给出时为 1。 |
| `type_label` | str，可选 | 类型的名称，例如 `"O-H"`。 |

其他列保留。原子顺序遵循 LAMMPS：键角的中心原子是第二个，二面角的原子沿链排列，反常二面角的顺序含义取决于反常二面角样式。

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
| `bonds`、`angles`、`dihedrals`、`impropers` | 各张表（与原表共享列的副本） |
| `tables()` | 按类别给出四张表 |
| `len(topology)` | 各类项的总数 |
| `max_atom_index()` | 任意项中最大的原子索引，或 -1 |
| `remap(mapping)` | 原子重新编号后的拓扑：`mapping[old]` 是新索引，-1 表示该原子被删除 |

## 拓扑跟随原子 { #topology-follows-the-atoms }

拓扑按原子在表中的行引用原子，因此随原子一起变化。[`filter`、`gather` 和 `sort`](selecting.md) 对全部原子都保留下来的项重新编号，丢弃失去某个原子的项：

```python
oxygen = water.filter(element="O")
len(oxygen.topology)  # 0：两个键和键角都失去了氢原子
reordered = water.gather([2, 1, 0])
reordered.topology.bonds["atoms"].to_list()  # [[2, 1], [2, 0]]
```

和原子体系一样，拓扑从不改变：`remap` 和体系的方法返回新的拓扑。

## 错误 { #errors }

表的形状或类型错误、原子索引为负、某一项中原子重复、有缺失值或类型小于 1 时，`Topology` 抛出 [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter)；拓扑引用了体系中不存在的原子时，体系抛出该异常。

<!-- translated from 060ea5d3ed6b -->
