# Changing a system

A system never changes. To change something, you make a new system with one of the methods
below, and the old one stays as it was. This page describes the methods, then what the new
system shares with the old one, and finally why nothing can change a system in place.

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
"charge" in crystal.table.columns  # False: crystal is as it was
```

## The methods

| Method | The new system has |
|---|---|
| `with_columns(*exprs, **named)` | added or replaced columns, the positions included. Give polars expressions or Series, NumPy arrays, one value for all atoms, or the results of analyses |
| `with_box(box, *, scale_positions=False)` | another box. If you give only lattice vectors, the origin and the periodicity stay the same. With `scale_positions=True` the atoms keep their fractional coordinates and so deform with the box |
| `with_info(values, /, **updates)` | other global values. `values` replaces all of them, and `{}` clears them. After that, `updates` adds or replaces single entries, and `None` removes one |
| `with_topology(topology)` | another topology, or none with `None` |
| `with_table(table)` | another table of the same atoms in the same order |
| `select(*columns)`, `drop(*columns)`, `rename(names)` | with `select` only the named columns, in that order; with `drop` all columns except the named ones; with `rename` new column names |
| `filter`, `gather`, `sort` | some of the atoms, or all of them in another order ([Selecting and ordering atoms](selecting.md)) |

`with_columns`, `select`, `drop`, `rename`, `filter` and `sort` have the names and the
meaning they have in polars. The first four work on columns, the last two on rows, which
here are atoms.

`with_columns` also takes polars expressions, which are computed from the table:

```python
doubled = charged.with_columns(
    pl.col("charge") + 1.0, height=pl.col("positions").arr.get(2)
)
```

It takes the result of an analysis too, and adds its per-atom values as columns:

```python
from mdapy.identify import CommonNeighborAnalysis

with_structure = crystal.with_columns(CommonNeighborAnalysis().compute(crystal))
with_structure.table["cna_structure"].dtype  # Int8
```

The columns of a result are named after the method and its options, for example
`cna_structure`, `ptm_rmsd` or `q6_average_voronoi`, so the results of several analyses
fit side by side. If you run one analysis twice with different numbers, such as two
cutoffs, give each result a name of your own. The name becomes a prefix:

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

A result without values per atom, such as a radial distribution function, adds no column,
and MDAPY warns you. Its values are its attributes.

If one call gives two values for the same column, it raises an error. A later call
replaces the column, for example when you run the same analysis again on a new frame.

Use `with_table` for operations of polars on the whole table that have no method of their
own, such as a join with values you keep elsewhere:

```python
numbered = crystal.with_columns(id=np.arange(1, len(crystal) + 1))
measured = pl.DataFrame({"id": [2, 1], "stress": [1.5, 0.5]})
joined = numbered.with_table(
    numbered.table.join(measured, on="id", how="left", maintain_order="left")
)
joined["stress"][:3]  # 0.5, 1.5 and NaN for the atoms not measured
```

`with_table` cannot tell whether the atoms of the new table are still in the same order.
The topology refers to atoms by their row, so use `sort` or `gather` to reorder atoms and
`filter` to remove some. These methods renumber the topology.

### Columns

`select` keeps the columns you name, in that order, and computes those you give as polars
expressions. `drop` removes columns, and `rename` gives them new names. A system always
needs its positions, so leaving them out, dropping them or renaming them raises an error.

```python
analysed = with_structure.with_columns(charge=0.0, csp=0.0)
written = analysed.select("element", "positions", "cna_structure")  # for a file
lean = analysed.drop("csp", "charge")
standard = analysed.with_columns(q=0.1).drop("charge").rename({"q": "charge"})
```

A column that gets a standard name, such as `charge` or `type`, is checked like any
[standard column](system.md#columns). For example, `type` must contain whole numbers
from 1.

### Global information

`with_info` adds, replaces or removes single entries. If you give it a mapping, it
replaces all of them:

```python
labelled.with_info(energy=-3.60)  # energy replaced, label kept
labelled.with_info(label=None)  # label removed
labelled.with_info({})  # nothing left
labelled.with_info({"source": "relaxed"}, step=10)  # source and step only
```

`filter`, `gather` and `sort` keep the global values as they are. After `filter` some of
them may no longer be right, for example the energy of the whole system. Clear or replace
them in that case:

```python
upper = labelled.filter("positions.z > 18").with_info({})
```

## What is shared and what is copied

The data of a system is in its columns. A new system has a new table, but only the changed
columns are new:

- Columns that do not change are **shared**. Both systems refer to the same memory, and no
  data is copied.
- Columns that change are **new**, and only they need new memory.
- NumPy arrays that you give to a system, in the constructor or in these methods, are
  **copied** once. Changing them afterwards does not change the system.

```python
np.shares_memory(charged["positions"], crystal["positions"])  # True: shared
np.shares_memory(moved["positions"], crystal["positions"])  # False: new positions
np.shares_memory(strained["positions"], crystal["positions"])  # False: scaled positions
np.shares_memory(labelled["positions"], crystal["positions"])  # True: only info changed
```

| Operation | New memory |
|---|---|
| `with_info`, `with_topology`, `with_box`, `select`, `drop`, `rename` | none, except for columns that `select` computes |
| `with_box(box, scale_positions=True)` | the positions |
| `with_columns(...)` | the columns added or replaced |
| `filter`, `gather`, `sort` | every column, for the atoms that are kept |
| `system.table`, `system["positions"]` | none |

If you make many frames by moving the atoms of one system, all frames together therefore
need only one copy of the elements, the types and every other column that does not change.
Only the positions take memory in each frame:

```python
rng = np.random.default_rng(0)
x = crystal["positions"]
frames = [
    crystal.with_columns(positions=x + rng.normal(0.0, 0.05, x.shape))
    for _ in range(10)
]
```

MDAPY also checks only what changes. A new box or new global values need no work on the
table, while new positions must be finite and a new `type` column must be at least 1.
`with_table` checks the whole new table.

## What del does

`del system` removes a name, not the data. A column stays in memory as long as any system,
or any array read from one, still uses it. It does not matter which system came first:
each of them refers to the shared columns directly.

```python
crystal2 = build_crystal("fcc", 3.615, elements="Cu", repeat=(10, 10, 10))
charged2 = crystal2.with_columns(charge=0.0)  # shares the positions
del crystal2
len(charged2)  # 4000: charged2 is whole, the positions are still in use
```

Deleting a system therefore frees only the columns that no other system shares. Two things
can keep data in memory longer than you expect: a [neighbor list](neighbor.md) keeps the
system it was built for, and an array from `system["name"]` keeps the column it was read
from.

## Shallow or deep copies

In memory, a new system is a shallow copy of the old one, because it refers to the same
columns. It behaves like a deep copy, because neither system can change these columns.

There is therefore no copy method. `copy.copy` and `copy.deepcopy` return the system
itself, as they do for a Python tuple of numbers, because a copy could never differ from
it:

```python
copy.deepcopy(crystal) is crystal  # True
```

To change values with NumPy, copy the array, change the copy and make a new system from
it:

```python
x = crystal["positions"].copy()  # a writable copy
x[:, 0] += 0.1
shifted = crystal.with_columns(positions=x)
```

## Other processes

You can pickle systems, boxes, topologies and triangle meshes. They can therefore be sent
to other processes, such as the workers of a `ProcessPoolExecutor`, and back, and they
remain unchangeable:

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

[Many processes](parallelism.md#many-processes) explains why the processes start with
`spawn`.

Do not use pickle as a file format, because a pickle from one version of MDAPY may not
load in another. Save systems with [`mdapy.io.write`](io.md).

## Why nothing changes a system in place

Whatever you read from a system cannot change it:

- `system["name"]` returns a read-only NumPy array. For columns and components of numbers
  this is a view of the table, and it cannot be made writable:

  ```python
  try:
      crystal["positions"][0, 0] = 1.0
  except ValueError as error:
      print(error)  # assignment destination is read-only
  ```

- `table` is a copy that shares the columns. In polars, columns are copied on write: when
  you change a value, or add, replace or remove a column, only your copy changes.

  ```python
  table = crystal.table
  table.insert_column(0, pl.Series("tag", np.zeros(len(crystal))))
  "tag" in crystal.table.columns  # False
  ```

- `info` is a read-only mapping, and the arrays, lists and mappings in it are read-only
  copies. The `Box` and the `Topology` cannot change either.
- You cannot add an attribute to a system or replace one:

  ```python
  try:
      crystal.positions_backup = None
  except AttributeError as error:
      print(error)  # a System cannot be changed; ...
  ```

The internal attributes of a system have names that start with two underscores. They are
not part of its interface.

Because a system cannot change, MDAPY can share data without copying it:

- A [neighbor list](neighbor.md) works for every system with the same positions and box,
  for example one that only has more columns.
- An analysis with a reference configuration, such as [atomic
  strain](../analysis/atomic-strain.md), keeps the reference and uses it for every
  configuration you compare.
- Several threads can read a system at the same time.
