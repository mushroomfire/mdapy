# Systems

A `System` is one configuration of atoms. It consists of a table with one row per atom, a
[simulation box](box.md) and global values such as the energy. For molecules it can also
have a [topology](topology.md) of bonds, angles, dihedrals and impropers. All analyses,
builders, readers and calculators of MDAPY work with systems.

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
water["positions"]  # (3, 3) NumPy array of the positions, read-only
water.table  # the per-atom table, a polars DataFrame
```

A system never changes. Methods such as `with_columns`, `filter` and `sort` return a new
system and leave the old one as it is. [Changing a system](changing.md) and [Selecting and
ordering atoms](selecting.md) describe them.

## Creating a system

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `positions` | (N, 3) float64 | | Å | The positions. Give either `positions` or `table`, not both. |
| `box` | `Box` or lattice vectors | non-periodic box around the atoms | Å | The simulation box. One number or three numbers make an orthogonal periodic box. |
| `table` | polars DataFrame | | | The per-atom table, with a `positions` column of 3 numbers per atom. |
| `elements` | str or N str | | | The chemical symbols. A single symbol applies to all atoms. |
| `types` | int32 or (N,) int32 | | | The atom types, from 1. A single value applies to all atoms. |
| `info` | mapping | `{}` | | Global values, for example `energy` (eV), `virial` (eV), `timestep`. |
| `topology` | `Topology` | `None` | | Bonds, angles, dihedrals and impropers ([Topology](topology.md)). |

You can start from positions, as above, or from a table that already has the columns:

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

Most systems, however, come from files with [`mdapy.io.read`](io.md) or from the
[structure builders](build/crystals.md).

MDAPY copies the arrays you give it, so changing them afterwards does not change the
system. If you give no box, the system gets a non-periodic box that encloses the atoms,
with 1 Å between the outermost atoms and its faces.

## Columns

The table has one row per atom and any number of columns. The columns below have a
standard name and a fixed type. Whenever you set one of them, in the constructor or with
`with_columns` or `with_table`, MDAPY converts it to this type:

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `positions` | (3,) float64 | Å | position, required |
| `velocities` | (3,) float64 | Å/ps | velocity |
| `forces` | (3,) float64 | eV/Å | force |
| `element` | element | | chemical symbol |
| `type` | int32 | | atom type, from 1 |
| `id` | int64 | | atom identifier |
| `molecule` | int64 | | molecule identifier |
| `mass` | float64 | amu | mass |
| `charge` | float64 | e | charge |
| `image` | (3,) int32 | | periodic image flags |
| `movable` | (3,) bool | | whether the atom may move along x, y and z |

A conversion that would change a value raises an error. For example, small `int64` image
flags become `int32`, and a type of `1.0` becomes 1. A type of `1.5`, an image flag of
`2**40` or a `2` in `movable` is refused, and so is a wrong number of values per atom. In
addition, standard columns must satisfy these conditions:

- no value is missing;
- positions, velocities, forces, masses and charges are finite;
- masses are positive;
- types are at least 1.

MDAPY stores every other column as you give it: numbers, booleans, text, or arrays of
numbers such as the `ptm_orientation` of [polyhedral template
matching](../analysis/ptm.md). The
[Glossary](../reference/glossary.md#per-atom-properties) lists the columns that MDAPY
itself writes.

The `element` column shows chemical symbols but stores atomic numbers. You therefore
compare elements as text, while sorting follows the atomic number:

```python
water.table["element"].to_list()  # ['O', 'H', 'H']
water.table["element"].to_physical().to_list()  # [8, 1, 1]
```

## Reading data

| Name | Meaning |
|---|---|
| `system["name"]` | The values of a column, a component or an expression, one per atom, as a read-only NumPy array. `system["positions"]` returns the (N, 3) positions in Å without copying them. |
| `table` | The per-atom table as a polars DataFrame. |
| `box` | The [`Box`](box.md). |
| `info` | The global values, a read-only mapping. |
| `topology` | The [`Topology`](topology.md), or `None`. |
| `len(system)` | The number of atoms. |

### Values by name

`system["name"]` returns one value per atom as a NumPy array. The name can be a column,
one component of an array column (written `column.component`) or an expression over the
columns, written like the [conditions of `filter`](selecting.md#conditions-as-text):

```python
from mdapy.build import build_crystal

alloy = build_crystal("fcc", 3.6, elements="Cu", repeat=(3, 3, 3))
alloy = alloy.with_columns(
    element=np.where(np.arange(len(alloy)) % 4 == 0, "Ni", "Cu"),
    charge=np.linspace(-1.0, 1.0, len(alloy)),
)
alloy["charge"]  # (108,) float64
alloy["positions.z"].max()  # the largest z
alloy["positions"]  # (108, 3)
alloy["sqrt(positions.x**2 + positions.y**2)"]  # distance from the z axis
alloy["element"]  # ['Ni', 'Cu', 'Cu', ...]
```

| Name | Example | Returns |
|---|---|---|
| a column | `"charge"`, `"element"`, `"positions"` | its values, (N,) or (N, k) for an array column |
| a component | `"positions.z"`, `"velocities.x"`, `"group.1"` | one component, (N,) |
| an expression | `"positions.x**2 + positions.y**2"`, `"charge > 0"` | the value of each atom, (N,) |

Components have the same names as in conditions. For arrays of 3 values they are `x`, `y`
and `z`, for 4 values `x`, `y`, `z` and `w`, and for 9 values `xx` to `zz`, row by row.
The index, counted from 0, works for any number of values.

Reading a column or a component of numbers without missing values makes no copy, while an
expression has to be computed. The arrays are read-only, so you cannot change the system
through them.

All columns are read in this way, including the positions, and changed with
[`with_columns`](changing.md): there is no attribute such as `system.positions`. The name
in `system["name"]` always means a column, never an atom. To choose atoms, use [`filter`,
`gather` or `sort`](selecting.md); you cannot loop over a system as over a list of atoms.

### The table

For everything else, use the table. It is a polars DataFrame, so every polars operation
works on it, for example counts and averages by element:

```python
alloy.table.group_by("element").agg(pl.len(), pl.col("charge").mean())
alloy.table["positions"].arr.get(2).max()  # the largest z, as polars writes it
```

`system.table` is a copy, so changing it does not change the system. To make a changed
system, see [Changing a system](changing.md).

## Printing a system

`print(system)` shows a summary of a few lines:

```text
System: 108 atoms (Cu81 Ni27)
  box:      10.8 × 10.8 × 10.8 Å, orthogonal, periodic x y z
  columns:  positions (3), element, charge
  info:     energy = -3.54, timestep = 1000
  topology: 2 bonds, 1 angle
```

The summary contains

- the number of atoms and the elements, the most frequent first;
- the box and its periodic directions. For an orthogonal box you see the three lengths,
  and the origin if it is not zero. For a triclinic box you see the lengths of **a**,
  **b** and **c** and the angles between them;
- the columns, with the number of components of array columns in parentheses;
- the global values, if any: numbers and short text as they are, arrays by their shape;
- the topology, if any, as the number of terms of each kind.

## Errors

The constructor raises
[`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter) in these
cases:

- neither `positions` nor `table` is given, or both are;
- `elements` or `types` is given, but the table already has that column;
- the positions are not of shape (N, 3) or not finite;
- a column has the wrong number of values;
- a chemical symbol is unknown, or a type is below 1;
- a standard column has missing values, or values that do not fit its type;
- the topology refers to atoms beyond the number of atoms.
