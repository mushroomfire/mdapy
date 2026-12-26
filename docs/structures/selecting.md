# Selecting and ordering atoms

To work with some of the atoms of a system, or with all of them in another order, make a
new system with one of these methods:

| Method | Keeps | Order |
|---|---|---|
| `filter(*conditions, **equal)` | the atoms that meet every condition | as they were |
| `gather(atoms)` | the atoms of the given rows, counted from 0 | as given |
| `sort(*by, descending=False)` | every atom | by the values of columns |

`filter`, `gather` and `sort` have the names and the meaning they have in polars. A fourth
method, `where`, takes the same conditions as `filter` and returns a [mask](#masks) of the
atoms instead of a new system.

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

The new system has the same box and the same global values, and the original does not
change. Bonds, angles and other [topology](topology.md) terms follow their atoms: MDAPY
renumbers them, and drops a term when one of its atoms is left out.

## filter

`filter` keeps the atoms that meet every condition, in their order. You can write a
condition in four ways:

| Condition | Example |
|---|---|
| text: a Python expression over the columns | `"positions.z > 10 and element == 'Cu'"` |
| a column and the value it must equal, as a keyword | `element="Ni"`, `type=2` |
| a polars expression | `pl.col("charge") > 0` |
| a boolean NumPy array of one value per atom | `system["positions"][:, 2] > 10` |

If you give several conditions, an atom must meet all of them:

```python
upper_nickel = crystal.filter("positions.z > 10", element="Ni")
same = crystal.filter("positions.z > 10 and element == 'Ni'")
assert len(upper_nickel) == len(same)
```

Without any condition, `filter` keeps every atom. A missing value, such as a null in a
column read from a file, does not meet a condition, so atoms with missing values are left
out.

A comparison with NaN is false, as in NumPy, except for `!=`. Both `v > 2` and `v < 2` therefore
leave out the atoms whose `v` is NaN, while `not v < 2` selects them. In a polars expression NaN
is larger than every number, so `pl.col("v") > 2` selects these atoms.

### Conditions as text

In a condition written as text, the names are columns. MDAPY reads the text with Python's
own parser and turns it into a polars expression. It is therefore as fast as polars, and
nothing in it is run as Python code.

The condition has to be text because Python cannot pass on `positions.z > 10` itself: it
would compute the comparison before MDAPY sees it.

**Columns** are written by their names, such as `charge`, `type` or `element`. If a name
is not a valid Python name, because it contains a space or a bracket or starts with a
digit, put it in backticks (the key left of 1), as in pandas: `` `Shear Strain` > 0.1 ``.

You rarely need this. The columns of MDAPY have Python names, columns from OVITO get names
in lowercase with underscores, and LAMMPS columns such as `c_stress[1]` … `c_stress[6]`
become one array column `c_stress`. Only conditions need the backticks:
`system["Shear Strain"]` and `sort("Shear Strain")` take the plain name.

**Components** of array columns are written `column.component`. You can use the name of
the component or its index, counted from 0:

| Components | Names | Example |
|---|---|---|
| 3 | `x`, `y`, `z` | `positions.z`, `velocities.x`, `forces.y`, `image.z` |
| 4 | `x`, `y`, `z`, `w` | `orientation.w` |
| 9 | `xx`, `xy`, `xz`, `yx`, `yy`, `yz`, `zx`, `zy`, `zz`, a 3 × 3 tensor by rows | `atomic_virials.xy` |
| any number | `0`, `1`, … | `positions.2`, `group.1` |

Columns of 6 components have indices but no names, because their order depends on where
they come from. LAMMPS writes per-atom stresses as xx, yy, zz, xy, xz, yz, while the Voigt
order is xx, yy, zz, yz, xz, xy. MDAPY itself stores per-atom tensors as 9 components.

**Values** are numbers, `True` and `False`, or text in quotes, as in `'Cu'` or `"Cu"`. An
element is compared by its symbol.

**Operators and functions** are these:

| Kind | Written | Example |
|---|---|---|
| comparisons | `==`, `!=`, `<`, `<=`, `>`, `>=`; chained as in Python | `0 < positions.z < 10` |
| logic | `and`, `or`, `not` | `type == 1 or not charge > 0` |
| membership | `in`, `not in` a list | `element in ['Cu', 'Ni']` |
| arithmetic | `+`, `-`, `*`, `/`, `//`, `%`, `**` (power) | `positions.x**2 + positions.y**2 < 25` |
| functions | `abs`, `sqrt`, `exp`, `log`, `log10`, `sin`, `cos`, `tan`, `arcsin`, `arccos`, `arctan`, `floor`, `ceil`, `round` | `abs(velocities.z) > 2` |

You can also write `&`, `|` and `~` for and, or and not, as in pandas. They bind more
tightly than comparisons, so put each comparison in parentheses:
`(type == 1) | (charge > 0)`.

The same expressions also return values. For example,
`system["positions.x**2 + positions.y**2"]` computes this number for each atom ([Values by
name](system.md#values-by-name)).

More examples:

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

This draws four of the selections, each in the box of the whole crystal:

```python
from mdapy.visualization import render, write_png

size = {"width": 400, "height": 400}
pictures = [render(part, legend=True, **size) for part in (nickel, core, sphere, slab)]
write_png("images/selecting.png", np.hstack(pictures))
```

![Selections](images/selecting.png)

*From left to right: the nickel atoms, which are every fourth atom of the crystal; the
cylinder `core` of radius 5 Å along z; the `sphere` of radius 6 Å; and the `slab` between
z = 4 and 8 Å.*

### Masks and polars expressions

Use a boolean mask from NumPy when a condition depends on more than one atom at a time,
such as a distance to the center of all atoms:

```python
center = crystal["positions"].mean(axis=0)
distance = np.linalg.norm(crystal["positions"] - center, axis=1)
middle = crystal.filter(distance < 5.0)
```

With a polars expression you can use everything polars offers, for example `arr.get` to
read one component of a vector:

```python
upper = crystal.filter(pl.col("positions").arr.get(2) > 10)
```

## Masks

`where` takes the same conditions as `filter`. It returns a boolean mask of the atoms that
meet them, without making a new system. Analyses, `render` and `reduce` accept such a mask
as their `atoms` argument, and you can combine masks with `&`, `|` and `~`:

```python
nickel_mask = crystal.where(element="Ni")  # (N,) bool
upper_mask = crystal.where("positions.z > 10")
both = nickel_mask & upper_mask
others = ~both
assert (crystal.filter(both)["positions"] == crystal["positions"][both]).all()
```

`where()` without conditions is true for every atom.

## gather

`gather` returns the atoms with the given indices, in that order. The index of an atom is
its row in the table, counted from 0, and has nothing to do with the column `id`.
Negative indices count from the end. Each atom may appear only once.

```python
last = crystal.gather([-1])
order = np.random.default_rng(1).permutation(len(crystal))
shuffled = crystal.gather(order)
back = shuffled.gather(np.argsort(order))  # the original order again
assert back.table.equals(crystal.table)
```

`gather` does not accept a boolean mask; use `filter` for that.

## sort

`sort` orders all atoms by the values of one or more columns:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `*by` | column names, `column.component`, or polars expressions | | what to sort by. Atoms that are equal in the first key are ordered by the second, and so on |
| `descending` | bool or one bool per key | `False` | whether to sort from the largest value |

```python
by_id = crystal.sort("id")
by_height = crystal.sort("positions.z")
layers = crystal.sort("positions.z", "positions.x", descending=[True, False])
by_element = crystal.sort("element")  # by atomic number: Ni (28) first, then Cu (29)
```

Atoms that are equal in all keys keep their order, so sorting again gives the same result.
Elements are sorted by atomic number, not alphabetically. NaN counts as larger than every
number: it comes last, or first with `descending=True`.

## After selecting or reordering

The per-atom results of an analysis have one value per atom, in the order of the system
they were computed for. A [neighbor list](neighbor.md) follows the same order. Both no
longer match once you select or reorder atoms.

Add a result to the system with `with_columns` before you select or reorder, and its
values stay with their atoms:

```python
from mdapy.identify import CommonNeighborAnalysis

structure = CommonNeighborAnalysis().compute(crystal)
labelled = crystal.with_columns(structure).sort("id")
labelled.table["cna_structure"]  # in the new order
```

A neighbor list fits only the atoms it was built for. When `filter`, `gather` or `sort`
has changed the atoms or their order, `nl.fits(new)` is false, and an analysis raises
`InvalidParameter` if you pass it that list. Build a new list for the new system, or pass
none: the analysis then finds the neighbors itself.

```python
nl = mp.NeighborList.build(crystal, 3.0)
nl.fits(crystal)  # True
nl.fits(crystal.sort("id"))  # False: the atoms are in another order
```

## Errors

The methods raise
[`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter), and the
message says what is wrong:

| Cause | Message |
|---|---|
| an unknown column | `no column 'charge'; the columns are positions, element, id` |
| an unknown chemical symbol | `unknown chemical symbol 'Cuu' (symbols are written as 'Cu')` |
| an array column without a component | `positions has 3 components; write one of positions.0, positions.1, positions.2, positions.x, positions.y, positions.z` |
| an unknown component | `stress has no component 'xx'; write one of stress.0, …` |
| text that is not a Python expression | `cannot read the condition 'type >': invalid syntax` |
| something conditions do not support | `Subscript is not supported in the condition 'positions[0] > 0'` |
| a condition that does not give true or false | `'type + 1' does not give true or false for each atom` |
| a mask of the wrong length or type | `a mask must hold 864 booleans, got int64 of shape (864,)` |
| indices out of range, repeated, or not integers | `atom index out of range for 864 atoms`, `atom indices must not repeat` |
| `sort` without a key | `give a column to sort by` |
