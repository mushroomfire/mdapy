# 1. A crystal is a table

These eight short lessons teach you to use MDAPY from Python. Each one runs on its own,
needs no input files, and ends with something to try. Three ideas come back in all of
them, and this lesson teaches the first two:

1. **A system is a table of atoms and a box.**
2. **A system never changes.** Every change makes a new one.
3. **Every analysis is used the same way** ([lesson 2](analyses.md)).

You need only [MDAPY itself](../installation.md). Run the blocks of a lesson in order, for
example in a notebook. The lessons save their pictures in a folder `images`, so make this
folder first, where you run Python.

## Build something and print it

`build_crystal` makes a crystal from its structure, its lattice constant in Å and its
element. `repeat` is the number of cells along each direction:

```python
from mdapy.build import build_crystal

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))
print(crystal)
```

```text
System: 2048 atoms (Cu2048)
  box:      28.92 × 28.92 × 28.92 Å, orthogonal, periodic x y z
  columns:  positions (3), element
```

Print every new system first. You see how many atoms it has, how large its box is, and
which columns there are.

## Read a column by its name

All data of the atoms are columns, and you read every column in the same way. You get a
NumPy array with one row for each atom:

```python
crystal["positions"]  # (2048, 3), in Å
crystal["positions.z"]  # one component, (2048,)
crystal["element"]  # ['Cu', 'Cu', ...]
crystal["positions.x**2 + positions.y**2"]  # an expression over the columns
crystal.box.volume  # in Å³
```

## Change it: you get a new system

`with_columns` adds a column or replaces one. The values can be any NumPy array with one
value for each atom. Here each atom becomes copper or nickel at random:

```python
import numpy as np

rng = np.random.default_rng(0)
alloy = crystal.with_columns(element=rng.choice(["Cu", "Ni"], len(crystal)))
print(alloy)
```

```text
System: 2048 atoms (Ni1066 Cu982)
  box:      28.92 × 28.92 × 28.92 Å, orthogonal, periodic x y z
  columns:  positions (3), element
```

`crystal` itself is still pure copper. Because a system never changes, you can keep the
systems of every step and compare them later.

## Select atoms

`filter` keeps the atoms that meet a condition. You can write the condition as text, give
the value that a column must have, or do both:

```python
top = alloy.filter("positions.z > 20")
nickel = alloy.filter(element="Ni")
top_nickel = alloy.filter("positions.z > 20", element="Ni")
print(len(top), len(nickel), len(top_nickel))
```

```text
512 1066 263
```

## The table is a polars DataFrame

For everything else there is `system.table`, a [polars](https://pola.rs) DataFrame with
all the tools of that package. This line counts the atoms of each element:

```python
print(alloy.table.group_by("element").len().sort("element"))
```

```text
shape: (2, 2)
┌─────────┬──────┐
│ element ┆ len  │
│ ---     ┆ ---  │
│ enum    ┆ u32  │
╞═════════╪══════╡
│ Ni      ┆ 1066 │
│ Cu      ┆ 982  │
└─────────┴──────┘
```

## Look at it, and save it

`render` draws a system and saves the picture. `atoms` selects the atoms to draw. Here
only those with a small x are drawn, which cuts the crystal open:

```python
from mdapy.visualization import render

render(
    alloy,
    "images/alloy.png",
    atoms=alloy["positions.x"] < 15,
    width=900,
    height=600,
    legend=True,
)
```

![A random copper-nickel alloy, cut open](images/alloy.png)

*The half of the alloy with x below 15 Å. Copper and nickel sit at random on the sites of
the fcc lattice.*

`write` saves the system itself in a file, and `read` loads it again. The name of the file
tells the format:

```python
from mdapy.io import read, write

write("alloy.xyz", alloy)
back = read("alloy.xyz")
print(len(back))
```

```text
2048
```

## Try it

1. Build bcc tantalum with a lattice constant of 3.303 Å.
2. Add a column `layer` with the integer part of z divided by 3.303. Then color the
   picture by this column with `color="layer"`, and use `colormap="labels"`, which has a
   separate color for each value.

??? note "An answer"

    ```python
    tantalum = build_crystal("bcc", 3.303, elements="Ta", repeat=(10, 10, 10))
    layered = tantalum.with_columns(layer=(tantalum["positions.z"] // 3.303).astype(int))
    render(layered, "images/layers.png", color="layer", colormap="labels")
    ```

Next: [asking the atoms questions](analyses.md). To read more about this lesson, see
[Systems](../../structures/system.md), [Changing a system](../../structures/changing.md),
[Selecting and ordering atoms](../../structures/selecting.md) and
[Rendering](../../analysis/visualization/rendering.md).
