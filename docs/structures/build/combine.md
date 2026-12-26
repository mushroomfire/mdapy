# Combining systems

`combine` adds the atoms of one system to those of another, like OVITO's combine datasets
modifier. You can use it to put a solvent around a solute, an adsorbate on a slab or a
projectile above a target.

```python
import numpy as np
from mdapy.build import add_vacuum, build_crystal
from mdapy.transform import combine
from mdapy.visualization import render

# a copper slab and a small gold cluster above it
slab = add_vacuum(build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 4)), 20.0)
gold = build_crystal("fcc", 4.078, elements="Au", repeat=(2, 2, 2))
center = slab.box.matrix.sum(axis=0) / 2
above = gold.with_columns(
    positions=gold["positions"] - gold["positions"].mean(axis=0) + center + [0, 0, 10]
)
both = combine(slab, above)  # the box of the slab, the gold atoms after the copper
render(
    both,
    "images/combine.png",
    view=(0.3, -1.0, 0.25),
    width=600,
    height=500,
    legend=True,
)
```

![A gold cluster above a copper slab](images/combine.png)

*A cube of fcc gold with 32 atoms, added above a copper slab in the box of the slab.*

## Parameters

`combine(system, other)`

| Name | Type | Meaning |
|---|---|---|
| `system` | `System` | the first system; its box is used for the result |
| `other` | `System` | the system whose atoms are added at their positions; its box is not used |

To combine two trajectories, combine them frame by frame. OVITO does the same when its
second source is a trajectory:

<!-- skip-test -->
```python
from mdapy.io import read_trajectory

frames = [
    combine(a, b)
    for a, b in zip(read_trajectory("solute.dump"), read_trajectory("solvent.dump"))
]
```

## Results

`combine` returns a `System` in the box of `system`. It has the atoms of `system` first
and then those of `other`:

| What | How it is combined |
|---|---|
| columns | The result has the columns of both systems, those of `system` first. Where one system lacks a column, its atoms get a zero: 0, false, an empty text or the element X, and a missing value for other types such as lists. Only `movable` is filled with true, so atoms of a system without this column are movable. If a column has integers in one system and floats in the other, it becomes float |
| `mass` | If only one system has masses, the atoms of the other get the masses of their elements |
| `type` | If only one system has types, each atom of the other gets the type that its element has there. An element that is not there, or has several types there, gets a new type after the largest. If both have types and a number means different elements in the two, the atoms of `other` with this number get the type of their element in `system`, or a new one |
| `id` | If either system has ids, the atoms of `system` keep theirs, or are numbered from 1 if they have none. The added atoms are numbered on from the largest, in their order, whatever ids they had |
| `molecule` | The molecules of `other` are offset by the largest number of `system`. 0, which means no molecule, stays 0 |
| `image` | The flags of `other` count the vectors of its own box. They are kept along the vectors that both boxes share and set to 0 along the others. The positions stay as given and are not unwrapped |
| topology | The result has the bonds, angles, dihedrals and impropers of both, with the types unchanged. The terms of `other` still join the same atoms |
| info | The values of `system` are kept, except for `energy`, `virial` and `entropy_term`, which no longer describe the atoms |

OVITO matches particle types by their names, as MDAPY does by the elements. It does three
things differently. It also offsets molecule 0, so atoms of `other` that belong to no
molecule join a molecule of `system`. It fills missing masses with 0. And if `system` has
no ids, it gives its atoms the id 0.

## Errors

`combine` raises `InvalidParameter` when

- a column has types in the two systems that cannot be joined, such as text and numbers;
- only one system has masses, and the other lacks the elements to take them from.
