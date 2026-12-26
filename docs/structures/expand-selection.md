# Expanding a selection

`mdapy.neighbor.expand_selection` adds the neighbors of the selected atoms to a selection,
like OVITO's expand selection modifier. The neighbors can be the atoms within a cutoff, a
fixed number of nearest atoms, or the atoms that are bonded to a selected one. You can
repeat the step to reach neighbors of neighbors.

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.neighbor import expand_selection

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))
center = [int(np.argmin(np.linalg.norm(crystal["positions"] - 10.8, axis=1)))]
first = expand_selection(crystal, center, cutoff=3.0)  # the atom and its 12 neighbors
second = expand_selection(crystal, center, cutoff=3.0, iterations=2)  # 55 atoms
nearest = expand_selection(crystal, center, num_neighbors=12)  # the same 13
upper = expand_selection(crystal, crystal["positions"][:, 2] > 15, cutoff=3.0)  # a mask
```

This cuts the crystal open to show the two shells around an atom in the middle:

```python
from mdapy.visualization import render

shell = np.zeros(len(crystal), dtype=np.int32)  # 0: the other atoms
shell[second] = 1
shell[first] = 2
shell[center] = 3
colors = np.array(
    [
        [0.86, 0.86, 0.86],  # others
        [0.55, 0.63, 0.80],  # second shell
        [0.40, 0.76, 0.65],  # first shell
        [0.84, 0.15, 0.16],  # the atom
    ]
)
lower = crystal["positions"][:, 2] < 10.9
render(
    crystal.filter(lower),
    "images/expand-selection.png",
    color=colors[shell[lower]],
    view="top",
    width=900,
    height=600,
    legend=dict(zip(["others", "second shell", "first shell", "the atom"], colors)),
)
```

![Two shells about an atom](images/expand-selection.png)

*The lower half of the crystal seen from above, cut through the atom in the middle (red).
Around it are its nearest neighbors (green) and the atoms added in the second step
(blue).*

## Parameters

`expand_selection(system, atoms, *, cutoff=None, num_neighbors=None, bonds=False, iterations=1)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the atoms and the box |
| `atoms` | (N,) bool or indices | | | the atoms to start from |
| `cutoff` | float64 | | Å | add the atoms closer than this to a selected atom |
| `num_neighbors` | int32 | | | add this many nearest neighbors of each selected atom |
| `bonds` | bool | `False` | | add the atoms that a bond of the [topology](topology.md) joins to a selected atom |
| `iterations` | int32 | 1 | | how many times the selection grows. Each time, the neighbors of all atoms selected so far are added. 0 leaves the selection as it is |

Give exactly one of `cutoff`, `num_neighbors` and `bonds`. With the first two, neighbors
are also found across periodic boundaries, as in a [neighbor list](neighbor.md).

## Results

The function returns a boolean mask with one value per atom, true for the original
selection and the added atoms.

With `num_neighbors`, an atom is added when it is among the nearest neighbors of a
selected atom. It is not enough that a selected atom is among its own nearest neighbors.
OVITO does the same.

## Errors

`expand_selection` raises
[`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter) when

- not exactly one of `cutoff`, `num_neighbors` and `bonds` is given;
- `iterations` is negative or not an integer;
- `atoms` is not a mask or indices of the system;
- [`NeighborList.build`](neighbor.md#building) refuses the cutoff or the number of
  neighbors.

It raises [`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty)
when `bonds` is set and the system has no bonds.

## See also

- OVITO's [expand
  selection](https://www.ovito.org/manual/reference/pipelines/modifiers/expand_selection.html)
  is the corresponding modifier.
- [Selecting and ordering atoms](selecting.md) describes how to make the first selection.
