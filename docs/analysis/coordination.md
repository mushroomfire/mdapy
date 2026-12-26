# Coordination number

The coordination number of an atom is the number of its neighbors within a cutoff. It is
smaller at surfaces and defects than inside a crystal, and in an alloy the counts by
element show which elements prefer each other. In MDAPY it is the class
`CoordinationNumber`. It uses one cutoff for all atoms or a cutoff for each pair of
elements:

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import CoordinationNumber
from mdapy.build import build_crystal

# a CsCl-ordered CuZn crystal of 4 x 4 x 4 cubic cells
system = build_crystal("cscl", 2.95, elements=["Cu", "Zn"], repeat=(4, 4, 4))

result = CoordinationNumber(cutoff=3.2).compute(system)
result.coordination  # 14 for every atom: 8 unlike and 6 like neighbors
result.partial["Zn"]  # neighbors of element Zn
unlike = CoordinationNumber(cutoffs={("Cu", "Zn"): 2.7}).compute(system)
system = system.with_columns(result)  # coordination, coordination_Cu, ...
```

On a particle, the coordination number shows the facets, the edges and the corners:

```python
from mdapy.build import build_crystal
from mdapy.visualization import render

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(12, 12, 12))
center = crystal.box.matrix.diagonal() / 2
inside = np.linalg.norm(crystal["positions"] - center, axis=1) < 18.0
particle = crystal.filter(inside).with_box(mp.Box(12 * 3.615, pbc=False))

coordination = CoordinationNumber(cutoff=3.0).compute(particle).coordination
render(particle, "images/coordination.png", color=coordination, colormap="labels",
       box=False, width=800, height=700, legend="coordination")  # fmt: skip
```

![Coordination of a copper particle](images/coordination.png)

*A sphere of 18 Å radius cut from copper, with one color for each number of neighbors.
Atoms inside have 12 neighbors, atoms on the (111) facets 9 and atoms on the (100)
facets 8. Atoms at the edges and corners have 5 to 7. Those with 10 or 11 lie just below
the surface or next to a step.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `cutoff` | float64 | `None` | Å | neighbors are closer than it |
| `cutoffs` | dict of (str, str) to float64 | `None` | Å | instead of `cutoff`, a cutoff for each pair of elements `(a, b)`, in either order; pairs not given are never neighbors |

`compute(system, *, neighbors=None, progress=None, cancel=None)` takes the [arguments of
every analysis](index.md#parameters). If you pass a neighbor list, its cutoff must be at
least the largest cutoff of the analysis. The counts by element and `cutoffs` need an
`element` column.

## Results

`compute` returns a `CoordinationResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `coordination` | (N,) int64 | the number of neighbors of each atom; its column `coordination` |
| `partial` | dict of str to (N,) int64 | the number of neighbors of each element, by element; columns `coordination_<element>` |

## Errors

The constructor raises `InvalidParameter`

- when you give neither `cutoff` nor `cutoffs`, or both;
- when a cutoff is not positive;
- when `cutoffs` is empty or contains an unknown element.

`compute` raises `InvalidParameter` when the neighbor list does not fit, and
`MissingProperty` when you use `cutoffs` and the system has no `element` column.

## Definition

The neighbors of an atom are the other atoms, and the periodic images of all atoms, that
are closer than the cutoff. With `cutoffs`, the cutoff is that of the two elements.

## See also

- OVITO has the same count in its [Coordination
  analysis](https://docs.ovito.org/reference/pipelines/modifiers/coordination_analysis.html).
- LAMMPS has it as
  [`compute coord/atom`](https://docs.lammps.org/compute_coord_atom.html).
