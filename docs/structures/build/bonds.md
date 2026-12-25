# Creating bonds

`create_bonds` creates bonds between atoms that are close to each other and stores them in
the topology of the system, like OVITO's create bonds modifier. You can give a cutoff, or
let MDAPY find the covalent bonds from the radii of the elements. The [bond length
distribution](../../analysis/bond-lengths.md) then measures these bonds, a LAMMPS data
file stores them, and `render(..., bonds="topology")` draws them.

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.transform import create_bonds

silicon = create_bonds(
    build_crystal("diamond", 5.431, elements="Si", repeat=(2, 2, 2)), 2.6
)
len(silicon.topology.bonds)  # 4 bonds of 2.35 Å for each atom, each pair once

ethanol = mp.System(
    [[0.0, 0.0, 0.0], [1.52, 0.0, 0.0], [2.0, 1.35, 0.0], [2.95, 1.30, 0.0],
     [-0.38, 1.02, 0.0], [-0.38, -0.51, 0.88], [-0.38, -0.51, -0.88],
     [1.90, -0.52, 0.89], [1.90, -0.52, -0.89]],
    mp.Box(20.0, pbc=False),
    elements=["C", "C", "O", "H", "H", "H", "H", "H", "H"],
)  # fmt: skip
ethanol = create_bonds(ethanol, "covalent")  # 8 bonds
```

This draws the bonds of both systems:

```python
from mdapy.visualization import render, write_png

write_png(
    "images/bonds.png",
    np.hstack(
        [
            render(silicon, bonds="topology", radius=0.5, bond_radius=0.2,
                   view="iso", width=400, height=400),
            render(ethanol, bonds="topology", representation="ball_and_stick",
                   box=False, view=(0.35, 0.5, -1.0), style="shiny", samples=8,
                   width=400, height=400, legend=True),
        ]
    ),
)  # fmt: skip
```

![Bonds of silicon and of ethanol](images/bonds.png)

*Left: silicon with bonds up to 2.6 Å. Bonds across the periodic boundaries are drawn up
to the box. Right: the covalent bonds of ethanol.*

## Parameters

`create_bonds(system, cutoff)`

| Name | Type | Unit | Meaning |
|---|---|---|---|
| `system` | `System` | | the atoms |
| `cutoff` | float64 or `"covalent"` | Å | atoms closer than this distance are bonded, also across periodic boundaries. With `"covalent"`, atoms are bonded if they are closer than the sum of their covalent radii plus 0.45 Å, as in [`covalent_bonds`](../../analysis/visualization/rendering.md#molecules) |

## Results

`create_bonds` returns the system with the new bonds in its topology. Bonds it already had
are replaced, while its angles, dihedrals and impropers are kept.

Each pair of atoms appears once, with the lower index first. This is also true in a small
box, where several periodic images of the same pair can be close. An atom is never bonded
to its own image.

## Errors

`create_bonds` raises `InvalidParameter` when `cutoff` is neither positive nor
`"covalent"`, or when covalent bonds are asked for and the system has no `element` column.

## See also

- [Topology](../topology.md) describes how bonds are stored.
- OVITO [Create
  bonds](https://docs.ovito.org/reference/pipelines/modifiers/create_bonds.html) is the
  corresponding modifier.
