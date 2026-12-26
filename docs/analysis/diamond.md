# Diamond structure

The diamond structure analysis tells cubic diamond from hexagonal diamond (lonsdaleite) in
silicon, germanium, carbon and other tetrahedrally bonded crystals. [Common neighbor
analysis](cna.md) cannot do this, because the four nearest neighbors of an atom form the
same tetrahedron in both structures. The two differ only in their second neighbors, which
this analysis looks at. In MDAPY it is the class `DiamondStructure`:

```python
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.identify import DiamondStructure

# cubic diamond silicon of 3 x 3 x 3 cells
system = build_crystal("diamond", 5.431, elements="Si", repeat=(3, 3, 3))

result = DiamondStructure().compute(system)
result.counts()["cubic_diamond"]  # 216
```

This example analyzes a polycrystal of silicon:

```python
from mdapy.build import build_crystal, build_polycrystal
from mdapy.visualization import render

grains = build_polycrystal(
    build_crystal("diamond", 5.431, elements="Si"), mp.Box(60.0), 6, seed=4
)
structures = DiamondStructure().compute(grains)
render(
    grains, "images/diamond.png", color=structures, width=1100, height=640, legend=True
)
```

![Diamond structure analysis of a silicon polycrystal](images/diamond.png)

*Six grains of silicon, not yet relaxed. Cubic diamond is teal, and its first and second
neighbors have two lighter tones. An atom is cubic diamond only if its second neighbors
are in order too. The boundary atoms next to a grain therefore count as first or second
neighbors, and the rest of the boundary is other (white).*

## Parameters

`DiamondStructure()` has no parameters.

`compute(system, *, neighbors=None, progress=None, cancel=None)` takes the [arguments of
every analysis](index.md#parameters). If you pass a neighbor list, it must contain the 4
nearest neighbors of every atom.

## Results

`compute` returns a [`StructureResult`](index.md#results) with these types, numbered as in
OVITO:

| Index | Name | Default color |
|---|---|---|
| 0 | `other` | white |
| 1 | `cubic_diamond` | teal |
| 2 | `cubic_diamond_first_neighbor` | light teal |
| 3 | `cubic_diamond_second_neighbor` | pale teal |
| 4 | `hexagonal_diamond` | orange |
| 5 | `hexagonal_diamond_first_neighbor` | light orange |
| 6 | `hexagonal_diamond_second_neighbor` | pale orange |

The column is `diamond_structure`.

## Errors

`compute` raises `InvalidParameter`

- when the neighbor list does not belong to the system or does not contain the 4 nearest
  neighbors of every atom;
- when the system has no periodic direction and fewer than 5 atoms.

## Definition

The first neighbors of an atom are its 4 nearest. Each of them has 4 nearest neighbors of
its own. One of these must be the atom itself, otherwise the atom is `other`. The
remaining three of each first neighbor are the 12 second neighbors of the atom. They form
an fcc shell in cubic diamond and an hcp shell in hexagonal diamond.

Common neighbor analysis of these 12 atoms decides the structure, with a cutoff of
$\frac{1+\sqrt 2}{2}$ times their mean distance. If they are fcc, the atom is
`cubic_diamond`. If they are hcp, it is `hexagonal_diamond`.

Two more passes mark the surroundings of the diamond atoms:

1. An atom that is still `other` and is one of the 4 nearest neighbors of a diamond atom
   becomes a first neighbor, cubic or hexagonal like that atom.
2. An atom that is still `other` and is one of the 4 nearest neighbors of a first neighbor
   becomes a second neighbor of the same kind.

Both passes go through the atoms in the order of the system. If an atom can be reached
from cubic and from hexagonal diamond, the first atom that reaches it decides.

!!! quote "Please cite"
    [Maras et al. (2016)](../reference/references.md#maras2016).
