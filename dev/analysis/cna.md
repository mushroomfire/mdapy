# Common neighbor analysis

Common neighbor analysis (CNA) tells you which crystal structure surrounds each atom: fcc,
hcp, bcc, icosahedral, or none of these ("other"). It is the usual first step to find
grains, grain boundaries, stacking faults and other defects in a metal. In MDAPY it is the
class `CommonNeighborAnalysis`, and in most cases it needs no parameter:

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.identify import CommonNeighborAnalysis

# fcc copper of 4 x 4 x 4 cubic cells
a = 3.615
system = build_crystal("fcc", a, elements="Cu", repeat=(4, 4, 4))

result = CommonNeighborAnalysis().compute(system)  # adaptive
result.counts()  # {'other': 0, 'fcc': 256, 'hcp': 0, 'bcc': 0, 'ico': 0}
system = system.with_columns(result)  # the column cna_structure

fixed = CommonNeighborAnalysis(cutoff=0.854 * a).compute(system)  # conventional
```

In a polycrystal, the atoms that are not fcc show where the grain boundaries are. This
example draws all atoms, and beside them only those that are not fcc:

```python
from mdapy.build import build_crystal, build_polycrystal
from mdapy.visualization import render, write_png

copper = build_crystal("fcc", 3.615, elements="Cu")
grains = build_polycrystal(copper, mp.Box(60.0), 6, seed=4)
structures = CommonNeighborAnalysis().compute(grains)
whole = render(grains, color=structures, width=600, height=600, legend=True)
fcc = structures.structure == 1
boundaries = render(
    grains, atoms=~fcc, color=structures, width=600, height=600, legend=True
)
write_png("images/cna.png", np.hstack([whole, boundaries]))
```

![Common neighbor analysis of a polycrystal](images/cna.png)

*A copper polycrystal of six grains, not yet relaxed. Left: all atoms, with fcc in blue and
other in white. Right: the same without the fcc atoms, so that only the network of grain
boundaries is left.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `cutoff` | float64 | `None` | Å | the distance up to which two atoms count as neighbors. Without it, each atom gets a cutoff of its own (adaptive analysis) |

Leave `cutoff` out unless you want to compare with a program that uses a fixed one. The
adaptive analysis also works for strained or hot crystals and for any lattice constant. If
you do give a cutoff, place it between two shells of neighbors, for a lattice constant $a$
at

- $0.854\,a$ for fcc, between the first and the second shell;
- $1.207\,a$ for bcc, between the second and the third shell.

`compute(system, *, neighbors=None, progress=None, cancel=None)` takes the [arguments of
every analysis](index.md#parameters). If you pass a neighbor list, it must reach the cutoff
or, without a cutoff, contain the 14 nearest neighbors of every atom.

## Results

`compute` returns a [`StructureResult`](index.md#results). Its `structure` holds one of
these numbers for each atom:

| Index | Name | Default color |
|---|---|---|
| 0 | `other` | white |
| 1 | `fcc` | light blue |
| 2 | `hcp` | red |
| 3 | `bcc` | amber |
| 4 | `ico` | green |

## Errors

The constructor raises `InvalidParameter` when the cutoff is not positive, and `compute`
raises it when the neighbor list does not belong to the system or is too short.

## Definition

The analysis looks at how the neighbors of an atom are bonded to each other. Two atoms are
bonded when they are closer than the cutoff. Each bond from the atom to one of its neighbors
gets a signature of three numbers:

1. how many neighbors the two atoms have in common;
2. how many bonds there are among these common neighbors;
3. how many bonds are in the largest group of these bonds that are connected.

The signatures of all bonds of the atom decide its structure:

| Structure | Neighbors | Signatures |
|---|---:|---|
| fcc | 12 | 12 × (4, 2, 1) |
| hcp | 12 | 6 × (4, 2, 1) and 6 × (4, 2, 2) |
| icosahedral | 12 | 12 × (5, 5, 5) |
| bcc | 14 | 8 × (6, 6, 6) and 6 × (4, 4, 4) |

Any other atom is `other`.

**With `cutoff`**, the conventional analysis, the neighbors are all atoms closer than the
cutoff. There must be exactly 12 or 14 of them, or the atom is `other`.

**Without `cutoff`**, the adaptive analysis, each atom gets a cutoff from the distances to
its nearest neighbors. MDAPY first tests for fcc, hcp and icosahedral order. It takes the
12 nearest neighbors, at the distances $r_1 \le \dots \le r_{12}$, and the cutoff

$$
r_c = \frac{1 + \sqrt 2}{2}\, \frac{1}{12} \sum_{j=1}^{12} r_j ,
$$

which lies halfway between the first and the second shell of fcc. If the atom has none of
these structures, MDAPY tests for bcc with the 14 nearest neighbors, which are the first two
shells of bcc, and the cutoff

$$
r_c = 1.207\, \frac{1}{14}
\Big(\frac{2}{\sqrt 3} \sum_{j=1}^{8} r_j + \sum_{j=9}^{14} r_j\Big).
$$

The factor of 1.207 is $(1 + \sqrt 2)/2$ rounded, as in OVITO. In both tests, two of the
12 or 14 neighbors are bonded when they are no farther apart than $r_c$. The distance of
the neighbors from the atom itself is not tested.

A small cluster, with fewer than 15 atoms and no periodic direction, does not have 14
neighbors for each atom. The adaptive analysis then uses all the other atoms.

## See also

- LAMMPS [`compute cna/atom`](https://docs.lammps.org/compute_cna_atom.html)
  is the conventional analysis.

!!! quote "Please cite"
    [Honeycutt and Andersen (1987)](../reference/references.md#honeycutt1987) and [Faken and Jónsson (1994)](../reference/references.md#faken1994). For the adaptive analysis, cite also [Stukowski (2012)](../reference/references.md#stukowski2012).
