# Elastic strain

A crystal under load, or near a defect, has a strained lattice. The elastic strain of an
atom measures this: it compares the positions of the nearest neighbors with those in the
ideal crystal of given lattice constants. It needs no reference configuration, unlike the
[atomic strain](atomic-strain.md). It also leaves out the slip of dislocations, which
moves atoms without straining the lattice.

In MDAPY it is the class `ElasticStrain`. The example checks the strain of a squeezed
copper crystal, and then computes the strain field of two dissociated edge dislocations:

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import ElasticStrain
from mdapy.build import build_crystal, dislocation_quadrupole
from mdapy.visualization import render

# copper squeezed by 1 % along x: the strain of the deformation
cu = build_crystal("fcc", 3.615, elements="Cu", repeat=(5, 5, 5))
squeezed = cu.with_box(mp.Box(cu.box.matrix * [[0.99], [1], [1]]), scale_positions=True)
result = ElasticStrain("fcc", 3.615).compute(squeezed)
result.strain_tensor[0]  # (3, 3), -0.0102 along x
squeezed = squeezed.with_columns(
    result
)  # elastic_strain_structure, elastic_strain, elastic_volumetric_strain

# hcp magnesium of other constants than the ideal ratio
ElasticStrain("hcp", 3.21, c=5.21)

# two dissociated edge dislocations of copper in a periodic box, along their lines
dipole = dislocation_quadrupole("fcc edge", 3.615, (168.4, 121.4, 75.4), (14, 8, 3),
                                elements="Cu", dissociation=10)  # fmt: skip
strain = ElasticStrain("fcc", 3.615).compute(dipole)
render(dipole, "images/elastic-strain.png", color=strain.volumetric, colormap="coolwarm",
       value_range=(-0.02, 0.02), view="top", box=False, width=780, height=740, legend="volumetric strain")  # fmt: skip
```

![Volumetric elastic strain about two edge dislocations](images/elastic-strain.png)

*The volumetric elastic strain around two edge dislocations of opposite sign in copper,
seen along their lines. Each is split into two Shockley partials with a stacking fault
between them. The crystal is compressed (blue) between the two glide planes and stretched
(red) beyond them. The atoms of the faults and of the cores are not fcc and have no strain
(white).*

## Parameters

`ElasticStrain(crystal, a, c=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `crystal` | str | | | `"fcc"`, `"hcp"`, `"bcc"`, `"cubic_diamond"` or `"hexagonal_diamond"` |
| `a` | float64 | | Å | the lattice constant of the unstrained crystal: of the cubic cell, or a of the hexagonal cell |
| `c` | float64 | a √(8/3) | Å | the lattice constant c of the unstrained hexagonal cell; only for hcp and hexagonal diamond |

`compute(system, *, progress=None, cancel=None)` takes `progress` and `cancel` as [every
analysis](index.md#parameters) does. It finds the atoms of the crystal as the [dislocation
analysis](dislocations.md) does. That analysis also recognizes the atoms of stacking
faults, which have the hcp structure in an fcc crystal and the fcc structure in an hcp
crystal. The same holds for the two diamond structures. `structure` names them, but their
strain is zero, as for every atom outside the crystal.

The strain uses the 12 nearest neighbors in fcc and hcp and the 14 nearest in bcc. In the
diamond structures it uses the 4 nearest neighbors and the 3 other nearest neighbors of
each of them.

## Results

`compute` returns an `ElasticStrainResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `structure` | (N,) int8 | the structure of each atom, an index into `names`; written to the column `elastic_strain_structure` |
| `names`, `colors` | tuple of str, tuple of (3,) float64 | the names other, fcc, hcp, bcc, cubic_diamond and hexagonal_diamond, and their colors, which are those of [PTM](ptm.md) |
| `strain_tensor` | (N, 3, 3) float64 | the elastic strain $\varepsilon$ of each atom of the crystal in the spatial frame, zero for the other atoms; written to the column `elastic_strain` |
| `volumetric` | (N,) float64 | $\operatorname{tr}\varepsilon / 3$, zero for atoms that do not belong to the crystal; written to the column `elastic_volumetric_strain` |

MDAPY returns the strain in the spatial frame only, which is the default of OVITO. OVITO
can also compute the strain in the frame of the lattice, and the deformation gradient.
Both depend on which of the equivalent lattice frames it chooses for a crystal region.

The strains of the two programs agree, except where OVITO joins crystal regions across a
stacking fault of a hexagonal crystal. It stores the relation between them in single
precision, so the strains of those atoms differ by up to 1e-7.

## Errors

The constructor raises `InvalidParameter`

- when the crystal is unknown;
- when a lattice constant is not positive;
- when `c` is given for a cubic crystal.

`compute` raises it when the box is so short along a periodic direction that an atom has
its own periodic image among its neighbors. Replicate the system along that direction.

## Definition

The neighbors of an atom of the crystal are at the vectors $\mathbf d_k$, each to the
nearest periodic image. The structure identification orders them by the bonds between
them, which matches each to an ideal vector $\mathbf v_k$ of the crystal.

The ideal vectors are those of the cubic cell of constant $a$. For hcp and hexagonal
diamond they are those of the cubic crystal with the same nearest neighbor distance,
stretched along c by $(c/a)/\sqrt{8/3}$. The elastic deformation gradient $F$ minimizes
$\sum_k |\mathbf d_k - F \mathbf v_k|^2$:

$$
F = \Big(\sum_k \mathbf d_k \mathbf v_k^T\Big)\Big(\sum_k \mathbf v_k \mathbf v_k^T\Big)^{-1},
\qquad
\varepsilon = \tfrac{1}{2}\big(I - F^{-T} F^{-1}\big),
$$

where $I$ is the identity. This is the Euler–Almansi strain. It does not depend on the
orientation of the crystal, nor on which of its equivalent frames is used for the ideal
vectors.

## See also

- OVITO has the same analysis as [Elastic strain
  calculation](https://docs.ovito.org/reference/pipelines/modifiers/elastic_strain.html).
- [Atomic strain](atomic-strain.md) measures the strain against a reference configuration.

!!! quote "Please cite"
    [Stukowski and Arsenlis (2012)](../reference/references.md#stukowski2012elastic).
