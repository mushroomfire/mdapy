# Centro-symmetry parameter

The centro-symmetry parameter measures how far the neighbors of an atom are from forming
opposite pairs. In perfect fcc and bcc crystals every neighbor has another one opposite to
it, and the parameter is zero. It is large at surfaces, dislocation cores and stacking
faults, so it is a quick way to make these defects visible. In MDAPY it is the class
`CentroSymmetryParameter`:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.identify import CentroSymmetryParameter

# fcc copper of 4 x 4 x 4 cubic cells, with one atom missing
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(4, 4, 4))
system = crystal.filter(np.arange(len(crystal)) > 0)

result = CentroSymmetryParameter(num_neighbors=12).compute(system)
result.csp.max()  # Å^2, at the neighbors of the vacancy
system = system.with_columns(result)  # the column 'csp'
```

This example shows the stacking fault and the two partial dislocations of a relaxed edge
dislocation:

```python
from mdapy.build import build_crystal, edge_dislocation
from mdapy.calculators import EAM
from mdapy.simulation import minimize
from mdapy.visualization import render, write_png

cell = build_crystal(
    "fcc", 3.615, elements="Cu", orientation=[(1, -1, 0), (1, 1, -2), (1, 1, 1)]
)
edge = edge_dislocation(cell, (30, 6, 12))
relaxed = minimize(edge, EAM.zhou(["Cu"]), max_force=1e-3, max_steps=3000).system
csp = CentroSymmetryParameter().compute(relaxed).csp

z = relaxed["positions"][:, 2]
shown = (csp > 0.5) & (np.abs(z - z.mean()) < 15)  # not the free surfaces
write_png(
    "images/csp.png",
    render(relaxed, atoms=shown, color=csp, colormap="plasma", value_range=(0, 6),
           view="top", width=1000, height=500, legend="CSP (Å²)"),
)  # fmt: skip
```

![Centrosymmetry around a dissociated dislocation](images/csp.png)

*A relaxed edge dislocation in copper, seen from above its glide plane. Only atoms with a
parameter above 0.5 Å² are drawn. The stacking fault (yellow, 4.6 to 6.5 Å²) lies between
the cores of the two Shockley partials (purple, below 2 Å²).*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `num_neighbors` | int32 | 12 | | the number $N$ of nearest neighbors, an even number: 12 for fcc, 8 for bcc |

`compute(system, *, neighbors=None, progress=None, cancel=None)` takes the [arguments of
every analysis](index.md#parameters). If you pass a neighbor list, it must contain the
`num_neighbors` nearest neighbors of every atom.

## Results

`compute` returns a `CentroSymmetryResult`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `csp` | (N,) float64 | Å² | the parameter of each atom, also the column `csp` |

## Errors

The constructor raises `InvalidParameter` when `num_neighbors` is odd or smaller than 2.
`compute` raises it

- when the neighbor list does not belong to the system or does not contain the
  `num_neighbors` nearest neighbors of every atom;
- when the system has no periodic direction and no more atoms than `num_neighbors`.

## Definition

The $N$ nearest neighbors of an atom are at $\mathbf r_1, \dots, \mathbf r_N$ relative to
it. For every pair $(a, b)$ of them, MDAPY computes $|\mathbf r_a + \mathbf r_b|^2$, which
is zero for two opposite neighbors. The parameter is the sum of the $N/2$ smallest of
these values.

It is zero in perfect fcc and bcc. In ideal hcp with the lattice constant $a$, it is $a^2$
for the twelve nearest neighbors.

LAMMPS defines `compute centro/atom` in the same way. With this definition, one neighbor
can be part of two pairs.

## See also

- LAMMPS has the same analysis as
  [`compute centro/atom`](https://docs.lammps.org/compute_centro_atom.html).
- The [common neighbor parameter](cnp.md) needs a cutoff instead of a number of neighbors.

!!! quote "Please cite"
    [Kelchner et al. (1998)](../reference/references.md#kelchner1998).
