# Common neighbor parameter

The common neighbor parameter (CNP) measures how symmetrically the common neighbors of an
atom and each of its neighbors are arranged. It is zero in perfect fcc, bcc and diamond,
and large at defects and surfaces. In MDAPY it is the class `CommonNeighborParameter`:

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.identify import CommonNeighborParameter

# fcc copper of 4 x 4 x 4 cubic cells, with one atom missing
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(4, 4, 4))
system = crystal.filter(np.arange(len(crystal)) > 0)

result = CommonNeighborParameter(cutoff=3.0).compute(system)
result.cnp.max()  # Å^2, at the neighbors of the vacancy
system = system.with_columns(result)  # the column 'cnp'
```

This example colors a polycrystal by the parameter. The crystal is cut in half to show the
boundaries inside:

```python
from mdapy.build import build_crystal, build_polycrystal
from mdapy.visualization import render

grains = build_polycrystal(
    build_crystal("fcc", 3.615, elements="Cu"), mp.Box(50.0), 5, seed=4
)
cnp = CommonNeighborParameter(cutoff=3.08).compute(grains).cnp
render(grains, "images/cnp.png", atoms=grains["positions"][:, 0] < 25, color=cnp,
       colormap="plasma", value_range=(0, 20), width=800, height=600, legend="CNP (Å²)")  # fmt: skip
```

![Common neighbor parameter of a polycrystal](images/cnp.png)

*Half of a copper polycrystal of five grains, colored by the common neighbor parameter. It
is zero inside the grains (dark blue) and reaches 20 Å² and more at the boundaries.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `cutoff` | float64 | | Å | the distance up to which two atoms count as neighbors |

Place the cutoff between two shells of neighbors, as for [common neighbor
analysis](cna.md#parameters).

`compute(system, *, neighbors=None, progress=None, cancel=None)` takes the [arguments of
every analysis](index.md#parameters). If you pass a neighbor list, it must reach the
cutoff.

## Results

`compute` returns a `CommonNeighborParameterResult`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `cnp` | (N,) float64 | Å² | the parameter of each atom, also the column `cnp`; NaN for an atom without neighbors |

## Errors

The constructor raises `InvalidParameter` when the cutoff is not positive, and `compute`
raises it when the neighbor list does not belong to the system or is too short.

## Definition

The atom $i$ has $N_i$ neighbors $j$ within the cutoff. The common neighbors $k$ of $i$
and $j$ are the atoms that are closer than the cutoff to both. With
$\mathbf r_{ik} = \mathbf x_i - \mathbf x_k$, the parameter is

$$
Q_i = \frac{1}{N_i} \sum_{j} \Bigl| \sum_{k} (\mathbf r_{ik} + \mathbf r_{jk}) \Bigr|^2 .
$$

It is zero in perfect fcc, bcc and diamond. In ideal hcp with the lattice constant $a$, it
is $2a^2/3$ when the cutoff lies between the first and the second shell.

## See also

- The [centro-symmetry parameter](csp.md) needs a number of neighbors instead of a cutoff.

!!! quote "Please cite"
    [Tsuzuki et al. (2007)](../reference/references.md#tsuzuki2007).
