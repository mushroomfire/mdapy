# A polycrystal of fcc and bcc grains

This page builds a nanocomposite of copper (fcc) and tantalum (bcc) grains. It then
removes the atoms that are too close where the phases meet, and checks each grain with
common neighbor analysis.

`build_polycrystal` fills every grain with the same crystal. To get grains of two phases,
build the polycrystal twice with the same seeds and orientations, once from each crystal.
Both polycrystals then have the same grains, and you can take each grain from either of
them.

## The same grains twice

```python
import numpy as np
import polars as pl
import mdapy as mp
from mdapy.build import build_crystal, build_polycrystal, random_rotations

box = mp.Box(100.0)
grains = 8
seeds = np.random.default_rng(7).random((grains, 3)) * 100.0
rotations = random_rotations(grains, seed=8)

copper = build_crystal("fcc", 3.615, elements="Cu")
tantalum = build_crystal("bcc", 3.303, elements="Ta")
fcc = build_polycrystal(copper, box, seeds, orientations=rotations)
bcc = build_polycrystal(tantalum, box, seeds, orientations=rotations)
```

Both polycrystals have a `grain` column, numbered in the order of the seeds. Take grains 0
to 3 from the copper polycrystal and the others from the tantalum one, and join the two
tables:

```python
in_copper = [0, 1, 2, 3]
table = pl.concat(
    [
        fcc.table.filter(pl.col("grain").is_in(in_copper)),
        bcc.table.filter(~pl.col("grain").is_in(in_copper)),
    ]
)
composite = mp.System(table=table, box=fcc.box)
```

## Atoms too close

Within each polycrystal, `build_polycrystal` has already removed atoms of neighboring
grains that were too close. The two crystals, however, were built separately, so atoms can
overlap where a copper grain meets a tantalum grain.
[`find_overlapping`](../structures/overlapping.md) selects as few atoms as possible to
remove, so that no two atoms stay closer than a given distance. Here this distance is 0.7
times the nearest distance of copper, as in `build_polycrystal`:

```python
from mdapy.neighbor import find_overlapping

too_close = find_overlapping(composite, 0.7 * 3.615 / np.sqrt(2))
composite = composite.filter(~too_close)
too_close.sum(), len(composite)  # 672 atoms removed, 66 678 left
```

## The structure of each grain

Common neighbor analysis distinguishes fcc from bcc. Add its result as a column and count
the structures in each grain with polars:

```python
from mdapy.identify import CommonNeighborAnalysis

cna = CommonNeighborAnalysis().compute(composite)
labelled = composite.with_columns(cna)
counts = (
    labelled.table.group_by("grain", "element")
    .agg(
        atoms=pl.len(),
        fcc=(pl.col("cna_structure") == 1).mean(),
        bcc=(pl.col("cna_structure") == 3).mean(),
    )
    .sort("grain")
)
print(counts)
```

About 70 % of the atoms in the copper grains are fcc, and about 70 % of those in the
tantalum grains are bcc. The rest are atoms at the boundaries, whose neighbors fit neither
structure.

## A picture

Color the atoms by structure, and draw only half of the box to see inside:

```python
from mdapy.visualization import render

front = composite["positions"][:, 0] < 50.0
render(
    composite,
    "images/composite.png",
    atoms=front,
    color=cna,
    width=1200,
    height=900,
    legend=True,
)
render(
    composite,
    "images/composite-elements.png",
    atoms=front,
    width=1200,
    height=900,
    legend=True,
)
```

| By structure: fcc blue, bcc amber, others white | By element |
|---|---|
| ![Grains colored by structure](images/composite.png) | ![Grains colored by element](images/composite-elements.png) |

Before you use the composite in a simulation, relax it with a potential made for both
elements ([Energy minimization](../simulation/minimize.md)). The boundaries between the
phases then rearrange, and how much they do depends strongly on the potential.

## See also

- [Polycrystals and twins](../structures/build/polycrystals.md) and [Overlapping
  atoms](../structures/overlapping.md).
- [Energy minimization](../simulation/minimize.md) and [Common neighbor
  analysis](../analysis/cna.md).
- [Rendering](../analysis/visualization/rendering.md).

Next: [Columnar grains on a hexagonal pattern](columnar-polycrystal.md).
