# A gradient polycrystal

In a gradient polycrystal, the grain size changes along one direction, as in a metal whose
surface was deformed. You list the grain sizes along a box vector, and
[`gradient_seeds`](../structures/build/polycrystals.md#gradient-polycrystals) places the
seeds for [`build_polycrystal`](../structures/build/polycrystals.md) accordingly. One list
can describe any profile.

This page first builds three profiles in columnar copper, where the grains are easy to
see, and then one that fills a three-dimensional box.

## Three profiles

Each pair in `sizes` is a position along the box vector, as a fraction from 0 to 1, and
the grain size there in Å. Between these positions, the size changes linearly. Two pairs
describe a gradient from one side. Three pairs describe fine grains on both sides and
coarse ones in the middle, and each side can have its own gradient.

The columns run along [110]. About this axis, few pairs of grains differ by only a small
angle, so you can see nearly every boundary:

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal, build_polycrystal, gradient_seeds
from mdapy.identify import CommonNeighborAnalysis
from mdapy.visualization import render, write_png

rows = build_crystal(
    "fcc", 3.615, elements="Cu", orientation=[(0, 0, 1), (1, -1, 0), (1, 1, 0)]
)
box = mp.Box([400.0, 120.0, 1.0])
profiles = {
    "one side": [(0, 15), (1, 60)],
    "both sides": [(0, 15), (0.5, 60), (1, 15)],
    "two gradients": [(0, 15), (0.25, 60), (1, 30)],
}
pictures = []
for sizes in profiles.values():
    seeds = gradient_seeds(box, sizes, axis="x", columns="z", seed=1)
    grains = build_polycrystal(rows, box, seeds, seed=1)
    cna = CommonNeighborAnalysis().compute(grains)
    pictures.append(
        render(grains, color=cna, view="top", box=False, width=1200, height=380)
    )
write_png("images/gradient-polycrystals.png", np.vstack(pictures))
```

![Three gradient polycrystals](images/gradient-polycrystals.png)

*Columnar copper: fcc atoms, which fill the grains, in blue, the atoms of the boundaries
in white, and a few hcp atoms in red. Top: the grains grow from the left to the right.
Middle: fine grains on both sides and coarse ones in the middle. Bottom: a steep gradient
on the left and a gentle one on the right, with different grain sizes at the two ends.*

## In three dimensions

Without `columns`, the seeds fill the whole box. The grain size is then the diameter of a
sphere with the volume of the grain, whereas in columns it is the diameter of a circle
with the same area:

```python
copper = build_crystal("fcc", 3.615, elements="Cu")
box = mp.Box([80.0, 80.0, 240.0])
seeds = gradient_seeds(box, [(0, 20), (0.5, 50), (1, 20)], seed=1)
graded = build_polycrystal(copper, box, seeds, seed=1)
len(seeds), len(graded)  # 103 grains, 122207 atoms
cna = CommonNeighborAnalysis().compute(graded)
render(
    graded,
    "images/gradient-3d.png",
    atoms=cna.structure != 1,
    color="white",
    view=(0.25, -1.0, 0.25),
    up=(1.0, 0.0, 0.0),
    width=1200,
    height=500,
)
```

![The boundaries of a gradient polycrystal](images/gradient-3d.png)

*Only the atoms at the grain boundaries, with z to the right. The boundaries are dense at
both ends, where the grain size is 20 Å, and sparse in the middle, where it is 50 Å.*

## Free surfaces

The box of a polycrystal is periodic, so the grains at one end meet those at the other
end. If the profile has the same size at both ends, this does no harm. Otherwise there is
a boundary between fine and coarse grains. To get free surfaces instead, open the box
along the gradient:

```python
surfaces = graded.with_box(mp.Box(graded.box.matrix, pbc=(True, True, False)))
```

## See also

- [Polycrystals and twins](../structures/build/polycrystals.md).
- [Common neighbor analysis](../analysis/cna.md) and
  [Rendering](../analysis/visualization/rendering.md).

Next: [A polycrystal of graphene](graphene-polycrystal.md).
