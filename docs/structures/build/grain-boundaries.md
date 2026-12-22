# Grain boundaries

`build_bicrystal` puts two grains of a cubic crystal in a periodic box, with a chosen boundary
between them; `coincidence_boundaries` lists the boundaries about an axis at which the lattices
of the two grains coincide in part. [Grain boundary energy](../../properties/grain-boundary-energy.md)
finds the structure of lowest energy of a boundary.

```python
from mdapy.build import (
    GrainBoundary,
    build_bicrystal,
    build_crystal,
    coincidence_boundaries,
)

for boundary in coincidence_boundaries((0, 0, 1), max_sigma=13):
    print(boundary.sigma, round(boundary.angle, 2), boundary.plane, boundary.kind)
# 5 36.87 (3, 1, 0) symmetric tilt
# 5 53.13 (2, 1, 0) symmetric tilt
# 5 36.87 (0, 0, 1) twist
# 13 22.62 (5, 1, 0) symmetric tilt
# 13 67.38 (3, 2, 0) symmetric tilt
# 13 22.62 (0, 0, 1) twist

copper = build_crystal("fcc", 3.615, elements="Cu")
tilt = GrainBoundary((0, 0, 1), 5, (3, 1, 0))
bicrystal = build_bicrystal(copper, tilt, thickness=20, repeat=(2, 4))
bicrystal.table["grain"]  # 0 or 1, the grain of each atom
```

The boundary is normal to z. Seen along its axis, beside the two planes of atoms that meet at
a twist boundary, seen along z:

```python
import numpy as np
from mdapy.visualization import render, write_png

twist = GrainBoundary((0, 0, 1), 5, (0, 0, 1))
turned = build_bicrystal(copper, twist, thickness=20, repeat=(5, 5))
grain, z = np.asarray(turned["grain"]), turned["positions"][:, 2]
middle = (z[grain == 0].max() + z[grain == 1].min()) / 2
size = {"width": 600, "height": 600, "color": "grain", "colormap": "labels"}
from_the_side = render(bicrystal, view="right", **size)
from_above = render(
    turned, atoms=np.abs(z - middle) < 1.5, view="top", radius=0.6, box=False, **size
)
write_png("images/grain-boundaries.png", np.hstack([from_the_side, from_above]))
```

![A tilt and a twist boundary](images/grain-boundaries.png)

*Left: the symmetric tilt boundary Σ5 (310) of copper as built, before it relaxes, seen along
[001]. Right: the two planes of atoms that meet at the twist boundary Σ5 (001).*

## Which boundary

A `GrainBoundary` is given by the rotation from one grain to the other and by the plane:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `axis` | 3 int32 | | | the rotation axis [hkl], the same in both grains |
| `sigma` | int32 | | | one in `sigma` lattice sites belongs to both grains; odd, from 3 |
| `plane` | 3 int32 | | | the plane (hkl) of the boundary, in the axes of the first grain |
| `angle` | float64 | see below | degrees | the angle of the rotation, to 0.01 |

An axis and a `sigma` can have several angles. Without `angle`, the boundary is the symmetric one,
if the plane allows it, and else that of the smallest angle. It also has

| Attribute | Type | Meaning |
|---|---|---|
| `other_plane` | 3 int32 | the plane in the axes of the second grain |
| `kind` | str | `"symmetric tilt"` or `"asymmetric tilt"` with the axis in the plane, `"twist"` with the axis normal to it, else `"mixed"` |
| `rotation` | (3, 3) float64 | the direction v of the second grain is `rotation @ v` in the axes of the first |

`coincidence_boundaries(axis, *, max_sigma=30)` gives the symmetric tilt boundaries and the
twist boundaries of an axis as a tuple, by `sigma`, one of each set that the symmetry of the
cube makes alike. Asymmetric and mixed boundaries are not in the list; give them by their plane,
such as `GrainBoundary((0, 0, 1), 5, (1, 0, 0))`.

## Parameters

`build_bicrystal(crystal, boundary, *, thickness=30.0, repeat=(1, 1), translation=(0, 0), removed=0)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `crystal` | `System` | | | the cubic cell, its vectors along x, y and z, with any atoms in it: fcc, bcc, diamond, rock salt, an ordered alloy |
| `boundary` | `GrainBoundary` | | | the boundary |
| `thickness` | float64 | `30.0` | Å | the thickness of each grain, to a whole number of lattice planes |
| `repeat` | 2 int32 | `(1, 1)` | | periods of the boundary along the first two box vectors |
| `translation` | (2,) float64 | `(0, 0)` | Å | the shift of the second grain along x and y |
| `removed` | int32 | `0` | | atoms removed at each boundary: each time the closest two become one, halfway between them |

The other columns of the crystal, such as charges, are kept, and atoms that differ in them count
as different kinds. Forces, energies and virials, which `minimize` leaves on the atoms, are not.

## Results

The atoms have a `grain` column, 0 from z = 0 and 1 above it. The first two box vectors are the
shortest period of the boundary, the first along x; for a tilt boundary it is along the axis.

A periodic box holds two boundaries. With an inversion center in the crystal they are alike, for any
`translation`: the third box vector leans for this. Without one, as in zinc blende,
the two differ: they end in different atoms. Atoms are often very close at a boundary as built, so
relax it, with `minimize(system, calculator, cell="c")`, before anything else.

## Errors

They raise `InvalidParameter` for a `sigma` that is even or below 3, one that no rotation about
the axis has, an `angle` that is none of its own, an axis or a plane that is not three integers or
is zero, a crystal that is not a periodic cubic cell along x, y and z, a thickness that is not
positive, and `removed` for a crystal with several kinds of atoms or without an inversion center, or
in grains too thin for it. Hexagonal crystals are not supported.

## Definition

A rotation by $\theta$ about the axis $\mathbf u$ (integers without a common divisor) brings a
cubic lattice in part onto itself when

$$
\tan\frac{\theta}{2} = \frac{n}{m}\,|\mathbf u|
$$

with integers $m$ and $n$. The sites in common form the coincidence site lattice, and
$\Sigma$, the odd part of $m^2 + n^2 |\mathbf u|^2$, is the ratio of its cell to that of the
crystal ([Ranganathan 1966](../../reference/references.md#ranganathan1966)).

## See also

- [Grain boundary energy](../../properties/grain-boundary-energy.md).
- [Polycrystals and twins](polycrystals.md), for grains of any orientation.
