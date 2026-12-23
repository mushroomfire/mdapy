# Grain boundaries

`build_bicrystal` puts two grains of a cubic or a hexagonal crystal in a periodic box, with a chosen
boundary between them; `coincidence_boundaries` lists the boundaries of cubic crystals about an axis
at which the lattices of the two grains coincide in part, and `TwinBoundary` names those of hexagonal ones. [Grain boundary energy](../../properties/grain-boundary-energy.md)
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

## Twins of hexagonal crystals

In a hexagonal crystal such as magnesium, titanium or zirconium, a `TwinBoundary` is given by its plane
alone, (hkil): the grains are mirror images of each other in it.

```python
from mdapy.build import TwinBoundary

magnesium = build_crystal("hcp", 3.209, c=5.211, elements="Mg")
planes = [(1, 0, -1, 2), (1, 1, -2, 1), (1, 0, -1, 1), (1, 1, -2, 2)]
size = {"width": 400, "height": 500, "color": "grain", "colormap": "labels"}
write_png(
    "images/twin-boundaries.png",
    np.hstack(
        [
            render(
                build_bicrystal(
                    magnesium, TwinBoundary(p), thickness=15, repeat=(2, 3)
                ),
                view="right",
                **size,
            )
            for p in planes
        ]
    ),
)
```

![The four twins of magnesium](images/twin-boundaries.png)

*The twin boundaries {10-12}, {11-21}, {10-11} and {11-22} of magnesium as built, seen along the
direction that both grains share.*

The plane is any but those in which the crystal is its own mirror image: (0001), {10-10} and {11-20}. It
fits both grains whatever the ratio c/a, so neither is strained. With l = 0 the boundary is a symmetric tilt
boundary about [0001], such as (2, 1, -3, 0). The crystal needs an inversion center, which wurtzite has not. Twist and asymmetric boundaries of hexagonal
crystals are not supported, nor are twins whose plane has irrational indices.

## Which boundary of a cubic crystal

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
| `crystal` | `System` | | | the cell with any atoms in it: a cubic one, its vectors along x, y and z (fcc, bcc, diamond, rock salt, an ordered alloy), or for a `TwinBoundary` a hexagonal one as `build_crystal` makes it, a along x and c along z |
| `boundary` | `GrainBoundary` or `TwinBoundary` | | | the boundary |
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
is zero, a twin plane without four indices or with h + k + i not zero, one in which the crystal is its
own mirror image, a crystal without an inversion center for a `TwinBoundary`, a crystal that is not the periodic cubic or hexagonal cell the boundary needs, a thickness that is not
positive, and `removed` for a crystal with several kinds of atoms or without an inversion center, or
in grains too thin for it.

## Definition

A rotation by $\theta$ about the axis $\mathbf u$ (integers without a common divisor) brings a
cubic lattice in part onto itself when

$$
\tan\frac{\theta}{2} = \frac{n}{m}\,|\mathbf u|
$$

with integers $m$ and $n$. The sites in common form the coincidence site lattice, and
$\Sigma$, the odd part of $m^2 + n^2 |\mathbf u|^2$, is the ratio of its cell to that of the
crystal ([Ranganathan 1966](../../reference/references.md#ranganathan1966)).

In a hexagonal crystal the second grain is the first turned by 180° about the normal of the plane. As the
crystal has inversion centers, this is its mirror image in the plane, and every lattice vector in the
plane is one of both grains, whatever the ratio c/a.

## See also

- [Grain boundary energy](../../properties/grain-boundary-energy.md).
- [Polycrystals and twins](polycrystals.md), for grains of any orientation.
