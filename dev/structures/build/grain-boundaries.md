# Grain boundaries

`build_bicrystal` builds a periodic box with two grains of a cubic or hexagonal crystal
and a chosen boundary between them. There are two ways to choose the boundary:

- **Cubic crystals.** `GrainBoundary` describes a boundary at which part of the lattice
  sites of the two grains coincide. `coincidence_boundaries` lists such boundaries for a
  rotation axis.
- **Hexagonal crystals.** `TwinBoundary` describes a twin boundary by its plane.

The atoms are placed as in two perfect crystals. To find the structure of lowest energy,
see [Grain boundary energy](../../properties/grain-boundary-energy.md).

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

The boundary is normal to z. The next example draws this tilt boundary from the side,
along its rotation axis. It also builds a twist boundary and draws the two planes of atoms
that meet there, seen along z:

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

A `TwinBoundary` takes the four indices of its plane. All planes are possible except
(0001), {10-10} and {11-20}, in which the crystal is its own mirror image. The plane fits
both grains at any ratio c/a, so neither grain is strained. If l = 0, the boundary is a
symmetric tilt boundary about [0001], for example (2, 1, -3, 0).

The crystal needs an inversion center, which wurtzite does not have. Twist boundaries and
asymmetric boundaries of hexagonal crystals are not supported, and neither are twins whose
plane has irrational indices.

## Which boundary of a cubic crystal

A `GrainBoundary` is given by the rotation from one grain to the other and by the plane of
the boundary:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `axis` | 3 int32 | | | the rotation axis [hkl], the same in both grains |
| `sigma` | int32 | | | one in `sigma` lattice sites belongs to both grains; odd, from 3 |
| `plane` | 3 int32 | | | the plane (hkl) of the boundary, in the axes of the first grain |
| `angle` | float64 | see below | degrees | the angle of the rotation, to 0.01 |

One axis and one `sigma` can allow several angles. If you do not give `angle`, MDAPY takes
the angle that makes the boundary symmetric. If the plane allows no symmetric boundary, it
takes the smallest angle.

A `GrainBoundary` also has these attributes:

| Attribute | Type | Meaning |
|---|---|---|
| `other_plane` | 3 int32 | the plane in the axes of the second grain |
| `kind` | str | `"symmetric tilt"` or `"asymmetric tilt"` with the axis in the plane, `"twist"` with the axis normal to it, else `"mixed"` |
| `rotation` | (3, 3) float64 | the direction v of the second grain is `rotation @ v` in the axes of the first |

`coincidence_boundaries(axis, *, max_sigma=30)` returns a tuple with the symmetric tilt
boundaries and the twist boundaries about an axis, ordered by `sigma`. If the symmetry of
the cube makes several boundaries equivalent, the list contains one of them. Asymmetric
and mixed boundaries are not listed. To build one, give its plane, for example
`GrainBoundary((0, 0, 1), 5, (1, 0, 0))`.

## Parameters

`build_bicrystal(crystal, boundary, *, thickness=30.0, repeat=(1, 1), translation=(0, 0), removed=0)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `crystal` | `System` | | | the periodic unit cell, with any atoms in it. For a `GrainBoundary` it is cubic, with its vectors along x, y and z, for example fcc, bcc, diamond, rock salt or an ordered alloy. For a `TwinBoundary` it is hexagonal, as `build_crystal` makes it, with a along x and c along z |
| `boundary` | `GrainBoundary` or `TwinBoundary` | | | the boundary |
| `thickness` | float64 | `30.0` | Å | the thickness of each grain, rounded to a whole number of lattice planes |
| `repeat` | 2 int32 | `(1, 1)` | | the number of periods of the boundary along the first two box vectors |
| `translation` | (2,) float64 | `(0, 0)` | Å | the shift of the second grain along x and y |
| `removed` | int32 | `0` | | the number of atoms to remove at each boundary. Each time, the two closest atoms are replaced by one halfway between them |

## Results

The atoms have a `grain` column. It is 0 for the first grain, which starts at z = 0, and 1
for the second grain above it.

**Box.** The first two box vectors span the shortest period of the boundary, times
`repeat`. The first is along x. In a tilt boundary it is along the rotation axis if the
period along the axis is one of the two shortest, as for [001] and [110].

**The second boundary.** Because the box is periodic, it contains two boundaries. If the
crystal has an inversion center, the two are equivalent for any `translation`; the third
box vector is tilted to make them so. Without an inversion center, as in zinc blende, the
two boundaries are in general different. At some of them, one boundary even joins like
atoms of one element and the other those of the other element.

**Other columns.** The bicrystal keeps the element, mass, type, charge and similar columns
of the crystal. Atoms that differ in them count as different kinds of atoms. It does not
keep `id`, `molecule`, `image`, the velocities, or the forces, energies and virials that
`minimize` leaves on the atoms.

**Relaxation.** Atoms are often very close to each other at a boundary as built. Relax the
boundary first, with `minimize(system, calculator, cell="c")`, before you compute anything
else.

## Errors

These functions and classes raise `InvalidParameter` in the following cases.

For a `GrainBoundary`:

- `sigma` is even or below 3, or no rotation about the axis has this `sigma`;
- `angle` is not one of the angles of this `sigma`;
- the axis or the plane is not three integers, or is zero.

For a `TwinBoundary`:

- the plane is not four integers, or h + k + i is not zero;
- the crystal is its own mirror image in the plane.

For `build_bicrystal`:

- the crystal is not the periodic cubic or hexagonal cell that the boundary needs;
- the crystal has no inversion center, but the boundary is a `TwinBoundary`;
- `thickness` is not positive, `repeat` is not two positive integers, or `translation` is
  not two numbers;
- `removed` is negative, or so large that no atoms are left near the boundaries;
- `removed` is used for a crystal with several kinds of atoms, for a crystal without an
  inversion center, or for grains that are too thin.

## Definition

Take a rotation by $\theta$ about the axis $\mathbf u$, whose three integers have no
common divisor. It brings part of a cubic lattice onto itself when

$$
\tan\frac{\theta}{2} = \frac{n}{m}\,|\mathbf u|
$$

where the integers $m$ and $n$ have no common divisor. The sites in common form the
coincidence site lattice. The ratio of its cell to the cell of the crystal is $\Sigma$,
the odd part of $m^2 + n^2 |\mathbf u|^2$ ([Ranganathan
1966](../../reference/references.md#ranganathan1966)).

In a hexagonal crystal, the second grain is the first one turned by 180° about the normal
of the plane. Because the crystal has an inversion center, the turned grain is the mirror
image of the first in the plane. Every lattice vector in the plane therefore belongs to
both grains, at any ratio c/a.

## See also

- [Grain boundary energy](../../properties/grain-boundary-energy.md) finds the structure
  of lowest energy.
- [Polycrystals and twins](polycrystals.md) builds grains of any orientation.
