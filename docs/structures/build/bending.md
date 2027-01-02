# Bending and twisting

`bend` wraps a sheet, slab or wire onto an arc of a cylinder, and `twist` turns its
cross-sections about an axis. Both only move the atoms geometrically. Relax the result
with a potential before you use its energy.

## Bending and rolling { #bending }

The box length along one direction becomes an arc of the angle you give. A neutral plane,
by default midway through the thickness, keeps its length. Here a strip of graphene is
rolled into a tube:

```python
from mdapy.build import build_crystal
from mdapy.transform import bend, orthogonal_cell, replicate, twist

graphene = orthogonal_cell(build_crystal("graphene", 2.46, c=10.0, elements="C"))
sheet = replicate(graphene, (10, 4, 1))  # 24.6 Å along x, periodic
tube = bend(sheet, 360)  # along x, about an axis along y
curved = bend(sheet, 120)  # a third of a circle
```

The topology does not change. Bonds that crossed the periodic boundary of a sheet still
join the same atoms, even when the sheet is bent to less than 360° and its two ends are
apart. Create the bonds after bending in that case.

The box has vectors along x, y and z. `along` is the direction that is bent, `axis` the
direction of the cylinder axis, and the third direction is the thickness. With the
defaults, `along="x"` and `axis="y"`, the thickness is along z. A positive angle bends the
ends toward positive z, and a negative one toward negative z.

Let $\theta$ be the angle in radians, $L$ the box length along `along` and $R = L/\theta$.
An atom at the height $h$ above the neutral plane $h_0$ lies on a circle of radius
$R - (h - h_0)$. Distances along the arc are therefore scaled by $1 - (h - h_0)/R$, while
those along the axis and across the thickness do not change. So the strain grows linearly
from the neutral plane to both surfaces.

After bending, the box is periodic only along `axis`, and only if it was before. Along the
other two directions it is `vacuum` wider than the atoms. At 360° a periodic sheet closes
on itself, and the result is the same as a [nanotube](nanotubes.md). A sheet that is not
periodic along `along` can be bent to any angle below the one at which its ends meet.

## Twisting { #twisting }

`twist` turns each atom about an axis by an angle proportional to its height above the
bottom of the box. The angle you give is the total over the box length $L$, and the shear
strain at a distance $r$ from the axis is $\theta r/L$.

```python
import mdapy as mp
from mdapy.build import build_crystal

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(4, 4, 20))
wire = crystal.with_box(mp.Box(crystal.box.matrix, pbc=(False, False, True)))
twisted = twist(wire, 90)  # 90 degrees over 72.3 Å
back = twist(twisted, -90)
```

The axis goes through the mean position
of the atoms unless you give `center`. To undo a twist of a structure without rotational
symmetry, give the same `center` both times.

A twisted structure is no longer periodic across the axis. Along the axis it stays
periodic only if the angle is a multiple of 360°, because any other rotation would not
match the periodic image above the box. Atoms of a periodic structure are wrapped into the
box first. If your cross-section has a rotational symmetry and the angle is a symmetry
operation of it, you can make the axis periodic again yourself with
`system.with_box(mp.Box(system.box.matrix, system.box.origin, pbc=(False, False, True)))`.

## Picture

```python
import numpy as np
from mdapy.transform import create_bonds
from mdapy.visualization import render, write_png

options = dict(box=False, width=380, height=380)
pictures = [
    render(
        create_bonds(bend(sheet, angle), 1.6),
        bonds="topology",
        representation="ball_and_stick",
        view=(0.25, 0.9, -0.35),
        **options,
    )
    for angle in (120, 240, 360)
]
side = (-1.0, 0.25, -0.15)
pictures += [render(s, view=side, **options) for s in (wire, twisted)]
write_png("images/bending.png", np.hstack(pictures))
```

![A graphene strip bent and rolled, and a copper wire before and after a twist](images/bending.png)

*From left to right: a graphene strip bent by 120° and 240° and rolled to 360°, and a copper
wire before and after a twist of 90°.*

## Parameters

`mdapy.transform.bend(system, angle, *, along="x", axis="y", neutral=None, vacuum=10.0, vectors=("velocities", "forces", "displacement"))`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | atoms in a box with vectors along x, y and z; see [`orthogonal_cell`](orthogonal-cell.md) |
| `angle` | float64 | | degrees | the angle of the arc, from −360 to 360 |
| `along` | int32 or str | `"x"` | | the direction that is bent |
| `axis` | int32 or str | `"y"` | | the direction of the cylinder axis |
| `neutral` | float64 | middle of the atoms | Å | the coordinate of the neutral plane along the thickness |
| `vacuum` | float64 | 10 | Å | how much wider the new box is than the atoms, across the axis |
| `vectors` | sequence of str | `velocities`, `forces`, `displacement` | | the columns of vectors that turn with the atoms |

`mdapy.transform.twist(system, angle, *, axis="z", center=None, vectors=("velocities", "forces", "displacement"))`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | atoms in a box whose vector along `axis` is normal to the other two |
| `angle` | float64 | | degrees | the total angle over the box length, which may exceed 360 |
| `axis` | int32 or str | `"z"` | | the axis of the twist |
| `center` | (3,) float64 | mean of the atoms | Å | a point of the axis |
| `vectors` | sequence of str | `velocities`, `forces`, `displacement` | | the columns of vectors that turn with the atoms |

## Results

Both return a new `System` with the same atoms in the same order. Each vector of `vectors`
turns by the rotation of its atom, so a velocity keeps its direction relative to the local
frame. Add `magmoms` to `vectors` to turn magnetic moments too. The other columns, the
topology and `info` do not change, except that the image flags along directions that are no
longer periodic become 0. An angle of 0 returns the system itself.

## Errors

Both raise
[`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter) when
the angle is not a finite number, a direction is not x, y or z, the box vectors are not
aligned as above, or a column of `vectors` does not have three numbers per atom. `bend`
also raises it when

- `along` and `axis` are the same direction, or `vacuum` is not positive;
- the angle is beyond ±360°;
- an atom lies at or beyond the center of curvature, so the radius $L/\theta$ is too small
  for the thickness;
- the ends of a system that is not periodic along `along` would meet.

## See also

- [Affine transformation](affine.md) moves, rotates and strains all atoms alike.
