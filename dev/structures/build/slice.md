# Slices

`mdapy.transform.slice` cuts a system along a plane. It keeps the atoms on one side of the
plane, or those in a slab around it, like the Slice modifier of OVITO. Use it to look
inside a polycrystal, to halve a cylinder or to draw a thin layer. You can give the normal
of the plane as a vector, or give the Miller indices of the plane in the vectors of the
box.

```python
from mdapy.build import build_crystal, build_polycrystal
from mdapy.transform import slice

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(10, 10, 10))
lower = slice(crystal, "z", 18.0)  # the atoms with z ≤ 18 Å
upper = slice(crystal, "z", 18.0, invert=True)  # the others
# a slab 6 Å thick normal to [111], through the middle of the box
slab = slice(crystal, (1, 1, 1), 31.3, width=6.0)
# the same plane through a point instead of at a distance from the origin
middle = crystal.box.origin + crystal.box.matrix.sum(axis=0) / 2
same = slice(crystal, (1, 1, 1), through=middle, width=6.0)
# or by its Miller indices in the vectors of the box, 1.5 interplanar
# spacings of the box from its origin: the middle again
also = slice(crystal, (1, 1, 1), 1.5, width=6.0, miller=True)
len(slab), len(same), len(also)  # 886 atoms each
```

`slice_mask` makes the same choice but returns a mask, which you can count, draw or
combine with others. With `atoms`, the plane acts on some of the atoms only and all others
stay:

```python
from mdapy.transform import slice_mask

kept = slice_mask(crystal, "z", 18.0)  # (N,) bool: the atoms slice keeps
int(kept.sum())  # 2000; ~kept are those OVITO's select mode selects
copper = crystal["element"] == "Cu"
lower_copper = slice(crystal, "z", 18.0, atoms=copper)  # the others all stay
```

This example cuts a slab out of a polycrystal and colors its atoms by their structure:

```python
from mdapy.identify import CommonNeighborAnalysis
from mdapy.visualization import atom_colors, render

unit = build_crystal("fcc", 3.615, elements="Cu")
grains = build_polycrystal(unit, (80, 80, 80), 8, seed=3)
# the colors of the structures of the whole polycrystal, kept as a column
colors = atom_colors(grains, CommonNeighborAnalysis().compute(grains))
grains = grains.with_columns(rgb=colors)
middle = slice(grains, "z", 40.0, width=6.0)
render(
    middle, "images/slice.png", color=middle["rgb"], view="top", width=600, height=600
)
```

![A slab through a polycrystal](images/slice.png)

*A slab 6 Å thick through the middle of a copper polycrystal, seen from above. The fcc
grains are blue and the grain boundaries white. The structures were found in the whole
polycrystal and kept as a column of colors. In the slab alone, the atoms at its two faces
would not count as fcc.*

## Parameters

`slice(system, normal, distance=0.0, *, width=0.0, invert=False, miller=False, through=None, atoms=None)`,
and `slice_mask` with the same arguments

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `normal` | (3,) float64 or str | | | the normal of the plane in Cartesian coordinates, of any length, or an axis `"x"`, `"y"`, `"z"`. With `miller`, the Miller indices $hkl$ of the plane in the vectors of the box; they need not be whole numbers |
| `distance` | float64 | 0 | Å, or $d_{hkl}$ | where the plane is: it consists of the points $\mathbf x$ with $\hat{\mathbf n} \cdot \mathbf x$ = `distance`. With `miller`, the distance from the origin of the box in interplanar spacings $d_{hkl}$ of the box |
| `width` | float64 | 0 | Å | the thickness of the slab to keep: the atoms at most `width / 2` from the plane. With 0, the atoms on the side that the normal points away from are kept |
| `invert` | bool | `False` | | whether to keep the other atoms instead |
| `miller` | bool | `False` | | whether `normal` is given as Miller indices |
| `through` | (3,) float64 | `None` | Å | a point on the plane, instead of `distance` |
| `atoms` | mask or indices | all | | the atoms that the plane acts on; all others are kept |

The positions are used as they are, inside the box or not. Periodic images do not count.

### Miller indices

With `miller=True` the three numbers are the Miller indices $(hkl)$ of a plane in the
vectors $\mathbf a$, $\mathbf b$, $\mathbf c$ of the box, and `distance` chooses one of
the parallel planes. The plane consists of the points whose fractional coordinates
$\mathbf f$ in the box satisfy

$$
h f_1 + k f_2 + l f_3 = \text{distance} .
$$

For example, `(0, 0, 1)` at 0.5 cuts the box halfway along $\mathbf c$. The middle of a
box of any shape is at the distance $(h + k + l) / 2$, so `(1, 1, 1)` at 1.5 passes
through it.

If the box is a cube along x, y and z, the plane $(hkl)$ is normal to the Cartesian vector
$(h, k, l)$, so the plane has the same direction with and without `miller`. In other boxes
the two directions generally differ. Take the hexagonal box of an hcp crystal, with
$\mathbf b$ at 120° to $\mathbf a$. The plane $(100)$ of the box is a prismatic plane of
the crystal and runs along $\mathbf b$. The plane with the Cartesian normal $(1, 0, 0)$
cuts across $\mathbf b$:

```python
import numpy as np
from mdapy.visualization import render, write_png

mg = build_crystal("hcp", 3.21, elements="Mg", repeat=(10, 10, 4))
# the plane (1 0 0) of the box, halfway along a: f1 = 0.5
prism = slice(mg, (1, 0, 0), 0.5, miller=True)
# the Cartesian normal (1, 0, 0) through the middle of the box: x = 8.0 Å
middle = mg.box.origin + mg.box.matrix.sum(axis=0) / 2
across = slice(mg, (1, 0, 0), through=middle)
len(prism), len(across)  # 440 and 436 atoms
pictures = [render(s, view="top", width=500, height=500) for s in (prism, across)]
write_png("images/slice_miller.png", np.hstack(pictures))
```

![The plane (100) of a hexagonal box and the plane normal to x](images/slice_miller.png)

*Magnesium in its hexagonal box, seen from above. Left: the plane $(100)$ of the box,
halfway along $\mathbf a$, leaves half of the box, cut along $\mathbf b$. Right: the plane
through the middle with the Cartesian normal $(1, 0, 0)$ cuts across $\mathbf b$.*

As in OVITO, the indices and the spacing refer to the box, not to the crystal. When the
box consists of whole unit cells along its vectors, as `build_crystal` makes it without
`orientation`, the indices are also those of the crystal. The spacing is still different:
with $n$ cells along each vector, $d_{hkl}$ of the box is $n$ times that of the crystal.
In the copper box of the first example $d_{111}$ is 20.9 Å, ten times the 2.09 Å between
the (111) layers of atoms.

A crystal built with `orientation` has other box vectors, so cut it by a Cartesian normal.

## Results

`slice` returns a new system with the atoms that are kept, in their order, with all their
columns and in the same box. `slice_mask` returns the (N,) bool mask of these atoms, and
`system.filter(mask)` gives the same system. The select mode of OVITO's Slice does the
opposite: it selects the atoms that are not in this mask.

## Errors

`slice` and `slice_mask` raise `InvalidParameter` when

- `normal` is zero, not three numbers or an unknown axis, or is an axis although `miller`
  is set;
- `width` is negative;
- `through` is not three numbers, or both `distance` and `through` are given;
- `atoms` is not a mask or indices of the system.

## Definition

The signed distance of an atom at $\mathbf x$ from the plane is

$$
s = \hat{\mathbf n} \cdot \mathbf x - d
$$

where $\hat{\mathbf n}$ is the unit normal and $d$ is `distance`. For Miller indices, let
$\mathbf o$ be the origin of the box, $\mathbf f$ the fractional coordinates of the atom
and $\mathbf g = h\,\mathbf a^* + k\,\mathbf b^* + l\,\mathbf c^*$, with the reciprocal
vectors of the box. The distance is then

$$
s = (\mathbf g \cdot (\mathbf x - \mathbf o) - d)\, d_{hkl}
= (hkl \cdot \mathbf f - d)\, d_{hkl},
\qquad d_{hkl} = 1 / |\mathbf g| .
$$

For a plane through a point $\mathbf p$ it is
$s = \hat{\mathbf n} \cdot (\mathbf x - \mathbf p)$, or
$\mathbf g \cdot (\mathbf x - \mathbf p)\, d_{hkl}$ with Miller indices. The atoms with
$s \le 0$ are kept, or those with $|s| \le w/2$ if the width $w$ is above 0.

## See also

- OVITO [Slice](https://docs.ovito.org/reference/pipelines/modifiers/slice.html) also
  offers Miller indices. Its select mode selects the atoms for which `slice_mask` is
  false, and its option to act on selected atoms only corresponds to `atoms`.
- [Selecting atoms](../selecting.md) uses conditions such as `"positions.z < 18"`.
