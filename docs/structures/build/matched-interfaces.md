# Interfaces and twisted layers

Two crystals with different lattices fit into one periodic box only if a multiple of the
cell of one surface matches a multiple of the cell of the other. `match_lattices` finds
these common cells and tells how much you have to strain one crystal for each of them.
`build_interface` then puts the two crystals on each other in the cell you choose.

A bilayer of a two-dimensional crystal such as graphene, with one layer turned, is the same
problem without strain. `commensurate_twists` lists the angles at which the two layers have
a common cell, and `build_interface` builds them.

The atoms are placed as in two perfect crystals. The structure is a starting point that you
still have to relax.

## Two crystals

Here titanium (0001) grows on aluminum (111):

```python
from mdapy.build import build_crystal, build_interface, match_lattices

aluminum = build_crystal("fcc", 4.05, elements="Al")
titanium = build_crystal("hcp", 2.95, c=4.68, elements="Ti")
matches = match_lattices(
    aluminum, titanium, surfaces=((1, 1, 1), (0, 0, 0, 1)), max_strain=0.03
)
for match in matches[:6]:
    print(match)
# LatticeMatch(area=7.10, cells=(1, 1), atoms=(1, 2), strain=(-0.0292, -0.0292, 0.0000), angle=0.00)
# LatticeMatch(area=7.10, cells=(1, 1), atoms=(1, 2), strain=(-0.0292, -0.0292, 0.0000), angle=60.00)
# LatticeMatch(area=49.72, cells=(7, 7), atoms=(7, 14), strain=(-0.0292, -0.0292, 0.0000), angle=21.79)
# LatticeMatch(area=49.72, cells=(7, 7), atoms=(7, 14), strain=(-0.0292, -0.0292, 0.0000), angle=38.21)
# LatticeMatch(area=92.33, cells=(13, 12), atoms=(13, 24), strain=(0.0104, 0.0104, 0.0000), angle=16.10)
# LatticeMatch(area=92.33, cells=(13, 12), atoms=(13, 24), strain=(0.0104, 0.0104, 0.0000), angle=43.90)

stack = build_interface(matches[4], (6, 3))  # 6 planes of aluminum, 3 cells of titanium
slab = build_interface(matches[4], (6, 3), vacuum=15.0)  # with surfaces
stack.table["grain"]  # 0 for aluminum, 1 for titanium
```

The smallest cell compresses titanium by 2.9 % in both directions. The cell of 92 Å² needs a
strain of only 1.0 %, because the titanium is turned by 16.1° and 12 of its cells fit on 13 of
aluminum. A larger cell nearly always allows a smaller strain, so you choose between the
number of atoms and the strain.

`stack` is periodic along z and therefore contains two interfaces. With `vacuum` there is
one interface and two free surfaces.

**A known orientation.** If you know which directions of the two crystals are parallel, pass
them as `directions`. The angle is then counted from one to the other, and `angles` keeps the
matches in a range. For titanium on the (001) surface of aluminum with [11-20] parallel to
[110]:

```python
parallel = match_lattices(
    aluminum,
    titanium,
    surfaces=((0, 0, 1), (0, 0, 0, 1)),
    directions=((1, 1, 0), (1, 1, -2, 0)),
    angles=(-0.5, 0.5),
    max_area=150,
)
for match in parallel:
    print(match.cells, [round(x, 3) for x in match.strain], round(match.angle, 2))
# (7, 8) [-0.029, -0.019, 0.0] 0.0
# (9, 10) [-0.029, 0.009, 0.0] 0.0
# (11, 12) [-0.029, 0.028, 0.0] 0.0
# (16, 18) [-0.029, -0.004, 0.0] 0.0
```

## Twisted layers

`commensurate_twists` takes the cell of one layer. Given an `angle`, it lists the closest
angles first, among cells of up to `max_atoms` atoms:

```python
from mdapy.build import commensurate_twists

graphene = build_crystal("graphene", 2.46, c=3.35, elements="C")
for twist in commensurate_twists(graphene)[:4]:
    print(round(twist.angle, 2), sum(twist.atoms))
# 21.79 28
# 27.8 52
# 13.17 76
# 17.9 124

twist = commensurate_twists(graphene, angle=5.0, max_atoms=2000)[0]
print(round(twist.angle, 3), sum(twist.atoms))  # 5.086 508
bilayer = build_interface(twist, (1, 1), vacuum=15.0)
trilayer = build_interface(twist, (1, 1, 1), vacuum=15.0)  # the third as the first
```

More than two numbers in `layers` add further crystals, in turn from the first and from the
second. The third layer of `trilayer` therefore lies exactly above the first one.

A cell with more atoms works in the same way. The next example builds a sheet of MoS₂ with
empty space around it. MDAPY cannot tell the distance of two sheets from such a cell, so you
have to give the `gap` between the outermost atoms. Because MoS₂ has only a threefold axis, a
turn by 21.79° and one by 38.21° are different structures, and both are listed:

```python
import numpy as np
from mdapy import Box, System

box = Box([[3.16, 0, 0], [-1.58, 1.58 * np.sqrt(3), 0], [0, 0, 20.0]])
atoms = np.array([[1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.578], [2 / 3, 1 / 3, 0.422]])
disulfide = System(atoms @ box.matrix, box, elements=["Mo", "S", "S"])
twists = commensurate_twists(disulfide, max_atoms=42)
print([round(twist.angle, 2) for twist in twists])  # [21.79, 38.21]
sheets = build_interface(twists[0], (1, 1), gap=3.0, vacuum=15.0)
```

The picture shows the stack of aluminum and titanium from the side and the graphene bilayer
from above:

```python
from mdapy.transform import replicate
from mdapy.visualization import render, write_png

size = {"width": 600, "height": 600, "color": "grain", "colormap": "labels"}
from_the_side = render(replicate(stack, (2, 2, 1)), view="front", **size)
# a square of 80 Å in the middle of a larger bilayer
large = replicate(bilayer, (5, 5, 1))
from_the_middle = large["positions"] - large.box.matrix.sum(axis=0) / 2
square = np.abs(from_the_middle[:, :2]).max(axis=1) < 40
from_above = render(large, atoms=square, view="top", radius=0.5, box=False, **size)
write_png("images/matched-interfaces.png", np.hstack([from_the_side, from_above]))
```

![Titanium on aluminum, and twisted graphene](images/matched-interfaces.png)

*Left: aluminum (111) at the bottom and titanium (0001) on it as built, seen along the
surface, with an interface in the middle and one at the periodic boundary. Right: two layers of graphene turned by about
5°, seen from above. The atoms of the two layers lie above each other in some places and
between each other in others, which makes the moiré pattern.*

## Parameters

`match_lattices(substrate, film, *, surfaces=((0, 0, 1), (0, 0, 1)), max_strain=0.03, max_area=200.0, angles=None, directions=(None, None))`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `substrate`, `film` | `System` | | | the unit cells of the two crystals, periodic in all directions. Any cell of a crystal gives the same matches |
| `surfaces` | 2 × 3 or 4 int32 | (001) of both | | the plane (hkl) of each crystal in the axes of its cell, or (hkil) for a hexagonal cell. Its normal points from the substrate to the film, which matters for polar crystals |
| `max_strain` | float64 | `0.03` | | the largest principal strain of the film, positive or negative |
| `max_area` | float64 | `200.0` | Å² | the largest area of the common cell, measured on the substrate |
| `angles` | 2 float64 | any | degrees | the smallest and the largest angle of the film on the substrate |
| `directions` | 2 × 3 or 4 int32 | a shortest lattice vector of each surface | | the direction [uvw] in each surface from which the angle is counted, or [hkil] for a hexagonal cell |

`commensurate_twists(sheet, *, angle=None, max_atoms=1000)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `sheet` | `System` | | | the unit cell of one layer, whose first two vectors lie in the layer and form a hexagonal or a square lattice |
| `angle` | float64 | `None` | degrees | the wanted angle. Without it, the smallest cells come first |
| `max_atoms` | int32 | `1000` | | the largest number of atoms in the two layers together |

`build_interface(match, layers, *, gap=None, vacuum=None, translation=(0, 0), film_share=1.0, terminations=(0, 0))`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `match` | `LatticeMatch` | | | the common cell, from one of the two functions above |
| `layers` | 2 or more int32 | | | the number of lattice planes of the substrate and of the film. Further numbers add substrate and film in turn |
| `gap` | float64 | the mean of the gaps in the two crystals | Å | the distance along z between the last atoms of one crystal and the first atoms of the next |
| `vacuum` | float64 | `None` | Å | the empty space along z. Without it, the last crystal meets the periodic image of the first |
| `translation` | (2,) float64 | `(0, 0)` | Å | the shift of the film along x and y |
| `film_share` | float64 | `1.0` | | the part of the strain that the film carries. With 0 the substrate carries all of it |
| `terminations` | 2 int32 | `(0, 0)` | | where the substrate and the film are cut, see [below](#terminations) |

One lattice plane is as thick as `match.spacings` says. It can hold several planes of atoms:
for titanium (0001) it is the whole c, with two planes of atoms. Each crystal therefore always
keeps its composition.

### Terminations

Some crystals can be cut in several places. The planes of a perovskite along [001], for example, are
SrO and TiO₂ in turn. `terminations` numbers the gaps between the planes of atoms: 0 is
the widest gap, 1 the next, and equally wide gaps count from the origin of the cell upward.
The film starts above its cut, and the substrate ends below its cut. In the example, TiO₂ meets
LaO by default, and the four combinations of `terminations` are the four possible interfaces:

```python
titanate = build_crystal("perovskite", 3.905, elements=["Sr", "Ti", "O"])
aluminate = build_crystal("perovskite", 3.79, elements=["La", "Al", "O"])
match = match_lattices(titanate, aluminate, max_strain=0.04)[0]
# SrO at the top of the substrate, AlO2 at the bottom of the film
oxide = build_interface(match, (4, 4), vacuum=15.0, terminations=(1, 1))
```

## Results

`match_lattices` and `commensurate_twists` return a tuple of `LatticeMatch`. The first is
sorted by area and then by strain. If the symmetry of the two crystals makes several matches
equivalent, the tuple contains one of them, with the smallest angle or the angle closest to
the wanted one. Multiples of a match are left out.

In each pair of values, the first belongs to the substrate and the second to the film:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `area` | float64 | Å² | the area of the cell on the unstrained substrate |
| `cells` | 2 int32 | | the number of primitive cells of each surface in it |
| `atoms` | 2 int32 | | the number of atoms in one lattice plane of each crystal in the common cell |
| `strain` | 3 float64 | | the strain xx, yy and xy of the film if it carries all of it, with x along the first vector of the cell |
| `max_strain` | float64 | | the larger of its two principal strains, as an absolute value |
| `angle` | float64 | degrees | the angle from the direction of the substrate to that of the film, counterclockwise seen from above |
| `vectors` | 2 × (2, 3) float64 | | the two vectors of the common cell in units of the cell vectors of each crystal |
| `surfaces`, `directions` | 2 × 3 int32 | | the planes and the directions, in three indices |
| `spacings` | 2 float64 | Å | the distance between the lattice planes of each crystal |

`build_interface` returns a `System` with the substrate at the bottom. Its `grain` column
counts the crystals from the bottom, starting with 0. The other columns are kept as in
[bicrystals](grain-boundaries.md#results).

**Box.** The first vector is along x and the second in the xy plane. Without `vacuum` the
third vector can lean, so that the lattice planes also continue through the periodic boundary.
For this reason a crystal on itself at 0° with the default `gap` is the perfect crystal.

**Strain.** Only the vectors in the plane are strained. The distances between the planes stay
as in the crystals you give, without the change that the strain would cause along z.

**Relaxation.** The default `gap` is only a guess, and the best `translation` is not known.
Relax a periodic stack with `minimize(system, calculator, cell="c")`, and compare several
translations if the energy matters. With `vacuum` keep the box fixed.

## Errors

These functions raise `InvalidParameter` in the following cases:

- a crystal has no atoms or is not periodic in all three directions;
- a surface or a direction is not three integers, or four are given for a cell that is not
  hexagonal with 120° between its first two vectors;
- a direction does not lie in its surface;
- `max_strain` is negative or not below 0.5, `max_area` is not positive, or `angles` is not a
  range;
- the layer given to `commensurate_twists` has neither a hexagonal nor a square lattice. Use
  `match_lattices` with the layer as both crystals and a small `max_strain` instead;
- `layers` is not two or more positive integers, `gap` or `vacuum` is negative, `film_share`
  is not between 0 and 1, or a termination does not exist;
- `gap` is not given, but one of the crystals has a gap of more than 5 Å between its planes of
  atoms, such as a sheet in vacuum.

If nothing fits within the limits, the tuple is empty.

## Definition

The rows of the 2 × 2 matrices $\mathbf A$ and $\mathbf B$ are the shortest vectors of the two
surface lattices. A match is a pair of integer matrices $\mathbf M$ and $\mathbf N$ with

$$
\mathbf N \mathbf B \, \mathbf U \mathbf R = \mathbf M \mathbf A
$$

where $\mathbf R$ is a rotation, by `angle`, and the symmetric matrix $\mathbf U$ is the
strain of the film plus one. The eigenvalues of $\mathbf U$ have to lie between 1 −
`max_strain` and 1 + `max_strain`.

The idea of a common cell and a systematic search for it are due to [Zur and McGill
(1984)](../../reference/references.md#zur1984), whose method compares the shortest vectors of
the cells on both sides. MDAPY goes through all cells of the substrate up to `max_area`
instead, and for each one tries all vectors of the film that could replace its two vectors.
No match within the limits is missed in this way. When the strain is shared, the film carries
$\mathbf U^{s}$ and the substrate the inverse of the rest, $\mathbf U^{1-s}$, where $s$ is
`film_share`.

Two equal hexagonal lattices fit together without strain at the angles

$$
\cos\theta = \frac{3m^2 + 3mr + r^2/2}{3m^2 + 3mr + r^2}
$$

for positive integers $m$ and $r$ without a common divisor ([Lopes dos Santos et al.
2012](../../reference/references.md#lopesdossantos2012)). The cell of graphene then has
$4(3m^2 + 3mr + r^2)$ atoms, or a third of them if $r$ is a multiple of 3. For example,
$m = 31$ and $r = 1$ give 1.05° and 11908 atoms, which you get with `angle=1.05` and
`max_atoms=12000`. In graphene, $\theta$ and 60° − $\theta$ are the same structure up to a
mirror image.

## See also

- [Grain boundaries](grain-boundaries.md) builds tilt boundaries and other boundaries between
  two grains of one crystal.
- [Surfaces and slip systems](slip-systems.md) lists the common surfaces.
- [Combining systems](combine.md) puts any two systems into one box.
