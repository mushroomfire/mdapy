# Nanoparticles and nanowires

To simulate a nanoparticle or a nanowire you need a starting structure with the right
shape. `WulffShape` computes the equilibrium shape of a crystal from its surface energies
and cuts particles of that shape out of the crystal. `build_nanowire` cuts endless wires,
and `build_icosahedron` builds the icosahedra that small clusters of many metals form.
All three build the geometry only, without relaxing the atoms.

## Particles of the Wulff shape

At equilibrium, a free crystal of a given volume takes the shape with the least surface
energy. The construction of [Wulff (1901)](../../reference/references.md#wulff1901) finds
it. Each face lies at a distance from the center that is proportional to its surface
energy, so only the ratios of the energies decide the shape.

You give one plane of each family by its Miller indices. MDAPY adds all planes that the
point group of the crystal makes equivalent to it. The energies below are example values.

```python
from mdapy.build import WulffShape, build_crystal

copper = build_crystal("fcc", 3.615, elements="Cu")
shape = WulffShape(copper, {(1, 1, 1): 1.0, (1, 0, 0): 1.15, (1, 1, 0): 1.3})
len(shape.miller)  # 26 planes: 8 of {111}, 6 of {100}, 12 of {110}
shape.family_fractions  # the share of the surface of each family; {110} has 0

particle = shape.particle(diameter=40.0)  # Å, of the sphere of the same volume
fixed = shape.particle(atoms=1000)  # the nearest number the shape can have
len(particle), len(fixed)
```

A plane with a high energy may not appear in the shape at all, and then its share is 0.
Here this happens to {110}. For cubes, octahedra and their truncations in fcc and bcc
crystals, the ratio of the two energies decides. The numbers of atoms are those of fcc:

| $\gamma_{100}/\gamma_{111}$ | Shape |
|---|---|
| $\le 1/\sqrt3 \approx 0.577$ | cube |
| $\sqrt3/2 \approx 0.866$ | cuboctahedron, of 13, 55, 147, 309, … atoms |
| $2/\sqrt3 \approx 1.155$ | truncated octahedron with regular hexagons, of 38, 201, 586, 1289, … atoms |
| $\ge \sqrt3 \approx 1.732$ | octahedron |

A particle of atoms can only grow by whole groups of atoms, those that the shape reaches
at the same time. So with `atoms` you get the nearest such number, and `len` tells you
which. The numbers also depend on the center of the shape. By default it is the first atom
of the crystal. With `center`, in fractional coordinates of the cell, you can put it
elsewhere, for example between the atoms of an fcc cell:

```python
regular = WulffShape(copper, {(1, 1, 1): 1.0, (1, 0, 0): 1.1547})
len(regular.particle(atoms=38, center=(0.5, 0.5, 0.5)))  # 38
len(regular.particle(atoms=201))  # 201, centered on an atom
```

If you give the energies in J/m², the total surface energy of a particle follows from the
area of the shape:

```python
area = shape.surface_area(40.0)  # Å²
energy = shape.mean_energy * area / 16.0218  # eV
```

### Other crystals { #other-crystals }

The indices refer to the box vectors of the cell you give, so pass the conventional cell
and not a repeated one. In a hexagonal cell you can give four indices (hkil). A crystal
without an inversion center, such as zincblende, can have different energies on (111) and
$(\bar1\bar1\bar1)$.

```python
magnesium = build_crystal("hcp", 3.21, c=5.21, elements="Mg")
hexagonal = WulffShape(
    magnesium, {(0, 0, 0, 1): 1.0, (1, 0, -1, 0): 1.1, (1, 0, -1, 1): 1.15}
).particle(diameter=40.0)

gaas = build_crystal("zincblende", 5.65, elements=["Ga", "As"])
polar = WulffShape(gaas, {(1, 1, 1): 1.0, (-1, -1, -1): 1.3, (1, 1, 0): 1.1})
```

## Core-shell particles { #core-shell }

For a core of one element inside a shell of another, change the element of the outer atoms
with [`substitute`](defects.md). To make the shell a number of atomic layers thick, start
from the atoms with fewer than 12 neighbors, the surface of an fcc particle, and
[expand the selection](../expand-selection.md) layer by layer:

```python
import numpy as np
from mdapy.build import substitute
from mdapy.neighbor import NeighborList, expand_selection

core = regular.particle(atoms=1289)
neighbors = NeighborList.build(core, cutoff=3.0)  # Å, the first neighbors
surface = np.bincount(neighbors.i, minlength=len(core)) < 12
outer = expand_selection(core, surface, cutoff=3.0)  # two layers
core_shell = substitute(core, "Pd", atoms=outer)
```

For a spherical core, select the atoms by their distance from the middle instead:

```python
x = core["positions"]
far = np.linalg.norm(x - x.mean(axis=0), axis=1) > 10.0  # Å
spherical = substitute(core, "Pd", atoms=far)
```

## Icosahedra { #icosahedra }

Small particles of fcc metals are often icosahedra, made of twenty twinned tetrahedra.
`build_icosahedron` builds the icosahedron of [Mackay (1962)](../../reference/references.md#mackay1962),
one atom with closed shells around it:

```python
from mdapy.build import build_icosahedron

icosahedron = build_icosahedron(4, 2.55, element="Cu")  # 309 atoms
```

With $n$ shells it has $(10n^3 + 15n^2 + 11n + 3)/3$ atoms, so 13, 55, 147, 309, ….
`bond` is the distance between neighboring atoms of a shell. Neighbors in successive shells
are 4.9 % closer, because twenty tetrahedra do not fill space without strain.

## Nanowires

`build_nanowire` returns one period of an endless wire, periodic along its axis. The axis
is a crystal direction [uvw] and lies along z. The cross-section is a circle, a regular
polygon, or the Wulff shape in two dimensions of the planes that contain the axis.

```python
from mdapy.build import build_nanowire
from mdapy.transform import replicate

round_wire = build_nanowire(copper, (0, 0, 1), 30.0)  # Å
hexagonal_wire = build_nanowire(copper, (1, 1, 1), 30.0, sides=6)
faceted = build_nanowire(
    copper, (1, 1, 0), 30.0, surface_energies={(1, 1, 1): 1.0, (1, 0, 0): 1.15}
)
long_wire = replicate(faceted, (1, 1, 10))
round_wire.box.lengths[2]  # the period, 3.615 Å
```

The `diameter` is that of the circle with the same area as the cross-section. The x axis
is the first box vector of the crystal as seen along the wire, or the second if the first
vector is the axis. A polygon has one side normal to x. Of the surface energies, only the
planes that contain the axis count, and together they must close the cross-section.

This draws the truncated octahedron, the core-shell particle cut in half, the icosahedron
and the faceted wire:

```python
from mdapy.transform import slice
from mdapy.visualization import render, write_png

half = slice(core_shell, "y", core_shell.box.lengths[1] / 2, invert=True)
options = dict(box=False, width=400, height=400)
oblique = (-0.8, 0.9, -0.5)
pictures = [
    render(regular.particle(atoms=1289), view=oblique, **options),
    render(half, view=(-0.35, 1.0, -0.3), **options),
    render(build_icosahedron(5, 2.55, element="Cu"), view=(-0.2, 1.0, -0.4), **options),
    render(replicate(faceted, (1, 1, 5)), view=(-1.0, 0.8, -0.35), **options),
]
write_png("images/nanoparticles.png", np.hstack(pictures))
```

![A truncated octahedron, a core-shell particle cut open, an icosahedron and a nanowire](images/nanoparticles.png)

*From left to right: a truncated octahedron of 1289 copper atoms, the same particle with
two outer layers of palladium, cut in half, an icosahedron of 561 atoms, and five periods
of a faceted wire along [110].*

## Before you simulate

The atoms are at the sites of the crystal, so surfaces, edges and twin boundaries are not
relaxed. [Relax](../../simulation/minimize.md) the structure with a potential before you
use its energy or start a simulation.

## Parameters

`mdapy.build.WulffShape(crystal, surface_energies)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `crystal` | `System` | | | a cell of the crystal, periodic along all three box vectors |
| `surface_energies` | mapping | | any | the energy of each plane, keyed by (h, k, l) or (h, k, i, l); the same unit for all |

`WulffShape.particle(*, diameter=None, atoms=None, center=None, vacuum=10.0)` needs exactly
one of `diameter` and `atoms`.

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `diameter` | float64 | `None` | Å | the diameter of the sphere of the same volume as the shape; the particle has the atoms inside the shape or on its faces |
| `atoms` | int32 | `None` | | the number of atoms wanted |
| `center` | (3,) float64 | the first atom | fractional | the center of the shape |
| `vacuum` | float64 | 10 | Å | how much wider the box is than the particle, along x, y and z |

`mdapy.build.build_nanowire(crystal, direction, diameter, *, sides=None, surface_energies=None, center=None, vacuum=10.0)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `direction` | sequence of int32 | | | the axis [uvw], or [uvtw] in a hexagonal cell |
| `diameter` | float64 | | Å | the diameter of the circle of the same area as the cross-section |
| `sides` | int32 | `None` | | a regular polygon of at least 3 sides instead of a circle |
| `surface_energies` | mapping | `None` | any | a faceted cross-section, as in `WulffShape`; not together with `sides` |
| `center` | (3,) float64 | the first atom | fractional | a point on the axis |
| `vacuum` | float64 | 10 | Å | how much wider the box is than the wire, along x and y |

`mdapy.build.build_icosahedron(shells, bond, *, element="X", vacuum=10.0)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `shells` | int32 | | | the number of shells around the central atom, at least 1 |
| `bond` | float64 | | Å | the distance between neighbors of a shell |
| `element` | str | `"X"` | | the element of every atom |
| `vacuum` | float64 | 10 | Å | as for the particle |

## Results

A `WulffShape` has these attributes:

| Attribute | Type | Meaning |
|---|---|---|
| `miller` | (F, 3) int32 | all planes, the equivalent ones included |
| `energies` | (F,) float64 | the surface energy of each plane |
| `area_fractions` | (F,) float64 | the share of the surface on each plane, 0 for an absent one |
| `family_fractions` | dict | the share of the surface of each family you gave |
| `mean_energy` | float64 | the surface energy averaged over the surface |

The method `surface_area(diameter)` returns the area of the shape in Å².

The builders return a `System`. A particle and a wire keep the columns of the cell and are
ordered by z. The box of a particle or an icosahedron is not periodic. The box of a wire is
periodic along z only.

## Errors

All three raise [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)
for a value that is not valid. `WulffShape` also raises it when two equivalent planes have
different energies or when the planes do not close the shape, for example only {0001} in a
hexagonal crystal. A particle or wire so small that it would contain no atom raises it too.

## See also

- [Surfaces and slip systems](slip-systems.md) lists orientations for flat surfaces.
