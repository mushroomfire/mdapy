# Polycrystals and twins

`build_polycrystal` fills a periodic box with grains. Each grain has a seed, a point in
the box, and fills the Voronoi cell of this seed with the crystal of a unit cell, turned
to its own orientation. `twin_lamellae` builds a crystal of twin lamellae. If you use it
as the unit, you get twinned grains.

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal, build_polycrystal, rotations_about, twin_lamellae

copper = build_crystal("fcc", 3.615, elements="Cu")
grains = build_polycrystal(copper, mp.Box(80.0), 8, seed=1)
grains.table["grain"]  # the grain of each atom

# twinned grains: lamellae of six (111) planes
layers = build_crystal(
    "fcc", 3.615, elements="Cu", orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)]
)
twinned = build_polycrystal(twin_lamellae(layers, 6), mp.Box(80.0), 8, seed=1)

# columnar grains along [111] on a hexagonal pattern, neighbors turned by 20° or 40°
d = 40.0
places = [(i, k) for i in range(3) for k in range(2)]
seeds = [[(i + k / 2) * d, k * d * np.sqrt(3) / 2, 0.0] for i, k in places]
turns = rotations_about("z", [20.0 * ((i - k) % 3) for i, k in places])
box = mp.Box([3 * d, d * np.sqrt(3), 1.0])
columns = build_polycrystal(layers, box, seeds, orientations=turns)
```

This draws the three polycrystals, colored by grain, by structure, and by grain seen along
the columns:

```python
from mdapy.identify import CommonNeighborAnalysis
from mdapy.transform import replicate
from mdapy.visualization import render, write_png

size = {"width": 600, "height": 600}
boundaries = CommonNeighborAnalysis().compute(twinned)
by_grain = render(grains, color="grain", colormap="labels", **size, legend=True)
twins = render(
    twinned, atoms=boundaries.structure != 1, color=boundaries, **size, legend=True
)
tiled = replicate(columns, (1, 2, 1))
from_above = render(
    tiled,
    color="grain",
    colormap="labels",
    view="top",
    width=700,
    height=600,
    legend=True,
)
write_png("images/polycrystals.png", np.hstack([by_grain, twins, from_above]))
```

![Polycrystals](images/polycrystals.png)

*Left: the eight grains. Middle: the twinned grains without their fcc atoms. What remains
are the grain boundaries (white) and the twin boundaries (red), which [common neighbor
analysis](../../analysis/cna.md) identifies as hcp. Right: the columnar grains seen from
above, repeated twice along y to show the hexagonal pattern.*

## Two-dimensional grains

A two-dimensional sheet is a [columnar polycrystal](#parameters) that is one layer thick.
The unit needs an orthogonal box, for example graphene with x and y along two directions
in the plane and vacuum along z. Make the box of the polycrystal no longer than the unit
along z:

```python
sheet = build_crystal(
    "graphene",
    2.46,
    c=10.0,
    elements="C",
    orientation=[(1, -1, 0, 0), (1, 1, -2, 0), (0, 0, 0, 1)],
)
flakes = build_polycrystal(
    sheet, mp.Box([120.0, 120.0, 1.0]), 7, min_distance=1.2, seed=4
)
flakes.box.lengths  # 120, 120 and 10 Å
```

[A polycrystal of graphene](../../examples/graphene-polycrystal.md) relaxes the boundaries
with a potential and shows their rings.

## Molecules

If the unit has a `molecule` column, the molecules stay whole. A molecule belongs to the
grain that contains its center, and where molecules come too close, whole molecules are
removed. The bonds and angles of the topology are kept. Each molecule must be shorter than
half the box of the unit. [A molecular
polycrystal](../../examples/molecular-polycrystal.md) builds a polycrystal of ice in this
way.

## Gradient polycrystals

In a gradient polycrystal the grain size changes along one direction, as in a metal whose
surface was deformed. `gradient_seeds` returns seeds for such a polycrystal. In `sizes`
you list positions along a box vector, as fractions from 0 to 1, and the grain size at
each. The size is linear in between, so you can describe any profile:

```python
from mdapy.build import gradient_seeds

box = mp.Box([80.0, 80.0, 240.0])
seeds = gradient_seeds(box, [(0, 20), (0.5, 50), (1, 20)], seed=1)
graded = build_polycrystal(copper, box, seeds, seed=1)
len(seeds), len(graded)  # 103 grains, 122207 atoms
```

[A gradient polycrystal](../../examples/gradient-polycrystals.md) builds gradients from
one side, from both sides and with two different slopes.

![Three gradient polycrystals](../../examples/images/gradient-polycrystals.png)

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `box` | `Box` or (3, 3) float64 | | Å | the box of the polycrystal |
| `sizes` | (K, 2) float64 | | —, Å | the positions along the box vector, from 0 to 1 in increasing order, and the grain size at each. The grain size is the diameter of the sphere of the same volume |
| `axis` | int32 or str | `2` | | the box vector along which the size changes, as 0, 1, 2 or `"x"`, `"y"`, `"z"` |
| `columns` | int32 or str | `None` | | for a columnar polycrystal, the box vector of the columns. The seeds then lie in one plane, and a grain size is the diameter of the circle of the same area |
| `seed` | int64 or `numpy.random.Generator` | `None` | | sets the random positions of the grain seeds |

`gradient_seeds` returns the (G, 3) `float64` positions of the seeds in Å, for
`build_polycrystal`. The number of grains follows from the sizes. Along the box vector,
the seeds are spread so that every slab has as many grains as its sizes ask for. Across
it, 16 random places are tried for each seed, and the one farthest from the other seeds is
taken, relative to the grain sizes. The grains at one height therefore have nearly even
sizes, within about 10 % of the diameter asked for.

The box is periodic along the gradient too. If the sizes at 0 and 1 differ, the first and
the last grains meet across this boundary, and their sizes lie in between.

`gradient_seeds` raises `InvalidParameter` when `sizes` is not a list of pairs, the
positions do not increase from 0 to 1, a grain size is not positive, or the gradient is
along the columns.

## Parameters

`build_polycrystal(unit, box, grains, *, orientations=None, min_distance=None, seed=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `unit` | `System` | | | the crystal of every grain, in a periodic box: a unit cell or any other periodic arrangement. Its other columns, such as charges, are kept, except ids, velocities and the forces, energies and virials of a calculator |
| `box` | `Box` or (3, 3) float64 | | Å | the box of the polycrystal, periodic in every direction, or its lattice vectors |
| `grains` | int32 or (G, 3) float64 | | Å | the number of grains, whose seeds are then placed at random, or the positions of the seeds |
| `orientations` | (G, 3, 3) float64 | random | | the matrix that rotates `unit` into each grain |
| `min_distance` | float64 | 0.7 × nearest distance of `unit` | Å | the smallest distance between two atoms. Atoms that are closer are removed, as few as possible, as in [`find_overlapping`](../overlapping.md). In a molecular unit, the default counts distances between different molecules only |
| `seed` | int64 or `numpy.random.Generator` | `None` | | sets the random positions of the grain seeds and the random orientations |

**Columnar polycrystals.** If the box is no longer than the box of `unit` along one axis,
the polycrystal is columnar. Its seeds lie in one plane, every grain extends along the
whole axis, and the grains are turned about this axis only. The box takes the length of
`unit` along the axis. Both boxes must be orthogonal.

**Rotations.** `random_rotations(count, *, seed=None)` returns rotations that are uniform
over all orientations. `rotations_about(axis, angles)` returns rotations about one axis by
angles in degrees, for the grains of a columnar polycrystal.

**Twins.** `twin_lamellae(cell, layers)` needs a periodic crystal with its third box
vector along z and its atoms on equally spaced planes normal to z, such as fcc with z
along [111]. `layers` is the number of planes in each lamella, at least 2.

## Results

`build_polycrystal` returns the atoms, wrapped into the box, with a `grain` column that
numbers the grains in the order of the seeds. `info["seeds"]` contains the (G, 3)
positions of the seeds, which [`add_graphene`](graphene.md) uses to find the grain
boundaries. In each grain, the first atom of `unit` is at the seed. In a molecular
polycrystal the molecules are numbered from 1, and an `image` column tells how to put
together the molecules that the box cuts.

The other columns are copied as they are. Vectors in them, such as magnetic moments, are
not turned with the grain. The `info` of `unit` is not kept.

A grain can be so large that it touches its own periodic image. The image is shifted by a
box vector, which is generally not a lattice vector of the turned crystal, so there is a
boundary there too.

`twin_lamellae` returns two lamellae, which are 2 × `layers` planes, in a box with the x
and y vectors of `cell`. Each lamella is the mirror image of the next across the plane
between them. In fcc this plane is a coherent twin boundary. The periodic box repeats the
lamellae along z. The atoms keep the columns of `cell`, such as masses, types and charges,
except velocities, ids, molecules, image flags and the results of a calculator.

## Errors

`build_polycrystal` raises `InvalidParameter` when

- the unit or the box is not periodic in every direction, or the unit has no atoms;
- the number of grains is below one, or the seeds do not have the shape (G, 3);
- the orientations have the wrong shape or are not rotations;
- `min_distance` is negative;
- the box is no longer than the unit along two axes;
- in a columnar polycrystal, a box is not orthogonal or a rotation is not about the axis;
- the unit has a topology but no `molecule` column, or a term of the topology joins two
  molecules.

`twin_lamellae` raises it when

- the cell is not periodic, its third vector is not along z, or its first two are not in
  the xy plane;
- the atoms are not on equally spaced planes;
- the cell has a topology;
- `layers` is not a whole number of at least two.

## See also

- [Grain boundaries](grain-boundaries.md) builds one boundary at a time.
- [Graphene on grain boundaries](graphene.md) puts graphene into a polycrystal.
- The examples build [a gradient polycrystal](../../examples/gradient-polycrystals.md), [a
  polycrystal of graphene](../../examples/graphene-polycrystal.md) and [a molecular
  polycrystal](../../examples/molecular-polycrystal.md).
- atomsk [`--polycrystal`](https://atomsk.univ-lille.fr/doc/en/mode_polycrystal.html)
  builds Voronoi polycrystals too, but by default keeps atoms that are too close.
