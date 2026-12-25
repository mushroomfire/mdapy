# Columnar grains on a hexagonal pattern

In a columnar polycrystal, every grain spans the box along one axis, and the boundaries
are planes parallel to this axis. Such a polycrystal is almost two-dimensional, so it can
be thin and quick to simulate. If the seeds lie on a triangular lattice, the grains are
regular hexagons.

This page builds a columnar polycrystal of copper with its columns along [111]. It turns
the grains so that every boundary is a high-angle boundary, and then relaxes the atoms.

## The unit along the columns

The columns run along z, so the unit has its [111] direction along z. A turn of 120° about
[111] leaves fcc unchanged, and a turn of 60° turns it into its twin.

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal, build_polycrystal

a = 3.615
unit = build_crystal(
    "fcc", a, elements="Cu", orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)]
)
unit.box.matrix[2, 2]  # 6.26 Å, three (111) planes
```

## Seeds on a triangular lattice

A rectangle of $d \times d\sqrt{3}$ contains two points of a triangular lattice with the
spacing $d$. Repeat it 3 × 2 times to get twelve grains 40 Å across:

```python
d = 40.0
cells = (3, 2)
pair = np.array([[0.0, 0.0, 0.0], [d / 2, d * np.sqrt(3) / 2, 0.0]])
seeds = np.vstack(
    [
        pair + [i * d, j * d * np.sqrt(3), 0.0]
        for i in range(cells[0])
        for j in range(cells[1])
    ]
)
len(seeds)  # 12
```

## Turns about the column axis

Each grain turns about z by its own angle. Because fcc looks the same after 120°, two
grains differ by at most 60°, and at 60° they are twins. If they differ by less than about
15°, their boundary is only a row of separate dislocations.

The points of a triangular lattice can be divided into three families so that no two
neighbors belong to the same one. Give the families the angles 0°, 20° and 40°, and add a
small random angle to each grain. Every boundary is then a high-angle boundary.

```python
from mdapy.build import rotations_about

family = [
    (i - k) % 3 for i in range(cells[0]) for j in range(cells[1]) for k in range(2)
]
rng = np.random.default_rng(3)
angles = 20.0 * np.array(family) + rng.uniform(-2.0, 2.0, len(seeds))
rotations = rotations_about("z", angles)
```

The box is no longer than the unit along z, so the polycrystal is columnar.
`build_polycrystal` sets the length of the box along z to that of the unit, and every
grain spans it.

```python
box = mp.Box([cells[0] * d, cells[1] * d * np.sqrt(3), 1.0])
columns = build_polycrystal(unit, box, seeds, orientations=rotations)
len(columns), columns.box.matrix[2, 2]  # 8531 atoms, 6.26 Å
```

## Relax

Relax the positions with the EAM potential of Zhou et al. for copper:

```python
from mdapy.calculators import EAM
from mdapy.simulation import minimize

result = minimize(columns, EAM.zhou(["Cu"]), max_force=0.05)
relaxed = result.system
result.converged  # True
```

## Every boundary is of high angle

Two grains meet if an atom of one has a neighbor in the other. Their misorientation is the
difference of their angles, up to multiples of the 120° of the [111] axis:

```python
grain = relaxed.table["grain"].to_numpy()
nl = mp.NeighborList.build(relaxed, 3.0)
across = grain[nl.i] < grain[nl.j]
pairs = np.stack([grain[nl.i][across], grain[nl.j][across]], axis=1)
pairs = np.unique(pairs, axis=0)  # each pair of grains that meet, once
turn = np.abs(angles[pairs[:, 0]] - angles[pairs[:, 1]]) % 120.0
misorientation = np.minimum(turn, 120.0 - turn)
len(pairs)  # 36: each grain meets six others
misorientation.min(), misorientation.max()  # 17.2 and 42.6 degrees
```

## A picture

Look down the columns, with the atoms colored by structure and by grain:

```python
from mdapy.identify import CommonNeighborAnalysis
from mdapy.visualization import render

cna = CommonNeighborAnalysis().compute(relaxed)
cna.counts()  # mostly fcc; boundaries "other"
render(
    relaxed,
    "images/columns.png",
    color=cna,
    view="top",
    width=1200,
    height=900,
    legend=True,
)
render(
    relaxed,
    "images/grains.png",
    color="grain",
    colormap="labels",
    view="top",
    width=1200,
    height=900,
    legend=True,
)
```

| By structure: fcc blue, hcp red, bcc amber, others white | By grain |
|---|---|
| ![Columnar grains colored by structure](images/columns.png) | ![Columnar grains colored by grain](images/grains.png) |

All boundaries are still there after the relaxation. Most of them are unbroken lines of
white atoms. The gaps, in which the crystal is continuous, are mostly between grains that
differ by only about 20°.

## See also

- [Polycrystals and twins](../structures/build/polycrystals.md) and [Energy
  minimization](../simulation/minimize.md).
- [EAM](../simulation/potentials/eam.md).
- [Common neighbor analysis](../analysis/cna.md) and
  [Rendering](../analysis/visualization/rendering.md).

Next: [A gradient polycrystal](gradient-polycrystals.md).
