# Point defects, stacking faults and surfaces

To calculate the energy of a vacancy, a stacking fault or a surface, you compare a crystal
that contains it with a perfect one. These functions build the crystals with the defects:

- `add_vacancies`, `add_interstitials` and `substitute` create point defects.
- `slip` moves the atoms above a plane, which creates a stacking fault.
- `add_vacuum` makes the box longer, so that a crystal becomes a slab with two surfaces.

```python
import numpy as np
from mdapy.build import (
    add_interstitials,
    add_vacancies,
    add_vacuum,
    build_crystal,
    slip,
    substitute,
)

a = 3.615
copper = build_crystal("fcc", a, elements="Cu", repeat=(4, 4, 4))
vacancy = add_vacancies(copper, atoms=[0])
octahedral = add_interstitials(copper, "Cu", positions=[[a / 2, a / 2, a / 2]])
hydrogen = add_interstitials(copper, "H", 10, min_distance=1.5, seed=1)
nickel = substitute(copper, "Ni", 5, seed=2)

# an intrinsic stacking fault: slip by 1/6 [11-2] on a (111) plane
layers = build_crystal(
    "fcc",
    a,
    elements="Cu",
    orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
    repeat=(4, 6, 6),
)
fault = slip(layers, [a / np.sqrt(6), 0, 0])
slab = add_vacuum(layers, 15.0)  # two (111) surfaces
```

This draws three of these structures, colored by [common neighbor
analysis](../../analysis/cna.md):

```python
from mdapy.identify import CommonNeighborAnalysis
from mdapy.visualization import render, write_png

cna = CommonNeighborAnalysis()
vacancies = add_vacancies(
    build_crystal("fcc", a, elements="Cu", repeat=(8, 8, 8)), 6, seed=3
)
around = cna.compute(vacancies)
pictures = [
    render(
        vacancies,
        atoms=around.structure != 1,
        color=around,
        width=500,
        height=500,
        legend=True,
    ),
    render(
        fault,
        color=cna.compute(fault),
        view="front",
        width=500,
        height=500,
        legend=True,
    ),
    render(
        slab, color=cna.compute(slab), view="front", width=500, height=500, legend=True
    ),
]
write_png("images/defects.png", np.hstack(pictures))
```

![Point and planar defects](images/defects.png)

*Left: six vacancies in copper. Only the twelve neighbors of each vacancy are drawn, which
are no longer fcc. Middle: the intrinsic stacking fault seen along y, with two (111)
planes of hcp (red) in fcc (blue). Right: the slab, whose (111) surfaces (white) face the
vacuum.*

## Parameters

| Function | What it does |
|---|---|
| `add_vacancies(system, count=None, *, atoms=None, seed=None)` | removes `count` atoms at random, or the given `atoms` (indices or a boolean mask) |
| `substitute(system, element, count=None, *, atoms=None, seed=None)` | changes `count` atoms at random, or the given `atoms`, to `element` |
| `add_interstitials(system, element, count=None, *, positions=None, min_distance=1.0, seed=None, attempts=1000)` | adds atoms of `element`, either at the (M, 3) `positions` in Å or `count` atoms at random positions. A random position is at least `min_distance` Å from every other atom, and up to `attempts` positions are tried for each atom |
| `slip(system, displacement, *, height=None, axis=2)` | moves the atoms above a plane by `displacement`, a vector in Å in that plane. The plane is at the fractional coordinate `height` (default 0.5) along the box vector `axis` and contains the other two box vectors |
| `add_vacuum(system, thickness, *, axis=2)` | makes the box vector `axis` longer by `thickness` Å |

`axis` is 0, 1, 2 or `"x"`, `"y"`, `"z"`. `seed` is an integer or a
`numpy.random.Generator`, and the same seed gives the same choice.

## Results

Each function returns a new [`System`](../system.md):

- `add_vacancies` keeps the remaining atoms in their order.
- `substitute` keeps the order of all atoms. If the system has no elements, the other
  atoms get `"X"`. Masses and types follow the elements as in
  [`random_alloy`](alloys.md#results).
- `add_interstitials` puts the new atoms after the others. They get the `mass` of their
  element, and their `id`s continue from the largest. If the element already has exactly
  one `type` in the system, they get that type; otherwise the `type` column is removed. In
  other columns of numbers they get 0, so they have no charge or velocity, and they are
  `movable`. In columns of text they get the value of the first atom.
- `slip` keeps the order of the atoms. If the axis is periodic, the box vector moves with
  the atoms. The crystal then slips on one plane only, and not on a second one where the
  box repeats.
- `add_vacuum` keeps the periodicity. Along a periodic axis it first moves every atom into
  the box, together with its `image` if the system has that column. The slab then has two
  surfaces at the boundary of the box, which face each other across the vacuum. Along the
  box vector, their outermost layers are `thickness` plus one layer spacing apart. If a
  layer lies on the boundary, atoms that are slightly below it, as in a relaxed or hot
  crystal, move to the other surface, so shift such a crystal first. Along an axis that is
  not periodic, no atom moves, and the surfaces need not be at the boundary.

## Errors

The functions raise `InvalidParameter` when

- an element or an axis is unknown;
- you give both or neither of `count` and `atoms`, or of `count` and `positions`;
- `count` is out of range, an index is repeated or out of range, or a mask has the wrong
  length;
- no place for an interstitial is found after `attempts` tries;
- the displacement of `slip` does not lie in the plane;
- `thickness` or `min_distance` is negative.

## See also

- [Surfaces and slip systems](slip-systems.md) lists the orientations of the common
  surfaces and slip systems, their energies, and the shuffle and glide planes of diamond.
