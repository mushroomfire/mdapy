# Graphene on grain boundaries

`add_graphene` puts graphene on the grain boundaries of a polycrystal made by
[`build_polycrystal`](polycrystals.md). It covers the faces between the grains with one or
more layers, on all faces or on a part of them.

```python
from mdapy.build import add_graphene, build_crystal, build_polycrystal

copper = build_polycrystal(build_crystal("fcc", 3.615, elements="Cu"), 60.0, 6, seed=1)
composite = add_graphene(copper, layers=2, coverage=0.6, seed=2)
composite.table["element"].value_counts()  # Cu and C
```

The next example compares three cases: one layer on every boundary, two layers on every
boundary, and one layer on half the area of the boundaries. It draws a slice 10 Å thick
and colors the atoms by [polyhedral template matching](../../analysis/ptm.md), which also
recognizes graphene:

```python
import numpy as np
from mdapy.identify import PolyhedralTemplateMatching
from mdapy.visualization import render, write_png

ptm = PolyhedralTemplateMatching(("fcc", "hcp", "bcc", "graphene"))
pictures = []
for layers, coverage in ((1, 1.0), (2, 1.0), (1, 0.5)):
    composite = add_graphene(copper, layers=layers, coverage=coverage, seed=2)
    structures = ptm.compute(composite)
    middle = np.abs(composite["positions.y"] - 30.0) < 5.0
    pictures.append(
        render(
            composite,
            atoms=middle,
            color=structures,
            view="front",
            legend=True,
            width=600,
            height=460,
        )
    )
write_png("images/graphene.png", np.hstack(pictures))
```

![Graphene on the boundaries of a copper polycrystal](images/graphene.png)

*Slices through a copper polycrystal of six grains with graphene on its boundaries: one
layer on every boundary (left), two layers (middle), and one layer on half the area of the
boundaries (right). The copper inside the grains is fcc and the carbon is graphene, except
at the edges of the pieces, where it is shown as other. The copper next to the carbon is
shown as other, because some of its neighbors were removed to make room. A relaxation
closes this gap.*

## Parameters

`mdapy.build.add_graphene(polycrystal, *, layers=1, coverage=1.0, clearance=3.0, bond=1.42, spacing=3.35, seed=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `polycrystal` | `System` | | | a polycrystal from `build_polycrystal`, with `info["seeds"]` and a `grain` column |
| `layers` | int32 | 1 | | the number of graphene layers on each face; they are AB stacked and centered on the face |
| `coverage` | float64 | 1 | | the fraction of the boundary area to cover, from 0 to 1 |
| `clearance` | float64 | 3.0 | Å | atoms of the polycrystal closer than this to a carbon atom are removed; the default is about the distance between graphene and copper |
| `bond` | float64 | 1.42 | Å | the length of the carbon–carbon bond |
| `spacing` | float64 | 3.35 | Å | the distance between graphene layers |
| `seed` | int64 or `numpy.random.Generator` | | | random seed for the choice of the faces and for the orientations of the graphene |

A face is the common face of the Voronoi cells of two grains. It gets one flat piece of
graphene, which has a random orientation in the plane and a random shift, and is cut to
the shape of the face.

- **Coverage.** Whole faces are covered in random order until the fraction `coverage` is
  reached. The covered area can therefore be somewhat larger than requested.
- **Several layers at an edge.** Where two faces meet, a layer that lies off the middle of
  its face ends at the plane halfway between the two faces. The layers of the two faces
  meet there and do not pass through each other.
- **Joints.** Where faces meet, the pieces are not bonded to each other. If two carbon
  atoms of different faces are closer than 0.85 bond lengths, one of them is left out.

## Results

The result contains the remaining atoms of the polycrystal, followed by the carbon atoms,
whose `grain` is −1. The box, the topology and `info` are those of the polycrystal.

The carbon atoms get the other columns of the polycrystal in the way
[`combine`](combine.md) fills them: the mass of carbon, a type of their own, ids that
continue from the largest one, and zeros elsewhere.

If no face is covered, `add_graphene` returns the polycrystal itself. This happens for
`coverage=0` and for a polycrystal of one grain.

## Errors

- `MissingProperty`: the system has no `info["seeds"]` or no `grain` column.
- `InvalidParameter`: `layers` is below one, `coverage` is outside 0 to 1, or a length is
  not positive.
