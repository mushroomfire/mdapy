<!-- needs: freud -->
# freud

`mdapy.interop.to_freud` gives the box and the points that the analyses of
freud take, and `from_freud` makes a `System` of them.

```python
import freud
from mdapy.build import build_crystal
from mdapy.interop import from_freud, to_freud

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))
box, points = to_freud(crystal)
rdf = freud.density.RDF(bins=100, r_max=6.0).compute((box, points))
rdf.bin_centers[rdf.rdf.argmax()]  # 2.55 Å, the nearest neighbors
q6 = freud.order.Steinhardt(6).compute((box, points), {"num_neighbors": 12})
q6.particle_order[0]  # 0.575, the q6 of fcc
back = from_freud(box, points)
```

Both need freud (`pip install freud-analysis`).

## Parameters

| Function | Argument | Returns |
|---|---|---|
| `to_freud(system)` | a `System` in a right-handed box periodic in every direction | a `freud.box.Box` and (N, 3) float32 points |
| `from_freud(box, points)` | a three-dimensional `freud.box.Box` and (N, 3) points | a new `System` |

## Results

freud keeps a box with its first vector along x and its second in the xy
plane, centered on the origin, and points in single precision.
`to_freud` gives that box, of the same shape as the box of the system, and
the atoms in it: their fractional coordinates are the same, moved into the
box. The box and the atoms of a system in another orientation are turned
together, so distances and angles do not change.

`from_freud` gives a box with freud's vectors, its origin at the corner of
the box centered on the origin, and the periodicity of the freud box.

!!! warning "freud with OVITO or LAMMPS in one process"
    freud, OVITO and the VORONOI package of LAMMPS each hold the Voronoi
    library voro++. With freud 3.6.1 and OVITO 3.18.0 in one process, the
    Voronoi tessellation of whichever was imported second crashes or never
    ends; with freud and LAMMPS, `compute voronoi/atom` of LAMMPS crashes. Run
    them in separate processes, or, of freud and OVITO, import the one whose
    Voronoi tessellation you need first.

## Errors

`to_freud` raises
[`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)
for a box not periodic in every direction, as freud finds neighbors only in
such boxes, and for a left-handed box; `from_freud` raises it for a
two-dimensional box.

## See also

- freud [boxes](https://freud.readthedocs.io/en/latest/modules/box.html).
- [MDAPY, OVITO and freud](../../performance/comparison.md): timings of the
  analyses they share.
