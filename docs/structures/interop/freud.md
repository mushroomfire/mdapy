<!-- needs: freud -->
# freud

`to_freud` turns a `System` into the box and the points that the analyses of freud take,
and `from_freud` turns a box and points of freud into a `System`. Both are in
`mdapy.interop`.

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

Both functions need freud, which `pip install freud-analysis` installs.

## Parameters

| Function | Argument | Returns |
|---|---|---|
| `to_freud(system)` | a `System` in a right-handed box periodic in every direction | a `freud.box.Box` and (N, 3) float32 points |
| `from_freud(box, points)` | a three-dimensional `freud.box.Box` and (N, 3) points | a new `System` |

## Results

freud centers its boxes on the origin, puts the first box vector along x and the second in
the xy plane, and stores points in single precision.

`to_freud` returns a box in this orientation with the same shape as the box of the system.
The atoms are moved into the box and keep their fractional coordinates. If the box of the
system has another orientation, box and atoms are turned together, so distances and angles
do not change.

`from_freud` returns a system with the box vectors and the periodicity of the freud box.
The origin of its box is the corner of the freud box, so the points keep their
coordinates. The system contains positions only, because freud does not know the elements
or other columns.

!!! warning "freud with OVITO or LAMMPS in one process"
    freud, OVITO and the VORONOI package of LAMMPS each contain their own copy of the
    Voronoi library voro++, and the copies disturb each other within one process. With
    freud 3.6.1 and OVITO 3.18.0, the Voronoi tessellation of the package imported second
    crashes or never ends. With freud and LAMMPS, `compute voronoi/atom` of LAMMPS
    crashes. Run them in separate processes. With freud and OVITO, it also helps to import
    first the package whose Voronoi tessellation you need.

## Errors

Both functions raise
[`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter):

- `to_freud` for a box that is not periodic in every direction, because freud finds
  neighbors only in periodic boxes, and for a left-handed box;
- `from_freud` for a two-dimensional box.

## See also

- freud [boxes](https://freud.readthedocs.io/en/latest/modules/box.html).
- [MDAPY, OVITO and freud](../../performance/comparison.md) compares the speed of the
  analyses that they share.
