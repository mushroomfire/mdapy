# Isosurfaces and voxels

An isosurface is the surface on which a field has a given value, the level. It shows the
shape of a region that no single atom shows, such as a region of high density, of one
element, or of large strain. The field is given on a grid over the box, for example as a
property of the atoms averaged in bins along the three box vectors.

In MDAPY the function `isosurface` computes the surface. The function `voxel_faces` shows
the grid itself, as colored cells on the faces of the box. The example finds copper
precipitates in nickel from the local copper fraction:

```python
import numpy as np
from mdapy.analysis import SpatialBinning, isosurface
from mdapy.build import build_crystal
from mdapy.visualization import colormap, render, voxel_faces

# nickel with twelve spherical copper precipitates of radius 8 Å
nickel = build_crystal("fcc", 3.55, elements="Ni", repeat=(16, 16, 16))
box = nickel.box
centers = np.random.default_rng(3).random((12, 3))
step = box.to_fractional(nickel["positions"])[:, None, :] - centers
step -= np.round(step)
inside = (np.linalg.norm(step @ box.matrix, axis=-1) < 8).any(axis=1)
alloy = nickel.with_columns(
    element=np.where(inside, "Cu", "Ni"), copper=inside.astype(float)
)

# the copper fraction in 14 x 14 x 14 cells, and where it is one half
fraction = SpatialBinning("copper", 14, axes=(0, 1, 2)).compute(alloy)
surface = isosurface(fraction.values, box, 0.5)  # a TriangleMesh
surface.area  # Å²

render(alloy, "images/isosurface.png", atoms=[], mesh=surface, mesh_color="#c8a24a",
       width=600, height=600)  # fmt: skip
faces, values = voxel_faces(fraction.values, box)
render(alloy, "images/voxels.png", atoms=[], mesh=faces,
       mesh_color=colormap(values, "viridis", (0, 1)), width=600, height=600)  # fmt: skip
```

![Surfaces of copper precipitates](images/isosurface.png){ width="49%" }
![The copper fraction on the faces of the box](images/voxels.png){ width="49%" }

*Left: the surface where the copper fraction is one half, which encloses the precipitates.
Where it crosses a face of the box, it is cut there and continues at the opposite face.
Right: the copper fraction of the cells at the faces of the box, from pure nickel (purple)
to pure copper (yellow), where the faces cut the precipitates.*

## Parameters

`isosurface(values, box, level)` and `voxel_faces(values, box)`

| Name | Type | Unit | Meaning |
|---|---|---|---|
| `values` | (na, nb, nc) float64 | | the field at the centers of the cells of a grid that divides the box into na, nb and nc cells along a, b and c, such as `SpatialBinning(..., axes=(0, 1, 2)).compute(system).values` |
| `box` | `Box` | | the box that the grid divides |
| `level` | float64 | as the field | the value of the field on the surface |

The values must be finite. The mean of a property in a bin without atoms is NaN. Replace
it with `np.nan_to_num`, or use a sum or a density instead of the mean.

## Results

`isosurface` returns a [`TriangleMesh`](surface-mesh.md#results) with the triangles of the
surface. The normals point toward lower values, out of the regions above the level. The
surface continues across the periodic boundaries of the box. Along box vectors that are
not periodic, it ends at the outermost cell centers. The attribute `area` is the area in
Å². When the field does not cross the level, the mesh is empty.

`voxel_faces` returns two objects: a `TriangleMesh` of the six faces of the box, with two
triangles for each cell at each face, and the value of the cell of each triangle.
`colormap(values, name, value_range)` converts the values to colors, and
`render(mesh=..., mesh_color=...)` draws the faces as OVITO shows a voxel grid.

## Errors

Both functions raise `InvalidParameter` when the values are not a three-dimensional grid
of finite numbers. `isosurface` also raises it when the level is not finite.

## Definition

The method is that of marching tetrahedra:

1. **The dual grid.** The values of the field are at the centers of the cells. Eight
   neighboring centers are the corners of a cube of the dual grid. Along the periodic box
   vectors there are also cubes across the boundary.
2. **The tetrahedra.** Each cube is cut into six tetrahedra that share its diagonal from
   corner (0, 0, 0) to (1, 1, 1). Neighboring cubes are cut in the same way, so their
   faces match.
3. **The crossings.** A corner is inside when its value is above the level. In a
   tetrahedron with corners on both sides, the surface crosses each edge between an inside
   and an outside corner at the point where the field, linear along the edge, equals the
   level. This makes one triangle when one corner is alone on its side, and two triangles
   when two corners are inside.

Neighboring tetrahedra share the crossings on their common edges, so the surface has no
gaps. It is closed unless a region above the level reaches a box face that is not
periodic. Tetrahedra have no ambiguous cases, unlike the cubes of marching cubes.

## See also

- [Spatial binning](spatial-binning.md) computes the grids.
- [Surface mesh](surface-mesh.md) finds the surface of the solid that the atoms form.
- [Rendering](visualization/rendering.md#parameters) describes how to draw a mesh.
