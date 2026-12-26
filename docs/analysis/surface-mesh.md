# Surface mesh

Atoms are points, but many questions are about the solid that they form: the area of a
particle, the volume of a void, the porosity of a foam. A surface mesh answers them. It is
a mesh of triangles through the outermost atoms, which separates the solid from the empty
space, such as the outside of a particle, the vacuum over a slab, or the voids and pores
in a crystal.

In MDAPY it is the class `SurfaceMesh`, which uses the alpha-shape method: space that a
probe sphere cannot enter belongs to the solid. With `regions=True` it also splits the
solid and the empty space into connected regions, finds the voids among them, and computes
the volume and the area of each.

The example cuts three voids into a copper crystal and measures them:

```python
import numpy as np
from mdapy.analysis import SurfaceMesh
from mdapy.build import build_crystal

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(14, 14, 14))
box = crystal.box
keep = np.ones(len(crystal), dtype=bool)
# voids of radius 7, 5 and 6 Å, the last around a corner of the box
for center, radius in [
    ((0.3, 0.3, 0.5), 7.0),
    ((0.7, 0.65, 0.4), 5.0),
    ((0, 0, 0), 6.0),
]:
    away = box.minimum_image(crystal["positions"] - np.array(center) @ box.matrix)
    keep &= np.linalg.norm(away, axis=1) > radius
system = crystal.filter(keep)

result = SurfaceMesh(radius=4.0, regions=True, surface=True).compute(system)
result.area  # Å², 1504: the walls of the voids
result.solid_volume  # Å³, 126360 of the 129631 of the box
regions = result.regions
voids = regions.voids  # the empty regions closed on every side: [1, 2, 3]
regions.volume[voids]  # Å³, [1181, 598, 1492]
regions.area[voids]  # Å², [536, 319, 649]
result.mesh  # TriangleMesh(166 vertices, 320 triangles, periodic)
system = system.with_columns(result)  # surface: the 166 atoms on it
```

In a box that is not periodic, a particle is surrounded by the exterior, an empty region
without an end:

```python
from mdapy import Box

block = build_crystal("fcc", 3.615, elements="Cu", repeat=(10, 10, 10))
middle = block.box.matrix.sum(axis=0) / 2
ball = block.filter(np.linalg.norm(block["positions"] - middle, axis=1) < 15)
particle = ball.with_box(Box(block.box.matrix, pbc=False))

outside = SurfaceMesh(regions=True).compute(particle)
outside.regions.exterior  # [True, False]: the space around, then the particle
outside.regions.volume  # Å³, [inf, 12062]
outside.area  # Å², 2570, through the centers of the outer atoms
```

The [renderer](visualization/rendering.md) draws the voids, each in its own color, and the
particle with its surface before and after smoothing:

```python
from mdapy.visualization import render, write_png

colors = np.array([(0.84, 0.37, 0.0), (0.0, 0.45, 0.7), (0.0, 0.62, 0.45)])
empty = regions.faces[:, 1]  # the empty region on the outer side of each triangle
pictures = [
    render(
        system,
        atoms=np.zeros(len(system), dtype=bool),
        mesh=result.mesh,
        mesh_color=colors[np.searchsorted(voids, empty)],
        width=500,
        height=500,
    )
]
for smoothing in (0, 8):
    mesh = SurfaceMesh(smoothing=smoothing).compute(particle).mesh
    pictures.append(
        render(particle, radius=0.5, mesh=mesh, box=False, width=500, height=500)
    )
write_png("images/surface-mesh.png", np.hstack(pictures))
```

![Voids in copper and the surface of a particle](images/surface-mesh.png)

*Left: the three voids. The one around a corner of the box is cut by the faces of the box
and appears in all eight corners. Middle: the surface of a copper particle, which passes
through the centers of its outer atoms; the atoms are drawn small. Right: the same surface
after 8 smoothing steps.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `radius` | float64 | 4 | Å | the radius of the probe sphere; it should be larger than the distance between neighbors, and must be smaller than the voids that you want to find |
| `smoothing` | int32 | 8 | | the number of smoothing steps, which round the mesh and do not change the volumes |
| `regions` | bool | `False` | | also split the solid and the empty space into regions, and find the voids |
| `surface` | bool | `False` | | also mark the atoms on the surface |

`compute(system, *, progress=None, cancel=None)` takes `progress` and `cancel` as [every
analysis](index.md#parameters) does, but no neighbor list. No two atoms may be at the same
position. Along a direction that is not periodic, the space outside the box is empty.

**The radius of the probe.** A small probe fits into small gaps. If it is smaller than the
largest gaps between the atoms of a perfect crystal, these count as empty. In fcc, bcc,
hcp and diamond, a radius larger than the distance between neighbors is always enough. If
it is as large as a void, the void is filled.

**Smoothing.** The volumes and areas of the regions do not depend on the smoothing. The
area of the mesh does.

## Results

`compute` returns a `SurfaceMeshResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `mesh` | `TriangleMesh` | the surface, with normals that point out of the solid |
| `atoms` | (V,) int64 | the index of the atom at each vertex of the mesh |
| `area` | float64 | the area of the surface in Å² |
| `solid_volume` | float64 | the volume of the solid in Å³ |
| `regions` | `SurfaceRegions` or `None` | the regions, with `regions=True` |
| `surface` | (N,) bool or `None` | whether each atom is on the surface, with `surface=True`; written to the column `surface` |

`SurfaceRegions` describes the R regions:

| Attribute | Type | Meaning |
|---|---|---|
| `solid` | (R,) bool | whether each region is solid |
| `volume` | (R,) float64 | the volume of each region in Å³, infinite for the exterior |
| `area` | (R,) float64 | the area of the surface around each region in Å² |
| `exterior` | (R,) bool | whether the region is the empty space around the atoms, which continues outside a box that is not periodic; when there is one, it is the first region |
| `periodic` | (R,) bool | whether the region connects to its own image across a periodic boundary and so has no end, such as the vacuum over a slab |
| `faces` | (F, 2) int64 | the solid region and the empty region on the two sides of each triangle of the mesh. A flat piece of atoms in one plane has no volume and is not a region; it is given as -1 |
| `voids` | (K,) int64 | the indices of the empty regions that are neither exterior nor periodic, so that the solid closes them on every side |

In a periodic box the volumes of the regions add up to the volume of the box. The vacuum
over a slab, which OVITO also calls a void, is `periodic` here and is not among the
`voids`.

### Triangle meshes

`mdapy.analysis.TriangleMesh` stores any mesh of triangles, also one that crosses periodic
boundaries:

| Attribute or method | Type | Meaning |
|---|---|---|
| `vertices` | (V, 3) float64 | the positions of the vertices in Å |
| `faces` | (F, 3) int64 | the three vertices of each triangle, counterclockwise when seen from the side to which the normal points |
| `shifts` | (F, 3, 3) int8 or `None` | the periodic image of each corner: corner k of triangle f is at `vertices[faces[f, k]] + shifts[f, k] @ box.matrix` |
| `box` | `Box` or `None` | the box of the periodic images |
| `corners()` | (F, 3, 3) float64 | the corners of each triangle in Å, with no triangle cut by the box |
| `areas` | (F,) float64 | the area of each triangle in Å² |
| `area` | float64 | the total area in Å² |
| `normals` | (F, 3) float64 | the unit normal of each triangle, zero for a triangle without area |
| `pieces()` | (T, 3, 3) float64, (T,) int64 | the triangles cut at the periodic faces of the box and moved into it, and the index of the triangle to which each piece belongs |

`TriangleMesh(vertices, faces, shifts=None, box=None)` creates a mesh, which cannot be
changed afterwards, like a `Box`. `render(system, mesh=...)` draws the `pieces()` of a
mesh. `mesh_color` is one color or one color per triangle, and `mesh_alpha` is the
opacity.

```python
mesh = result.mesh
corners = mesh.corners()  # (F, 3, 3) Å, each triangle whole
mesh.normals  # (F, 3) out of the solid: into the voids
pieces, triangle = mesh.pieces()  # in the box, for drawing elsewhere
```

## Errors

The constructor raises `InvalidParameter` when `radius` is not positive, or when
`smoothing` is not an integer of at least 0. `compute` raises it when a periodic box is so
short that an atom meets its own periodic image across a cell of the tessellation; replicate
the system first. It also raises it when two atoms are at the same position.

`TriangleMesh` raises `InvalidParameter`

- when an array has the wrong shape;
- when a vertex is not finite;
- when a face refers to a vertex that does not exist;
- when `shifts` are given without a box.

## Definition

**The solid.** The Delaunay tessellation divides the space between the atoms, periodic
images included, into tetrahedra. No atom is inside the sphere through the four corners of
a tetrahedron. A tetrahedron is solid when the radius $R$ of this sphere is smaller than
the radius $r$ of the probe,

$$
R < r ,
$$

and the other tetrahedra, and the space outside the tessellation, are empty. The solid is
the alpha shape of the atoms, and its volume is that of its tetrahedra.

**The surface.** The surface consists of the faces between a solid and an empty
tetrahedron, oriented so that their normals point to the empty side. Its vertices are the
atoms on it. When several sheets of the surface pass through one atom, as where two pores
touch at an atom, the mesh has one vertex for each sheet.

**The regions.** Solid tetrahedra that share faces form a region, and so do empty ones. A
region that meets its own periodic image has no end. Pores that touch only along a line
are separate regions, because no probe passes between them. OVITO also joins two empty
regions when their surfaces meet along an edge, so in a very porous solid it finds fewer
and larger empty regions. In fcc with 30 % and 50 % of the atoms removed at random it
finds 28 and 12, and MDAPY finds 38 and 79.

**The smoothing.** Smoothing moves every vertex $\mathbf x$ toward the mean of its $n$
neighbors along the edges of the mesh,

$$
\mathbf x \leftarrow \mathbf x + \frac{\lambda}{n} \sum_{k=1}^{n}
(\mathbf x_k - \mathbf x) ,
$$

once with $\lambda = 0.5$ and once with $\mu = 1/(0.1 - 1/\lambda) \approx -0.53$ in place
of $\lambda$ in each step. This is the method of Taubin, with the factors that OVITO uses.
It rounds the mesh without shrinking it.

**Perfect crystals.** The tessellation of a perfect crystal is not unique. For example, a
square of four atoms can be split into two triangles along either diagonal. MDAPY
therefore first moves the atoms by random displacements of up to $10^{-4}$ Å, always the
same ones, which decide every such case. The area and the volumes are the same for either
choice. The smoothed mesh can differ from that of OVITO where OVITO decided otherwise.

!!! quote "Please cite"
    [Edelsbrunner and Mücke (1994)](../reference/references.md#edelsbrunner1994)
    and [Stukowski (2014)](../reference/references.md#stukowski2014); with
    smoothing [Taubin (1995)](../reference/references.md#taubin1995).

## See also

- OVITO has the same analysis as [Construct surface
  mesh](https://docs.ovito.org/reference/pipelines/modifiers/construct_surface_mesh.html),
  with its alpha-shape method.
- [Voronoi analysis](voronoi.md) measures the empty space around single atoms.
- [Cluster analysis](clusters.md) finds groups of atoms.
