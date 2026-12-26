# Coordination polyhedra

Many crystals are easiest to understand as a packing of polyhedra, such as the oxygen
octahedra around the titanium of a perovskite or the tetrahedra of a silicate. The
coordination polyhedron of an atom is the convex hull of its neighbors.
`CoordinationPolyhedra` builds these polyhedra as one triangle mesh, which
[`render`](rendering.md) draws, and computes the volume of each.

The example builds and draws the TiO₆ octahedra of SrTiO₃:

```python
import numpy as np
from mdapy.analysis import CoordinationPolyhedra
from mdapy.build import build_crystal
from mdapy.visualization import render

srtio3 = build_crystal(
    "perovskite", 3.905, elements=["Sr", "Ti", "O"], repeat=(3, 3, 3)
)
titanium = np.asarray(srtio3["element"]) == "Ti"
octahedra = CoordinationPolyhedra(2.2).compute(srtio3, atoms=titanium)
octahedra.volumes  # 27 octahedra of 4/3 (a/2)³ = 9.92 Å³

# the octahedra in blue, strontium and oxygen as small atoms
strontium = np.asarray(srtio3["element"]) == "Sr"
render(
    srtio3,
    "images/polyhedra.png",
    atoms=~titanium,
    radius=np.where(strontium, 0.9, 0.45),
    mesh=octahedra.mesh,
    mesh_color="#4f86c6",
    mesh_alpha=0.85,
    view=(-1.0, -0.6, -0.45),
    width=600,
    height=600,
    legend=True,
)
```

![Octahedra of a perovskite](images/polyhedra.png)

*SrTiO₃ repeated 3 × 3 × 3 times. The TiO₆ octahedra are blue, with oxygen (red) at their
corners and strontium (green) between them. Octahedra around atoms on the faces of the box
are complete and extend out of the box.*

To color each polyhedron on its own, give `mesh_color` one color per triangle. For
example, `colors[octahedra.atoms[octahedra.owners]]` is the color of the atom in the
middle of each.

## Parameters

`CoordinationPolyhedra(cutoff=None, *, num_neighbors=None, bonds=False)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `cutoff` | float64 | | Å | use the neighbors closer than this distance |
| `num_neighbors` | int32 | | | use this number of nearest neighbors |
| `bonds` | bool | `False` | | use the atoms bonded to each atom, from the bonds of the [topology](../../structures/topology.md), as OVITO does |

Give exactly one of them.

`compute(system, *, atoms=None)` builds the polyhedra around the atoms that you select
with a boolean mask or indices, or around all atoms by default. It finds neighbors across
the periodic boundaries with the [neighbor lists](../../structures/neighbor.md) of MDAPY.
Each polyhedron is complete, even if it extends out of the box. Neighbors in one plane
form one face, which is cut into triangles.

## Results

`compute` returns a `CoordinationPolyhedraResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `mesh` | `TriangleMesh` | the triangles of all polyhedra, counterclockwise when seen from outside; the vertices are the periodic images of the neighbors next to the atom |
| `atoms` | (M,) int64 | the index of the atom in the middle of each polyhedron |
| `owners` | (F,) int64 | the polyhedron to which each triangle belongs, an index into `atoms` |
| `volumes` | (M,) float64 | the volume of each polyhedron in Å³; 0 when an atom has fewer than four neighbors, or when they are all in one plane |

## Errors

The constructor raises `InvalidParameter` unless you give exactly one of `cutoff`,
`num_neighbors` and `bonds`. `compute` raises it when `atoms` is not a mask or indices of
the system, and in the same cases as
[`NeighborList.build`](../../structures/neighbor.md#building). It raises `MissingProperty`
when `bonds` is used and the system has no bonds.
