# Ring statistics

In a network of bonds, such as silica, amorphous silicon, carbon or ice, the atoms form
rings: closed paths that lead from bond to bond back to the first atom. The sizes of the
rings describe the network beyond the nearest neighbors. Crystalline silicon and graphene,
for example, have only rings of six atoms, while a glass has rings of several sizes.

In MDAPY the class `RingStatistics` finds them. It counts the shortest-path rings of
Franzblau, in which no two atoms are closer through the network than along the ring. The
result contains each ring, the number of rings of each size and the number of rings that
each atom is in:

```python
import numpy as np
from mdapy.analysis import RingStatistics
from mdapy.build import build_crystal
from mdapy.visualization import colormap, render

# graphene with a Stone-Wales defect: one bond turned by 90 degrees
sheet = build_crystal("graphene", 2.46, c=10.0, elements="C", repeat=(8, 8, 1))
x = sheet["positions"].copy()
middle = sheet.box.matrix.sum(axis=0) / 2
first = int(np.argmin(np.linalg.norm(x[:, :2] - middle[:2], axis=1)))
second = int(np.argsort(np.linalg.norm(x - x[first], axis=1))[1])
center = (x[first] + x[second]) / 2
turn = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
x[[first, second]] = center + (x[[first, second]] - center) @ turn.T
defect = sheet.with_columns(positions=x)

rings = RingStatistics(8, cutoff=1.7).compute(defect)
rings.counts  # [0, 0, 0, 0, 0, 2, 60, 2, 0]: two pentagons, two heptagons
rings.atoms[0], rings.sizes[0]  # the atoms of the first ring and its size
defect = defect.with_columns(rings)  # the number of rings of each atom

mesh, ring = rings.polygons(defect)  # a fan of triangles about each ring
size = rings.sizes[ring]
named = {f"{n} atoms": colormap([n], "coolwarm", (5, 7))[0] for n in (5, 6, 7)}
render(defect, "images/rings.png", radius=0.35, bonds=1.7, mesh=mesh,
       mesh_color=colormap(size, "coolwarm", (5, 7)), view="top", box=False,
       legend=named, width=860, height=520)  # fmt: skip
```

![Rings of a Stone–Wales defect](images/rings.png)

*The rings of graphene with a Stone–Wales defect, colored by their size. The turned bond
makes two pentagons (blue) and two heptagons (red) among the hexagons.*

## Parameters

`RingStatistics(max_size=8, *, min_size=3, cutoff=None, cutoffs=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `max_size` | int32 | 8 | | the largest ring, at most 36 |
| `min_size` | int32 | 3 | | the smallest ring, at least 3 |
| `cutoff` | float64 | `None` | Å | atoms closer than it are bonded |
| `cutoffs` | dict of (str, str) to float64 | `None` | Å | the bond length of each pair of elements `(a, b)`, in either order; pairs not given are never bonded, as for [clusters](clusters.md) |

Without `cutoff` or `cutoffs`, MDAPY uses the bonds in the
[topology](../structures/topology.md) of the system, for example those of a LAMMPS data
file. Each bond joins the nearest periodic images of its two atoms.

`compute(system, *, progress=None, cancel=None)` takes `progress` and `cancel` as [every
analysis](index.md#parameters) does. It takes no neighbor list.

**Cost.** The time grows with the number of paths from each atom that are up to half as
long as the largest ring. For 1000 atoms of diamond, rings of up to 8 atoms take about
0.02 s, those of up to 12 atoms a few tenths of a second and those of up to 14 atoms about
2 s on 10 cores.

## Results

`compute` returns a `RingResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `atoms` | (M, max_size) int64 | the atoms of each ring in order around it, from its atom of the smallest index on toward the smaller of its two neighbors; -1 after the last |
| `shifts` | (M, max_size, 3) int32 | the periodic image of each atom of a ring relative to its first atom, so that `positions[atoms] + shifts @ box.matrix` is the ring whole |
| `sizes` | (M,) int64 | the number of atoms of each ring |
| `counts` | (max_size + 1,) int64 | the number of rings of each size |
| `per_atom` | (N,) int64 | the number of rings each atom is in; its column `rings` |

The rings are sorted by their first atom, then by their size and then by their other
atoms.

To draw the rings, call `polygons(system)`. It returns a `TriangleMesh`, in which each
ring is a fan of triangles around its center, and the ring that each triangle belongs to.
Pass them to `render(mesh=..., mesh_color=...)` as in the example.

## Errors

The constructor raises `InvalidParameter`

- when `min_size` or `max_size` is not an integer, or they do not satisfy 3 ≤ `min_size` ≤
  `max_size` ≤ 36;
- when you give both `cutoff` and `cutoffs`;
- when a cutoff is not positive;
- when `cutoffs` is empty or contains an unknown element.

`compute` raises `MissingProperty` when you give no cutoff and the topology of the system
has no bonds, and when you use `cutoffs` and the system has no `element` column.

## Definition

A ring is a closed path of bonds through distinct atoms. Two periodic images of an atom
are different atoms. A path that goes around a periodic box is therefore not a ring,
however small the box is.

Number the atoms of a ring of $n$ atoms along the ring, so that atom $i$ is at the place
$k_i$. The ring is a shortest-path ring when

$$
d(i, j) = \min(|k_i - k_j|,\; n - |k_i - k_j|)
$$

for every two of its atoms $i$ and $j$. Here $d(i, j)$ is the number of bonds of the
shortest path between them in the whole network, and the right side is the smaller number
of bonds along the ring. If a shorter path between two atoms exists elsewhere in the
network, this shortcut divides the ring into two smaller rings, and the ring is not
counted.

**Several paths of the same length.** Two atoms can be joined by several shortest paths.
Every two of these paths that share no other atom then make a shortest-path ring, if it
has no shortcut between other atoms. In a cube, two opposite corners are three bonds
apart, and the cube has four such rings of six atoms besides its six faces. In our tests,
OVITO finds the same rings; by default it leaves out those of three atoms. Other
definitions, such as primitive or strong rings, keep fewer.

**How the rings are found.** MDAPY finds each ring from its atom with the smallest index.
A breadth-first search from this atom gives all shortest paths up to half the size of the
largest ring. A ring of $2k$ atoms consists of two such paths to an atom $k$ bonds away. A
ring of $2k + 1$ atoms consists of two paths to the two ends of a bond, both $k$ bonds
away. The two paths must share no other atom. MDAPY then keeps the ring if no two of its
atoms have a shortcut.

## See also

- The [cluster analysis](clusters.md) finds the atoms that are joined by the same bonds.
- OVITO has the same analysis as [Find
  rings](https://docs.ovito.org/reference/pipelines/modifiers/find_rings.html).

!!! quote "Please cite"
    [Franzblau (1991)](../reference/references.md#franzblau1991).
