# Connected clusters

`VoronoiConnections` finds how the clusters around chosen atoms, such as the
icosahedra of a metallic glass, are connected: by a vertex, an edge or a face
that they share, or by interpenetrating; and the networks that the connections
make. For the Voronoi cells themselves use [Voronoi analysis](voronoi.md), for
atoms joined by the distance between them [cluster analysis](clusters.md).

The potential,
[`EAM.zhou`](../simulation/potentials/eam.md#potentials-of-zhou-johnson-and-wadley),
is not fitted to this alloy and stands here for the use of the functions.

```python
import numpy as np
from mdapy.analysis import VoronoiConnections
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics

# a small glass of Cu64Zr36: melted at 2000 K, cooled to 300 K in 8 ps
alloy = build_crystal("bcc", 3.2, repeat=(8, 8, 8))
alloy = random_alloy(alloy, {"Cu": 0.64, "Zr": 0.36}, seed=1)
with MolecularDynamics(alloy, EAM.zhou(["Cu", "Zr"]), timestep=0.002) as md:
    md.velocities(2000, seed=1)
    md.run(1500, ensemble="npt", temperature=2000, pressure=0.0)
    md.run(4000, ensemble="npt", temperature=(2000, 300), pressure=0.0)
    glass = md.system

connections = VoronoiConnections()  # of the icosahedra, <0, 0, 12, 0>
result = connections.compute(glass)
result.centers.sum()  # about 40 icosahedra among 1024 atoms
result.counts  # {'vertex': ..., 'edge': ..., ..., 'interpenetrating': ...}
result.sizes  # icosahedra in each network, largest first
result.spanning  # whether a network goes through the whole box
result.members.mean()  # the fraction of the atoms in icosahedra, shells included
```

The icosahedra that interpenetrate, those of one network in one color, with a rod
between each two centers:

```python
from mdapy.analysis import CoordinationPolyhedra
from mdapy.visualization import colormap, render

inner = VoronoiConnections(network="interpenetrating").compute(glass)
shown = inner.centers.copy()
shown[inner.centers] = inner.sizes[inner.cluster[inner.centers]] > 1
colors = colormap(inner.cluster, "labels")
shells = CoordinationPolyhedra(num_neighbors=12).compute(glass, atoms=shown)

pairs = np.array(inner.kinds)[inner.kind] == "interpenetrating"
i, j = inner.pairs[pairs].T
end = glass["positions"][j] + inner.shifts[pairs] @ glass.box.matrix
render(
    glass,
    "images/voronoi-connections.png",
    atoms=shown,
    color=colors,
    radius=0.6,
    mesh=shells.mesh,
    mesh_color=colors[shells.atoms[shells.owners]],
    mesh_alpha=0.35,
    lines=list(np.stack([glass["positions"][i], end], axis=1)),
    line_radius=0.2,
    line_color=(0.2, 0.2, 0.2),
    width=800,
    height=700,
)
```

![Networks of interpenetrating icosahedra in a glass](images/voronoi-connections.png)

*The icosahedra of a glass of 1024 atoms that interpenetrate with another, colored by
network: their centers, joined by rods, and their shells, which reach out of the
periodic box. The other atoms are not shown.*

## Is a network more than chance?

Clusters of a dozen atoms that fill a good part of a glass touch one another
wherever they are, so a large network, even one through the whole box, is no sign
of order by itself. Compare it with as many atoms drawn at random, which
`centers` takes in place of the index:

```python
rng = np.random.default_rng(0)
drawn = np.zeros(len(glass), dtype=bool)
drawn[rng.choice(len(glass), result.centers.sum(), replace=False)] = True
chance = connections.compute(glass, centers=drawn)
chance.counts, chance.sizes  # to compare with those of the icosahedra
```

[Leocmach and Tanaka (2012)](../reference/references.md#leocmach2012) found this
for hard spheres: their network of imperfect icosahedra percolates as particles
picked at random do.

## Parameters

`VoronoiConnections(index=(0, 0, 12, 0), *, network=("vertex", "edge", "face",
"four", "interpenetrating"), face_threshold=0.0, relative_face_threshold=0.0,
edge_threshold=0.0)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `index` | sequence of int32 | `(0, 0, 12, 0)` | | the Voronoi index of the centers: the number of faces with 3, 4, 5, ... edges; the numbers left out are zero |
| `network` | sequence of str | all five kinds | | the kinds of connections that join centers into a network; every kind is found and counted whatever it says |
| `face_threshold`, `relative_face_threshold`, `edge_threshold` | float64 | 0 | Å², , Å | the faces and edges that do not count, as in [Voronoi analysis](voronoi.md#parameters) |

`compute(system, *, centers=None, progress=None, cancel=None)` takes the
`progress` and `cancel` of [every analysis](index.md#parameters), and no neighbor
list. `centers`, (N,) bool, names the centers instead of the index: atoms of one
element, of several indices, or drawn at random.

## Results

A `VoronoiConnectionsResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `centers` | (N,) bool | whether an atom is a center |
| `pairs` | (P, 2) int64 | the two centers of each connection, the smaller index first; each connection is listed once |
| `shifts` | (P, 3) int64 | the periodic image of the second center: the vector between the two is `x[j] - x[i] + shifts @ box.matrix` |
| `shared` | (P,) int64 | the number of atoms in both shells |
| `kind` | (P,) int8 | the kind of each connection, an index into `kinds` |
| `kinds` | tuple of str | `("vertex", "edge", "face", "four", "interpenetrating")`; `np.array(result.kinds)[result.kind]` names the kind of each connection |
| `counts` | dict of str to int64 | the number of connections of each kind, each counted once: a center has 2 × `counts` / `centers.sum()` of them on average |
| `cluster` | (N,) int64 | the network of each center, numbered from 0 by decreasing size, a center without connections being one of its own; −1 for the other atoms; its column `cluster` |
| `sizes` | (clusters,) int64 | the number of centers in each network |
| `spanning` | (clusters,) bool | whether the network joins a periodic image of itself, going through the whole box |
| `members` | (N,) bool | whether an atom is a center or in the shell of one |

## Errors

The constructor raises `InvalidParameter` for an index with a negative number or
without any face, an unknown kind in `network` and the thresholds that
[Voronoi analysis](voronoi.md#errors) refuses; `compute` raises it for `centers` that
are not a boolean mask of the atoms, and for two atoms at the same position.

## Definition

The shell of a center is the atoms across the faces of its
[Voronoi cell](voronoi.md#definition) that count. Two centers are connected when
their shells share atoms or when one is in the shell of the other:

| Kind | The centers | Atoms shared |
|---|---|---|
| `interpenetrating` | are neighbors: a face between them counts, for one of them at least | any number; 5 for two icosahedra |
| `vertex` | are not neighbors | 1 |
| `edge` | are not neighbors | 2 |
| `face` | are not neighbors | 3 |
| `four` | are not neighbors | 4 or more; rare between icosahedra |

The periodic images of an atom are different atoms. The kinds are those of
[Soklaski et al. (2013)](../reference/references.md#soklaski2013); [Ding et al.
(2015)](../reference/references.md#ding2015) sort the second neighbors of a glass by
the atoms shared alone, one to four.

In the cubic Laves phase C15, such as Cu<sub>2</sub>Mg, every atom of the smaller
kind is the center of an icosahedron with 6 interpenetrating neighbors, and is
connected to 18 others by a vertex, 6 by an edge and 12 by a face.

In glasses cooled at 1 K/ps as by Soklaski et al., with the same potential, and counted at 300 K,
29 ± 1 % of the atoms of Cu<sub>50</sub>Zr<sub>50</sub> and 57 ± 1 % of those of
Cu<sub>64</sub>Zr<sub>36</sub> are in icosahedra (8 samples of 2000 atoms each, standard errors);
they give roughly 28 % and 53 %, from 3 samples.

!!! quote "Please cite"
    [Soklaski et al. (2013)](../reference/references.md#soklaski2013).

## See also

- [Voronoi analysis](voronoi.md), the cells, their faces and their indices.
- [Cluster analysis](clusters.md), atoms joined by a distance.
