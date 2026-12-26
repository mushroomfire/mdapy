# Connected clusters

In many metallic glasses, some atoms are the centers of icosahedra: an atom with twelve
neighbors, seen in its [Voronoi cell](voronoi.md) as twelve faces with five edges each.
These icosahedra are often connected to each other. Two of them can share a vertex, an
edge or a face, or they can interpenetrate, so that each center belongs to the shell of
the other. The connections join them into networks.

In MDAPY the class `VoronoiConnections` finds these connections and networks, for
icosahedra or for clusters with any other Voronoi index. To group atoms by the distance
between them, use [cluster analysis](clusters.md) instead.

The example makes a small glass. Its potential,
[`EAM.zhou`](../simulation/potentials/eam.md#potentials-of-zhou-johnson-and-wadley), was
not fitted to this alloy and serves only to show the functions:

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
result.centers.sum()  # some 25 to 40 icosahedra among 1024 atoms, by the run
result.counts  # {'vertex': ..., 'edge': ..., ..., 'interpenetrating': ...}
result.sizes  # icosahedra in each network, largest first
result.spanning  # whether a network goes through the whole box
result.members.mean()  # the fraction of the atoms in icosahedra, shells included
```

The next example draws the icosahedra that interpenetrate. Each network has its own color,
and a rod joins every two connected centers:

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

*The interpenetrating icosahedra in a glass of 1024 atoms, colored by network. The small
spheres are their centers, joined by rods, and the translucent polyhedra are their shells,
which reach out of the periodic box. The other atoms are not shown.*

## Is a network more than chance?

Clusters of about a dozen atoms touch each other often when they fill a good part of a
glass, wherever they are. A large network, even one that goes through the whole box, is
therefore no sign of order by itself. Compare it with the networks around the same number
of atoms drawn at random. You can pass such atoms as `centers` in place of the index:

```python
rng = np.random.default_rng(0)
drawn = np.zeros(len(glass), dtype=bool)
drawn[rng.choice(len(glass), result.centers.sum(), replace=False)] = True
chance = connections.compute(glass, centers=drawn)
chance.counts, chance.sizes  # to compare with those of the icosahedra
```

[Leocmach and Tanaka (2012)](../reference/references.md#leocmach2012) made this comparison
for hard spheres. Their network of imperfect icosahedra percolates in the same way as
particles picked at random.

## Parameters

`VoronoiConnections(index=(0, 0, 12, 0), *, network=("vertex", "edge", "face",
"four", "interpenetrating"), face_threshold=0.0, relative_face_threshold=0.0,
edge_threshold=0.0)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `index` | sequence of int32 | `(0, 0, 12, 0)` | | the Voronoi index of the centers: the number of faces with 3, 4, 5, ... edges; the numbers left out are zero |
| `network` | sequence of str | all five kinds | | the kinds of connections that join centers into a network; all kinds are found and counted in any case |
| `face_threshold`, `relative_face_threshold`, `edge_threshold` | float64 | 0 | Å², , Å | the faces and edges that do not count, as in [Voronoi analysis](voronoi.md#parameters) |

`compute(system, *, centers=None, progress=None, cancel=None)` takes `progress` and
`cancel` as [every analysis](index.md#parameters) does. It takes no neighbor list.
`centers`, (N,) bool, chooses the centers directly instead of the index, for example the
atoms of one element, the atoms with one of several indices, or atoms drawn at random.

## Results

`compute` returns a `VoronoiConnectionsResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `centers` | (N,) bool | whether an atom is a center |
| `pairs` | (P, 2) int64 | the two centers of each connection, the smaller index first; each connection is listed once |
| `shifts` | (P, 3) int64 | the periodic image of the second center: the vector between the two is `x[j] - x[i] + shifts @ box.matrix` |
| `shared` | (P,) int64 | the number of atoms in both shells |
| `kind` | (P,) int8 | the kind of each connection, an index into `kinds` |
| `kinds` | tuple of str | `("vertex", "edge", "face", "four", "interpenetrating")`; `np.array(result.kinds)[result.kind]` names the kind of each connection |
| `counts` | dict of str to int64 | the number of connections of each kind, each counted once: a center has 2 × `counts` / `centers.sum()` of them on average |
| `cluster` | (N,) int64 | the network of each center, numbered from 0 by decreasing size; a center without connections is a network of its own; −1 for the other atoms; its column `cluster` |
| `sizes` | (clusters,) int64 | the number of centers in each network |
| `spanning` | (clusters,) bool | whether the network joins a periodic image of itself and so goes through the whole box |
| `members` | (N,) bool | whether an atom is a center or in the shell of one |

## Errors

The constructor raises `InvalidParameter`

- when `index` contains a negative number or no face at all;
- when `network` is empty or contains an unknown kind;
- when a threshold is one that the [Voronoi analysis](voronoi.md#errors) refuses.

`compute` raises it when `centers` is not a boolean mask of the atoms, and when two atoms
are at the same position.

## Definition

The shell of a center consists of the atoms across those faces of its [Voronoi
cell](voronoi.md#definition) that count. Two centers are connected when their shells share
atoms, or when one center is in the shell of the other. The table gives the kinds of
connections:

| Kind | The centers | Atoms shared |
|---|---|---|
| `interpenetrating` | are neighbors: a face between them counts, for one of them at least | any number; 5 for two icosahedra |
| `vertex` | are not neighbors | 1 |
| `edge` | are not neighbors | 2 |
| `face` | are not neighbors | 3 |
| `four` | are not neighbors | 4 or more; rare between icosahedra |

Two periodic images of an atom are different atoms here. The kinds are those of [Soklaski
et al. (2013)](../reference/references.md#soklaski2013). [Ding et al.
(2015)](../reference/references.md#ding2015) sort the second neighbors in a glass only by
the number of shared atoms, from one to four.

**An example with known numbers.** In the cubic Laves phase C15, such as Cu<sub>2</sub>Mg,
every atom of the smaller element is the center of an icosahedron. It interpenetrates with
6 other icosahedra, and it shares a vertex with 18, an edge with 6 and a face with 12.

**Comparison with published glasses.** Glasses of the compositions that Soklaski et al.
studied were cooled at 1 K/ps with their potential, and the icosahedra were counted at
300 K. In 8 samples of 2000 atoms for each composition, 29 ± 1 % of the atoms of
Cu<sub>50</sub>Zr<sub>50</sub> and 57 ± 1 % of those of Cu<sub>64</sub>Zr<sub>36</sub> are
in icosahedra (mean and standard error). Soklaski et al. give about 28 % and 53 %, from 3
samples.

!!! quote "Please cite"
    [Soklaski et al. (2013)](../reference/references.md#soklaski2013).

## See also

- The [Voronoi analysis](voronoi.md) gives the cells, their faces and their indices.
- The [cluster analysis](clusters.md) joins atoms by the distance between them.
