# Cluster analysis

Cluster analysis finds the groups of atoms that are joined by bonds, for example
nanoparticles, droplets, precipitates or molecules. Two atoms are bonded when they are
closer than a cutoff, also across a periodic boundary. In MDAPY it is the class
`ClusterAnalysis`.

If you ask for them, it also computes the centers of mass and the radii of gyration of the
clusters, and positions in which no cluster is cut by the periodic boundaries:

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import ClusterAnalysis

# two groups of atoms far apart in a 30 Å box
rng = np.random.default_rng(0)
positions = np.vstack([rng.random((20, 3)) * 4, rng.random((10, 3)) * 4 + 15])
system = mp.System(positions, mp.Box(30.0), elements="Cu")

result = ClusterAnalysis(cutoff=3.0).compute(system)
result.sizes  # atoms in each cluster, largest first
system = system.with_columns(result)  # the column 'cluster'

clusters = ClusterAnalysis(cutoff=3.0, unwrap=True, center_of_mass=True, gyration=True)
result = clusters.compute(system)
result.center_of_mass, result.radius_of_gyration  # Å, of each cluster
whole = system.with_columns(
    positions=result.unwrapped
)  # no cluster cut by the boundaries
```

The next example draws copper particles, some of which touch, each cluster in its own
color:

```python
from mdapy.build import build_crystal
from mdapy.visualization import render

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(22, 22, 22))
rng = np.random.default_rng(3)
centers, radii = rng.uniform(15, 65, (9, 3)), rng.uniform(5, 10, 9)
distance = np.linalg.norm(crystal["positions"][:, None] - centers, axis=2)
particles = crystal.filter((distance < radii).any(axis=1))

found = ClusterAnalysis(cutoff=3.0).compute(particles)
found.sizes  # [396, 364, 322, 220, 79, 60, 48]: nine spheres, seven clusters
render(particles, "images/clusters.png", color=found.cluster, colormap="labels",
       box=False, width=800, height=600, legend="cluster")  # fmt: skip
```

![Clusters](images/clusters.png)

*Nine spheres cut from a copper crystal make seven clusters. Spheres that overlap, or that
come closer than the cutoff of 3 Å, are joined into one cluster.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `cutoff` | float64 | `None` | Å | atoms closer than it are bonded |
| `cutoffs` | dict of (str, str) to float64 | `None` | Å | instead of `cutoff`, a bond length for each pair of elements `(a, b)`, in either order; pairs not given are never bonded |
| `unwrap` | bool | `False` | | also give the positions with no cluster cut by the periodic boundaries |
| `center_of_mass` | bool | `False` | | also compute the mass and the center of mass of each cluster |
| `gyration` | bool | `False` | | also compute the gyration tensor and the radius of gyration of each cluster |

`compute(system, *, neighbors=None, progress=None, cancel=None)` takes the [arguments of
every analysis](index.md#parameters). If you pass a neighbor list, its cutoff must be at
least the largest cutoff of the analysis. `cutoffs` need an `element` column.

The centers of mass and the gyration use the masses of the `mass` column. Without this
column they use the masses of the elements, and without elements a mass of 1 for every
atom.

## Results

`compute` returns a `ClusterResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `cluster` | (N,) int64 | the cluster of each atom, numbered from 0 by decreasing size, equal sizes in the order of their first atom; its column `cluster` |
| `sizes` | (clusters,) int64 | the number of atoms of each cluster |
| `spanning` | (clusters,) bool | whether the cluster joins a periodic image of itself, spanning the box |
| `unwrapped` | (N, 3) float64 | positions in Å with no cluster cut by the periodic boundaries, the first atom of each cluster at its own position; with `unwrap`, else `None` |
| `masses` | (clusters,) float64 | the mass of each cluster in amu, or its number of atoms without masses; with `center_of_mass`, else `None` |
| `center_of_mass` | (clusters, 3) float64 | the center of mass of each cluster in Å; with `center_of_mass`, else `None` |
| `radius_of_gyration` | (clusters,) float64 | the radius of gyration $R_g$ of each cluster in Å; with `gyration`, else `None` |
| `gyration_tensor` | (clusters, 3, 3) float64 | the gyration tensor $G$ of each cluster in Å²; with `gyration`, else `None` |

## Errors

The constructor raises `InvalidParameter`

- when you give neither `cutoff` nor `cutoffs`, or both;
- when a cutoff is not positive;
- when `cutoffs` is empty or contains an unknown element.

`compute` raises `InvalidParameter` when the neighbor list does not fit, and
`MissingProperty` when you use `cutoffs` and the system has no `element` column.

## Definition

Two atoms are bonded when they are closer than the cutoff, or with `cutoffs` than the
cutoff of their two elements. Two atoms belong to the same cluster when a chain of bonds
connects them. An atom without bonds is a cluster of its own.

The unwrapped positions keep the first atom of each cluster where it is. Every other atom
is moved to the periodic image that is next to the atoms it is bonded to. With these
positions $\mathbf u_i$ and the masses $m_i$ of the atoms of a cluster of mass $M$, the
center of mass $\mathbf c$, the gyration tensor $G$ and the radius of gyration $R_g$ are

$$
\mathbf c = \frac{1}{M} \sum_i m_i \mathbf u_i , \qquad
G = \frac{1}{M} \sum_i m_i (\mathbf u_i - \mathbf c)(\mathbf u_i - \mathbf c)^T , \qquad
R_g = \sqrt{\operatorname{tr} G} .
$$

**Clusters that span the box.** A percolating network or a layer through the whole box is
bonded to its own periodic images. There is no way to place such a cluster without cutting
it. Its unwrapped positions, its center of mass and its gyration then depend on the order
in which the bonds are followed, and have no physical meaning. `spanning` is `True` for
these clusters.

## See also

- OVITO has the same analysis as [Cluster
  analysis](https://docs.ovito.org/reference/pipelines/modifiers/cluster_analysis.html).
- LAMMPS has it as
  [`compute cluster/atom`](https://docs.lammps.org/compute_cluster_atom.html).
