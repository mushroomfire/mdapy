# Grain segmentation

`GrainSegmentation` finds the grains of a polycrystal. A grain is a group of crystalline
atoms whose lattices have nearly the same orientation, which [polyhedral template
matching](ptm.md) computes for each atom. The result contains the size, the orientation,
the center of mass and the radius of each grain. The method is that of OVITO's Grain
segmentation.

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal, build_polycrystal
from mdapy.identify import GrainSegmentation

# eight grains of copper, the atoms displaced by about 0.04 Å
copper = build_crystal("fcc", 3.615, elements="Cu")
grains = build_polycrystal(copper, mp.Box(60.0), 8, seed=2)
shake = np.random.default_rng(0).normal(0, 0.04, (len(grains), 3))
grains = grains.with_columns(positions=grains["positions"] + shake)

result = GrainSegmentation().compute(grains)
result.count  # 8
result.sizes  # [2885, 2666, ..., 1353] atoms, about largest first
result.orientation[0]  # mean lattice orientation of the largest, (x, y, z, w)
result.center[0], result.radius_of_gyration[0]  # Å
grains = grains.with_columns(result)  # the column grain, -1 for none

# merged along the bonds of least misorientation, up to 3 degrees
tree = GrainSegmentation(3.0, method="spanning_tree").compute(grains)
```

Two pictures help to check the result: the atoms in the colors of their grains, and the
merges of the clusters with the threshold that was chosen.

```python
from mdapy.visualization import plot, render

names = [f"grain {k}: {n} atoms" for k, n in enumerate(result.sizes)]
render(
    grains,
    "images/grain-segmentation.png",
    color=result.atom_colors(),
    legend=dict(zip(names, result.colors)),
    width=1000,
    height=600,
)

with plot.style():
    fig, ax = plot.figure("single")
    ax.scatter(np.log(result.merge_distance), result.merge_size, s=4)
    ax.axvline(result.threshold, color="0.5", linestyle="--")
    ax.set_xlabel("Log merge distance")
    ax.set_ylabel("Merge size (atoms)")
    ax.set_yscale("log")
    plot.save(fig, "images/grain-merges", formats=("png",))
```

![Grains of a copper polycrystal](images/grain-segmentation.png)

*The eight grains of the example, each in its own color. The atoms of the boundaries have
joined the nearest grain.*

![Merges of the clusters](images/grain-merges.png)

*The merges of clusters during the analysis, for merges in which both clusters have at
least 20 atoms. Larger clusters merge at larger distances. All these merges happened
inside grains, because the grains here are misoriented by more than 4° and no bond joins
two of them. The dashed line is the threshold, the largest distance among the merges that
follow the trend. Merges of different grains or subgrains with a smaller misorientation
would lie clearly to the right of it.*

## Parameters

`GrainSegmentation(threshold=None, *, method="graph", min_grain_size=100,
stacking_faults=True, adopt_orphans=True, structures=("fcc", "hcp", "bcc"),
rmsd_cutoff=0.1)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `threshold` | float64 | `None` | | for `"graph"`, the largest logarithm of the merge distance up to which clusters merge, by default chosen from the merges; for `"spanning_tree"`, the largest misorientation in degrees, which you must give |
| `method` | str | `"graph"` | | `"graph"` merges clusters by node pair sampling of the graph of bonds; `"spanning_tree"` merges along the bonds with the smallest misorientation |
| `min_grain_size` | int64 | 100 | atoms | smaller clusters do not count as grains |
| `stacking_faults` | bool | `True` | | the atoms of stacking faults and twin boundaries (hcp in fcc, hexagonal in cubic diamond, or the other way round) join the grains around them |
| `adopt_orphans` | bool | `True` | | atoms in no grain join the grain that is nearest along the bonds |
| `structures`, `rmsd_cutoff` | | | | the parameters of [polyhedral template matching](ptm.md), used when you do not pass its result |

`structures` must include the structures of the grains, for example `"hcp"` for grains of
hcp atoms or `"cubic_diamond"` for grains of silicon. In both methods, clusters never
merge along bonds with a misorientation of 4° or more, so a threshold above 4° changes
nothing for the spanning tree.

`compute(system, *, ptm=None, neighbors=None, progress=None, cancel=None)` takes the
[arguments of every analysis](index.md#parameters). If you already have a
[`PTMResult`](ptm.md) of the system, pass it as `ptm`; it must come from
`PolyhedralTemplateMatching(template_neighbors=True)`. Along its periodic directions, the
box must be more than twice as wide as the longest bond.

## Results

`compute` returns a `GrainResult`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `grain` | (N,) int64 | | the grain of each atom, an index into the arrays below; -1 for an atom in no grain |
| `sizes` | (G,) int64 | atoms | the number of atoms of each grain. As in OVITO, the grains are sorted by size before `adopt_orphans` adds the remaining atoms, so a grain can end up a little larger than the one before it |
| `structure` | (G,) int8 | | the structure of each grain, an index into `names` |
| `names` | tuple of str | | the structures of [polyhedral template matching](ptm.md) |
| `orientation` | (G, 4) float64 | | the mean orientation of the lattice, a quaternion (x, y, z, w) like the orientations of the atoms |
| `center` | (G, 3) float64 | Å | the center of mass, inside the box |
| `radius` | (G,) float64 | Å | the radius of the smallest sphere about the center that contains the grain |
| `radius_of_gyration` | (G,) float64 | Å | the radius of gyration of the grain |
| `colors` | (G, 3) float64 | | a distinct color for each grain, RGB from 0 to 1 |
| `atom_colors(*, ungrouped=(0.8, 0.8, 0.8))` | (N, 3) float64 | | the color of the grain of each atom, `ungrouped` for atoms in no grain |
| `threshold` | float64 | | the threshold that was applied: the logarithm of a merge distance, or degrees for the spanning tree |
| `merge_distance`, `merge_size` | (M,) float64 | , atoms | the merges in which both clusters have at least 20 atoms, sorted by distance: the merge distance (degrees for the spanning tree) and the number of atoms of the smaller cluster |
| `count` | int32 | | the number of grains |

`system.with_columns(result)` adds the column `grain`.

If the system has a `mass` column, the centers and the radii of gyration are weighted by
the masses. A grain that connects to itself through the periodic boundaries has no
well-defined center of mass. Its center and radii then depend on which periodic images of
its atoms are taken.

## Errors

The constructor raises `InvalidParameter`

- when `method` is unknown;
- when the method is `"spanning_tree"` and `threshold` is missing or not positive;
- when `threshold` is not finite;
- when `min_grain_size` is not a positive integer;
- when `structures` or `rmsd_cutoff` are invalid, as for [polyhedral template
  matching](ptm.md#errors).

`compute` raises `InvalidParameter`

- when the `PTMResult` has another number of atoms than the system or was computed without
  `template_neighbors=True`;
- when the neighbor list does not belong to the system or does not contain the 18 nearest
  neighbors of every atom;
- when the box is too small for the bonds along a periodic direction. Replicate it first.

## Definition

**Bonds and misorientation.** Polyhedral template matching gives each atom a structure and
an orientation of its lattice. Each atom is bonded to the neighbors of its template, and
an atom without a structure to its 8 nearest neighbors. The misorientation of a bond is
the smallest angle that turns the lattice of one atom into the lattice of the other,
taking the symmetry of the lattice into account. It is defined only for two atoms of the
same structure.

**Stacking faults.** With `stacking_faults=True`, MDAPY compares the numbers of fcc and
hcp atoms. The atoms of the less common structure take the structure and the equivalent
orientation of their neighbors across a coherent interface. This starts at the bond with
the smallest misorientation and spreads from atom to atom. Cubic and hexagonal diamond are
treated in the same way.

**Merging.** At first every atom is a cluster of its own. Clusters then merge along the
bonds with a misorientation of less than 4°. Each merge adds the orientations of the two
clusters, after turning one of them to the nearest equivalent orientation. The two methods
differ in the order of the merges and in the distance of a merge:

- `"graph"` treats the bonds as the edges of a graph. The weight of an edge is
  $\exp(-\theta^2/3)$, where $\theta$ is the misorientation of the bond in degrees. Node
  pair sampling ([Bonald et al. 2018](../reference/references.md#bonald2018)) merges the
  pair of clusters $a$ and $b$ with the smallest distance $w_a w_b / w_{ab}$. Here $w_a$
  and $w_b$ are the weights of the clusters and $w_{ab}$ is the weight of the edges
  between them.
- `"spanning_tree"` goes through the bonds from the smallest misorientation up, as for a
  minimum spanning tree. The distance of a merge is the misorientation of its bond
  ([Panzarino and Rupert 2014](../reference/references.md#panzarino2014)).

**The automatic threshold.** For `"graph"`, MDAPY fits a line to the merges by least
absolute deviations: the logarithm of the merge distance against the logarithm of the
merge size. The merge size is the harmonic mean of the sizes of the two clusters. The
threshold is the largest distance among the merges that lie less than 1.5 median
deviations above the line.

**Grains.** The merges up to the threshold are kept. The clusters with at least
`min_grain_size` atoms are the grains, numbered from the largest. With
`adopt_orphans=True`, the remaining atoms, called orphans ([Hoffrogge and Barrales-Mora
2017](../reference/references.md#hoffrogge2017)), join the grain whose nearest atom is
closest along the bonds.

MDAPY uses the orientations of the atoms in single precision, because OVITO stores them
so.

!!! quote "Please cite"
    [Larsen et al. (2016)](../reference/references.md#larsen2016) for
    polyhedral template matching and
    [Bonald et al. (2018)](../reference/references.md#bonald2018) for node
    pair sampling.
