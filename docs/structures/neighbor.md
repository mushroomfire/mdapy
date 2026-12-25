# Neighbor lists

A `NeighborList` contains pairs of neighboring atoms, periodic images included. You choose
what counts as a neighbor: every atom within a cutoff, a fixed number of nearest atoms, or
the atoms that share a face of their Voronoi cells.

Analyses and calculators find neighbors by themselves. When several of them need the same
neighbors, build the list once and pass it with the keyword `neighbors=`. A list fits
every system with the same positions in the same box, whatever its other columns.

```python
import numpy as np
import mdapy as mp

rng = np.random.default_rng(0)
box = mp.Box([[10.0, 0, 0], [2.0, 9.0, 0], [-1.0, 1.0, 11.0]])
system = mp.System(box.to_cartesian(rng.random((200, 3))), box, elements="Ar")

nl = mp.NeighborList.build(system, cutoff=4.0)
nl.counts  # neighbors of each atom
nl.i, nl.j, nl.shifts  # the pairs
nl.distances, nl.vectors
shorter = nl.within(3.0)  # no new search

twelve = mp.NeighborList.build(system, num_neighbors=12)
twelve.distances.reshape(-1, 12)  # nearest first

faces = mp.NeighborList.build(system, voronoi=True)
faces.areas  # Å², the face that each pair shares
```

## Building

`NeighborList.build(system, cutoff=None, *, num_neighbors=None, voronoi=False, face_threshold=0, relative_face_threshold=0, edge_threshold=0, progress=None, cancel=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the atoms and the box |
| `cutoff` | float64 | | Å | find every pair closer than this distance; positive |
| `num_neighbors` | int32 | | | find this many nearest neighbors of each atom; positive |
| `voronoi` | bool | `False` | | find the [Voronoi neighbors](#voronoi-neighbors) of each atom |
| `face_threshold`, `relative_face_threshold`, `edge_threshold` | float64 | 0 | Å², , Å | with `voronoi`, leave out small faces and short edges, as in the [Voronoi analysis](../analysis/voronoi.md#parameters) |
| `progress` | callable | `None` | | called as `progress(done, total)` ([Parallelism](parallelism.md#progress-and-cancellation)) |
| `cancel` | `CancelToken` | `None` | | stops the search |

Give exactly one of `cutoff`, `num_neighbors` and `voronoi`.

Any box works. It can be triclinic or left-handed, periodic in some directions only, or
thinner than the cutoff. In a thin box an atom sees several images of the same neighbor,
and images of itself, and each of them is a pair of its own. Even a single atom in a small
periodic cell therefore has all its neighbors.

`build` raises
[`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter) in these
cases:

- You give none or several of `cutoff`, `num_neighbors` and `voronoi`, or a `cutoff` or
  `num_neighbors` that is not positive. `num_neighbors` must also be an integer.
- A threshold is negative, `relative_face_threshold` is 1 or more, or you give a threshold
  without `voronoi`.
- With `voronoi`, two atoms are at the same position.
- The system has no periodic direction and only `num_neighbors` atoms or fewer.
- A pair is more than 127 boxes apart. This happens when positions are far outside the
  box, such as unwrapped coordinates after a long diffusion. Wrap them into the box first
  with [`wrap`](build/transform.md).
- The atoms fill only a tiny part of the space they span, so that the search would take
  too long. Examples are a million atoms in two groups that are more than a micrometer
  apart along x, y and z at once, or in one group in a periodic box wider than a
  micrometer. With a dozen such groups the search runs, but can take minutes. Analyze each
  group on its own, or use a smaller box.

## Contents

| Attribute | Type | Meaning |
|---|---|---|
| `system` | `System` | the system the list was built for |
| `offsets` | (N + 1,) int64 | the pairs of atom `i` are `offsets[i]:offsets[i + 1]` |
| `j` | (P,) `mdapy.index_dtype` | the second atom of each pair |
| `shifts` | (P, 3) int8 | the periodic image of `j`: zero along non-periodic directions |
| `distances` | (P,) float64 | the distance of each pair in Å |
| `areas` | (P,) float64 or `None` | the area in Å² of the face that each pair shares, in a list of Voronoi neighbors; `None` otherwise |
| `cutoff` | float64 | a distance in Å that every pair is below. For nearest and Voronoi neighbors it is the largest distance, slightly enlarged |
| `num_neighbors` | int32 or `None` | the number of pairs of each atom in a list of nearest neighbors, `None` otherwise |
| `voronoi` | bool | whether this is a list of Voronoi neighbors |

The arrays are read-only. `mdapy.index_dtype` is int32, or int64 if MDAPY was built with
[64-bit atom indices](../getting-started/installation.md#64-bit-atom-indices). With int32
indices, `j`, `shifts` and `distances` need 15 bytes per pair, and `areas` another 8. The
[properties](#methods) `i` and `vectors` are computed each time you read them and are not
stored.

The vector from atom `i` to the image of atom `j` is

$$
\mathbf{r}_{ij} = \mathbf{x}_j - \mathbf{x}_i + \mathbf{n}_{ij} \mathbf{H},
$$

where $\mathbf{n}_{ij}$ are the `shifts` and $\mathbf{H}$ is the box matrix, whose rows
are the lattice vectors. The positions are used as they are stored, inside the box or not.
All kinds of list compute a distance in the same way, so a pair has exactly the same
distance in each of them.

**In a list within a cutoff**, every pair appears in both directions. The order of the
pairs of an atom depends on the positions, the box and the cutoff, never on the number of
threads. An analysis may later [put the nearest ones first](#lists-given-to-analyses).

**In a list of nearest neighbors**, each atom has `num_neighbors` pairs, the nearest
first. Pairs at the same distance are ordered by `j` and then by the image, so the
equidistant neighbors in a perfect crystal have a definite order. A pair may appear in one
direction only: `j` can be among the nearest neighbors of `i` without `i` being among
those of `j`.

## Voronoi neighbors

With `voronoi=True`, two atoms are neighbors when their [Voronoi
cells](../analysis/voronoi.md) share a face, periodic images included. There is one pair
for each face that counts, and `areas` contains the area of the face. Along a direction
that is not periodic the cells end at the walls of the box, and these walls are not
neighbors.

The thresholds decide which faces count, and they are applied to each cell on its own.
With a `relative_face_threshold`, which depends on the surface of the cell, a pair may
therefore be in the list of one of its atoms only. Without it, every pair appears in both
directions with the same area. The order of the pairs of an atom depends only on the
positions and the box.

You can pass a list of Voronoi neighbors to analyses that use them, such as the
[Steinhardt parameters](../analysis/steinhardt.md) with `voronoi=True`. Analyses that need
the neighbors within a cutoff or the nearest neighbors refuse it.

## Lists given to analyses

An analysis reads the list you pass with `neighbors=` directly, without a copy. What the
list must contain depends on the analysis:

- An analysis of the neighbors within a cutoff needs a list with at least that cutoff. It
  leaves out the pairs that are farther apart.
- An analysis of the k nearest neighbors needs a list with at least k pairs for every
  atom. It can be a list of nearest neighbors or a list within a cutoff.

In the second case, a list within a cutoff changes: the analysis puts the k nearest pairs
of each atom first, in the order of a list of nearest neighbors. The pairs of each atom
stay the same, and `j`, `shifts` and `distances` change their order together. The list
remembers how far it is sorted, so a later analysis sorts again only if it needs more
neighbors.

This has two consequences. Read the arrays of a list after the analyses, not before. And a
sum over the pairs of an atom, as in the Steinhardt parameters within a cutoff, may differ
in the last bits before and after the sorting, because the numbers are added in another
order.

Analyses in several threads can share one list, because only one of them at a time reads
or sorts it.

## Methods

| Name | Returns |
|---|---|
| `counts` | (N,) int64, the number of pairs of each atom |
| `i` | (P,) `mdapy.index_dtype` the first atom of each pair, a new array on each access |
| `vectors` | (P, 3) float64, the vectors $\mathbf{r}_{ij}$ in Å, a new array on each access |
| `within(cutoff)` | the pairs of this list that are closer than a smaller cutoff, in the same order and without a new search. A list within a cutoff returns itself for its own cutoff and raises `InvalidParameter` for a larger one. A list of nearest neighbors can be cut only up to the smallest distance of an atom to its last neighbor, and the result is a list within a cutoff. Beyond that distance pairs would be missing, so it raises the same error. A list of Voronoi neighbors always raises it. |
| `sorted()` | a list of the same pairs in which those of each atom are sorted as in a list of nearest neighbors. A list of Voronoi neighbors keeps its areas |
| `fits(system)` | whether the list fits a system, that is, whether the system has the same positions in the same box |
| `len(nl)` | the number of pairs P |

The arrays work directly with NumPy. For example, you can sum over the neighbors of each
atom or look at the pairs of one atom:

```python
weights = np.exp(-nl.distances)
per_atom = np.bincount(nl.i, weights=weights, minlength=len(system))

pairs = slice(nl.offsets[5], nl.offsets[6])
nl.j[pairs], nl.distances[pairs]  # the neighbors of atom 5

ordered = nl.sorted()
nearest = ordered.j[ordered.offsets[:-1][nl.counts > 0]]  # each atom's nearest
```

This picture shows the 12 nearest neighbors of atom 5. Some of them are across the
periodic boundaries of the tilted box:

```python
from mdapy.visualization import render

near = twelve.j[twelve.offsets[5] : twelve.offsets[6]]
colors = np.full((len(system), 3), 0.8)
colors[near] = [0.95, 0.6, 0.1]  # the neighbors, orange
colors[5] = [0.85, 0.15, 0.1]  # the atom, red
radius = np.full(len(system), 0.25)
radius[near] = 0.55
radius[5] = 0.8
render(
    system,
    "images/neighbor.png",
    color=colors,
    radius=radius,
    width=800,
    height=600,
    legend={
        "the atom": (0.85, 0.15, 0.1),
        "its neighbors": (0.95, 0.6, 0.1),
        "others": (0.8, 0.8, 0.8),
    },
)
```

![Neighbors of one atom](images/neighbor.png)

*Atom 5 (red) and its 12 nearest neighbors (orange) among the 200 atoms of the triclinic
box. The orange atoms near other faces of the box are neighbors through the periodic
boundary: a periodic image of each, which is not drawn, lies next to atom 5.*
