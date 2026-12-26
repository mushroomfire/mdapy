# Sharing neighbor lists

Every analysis finds the neighbors it needs by itself. When several analyses of one system
need the same neighbors, you can save the repeated searches. Build one [neighbor
list](../structures/neighbor.md) and pass it to each analysis with `neighbors=`. This page
shows when that pays off and when it does not.

The system is a crystal of 108 000 copper atoms. Random displacements of the atoms stand
for the vibrations at room temperature:

```python
import time
import numpy as np
from mdapy.build import build_crystal
from mdapy import NeighborList

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(30, 30, 30))
rng = np.random.default_rng(0)
system = crystal.with_columns(
    positions=crystal["positions"] + rng.normal(0.0, 0.1, (len(crystal), 3))
)


def timed(work):
    """The result of work() and how long it took, in ms."""
    start = time.perf_counter()
    result = work()
    return result, 1000 * (time.perf_counter() - start)
```

## One list for a metal

The structure analyses of a metal look at neighbors within about 5 Å. Some use the nearest
12 to 18 neighbors of each atom, others use all neighbors within a cutoff. One list with a
cutoff of 5 Å serves them all.

An analysis of the nearest neighbors sorts the list once, so that the nearest pairs of
each atom come first, and reads them there. An analysis with a cutoff reads only the pairs
that are closer than its own cutoff. Neither copies the list, and every result is the same
as without the list.

```python
from mdapy.analysis import (
    BondAngleDistribution,
    CoordinationNumber,
    RadialDistributionFunction,
    SteinhardtParameters,
)
from mdapy.identify import (
    AcklandJonesAnalysis,
    CentroSymmetryParameter,
    CommonNeighborAnalysis,
    PolyhedralTemplateMatching,
)

metal = [
    CommonNeighborAnalysis(),  # the 14 nearest
    AcklandJonesAnalysis(),  # the 14 nearest
    PolyhedralTemplateMatching(),  # the 18 nearest
    CentroSymmetryParameter(12),
    SteinhardtParameters((4, 6), num_neighbors=12),
    CommonNeighborAnalysis(3.086),  # within cutoffs
    CoordinationNumber(3.086),
    BondAngleDistribution(cutoff=3.086, bins=180),
    RadialDistributionFunction(5.0, bins=200),
]
alone, before = timed(lambda: [a.compute(system) for a in metal])


def shared_metal():
    nl = NeighborList.build(system, 5.0)
    return [a.compute(system, neighbors=nl) for a in metal]


shared, after = timed(shared_metal)
for one, other in zip(alone, shared):
    for name, value in vars(one).items():
        if isinstance(value, np.ndarray):
            assert np.array_equal(value, vars(other)[name])  # the same results
print(f"{before:.0f} ms alone, {after:.0f} ms with one list")
```

Without a list, each analysis searches for its neighbors while it computes and does not
store the pairs. With a list, the search is done once and the analyses only read the
result. The list must contain all the neighbors that an analysis needs. For example, an
analysis of the 18 nearest neighbors refuses a list in which an atom has fewer than 18
pairs.

Building the list costs about as much as the search of one analysis, because it stores
every pair. Sorting the nearest pairs to the front costs about a third of that. One list
therefore pays off for many analyses, as here. For two or three analyses, it is about as
fast to let each one search by itself.

## Voronoi neighbors

A Voronoi tessellation costs far more than a search within a cutoff, so analyses of
Voronoi neighbors gain the most from a shared list. This example computes three kinds of
Steinhardt parameters from the faces of the Voronoi cells:

```python
voronoi = [
    SteinhardtParameters((4, 6), voronoi=True),
    SteinhardtParameters((4, 6), voronoi=True, weighted=True),
    SteinhardtParameters((4, 6), voronoi=True, weighted=True, average=True),
]
_, before = timed(lambda: [a.compute(system) for a in voronoi])


def shared_voronoi():
    nl = NeighborList.build(system, voronoi=True)
    return [a.compute(system, neighbors=nl) for a in voronoi]


_, after = timed(shared_voronoi)
print(f"{before:.0f} ms alone, {after:.0f} ms with one list")
```

The following times were measured on a node with two Intel Xeon Gold 6248 processors (40
cores) and 40 threads. Each is the best of three runs, and the time with one list includes
building and sorting the list:

| Analyses | Atoms | Each alone | One list for all |
|---|---:|---:|---:|
| nine of a metal, one list within 5 Å | 108 000 | 231 ms | 142 ms |
| the same | 2 048 000 | 3.67 s | 2.31 s |
| the same without polyhedral template matching | 4 000 000 | 4.16 s | 2.16 s |
| three on Voronoi neighbors | 108 000 | 501 ms | 182 ms |

For 4 000 000 atoms, building the list takes 0.47 s, and sorting the 14 nearest neighbors
of each atom to the front takes 0.15 s. After that, the centro-symmetry parameter takes
0.08 s instead of 0.51 s, and the radial distribution function takes 0.06 s instead of
0.34 s. Polyhedral template matching spends most of its time on matching the templates,
which a list does not shorten.

With a neighbor list, you can also compute your own sums over pairs in NumPy. [Neighbor
lists](../structures/neighbor.md#methods) shows how.

## One list, the same atoms

A list is valid for every system that has the positions and the box the list was built
for. This can be the system itself, a copy with more columns, or a system read again from
the same file. If the atoms have moved or the box has changed, you need a new list, and
the analyses refuse the old one. To check whether a list is valid for a system, call
`nl.fits(system)`:

```python
from mdapy.errors import InvalidParameter

nl = NeighborList.build(system, 5.0)
cna = CommonNeighborAnalysis().compute(system, neighbors=nl)
labelled = system.with_columns(cna)  # the same atoms, one more column
csp = CentroSymmetryParameter(12).compute(labelled, neighbors=nl)
nl.fits(labelled)  # True

shifted = system.with_columns(positions=system["positions"] + [0.1, 0.0, 0.0])
nl.fits(shifted)  # False
try:
    CommonNeighborAnalysis().compute(shifted, neighbors=nl)
except InvalidParameter as error:
    print(error)  # the neighbor list was built for other positions or another box
```

[Energy minimization](../simulation/minimize.md) keeps its own list between steps. This
list reaches a little beyond the cutoff of the calculator, so the minimizer searches again
only when an atom has moved far enough to need it.

## See also

- [Neighbor lists](../structures/neighbor.md) and [Energy
  minimization](../simulation/minimize.md).
- [Common neighbor analysis](../analysis/cna.md), [Radial distribution
  function](../analysis/rdf.md) and [Coordination number](../analysis/coordination.md).
- [Steinhardt parameters](../analysis/steinhardt.md).

Next: [LAMMPS on many processes with MPI](mpi.md).
