# Planar faults

`PlanarFaults` finds stacking faults and coherent twin boundaries in fcc crystals and
estimates their areas. The atoms of these faults have hcp-like surroundings, which
[polyhedral template matching](ptm.md) recognizes. The way the hcp-like atoms are stacked
then tells which fault they belong to. OVITO's Identify fcc planar faults works in the
same way.

```python
import numpy as np
from mdapy.build import build_crystal, slip
from mdapy.identify import PlanarFaults
from mdapy.transform import replicate

# fcc copper with z along [111], slipped by a/6 [11-2] above one plane
a = 3.615
cell = build_crystal(
    "fcc", a, elements="Cu", orientation=[(1, -1, 0), (1, 1, -2), (1, 1, 1)]
)
crystal = replicate(cell, (6, 4, 8))
faulted = slip(crystal, [0, a / np.sqrt(6), 0], height=0.51)

result = PlanarFaults().compute(faulted)
result.counts()["intrinsic stacking fault"]  # 96: two planes of 48 atoms
result.areas()["intrinsic stacking fault"]  # 271.6 Å², the area of the box
faulted = faulted.with_columns(result)  # planar_fault
```

This example puts an intrinsic stacking fault, an extrinsic stacking fault and a twin into
one crystal, by slipping the crystal above chosen (111) planes:

```python
from mdapy.visualization import render

crystal = replicate(cell, (6, 4, 20))  # 60 (111) planes
b = [0, a / np.sqrt(6), 0]
faults = slip(crystal, b, height=10.5 / 60)  # intrinsic
for plane in (25.5, 26.5):  # extrinsic: two neighboring planes
    faults = slip(faults, b, height=plane / 60)
for plane in range(6):  # a twin six planes thick: six planes in a row
    faults = slip(faults, b, height=(40.5 + plane) / 60)

found = PlanarFaults(extrinsic=True).compute(faults)
colors = np.asarray(found.colors)[found.fault]
render(
    faults,
    "images/planar-faults.png",
    color=colors,
    view="left",
    width=760,
    height=900,
    legend=dict(zip(found.names, found.colors)),
)
```

![Planar faults](images/planar-faults.png)

*The three kinds of planar faults, seen along x. From the bottom: the intrinsic stacking
fault (red, two planes), the extrinsic stacking fault (orange, two planes with one fcc
plane between them), and the two coherent twin boundaries (blue) on both sides of the
twin. Inside the twin, the rows of atoms are inclined the other way.*

## Parameters

`PlanarFaults(structures=("fcc", "hcp", "bcc"), *, rmsd_cutoff=0.1, extrinsic=False)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `structures` | iterable of str | `("fcc", "hcp", "bcc")` | | the structures that polyhedral template matching looks for; they must include fcc and hcp |
| `rmsd_cutoff` | float64 | 0.1 | | an atom whose RMSD from its best template is larger is `other`; 0 means no cutoff |
| `extrinsic` | bool | `False` | | also find extrinsic stacking faults; otherwise they count as two coherent twin boundaries |

`compute(system, *, ptm=None, neighbors=None, progress=None, cancel=None)` takes the
[arguments of every analysis](index.md#parameters). It runs polyhedral template matching
itself. If you already have a `PTMResult` of the same system, pass it as `ptm`; it must
have been computed with `template_neighbors=True`.

## Results

`compute` returns a `PlanarFaultResult`:

| Attribute or method | Type | Meaning |
|---|---|---|
| `fault` | (N,) int8 | the type of each atom, an index into `names` |
| `names` | tuple of str | `non-hcp`, `other hcp`, `intrinsic stacking fault`, `coherent twin boundary` and `multilayer stacking fault`, numbered as in OVITO, and `extrinsic stacking fault` |
| `colors` | tuple of (3,) float64 | the default color of each type |
| `interatomic_distance` | (N,) float64 | the distance in Å between nearest neighbors in the lattice that each atom matched |
| `counts()` | dict of str to int64 | the number of atoms of each type |
| `areas()` | dict of str to float64 | the area in Å² of the intrinsic stacking faults, the coherent twin boundaries and the extrinsic stacking faults |

The column is `planar_fault`.

## Errors

The constructor raises `InvalidParameter`

- when `structures` does not include fcc and hcp, or contains an unknown name;
- when `rmsd_cutoff` is negative.

`compute` raises `InvalidParameter`

- when the `PTMResult` has another number of atoms than the system or was computed without
  `template_neighbors=True`;
- when the neighbor list does not belong to the system or does not contain the 18 nearest
  neighbors of every atom.

## Definition

**Neighbors in the stacking.** An hcp-like atom has six neighbors in its basal plane,
which is a {111} plane of the fcc crystal. It has three more neighbors above and three
below this plane. Two hcp-like atoms, one above the other, are stacked when their basal
planes are parallel. This is the case unless some atom lies in both basal planes.

**First pass.** MDAPY classifies each hcp-like atom by three kinds of neighbors: the
hcp-like ones in its basal plane, the stacked ones above and below it, and the fcc ones
above and below it.

- An **intrinsic stacking fault** has stacked hcp-like neighbors on one side only. It
  consists of two planes of hcp-like atoms.
- A **coherent twin boundary** has no stacked hcp-like neighbors, at least one hcp-like
  neighbor in the basal plane, and fcc neighbors on both sides. It is one plane.
- A **multilayer stacking fault** has stacked hcp-like neighbors on both sides. It
  consists of three planes or more.
- Any remaining atom is **other hcp**, an hcp-like atom that belongs to no planar fault.

**Second pass.** MDAPY then goes through the hcp-like atoms again, in the order of their
indices as OVITO does, and corrects types as it goes:

- A twin-boundary atom or an `other hcp` atom becomes a stacking-fault atom when its
  hcp-like neighbors in the basal plane include stacking-fault atoms but no twin-boundary
  atoms.
- An `other hcp` atom becomes a twin-boundary atom when these neighbors include
  twin-boundary atoms but no stacking-fault atoms.
- Stacking-fault atoms among the neighbors above and below a multilayer atom become
  multilayer atoms.

At the edges of faults, next to partial dislocations, the types may therefore depend on
the order of the atoms.

**Extrinsic stacking faults.** An extrinsic stacking fault is one additional plane in the
stacking. It looks like a twin of two planes, with a single plane of fcc atoms between two
planes of hcp-like atoms. With `extrinsic=True`, a last pass finds the twin-boundary atoms
next to such a single fcc plane. The fcc atoms of this plane have six hcp-like neighbors
in the planes above and below and six fcc neighbors in their own plane. A twin-boundary
atom belongs to an extrinsic fault when it has an fcc neighbor above or below with at
least five of each. This pass reads the types that the other passes left, so it does not
depend on the order of the atoms.

**Areas.** In a {111} plane each atom has the area $\tfrac{\sqrt3}{2}d^2$, where $d$ is
its interatomic distance. An intrinsic stacking fault has two planes of atoms, a twin
boundary has one, and an extrinsic stacking fault has two:

$$
A_\mathrm{ISF} = \frac{\sqrt3}{4}\sum_{i \in \mathrm{ISF}} d_i^2, \qquad
A_\mathrm{TB} = \frac{\sqrt3}{2}\sum_{i \in \mathrm{TB}} d_i^2, \qquad
A_\mathrm{ESF} = \frac{\sqrt3}{4}\sum_{i \in \mathrm{ESF}} d_i^2 .
$$

**Faults on neighboring planes.** Different faults next to each other can look alike. A
multilayer stacking fault may, for example, be several stacking faults or twin boundaries
on neighboring planes.

## See also

- [Polyhedral template matching](ptm.md) finds the hcp-like atoms.
- OVITO has the same analysis as [Identify fcc planar
  faults](https://docs.ovito.org/reference/pipelines/modifiers/identify_fcc_planar_faults.html).
