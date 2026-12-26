# 2. Asking the atoms questions

This lesson teaches the third idea: **every analysis is used the same way.** Once you know
one of them, you can use all of them. As an example, you take a copper nanoparticle and
find out how many of its atoms are at the surface, and which atoms still have the
structure of the crystal.

## A nanoparticle

To make the particle, cut a sphere out of a crystal. First add a column with the distance
of each atom from the center. Then `filter` keeps the atoms within 18 Å:

```python
import numpy as np
from mdapy.build import build_crystal

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(12, 12, 12))
center = crystal["positions"].mean(axis=0)
crystal = crystal.with_columns(
    distance=np.linalg.norm(crystal["positions"] - center, axis=1)
)
particle = crystal.filter("distance < 18")
print(particle)
```

```text
System: 2112 atoms (Cu2112)
  box:      43.38 × 43.38 × 43.38 Å, orthogonal, periodic x y z
  columns:  positions (3), element, distance
```

The box is still periodic, but it is 7 Å wider than the particle. This is more than any
cutoff used below, so the particle does not touch its periodic images.

## The three steps

`CoordinationNumber` counts the neighbors of each atom, here within 3 Å:

```python
from mdapy.analysis import CoordinationNumber

analysis = CoordinationNumber(cutoff=3.0)  # 1. the parameters
result = analysis.compute(particle)  # 2. the computation
particle = particle.with_columns(result)  # 3. the answer, as a column
print(particle)
```

```text
System: 2112 atoms (Cu2112)
  box:      43.38 × 43.38 × 43.38 Å, orthogonal, periodic x y z
  columns:  positions (3), element, distance, coordination, coordination_Cu
```

Every analysis in MDAPY has these three steps. If a parameter is wrong, you get the error
in step 1, before anything is computed. The result is now a column like any other, so you
can use it with everything from the last lesson. In fcc an atom inside the crystal has 12
neighbors, so the atoms at the surface are those with fewer:

```python
surface = particle.filter("coordination < 12")
print(f"{len(surface)} of {len(particle)} atoms are on the surface")
print(particle.table.group_by("coordination").len().sort("coordination"))
```

```text
724 of 2112 atoms are on the surface
shape: (7, 2)
┌──────────────┬──────┐
│ coordination ┆ len  │
│ ---          ┆ ---  │
│ i64          ┆ u32  │
╞══════════════╪══════╡
│ 6            ┆ 168  │
│ 7            ┆ 108  │
│ 8            ┆ 84   │
│ 9            ┆ 172  │
│ 10           ┆ 72   │
│ 11           ┆ 120  │
│ 12           ┆ 1388 │
└──────────────┴──────┘
```

`render` can color the atoms by a column. You only give its name:

```python
from mdapy.visualization import render

render(
    particle,
    "images/coordination.png",
    atoms=particle["positions.x"] < center[0],
    color="coordination",
    colormap="labels",
    box=False,
    width=800,
    height=600,
    legend=True,
)
```

![A nanoparticle cut in half, colored by coordination](images/coordination.png)

*The particle cut in half, colored by the number of neighbors. Every atom inside has 12.
The atoms at the surface have fewer, and those at the edges and corners have the fewest.*

## Another question, the same steps

Which atoms still have the structure of the crystal? Common neighbor analysis finds out
from the bonds between the neighbors of each atom:

```python
from mdapy.identify import CommonNeighborAnalysis

structures = CommonNeighborAnalysis().compute(particle)
print(structures.counts())
particle = particle.with_columns(structures)
```

```text
{'other': 724, 'fcc': 1388, 'hcp': 0, 'bcc': 0, 'ico': 0}
```

You can also give the result of a structure analysis directly to `render`, because it
knows the color of each structure:

```python
render(
    particle,
    "images/structures.png",
    atoms=particle["positions.x"] < center[0],
    color=structures,
    box=False,
    width=800,
    height=600,
    legend=True,
)
```

![The same nanoparticle, colored by structure](images/structures.png)

*The same half, colored by structure. The fcc atoms are blue. The atoms at the surface are
white, because common neighbor analysis can only recognize an atom with all its
neighbors.*

## Try it

1. Replace `CommonNeighborAnalysis()` by `PolyhedralTemplateMatching()`, which is also in
   `mdapy.identify`. Does it find the same number of fcc atoms?
2. Add the column of `CentroSymmetryParameter(12)` to the particle and color the picture
   by `"csp"`.

??? note "An answer"

    ```python
    from mdapy.identify import CentroSymmetryParameter, PolyhedralTemplateMatching

    print(PolyhedralTemplateMatching().compute(particle).counts())
    centro = particle.with_columns(CentroSymmetryParameter(12).compute(particle))
    render(centro, "images/csp.png", color="csp")
    ```

    Both methods find 1388 fcc atoms.

Next: [from numbers to figures](figures.md). The [overview of the
analyses](../../analysis/index.md) lists all of them.
