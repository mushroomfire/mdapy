# Wigner–Seitz analysis

Radiation and plastic deformation leave vacancies, sites that have lost their atom, and
interstitials, atoms without a site of their own. The Wigner–Seitz analysis finds both by
comparing a configuration with the sites of a reference lattice. It assigns each atom to
the nearest site, in whose Wigner–Seitz cell it lies, and counts the atoms of each site. A
site without an atom is a vacancy, and a site with two or more has an interstitial.

In MDAPY it is the class `WignerSeitz`. The example moves one atom of a copper crystal to
an octahedral site and finds the Frenkel pair that results:

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import WignerSeitz
from mdapy.build import build_crystal

# perfect fcc copper of 4 x 4 x 4 cubic cells as the reference
a = 3.615
reference = build_crystal("fcc", a, elements="Cu", repeat=(4, 4, 4))

# the crystal after a Frenkel pair: atom 0 moved to an octahedral site
moved = reference["positions"].copy()
moved[0] = [0.5 * a, 0.5 * a, 0.5 * a]
current = reference.with_columns(positions=moved)

analysis = WignerSeitz(reference)  # the reference sites are prepared once
result = analysis.compute(current)
result.vacancy_count, result.interstitial_count  # 1, 1
result.vacancies  # the empty site, 0
current = current.with_columns(result)  # columns site and occupancy
```

The next example puts twelve Frenkel pairs into a larger crystal and draws only the
vacancies and the atoms on doubly occupied sites:

```python
from mdapy.build import build_crystal
from mdapy.visualization import render

reference = build_crystal("fcc", a, elements="Cu", repeat=(8, 8, 8))
rng = np.random.default_rng(5)
moved = reference["positions"].copy()
chosen = rng.choice(len(reference), 12, replace=False)
moved[chosen] = (moved[chosen] + a * (rng.integers(0, 6, (12, 3)) + 0.5)) % (8 * a)
current = reference.with_columns(positions=moved)

result = WignerSeitz(reference).compute(current)
occupancy = current.with_columns(result)["occupancy"]
vacancies = reference["positions"][result.vacancies]
crowded = current["positions"][occupancy > 1]
defects = mp.System(np.vstack([vacancies, crowded]), reference.box)
colors = [[0.23, 0.44, 0.85]] * len(vacancies) + [[0.88, 0.29, 0.2]] * len(crowded)
render(
    defects,
    "images/wigner-seitz.png",
    color=np.array(colors),
    radius=1.2,
    width=800,
    height=600,
    legend={"vacancy": (0.23, 0.44, 0.85), "interstitial": (0.88, 0.29, 0.2)},
)
```

![Vacancies and interstitials](images/wigner-seitz.png)

*The defects of twelve Frenkel pairs. The 12 empty sites are blue. The 24 atoms on the 12
sites with two atoms are red: each moved atom, and the atom of the site on which it
landed.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `reference` | `System` | | | the reference sites, usually the perfect crystal |
| `affine` | bool | `False` | | first map the atoms into the reference box by their fractional coordinates, which removes a homogeneous deformation of the box |

`compute(system, *, progress=None, cancel=None)` takes the configuration to analyze, and
`progress` and `cancel` as [every analysis](index.md#parameters) does. The box of the
system must be periodic in the same directions as that of the reference. The atoms can be
other atoms than those of the reference, and their number can differ.

## Results

`compute` returns a `WignerSeitzResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `site` | (N,) `index_dtype` | the reference site of each atom; written to the column `site` |
| `occupancy` | (sites,) int64 | the number of atoms on each reference site; the column `occupancy` contains, for each atom, the number of its own site |
| `vacancies` | (V,) int64 | the indices of the sites without atoms |
| `interstitials` | (I,) int64 | the indices of the sites with more than one atom |
| `vacancy_count` | int64 | the number of sites without atoms |
| `interstitial_count` | int64 | the number of extra atoms, counting on each site those beyond the first |

The number of atoms minus the number of sites equals `interstitial_count` minus
`vacancy_count`.

## Errors

The constructor raises `InvalidParameter` when the reference has no atoms. `compute`
raises it when the periodic directions of the system differ from those of the reference.

## Definition

Each atom belongs to the reference site nearest to it, periodic images included. When
several sites are equally near, the atom belongs to the one with the lowest index.

With `affine`, the fractional coordinates of an atom in its own box are first used as
fractional coordinates in the reference box. Without it, in a box stretched by 10 %, the
atoms near its far side are assigned to wrong sites.

## See also

- OVITO has the same analysis as [Wigner–Seitz defect
  analysis](https://docs.ovito.org/reference/pipelines/modifiers/wigner_seitz_analysis.html).

!!! quote "Please cite"
    [Nordlund et al. (1998)](../reference/references.md#nordlund1998).
