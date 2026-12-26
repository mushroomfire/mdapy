# CHILL+

CHILL+ tells hexagonal ice, cubic ice, clathrate hydrates and their interfaces from liquid
water. It compares how the bonds of neighboring molecules are oriented. In MDAPY it is the
class `ChillPlus`. The system must have one atom per molecule, for water the oxygen atom:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.identify import ChillPlus

# the oxygen atoms of hexagonal ice, one per molecule, the upper half
# disordered like liquid water
ice = build_crystal("lonsdaleite", 4.52, c=7.36, elements="O", repeat=(8, 8, 6))
upper = ice["positions"][:, 2] > 22.0
shake = np.random.default_rng(0).normal(0, 0.5, (len(ice), 3))
water = ice.with_columns(positions=ice["positions"] + shake * upper[:, None])

result = ChillPlus(cutoff=3.5).compute(water)
result.counts()  # {'other': 719, 'hexagonal_ice': 698, ...}
water = water.with_columns(result)  # the column 'chill_plus_structure'
```

If your system also contains the hydrogen atoms, `water.filter(element="O")` keeps only
the oxygen atoms. This picture shows each molecule in the color of its structure:

```python
from mdapy.visualization import render

side = [0, -1, 0.15]  # seen from the side, slightly from above
render(
    water,
    "images/chill-plus.png",
    color=result,
    view=side,
    width=800,
    height=600,
    legend=True,
)
```

![CHILL+ of ice and disordered water](images/chill-plus.png)

*Hexagonal ice (light blue) below, and its disordered half above (white, other). The
molecules at the two interfaces are interfacial ice (violet). The lower interface lies
across the periodic boundary. A few disordered molecules happen to have the bonds of a
hydrate (green).*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `cutoff` | float64 | 3.5 | Å | the distance up to which two molecules count as neighbors; 3.5 Å suits the oxygen atoms of water |

`compute(system, *, neighbors=None, progress=None, cancel=None)` takes the [arguments of
every analysis](index.md#parameters). If you pass a neighbor list, it must reach the
cutoff.

## Results

`compute` returns a [`StructureResult`](index.md#results). Its types are in the [table
below](#definition). The column is `chill_plus_structure`.

## Errors

The constructor raises `InvalidParameter` when the cutoff is not positive, and `compute`
raises it when the neighbor list does not belong to the system or is too short.

## Definition

The bond-orientational order parameter of a molecule $i$ is
$q_{3m}(i) = \sum_j Y_{3m}(\hat{\mathbf r}_{ij})$. The sum runs over its
neighbors $j$, $\hat{\mathbf r}_{ij}$ is the unit vector from $i$ to $j$, and $Y_{3m}$ are
the spherical harmonics of degree 3, with $m$ from $-3$ to 3. Each bond has the correlation

$$
c(i, j) = \frac{\operatorname{Re} \sum_m q_{3m}(i)\, q_{3m}(j)^*}{|q_3(i)|\, |q_3(j)|},
$$

where $\operatorname{Re}$ is the real part, $^*$ the complex conjugate and
$|q_3(i)| = \big(\sum_m |q_{3m}(i)|^2\big)^{1/2}$.

A bond is staggered when $c < -0.8$ and eclipsed when $-0.35 < c < 0.25$. The structure of
a molecule with exactly four neighbors follows from the numbers of its staggered and
eclipsed bonds. A molecule with another number of neighbors is `other`.

| Index | Name | Default color | Bonds |
|---|---|---|---|
| 1 | `hexagonal_ice` | light blue | 3 staggered and 1 eclipsed |
| 2 | `cubic_ice` | dark blue | 4 staggered |
| 3 | `interfacial_ice` | violet | 3 staggered and no eclipsed, or 2 staggered |
| 4 | `hydrate` | green | 4 eclipsed |
| 5 | `interfacial_hydrate` | pale green | 3 eclipsed |
| 0 | `other` | white | any other molecule |

!!! quote "Please cite"
    [Nguyen and Molinero (2015)](../reference/references.md#nguyen2015).
