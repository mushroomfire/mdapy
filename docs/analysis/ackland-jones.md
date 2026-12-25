# Ackland–Jones analysis

The Ackland–Jones analysis recognizes the crystal structure around each atom from the
angles between the bonds to its neighbors. It tells fcc, hcp, bcc and icosahedral atoms
from all others. In MDAPY it is the class `AcklandJonesAnalysis`:

```python
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.identify import AcklandJonesAnalysis

# bcc iron of 5 x 5 x 5 cubic cells
system = build_crystal("bcc", 2.866, elements="Fe", repeat=(5, 5, 5))

result = AcklandJonesAnalysis().compute(system)
result.counts()  # {'other': 0, 'fcc': 0, 'hcp': 0, 'bcc': 250, 'ico': 0}
```

In our test with random displacements of 0.1 Å along each axis, [common neighbor
analysis](cna.md) recognized 99.9 % of the atoms of a bcc crystal, and the Ackland–Jones
analysis 64 %. Use it mainly to compare with work that used it.

The next example analyzes a polycrystal of iron after a relaxation:

```python
from mdapy.build import build_crystal, build_polycrystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize
from mdapy.visualization import render

grains = build_polycrystal(
    build_crystal("bcc", 2.866, elements="Fe"),
    mp.Box(50.0),
    5,
    seed=4,
    min_distance=1.6,
)
grains = minimize(grains, EAM.zhou(["Fe"]), max_force=0.05, max_steps=300).system
structures = AcklandJonesAnalysis().compute(grains)
render(
    grains,
    "images/ackland-jones.png",
    color=structures,
    width=800,
    height=600,
    legend=True,
)
```

![Ackland-Jones analysis of an iron polycrystal](images/ackland-jones.png)

*Five grains of bcc iron (amber) after a short relaxation. The atoms of the boundaries can
have any type. Most of them are other (white), but some are fcc (blue), hcp (red) or ico
(green), because the analysis looks only at the angles between the bonds of each atom.*

## Parameters

`AcklandJonesAnalysis()` has no parameters.

`compute(system, *, neighbors=None, progress=None, cancel=None)` takes the [arguments of
every analysis](index.md#parameters). If you pass a neighbor list, it must contain the 14
nearest neighbors of every atom.

## Results

`compute` returns a [`StructureResult`](index.md#results) with the same types as [common
neighbor analysis](cna.md#results): `other`, `fcc`, `hcp`, `bcc` and `ico`. The column is
`ackland_jones_structure`.

## Errors

`compute` raises `InvalidParameter` when the neighbor list does not belong to the system
or does not contain the 14 nearest neighbors of every atom.

## Definition

The analysis takes the 14 nearest neighbors of an atom. $r_0^2$ is the mean squared
distance of the 6 nearest of them. $n_0$ is the number of neighbors closer than
$\sqrt{1.45}\, r_0$, and $n_1$ is the number closer than $\sqrt{1.55}\, r_0$.

Every two of the $n_0$ nearest bonds form an angle. The cosines of these angles are sorted
into eight bins with the bounds −1, −0.945, −0.915, −0.755, −0.195, 0.195, 0.245, 0.795
and 1. The numbers of angles in the bins are $\chi_0, \dots, \chi_7$. From them follow the
deviations from the ideal structures:

$$
\begin{aligned}
\delta_\mathrm{bcc} &= \frac{0.35\, \chi_4}{\chi_5 + \chi_6 - \chi_4}, \\
\delta_\mathrm{cp} &= \Big|1 - \frac{\chi_6}{24}\Big|, \\
\delta_\mathrm{fcc} &= \frac{0.61}{6} \big(|\chi_0 + \chi_1 - 6| + \chi_2\big), \\
\delta_\mathrm{hcp} &= \frac{1}{12} \big(|\chi_0 - 3| + |\chi_0 + \chi_1 + \chi_2 + \chi_3 - 9|\big).
\end{aligned}
$$

There are four exceptions: $\delta_\mathrm{bcc} = 0$ when $\chi_0 = 7$,
$\delta_\mathrm{fcc} = 0$ when $\chi_0 = 6$, $\delta_\mathrm{hcp} = 0$ when
$\chi_0 \le 3$, and when $\chi_5 + \chi_6 = \chi_4$ the atom is not bcc unless
$\chi_0 = 7$.

The first condition in this table that is true decides the type of the atom:

| Condition | Type |
|---|---|
| $\chi_7 > 0$ | `other` |
| $\chi_4 < 3$ | `ico` when $11 \le n_1 \le 13$, else `other` |
| $\delta_\mathrm{bcc} \le \delta_\mathrm{cp}$ | `bcc` when $n_1 \ge 11$, else `other` |
| $11 \le n_1 \le 12$ | `fcc` when $\delta_\mathrm{fcc} < \delta_\mathrm{hcp}$, else `hcp` |
| otherwise | `other` |

These are the rules of the original implementation, which LAMMPS uses with `legacy yes`.
An atom with fewer than 6 neighbors is `other`. This happens only in a system of fewer
than 7 atoms without periodic directions.

## See also

- LAMMPS has the same analysis as
  [`compute ackland/atom`](https://docs.lammps.org/compute_ackland_atom.html).

!!! quote "Please cite"
    [Ackland and Jones (2006)](../reference/references.md#ackland2006).
