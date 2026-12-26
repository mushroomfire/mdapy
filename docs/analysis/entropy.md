# Entropy fingerprint

The entropy fingerprint measures how ordered the surroundings of each atom are. It needs
no reference structure and no list of known structures, so it also works where the
structure is unknown. It is low, that is, more negative, in crystals and higher in liquids
and gases.

In MDAPY it is the class `EntropyFingerprint`. It computes the pair entropy of each atom
from the distances to its neighbors, as Piaggi and Parrinello proposed:

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import EntropyFingerprint
from mdapy.build import build_crystal

# fcc copper of 4 x 4 x 4 cubic cells, slightly disordered
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(4, 4, 4))
shake = np.random.default_rng(0).normal(0, 0.05, (len(crystal), 3))
system = crystal.with_columns(positions=crystal["positions"] + shake)

result = EntropyFingerprint(cutoff=5.0, sigma=0.2, average_cutoff=3.0).compute(system)
result.entropy  # in units of the Boltzmann constant
system = system.with_columns(result)  # the column entropy_average
```

The next example computes it in a polycrystal and draws one half of the box:

```python
from mdapy.build import build_crystal, build_polycrystal
from mdapy.visualization import render

grains = build_polycrystal(
    build_crystal("fcc", 3.615, elements="Cu"), mp.Box(50.0), 5, seed=4
)
fingerprint = EntropyFingerprint(cutoff=5.0, sigma=0.2, average_cutoff=3.0).compute(
    grains
)
render(grains, "images/entropy.png", atoms=grains["positions"][:, 0] < 25,
       color=fingerprint.entropy, width=800, height=600, legend="entropy")  # fmt: skip
```

![Entropy fingerprint of a polycrystal](images/entropy.png)

*The averaged entropy fingerprint in a copper polycrystal cut in half, in units of the
Boltzmann constant. It is lowest inside the grains (dark), about −8.6, and highest at the
grain boundaries and where they meet (green and yellow), up to −2.9.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `cutoff` | float64 | | Å | the neighbors are the atoms closer than this |
| `sigma` | float64 | 0.2 | Å | width of the Gaussian of each neighbor, below `cutoff` |
| `local_density` | bool | `False` | | use the number density of the neighbors within `cutoff` of each atom instead of that of the system |
| `average_cutoff` | float64 | `None` | Å | average the value of each atom with the values of its neighbors closer than this |

`compute(system, *, neighbors=None, progress=None, cancel=None)` takes the [arguments of
every analysis](index.md#parameters). If you pass a neighbor list, its cutoff must be at
least the larger of `cutoff` and `average_cutoff`.

## Results

`compute` returns an `EntropyResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `entropy` | (N,) float64 | the fingerprint of each atom, in units of the Boltzmann constant; its column `entropy`, with the options in the name: `entropy_average`, `entropy_local_density`, `entropy_average_local_density` |
| `average` | bool | whether the values are averaged |
| `local_density` | bool | whether the density around each atom is used |

## Errors

The constructor raises `InvalidParameter`

- when `cutoff` or `average_cutoff` is not positive;
- when `sigma` is not between 0 and `cutoff`, or is so small that the integral would have
  more than about 17 million points.

`compute` raises it when the neighbor list does not fit.

## Definition

For each atom $i$, MDAPY builds a local radial distribution function $g_i$ from the
neighbors $j$ that are closer than the cutoff $r_c$. Each neighbor is spread by a Gaussian
of width $\sigma$. The fingerprint $s_i$ (`entropy`) is an integral over this function:

$$
g_i(r) = \frac{1}{4\pi\rho r^2} \sum_j \frac{1}{\sqrt{2\pi}\,\sigma}
e^{-(r - r_{ij})^2 / 2\sigma^2},
\qquad
s_i = -2\pi\rho \int_0^{r_c} \big[g_i \ln g_i - g_i + 1\big]\, r^2 \,\mathrm dr ,
$$

Here $r_{ij}$ is the distance between the atoms $i$ and $j$, and $\rho$ is the number
density of the system. With `local_density`, $\rho$ is the number of neighbors divided by
the volume of the cutoff sphere. With `average_cutoff`, the result for each atom is the
mean of its own $s_i$ and the values of its neighbors closer than `average_cutoff`.

**The integral.** MDAPY evaluates $g_i$ at the points $r = k\sigma$ with
$k = 0, 1, 2, \dots$ up to the cutoff and applies the trapezoid rule, as LAMMPS does.
Where $g_i < 10^{-10}$, the integrand is $r^2$.

**Difference from LAMMPS.** `compute entropy/atom` of LAMMPS spreads each neighbor over
seven points only. MDAPY uses the whole Gaussian, so that equivalent atoms get equal
values. In our tests with fcc copper, perfect and with atoms displaced by 0.05 Å, the
values of the two differ by about 1 % or less.

## See also

- LAMMPS has the same fingerprint as
  [`compute entropy/atom`](https://docs.lammps.org/compute_entropy_atom.html).

!!! quote "Please cite"
    [Piaggi and Parrinello (2017)](../reference/references.md#piaggi2017).
