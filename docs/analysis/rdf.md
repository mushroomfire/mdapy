# Radial distribution function

The radial distribution function g(r) tells how many atoms are at the distance r from an
atom, compared with atoms spread evenly at the same density. Its peaks are the shells of
neighbors, and their positions, heights and widths tell crystals, glasses and liquids
apart. In MDAPY it is the class `RadialDistributionFunction`, which also computes the
partial functions of each pair of elements:

```python
import numpy as np
from mdapy.analysis import RadialDistributionFunction
from mdapy.build import build_crystal, random_alloy

# a random Cu-Ni alloy on an fcc lattice of 5 x 5 x 5 cubic cells
crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(5, 5, 5))
system = random_alloy(crystal, {"Cu": 0.5, "Ni": 0.5}, seed=0)

rdf = RadialDistributionFunction(cutoff=8.0, bins=160).compute(system)
rdf.r, rdf.g  # bin centers in Å and g(r)
rdf.pair("Cu", "Ni")  # a partial function
rdf.coordination[-1]  # mean number of neighbors closer than 8 Å
```

The next example is a larger alloy, whose atoms are displaced at random by 0.12 Å along
each axis (standard deviation), as if they vibrated. The figure is drawn with
[`mdapy.visualization.plot`](visualization/plots.md):

```python
from mdapy.build import build_crystal, random_alloy
from mdapy.visualization import plot

alloy = random_alloy(
    build_crystal("fcc", 3.6, repeat=(6, 6, 6)), {"Cu": 1, "Ni": 1}, seed=1
)
shake = np.random.default_rng(0).normal(0, 0.12, (len(alloy), 3))
hot = alloy.with_columns(positions=alloy["positions"] + shake)
partials = RadialDistributionFunction(cutoff=8.0, bins=160).compute(hot)
with plot.style():
    fig, ax = plot.figure("single")
    plot.rdf(partials, ax=ax, partial=True)
    plot.save(fig, "images/rdf", formats=("png",))
```

![Partial radial distribution functions](images/rdf.png)

*The three partial functions of the random alloy. They nearly coincide, because Cu and Ni
share the sites at random. The first peaks are the neighbor shells of fcc at the distances
a/√2, a, a√(3/2) and a√2, with the lattice constant a = 3.6 Å.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `cutoff` | float64 | | Å | largest distance; it may exceed half the box, periodic images count |
| `bins` | int32 | 200 | | number of bins of equal width from 0 to `cutoff` |

`compute(system, *, neighbors=None, progress=None, cancel=None)` takes the [arguments of
every analysis](index.md#parameters). If you pass a neighbor list, its cutoff must be at
least `cutoff`. The partial functions need an `element` column.

## Results

`compute` returns a `RadialDistributionResult`:

| Attribute or method | Type | Meaning |
|---|---|---|
| `r` | (bins,) float64 | bin centers in Å |
| `edges` | (bins + 1,) float64 | bin edges in Å |
| `g` | (bins,) float64 | g(r) |
| `coordination` | (bins,) float64 | mean number of neighbors closer than the upper edge of each bin |
| `partial` | dict of (str, str) to (bins,) float64 | g_ab(r) of each pair of elements `(a, b)`, `a` not after `b` by atomic number |
| `pair(a, b)` | (bins,) float64 | g_ab(r), with `a` and `b` in either order |

## Errors

The constructor raises `InvalidParameter` when `cutoff` is not positive or `bins` is
smaller than 1. `compute` raises it when the neighbor list does not fit. `pair` raises it
when the result has no function for the two elements.

## Definition

The bin $k$ holds the distances from $r_k$ to $r_{k+1}$. Let $n_k$ be the number of
ordered pairs $(i, j)$ with a distance in this bin, where $j$ is any atom or periodic
image other than $i$ itself. Let $n^{ab}_k$ be the number of those pairs in which $i$ is
of element $a$ and $j$ of element $b$. Then

$$
g(r_k) = \frac{V}{N^2}\, \frac{n_k}{\tfrac{4}{3}\pi\,(r_{k+1}^3 - r_k^3)},
\qquad
g_{ab}(r_k) = \frac{V}{N_a N_b}\, \frac{n^{ab}_k}{\tfrac{4}{3}\pi\,(r_{k+1}^3 - r_k^3)},
$$

where $V$ is the volume of the box, $N$ the number of atoms and $N_a$ the number of atoms
of element $a$. All bins have the width $\Delta r = r_{k+1} - r_k$, which is `cutoff`
divided by `bins`, and a pair at the distance $r$ is in the bin
$\lfloor r / \Delta r \rfloor$.

The partial functions add up to the total one, $g = \sum_{a,b} x_a x_b\, g_{ab}$, with the
fractions $x_a = N_a / N$.

**Boxes that are not periodic.** $V$ is always the volume of the box. In a box with a
direction that is not periodic, atoms near the boundary have fewer neighbors, and $g$ does
not tend to 1 at large distances.

**Other programs.** OVITO normalizes in the same way. LAMMPS `compute rdf` divides by
$N(N - 1)$ instead of $N^2$, and by $N_a(N_a - 1)$ for pairs of the same element. Its
values are therefore larger by a factor of $N / (N - 1)$, or $N_a / (N_a - 1)$ for these
pairs.

## See also

- OVITO has the same function in its [Coordination
  analysis](https://docs.ovito.org/reference/pipelines/modifiers/coordination_analysis.html).
- LAMMPS has it as [`compute rdf`](https://docs.lammps.org/compute_rdf.html).
