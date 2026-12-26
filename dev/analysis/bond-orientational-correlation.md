# Bond-orientational correlation

The bond-orientational correlation shows how far crystalline order reaches. It compares
the directions of the bonds around two atoms as a function of the distance between the
atoms. It is 1 when their surroundings are alike and turned alike, as in one crystal, and
0 when they are not related. The [Steinhardt parameters](steinhardt.md) of single atoms do
not tell this, because they do not depend on the orientation.

Use it to measure how far the order reaches in a polycrystal, or whether there is any in a
glass or a liquid. For the correlation of a property that is a number, use the [spatial
correlation function](spatial-correlation.md).

In MDAPY it is the class `BondOrientationalCorrelation`:

```python
import numpy as np
from mdapy.analysis import BondOrientationalCorrelation, SteinhardtParameters
from mdapy.build import build_crystal, build_polycrystal
from mdapy.visualization import plot

# copper in grains of two sizes, its atoms displaced by about 0.1 Å
copper = build_crystal("fcc", 3.615, elements="Cu")
rng = np.random.default_rng(0)
order = BondOrientationalCorrelation(
    SteinhardtParameters((6,), num_neighbors=12), cutoff=30.0, bins=60
)
results = {}
for grains in (8, 64):
    solid = build_polycrystal(copper, 70.0, grains, seed=1)
    shake = rng.normal(scale=0.1, size=(len(solid), 3))
    solid = solid.with_columns(positions=solid["positions"] + shake)
    results[grains] = order.compute(solid)

result = results[8]
result.r  # Å, the centers of the bins
result[6]  # the correlation of degree 6; also result.correlation[0]
result.pairs  # the pairs of atoms in each bin

with plot.style():
    fig, ax = plot.figure("single")
    for grains, found in results.items():
        ax.plot(found.r, found[6], label=f"{grains} grains")
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("$G_6(r)$")
    ax.legend()
    plot.save(fig, "images/bond-orientational-correlation", formats=("png",))
```

![Correlation of the bond orientations in polycrystals](images/bond-orientational-correlation.png)

*The correlation in copper polycrystals in a box of 70 Å, with 8 grains about 35 Å wide
and with 64 grains about 18 Å wide. It falls with the distance, because two atoms far
apart are less often in the same grain. With 64 grains it reaches zero at about 20 Å. With
8 grains it is still about 0.1 at 30 Å. The dips are at distances at which a perfect
crystal has few neighbors or none, so that in most pairs an atom is at a grain boundary.*

## Parameters

`BondOrientationalCorrelation(parameters=None, *, cutoff=15.0, bins=75)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `parameters` | `SteinhardtParameters` | degree 6, `voronoi=True, weighted=True` | | the degrees and the neighbors that define the surroundings of an atom, as described for the [Steinhardt parameters](steinhardt.md#parameters); without `average` and `solid` |
| `cutoff` | float64 | 15 | Å | the largest distance between two atoms; it may be larger than the box |
| `bins` | int32 | 75 | | the number of bins of equal width from 0 to `cutoff` |

`compute(system, *, neighbors=None, progress=None, cancel=None)` takes the [arguments of
every analysis](index.md#parameters). A neighbor list that you pass is used only for the
surroundings of the atoms, and it must fit the `SteinhardtParameters`. MDAPY always
searches the pairs of atoms up to `cutoff` itself and does not store them.

**Which neighbors.** In a glass or a liquid, no distance and no number separates the
neighbors from the other atoms. The default, the neighbors across the faces of the Voronoi
cell, suits them. In a close-packed crystal the 12 nearest neighbors serve as well and are
faster.

## Results

`compute` returns a `BondOrientationalCorrelationResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `r` | (bins,) float64 | the centers of the bins in Å |
| `edges` | (bins + 1,) float64 | their edges in Å |
| `correlation` | (degrees, bins) float64 | the correlation $G_l(r)$ of each degree; NaN in a bin without pairs, and for a degree that is zero for every atom, such as the odd degrees in fcc |
| `pairs` | (bins,) int64 | the number of pairs of atoms in each bin, each counted once |
| `degrees` | tuple of int32 | the degree of each row; `result[6]` is the row of degree 6 |

**Noise.** When the surroundings are turned at random, $G_l$ scatters around 0 by about
$1/\sqrt{(2l+1)\,n}$, where $n$ is the number of pairs in a bin. The scatter is larger
where neighboring atoms move together.

**No correlation length.** The result contains no correlation length. Such a length
depends on the curve that is fitted and on the distance at which the fit starts, in a
glass by a factor of two or more. If you publish one, state both.

## Errors

The constructor raises `InvalidParameter`

- when `parameters` is not a `SteinhardtParameters`, or uses `average` or `solid`;
- when `cutoff` is not a positive finite number;
- when `bins` is not a positive integer.

`compute` raises it when the neighbor list does not fit. `result[l]` raises `KeyError`
when the degree $l$ was not computed.

## Definition

Let $q_{lm}(i)$ be the spherical harmonics of the bonds of atom $i$, averaged over its
neighbors as for the [Steinhardt parameters](steinhardt.md#definition). The correlation is

$$
G_l(r) = \frac{\left\langle \sum_{m=-l}^{l} q_{lm}(i)\, q_{lm}(j)^* \right\rangle_{r_{ij} \in \text{bin}}}
{\left\langle \sum_{m=-l}^{l} \lvert q_{lm}(i) \rvert^2 \right\rangle_i} ,
$$

The mean in the numerator is over the pairs of atoms, including periodic images, whose
distance $r_{ij}$ falls into the bin. The mean in the denominator is over all atoms.

The sum over $m$ does not change when the whole system is rotated. $G_l$ can be larger
than 1 at a distance at which only atoms with a large $q_l$ have neighbors. It is negative
where the surroundings of the two atoms are turned against each other.

This is the function of [Leocmach and Tanaka
(2012)](../reference/references.md#leocmach2012), normalized by its value at $r = 0$. They
first average the harmonics of each atom with those of its neighbors. MDAPY uses the
harmonics without this average, which according to them gives similar results.

!!! quote "Please cite"
    [Steinhardt et al. (1983)](../reference/references.md#steinhardt1983) and
    [Leocmach and Tanaka (2012)](../reference/references.md#leocmach2012).

## See also

- The [Steinhardt parameters](steinhardt.md) also count the solid-like bonds between
  neighbors.
- freud computes one component at a time with
  [`CorrelationFunction`](https://freud.readthedocs.io/en/latest/modules/density.html#freud.density.CorrelationFunction).
