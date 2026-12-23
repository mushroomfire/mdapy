# Bond-orientational correlation

`BondOrientationalCorrelation` gives how the environments of two atoms are turned
against each other, by the distance between the atoms: 1 for environments alike and
turned alike, as in one crystal, 0 where they know nothing of each other. It shows how far
crystalline order reaches in a polycrystal, or whether there is any in a glass or a
liquid, which the [Steinhardt parameters](steinhardt.md) of single atoms do not tell.
For the correlation of a property that is a number, use the
[spatial correlation function](spatial-correlation.md).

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

*Copper in a box of 70 Å, in 8 grains and in 64, some 35 and 18 Å wide. The correlation
falls as two atoms are less often in one grain: with 64 grains to nothing at about 20 Å,
with 8 beyond 30 Å. The dips are bins between the shells of neighbors of the crystal, which
hold mostly pairs with an atom at a grain boundary.*

## Parameters

`BondOrientationalCorrelation(parameters=None, *, cutoff=15.0, bins=75)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `parameters` | `SteinhardtParameters` | degree 6, `voronoi=True, weighted=True` | | the degrees, and which neighbors of an atom make its environment: see [Steinhardt parameters](steinhardt.md#parameters); without `average` and `solid` |
| `cutoff` | float64 | 15 | Å | the largest distance between two atoms; it may exceed the box |
| `bins` | int32 | 75 | | the number of bins of equal width |

`compute(system, *, neighbors=None, progress=None, cancel=None)` takes the arguments
of [every analysis](index.md#parameters). `neighbors` are those of the environments, as
`SteinhardtParameters` takes them; the pairs up to `cutoff` are found and summed at once,
never stored.

The neighbors by Voronoi faces suit a glass or a liquid, where no distance or number tells
neighbors from others; for a close-packed crystal the 12 nearest are as good, and faster.

## Results

A `BondOrientationalCorrelationResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `r` | (bins,) float64 | the centers of the bins in Å |
| `edges` | (bins + 1,) float64 | their edges in Å |
| `correlation` | (degrees, bins) float64 | the correlation $G_l(r)$ of each degree; NaN in a bin without pairs, and for a degree that vanishes for every atom, as odd ones in fcc |
| `pairs` | (bins,) int64 | the number of pairs of atoms in each bin, each counted once |
| `degrees` | tuple of int32 | the degree of each row; `result[6]` is the row of degree 6 |

**Noise.** Between environments turned at random, $G_l$ scatters about 0 by about
$1/\sqrt{(2l+1)\,n}$ with $n$ pairs in a bin, more where neighboring atoms move together.

**No length is given.** A correlation length would depend on where the fit starts and on what
curve is fitted, in a glass by a factor of two or more; quote one only with both.

## Errors

The constructor raises `InvalidParameter` for `parameters` that are not
`SteinhardtParameters` or that have `average` or `solid`, and for a `cutoff` or `bins`
that is not positive; `compute` raises it for a neighbor list that does not fit, and
`result[l]` raises `KeyError` for a degree that was not computed.

## Definition

With $q_{lm}(i)$ the spherical harmonics of the bonds of atom $i$, averaged over its
neighbors as for the [Steinhardt parameters](steinhardt.md#definition),

$$
G_l(r) = \frac{\left\langle \sum_{m=-l}^{l} q_{lm}(i)\, q_{lm}(j)^* \right\rangle_{r_{ij} \in \text{bin}}}
{\left\langle \sum_{m=-l}^{l} \lvert q_{lm}(i) \rvert^2 \right\rangle_i} ,
$$

the mean above over the pairs of atoms, periodic images included, whose distance falls in the
bin, and the mean below over all the atoms. The sum over $m$ does not change when the whole
system is turned. $G_l$ can exceed 1 at a distance that only atoms of large $q_l$ have, and is
negative where the environments are turned against each other.

This is the function of [Leocmach and Tanaka
(2012)](../reference/references.md#leocmach2012), normalized by its value at $r = 0$; they
average the harmonics of each atom with those of its neighbors first, and note that the
plain ones, used here, give similar results.

!!! quote "Please cite"
    [Steinhardt et al. (1983)](../reference/references.md#steinhardt1983) and
    [Leocmach and Tanaka (2012)](../reference/references.md#leocmach2012).

## See also

- [Steinhardt parameters](steinhardt.md), with the solid-like bonds between neighbors.
- freud [`CorrelationFunction`](https://freud.readthedocs.io/en/latest/modules/density.html#freud.density.CorrelationFunction),
  one component at a time.
