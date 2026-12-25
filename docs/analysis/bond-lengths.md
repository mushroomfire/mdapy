# Bond length distribution

The bond length distribution shows how long the bonds of a system are and how much their
lengths vary. It uses the bonds in the [topology](../structures/topology.md) of the
system. They come from a file, such as a LAMMPS data file, or from
[`create_bonds`](../structures/build/bonds.md). For the distances between all atoms,
bonded or not, use the [radial distribution function](rdf.md).

In MDAPY it is the class `BondLengthDistribution`. It counts the bonds in total and for
each pair of elements:

```python
import numpy as np
from mdapy.analysis import BondLengthDistribution
from mdapy.build import build_crystal
from mdapy.transform import create_bonds

# a silicon-germanium alloy on the diamond lattice, its atoms shaken by 0.05 Å
alloy = build_crystal("diamond", 5.53, elements="Si", repeat=(4, 4, 4))
rng = np.random.default_rng(0)
alloy = alloy.with_columns(
    element=rng.choice(["Si", "Ge"], size=len(alloy)),
    positions=alloy["positions"] + rng.normal(0, 0.05, (len(alloy), 3)),
)
bonded = create_bonds(alloy, 2.8)

lengths = BondLengthDistribution(cutoff=2.8, bins=60).compute(bonded)
lengths.length, lengths.counts  # bin centers in Å, bonds in each bin
lengths.bond_lengths  # the length of each bond
lengths.pair("Si", "Ge")  # the Si-Ge bonds
```

This draws the total distribution and those of the three pairs of elements:

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(lengths.length, lengths.counts, color="black", label="all")
    for a, b in [("Si", "Si"), ("Si", "Ge"), ("Ge", "Ge")]:
        ax.plot(lengths.length, lengths.pair(a, b), label=f"{a}–{b}")
    ax.set_xlim(2.0, 2.8)
    ax.set_xlabel("Bond length (Å)")
    ax.set_ylabel("Bonds")
    ax.legend(frameon=False)
    plot.save(fig, "images/bond-lengths", formats=("png",))
```

![Bond lengths of a shaken SiGe alloy](images/bond-lengths.png)

*The bond lengths in a random SiGe alloy whose atoms are displaced by about 0.05 Å. All
atoms are on one lattice, so the lengths spread around 2.39 Å for every pair of elements.
There are about twice as many Si–Ge bonds as Si–Si or Ge–Ge bonds, because the elements
are mixed at random.*

## Parameters

`BondLengthDistribution(cutoff=None, bins=100)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `cutoff` | float64 | `None` | Å | the upper end of the bins; longer bonds are not counted; by default the length of the longest bond |
| `bins` | int32 | 100 | | number of bins of equal width from 0 to the cutoff |

`compute(system)` takes a system with bonds in its topology. The counts for each pair of
elements need an `element` column.

## Results

`compute` returns a `BondLengthResult`:

| Attribute or method | Type | Meaning |
|---|---|---|
| `length` | (bins,) float64 | bin centers in Å |
| `edges` | (bins + 1,) float64 | bin edges in Å |
| `counts` | (bins,) int64 | number of bonds in each bin |
| `density` | (bins,) float64 | the counts normalized so that their integral over Å is 1 |
| `bond_lengths` | (bonds,) float64 | the length of each bond, in the order of the topology |
| `partial` | dict of (str, str) to (bins,) int64 | counts for each pair of elements `(a, b)`, `a` not after `b` by atomic number; they add up to `counts`; empty without an `element` column |
| `pair(a, b)` | (bins,) int64 | the counts of the pair, `a` and `b` in either order |

## Errors

The constructor raises `InvalidParameter` when `bins` is smaller than 1 or `cutoff` is not
positive. `compute` raises `MissingProperty` when the system has no bonds. `pair` raises
`InvalidParameter` when the result has no counts for the two elements.

## Definition

The length of a bond between atoms $i$ and $j$ at $\mathbf r_i$ and $\mathbf r_j$ is
$l = \lvert \mathbf{r}_j - \mathbf{r}_i \rvert$, measured to the nearest periodic image of
the second atom.

A length $l$ is counted in the bin $\lfloor l / \Delta l \rfloor$, where $\Delta l$ is the
cutoff divided by the number of bins. A bond exactly as long as the cutoff counts in the
last bin.

## See also

- The [bond angle distribution](bond-angles.md) counts the angles between the bonds.
- OVITO has the same analysis as [Bond length
  distribution](https://docs.ovito.org/reference/pipelines/modifiers/bond_length_distribution.html).
