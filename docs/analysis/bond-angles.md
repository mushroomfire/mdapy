# Bond angle distribution

The bond angle distribution shows which angles the bonds of an atom make with each other.
In a crystal the angles have sharp values that depend on the structure, for example 60°,
90°, 120° and 180° in fcc. In a molecule or a network glass they show the shape of the
bonding units.

In MDAPY it is the class `BondAngleDistribution`. It counts the angles in total and for
each triplet of elements:

```python
import numpy as np
from mdapy.analysis import BondAngleDistribution
from mdapy.build import build_crystal

# fcc copper of 3 x 3 x 3 cubic cells
system = build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3))

angles = BondAngleDistribution(cutoff=3.0, bins=180).compute(system)
# per atom, 24, 12, 24 and 6 angles at 60, 90, 120 and 180 degrees
angles.angle, angles.counts
angles.triplet("Cu", "Cu", "Cu")  # the angles at Cu between two Cu neighbors
```

The next example draws the distributions of fcc, hcp and bcc crystals whose atoms are
displaced by about 0.05 Å:

```python
from mdapy.build import build_crystal
from mdapy.visualization import plot

rng = np.random.default_rng(0)
crystals = {
    "fcc": (build_crystal("fcc", 3.615, elements="Cu", repeat=(5, 5, 5)), 3.0),
    "bcc": (build_crystal("bcc", 2.87, elements="Fe", repeat=(6, 6, 6)), 2.7),
    "hcp": (build_crystal("hcp", 3.21, elements="Mg", repeat=(6, 6, 4)), 3.6),
}
with plot.style():
    fig, ax = plot.figure("single")
    for name, (crystal, cutoff) in crystals.items():
        shaken = crystal.with_columns(
            positions=crystal["positions"] + rng.normal(0, 0.05, (len(crystal), 3))
        )
        result = BondAngleDistribution(cutoff=cutoff, bins=180).compute(shaken)
        ax.plot(result.angle, result.density, label=name)
    ax.set_xlabel("Bond angle (°)")
    ax.set_ylabel("Density (1/°)")
    ax.legend(frameon=False)
    plot.save(fig, "images/bond-angles", formats=("png",))
```

![Bond angles of fcc, bcc and hcp](images/bond-angles.png)

*The bond angles in slightly disordered fcc, bcc and hcp crystals. fcc and hcp both have
angles of 60°, 90°, 120° and 180°. Only hcp has angles near 109° and 146° as well. bcc, in
which an atom has 8 nearest neighbors, has 70.5°, 109.5° and 180°.*

To count only the bonds between certain elements, give a cutoff for each pair. For water,
`BondAngleDistribution(cutoffs={("O", "H"): 1.2})` uses only the O–H bonds, and
`triplet("O", "H", "H")` of the result contains the H–O–H angles.

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `cutoff` | float64 | `None` | Å | two atoms are bonded when they are closer than this |
| `bins` | int32 | 180 | | number of bins of equal width from 0 to 180 degrees |
| `cutoffs` | dict of (str, str) to float64 | `None` | Å | instead of `cutoff`, a bond length for each pair of elements `(a, b)`, in either order; pairs not given are never bonded |

`compute(system, *, neighbors=None, progress=None, cancel=None)` takes the [arguments of
every analysis](index.md#parameters). If you pass a neighbor list, its cutoff must be at
least the largest cutoff of the analysis. `cutoffs` and the counts for each triplet of
elements need an `element` column.

## Results

`compute` returns a `BondAngleResult`:

| Attribute or method | Type | Meaning |
|---|---|---|
| `angle` | (bins,) float64 | bin centers in degrees |
| `edges` | (bins + 1,) float64 | bin edges in degrees |
| `counts` | (bins,) int64 | number of angles in each bin |
| `density` | (bins,) float64 | the counts normalized so that their integral over degrees is 1 |
| `partial` | dict of (str, str, str) to (bins,) int64 | counts for each triplet `(a, b, c)`: an atom of element `a` at the vertex and neighbors of elements `b` and `c`, `b` not after `c` by atomic number; they add up to `counts`; empty without an `element` column |
| `triplet(a, b, c)` | (bins,) int64 | the counts of the triplet, with `b` and `c` in either order |

## Errors

The constructor raises `InvalidParameter`

- when you give neither `cutoff` nor `cutoffs`, or both;
- when a cutoff is not positive;
- when `cutoffs` is empty or contains an unknown element;
- when `bins` is smaller than 1.

`compute` raises `InvalidParameter` when the neighbor list does not fit, and
`MissingProperty` when you use `cutoffs` and the system has no `element` column. `triplet`
raises `InvalidParameter` when the result has no counts for the three elements.

## Definition

Two atoms are bonded when they are closer than the cutoff of their elements, also across a
periodic boundary. Every two bonds $ij$ and $ik$ of an atom $i$ make the angle
$\theta_{jik}$ between the vectors from $i$ to $j$ and to $k$. An atom with $n$ bonds
therefore has $n(n - 1)/2$ angles.

An angle $\theta$ is counted in the bin $\lfloor \theta / \Delta\theta \rfloor$, where
$\Delta\theta$ is the width of a bin, 180 degrees divided by `bins`. An angle of 180°
counts in the last bin.

## See also

- The [bond length distribution](bond-lengths.md) counts the lengths of the bonds.
- OVITO has the same analysis as [Bond angle
  distribution](https://docs.ovito.org/reference/pipelines/modifiers/bond_angle_distribution.html).
- LAMMPS has it as [`compute adf`](https://docs.lammps.org/compute_adf.html).
