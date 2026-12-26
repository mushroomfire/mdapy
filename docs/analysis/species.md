# Chemical species

In a reacting system, such as a flame or an explosive under shock, you want to know which
molecules exist at each moment. This analysis finds the molecules of a system, that is,
the groups of atoms joined by bonds, and their chemical formulas. Along a trajectory it
counts the molecules of each formula, which shows the products as they form.

In MDAPY it is the class `ChemicalSpecies`. It decides which atoms are bonded from the
radii of the elements, or from bond lengths that you give. The example contains two water
molecules and a carbon dioxide molecule:

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import ChemicalSpecies

# two water molecules and a carbon dioxide in a 20 Å box
water = np.array([[0, 0, 0.119], [0, 0.763, -0.477], [0, -0.763, -0.477]])
co2 = np.array([[0, 0, 0], [0, 0, 1.16], [0, 0, -1.16]])
positions = np.vstack([water + 2, water + 8, co2 + 14])
system = mp.System(
    positions, mp.Box(20.0), elements=["O", "H", "H"] * 2 + ["C", "O", "O"]
)

result = ChemicalSpecies().compute(system)
result.formulas  # ['H2O', 'H2O', 'CO2']
result.counts()  # formula and count: H2O 2, CO2 1
system = system.with_columns(result)  # the column 'molecule', from 1

# by the van der Waals radii, as VMD and OVITO bond atoms
vdw = ChemicalSpecies("vdw").compute(system)
```

The next example finds the molecules in a box of 64 molecules of three kinds and draws
each kind in its own color:

```python
from mdapy.visualization import render

methane = np.array([[0, 0, 0], [0.629, 0.629, 0.629], [-0.629, -0.629, 0.629],
                    [-0.629, 0.629, -0.629], [0.629, -0.629, -0.629]])  # fmt: skip
kinds = [
    (water, ["O", "H", "H"]),
    (co2, ["C", "O", "O"]),
    (methane, ["C", "H", "H", "H", "H"]),
]
rng = np.random.default_rng(0)
grid = (
    np.stack(np.meshgrid(*[np.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 3) * 5.0
    + 2.5
)
positions, elements = [], []
for center in grid:  # a molecule of a random kind, turned at random, near each point
    shape, names = kinds[rng.integers(3)]
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    positions.append(shape @ turn.T + center + rng.normal(0, 0.6, 3))
    elements += names
gas = mp.System(np.vstack(positions), mp.Box(20.0), elements=elements)

found = ChemicalSpecies().compute(gas)
found.counts()  # CH4 28, CO2 19, H2O 17
kind = np.asarray(found.formulas)[found.molecule - 1]
palette = {"H2O": [0.2, 0.5, 0.9], "CO2": [0.9, 0.4, 0.2], "CH4": [0.3, 0.75, 0.4]}
render(gas, "images/species.png", color=np.array([palette[k] for k in kind]),
       representation="ball_and_stick", width=800, height=700, legend=palette)  # fmt: skip
```

![Molecules found in a gas](images/species.png)

*A gas of water (blue), carbon dioxide (orange) and methane (green). The color of an atom
shows the formula of its molecule.*

## Parameters

`ChemicalSpecies(radii="covalent", *, scale=None, tolerance=None, cutoffs=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `radii` | str or dict of str to float64 | `"covalent"` | Å | the radius of each element: `"covalent"` for the covalent radii, `"vdw"` for the van der Waals radii, or your own radii by element, such as `{"H": 0.4, "O": 0.7}` |
| `scale` | float64 | 0.6 with `"vdw"`, else 1 | | a factor on the sum of the radii of two atoms |
| `tolerance` | float64 | 0.45 with `"covalent"`, else 0 | Å | a length added to the scaled sum |
| `cutoffs` | dict of (str, str) to float64 | `None` | Å | bond lengths for pairs of elements `(a, b)`, in either order, used instead of the radii; 0 for pairs that are never bonded |

Two atoms are bonded when their distance is less than $s(r_i + r_j) + t$, where $r$ are
their radii, $s$ is the scale and $t$ is the tolerance. If their pair of elements has a
cutoff, the cutoff is used instead. There are two built-in rules:

- **`"covalent"`**, the default, uses the covalent radii plus 0.45 Å. Jmol and OpenBabel
  use the same rule, and so do the bonds that MDAPY draws in
  [pictures](visualization/rendering.md).
- **`"vdw"`** uses 0.6 of the van der Waals radii without a tolerance, and never bonds two
  hydrogen atoms. This is the rule of VMD, and of *Create bonds* of OVITO in its van der
  Waals mode. VMD and OVITO have their own tables of radii, so their bonds can differ from
  these. To bond hydrogen atoms again, as in the H<sub>2</sub> molecule, give a cutoff for
  `("H", "H")`.

Neither rule includes hydrogen bonds or other contacts. With your own radii the scale is 1
and the tolerance 0 by default, so atoms closer than the sum of their radii are bonded.

`compute(system, *, neighbors=None, progress=None, cancel=None)` takes the [arguments of
every analysis](index.md#parameters). The list `neighbors` must reach the longest bond.
The system needs an `element` column.

Two other methods help with the choice of bonds and with trajectories:

- `bond_lengths(elements)` returns the bond length of each pair of elements.
- `count(frames)` analyzes each frame and returns a table with the number of molecules of
  each formula. The table has a `frame` column and one column for each formula, the most
  common first.

## Results

`compute` returns a `SpeciesResult`:

| Attribute or method | Type | Meaning |
|---|---|---|
| `molecule` | (N,) int64 | the molecule of each atom; molecules are numbered from 1 by decreasing size, and those of equal size by their first atom |
| `formulas` | (M,) str | the chemical formula of each molecule |
| `sizes` | (M,) int64 | the number of atoms of each molecule |
| `counts()` | polars `DataFrame` | a table with the columns `formula` and `count`, the most common formula first |

The column is `molecule`, which is the molecule ID in LAMMPS data files.

The formulas are in Hill order: carbon first, then hydrogen, then the other elements
alphabetically. Without carbon, all elements are in alphabetical order, so ammonia is
`H3N` and sodium chloride is `ClNa`. Isomers have the same formula.

## Errors

The constructor raises `InvalidParameter`

- when `radii` is a string other than `"covalent"` and `"vdw"`;
- when an element of `radii` or `cutoffs` is unknown;
- when a radius or the scale is not positive;
- when the tolerance or a cutoff is negative.

`compute` raises `MissingProperty` when the system has no `element` column. It raises
`InvalidParameter` when an element has no radius, such as `"X"`, unless cutoffs cover all
its pairs.

## Definition

The molecules are the [clusters](clusters.md) of atoms joined by bonds, also across
periodic boundaries. The covalent radii are those of [Cordero et al.
(2008)](../reference/references.md#cordero2008), and the van der Waals radii those of
[Alvarez (2013)](../reference/references.md#alvarez2013). Both are in
[`mdapy.elements`](../reference/elements.md).
