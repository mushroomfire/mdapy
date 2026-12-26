# A molecular polycrystal

In a polycrystal of molecules, the grain boundaries must not cut through a molecule. If
the unit has a `molecule` column,
[`build_polycrystal`](../structures/build/polycrystals.md) keeps each molecule whole. A
molecule belongs to the grain that contains its center, and where molecules are too close
to each other, whole molecules are removed. This page builds a polycrystal of ice and
checks it.

## The unit

MDAPY has no function that builds molecular crystals, so the unit comes from a file or
from a few lines of code. Here it is cubic ice. The oxygen atoms form a diamond lattice,
and each has two hydrogen atoms along two of its four bonds, so that there is one hydrogen
atom on each bond. The `molecule` column says which atoms belong together, and the
topology contains their bonds and angles:

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal, build_polycrystal

oxygen = build_crystal("diamond", 6.35, elements="O")
centers = oxygen["positions"]
odd = np.rint(4 * oxygen.box.to_fractional(centers)).astype(int)[:, 0] % 2 == 1
bonds = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
given = np.where(odd[:, None, None], -bonds[[2, 3]], bonds[[0, 1]])
count = len(centers)
atoms = np.stack(
    [centers, centers + 0.96 * given[:, 0], centers + 0.96 * given[:, 1]], axis=1
).reshape(-1, 3)
first = 3 * np.arange(count)[:, None]
unit = (
    mp.System(atoms, oxygen.box, elements=["O", "H", "H"] * count)
    .with_columns(molecule=np.repeat(np.arange(1, count + 1), 3))
    .with_topology(
        mp.Topology(
            bonds=np.vstack([first + [0, 1], first + [0, 2]]),
            angles=first + [1, 0, 2],
        )
    )
)
```

If you read a crystal from a file without a `molecule` column,
[`ChemicalSpecies`](../analysis/species.md) can find the molecules:
`unit.with_columns(ChemicalSpecies().compute(unit))`.

## The polycrystal

You call the function as for a crystal of atoms. No two atoms of different molecules stay
closer than `min_distance`. By default, it is 0.7 times the nearest distance between
molecules in the unit, here 1.25 Å. The example sets 1.78 Å, just below the 1.79 Å of a
hydrogen bond in the crystal, so that no two molecules are close enough for a chemical
bond:

```python
ice = build_polycrystal(unit, mp.Box(100.0), 8, min_distance=1.78, seed=3)
ice["molecule"].max(), len(ice)  # 29805 molecules, 89415 atoms
```

## Are the molecules whole?

[`ChemicalSpecies`](../analysis/species.md) finds the molecules from the distances alone
and does not use the `molecule` column:

```python
from mdapy.analysis import ChemicalSpecies

ChemicalSpecies().compute(ice).counts()  # H2O 29805, and nothing else
```

The topology contains the bonds and angles of the molecules that are left. The box cuts
some molecules at its faces, and the `image` column tells how to put them together again.
`mdapy.io.write("ice.data", ice)` therefore writes a complete data file for LAMMPS.

## Which ice?

[CHILL+](../analysis/chill-plus.md) needs only the oxygen atoms. It finds cubic ice inside
the grains and other structures at the boundaries.

```python
from mdapy.identify import ChillPlus
from mdapy.visualization import render, write_png

water = ice.filter(element="O")
chill = ChillPlus(cutoff=3.5).compute(water)
chill.counts()  # {'other': 6196, 'cubic_ice': 20883, 'interfacial_ice': 2291, ...}
```

```python
half = water["positions.z"] < 50.0
structures = render(
    water,
    atoms=half,
    color=chill,
    width=950,
    height=700,
    box=False,
    legend=True,
)
# a slab of whole molecules, chosen by their oxygen atoms
middle = (water["positions.z"] > 48.0) & (water["positions.z"] < 54.0)
slab = np.isin(ice["molecule"], water["molecule"][middle])
molecules = render(
    ice,
    atoms=slab,
    color="grain",
    colormap="labels",
    representation="ball_and_stick",
    bonds="topology",
    view="top",
    box=False,
    width=800,
    height=700,
    legend=True,
)
write_png("images/molecular-polycrystal.png", np.hstack([structures, molecules]))
```

![A polycrystal of ice](images/molecular-polycrystal.png)

*Left: the oxygen atoms of the lower half of the box, colored by the structure that CHILL+
finds. Right: a slab of whole molecules, colored by grain, with the bonds of the
topology.*

At the boundaries, the hydrogen bonds do not follow the rules of ice. If you compute
anything that depends on them, first relax the polycrystal with a potential for water.

## See also

- [Polycrystals and twins](../structures/build/polycrystals.md).
- [Chemical species](../analysis/species.md) and [CHILL+](../analysis/chill-plus.md).
- [Rendering](../analysis/visualization/rendering.md).

Next, in Molecular dynamics: [A copper cluster melting](cluster-melting.md).
