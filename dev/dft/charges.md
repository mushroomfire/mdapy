# Charges and moments of the atoms

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

To assign a charge and a magnetic moment to each atom, the electron density of the cell has
to be divided among the atoms. MDAPY can do this in three ways:

- **Hirshfeld** divides each point of space among the nearby atoms, in proportion to the
  densities of the free atoms. The [DFT](dft.md) can compute these charges with every
  calculation.
- **Bader** cuts the density along surfaces between the atoms. You can compute these charges
  with every calculation, or afterwards from an electronic structure.
- **Löwdin** [projects the states on the pseudo-orbitals](projections.md) of an electronic
  structure.

## In each calculation { #in-each-computation }

With `hirshfeld=True`, each calculation also computes Hirshfeld's charges. Each point of
the grid is divided among the atoms in proportion to the densities that their free atoms,
taken from the pseudopotentials, have at this point. The charge of an atom is its number
of valence electrons minus the electrons in its share. With spin, its moment is its share
of the magnetization.

The charges and moments are in `last`. The result also contains them as the columns
`hirshfeld_charge` (elementary charges) and `hirshfeld_moment` (Bohr magnetons), so
`attach` adds them to the system and `write` saves them in every frame:

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.io import write

dft = DFT(600.0, magmoms={"Fe": 2.5, "Ni": 0.6}, hirshfeld=True)
frame = dft.compute(system, ("energy", "forces", "virial")).attach(system)
frame["hirshfeld_charge"], frame["hirshfeld_moment"]
write("labels.xyz", frame)  # with the two columns
```

The shares cover the whole cell. The charges therefore add up to zero in a neutral cell, and
the moments to `magnetization`. The density includes the augmentation charges of ultrasoft
and PAW pseudopotentials, but not the one-center corrections of PAW.

Unlike the moments inside spheres, Hirshfeld's charges and moments need no radius. They also
change smoothly as the atoms move, which makes them suitable labels for a model of charges
and moments. They depend on the pseudopotentials, because these define the free atoms, so
compare only labels computed with the same files.

With `bader=True`, each calculation also computes Bader's charges, in the same way as
[`ElectronicStructure.bader`](#bader-charges-of-a-ground-state). `last` then contains
`bader_charges`, `bader_volumes` (Å³) and, with spin, `bader_moments`, and the result has
the columns `bader_charge`, `bader_volume` and `bader_moment`.

Bader's charges are larger than Hirshfeld's, because Hirshfeld divides every point among
all the atoms near it. Bader's charges can jump while the atoms move, when a boundary
between two atoms passes a saddle point of the density.

## Bader charges of a ground state

`bader()` divides the valence density at the surfaces through which its gradient has no flux
([Bader 1990](../reference/references.md#bader1990)). They enclose one basin around each
maximum of the density: the points from which the density rises to this maximum. The charge
of an atom is its number of valence electrons minus the electrons in its basin. `bader()`
also returns the volume of each basin:

<!-- skip-test -->
```python
import numpy as np

import mdapy
from mdapy.properties.electronic import electronic_structure
from mdapy.transform import replicate
from mdapy.visualization import render

# rutile
a, c, u = 4.594, 2.959, 0.305
box = mdapy.Box(np.diag([a, a, c]))
fractions = [[0, 0, 0], [0.5, 0.5, 0.5], [u, u, 0], [1 - u, 1 - u, 0],
             [0.5 + u, 0.5 - u, 0.5], [0.5 - u, 0.5 + u, 0.5]]  # fmt: skip
rutile = mdapy.System(
    np.array(fractions) @ box.matrix, box, elements=["Ti"] * 2 + ["O"] * 4
)
structure = electronic_structure(rutile, DFT(1000.0, smearing="gaussian", sigma=0.05))
bader = structure.bader()
bader.charges  # e: 2.27 on Ti, -1.13 on O
bader.volumes  # Å³: 7.2 and 12.0
charged = replicate(rutile.with_columns(bader), (3, 3, 1))  # bader_charge, bader_volume
render(charged, "images/electronic-bader.png", color="bader_charge", colormap="coolwarm",
       value_range=(-2.5, 2.5), legend="Bader charge (e)", radius=0.5, view="top")  # fmt: skip
```

![Bader charges of rutile](images/electronic-bader.png)

*Rutile seen along c, with each atom colored by its Bader charge. Each titanium atom has
lost 2.27 electrons, 1.13 to each of the two oxygen atoms of the formula unit.*

| Attribute | Type | Meaning |
|---|---|---|
| `charges` | (N,) float64 | the number of valence electrons of each atom minus the electrons in its basin, e |
| `volumes` | (N,) float64 | the volume of each basin, Å³ |
| `moments` | (N,) or (N, 3) float64, or `None` | with spin, the magnetization of each basin, μB; vectors with noncollinear spins |
| `nonnuclear` | (A, 3) float64 | the positions in Å of the maxima that are farther than 0.53 Å from every atom |
| `vacuum_electrons`, `vacuum_volume` | float64 | the electrons and the volume (Å³) of the vacuum |

`system.with_columns(bader)` adds the columns `bader_charge`, `bader_volume` and, with
spin, `bader_moment`.

**On the grid.** MDAPY uses the weight method of
[Yu and Trinkle (2011)](../reference/references.md#yu2011). Each point of the density grid
passes its electrons to the neighbors with a higher density, in proportion to the flux
through the faces of its Voronoi cell. A point at the boundary of two basins thus belongs
partly to both, and the charges converge quickly with the grid, whatever the shape of the
cell.

**The nuclei.** The valence density of a pseudopotential does not always have a maximum at
the nucleus. MDAPY therefore finds the basins in the valence density plus the partial core
charges of the pseudopotentials, which produce this maximum. In the same way, the
boundaries of Bader charges from VASP come from the all-electron density with the cores.
Only the valence electrons are counted, including the augmentation charges of ultrasoft
and PAW pseudopotentials.

**Maxima between the atoms.** Metals of low density can have a maximum far from every atom.
Its basin goes to the nearest atom, and `nonnuclear` lists its position.

**Vacuum.** Points where the density with the cores is below 1e-3 e/Å³ belong to no atom.
Their electrons and volume are in `vacuum_electrons` and `vacuum_volume`.

**Moments.** With spin, the magnetization is divided by the same basins, so the moments
add up to the magnetization.
