# Charges and moments of the atoms

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

The density of a cell can be shared among its atoms in three ways: by Hirshfeld's weights and by Bader's surfaces, in each computation of the [DFT](dft.md) or after it, and by the [projections on the pseudo-orbitals](projections.md) of an electronic structure.

## In each computation

With `hirshfeld=True` each computation also shares the density among the atoms as
Hirshfeld did: each point of the grid goes to the atoms in proportion to the densities
their free atoms, those of the pseudopotentials, have there. The charge of an atom is its
valence less the electrons of its share, and with spin its moment is its share of the
magnetization. They are in `last` and become the columns `hirshfeld_charge` (elementary
charges) and `hirshfeld_moment` (Bohr magnetons) of a result, and so of each frame that
`attach` and `write` give:

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.io import write

dft = DFT(600.0, magmoms={"Fe": 2.5, "Ni": 0.6}, hirshfeld=True)
frame = dft.compute(system, ("energy", "forces", "virial")).attach(system)
frame["hirshfeld_charge"], frame["hirshfeld_moment"]
write("labels.xyz", frame)  # with the two columns
```

The shares cover the whole cell, so the charges add up to zero in a neutral cell and the
moments to `magnetization`, whatever the cell; the augmentation charges of ultrasoft and
PAW pseudopotentials count, the one-center corrections of PAW do not. Unlike the moments in
spheres, they need no radius, and they change smoothly as the atoms move, as the labels of
a model of charges and moments need. They depend on the pseudopotentials, whose free atoms
set the shares: compare them across labels computed with the same files.

With `bader=True` each computation also shares the density by Bader's surfaces of zero
flux, as [`ElectronicStructure.bader`](#bader-charges-of-a-ground-state) does:
`last` holds `bader_charges`, `bader_volumes` (Å³) and with spin `bader_moments`, and a
result the columns `bader_charge`, `bader_volume` and `bader_moment`. Bader's charges are
larger than Hirshfeld's, which share every point among all atoms near it, and they jump when a
surface of zero flux passes a saddle of the density as the atoms move.

## Bader charges of a ground state

`bader()` shares the valence density among the atoms by the surfaces
of zero flux of its gradient ([Bader 1990](../reference/references.md#bader1990)):
the basin of each maximum, the points from which the density rises to it. Each atom gets
the electrons of its basin, the charge its valence less those, and its volume:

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

*Rutile seen along c, each atom colored by its Bader charge: titanium gives oxygen 2.27
electrons, 1.13 to each of the two oxygens of its formula.*

| Attribute | Type | Meaning |
|---|---|---|
| `charges` | (N,) float64 | the valence of each atom less the electrons of its basin, e |
| `volumes` | (N,) float64 | the volume of each basin, Å³ |
| `moments` | (N,) float64 or `None` | with spin, the magnetization of each basin, μB |
| `nonnuclear` | (A, 3) float64 | the positions in Å of maxima farther than 0.53 Å from every atom |
| `vacuum_electrons`, `vacuum_volume` | float64 | the electrons and the volume (Å³) of the vacuum |

`system.with_columns(bader)` adds the columns `bader_charge`, `bader_volume` and, with
spin, `bader_moment`.

The basins follow the weight method of
[Yu and Trinkle (2011)](../reference/references.md#yu2011): each point of the grid of
the density goes to its neighbors of higher density in proportion to the flux through
the faces of its Voronoi cell, in any cell, so that a point on a surface between basins
goes to both in part and the charges converge quickly with the grid. The valence density
of a pseudopotential need not have a maximum at its nucleus: the basins are those of the
valence density with the partial core charges of the pseudopotentials, which put one
there, as the surfaces of VASP's charges are those of the all-electron density with the
cores; the electrons counted are the valence ones, with the augmentation charges of
ultrasoft and PAW pseudopotentials. A maximum away from every atom, as metals of low
density can have, gives its basin to the nearest atom and is listed in `nonnuclear`.
Where the density with the cores is below 1e-3 e/Å³, in a vacuum, the points belong to
no atom. With spin, the magnetization is shared with the same basins, so that the moments
add up to the magnetization.
