# Projected densities of states

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

Projections tell you how much each atomic orbital contributes to the electronic states.
MDAPY projects the states on the pseudo-orbitals of the atoms that the pseudopotential
files contain, such as 3s, 3p, 3d and 4s for iron. There are two methods:

- `projected_dos` returns the density of states of each atom and pseudo-orbital, summed
  over its m, in the same form as `dos` returns the total;
- `populations` returns the electrons in each pseudo-orbital in the self-consistent
  calculation and, with spin, its moment.

Both are methods of the `ElectronicStructure` that
[`electronic_structure(system, dft)`](electronic-structure.md) returns, called `structure`
below. As in Quantum ESPRESSO's `projwfc.x`, the pseudo-orbitals are first made
orthonormal by Löwdin's method, including the overlap of ultrasoft and PAW
pseudopotentials.

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell
from mdapy.visualization import plot

iron = primitive_cell(build_crystal("bcc", 2.83, elements="Fe"))
dft = DFT(1200.0, kspacing=0.2, smearing="marzari-vanderbilt", magmoms={"Fe": 2.5})
structure = electronic_structure(iron, dft)
populations = structure.populations()
populations.channels  # ((0, '3S', 0), (0, '3P', 1), (0, '3D', 2), (0, '4S', 0))
populations.populations  # electrons: 1.98, 6.00, 6.84, 0.96
populations.moments  # μB: 0.00, 0.00, 2.41, -0.06

pdos = structure.projected_dos(energies=np.linspace(-8.0, 6.0, 1401), bands=16)
d = pdos.channels.index((0, "3D", 2))
with plot.style():
    fig, ax = plot.figure("single")
    for s, sign, style in ((0, 1, "-"), (1, -1, "--")):  # up, then down below
        ax.plot(pdos.energies, sign * pdos.dos[s], color="0.6", ls=style)
        ax.plot(pdos.energies, sign * pdos.projected[s, d], ls=style)
    plot.save(fig, "images/electronic-projected", formats=("png",))
```

![Projected density of states of iron](images/electronic-projected.png)

*Total density of states of ferromagnetic iron (gray) and the part of its 3d
pseudo-orbital (color), with spin up above the axis and spin down below. The 3d states
make up nearly all of the density within 5 eV of the Fermi level. Their spin-up states are
filled and their spin-down states half empty, which gives the 3d moment of 2.4 μB.*

The result depends on the kind of spin:

- **Spinors with scalar-relativistic pseudopotentials** are projected on each
  pseudo-orbital with spin up and with spin down. If the spinors are magnetized, the
  moments are vectors, (C, 3).
- **Fully relativistic pseudopotentials** have orbitals of a total angular momentum j. The
  states are projected on $|l\,j\,m_j\rangle$, as in `projwfc.x`, and the labels of the
  channels contain j, such as `(0, "5D5/2", 2)` and `(0, "5D3/2", 2)` for gold. There are
  no moments in this case.

In the table, C is the number of channels, S the number of spins, F the number of energies
and N the number of atoms:

| Attribute | Type | Meaning |
|---|---|---|
| `channels` | tuple of (int32, str, int32) | for each channel the atom, the label of the pseudo-orbital (with j if fully relativistic, `"5D5/2"`) and l |
| `projected` | (S, C, F) float64 | of `ProjectedDOS`: the density of states of each channel, per eV |
| `dos`, `energies`, `fermi`, `mesh` | | of `ProjectedDOS`: as in `ElectronicDOS` |
| `populations` | (C,) float64 | of `OrbitalPopulations`: the electrons of each channel, both spins |
| `moments` | (C,) or (C, 3) float64 or `None` | of `OrbitalPopulations`: the moment of each channel in μB; with collinear spin a number, spin up minus spin down; with magnetized spinors and scalar-relativistic pseudo-orbitals a vector; otherwise `None` |
| `of_atoms()` | (N,) float64 | of `OrbitalPopulations`: the electrons of each atom |
| `atoms` | int32 | of `OrbitalPopulations`: the number of atoms N |
| `spilling` | float64 | the mean part of the states that lies outside the pseudo-orbitals; `ProjectedDOS` averages over the bands you asked for, `OrbitalPopulations` over the occupied states |

`iron.with_columns(populations)` adds the electrons of each atom as the column
`lowdin_electrons` and, with spin, its moment as `lowdin_moment`.

## What the projections leave out

The pseudo-orbitals describe the states near the atoms. States far above the Fermi level,
and states between the atoms, lie partly outside them. This part is the spilling, and the
channels add up to the total density of states minus the spilling.

## How they are computed

With the tetrahedron method, the density of a channel weights each tetrahedron by the mean
of the projections at its corners. The states of a degenerate set share their projections
equally, because the eigensolver would otherwise divide them at random. If the calculation
uses symmetry, only one wave vector of each star is computed, and the operations carry its
projections over to the atoms that they move. The projections of spinors are
computed at every wave vector, because their spin turns with the operations.
