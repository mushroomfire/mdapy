# Projected densities of states

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

The states project on the pseudo-orbitals of the atoms
that the pseudopotentials hold (3s, 4s, 3p and 3d of iron, for one), made orthonormal
as Löwdin did, with the overlap of ultrasoft and PAW pseudopotentials, as Quantum
ESPRESSO's `projwfc.x` makes them. `projected_dos` gives the density of states of each
atom and pseudo-orbital, its m together, as `dos` gives the whole, and `populations`
the electrons of each in the self-consistent field, and with spin its moment. Both are methods of an `ElectronicStructure`, the result of [`electronic_structure(system, dft)`](electronic-structure.md), which runs the self-consistent field once; `structure` below is one.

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

*The density of states of ferromagnetic iron, up above and down below, gray, and that of
its 3d pseudo-orbital, which holds nearly all of it within 5 eV of the Fermi level: its
up states filled, its down states half empty, the 2.4 μB of the 3d.*

Spinors project on each pseudo-orbital with spin up and with spin down, and on the
states $|l\,j\,m_j\rangle$ of the orbitals of fully relativistic pseudopotentials, as
`projwfc.x` does: their channels carry j in the label, `(0, "5D5/2", 2)` and
`(0, "5D3/2", 2)` of gold. The moments of magnetized spinors on scalar-relativistic
pseudo-orbitals are vectors, (C, 3); with fully relativistic ones there are none.

| Attribute | Type | Meaning |
|---|---|---|
| `channels` | tuple of (int32, str, int32) | the atom, the label of its pseudo-orbital (of a fully relativistic one with its j, `"5D5/2"`) and its l of each channel |
| `projected` | (S, C, F) float64 | of `ProjectedDOS`: the density of each channel, per eV |
| `dos`, `energies`, `fermi`, `mesh` | | of `ProjectedDOS`: as `ElectronicDOS` |
| `populations` | (C,) float64 | of `OrbitalPopulations`: the electrons of each channel, both spins |
| `moments` | (C,) or (C, 3) float64 or `None` | of `OrbitalPopulations`: with collinear spin the electrons up less down of each channel; of magnetized spinors on scalar-relativistic pseudo-orbitals the vector of each; μB |
| `of_atoms()` | (N,) float64 | of `OrbitalPopulations`: the electrons of each atom |
| `atoms` | int32 | of `OrbitalPopulations`: the number of atoms N |
| `spilling` | float64 | the mean of the part of each state outside the pseudo-orbitals: of the bands asked for in `ProjectedDOS`, of the occupied states in `OrbitalPopulations` |

`iron.with_columns(populations)` adds the electrons of each atom as the column
`lowdin_electrons` and, with spin, its moment as `lowdin_moment`.

The pseudo-orbitals span the states near the atoms; the states far above the Fermi
level, and those between the atoms, spill out of them, so that the channels add up to
the whole density less the spilling. The density of each channel with the tetrahedron
method weighs each tetrahedron by the mean of the weights at its corners; the states of
a degenerate set share their projections equally, which the eigensolver would split at
random. With the symmetry of the field, one wave vector of each star is solved and the
operations carry its projections to the atoms they move; the projections of spinors, whose
spin turns with the operations, are solved at every wave vector.
