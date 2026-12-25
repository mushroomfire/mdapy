# Spin spirals

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#spin-spirals)</p>

`spin_spiral` turns the moments of the crystal by 2π **q** · **R** about z from the cell
at the origin to the cell at **R**: a flat spiral where the moments lie in the plane normal
to z, a cone where they lean out of it. The spiral of any wave vector **q**, a fraction of
the reciprocal lattice vectors or not, costs about as much as the cell of its atoms
alone, where a supercell would need as many cells as the spiral takes to come round:

<!-- skip-test -->
```python
import numpy as np

import mdapy
from mdapy.calculators import DFT
from mdapy.visualization import plot

# bcc iron in its cubic cell of two atoms
a = 2.83  # Å
iron = mdapy.System(np.array([[0.0, 0.0, 0.0], [a / 2, a / 2, a / 2]]),
                    mdapy.Box(np.diag([a, a, a])), elements=["Fe", "Fe"])  # fmt: skip
fractional = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])

xi = np.linspace(0.0, 1.0, 11)  # from Γ to H, q = ξ 2π/a along z
energies = []
for value in xi:
    q = np.array([0.0, 0.0, value])
    # each moment turned by 2π q · x of its atom: a flat spiral along z
    angle = 2 * np.pi * fractional @ q
    moments = 2.2 * np.column_stack([np.cos(angle), np.sin(angle), np.zeros(2)])
    # one density cutoff for all: that of the largest q
    dft = DFT(800.0, ecutrho=4000.0, kpoints=(14, 14, 14), smearing="marzari-vanderbilt",
              sigma=0.1, magmoms=moments, spin_spiral=q, symmetry=False)  # fmt: skip
    energies.append(dft.compute(iron).energy / 2)  # eV per atom
    print(value, energies[-1], dft.last["magnetic_moments"])

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(xi, 1e3 * (np.array(energies) - energies[0]), "o-")
    ax.set_xlabel("q (2π/a)")
    ax.set_ylabel("energy (meV per atom)")
    plot.save(fig, "images/spin-spirals-iron", formats=("png",))
```

![Flat spin spirals of iron](images/spin-spirals-iron.png)

*The energy of flat spirals of bcc iron with PBE along Γ–H, relative to the
ferromagnet; at H the moments of the two atoms of the cubic cell are opposite, the
antiferromagnet of the CsCl structure.*

| Name | Type | Default | Meaning |
|---|---|---|---|
| `spin_spiral` | (3,) float64 | None | **q**, fractions of the reciprocal lattice vectors of the cell; None or zeros for none |
| `magmoms` | (N, 3) float64 | | the moments of the atoms of the cell at the origin, vectors, Bohr magnetons |

A cell of one atom at the origin takes the moment itself, along x for a flat spiral and
leaning from z by the cone angle for a cone. Of several atoms each takes its own vector,
the one it has in the cell at the origin: a spiral in phase with the positions of the
atoms, as above, turns the moment of the atom at **x** by 2π **q** · **x**; any other
phases between the atoms of the cell are as free as in a cell without a spiral, and the
field relaxes them. The moments of the cell at **R** are those turned by 2π **q** · **R**
about z. A spiral of **q** and one of −**q** have the same energy, as have **q** and
**q** plus a reciprocal lattice vector with the moments turned accordingly; at half a
reciprocal lattice vector the moments of neighbouring cells are opposite, the collinear
antiferromagnet of the cell twice as long.

The bands are spinors, of the generalized Bloch theorem
([Sandratskii 1991](../reference/references.md#sandratskii1991)): of each wave
vector **k** the spin up lies on the plane waves **k** − **q**/2 + **G** and the spin
down on **k** + **q**/2 + **G**, each within `encut`. In the frame that turns with the
spiral the density, the magnetization and the potentials are periodic in the cell, and
the self-consistent field runs there. Exchange and correlation are local in LDA; of PBE
and PBEsol the gradients of the magnetization are those of the crystal turned into that
frame. The density cutoff is by default the reach of the products of the bands in that
frame, (√(8 E<sub>cut</sub>) + |**q**|)²/2 in hartree, a little above the 4 `encut` of a
cell without a spiral; `ecutrho` sets another.

No operation of the crystal keeps a spiral in general, so that the k-points are those
of the mesh without the symmetry of the crystal; `symmetry=True` raises. Of a flat spiral,
all `magmoms` normal to z, **k** and −**k** are one: time reversal turns the moments over and half
a turn of the spins about z turns them back, which leaves half of the mesh. A cone takes the
whole mesh. Energies of different **q** compare best on the same mesh and the same density
cutoff, that of the largest **q** given to all as `ecutrho`: the default grows with |**q**|,
and the cores of the pseudopotentials, cut on different spheres, would shift the spirals
against each other. The differences of spirals are milli-electronvolts per atom, and
they need meshes as dense as those of a magnetic anisotropy. Where the bands of such a
mesh do not fit on the GPU, `bands_on_host=True` [keeps them on the host](gpus.md#bands-on-the-host)
with the same results: a spiral of FeGe (8 atoms, 4 × 4 × 24 k-points) took 6 % longer on a V100.

Spirals take norm-conserving pseudopotentials, LDA, PBE and PBEsol, and the moments as
vectors. That of iron from PseudoDojo has [too large a moment](functionals.md#iron-with-moments);
the energy of the spiral compared [holds](verification.md#iron-with-other-pseudopotentials-and-with-elk). Spin-orbit coupling turns with the lattice, not with the spiral, so that the
cell would not be periodic: spirals take no `spin_orbit`. Its first order is the
[Dzyaloshinskii–Moriya interaction](dmi.md). Not with DFT+U, `"r2scan"`,
`"hse"`, `constrain_moments`, `relax_moments` or `precision="mixed"` either.

## Results

`compute` gives the energy per cell, the forces on its atoms and the virial, at a fixed
**q** in fractions of the reciprocal vectors: the spiral strains with the cell. `last`
holds:

| Name | Type | Unit | Meaning |
|---|---|---|---|
| `spin_spiral` | (3,) float64 | | **q**, as given |
| `magnetic_moments` | (N, 3) float64 | Bohr magneton | the moment of each atom of the cell at the origin: the magnetization of its sphere in the frame that turns with the spiral about the atom |
| `magnetization` | (3,) float64 | Bohr magneton | (0, 0, M<sub>z</sub>) per cell: the parts in the plane cancel over the crystal |

The moment of an atom is that of its sphere as without a spiral, but the magnetization
inside the sphere turns with **q** · (**r** − **τ**) about the atom first: in a supercell
of the spiral the sphere's moment in the plane is smaller by the mean of
cos(**q** · (**r** − **τ**)) over it.

The density that `save` writes and `start` reads is that of the frame that turns. The
[electronic structure](electronic-structure.md), phonons and the dielectric response
are not computed of a spiral: they raise `InvalidParameter`.

## Errors

| Error | When |
|---|---|
| `InvalidParameter` | `spin_spiral` is not three finite numbers; with `spin_orbit`, `hubbard`, `"r2scan"`, `"hse"`, `symmetry=True`, `constrain_moments`, `relax_moments` or `precision="mixed"`; `magmoms` are not vectors |
| `InvalidParameter` | ultrasoft or PAW pseudopotentials |
