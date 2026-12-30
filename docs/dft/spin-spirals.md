# Spin spirals

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#spin-spirals)</p>

In a spin spiral, the magnetic moments turn from cell to cell by an angle that is
proportional to the distance. To compute one, set `spin_spiral` to its wave vector **q**.
The moments of the cell at **R** are then those of the cell at the origin, turned about z
by 2π **q** · **R**. If the moments lie in the plane normal to z, the spiral is flat. If
they lean out of this plane, they form a cone.

The wave vector does not have to be a simple fraction of the reciprocal lattice vectors.
Any spiral costs about as much as the cell of its atoms alone. A supercell would need as
many cells as the spiral takes for a full turn.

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

*The energy of flat spirals of bcc iron with PBE along Γ–H, relative to the ferromagnet.
At H, the moments of the two atoms of the cubic cell are opposite. This is the
antiferromagnet of the CsCl structure.*

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `spin_spiral` | (3,) float64 | None | **q**, in fractions of the reciprocal lattice vectors of the cell. None or zeros mean no spiral |
| `magmoms` | (N, 3) float64 | | the moments of the atoms in the cell at the origin, as vectors in Bohr magnetons |

**One atom in the cell.** If the atom is at the origin, set its moment directly: along x
for a flat spiral, or tilted from z by the cone angle for a cone.

**Several atoms.** Set for each atom the moment it has in the cell at the origin. For a
spiral whose phase follows the positions of the atoms, as in the example, turn the moment
of the atom at **x** by 2π **q** · **x**. You can also start from other phases between the
atoms of the cell. They are as free as in a cell without a spiral, and the self-consistent
calculation relaxes them.

**Equivalent spirals.** The spirals of **q** and −**q** have the same energy. The energy
also stays the same if you add a reciprocal lattice vector to **q** and turn the moments
accordingly. In a flat spiral whose **q** is half a reciprocal lattice vector, the moments
of neighboring cells along it are opposite. With one atom in the cell, this is the
collinear antiferromagnet of a cell twice as long.

**A picture of a spiral.** `spiral_supercell(system, q)` of `mdapy.properties.magnetism` returns a
supercell with the moments of the whole wave, which you can
[draw](../analysis/visualization/vibrations-and-moments.md#spin-spirals) or use as the start of a
[spin-lattice simulation](../simulation/spin-lattice.md).

## Choosing the settings

**Compare energies at the same density cutoff.** By default, the density cutoff grows with
|**q**|. The cores of the pseudopotentials would then be cut off at different spheres,
which shifts the energies of the spirals relative to each other. Set `ecutrho` for all
spirals to the value that the largest **q** needs, as in the example. The default is (√(8
E<sub>cut</sub>) + |**q**|)²/2 in hartree, with E<sub>cut</sub> in hartree and the length
|**q**| in 1/bohr, including the factor 2π. This is a little above the 4 `encut` of a cell
without a spiral.

**Use the same dense mesh of k-points.** The differences between spirals are
millielectronvolts per atom, so they need meshes as dense as a magnetic anisotropy does.
In general, a spiral does not keep any symmetry operation of the crystal, so MDAPY does
not use the symmetry to reduce the mesh, and `symmetry=True` raises an error. There is one
exception. In a flat spiral, where all `magmoms` are normal to z, **k** and −**k** are
equivalent, and half of the mesh is enough. A cone needs the whole mesh.

**If the bands do not fit on the GPU,** set `bands_on_host=True` to [keep them on the
host](gpus.md#bands-on-the-host). The results are the same. A spiral of FeGe (8 atoms,
4 × 4 × 24 k-points) took 6 % longer in this way on a V100.

## What it works with

Spirals work with norm-conserving pseudopotentials, with LDA, PBE and PBEsol, and with
moments given as vectors. They do not work with DFT+U, `"r2scan"`, `"hse"`,
`constrain_moments`, `relax_moments`, `total_magnetization` or `precision="mixed"`.

**Spin-orbit coupling** is not supported either. It turns with the lattice and not with
the spiral, so the cell would no longer be periodic. You can compute its first order as
the [Dzyaloshinskii–Moriya interaction](dmi.md).

**Iron.** The iron pseudopotential of PseudoDojo has [too large a
moment](functionals.md#iron-with-moments). For the spiral that was compared, however, its
energy with PBE agrees with PAW [within 2
%](verification.md#iron-with-other-pseudopotentials-and-with-elk).

## Results

`compute` returns the energy per cell, the forces on its atoms and the virial. The virial
belongs to a fixed **q** in fractions of the reciprocal lattice vectors, so the spiral is
strained together with the cell. `last` contains:

| Name | Type | Unit | Meaning |
|---|---|---|---|
| `spin_spiral` | (3,) float64 | | **q**, as given |
| `magnetic_moments` | (N, 3) float64 | Bohr magneton | the moment of each atom of the cell at the origin: the magnetization in the sphere around the atom, in the frame that turns with the spiral about this atom |
| `magnetization` | (3,) float64 | Bohr magneton | (0, 0, M<sub>z</sub>) per cell, because the components in the plane cancel over the crystal |

As without a spiral, the moment of an atom is the integral over its sphere. Before the
integration, however, MDAPY turns the magnetization back by 2π **q** · (**r** − **τ**)
about the atom at **τ**. In a supercell of the same spiral, this is not done. The moment in the
plane is then smaller by a factor, the mean of cos(2π **q** · (**r** − **τ**)) over the
sphere.

The density that `save` writes and `start` reads is the density in the frame that turns
with the spiral. The [electronic structure](electronic-structure.md), phonons and the
dielectric response cannot be computed for a spiral and raise `InvalidParameter`.

## Errors

| Error | When |
|---|---|
| `InvalidParameter` | `spin_spiral` is not three finite numbers, or `magmoms` are not vectors |
| `InvalidParameter` | `spin_spiral` is used with `spin_orbit`, `hubbard`, `"r2scan"`, `"hse"`, `symmetry=True`, `constrain_moments`, `relax_moments`, `total_magnetization` or `precision="mixed"` |
| `InvalidParameter` | a pseudopotential is ultrasoft or PAW |

## Definition

The bands are spinors that follow the generalized Bloch theorem ([Sandratskii
1991](../reference/references.md#sandratskii1991)). For each wave vector **k**, the
spin-up component is expanded in the plane waves **k** − **q**/2 + **G** and the spin-down
component in **k** + **q**/2 + **G**, each within `encut`.

In the frame that turns with the spiral, the density, the magnetization and the potentials
are periodic in the cell. MDAPY runs the self-consistent calculation in this frame. In
LDA, exchange and correlation are local. For PBE and PBEsol, the gradients of the
magnetization are those in the crystal, transformed into the turning frame. The default
density cutoff is the energy of the largest wave vector that products of the bands reach
in this frame.

In a flat spiral, **k** and −**k** are equivalent for the following reason. Time reversal
inverts the moments, and half a turn of the spins about z turns them back.
