# Cutoffs, k-points and their errors

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

The numerical accuracy of a [DFT](dft.md) result depends on the cutoff of the plane waves
(`encut`), the mesh of k-points (`kspacing` or `kpoints`) and, in a metal, the width of
the smearing (`sigma`). To check it, raise the cutoff, make the mesh denser or reduce the
smearing until the quantity you need stops changing. How far you have to go depends on the
quantity. Differences of energy and forces converge long before total energies do, while a
stress or a magnetic anisotropy needs more than an energy.

MDAPY can estimate two of the remaining errors itself: the [Pulay
stress](#the-pulay-stress), which comes from the finite cutoff, and the [error of the
mesh](#the-error-of-the-mesh).

## Converging the cutoff and the mesh

Vary the cutoff and the mesh one at a time and keep the other at a high value. Compare
each result with the one at the highest setting: the energy per atom, the largest
difference of any force and the pressure. The example does this for silicon, with one atom
moved off its site so that the forces are not zero:

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.visualization import plot

silicon = build_crystal("diamond", 5.431, elements="Si")  # 8 atoms
positions = silicon["positions"].copy()
positions[0] += 0.05  # Å
cell = silicon.with_columns(positions=positions)


def compute(encut, kspacing):
    dft = DFT(encut, kspacing=kspacing, smearing="fixed")
    result = dft.compute(cell, ("energy", "forces", "virial"))
    pressure = -np.trace(result.stress) / 3  # GPa
    return result.energy / len(cell), result.forces, pressure


def errors(results, best):
    return (
        [abs(e - best[0]) * 1000 for e, _, _ in results],  # meV per atom
        [np.abs(f - best[1]).max() * 1000 for _, f, _ in results],  # meV/Å
        [abs(p - best[2]) for _, _, p in results],  # GPa
    )


cutoffs = [250.0, 300.0, 350.0, 400.0, 450.0, 500.0]
by_cutoff = errors([compute(e, 0.15) for e in cutoffs], compute(800.0, 0.15))
spacings = [0.6, 0.45, 0.3, 0.25, 0.2]
by_mesh = errors([compute(500.0, k) for k in spacings], compute(500.0, 0.1))

with plot.style():
    fig, (left, right) = plot.figure("double", 60, ncols=2, sharey=True)
    for name, values in zip(
        ("energy (meV/atom)", "force (meV/Å)", "pressure (GPa)"), by_cutoff
    ):
        left.semilogy(cutoffs, values, "o-", label=name)
    for values in by_mesh:
        right.semilogy(spacings, values, "o-")
    left.set_xlabel("encut (eV)")
    right.set_xlabel("kspacing (1/Å)")
    right.invert_xaxis()
    left.set_ylabel("Difference from the converged value")
    left.legend()
    plot.save(fig, "images/dft-convergence", formats=("png",))
```

![The energy, a force and the pressure of silicon against the cutoff and the spacing of the mesh](images/dft-convergence.png)

*Errors of the energy, the forces and the pressure of eight silicon atoms, against the
cutoff (left) and the spacing of the k-points (right), with the norm-conserving file of
PseudoDojo on an NVIDIA RTX A2000. The energy needs the most: it is within 1 meV per atom
from 450 eV and a spacing of 0.25 1/Å. The forces are within 1 meV/Å from 350 eV and 0.25
1/Å, and the pressure is within 0.1 GPa from 350 eV and 0.3 1/Å.*

For a training set, choose the cutoff and the mesh so that the energies are within about 1
meV per atom and the forces within about 10 meV/Å. Elastic constants and relaxed cells
need the pressure within about 0.1 GPa, which takes a higher cutoff or the correction for
the [Pulay stress](#the-pulay-stress). A metal needs a denser mesh than silicon, and the
smaller its smearing `sigma`, the denser the mesh has to be.

### Elastic constants of a metal

The elastic constants of a metal need the densest mesh of all, because a strain moves
bands across the Fermi level. The table shows this for fcc aluminium, with PBE at 400 eV
and the constants in GPa:

| `smearing`, `sigma` (eV) | `kspacing` (1/Å) | Mesh of the cubic cell | C11 | C12 | C44 |
|---|---|---|---|---|---|
| the defaults: Gaussian, 0.1 | 0.25 | 7 × 7 × 7 | 51 | 89 | 19 |
| Marzari-Vanderbilt, 0.25 | 0.3 | 6 × 6 × 6 | 145 | 45 | −6 |
| Marzari-Vanderbilt, 0.25 | 0.1 | 16 × 16 × 16 | 140 | 49 | 29 |
| Marzari-Vanderbilt, 0.25 | 0.065 | 24 × 24 × 24 | 120 | 58 | 33 |
| Marzari-Vanderbilt, 0.5 | 0.065 | 24 × 24 × 24 | 117 | 60 | 36 |

**With the defaults aluminium comes out mechanically unstable**, because C11 is smaller
than C12. In the second row it is unstable too, with a negative C44. The method is not at
fault: Quantum ESPRESSO finds the same constants on the same meshes. So converge
`kspacing` for the elastic constants themselves, not for the energy.

One more detail matters when you compare cells of different size. `kspacing` rounds the
number of k-points up for each cell, so a slightly longer or shorter cell may get another
mesh. The [elastic constants](../properties/elastic-constants.md) and the
[quasi-harmonic](../properties/quasi-harmonic.md) properties keep the mesh fixed over
their small strains. If you fit energies at a few volumes yourself, set `kpoints` instead.

## Forces and the grid of the density

The density is stored on a grid, and the energy depends a little on where the atoms sit
between the grid points. The forces contain this error too. It is largest for light atoms
with hard pseudopotentials at a low `encut`, and for charged molecules and ions, whose
outer electrons spread into the vacuum.

The mean force on the atoms shows how large the error is, because it would be zero in an
exact calculation. MDAPY subtracts this mean from the forces and stores it in
`last["net_force"]` (eV/Å). The error that remains in single forces can be somewhat
larger. If the net force is not small compared with the accuracy you need, raise `encut`,
or make the grid denser by setting `ecutrho` above its default, which is four times
`encut`, or eight times with ultrasoft or PAW pseudopotentials.

A symmetry that maps the atoms onto each other, such as the inversion of a dimer, cancels
the net force before it is measured. `net_force` is then zero and says nothing about the
error. Use `symmetry=False` to see it.

There is a second reason for a denser grid. Some norm-conserving files, such as the one
for oxygen, have a compact partial core charge. At a low `encut`, a density cutoff of four
times `encut` cuts this core off, and the density oscillates around zero where there
should only be vacuum. The table lists the largest value left between 3 and 8 bohr from
the nucleus, for files of PseudoDojo:

| File | `encut` (eV) | `ecutrho` 4 `encut` | 8 `encut` | 12 `encut` |
|---|---|---|---|---|
| O | 544 | 5e-3 e/Å³ | 9e-6 | 6e-9 |
| O | 1088 | 9e-6 | | |
| C | 544 | 2e-7 | | |
| Fe | 1088 | 4e-8 | | |

With a gradient-corrected functional such as PBE, four times `encut` is then too coarse
for a cell with vacuum. The next table shows it for triplet O₂ in a box of 5.5 × 5.7 × 6.5
Å, with PBE at 544 eV. The energy is given relative to its value at 16 times `encut`. The
force is the one along the bond, which is −0.7150 eV/Å at 16 times `encut`:

| `ecutrho` | Energy (meV) | Force (eV/Å) | Change when the molecule moves on the grid |
|---|---|---|---|
| 4 `encut` | −175 | −0.648 | 3 meV, 0.03 eV/Å |
| 6 `encut` | −0.09 | −0.713 | 0.01 meV, 4e-4 eV/Å |
| 8 `encut` | −0.15 | −0.721 | 0.02 meV, 2e-4 eV/Å |
| 12 `encut` | −0.02 | −0.715 | 4e-3 meV, 2e-5 eV/Å |

So set `ecutrho` to eight times `encut` for molecules and surfaces that contain such atoms
at a low `encut`, and also for [their phonons](dfpt.md#molecules-and-surfaces). For a
charged molecule, compare the net force at both settings:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# molecule: a System of O2 in a periodic cell
for factor in (4, 8):
    dft = DFT(680.0, ecutrho=factor * 680.0, kpoints=(1, 1, 1), charge=-1.0,
              total_magnetization=3.0, magmoms=[1.5, 1.5], smearing="gaussian")  # fmt: skip
    dft.compute(molecule)
    print(factor, dft.last["net_force"])
```

The example holds the quartet of O₂⁻. For its ground state, the doublet, set
`total_magnetization=1.0`.

For O₂⁻ in a cell of 5.8 × 4.8 × 5.0 Å, the net force along the molecule falls from 24
meV/Å with four times `encut` (680 eV) to 0.4 meV/Å with eight times. We also compared the
forces with the slope of the energy. On the first grid they were wrong by up to 40 meV/Å,
with PBE and HSE06 alike. On the second grid, or with an `encut` of 1225 eV, which is
usual for oxygen, they were right to less than 0.5 meV/Å.

## The Pulay stress

The pressure from the virial and the pressure from the slope of the energy over the volume
differ if the cutoff is not converged. The reason is the number of plane waves. The virial
is the derivative of the energy with the plane waves kept fixed. If you instead compute a
larger cell at the same cutoff, more plane waves fit below it, and they lower the energy a
little more. The pressure −dE/dV from energies at a fixed cutoff is therefore the pressure
of the virial minus

$$
\frac{2}{3V}\frac{\partial E}{\partial \ln E_\text{cut}},
$$

with $V$ the volume and $E_\text{cut}$ the cutoff `encut`. This term is the Pulay stress
of the incomplete basis ([Francis and Payne
(1990)](../reference/references.md#francis1990)). It vanishes as the cutoff converges.
Because the energy falls with the cutoff, the pressure without the correction is too low,
and cells relaxed with it come out too small.

`basis_correction=True` corrects this. Each calculation with the virial then runs two more
self-consistent fields from its density, with the cutoffs of the plane waves and of the
density both higher and both lower by a factor of $e^{0.025}$, on the grids that the
higher one needs. The difference of their energies gives the derivative, and MDAPY adds
$-\frac{2}{3}\,\partial E/\partial \ln E_\text{cut}$ to the diagonal of the virial. The
two extra fields take fewer steps than the first, but the calculation still takes two and
a half to three times as long.

The derivative depends little on the structure. For a set of labels, estimate it once and
pass it as a number, in eV per atom, which costs nothing more:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell: a System of the crystal, periodic along a, b and c

dft = DFT(250.0, basis_correction=True)
dft.compute(cell, ("energy", "forces", "virial"))
derivative = dft.last["basis_derivative"]  # eV per atom
labels = DFT(250.0, basis_correction=derivative)  # the same correction, no more fields
```

`last["basis_correction"]` is the (3, 3) virial that was added, in eV.

Silicon at 250 eV shows the effect. This is well below the cutoff that its PseudoDojo
pseudopotential needs, and the Pulay stress is 0.7 GPa. From the energies of nine volumes
at this cutoff, which agree with Quantum ESPRESSO to 1e-6 eV, the pressure is 2.07 GPa.
The virial gives 1.34 GPa without the correction and 2.03 GPa with it.

In silicon, aluminium, copper, diamond and iron the corrected pressure is within about 0.1
GPa of the pressure from the energies. In tungsten at 600 eV, where the Pulay stress is 16
GPa, it is within 0.3 GPa. It is less certain in a small cell with few k-points, because
there the energy shows single plane waves that enter or leave the basis. The forces need
no correction, because the plane waves do not move with the atoms.

## The error of the mesh

`mesh_error` tells you how much the energy would change on a denser mesh of k-points,
without a second self-consistent field. In a metal most of this error comes from the band
free energy, the sum over the occupied bands with their smearing. `mesh_error` computes
this term at the potential of the finished calculation, once on its own mesh and once on a
mesh that is `fold` times denser along each reciprocal lattice vector. It solves only the
wave vectors that the symmetry leaves, and takes about as long as a few steps of the
self-consistent field on the denser mesh.

It works with every functional except HSE06, with every kind of pseudopotential, with
spin, spin-orbit coupling, DFT+U and the dipole correction. It does not work with a fixed
total moment, constrained moments or an excitation.

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell

aluminium = primitive_cell(build_crystal("fcc", 4.05, elements="Al"))
dft = DFT(544.0, kpoints=(8, 8, 8), smearing="gaussian", sigma=0.2)
structure = electronic_structure(aluminium, dft)
error = structure.mesh_error()  # the mesh of 16 × 16 × 16 against that of 8
error.correction  # -0.009524 eV/atom
```

| Attribute | Type | Meaning |
|---|---|---|
| `correction` | float64 | what to add to the energy of the calculation to get the energy on the mesh `denser`, in eV per atom |
| `mesh` | (3,) int32 | the number of k-points of the calculation along each reciprocal lattice vector |
| `denser` | (3,) int32 | the same for the denser mesh |

!!! warning "The potential stays fixed"
    On the denser mesh the density would change as well. What this adds to the energy is of second
    order in the change of the density, and the correction does not include it. In aluminium it is
    0.02 meV/atom at most. In a magnet on a coarse mesh it can be as large as the correction
    itself. This is the case for iron with ultrasoft pseudopotentials at 544 eV, compared here with
    two self-consistent calculations:

    | meshes | `mesh_error` | two calculations |
    |---|---|---|
    | 4 to 8 | 57.9 meV/atom | 40.3 meV/atom |
    | 8 to 16 | −42.8 meV/atom | −43.8 meV/atom |

    If this matters to you, run the calculation on the denser mesh. That is the real
    check, and it costs two to five times as much as `mesh_error`.

The attributes `uncertainty`, `corrections` and `ranks` are deprecated and will be removed
in 2.6. They described a model of the bands that `mesh_error` used before 2.4.

### Definition

The correction of `mesh_error` is $F(m D) - F(D)$, the difference of the band free energy

$$
F(X) = \frac{2}{S} \sum_{s,\,\mathbf k \in X} w_{\mathbf k} \sum_n f_{n s}(\mathbf k)\,
\varepsilon_{n s}(\mathbf k) - TS
$$

per atom, where $D$ is the mesh of the calculation and $mD$ the denser one. The bands
$\varepsilon$ are computed at the potential of the calculation, each wave vector with its
own plane waves, and each mesh is filled to its own Fermi level. $S$ is 1 without spin and
2 with it, and a band of spinors holds one electron. To first order in the change of the
density, the total energy changes by as much as $F$ does. With a functional of the
[temperature of the electrons](functionals.md#free-energies-for-hot-electrons) this is
still true, because both meshes have the same temperature. From an electron temperature of
3 eV on, $F$ includes the free gas of the [electrons above the
bands](hot-electrons.md#electrons-above-the-bands), as the energy of the calculation does.
