# Cutoffs, k-points and their errors

<p class="runs-on" markdown>**Runs on** an NVIDIA GPU, or an AMD GPU with ROCm · [How it was checked](verification.md)</p>

A result of the [DFT](dft.md) depends on the cutoff of the plane waves `encut`, the mesh of k-points (`kspacing` or `kpoints`) and, in a metal, the smearing `sigma`. Each is raised, or for the smearing lowered, until the quantity wanted stops changing: differences of energy and forces converge long before total energies, and a stress or a magnetic anisotropy needs more than an energy. Two of the errors left MDAPY estimates itself: the Pulay stress of a finite cutoff and the error of the mesh.

## Converging the cutoff and the mesh

Raise one at a time, the other held at a high value, and compare each result with that
of the highest: the energy per atom, the largest difference of a force and the pressure.
Silicon with one atom off its site, so that the forces are not zero:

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

*Silicon of eight atoms, PseudoDojo's norm-conserving file, on an NVIDIA RTX A2000. The
energy needs the most: within 1 meV per atom from 450 eV and a spacing of 0.25 1/Å,
where the largest difference of a force is within 1 meV/Å from 350 eV and 0.25 1/Å,
and the pressure within 0.1 GPa from 350 eV and 0.3 1/Å.*

A training set takes the cutoff and the mesh at which its energies are within about
1 meV per atom and its forces within some 10 meV/Å; elastic constants and relaxed cells
need the pressure within some 0.1 GPa, which takes a higher cutoff, or the Pulay
stress below. A metal needs a denser mesh than silicon, the denser the smaller its
smearing `sigma`.

### Elastic constants of a metal

Elastic constants ask for the densest mesh of all, because a strain moves the bands
across the Fermi level. Those of fcc aluminium in GPa, PBE at 400 eV:

| `smearing`, `sigma` (eV) | `kspacing` (1/Å) | Mesh of the cubic cell | C11 | C12 | C44 |
|---|---|---|---|---|---|
| the defaults: Gaussian, 0.1 | 0.25 | 7 × 7 × 7 | 51 | 89 | 19 |
| Marzari-Vanderbilt, 0.25 | 0.3 | 6 × 6 × 6 | 145 | 45 | −6 |
| Marzari-Vanderbilt, 0.25 | 0.1 | 16 × 16 × 16 | 140 | 49 | 29 |
| Marzari-Vanderbilt, 0.25 | 0.065 | 24 × 24 × 24 | 120 | 58 | 33 |
| Marzari-Vanderbilt, 0.5 | 0.065 | 24 × 24 × 24 | 117 | 60 | 36 |

**The defaults give an aluminium that is not stable**, C11 below C12, and the second row one
with a negative C44. Neither is an error of the method: Quantum ESPRESSO gives the same
constants on the same meshes. Converge `kspacing` on the elastic constants of a metal, not on
its energy.

`kspacing` rounds the number of points up for each cell, so a cell a little longer or
shorter may take another mesh. The [elastic constants](../properties/elastic-constants.md)
and the [quasi-harmonic](../properties/quasi-harmonic.md) properties hold the mesh over their
small strains; for a fit of your own through a few volumes, give `kpoints`.

## Forces and the grid of the density

The energy depends a little on where the atoms sit between the points of the grid of the
density, and the forces hold that error too. It is largest for light atoms with hard
pseudopotentials at a low `encut`, and for charged molecules and ions, whose outer
electrons spread into the vacuum. The mean force on the atoms, zero in an exact field,
shows it: MDAPY takes it off the forces and keeps it in `last["net_force"]` (eV/Å). The
error left in single forces can be somewhat larger than it, so a net force that is not
small against the forces wanted calls for a higher `encut` or a denser grid, `ecutrho`
above its default of four times `encut`. A symmetry that turns the atoms into each other, such
as the inversion of a dimer, removes the net force before it is taken off: `net_force` is
then zero and does not show the error, and `symmetry=False` does.

With norm-conserving files whose partial core charge is compact, as that of oxygen, the
density at four times a low `encut` also cuts that core: it rings about zero where there is
nothing but vacuum. The largest value it keeps 3 to 8 bohr from the nucleus, of PseudoDojo's
files:

| File | `encut` (eV) | `ecutrho` 4 `encut` | 8 `encut` | 12 `encut` |
|---|---|---|---|---|
| O | 544 | 5e-3 e/Å³ | 9e-6 | 6e-9 |
| O | 1088 | 9e-6 | | |
| C | 544 | 2e-7 | | |
| Fe | 1088 | 4e-8 | | |

With a gradient correction four times `encut` is then too coarse for a cell with vacuum.
Triplet O₂ in a box of 5.5 × 5.7 × 6.5 Å, PBE at 544 eV, the energy against that at 16
times `encut` and the force along the bond, which is −0.7150 eV/Å there:

| `ecutrho` | Energy (meV) | Force (eV/Å) | Change with the place on the grid |
|---|---|---|---|
| 4 `encut` | −175 | −0.648 | 3 meV, 0.03 eV/Å |
| 6 `encut` | −0.09 | −0.713 | 0.01 meV, 4e-4 eV/Å |
| 8 `encut` | −0.15 | −0.721 | 0.02 meV, 2e-4 eV/Å |
| 12 `encut` | −0.02 | −0.715 | 4e-3 meV, 2e-5 eV/Å |

Take `ecutrho` of eight times `encut` for molecules and surfaces with such atoms at a low
`encut`, and for [their phonons](dfpt.md#molecules-and-surfaces). For a molecule with charge:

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

For O₂⁻ in a cell of 5.8 × 4.8 × 5.0 Å the net force along the molecule falls from 24
meV/Å with four times `encut` (680 eV) to 0.4 meV/Å with eight times. Forces against the
slope of the energy were off by up to 40 meV/Å on the first grid, with PBE and HSE06
alike, and by less than 0.5 meV/Å on the second or with an `encut` of 1225 eV, a usual
one for oxygen.

## The Pulay stress

A strained cell keeps the plane waves of its sphere in the derivative that gives the
virial. At a fixed cutoff a cell under a strain ε holds instead the plane waves of a
cutoff strained alike: an expansion lets more in, and the energy falls with them. The
pressure of energies at a fixed cutoff, −dE/dV over volumes computed alike, is
therefore that of the virial less

$$
\frac{2}{3V}\frac{\partial E}{\partial \ln E_\text{cut}},
$$

the Pulay stress of the incomplete basis
([Francis and Payne (1990)](../reference/references.md#francis1990)), with $V$ the volume
and $E_\text{cut}$ `encut`; it vanishes as the cutoff converges, and the energy falls
with the cutoff, so a virial without it is too low, and cells relaxed with it too
small. With `basis_correction=True` each computation with the virial runs two more
fields from its density, at cutoffs of the plane waves and the density higher and lower
by a factor of $e^{0.025}$, both on the grids that the higher one needs, takes the
derivative from the difference of their energies and adds
$-\frac{2}{3}\,\partial E/\partial \ln E_\text{cut}$ to the diagonal of the virial.
They take fewer steps than the first, and the computation two and a half to three
times as long. The derivative depends little on the structure: for a set of labels,
estimate it once and give it as a number, in eV per atom, which costs nothing more:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell: a System of the crystal, periodic along a, b and c

dft = DFT(250.0, basis_correction=True)
dft.compute(cell, ("energy", "forces", "virial"))
derivative = dft.last["basis_derivative"]  # eV per atom
labels = DFT(250.0, basis_correction=derivative)  # the same correction, no more fields
```

`last["basis_correction"]` holds the (3, 3) virial added, in eV. Silicon at 250 eV,
well below the cutoff its PseudoDojo pseudopotential wants, has a Pulay stress of
0.7 GPa: the pressure of its energies at that cutoff over nine volumes, which equal
those of Quantum ESPRESSO to 1e-6 eV, is 2.07 GPa; the virial gives 1.34 GPa without
the correction and 2.03 GPa with it. In silicon, aluminium, copper, diamond
and iron the pressure so corrected is within some 0.1 GPa of that of the energies, in
tungsten at 600 eV, with a Pulay stress of 16 GPa, within 0.3 GPa; it is less certain in
a small cell with few k-points, where single plane waves that come and go
show in the energy. These hold for a converged field, `tolerance=1e-8`: at the default 1e-6
the virial itself was off by up to 0.2 GPa in nonmagnetic iron. Forces need no correction: the plane
waves do not move with the atoms.

## The error of the mesh

The energy of a self-consistent field depends on its mesh of
wave vectors, in a metal by the band free energy above all. `mesh_error` computes how much
that changes on a mesh `fold` times denser along each reciprocal lattice vector, at the
potential of the field: one pass of the bands on each of the two meshes, over the wave
vectors that the symmetry of the crystal leaves. It takes the time of a few steps of the
field on the denser mesh.

It takes every functional but HSE06, every kind of pseudopotential, spin, spin-orbit
coupling, DFT+U and the dipole correction, not a fixed total moment, constrained moments or an excitation.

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
| `correction` | float64 | the energy in eV per atom to add to that of the field for the mesh `denser` |
| `mesh` | (3,) int32 | the wave vectors of the mesh of the field along each reciprocal lattice vector |
| `denser` | (3,) int32 | those of the denser mesh |

!!! warning "The potential is held"
    The density of the field on the denser mesh is another one, and what that adds to the
    energy, of second order in the change of the density, is not in the correction. In
    aluminium it is 0.02 meV/atom at most. In a magnet on a coarse mesh it can be as large as
    the correction itself: for iron with ultrasoft pseudopotentials at 544 eV

    | meshes | correction | two fields |
    |---|---|---|
    | 4 to 8 | 57.9 meV/atom | 40.3 meV/atom |
    | 8 to 16 | −42.8 meV/atom | −43.8 meV/atom |

    Where it matters, run the field on the denser mesh: it is the check, at two to five
    times the cost of `mesh_error`.

`uncertainty`, `corrections` and `ranks`, which described the model of the bands that
`mesh_error` used before 2.4, are deprecated and go in 2.6.

### Definition

The correction of `mesh_error` is $F(m D) - F(D)$, the difference of the band free energy

$$
F(X) = \frac{2}{S} \sum_{s,\,\mathbf k \in X} w_{\mathbf k} \sum_n f_{n s}(\mathbf k)\,
\varepsilon_{n s}(\mathbf k) - TS
$$

on the denser mesh $mD$ and on the mesh $D$ of the field, per atom, each filled to a Fermi
level of its own, with the bands $\varepsilon$ at the potential of the field, each wave
vector on its own plane waves. $S$ is 1 without spin and 2 with it; a band of spinors holds
one electron. At a held potential the change of the total energy is that of $F$, to first
order in the change of the density. With a functional of the
[temperature of the electrons](functionals.md#free-energies-for-hot-electrons) the same holds, as both meshes
are at one temperature. From 3 eV on $F$ includes the free gas of the
[electrons above the bands](hot-electrons.md#electrons-above-the-bands), as the energy of the field does.
