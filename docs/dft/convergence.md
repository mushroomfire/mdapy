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
fields, at cutoffs of the plane waves and the density lower by $e^{-0.05}$ and
$e^{-0.1}$ from its density on the same grids, takes the derivative of the three
energies and adds $-\frac{2}{3}\,\partial E/\partial \ln E_\text{cut}$ to the
diagonal of the virial. It depends little on the structure: for a set of labels,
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
the correction and 2.15 GPa with it. Forces need no correction: the plane
waves do not move with the atoms.

## The error of the mesh

The energy of a self-consistent field depends on its mesh of
wave vectors, in a metal by the band free energy above all. `mesh_error` estimates how much
it changes on a mesh `fold` times denser along each reciprocal lattice vector, at the
potential of the field: a reduced Hamiltonian, made of the bands of a coarse mesh,
gives the bands at any wave vector at a small part of their cost, and its band free energy
on the two meshes differs as the energy does.

It takes norm-conserving or ultrasoft pseudopotentials and PAW datasets, with or without
collinear spin, not spinors, r2SCAN, HSE06 or the dipole correction.

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell

aluminium = primitive_cell(build_crystal("fcc", 4.05, elements="Al"))
dft = DFT(544.0, kpoints=(8, 8, 8), smearing="gaussian", sigma=0.2)
structure = electronic_structure(aluminium, dft)
error = structure.mesh_error()  # the mesh of 16 × 16 × 16 against that of 8
error.correction  # -0.009535 eV/atom
error.uncertainty  # 0.000024 eV/atom
```

| Attribute | Type | Meaning |
|---|---|---|
| `correction` | float64 | the energy in eV per atom to add to that of the field for the mesh `denser` |
| `uncertainty` | float64 | the change of the correction between the two ranks, eV per atom |
| `corrections` | (2,) float64 | the correction at each of `ranks`, eV per atom |
| `ranks` | (2,) int32 | the functions of the reduced Hamiltonian |
| `mesh` | (3,) int32 | the wave vectors of the mesh of the field along each reciprocal lattice vector |
| `denser` | (3,) int32 | those of the denser mesh |

The reduced Hamiltonian takes the bands of a closed mesh of about 0.3 1/Å between
neighbours, both faces of the zone included, on one set of plane waves for every wave
vector (those within the sphere of the cutoff of every wave vector of the meshes), and their
leading singular vectors as its functions: up to the rank where the singular values fall
below 3 × 10⁻⁴ of the first, twenty a band at least and 1024 at most, and three quarters of
it. The uncertainty is the change of the
correction between the two; it does not hold the part of the error of the cutoff that the
larger set of plane waves adds, which is a fraction of a percent of it: keep the cutoff
near its converged value (at 300 eV, below the cutoff of its pseudopotential, aluminium's
correction above moves by 0.5 meV/atom). The model runs on the GPU of the calculator.

### Definition

The correction of `mesh_error` is $F(m D) - F(D)$, the difference of the band free energy

$$
F(X) = \frac{2}{S} \sum_{s,\,\mathbf k \in X} w_{\mathbf k} \sum_n f_{n s}(\mathbf k)\,
\varepsilon_{n s}(\mathbf k) - TS
$$

of one Fermi level on the denser mesh $mD$ and on the mesh $D$ of the field, per atom, of the
energies of the reduced Hamiltonian $H_B(\mathbf k) = B^\dagger H(\mathbf k) B$
([Shirley (1996)](../reference/references.md#shirley1996),
[Prendergast and Louie (2009)](../reference/references.md#prendergast2009)): on one set
of plane waves for every wave vector its matrices are
$A_0 + \mathbf k \cdot \mathbf A_1 + \tfrac12 |\mathbf k|^2 + P(\mathbf k)^\dagger D\,
P(\mathbf k)$, with $A_0 = B^\dagger(\tfrac12|\mathbf G|^2 + V)B$,
$\mathbf A_1 = B^\dagger \mathbf G B$ and $P(\mathbf k)$ the projections of the functions
$B$ on the projectors at $\mathbf k$. The error of the model largely cancels in the
difference.
