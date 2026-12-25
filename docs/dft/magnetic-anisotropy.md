# Magnetic anisotropy

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · its comparison with the force theorem of Quantum ESPRESSO (`lforcet`) is [below](#how-the-results-compare-with-quantum-espresso)</p>

`ElectronicStructure.magnetic_anisotropy(directions)` gives the energy of magnetic
anisotropy by the force theorem: how the energy of a magnet changes as its
magnetization turns from one direction of the crystal to another, through spin-orbit
coupling. The [electronic structure](electronic-structure.md) runs the self-consistent
field once, with collinear spins and without spin-orbit coupling; for each direction
its magnetization is turned along it at every point, spin-orbit coupling is added, and
the bands of one pass in that potential give the band energy. Differences of the band
energies are the anisotropy, at the cost of one pass of the bands for each direction
instead of a self-consistent field with spin-orbit coupling for each.

<!-- skip-test -->
```python
import numpy as np

import mdapy
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.visualization import plot

# L1_0 FePt in its tetragonal cell of two atoms
a, c = 3.85 / np.sqrt(2.0), 3.71  # Å
fept = mdapy.System(np.array([[0.0, 0.0, 0.0], [a / 2, a / 2, c / 2]]),
                    mdapy.Box(np.diag([a, a, c])), elements=["Fe", "Pt"])  # fmt: skip
dft = DFT(1200.0, kpoints=(12, 12, 9), smearing="marzari-vanderbilt", sigma=0.1,
          magmoms={"Fe": 3.0, "Pt": 0.4}, pseudopotentials="pd-fr")  # fmt: skip
structure = electronic_structure(fept, dft)  # collinear spins, no spin-orbit coupling

theta = np.radians(np.arange(0.0, 91.0, 10.0))  # from c towards a
directions = np.column_stack([np.sin(theta), np.zeros_like(theta), np.cos(theta)])
mae = structure.magnetic_anisotropy(directions, mesh=(20, 20, 15))
anisotropy = mae.energies[-1]  # eV per cell, along a less along c

with plot.style():
    fig, ax = plot.figure("single")
    fine = np.radians(np.linspace(0.0, 90.0, 181))
    ax.plot(np.degrees(fine), 1e3 * anisotropy * np.sin(fine) ** 2, color="0.65")
    ax.plot(np.degrees(theta), 1e3 * mae.energies, "o")
    ax.set_xlabel("angle from c (degrees)")
    ax.set_ylabel("energy (meV per cell)")
    plot.save(fig, "images/magnetic-anisotropy-fept", formats=("png",))
```

![Magnetic anisotropy of FePt](images/magnetic-anisotropy-fept.png)

*The band free energy of L1<sub>0</sub> FePt with PBE as its magnetization turns from c
towards a, relative to that along c, on a mesh of 20 × 20 × 15 wave vectors, and the
curve K sin²θ through the last point, gray. c is the easy axis.*

| Name | Type | Default | Meaning |
|---|---|---|---|
| `directions` | (D, 3) float64 or (3,) float64 | | directions of the magnetization, Cartesian, of any length but zero; the energies are relative to the first |
| `mesh` | int32 or (3,) int32 | that of the self-consistent field | wave vectors along each reciprocal lattice vector, of a mesh through Γ |

The self-consistent field is that of the electronic structure, of a calculator with
`magmoms` of numbers, collinear spins, and fully relativistic pseudopotentials, such as
PseudoDojo's FR sets, without `spin_orbit`: the field takes their scalar-relativistic
average, as Quantum ESPRESSO does with such files and `lspinorb = .false.`, and each
direction their projectors of l and j, as with `spin_orbit=True`. Its density then stays
fixed. For each direction the charge of the field stays at every point and its
magnetization, up less down, turns along the direction, as Quantum ESPRESSO's `lforcet`;
the moments of the atoms turn with it, and the wave vectors are those of the mesh that
the magnetic group of that direction does not relate. Every band of the pass is
converged to a residual norm of 1e-6 hartree; the spinors are twice the `bands` of the
calculator, or by default as many as spinors of its electrons take. The smearing is that
of the calculator.

The anisotropy depends on the moment, and the iron of PseudoDojo has
[too large a moment](functionals.md#iron-with-moments).

Anisotropies are micro- to millielectronvolts per atom, differences of band energies of
tens to hundreds of electronvolts: they need dense meshes, denser than the field, and the
mesh, the smearing and its width are best checked for convergence together.

## Results

`magnetic_anisotropy` returns a `MagneticAnisotropy`, whose arrays are read-only:

| Name | Type | Unit | Meaning |
|---|---|---|---|
| `directions` | (D, 3) float64 | | the directions, unit vectors |
| `energies` | (D,) float64 | eV per cell | the band free energy along each direction less that along the first |
| `band_energies` | (D,) float64 | eV per cell | the sum of the occupations times the energies of the bands along each direction, Quantum ESPRESSO's `eband` |
| `fermi` | (D,) float64 | eV | the Fermi level along each direction |
| `kpoints` | (D,) int32 | | the wave vectors solved along each direction |
| `mesh` | (3,) int32 | | wave vectors along each reciprocal lattice vector |

The opposite of a direction gives the same energy, by time reversal, and so do the
directions that an operation of the crystal takes into each other, [100] and [010] of a
tetragonal crystal.

## Errors

`magnetic_anisotropy` raises `InvalidParameter` for directions that are not (D, 3) or
(3,), not finite or of zero length, and a mesh that is not one or three positive
integers; for a field without collinear spins (without spin, with noncollinear spins or
spin-orbit coupling), without fully relativistic pseudopotentials, and for ultrasoft
and PAW pseudopotentials, which Quantum ESPRESSO's force theorem does not take either
(compare self-consistent fields with `spin_orbit=True` and the magnetization along each
direction instead), DFT+U, HSE06 and r2SCAN. It raises `CalculationFailed` when a band
does not converge.

## Definition

The force theorem ([Weinert et al. (1985)](../reference/references.md#weinert1985),
[Daalderop et al. (1990)](../reference/references.md#daalderop1990)) takes the
difference of the total energies of two directions $\hat{\mathbf u}$ of the
magnetization, to first order in the change of the density, as that of the band
energies in the potential of one density:

$$
E(\hat{\mathbf u}) - E(\hat{\mathbf u}_0) = \sum_{n\mathbf k} w_{\mathbf k}
f_{n\mathbf k}(\hat{\mathbf u})\, \varepsilon_{n\mathbf k}(\hat{\mathbf u})
- TS(\hat{\mathbf u}) - \bigl[\hat{\mathbf u}_0\bigr],
$$

where $\varepsilon_{n\mathbf k}(\hat{\mathbf u})$ are the energies of the spinors of the
Hamiltonian with spin-orbit coupling in the potential of the charge $n(\mathbf r)$ and the
magnetization $m(\mathbf r)\,\hat{\mathbf u}$ of the collinear field, $m = n_\uparrow -
n_\downarrow$, $w_{\mathbf k}$ the weights of the wave vectors, $f_{n\mathbf k}$ the
occupations of the smearing with the Fermi level of that direction, which holds the
electrons of the cell, and $-TS$ the term of the smearing, which is zero without one. The
terms of the energy that depend on the density alone cancel in the difference.

For a uniaxial crystal $E(\theta) - E(0) = K_1 \sin^2\theta + K_2 \sin^4\theta$ to fourth
order, $\theta$ the angle from the axis; $K_1 > 0$ makes the axis easy.

## How the results compare with Quantum ESPRESSO

Quantum ESPRESSO 7.6 runs in the tests each time on the same input: a tetragonal lattice
of iron, one atom in a cell of 2.83 × 2.83 × 3.113 Å, PseudoDojo's fully relativistic
file of iron, LDA (`input_dft = 'sla+pw'`), a cutoff of 20 hartree, a 4 × 4 × 4 mesh,
Gaussian smearing of 0.01 hartree and the same FFT grid. `pw.x` computes the collinear
field with `nspin = 2` from the same file, averaged, and then each direction with
`noncolin`, `lspinorb`, `lforcet`, `angle1` and `angle2` and every band converged
(`diago_full_acc`), each from a fresh copy of the folder of the collinear field
(`lforcet` writes the turned density back into it).

- **Collinear field.** The energies agree to 2e-8 hartree and the Fermi levels to
  3e-8 hartree.
- **Directions.** [001], [100], [110] and [101], 18 to 30 wave vectors each, as many as
  `pw.x` solves: the band energies agree to 1.1e-7 hartree and the Fermi levels to
  1.2e-8 hartree, the differences that two fields so close leave; the differences of the
  band energies between the directions, up to 1e-5 hartree, agree to 2e-11 hartree, and
  those of the Fermi levels to 4e-12 hartree.
