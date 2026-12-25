# Magnetic anisotropy

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · its comparison with the force theorem of Quantum ESPRESSO (`lforcet`) is [below](#how-the-results-compare-with-quantum-espresso)</p>

The energy of a magnet depends on the direction of its magnetization in the crystal. This
magnetic anisotropy comes from spin-orbit coupling and determines the easy axis.
`magnetic_anisotropy` computes the energy for the directions you choose. It is a method of
the `ElectronicStructure` that
[`electronic_structure(system, dft)`](electronic-structure.md) returns.

The method uses the force theorem, so you do not need a self-consistent calculation with
spin-orbit coupling for each direction:

1. `electronic_structure` runs one self-consistent calculation with collinear spins and
   without spin-orbit coupling.
2. For each direction, MDAPY turns the magnetization along it at every point, adds
   spin-orbit coupling, and solves the bands once in this potential.
3. The differences between the energies of these bands are the anisotropy.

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

*The band free energy of L1<sub>0</sub> FePt with PBE while its magnetization turns from c
towards a, relative to the energy along c. The mesh has 20 × 20 × 15 wave vectors. The
gray curve is K sin²θ through the last point. The energy is lowest along c, so c is the
easy axis.*

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `directions` | (D, 3) float64 or (3,) float64 | | the directions of the magnetization in Cartesian coordinates, of any length except zero. The energies are relative to the first direction |
| `mesh` | int32 or (3,) int32 | as in the self-consistent calculation | the number of wave vectors along each reciprocal lattice vector, for a mesh through Γ |

**The calculator** needs `magmoms` given as numbers, which means collinear spins, and
fully relativistic pseudopotentials, such as the FR sets of PseudoDojo. Do not set
`spin_orbit`. The self-consistent calculation then uses the scalar-relativistic average of
these pseudopotentials, as Quantum ESPRESSO does with such files and `lspinorb = .false.`.
The bands of each direction use their projectors of l and j, as with `spin_orbit=True`.

**Convergence.** Anisotropies are micro- to millielectronvolts per atom, but they are
differences of band energies of tens to hundreds of electronvolts. They need dense meshes,
denser than the self-consistent calculation. Check the convergence of the mesh, the
smearing and its width together.

**The moment.** The anisotropy depends on the size of the moment, and the iron
pseudopotential of PseudoDojo has [too large a moment](functionals.md#iron-with-moments).

## Results

`magnetic_anisotropy` returns a `MagneticAnisotropy`, whose arrays are read-only:

| Name | Type | Unit | Meaning |
|---|---|---|---|
| `directions` | (D, 3) float64 | | the directions as unit vectors |
| `energies` | (D,) float64 | eV per cell | the band free energy along each direction minus that along the first |
| `band_energies` | (D,) float64 | eV per cell | for each direction, the sum of the band energies multiplied by their occupations, Quantum ESPRESSO's `eband` |
| `fermi` | (D,) float64 | eV | the Fermi level for each direction |
| `kpoints` | (D,) int32 | | the number of wave vectors solved for each direction |
| `mesh` | (3,) int32 | | the number of wave vectors along each reciprocal lattice vector |

Opposite directions have the same energy, because of time reversal. Directions that a
symmetry operation of the crystal maps onto each other also have the same energy, for
example [100] and [010] in a tetragonal crystal.

## How the bands are computed

The density of the self-consistent calculation stays fixed. At every point, the charge
remains the same, and the magnetization, spin up minus spin down, turns along the
direction, as with `lforcet` in Quantum ESPRESSO. The moments of the atoms turn with it.

MDAPY solves only those wave vectors of the mesh that the magnetic group of the direction
does not relate to each other. Every band is converged to a residual norm of 1e-6 hartree.
The number of spinor bands is twice the `bands` of the calculator, or by default as many
as the electrons need as spinors. The smearing is that of the calculator.

## Errors

`magnetic_anisotropy` raises `InvalidParameter` when:

- `directions` does not have the shape (D, 3) or (3,), or a direction is not finite or has
  zero length;
- `mesh` is not one or three positive integers;
- the self-consistent calculation has no collinear spins, that is, it has no spin,
  noncollinear spins or spin-orbit coupling;
- no pseudopotential is fully relativistic;
- the calculator uses DFT+U, HSE06, r2SCAN, `total_magnetization` or `constrain_moments`;
- a pseudopotential is ultrasoft or PAW. The force theorem of Quantum ESPRESSO does not
  support these either. Instead, compare self-consistent calculations with
  `spin_orbit=True` and the magnetization along each direction.

It raises `CalculationFailed` when a band does not converge.

## Definition

According to the force theorem ([Weinert et al.
1985](../reference/references.md#weinert1985), [Daalderop et al.
1990](../reference/references.md#daalderop1990)), the difference of the total energies for
two directions $\hat{\mathbf u}$ of the magnetization equals, to first order in the change
of the density, the difference of the band energies in the potential of one fixed density:

$$
E(\hat{\mathbf u}) - E(\hat{\mathbf u}_0) = \sum_{n\mathbf k} w_{\mathbf k}
f_{n\mathbf k}(\hat{\mathbf u})\, \varepsilon_{n\mathbf k}(\hat{\mathbf u})
- TS(\hat{\mathbf u}) - \bigl[\hat{\mathbf u}_0\bigr],
$$

Here $\varepsilon_{n\mathbf k}(\hat{\mathbf u})$ are the energies of the spinors. Their
Hamiltonian contains spin-orbit coupling and the potential of the charge $n(\mathbf r)$
and the magnetization $m(\mathbf r)\,\hat{\mathbf u}$, where
$m = n_\uparrow - n_\downarrow$ comes from the collinear calculation. $w_{\mathbf k}$ are
the weights of the wave vectors. $f_{n\mathbf k}$ are the occupations of the smearing,
with a Fermi level for each direction that keeps the number of electrons of the cell.
$-TS$ is the term of the smearing, which is zero without smearing. The terms of the energy
that depend only on the density cancel in the difference.

For a uniaxial crystal, $E(\theta) - E(0) = K_1 \sin^2\theta + K_2 \sin^4\theta$ to fourth
order, where $\theta$ is the angle from the axis. If $K_1 > 0$, the axis is easy.

## How the results compare with Quantum ESPRESSO

The tests run Quantum ESPRESSO 7.6 each time on the same input. It is a tetragonal lattice
of iron with one atom in a cell of 2.83 × 2.83 × 3.113 Å. Both programs use the fully
relativistic iron file of PseudoDojo, LDA (`input_dft = 'sla+pw'`), a cutoff of 20
hartree, a 4 × 4 × 4 mesh, Gaussian smearing of 0.01 hartree and the same FFT grid.

`pw.x` first computes the collinear density with `nspin = 2` from the same file, averaged.
Then it computes each direction with `noncolin`, `lspinorb`, `lforcet`, `angle1` and
`angle2`, with every band converged (`diago_full_acc`). Each direction starts from a fresh
copy of the folder of the collinear calculation, because `lforcet` writes the turned
density back into it.

- **Collinear calculation.** The energies agree to 2e-8 hartree and the Fermi levels to
  3e-8 hartree.
- **Directions.** The tests compare [001], [100], [110] and [101], with 18 to 30 wave
  vectors each, as many as `pw.x` solves. The band energies agree to 1.1e-7 hartree and
  the Fermi levels to 1.2e-8 hartree. These deviations come from the small difference
  between the two collinear densities.
- **Differences between directions.** The band energies differ between the directions by
  up to 1e-5 hartree, and these differences agree to 2e-11 hartree. Those of the Fermi
  levels agree to 4e-12 hartree.
