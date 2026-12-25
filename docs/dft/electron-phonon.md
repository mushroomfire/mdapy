# Electron-phonon coupling

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#electron-phonon-coupling)</p>

The electrons of a metal scatter off its phonons, and so hot electrons heat the atoms.
`electron_phonon` computes how strongly, from first principles: the matrix elements of
the potential that each phonon makes, found by [perturbation theory](dfpt.md), between
the states of the electrons. It gives the coupling G of the
[two-temperature model](../simulation/two-temperature.md) with the temperature of the
electrons, without a measured parameter, and the coupling constant λ and the Eliashberg
spectral function α²F of the theory of superconductors. It is a method of an
`ElectronicStructure`, the result of
[`electronic_structure(system, dft)`](electronic-structure.md):

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell
from mdapy.simulation.controls import TwoTemperature
from mdapy.visualization import plot

aluminium = primitive_cell(build_crystal("fcc", 4.05, elements="Al"))
dft = DFT(500.0, kpoints=(16, 16, 16), sigma=0.27, tolerance=1e-10)
structure = electronic_structure(aluminium, dft)
coupled = structure.electron_phonon(4)  # the phonons of 4 × 4 × 4 cells

coupled.coupling([1000.0, 5000.0, 20000.0])  # W/(m³ K): 5.5e17, 5.5e17, 5.8e17
coupled.coupling_constant  # λ: 0.42
coupled.coupling_moment  # meV²: 344

# the table of the two-temperature model
temperatures = np.linspace(300.0, 20000.0, 60)
electrons = TwoTemperature(
    (1, 1, 40), 96.0 * temperatures.mean(), 237.0, coupled.table(temperatures)
)

frequencies = np.linspace(0.0, 11.0, 300)
with plot.style():
    fig, (left, right) = plot.figure("double", 60, ncols=2)
    left.plot(frequencies, coupled.spectral_function(frequencies, sigma=0.4))
    left.set_xlabel("frequency (THz)")
    left.set_ylabel(r"$\alpha^2F$")
    right.plot(temperatures / 1e3, coupled.coupling(temperatures) / 1e17)
    right.set_ylim(0.0, 8.0)
    right.set_xlabel("electron temperature ($10^3$ K)")
    right.set_ylabel("coupling ($10^{17}$ W m$^{-3}$ K$^{-1}$)")
    plot.save(fig, "images/electron-phonon-aluminium", formats=("png",))
```

![The spectral function and the coupling of aluminium](images/electron-phonon-aluminium.png)

*The Eliashberg spectral function of aluminium with PBE and the coupling of its
electrons to the atoms with the temperature of the electrons.*

## Parameters

```text
structure.electron_phonon(supercell, *, mesh=None, temperature=20000.0,
                          sigma=None, symmetry=None)
```

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `supercell` | int32 or (3,) int32 | | | the wave vectors of the phonons, those of a supercell of so many cells, as of [`phonons`](dfpt.md) |
| `mesh` | int32 or (3,) int32 | `None` | | the wave vectors of the electrons along each reciprocal lattice vector of the sums over pairs of states; the density of states takes twice as many. `None` for the fewest at most 0.2 1/Å apart |
| `temperature` | float64 | `20000.0` | K | the highest temperature of the electrons that `coupling` will be asked for: the bands reach the energies it needs |
| `sigma` | float64 | `None` | eV | the width of the Gaussian that stands for each of the two delta functions of the energies; `None` for widths that follow the bands |
| `symmetry` | bool | `None` | | use the symmetry of the crystal, as in `phonons`; `None` means `True` |

The field that the phonons respond in, its k-points, cutoff and smearing, are those of
the calculator, its density converged to 1e-12 eV first, as for [`phonons`](dfpt.md).

## Results

The result, `ElectronPhononCoupling`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `phonons` | [`Phonons`](../properties/phonons.md#results) | | the phonons of the same response |
| `wave_vectors` | (Q, 3) float64 | reciprocal lattice vectors | those of the supercell, all of them |
| `frequencies` | (Q, 3N) float64 | THz | of the phonons of each wave vector, ascending |
| `mode_couplings` | (Q, 3N) float64 | | λ of each phonon; 0 for the translations at Γ and for a mode that is not stable |
| `coupling_constant` | float64 | | λ, the sum over the phonons of a wave vector averaged over the wave vectors |
| `coupling_moment` | float64 | meV² | λ⟨ω²⟩ times ħ², as [`hot_electrons`](hot-electrons.md#the-coupling) takes it |
| `fermi_density` | float64 | 1/eV | the density of states at the Fermi level, per cell and both spins |
| `energies`, `strengths` | (F,) float64 | eV | the strength of the coupling H at each energy from the Fermi level ([below](#definition)) |
| `dos_energies`, `dos` | (D,) float64 | eV, 1/eV | the density of states, per cell and both spins |
| `volume` | float64 | Å³ | of the cell |
| `mesh` | (3,) int32 | | the wave vectors of the electrons |

`coupling(temperatures)` gives G in W/(m³ K) at temperatures of the electrons in K,
`table(temperatures)` the pair of temperatures and values that
[`TwoTemperature`](../simulation/two-temperature.md) takes, and
`spectral_function(frequencies, sigma=0.2)` α²F at frequencies in THz, each phonon a
Gaussian of the standard deviation `sigma` in THz.

## Convergence

G and λ⟨ω²⟩ do not depend on the frequencies of the phonons and converge fast; λ, which
weighs the slow phonons, needs more wave vectors. Two meshes are to be converged, that of
the phonons, `supercell`, and that of the electrons, `mesh`. With PBE, the density of
aluminium on 16<sup>3</sup> k-points (18<sup>3</sup> for 6<sup>3</sup> phonons), those of copper and gold on
12<sup>3</sup> (16<sup>3</sup> for 8<sup>3</sup>), G in 10<sup>17</sup> W/(m³ K):

| Metal | `supercell` | `mesh` | G, 300 K | G, 10 000 K | λ |
|---|---|---|---|---|---|
| aluminium | 4 | 12 | 5.29 | 5.61 | 0.42 |
| | 4 | 16 | 5.42 | 5.62 | 0.41 |
| | 4 | 24 | 5.46 | 5.68 | 0.40 |
| | 6 | 12 | 5.45 | 5.60 | 0.47 |
| | 8 | 12 | 5.67 | 5.76 | 0.48 |
| | 8 | 16 | 5.62 | 5.69 | 0.46 |
| copper | 4 | 8 | 1.06 | 3.37 | 0.16 |
| | 4 | 12 | 0.95 | 3.37 | 0.13 |
| | 4 | 16 | 0.91 | 3.40 | 0.12 |
| | 6 | 12 | 0.92 | 3.31 | 0.13 |
| | 6 | 16 | 0.90 | 3.30 | 0.12 |
| | 8 | 12 | 0.92 | 3.29 | 0.13 |
| gold | 4 | 8 | 0.24 | 0.67 | 0.20 |
| | 4 | 12 | 0.22 | 0.67 | 0.17 |
| | 4 | 16 | 0.22 | 0.68 | 0.16 |
| | 6 | 12 | 0.21 | 0.65 | 0.16 |
| | 6 | 16 | 0.21 | 0.65 | 0.15 |
| | 8 | 12 | 0.21 | 0.65 | 0.16 |

The default `mesh`, 14 to 16 along each vector here, with a `supercell` of 4 gives G of
the three metals within 6 % of the finest meshes.

Choose `kpoints` of the calculator as a multiple of `supercell`. The phonons of a metal
take the electrons at k and at k + **q**; where the mesh does not hold **q** these are two
meshes, whose densities differ by the error of the k-points, and the restoring forces
hold that difference. In aluminium it is small; copper at an eighth of a reciprocal
lattice vector has imaginary frequencies with 12<sup>3</sup> and 18<sup>3</sup> k-points (down to −4.1 and
−2.3 THz) and the right ones, 2.0 and 3.3 THz, with 16<sup>3</sup>. `electron_phonon` warns of it.

`mode_couplings` are zero at Γ, whose cell of the mesh is missing from λ. The missing part
goes as 1/N² with the number N of cells along a side.

## The coupling and the density of states

[`hot_electrons`](hot-electrons.md#the-coupling) makes G from the density of states and
one number, `coupling_moment`, with one matrix element for all states. `electron_phonon`
computes that number, and beyond it the matrix elements at every energy. Where the s and
the d electrons couple alike the two give the same: within 4 % for aluminium up to
20 000 K. In copper and gold the electrons of the d bands couple more weakly than those
at the Fermi level: the constant matrix element, right at 1000 K, gives 2.8 times the
coupling of copper at 10 000 K and 1.6 times that of gold. Take `table` of
`electron_phonon`, not `coupling_moment`, for a metal whose d bands the hot electrons
reach.

G changes with the temperature of the electrons through their occupations alone: the
bands, the matrix elements and the phonons are those of the field, by default of the
ground state. A calculator with an `electron_temperature` gives those of hot electrons.

## Errors

| Error | When |
|---|---|
| `InvalidParameter` | `smearing="fixed"`, or no states at the Fermi level: an insulator |
| `InvalidParameter` | spin (`magmoms`), spinors, ultrasoft pseudopotentials or PAW datasets, which the matrix elements do not take yet |
| `InvalidParameter` | what [`phonons`](dfpt.md) refuses: r2SCAN, HSE06, DFT+U (`hubbard`), `constrain_moments`, `total_magnetization`, `charge`, `dipole_correction` and the like |
| `InvalidParameter` | a `supercell`, `mesh`, `temperature` or `sigma` that is not positive |
| `InvalidParameter` | `coupling` and `table`: temperatures that are not positive, or above what the bands reach; fewer than two different ones in a `table` |
| `CalculationFailed` | a band or the response does not converge |
| a warning | the `kpoints` of the calculator are not a multiple of `supercell` ([Convergence](#convergence)) |

## Definition

With the displacement $u_p$ of an atom along a direction, $p = (I, a)$, that turns from
cell to cell with the wave vector $\mathbf q$, and the change of the whole potential it
makes, screened by the electrons, the matrix elements are

$$
d^p_{mn}(\mathbf k, \mathbf q) = \langle \psi_{\mathbf k+\mathbf q, m} |
\frac{\partial V}{\partial u_p} | \psi_{\mathbf k n} \rangle ,
$$

at $\mathbf q = 0$ with the shift of the Fermi level taken off. For a phonon $\nu$ of the
frequency $\omega$ and the polarization $e_p$,
$|g_\nu|^2 = \frac{\hbar}{2\omega} |\sum_p e_p d^p / \sqrt{M_p}|^2$, and

$$
\lambda_{\mathbf q\nu} = \frac{2}{\hbar\omega_{\mathbf q\nu} N(\varepsilon_F)} \Big\langle \sum_{mn} |g_\nu|^2\,
\delta(\varepsilon_{\mathbf k n} - \varepsilon_F)\, \delta(\varepsilon_{\mathbf k+\mathbf q, m} - \varepsilon_F) \Big\rangle_{\mathbf k},
\qquad
\alpha^2F(\omega) = \frac12 \Big\langle \sum_\nu \omega_{\mathbf q\nu} \lambda_{\mathbf q\nu}\, \delta(\omega - \omega_{\mathbf q\nu}) \Big\rangle_{\mathbf q},
$$

$N$ the density of states of one spin
([Savrasov and Savrasov 1996](../reference/references.md#savrasov1996)). The electrons
at $T_e$ lose energy to the phonons at $T$ by Fermi's golden rule. Where the energies of
the phonons are small against $k_B T$, the power is $G (T_e - T)$ with
([Allen 1987](../reference/references.md#allen1987))

$$
G(T_e) = \frac{4\pi k_B}{\hbar\Omega} \int \left(-\frac{\partial f}{\partial\varepsilon}\right) H(\varepsilon)\, d\varepsilon ,
\qquad
H(\varepsilon) = \Big\langle \sum_{mn} \sum_p \frac{\hbar^2}{2 M_p} |d^p_{mn}|^2\,
\delta(\varepsilon_{\mathbf k n} - \varepsilon)\, \delta(\varepsilon_{\mathbf k+\mathbf q, m} - \varepsilon) \Big\rangle_{\mathbf k, \mathbf q},
$$

$\Omega$ the volume of the cell, both spins counted: the sum of $\hbar\omega |g_\nu|^2$ over
the phonons of a wave vector is that over the displacements, whatever the phonons are.
At the Fermi level $\hbar^2\lambda\langle\omega^2\rangle = 2 H(\varepsilon_F) / N(\varepsilon_F)$, and with
$H \propto N^2$ the coupling is that of [`hot_electrons`](hot-electrons.md#the-coupling).
Below the Debye temperature of the lattice, where the phonons are quantized, G falls
off, which this form leaves out.

The two delta functions are $\delta(\varepsilon_n - \varepsilon_m)$ and
$\delta(\frac{\varepsilon_n + \varepsilon_m}{2} - \varepsilon)$, each a Gaussian as wide as
its argument changes from one point of the mesh to the next
([Yates et al. 2007](../reference/references.md#yates2007)). The mesh of the electrons
starts at another point for each $\mathbf q$, off every plane of symmetry, on which whole
faces of the mesh would hold pairs of equal energy. The matrices of
$\langle \sum d^{p*} d^{p'} \delta\delta \rangle$ are carried over the star of each
$\mathbf q$ as the [dynamical matrices](dfpt.md#definition) are.
