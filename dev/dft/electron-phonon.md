# Electron-phonon coupling

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#electron-phonon-coupling)</p>

In a metal, electrons scatter off the vibrations of the atoms, the phonons. Through this
scattering, electrons heated by a laser pulse or a fast ion pass their energy on to the
atoms. `electron_phonon` computes how strong this coupling is. It needs no measured
parameter, and you can use the results in two ways:

- **The coupling G** as a function of the electron temperature is an input of the
  [two-temperature model](../simulation/two-temperature.md).
- **The coupling constant λ** and the Eliashberg spectral function α²F describe the
  electron-phonon interaction in the theory of superconductors.

The function computes the change of the potential for each phonon by
[perturbation theory](dfpt.md), and then the matrix elements of this change between the
electronic states. It is a method of the `ElectronicStructure` that
[`electronic_structure(system, dft)`](electronic-structure.md) returns:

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

![The spectral function and the coupling of aluminum](images/electron-phonon-aluminium.png)

*Aluminum with PBE. Left: the Eliashberg spectral function. Right: the coupling between
electrons and atoms as a function of the electron temperature.*

## Parameters

```text
structure.electron_phonon(supercell, *, mesh=None, temperature=20000.0,
                          sigma=None, symmetry=None)
```

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `supercell` | int32 or (3,) int32 | | | the mesh of phonon wave vectors, given as the size of the equivalent supercell, as for [`phonons`](dfpt.md) |
| `mesh` | int32 or (3,) int32 | `None` | | the numbers of electron wave vectors along the reciprocal lattice vectors, for the sums over pairs of states. The density of states uses twice as many. `None` chooses the smallest numbers with a spacing of at most 0.2 1/Å |
| `temperature` | float64 | `20000.0` | K | the highest electron temperature at which you will call `coupling` or `table`. It decides up to which energy bands are computed |
| `sigma` | float64 | `None` | eV | the width σ of the Gaussians exp(−(ε/σ)²) that replace the two delta functions of the energies. `None` adapts the widths to the [slope of the bands](#definition) |
| `symmetry` | bool | `None` | | use the symmetry of the crystal, as in `phonons`, but only operations that take each atom to one of the same mass; `None` means `True` |

The k-points, cutoff and smearing of the phonon calculation are those of the calculator. As
for [`phonons`](dfpt.md), the density is first converged to 1e-12 eV.

## Results

`electron_phonon` returns an `ElectronPhononCoupling`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `phonons` | [`Phonons`](../properties/phonons.md#results) | | the phonons from the same calculation |
| `wave_vectors` | (Q, 3) float64 | reciprocal lattice vectors | all phonon wave vectors of the mesh |
| `frequencies` | (Q, 3N) float64 | THz | the phonon frequencies at each wave vector, ascending |
| `mode_couplings` | (Q, 3N) float64 | | λ of each phonon; 0 for the translations at Γ and for unstable modes |
| `coupling_constant` | float64 | | λ, summed over the phonons of each wave vector and averaged over the wave vectors |
| `coupling_moment` | float64 | meV² | λ⟨ω²⟩ times ħ², in the form that [`hot_electrons`](hot-electrons.md#the-coupling) expects |
| `fermi_density` | float64 | 1/eV | the density of states at the Fermi level, per cell and both spins |
| `energies`, `strengths` | (F,) float64 | eV | the coupling strength H as a function of the energy relative to the Fermi level ([Definition](#definition)) |
| `dos_energies`, `dos` | (D,) float64 | eV, 1/eV | the density of states, per cell and both spins |
| `volume` | float64 | Å³ | the volume of the cell |
| `mesh` | (3,) int32 | | the mesh of electron wave vectors |

It has three methods:

- `coupling(temperatures)` returns G in W/(m³ K) at electron temperatures in K.
- `table(temperatures)` returns the pair of temperatures and values that
  [`TwoTemperature`](../simulation/two-temperature.md) expects.
- `spectral_function(frequencies, sigma=0.2)` returns α²F at frequencies in THz. Each phonon
  is broadened by a Gaussian with the standard deviation `sigma` in THz.

## Convergence

Two meshes have to be converged: `supercell` for the phonons and `mesh` for the
electrons. G and λ⟨ω²⟩ do not depend on the phonon frequencies and converge fast. λ
gives more weight to slow phonons and needs more wave vectors.

The table shows G in 10<sup>17</sup> W/(m³ K) with PBE. The density was computed on
16<sup>3</sup> k-points for aluminum (18<sup>3</sup> for a `supercell` of 6) and on
12<sup>3</sup> for copper and gold (16<sup>3</sup> for a `supercell` of 8).

| Metal | `supercell` | `mesh` | G, 300 K | G, 10 000 K | λ |
|---|---|---|---|---|---|
| aluminum | 4 | 12 | 5.29 | 5.61 | 0.42 |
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

The default `mesh` has 14 to 16 wave vectors along each direction for these metals. With a
`supercell` of 4, it gives G within 6 % of the finest meshes for all three.

**Choose `kpoints` as a multiple of `supercell`.** The phonon calculation of a metal needs
the electrons at **k** and at **k** + **q**. If the mesh of k-points does not contain
**q**, these are two different meshes. Their densities differ by the error of the
k-points, and this difference enters the restoring forces. In aluminum the effect is
small. In copper, at an eighth of a reciprocal lattice vector, the frequencies are
imaginary with 12<sup>3</sup> and 18<sup>3</sup> k-points (down to −4.1 and −2.3 THz).
With 16<sup>3</sup> they are right: 2.0 and 3.3 THz. `electron_phonon` warns when
`kpoints` is not a multiple of `supercell`.

**λ lacks the contribution of the acoustic phonons around Γ.** Their `mode_couplings` are
zero at Γ itself, so the cell of the mesh around this point contributes nothing for them.
The missing part falls as 1/N², where N is the number of cells along a side of the
`supercell`.

## The coupling and the density of states

[`hot_electrons`](hot-electrons.md#the-coupling) offers a simpler way to G. It uses the
density of states and one number, `coupling_moment`, and assumes the same matrix element
for all states. `electron_phonon` computes this number too, but also the matrix elements
at every energy.

- **Where s and d electrons couple equally strongly,** both ways agree. For aluminum they
  differ by at most 4 % up to 20 000 K.
- **In copper and gold,** the d electrons couple more weakly than the electrons at the Fermi
  level. A constant matrix element that is right at 1000 K gives a coupling at 10 000 K that
  is 2.8 times too large for copper and 1.6 times too large for gold.

So if the hot electrons reach the d bands of your metal, use the `table` of
`electron_phonon` and not `coupling_moment`.

G depends on the electron temperature only through the occupations. The bands, matrix
elements and phonons are always those of the self-consistent calculation, by default of
the ground state. To compute them for hot electrons, set `electron_temperature` in the
calculator.

## Errors

| Error | When |
|---|---|
| `InvalidParameter` | `smearing="fixed"`, or an insulator, which has no states at the Fermi level |
| `InvalidParameter` | spin (`magmoms`), spinors, ultrasoft pseudopotentials or PAW datasets, which are not supported yet |
| `InvalidParameter` | anything else that [`phonons`](dfpt.md) does not support: r2SCAN, HSE06, the [functionals of hot electrons](functionals.md#free-energies-for-hot-electrons), DFT+U (`hubbard`), `constrain_moments`, `total_magnetization`, `excitation`, `charge` or `dipole_correction` |
| `InvalidParameter` | `supercell`, `mesh`, `temperature` or `sigma` is not positive |
| `InvalidParameter` | in `coupling` and `table`, a temperature is not positive or is too high for the computed bands; in `table`, there are fewer than two different temperatures |
| `CalculationFailed` | a band or the response does not converge |
| a warning | the `kpoints` of the calculator are not a multiple of `supercell` ([Convergence](#convergence)) |

## Definition

Let $u_p$ be the displacement of one atom along one direction, $p = (I, a)$, whose phase
changes from cell to cell with the wave vector $\mathbf q$. It changes the total
potential, including the screening by the electrons. The matrix elements of this change
are

$$
d^p_{mn}(\mathbf k, \mathbf q) = \langle \psi_{\mathbf k+\mathbf q, m} |
\frac{\partial V}{\partial u_p} | \psi_{\mathbf k n} \rangle ,
$$

where, at $\mathbf q = 0$, the shift of the Fermi level is subtracted. For a phonon $\nu$
with the frequency $\omega$ and the polarization $e_p$,
$|g_\nu|^2 = \frac{\hbar}{2\omega} |\sum_p e_p d^p / \sqrt{M_p}|^2$, and

$$
\lambda_{\mathbf q\nu} = \frac{2}{\hbar\omega_{\mathbf q\nu} N(\varepsilon_F)} \Big\langle \sum_{mn} |g_\nu|^2\,
\delta(\varepsilon_{\mathbf k n} - \varepsilon_F)\, \delta(\varepsilon_{\mathbf k+\mathbf q, m} - \varepsilon_F) \Big\rangle_{\mathbf k},
\qquad
\alpha^2F(\omega) = \frac12 \Big\langle \sum_\nu \omega_{\mathbf q\nu} \lambda_{\mathbf q\nu}\, \delta(\omega - \omega_{\mathbf q\nu}) \Big\rangle_{\mathbf q},
$$

where $N$ is the density of states of one spin
([Savrasov and Savrasov 1996](../reference/references.md#savrasov1996)). Electrons at the
temperature $T_e$ lose energy to phonons at $T$ according to Fermi's golden rule. If the
phonon energies are small compared with $k_B T$, the power is $G (T_e - T)$ with
([Allen 1987](../reference/references.md#allen1987))

$$
G(T_e) = \frac{4\pi k_B}{\hbar\Omega} \int \left(-\frac{\partial f}{\partial\varepsilon}\right) H(\varepsilon)\, d\varepsilon ,
\qquad
H(\varepsilon) = \Big\langle \sum_{mn} \sum_p \frac{\hbar^2}{2 M_p} |d^p_{mn}|^2\,
\delta(\varepsilon_{\mathbf k n} - \varepsilon)\, \delta(\varepsilon_{\mathbf k+\mathbf q, m} - \varepsilon) \Big\rangle_{\mathbf k, \mathbf q},
$$

where $\Omega$ is the volume of the cell and both spins are counted. The sum of
$\hbar\omega |g_\nu|^2$ over the phonons of a wave vector equals the sum over the
displacements $p$, so $H$ does not depend on the phonon frequencies and polarizations. At
the Fermi level
$\hbar^2\lambda\langle\omega^2\rangle = 2 H(\varepsilon_F) / N(\varepsilon_F)$, and with
$H \propto N^2$ one obtains the coupling of
[`hot_electrons`](hot-electrons.md#the-coupling). G is computed with classical phonons.
When the atoms are colder than the Debye temperature, it is too large.

The two delta functions are $\delta(\varepsilon_n - \varepsilon_m)$ and
$\delta(\frac{\varepsilon_n + \varepsilon_m}{2} - \varepsilon)$, and each is replaced by a
Gaussian. By default, its width follows the change of its argument from one point of the
mesh to the next ([Yates et al. 2007](../reference/references.md#yates2007)). The mesh of
the electrons is shifted by a different amount for each $\mathbf q$, away from all
symmetry planes. On such a plane, whole faces of the mesh would contain pairs of states
with equal energy. The matrices $\langle \sum d^{p*} d^{p'} \delta\delta \rangle$ are
computed for one $\mathbf q$ of each star and rotated to the others, like the [dynamical
matrices](dfpt.md#definition).
