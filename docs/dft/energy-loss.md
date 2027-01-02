# Energy loss at finite momentum

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#energy-loss-at-finite-momentum)</p>

A fast electron that passes through a crystal, or an X-ray photon that scatters in it, can lose
energy and momentum to the valence electrons. The loss has a sharp peak where the electrons
oscillate together, the plasmon, and a broad background from single electrons. Electron
energy-loss spectroscopy (EELS) and inelastic X-ray scattering measure it. `energy_loss` computes
it at the momentum transfers you ask for. If you need the loss of a momentum close to zero,
use [`dielectric_function`](dielectric-function.md) instead.

This example computes how the plasmon of aluminum changes with the momentum:

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell
from mdapy.visualization import plot

aluminum = primitive_cell(build_crystal("fcc", 4.05, elements="Al"))
dft = DFT(400.0, kspacing=0.1, smearing="fermi-dirac", sigma=0.1)
structure = electronic_structure(aluminum, dft)
q = np.arange(1, 6)[:, None] / 6 * [2 * np.pi / 4.05, 0, 0]  # along [100], 1/Å
spectra = structure.energy_loss(q)
spectra.loss  # (5, 1000), -Im 1/ε at 0.05 to 50 eV
spectra.plasmon_energies  # 15.40, 15.89, 16.78, 18.27, 20.18 eV

with plot.style():
    fig, (left, right) = plot.figure("double", 60, ncols=2)
    plot.energy_loss(spectra, ax=left)
    left.set_xlim(0, 40)
    right.plot(np.linalg.norm(q, axis=1), spectra.plasmon_energies, "o-")
    right.set(xlabel="momentum transfer (1/Å)", ylabel="plasmon energy (eV)",
              xlim=(0, 1.4))  # fmt: skip
    plot.save(fig, "images/energy-loss", formats=("png",))
```

![The energy loss of aluminum at five momentum transfers and its plasmon energies](images/energy-loss.png)

*Left: the loss function of aluminum along [100] with PBE and a broadening of 0.5 eV. Right: the
energy of its highest peak. The plasmon moves to higher energies with the momentum. At 1.29 1/Å it
becomes much wider, because it can now decay into excitations of single electrons. The five momenta took
43 s on one V100.*

`energy_loss` is a method of the `ElectronicStructure` that
[`electronic_structure(system, dft)`](electronic-structure.md) returns. It uses the density and
all bands of the self-consistent field, so there is no number of bands to choose.

## Parameters

`energy_loss(q, energies=None, *, mesh=None, broadening=0.5, kernel="adiabatic", cutoff=80.0)`

| Parameter | Default | Meaning |
|---|---|---|
| `q` | required | momentum transfers in 1/Å, with the factor 2π, (3,) or (Q, 3). They are Cartesian and may lie outside the first Brillouin zone |
| `energies` | 0.05 to 50 in steps of 0.05 | energy losses in eV, positive |
| `mesh` | at most 0.1 1/Å between neighbors | numbers of wave vectors along the reciprocal lattice vectors, one or three integers, for a mesh through Γ. The default takes up to half as many more where `q` then [fits the mesh](#momenta-that-do-not-fit-the-mesh) |
| `broadening` | 0.5 | half width at half maximum in eV of each transition |
| `kernel` | `"adiabatic"` | how the electrons respond to each other, [see below](#the-kernel) |
| `cutoff` | 80 | the largest kinetic energy in eV of the plane waves of the response, at most `encut` |

The default of `cutoff` is rarely worth a change. For aluminum at 0.78 1/Å, a `cutoff` of 40 or
200 eV moves the plasmon by less than 0.01 eV. An `encut` that is right for the energy is also enough
here. For aluminum, 400 and 800 eV give plasmons that differ by 0.01 eV.

If the [`DFT`](hot-electrons.md) has an `electron_temperature`, the loss is that of hot electrons.
At 0.78 1/Å, the plasmon of aluminum moves from 16.79 eV to 16.89 eV at 20 000 K and to 17.23 eV at
40 000 K, and its height falls from 8.5 to 7.5 and 4.9.

### The kernel

With `"adiabatic"`, the electrons respond to each other by the Coulomb interaction and by the
change of the exchange-correlation potential of the functional. This is time-dependent density
functional theory with an adiabatic functional. With `"rpa"` they respond by the Coulomb interaction alone.
For aluminum, the plasmon with `"adiabatic"` is 0.03 eV lower at 0.26 1/Å, 0.32 eV lower at
0.78 1/Å and 0.83 eV lower at 1.29 1/Å.

Neither kernel binds an electron to the hole it leaves. Therefore the first peaks at the
absorption edge of an insulator, the excitons, are missing.

## Results

`energy_loss` returns an `EnergyLoss`, whose arrays are read-only:

| Attribute | Type | Meaning |
|---|---|---|
| `q`, `energies` | (Q, 3), (W,) float64 | the momentum transfers in 1/Å and the energies in eV |
| `inverse_epsilon` | (Q, W) complex128 | 1/ε, the inverse of the dielectric function, with local fields |
| `loss` | (Q, W) float64 | the loss function, −Im 1/ε |
| `plasmon_energies` | (Q,) float64 | the energy of the highest peak in eV. It is NaN where the loss is highest at the first or last of `energies`, so that the peak may lie outside |
| `structure_factor` | (Q, W) float64 | the dynamic structure factor of the electrons S(**q**, E) in 1/eV per cell, which is what inelastic X-ray scattering measures. See the [definition](#definition) |
| `f_sum` | (Q,) float64 | the number of electrons per cell that the [sum rule](#the-sum-rule) counts |
| `volume`, `temperature` | float64 | the volume of the cell in Å³ and the temperature of the electrons in K, zero without an `electron_temperature` |
| `broadening`, `mesh` | float64, (3,) int32 | the settings used |

`plot.energy_loss(result)` draws the loss function with one curve for each momentum. At a large
momentum there is no plasmon any more, and the highest peak is a maximum of the background. Look
at the curve before you call `plasmon_energies` a dispersion.

## The mesh and the broadening

Choose the broadening first. It widens every peak by twice its value, so a broadening that
matches half of the energy resolution of an experiment is a good start. Then the mesh must be
dense enough that the transitions from one wave vector to the next overlap. MDAPY warns when
the wave vectors are further apart than `broadening` / (2*q*), in 1/Å with the broadening in
eV and *q* in 1/Å. The plasmon of aluminum at 0.78 1/Å shows what happens with fewer. A star marks the meshes
with a warning:

| Mesh | spacing, 1/Å | energy, `broadening=0.5` | height | energy, `broadening=0.2` | height |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.39 | 16.78* | 8.64 | 16.64* | 13.7 |
| 12 | 0.26 | 16.80 | 8.58 | 16.82* | 13.9 |
| 16 | 0.19 | 16.78 | 8.94 | 16.75* | 15.7 |
| 20 | 0.16 | 16.80 | 8.55 | 16.89* | 13.1 |
| 24 | 0.13 | 16.77 | 8.75 | 16.75* | 14.7 |
| 28 | 0.11 | 16.79 | 8.73 | 16.79 | 14.4 |
| 36 | 0.09 | 16.78 | 8.74 | 16.78 | 14.6 |

At a large momentum the loss comes from single electrons. At 2.07 1/Å, the loss function of
aluminum with a mesh of 12 differs from that with 48 by up to 10 % of its peak at a broadening of 0.5 eV,
and by 2 % at 1 eV. With 24 these are 1.1 % and 0.3 %.

The width of a plasmon contains twice the broadening. At 0.78 1/Å the full width at half maximum is 2.54, 1.54
and 0.90 eV with a broadening of 1, 0.5 and 0.2 eV. To get the width of the crystal itself,
compute a few broadenings and extrapolate to zero.

### Momenta that do not fit the mesh

A momentum fits the mesh if it is a vector between two of its points. Then the bands at
**k** + **q** are already known. Otherwise MDAPY solves them one by one, which is slow, and the sum over the
mesh converges more slowly too. So choose momenta and a mesh that fit each other when you can. For aluminum at
0.78 1/Å along [100], the mesh of 24 fits. The meshes of 23 and 25 do not fit. They take twice
the time, and the peak changes by 0.02 eV and its height by 1 %. A momentum without any symmetry costs
more: with a mesh of 12 on a V100, 9 s instead of 1.5 s.

### Small momenta

Below two steps of the mesh, MDAPY warns, because such a mesh describes the electrons at the Fermi
surface poorly. Use a denser mesh, or `dielectric_function`, which computes the limit of
zero momentum with the free carriers of a metal. It treats the electrons as independent and neglects local fields.
For aluminum, its loss has a peak at 14.9 to 15.1 eV, depending on `sigma`, where `energy_loss` finds
15.24 eV at 0.09 1/Å and 15.32 eV at 0.17 1/Å with the same mesh of 36.

## What the loss contains

### The sum rule

The loss function at a momentum obeys a sum rule: its integral weighted with the energy
counts the electrons. `f_sum` is this number from the transitions, without the error of a
finite range of `energies`. It is not the number of valence electrons, because the
potential of a pseudopotential depends on the angular momentum of the electrons and the
simple rule holds only for a potential that does not. For aluminum with 3 valence electrons `f_sum` is 2.95. With
the 11 electrons described below it is 16.3. This is a property of the
pseudopotential and [no error of the sum](verification.md#energy-loss-at-finite-momentum). So
do not scale a spectrum to make `f_sum` the number of electrons.

### Semicore electrons

Electrons in filled shells below the valence states can move the peak even when it lies far
below the energy needed to excite them, because the shells are polarizable and screen the
oscillation. For aluminum at 0.78 1/Å with a mesh of 12, a pseudopotential with the 2s and 2p
electrons in the valence, `Al_ONCV_PBE-1.0.upf` of SG15, gives a plasmon at 16.34 eV, and the one
with 3 electrons 16.79 eV. The peak is also 17 % lower. The two pseudopotentials come from different
sets, so part of the difference may have another origin. Compare with a pseudopotential that
contains the semicore states before you compare with an experiment to better than half an eV.

## Ultrasoft pseudopotentials and PAW

`energy_loss` takes ultrasoft pseudopotentials and PAW datasets with the same settings, and the `encut` of
their ground state is enough. This is the plasmon of aluminum at 0.78 1/Å with a mesh of 12 and three
pseudopotentials with 3 valence electrons:

| Pseudopotential | `encut` | energy | height | `f_sum` | time on a V100 |
|---|---:|---:|---:|---:|---:|
| norm-conserving, PseudoDojo | 408 eV | 16.80 eV | 8.57 | 2.95 | 1.6 s |
| ultrasoft, pslibrary | 408 eV | 16.76 eV | 8.25 | 3.01 | 2.8 s |
| PAW, pslibrary | 408 eV | 16.77 eV | 8.25 | 3.01 | 5.6 s |

Small differences between two sets like these are normal. For nickel with semicore states, the loss with an
ultrasoft pseudopotential or a PAW dataset is up to 6 % higher than with a norm-conserving one between 10 and 50 eV.
`f_sum` can differ much more, [as explained above](#the-sum-rule). For this nickel with 18 electrons it is 20.0 with the
norm-conserving pseudopotential, 12.4 with the ultrasoft one and 15.0 with PAW.

At large momenta, prefer PAW. An ultrasoft file replaces the charge near the nucleus by a smoother one, and
the error of this grows with the square of the momentum. A PAW dataset contains the real charge. For aluminum, the
peaks of the two still agree within 0.3 % at 1.94 1/Å.

## Cost

MDAPY computes all bands on the mesh once for all momenta, and then adds up the transitions for each
momentum. Aluminum with an `encut` of 400 eV takes:

| Mesh | V100, first momentum | each further one | MI250X, first momentum | each further one |
|---:|---:|---:|---:|---:|
| 12 | 1.5 s | 0.4 s | 1.5 s | 0.4 s |
| 24 | 7.4 s | 1.4 s | 8.2 s | 1.4 s |
| 36 | 27 s | 4 s | 27 s | 4 s |

Silicon with an `encut` of 400 eV takes 17 s for three momenta with a mesh of 12 on a V100.
The time of the bands grows with the third power of the number of atoms and that of the
transitions with the fourth, so this is a method for small cells. If a cell does not fit in the memory of the GPU,
`energy_loss` says so before it starts. With a calculator that has a
[`comm`](gpus.md#many-gpus), the processes share the wave vectors. With PAW and `kernel="adiabatic"`, every
call first computes how the electrons respond to each other inside the atoms. This takes 4 s for aluminum and 9 s for
iron with spin, however many momenta there are, so ask for all momenta in one call.

## What it works with

`energy_loss` works for insulators and metals, without spin or with collinear spins, with
norm-conserving and ultrasoft pseudopotentials and PAW datasets, and with LDA or GGA functionals. The following are not supported yet
and raise an `InvalidParameter` before anything is computed:

- spinors, that is noncollinear `magmoms`, `spin_orbit` or `spin_spiral`;
- r2SCAN, HSE06, DFT+U (`hubbard`) and a functional of the electron temperature;
- `constrain_moments`, `total_magnetization`, `excitation`, `charge` and `dipole_correction`.

The loss of core electrons, at hundreds of eV, is not included. Nor are electrons that lose energy several
times, or losses at a surface.

## Errors

| Exception | When |
|---|---|
| `InvalidParameter` | `q` is zero, or its kinetic energy is beyond `cutoff` |
| `InvalidParameter` | `energies`, `broadening`, `mesh` or `cutoff` is not positive, or `cutoff` is above `encut` |
| `InvalidParameter` | `kernel="adiabatic"` and the density of one spin falls below 10<sup>−5</sup> electrons per bohr³ somewhere in the cell, as in a vacuum or in a fully polarized crystal. The kernel has no limit there. Use `kernel="rpa"` |
| `InvalidParameter` | the smearing of Methfessel and Paxton or of Marzari and Vanderbilt, whose occupations rise and fall with the energy |
| `InvalidParameter` | a setting that is [not supported](#what-it-works-with), or a cell that does not fit in the memory |
| `InvalidParameter` | the overlap of an ultrasoft pseudopotential or PAW dataset is not positive for all plane waves of `encut`. Use another `encut` or pseudopotential |

A `UserWarning` says that the mesh is too coarse for the broadening, or for a momentum shorter than
two steps of the mesh.

## Definition

In hartree atomic units, with $\Omega$ the volume of the cell, $N_k$ the number of wave vectors,
$f$ the occupation of a band from 0 to 1, $\eta$ the `broadening`, and for electrons without spin, the response of the
independent electrons is

$$
\chi^0_{\mathbf G\mathbf G'}(\mathbf q, \omega) = \frac{2}{N_k\Omega} \sum_{\mathbf k nn'}
\frac{(f_{n\mathbf k} - f_{n'\mathbf k + \mathbf q})\,\rho_{nn'}(\mathbf G)\,\rho^*_{nn'}(\mathbf G')}
{\omega + i\eta - \varepsilon_{n'\mathbf k + \mathbf q} + \varepsilon_{n\mathbf k}} ,
\qquad
\rho_{nn'}(\mathbf G) = \langle n\mathbf k | e^{-i(\mathbf q + \mathbf G)\cdot\mathbf r} |
n'\,\mathbf k + \mathbf q\rangle .
$$

The electrons respond to each other through the matrix $K$, and $\mathbf G = 0$ is the momentum
$\mathbf q$ itself:

$$
\chi = (1 - \chi^0 K)^{-1} \chi^0 ,
\qquad
K_{\mathbf G\mathbf G'} = \frac{4\pi}{|\mathbf q + \mathbf G|^2}\,\delta_{\mathbf G\mathbf G'}
+ f^{xc}_{\mathbf G\mathbf G'} ,
\qquad
\frac{1}{\varepsilon(\mathbf q, \omega)} = 1 + \frac{4\pi}{q^2}\, \chi_{00} .
$$

$f^{xc}$ is the derivative of the exchange-correlation potential with respect to the density in the
ground state, and zero with `kernel="rpa"`. For a GGA it contains the derivatives with respect to the gradient too. With two
spins, $\chi^0$ has a block for each spin, $K$ connects them, and $\chi_{00}$ is the sum over both.

With an ultrasoft pseudopotential or PAW, the bands are orthonormal with the overlap $S$ of the
pseudopotential, and $\rho_{nn'}(\mathbf G)$ has the augmentation charges $Q_{ab}$ of each atom at $\boldsymbol\tau$ in addition,

$$
\sum_{ab} \langle n\mathbf k|\beta_a\rangle \langle\beta_b|n'\,\mathbf k + \mathbf q\rangle
\int Q_{ab}(\mathbf r - \boldsymbol\tau)\, e^{-i(\mathbf q + \mathbf G)\cdot\mathbf r}\, d\mathbf r ,
$$

with the projectors $\beta_a$ of the atom. With PAW, $K$ also connects the products
$\langle n|\beta_a\rangle\langle\beta_b|n'\rangle$ of each atom, by the second derivative of the
one-center energy. In $\chi_{00}$ the products of the all-electron partial waves replace $Q_{ab}$, because the probe meets the real charge.

MDAPY sums the transitions once, sorted by their energy, and obtains all frequencies from this spectrum, as
[Yan et al. (2011)](../reference/references.md#yan2011) do. Each transition is divided between two
neighboring energies, a twentieth of the broadening apart, so that its strength and its
energy are kept.

The dynamic structure factor of the cell at the temperature $T$ of the electrons, and the number of
electrons in the sum rule, are

$$
S(\mathbf q, \omega) = \frac{\Omega\, q^2}{4\pi^2}\,
\frac{-\mathrm{Im}\, \varepsilon^{-1}(\mathbf q, \omega)}{1 - e^{-\omega/k_BT}} ,
\qquad
N = \frac{\Omega}{2\pi^2} \int_0^\infty \omega\, \left[-\mathrm{Im}\, \varepsilon^{-1}(\mathbf q, \omega)\right] d\omega .
$$

Both cross sections per cell follow from $S$
([Timrov et al. 2013](../reference/references.md#timrov2013)). For electrons that are not
relativistic, and for X-rays, they are

$$
\frac{d^2\sigma}{d\Theta\, d\omega} = \frac{4}{a_0^2 q^4}\, \frac{k'}{k}\, S(\mathbf q, \omega) ,
\qquad
\frac{d^2\sigma}{d\Theta\, d\omega} = r_0^2\, (\mathbf e\cdot\mathbf e')^2\, \frac{\omega_2}{\omega_1}\, S(\mathbf q, \omega) ,
$$

with $\Theta$ the solid angle, the wave vectors $k$ and $k'$ of the electron before and after the loss, $r_0$ the classical radius of the
electron, and $\mathbf e$, $\mathbf e'$ and $\omega_1$, $\omega_2$ the polarizations and frequencies of the photon. MDAPY does not compute the cross sections.
