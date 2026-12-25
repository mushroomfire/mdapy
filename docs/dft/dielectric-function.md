# Optical spectra

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

`dielectric_function` gives the dielectric tensor ε(ω) of a crystal at the frequencies of
light, and from it the refractive index, the reflectivity, the absorption coefficient, the
optical conductivity and the energy-loss function. It adds up the transitions of independent
electrons between the bands of a self-consistent field and, of a metal, the response of its
free carriers. It is a method of an `ElectronicStructure`, the result of
[`electronic_structure(system, dft)`](electronic-structure.md). The static tensor with the
electrons responding to each other, and the Born effective charges, come from
[`dielectric`](dielectric.md) instead.

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell
from mdapy.visualization import plot

silicon = primitive_cell(build_crystal("diamond", 5.43, elements="Si"))
structure = electronic_structure(silicon, DFT(800.0, kspacing=0.2, smearing="fixed"))
spectrum = structure.dielectric_function(np.arange(0.02, 10, 0.02), mesh=24, sigma=0.1)
spectrum.epsilon.imag  # (499, 3, 3), what is absorbed
spectrum.refractive_index[:, 0]  # n + iκ of light polarized along x

aluminium = primitive_cell(build_crystal("fcc", 4.05, elements="Al"))
structure = electronic_structure(aluminium, DFT(500.0, kspacing=0.1, sigma=0.1))
metal = structure.dielectric_function(mesh=40, damping=0.047)  # eV
metal.plasma_frequency  # (3, 3), eV²
metal.reflectivity[:, 0]

with plot.style():
    fig, (left, right) = plot.figure("double", 60, ncols=2)
    left.plot(spectrum.energies, spectrum.epsilon[:, 0, 0].real, label="real part")
    left.plot(spectrum.energies, spectrum.epsilon[:, 0, 0].imag, label="imaginary part")
    left.set(xlabel="photon energy (eV)", ylabel="dielectric function", xlim=(0, 10))
    left.legend()
    right.plot(metal.energies, metal.reflectivity[:, 0])
    right.set(xlabel="photon energy (eV)", ylabel="reflectivity",
              xlim=(0, 20), ylim=(0, 1), xticks=range(0, 21, 5))  # fmt: skip
    plot.save(fig, "images/optical-spectra", formats=("png",))
```

![The dielectric function of silicon and the reflectivity of aluminium](images/optical-spectra.png)

*Left: ε(ω) of silicon with PBE, 13.5 at zero, which absorbs from its direct gap on. Right: the
reflectivity of aluminium, whose free carriers reflect up to about 15 eV; the dip at 1.5 eV
is the absorption between its two parallel bands, whose depth depends on `sigma` and the
[mesh](#the-mesh).*

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `energies` | 0.01 to 20 in steps of 0.01 | photon energies in eV, positive |
| `mesh` | at most 0.08 1/Å between neighbours | wave vectors along each reciprocal lattice vector, one count or three, of a mesh through Γ |
| `bands` | as many as `energies` and the temperature need | number of bands, from the lowest |
| `sigma` | none: linear tetrahedra | width in eV of a Gaussian for each transition |
| `damping` | none | the energy ħ/τ in eV with which the free carriers of a metal lose their momentum; a metal needs it |
| `scissors` | 0 | energy in eV by which the empty bands of an insulator are raised |

The occupations are those of 0 K, whatever the `smearing` of the field, or of the
`electron_temperature` of the [`DFT`](hot-electrons.md), with the chemical potential that
holds the electrons on this mesh.

## Results

A `DielectricFunction`, whose arrays are read-only:

| Attribute | Type | Meaning |
|---|---|---|
| `energies` | (W,) float64 | photon energies, eV |
| `epsilon` | (W, 3, 3) complex128 | the dielectric tensor, transitions and free carriers; a positive imaginary part absorbs |
| `epsilon_static` | (3, 3) float64 | the part of the transitions at zero frequency, a sum over the mesh |
| `plasma_frequency` | (3, 3) float64 | ħ²ω<sub>p</sub>² of the free carriers, eV²; zero of an insulator |
| `mesh`, `bands` | (3,) int32, int32 | the mesh and the number of bands |
| `conductivity` | (W, 3, 3) complex128 | the optical conductivity, S/m |
| `energy_loss` | (W, 3) float64 | −Im 1/ε of a small momentum along x, y and z |
| `refractive_index` | (W, 3) complex128 | n + iκ of light polarized along x, y and z |
| `reflectivity` | (W, 3) float64 | the reflected share of the intensity at normal incidence from vacuum |
| `absorption` | (W, 3) float64 | the absorption coefficient of the intensity, 1/m |

The last three need x, y and z to be principal axes of the tensor and raise
`InvalidParameter` where an off-diagonal element is above 1e-3 of the diagonal: turn the
crystal.

A film in the [two-temperature model](../simulation/two-temperature.md) absorbs the share
1 − `reflectivity` of a pulse, over the depth 1/`absorption`, both at the photon energy of the
laser and, with `electron_temperature`, for hot electrons.

## The mesh

A spectrum takes far denser meshes than an energy. The numbers of this section are of
`pbe_pw` at 400 eV: silicon with a norm-conserving, aluminium with an ultrasoft
pseudopotential.

**An insulator.** The static limit of silicon is there at 16 × 16 × 16. The tetrahedra, which
interpolate the energies, put the band edges too high and the real part too low, by an
error that falls about as the square of the spacing; a Gaussian for each transition does not:

| Mesh | 1/Å | `epsilon_static` | ε at zero, tetrahedra | ε at zero, `sigma=0.1` |
|---|---:|---:|---:|---:|
| 8 | 0.25 | 14.62 | 12.45 | 14.64 |
| 12 | 0.17 | 13.62 | 12.53 | 13.63 |
| 16 | 0.13 | 13.50 | 12.86 | 13.51 |
| 24 | 0.084 | 13.48 | 13.17 | 13.49 |
| 32 | 0.063 | 13.48 | 13.29 | 13.49 |
| 48 | 0.042 | 13.48 | 13.39 | 13.49 |

Give `sigma` for the refractive index where the crystal is transparent, and stay a few
`sigma` below the edge, whose Gaussian tail absorbs. Tetrahedra are better for the shape of
the absorption: broadened by 0.1 eV, their spectrum differs from that of 48 × 48 × 48 by up to
7 % of its peak at 24 × 24 × 24 and 3 % at 32 × 32 × 32, that of `sigma=0.1` by 14 % and 8 %.

**A metal.** The free carriers converge fast, the transitions between bands do not. In
aluminium two bands run parallel along whole faces of the Brillouin zone, about 1.5 eV apart,
which makes the peak of its absorption there:

| Mesh | 1/Å | ħω<sub>p</sub>, eV | Im ε at 1.5 eV, tetrahedra | `sigma=0.1` | `sigma=0.2` |
|---|---:|---:|---:|---:|---:|
| 16 | 0.17 | 11.85 | 23.2 | 102.0 | 55.8 |
| 24 | 0.11 | 12.45 | 26.8 | 55.3 | 35.4 |
| 32 | 0.084 | 12.35 | 37.8 | 55.1 | 41.9 |
| 48 | 0.056 | 12.49 | 58.1 | 60.9 | 44.8 |
| 64 | 0.042 | 12.46 | 83.6 | 64.9 | 44.7 |
| 80 | 0.034 | 12.46 | 111.3 | 63.6 | 44.7 |
| 96 | 0.028 | 12.45 | 136.8 | 63.9 | 44.8 |

Im ε is that of the transitions, without the free carriers. The default mesh holds the plasma
frequency to about 1 %. With tetrahedra the peak at 1.5 eV has no converged height: it grows
with every mesh. With `sigma` it has one, from 48 × 48 × 48 on with 0.2 eV and to 2 % from 64 × 64 × 64 on
with 0.1 eV, but the height is that of the width given: half the width makes it 1.4 times as
high. Give a `sigma` that stands for the broadening of the real metal, and raise `mesh` until
the part of the spectrum that you need stays. With electrons at
10 000 K the plasma frequency converges sooner: 12.80 eV at 16 × 16 × 16 and 12.78 eV at
48 × 48 × 48.

## The damping of a metal

The bands of a perfect crystal at rest do not say how fast its carriers lose their momentum,
so a metal without `damping` is refused. Fits of measured spectra at room temperature
([Rakić et al. 1998](../reference/references.md#rakic1998), Γ<sub>0</sub> of their
Table 2) give 0.030 eV for copper, 0.047 for aluminium, 0.048 for silver and nickel, 0.053 for
gold, 0.064 for tungsten and 0.080 for platinum. The resistivity ρ gives it too,
ħ/τ = ħε<sub>0</sub>ω<sub>p</sub>²ρ. It grows with the temperature of the atoms and, far above
room temperature, of the electrons: for hot metals the value is yours, and at 1.5 eV it
decides much of the absorption.

Only the free carriers are damped. A transition between two bands is a transition however
close they lie, down to 1e-5 eV, below which they count as one degenerate set of free
carriers. Where bands at the Fermi level part by no more than `damping`, as at a crossing
that a small potential opens, the two kinds are not separate in the real metal, whose
carriers scatter between such bands: below a photon energy of a few times `damping` the
result then keeps structure that a measurement does not show.

## What independent electrons miss

- **Electron and hole attract.** Without that, the first strong peak of silicon, at 3.4 eV,
  comes out too weak, and the bound excitons below the gap of wide-gap crystals such as MgO,
  LiF and diamond are absent.
- **Local fields.** The electrons do not respond to the fields of each other: the static limit
  is some per cent above that of [`dielectric`](dielectric.md), which has them.
- **Gaps** of LDA and GGA functionals are too small, so that absorption begins too low and the
  static limit is too large. `scissors` raises the empty bands by a constant, the positions
  between the bands unchanged, as [Levine and Allan (1989)](../reference/references.md#levine1989)
  argued: the spectrum moves up as it is, and the static limit falls.
- **Phonons.** Only transitions at one wave vector are there: silicon and diamond are
  transparent up to their direct gap.
- **Vacuum.** The tensor of a slab is that of its cell, the vacuum included.

## Errors

| Error | When |
|---|---|
| `InvalidParameter` | `energies`, `sigma`, `damping`, `mesh` or `bands` not positive; negative `scissors` |
| `InvalidParameter` | a metal without `damping`; `scissors` for a metal or with an `electron_temperature` |
| `InvalidParameter` | bands so flat that the tetrahedra miss more than 5 % of the transitions, as of a molecule in a large cell: give `sigma` |
| `InvalidParameter` | by name and before any band is solved: spinors (noncollinear `magmoms`, `spin_orbit` or `spin_spiral`), r2SCAN, HSE06, the [functionals of hot electrons](functionals.md#free-energies-for-hot-electrons), `hubbard` with ultrasoft pseudopotentials or PAW datasets, `constrain_moments`, `total_magnetization`, `excitation`, `charge` and `dipole_correction` |
| `CalculationFailed` | a band does not converge; `bands` given do not reach the highest photon energy above the filled states |

Collinear spins and, with norm-conserving pseudopotentials, DFT+U are taken.

## Definition

In the form of [Ehrenreich and Cohen (1959)](../reference/references.md#ehrenreich1959), in
hartree atomic units, with $w_k$ the weights of the mesh, $f$ the electrons that a full band
holds (2 without spin; 1 with, the sums then also over the spins), $f_{nk}$ the Fermi-Dirac
occupations from 0 to 1, $\varepsilon_{mn} = \varepsilon_{mk} - \varepsilon_{nk}$ and $\Omega$ the
volume of the cell:

$$
\varepsilon_{ab}(\omega) = \delta_{ab} + \frac{4\pi}{\Omega} \sum_k w_k f
\sum_{\varepsilon_m > \varepsilon_n} (f_{nk} - f_{mk})\, \mathrm{Re}(r^a_{nm} r^b_{mn})
\left[\frac{1}{\varepsilon_{mn} - \omega} + \frac{1}{\varepsilon_{mn} + \omega}\right]
- \frac{\omega^2_{p,ab}}{\omega(\omega + i\gamma)},
$$

$$
\omega^2_{p,ab} = \frac{4\pi}{\Omega} \sum_k w_k f \sum_n
\left(-\frac{\partial f}{\partial \varepsilon}\right)_{nk} v^a_{nn} v^b_{nn},
$$

$\gamma$ being `damping`. The positions follow from the velocity,
$r_{nm} = -i\, v_{nm} / (\varepsilon_n - \varepsilon_m)$, whose elements hold the derivatives
of the kinetic energy and of the projectors of the pseudopotentials by the wave vector and, of
ultrasoft pseudopotentials and PAW datasets, those of the overlap and the dipoles of the
augmentation charges ([Tóbik and Dal Corso 2004](../reference/references.md#tobik2004)). Over
a degenerate set, $v^a v^b$ is the sum over its elements, which does not depend on the choice
of its bands.

The imaginary part is a line through points 0.01 eV apart. Without `sigma` each point is an
integral over the surfaces of constant $\varepsilon_{mn}$ in linear tetrahedra
([Blöchl et al. 1994](../reference/references.md#blochl1994), without their correction), with
$(f_n - f_m)\, v^a v^b$ linear in each of them, divided by $\omega^2$; the Fermi surface goes
the same way. The real part is the Kramers-Kronig integral of that line, exact for it. The
wave vectors that the operations of the crystal relate are solved once, and their tensors
turned.
