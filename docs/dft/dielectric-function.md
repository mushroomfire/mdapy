# Optical spectra

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

How does a crystal absorb, reflect and refract light? `dielectric_function` computes the
dielectric tensor ε(ω) at the photon energies you ask for. From it follow the refractive
index, the reflectivity, the absorption coefficient, the optical conductivity and the
energy-loss function.

The electrons are treated as independent. The function adds up their transitions between the
bands of a self-consistent calculation and, for a metal, the response of the free carriers.
It is a method of the `ElectronicStructure` that
[`electronic_structure(system, dft)`](electronic-structure.md) returns. If you need the
static tensor with the electrons responding to each other, or the Born effective charges,
use [`dielectric`](dielectric.md) instead.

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

![The dielectric function of silicon and the reflectivity of aluminum](images/optical-spectra.png)

*Left: ε(ω) of silicon with PBE. It is 13.5 at zero energy, and the absorption begins at
the direct gap. Right: the reflectivity of aluminum. Its free carriers reflect light up
to about 15 eV. The dip at 1.5 eV is the absorption between two parallel bands; its depth
depends on `sigma` and the [mesh](#the-mesh).*

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `energies` | 0.01 to 20 in steps of 0.01 | photon energies in eV, positive |
| `mesh` | at most 0.08 1/Å between neighbors | numbers of wave vectors along the reciprocal lattice vectors, one or three integers, for a mesh through Γ |
| `bands` | as many as `energies` and the temperature need | number of bands, from the lowest |
| `sigma` | none: linear tetrahedra | width in eV of the Gaussian that broadens each transition |
| `damping` | none | the energy ħ/τ in eV that describes how fast the free carriers of a metal lose their momentum. Required for a metal |
| `scissors` | 0 | energy in eV by which the empty bands of an insulator are shifted up |

The bands are occupied as at 0 K, whatever the `smearing` of the self-consistent
calculation. If the [`DFT`](hot-electrons.md) has an `electron_temperature`, they are
occupied as at this temperature. The chemical potential is chosen so that the number of
electrons is right on this mesh.

## Results

`dielectric_function` returns a `DielectricFunction`, whose arrays are read-only:

| Attribute | Type | Meaning |
|---|---|---|
| `energies` | (W,) float64 | photon energies, eV |
| `epsilon` | (W, 3, 3) complex128 | the dielectric tensor, from the transitions and the free carriers. A positive imaginary part means absorption |
| `epsilon_static` | (3, 3) float64 | the tensor at zero frequency from the transitions alone, as a sum over the mesh |
| `plasma_frequency` | (3, 3) float64 | ħ²ω<sub>p</sub>² of the free carriers, eV²; zero for an insulator |
| `mesh`, `bands` | (3,) int32, int32 | the mesh and the number of bands |
| `conductivity` | (W, 3, 3) complex128 | the optical conductivity, S/m |
| `energy_loss` | (W, 3) float64 | −Im 1/ε for a small momentum along x, y and z. For a finite momentum see [Energy loss](energy-loss.md) |
| `refractive_index` | (W, 3) complex128 | n + iκ for light polarized along x, y and z |
| `reflectivity` | (W, 3) float64 | the reflected fraction of the intensity at normal incidence from vacuum |
| `absorption` | (W, 3) float64 | the absorption coefficient for the intensity, 1/m |

The last three are defined only when x, y and z are principal axes of the tensor. If an
off-diagonal element is larger than 1e-3 of the diagonal, they raise `InvalidParameter`.
Rotate the crystal in this case.

You can use the results for a film heated by a laser in the [two-temperature
model](../simulation/two-temperature.md). At the photon energy of the laser, the film
absorbs the fraction 1 − `reflectivity` of the pulse over a depth of 1/`absorption`. With
`electron_temperature`, you get both values for hot electrons. For a strong field, and with
the response of the electrons to each other, use [TDDFT in real time](laser-pulses.md).

## The mesh

A spectrum needs a much denser mesh than an energy. The numbers below were computed with
`pbe_pw` at 400 eV, for silicon with a norm-conserving and for aluminum with an ultrasoft
pseudopotential.

**An insulator.** For silicon, `epsilon_static` has converged at 16 × 16 × 16. The
tetrahedra interpolate the energies between the points of the mesh. This puts the band
edges too high and the real part too low, by an error that falls roughly with the square
of the spacing. A Gaussian for each transition does not have this error:

| Mesh | 1/Å | `epsilon_static` | ε at zero, tetrahedra | ε at zero, `sigma=0.1` |
|---|---:|---:|---:|---:|
| 8 | 0.25 | 14.62 | 12.45 | 14.64 |
| 12 | 0.17 | 13.62 | 12.53 | 13.63 |
| 16 | 0.13 | 13.50 | 12.86 | 13.51 |
| 24 | 0.084 | 13.48 | 13.17 | 13.49 |
| 32 | 0.063 | 13.48 | 13.29 | 13.49 |
| 48 | 0.042 | 13.48 | 13.39 | 13.49 |

To compute the refractive index where the crystal is transparent, set `sigma`, and stay a
few `sigma` below the absorption edge, because the Gaussian tail of the edge absorbs too.
For the shape of the absorption, tetrahedra are better. Their spectrum, broadened by 0.1 eV
afterwards, differs from the one of a 48 × 48 × 48 mesh by up to 7 % of the peak at
24 × 24 × 24 and by 3 % at 32 × 32 × 32. With `sigma=0.1`, the differences are 14 % and 8 %.

**A metal.** The free carriers converge fast, but the transitions between bands do not. In
aluminum, two bands are parallel over whole faces of the Brillouin zone, about 1.5 eV
apart. This is why its absorption has a peak at this energy:

| Mesh | 1/Å | ħω<sub>p</sub>, eV | Im ε at 1.5 eV, tetrahedra | `sigma=0.1` | `sigma=0.2` |
|---|---:|---:|---:|---:|---:|
| 16 | 0.17 | 11.85 | 23.2 | 102.0 | 55.8 |
| 24 | 0.11 | 12.45 | 26.8 | 55.3 | 35.4 |
| 32 | 0.084 | 12.35 | 37.8 | 55.1 | 41.9 |
| 48 | 0.056 | 12.49 | 58.1 | 60.9 | 44.8 |
| 64 | 0.042 | 12.46 | 83.6 | 64.9 | 44.7 |
| 80 | 0.034 | 12.46 | 111.3 | 63.6 | 44.7 |
| 96 | 0.028 | 12.45 | 136.8 | 63.9 | 44.8 |

Im ε in this table contains only the transitions, without the free carriers.

- **The plasma frequency** is right to about 1 % on the default mesh. With electrons at
  10 000 K it converges sooner: 12.80 eV at 16 × 16 × 16 and 12.78 eV at 48 × 48 × 48.
- **With tetrahedra,** the peak at 1.5 eV never converges. It grows with every denser mesh.
- **With `sigma`,** the peak converges: from 48 × 48 × 48 on with 0.2 eV, and to 2 % from
  64 × 64 × 64 on with 0.1 eV. But its height depends on the width you choose. With half the
  width it is 1.4 times as high.

So choose a `sigma` that represents the broadening in the real metal, and raise `mesh` until
the part of the spectrum that you need no longer changes.

## The damping of a metal

The bands of a perfect crystal at rest do not tell how fast its carriers lose their
momentum. For a metal you therefore have to set `damping`; without it,
`dielectric_function` raises an error. These values are fits to spectra measured at room
temperature (Γ<sub>0</sub> in Table 2 of [Rakić et al.
1998](../reference/references.md#rakic1998)):

| Metal | `damping`, eV |
|---|---:|
| copper | 0.030 |
| aluminum | 0.047 |
| silver, nickel | 0.048 |
| gold | 0.053 |
| tungsten | 0.064 |
| platinum | 0.080 |

You can also compute it from the resistivity ρ, as ħ/τ = ħε<sub>0</sub>ω<sub>p</sub>²ρ.
The damping grows with the temperature of the atoms and, far above room temperature, with
that of the electrons. For hot metals you have to choose a value yourself, and at 1.5 eV
it strongly affects the absorption.

`damping` affects only the free carriers. MDAPY treats two bands as different however
close they are, down to 1e-5 eV. Closer bands count as degenerate and belong to the free
carriers. In the real metal, however, carriers scatter between bands that are closer
together than `damping`. If such bands lie at the Fermi level, for example where a small
potential opens a crossing, transitions and free carriers can no longer be separated.
Below a photon energy of a few times `damping`, the result then shows structure that a
measurement does not show.

## What independent electrons miss

- **The attraction between electron and hole.** Without it, the first strong peak of
  silicon, at 3.4 eV, is too weak. In crystals with a wide gap, such as
  MgO, LiF and diamond, the bound excitons below the gap are missing.
- **Local fields.** The electrons do not respond to each other's fields. The static limit
  is therefore a few per cent higher than the one of [`dielectric`](dielectric.md), which
  includes them.
- **The right gap.** LDA and GGA functionals make gaps too small, so the absorption begins
  at too low an energy and the static limit is too large. `scissors` shifts the empty
  bands up by a constant and leaves the matrix elements of the position between the bands
  unchanged, as proposed by [Levine and Allan
  (1989)](../reference/references.md#levine1989). The spectrum moves up without changing
  its shape, and the static limit falls. [`gw`](gw.md) computes the gap from which
  the constant follows.
- **Phonons.** Only transitions at the same wave vector are included, so silicon and diamond
  are transparent up to their direct gap.

For a slab, the tensor is that of the whole cell, including the vacuum.

## Errors

| Error | When |
|---|---|
| `InvalidParameter` | `energies`, `sigma`, `damping`, `mesh` or `bands` is not positive, or `scissors` is negative |
| `InvalidParameter` | a metal has no `damping`; `scissors` is used for a metal or with an `electron_temperature` |
| `InvalidParameter` | the bands are so flat that the tetrahedra miss more than 5 % of the transitions, for example for a molecule in a large cell. Set `sigma` |
| `InvalidParameter` | the calculator uses something that is not supported. The error names it before any band is solved: spinors (noncollinear `magmoms`, `spin_orbit` or `spin_spiral`), r2SCAN, HSE06, the [functionals of hot electrons](functionals.md#free-energies-for-hot-electrons), `hubbard` with ultrasoft pseudopotentials or PAW datasets, `constrain_moments`, `total_magnetization`, `excitation`, `charge` or `dipole_correction` |
| `CalculationFailed` | a band does not converge, or the `bands` you set do not reach the highest photon energy above the filled states |

Collinear spins are supported, and so is DFT+U with norm-conserving pseudopotentials.

## Definition

The dielectric tensor has the form of [Ehrenreich and Cohen
(1959)](../reference/references.md#ehrenreich1959). In hartree atomic units, $w_k$ are the
weights of the mesh, and $f$ is the number of electrons in a full band: 2 without spin,
and 1 with spin, where the sums also run over the spins. $f_{nk}$ are the Fermi-Dirac
occupations from 0 to 1, $\varepsilon_{mn} = \varepsilon_{mk} - \varepsilon_{nk}$, and
$\Omega$ is the volume of the cell:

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

where $\gamma$ is `damping`. The matrix elements of the position follow from those of the
velocity, $r_{nm} = -i\, v_{nm} / (\varepsilon_n - \varepsilon_m)$. The velocity contains
the derivatives of the kinetic energy and of the projectors of the pseudopotentials with
respect to the wave vector. With ultrasoft pseudopotentials and PAW datasets, it also
contains the derivatives of the overlap and the dipoles of the augmentation charges
([Tóbik and Dal Corso 2004](../reference/references.md#tobik2004)). For degenerate bands,
$v^a v^b$ is the sum over all their matrix elements, which does not depend on how the
bands are chosen.

The imaginary part is computed at points 0.01 eV apart and is linear between them. Without
`sigma`, each point is an integral over the surfaces of constant $\varepsilon_{mn}$ in
linear tetrahedra ([Blöchl et al. 1994](../reference/references.md#blochl1994), without
their correction). In each tetrahedron, $(f_n - f_m)\, v^a v^b$ is linear, and the
integral is divided by $\omega^2$. The integral over the Fermi surface is computed in the
same way. The real part is the exact Kramers-Kronig integral of the piecewise linear
imaginary part. Of wave vectors that are equivalent by symmetry, only one is solved, and
its tensor is rotated to the others.
