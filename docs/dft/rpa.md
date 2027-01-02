# Exact exchange and RPA energies

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#exact-exchange-and-rpa-energies)</p>

LDA and GGA functionals compute exchange and correlation from the density at each point. They
miss the attraction between electrons that are far apart, which holds layers and noble gases
together, and PBE makes most lattice constants about 1 % too long. `rpa` computes the two
parts from the bands instead: the exchange exactly, and the correlation in the random-phase
approximation (RPA), which contains this long-range attraction. It costs far more than PBE and
suits small cells, as a check of cheaper functionals or as a better energy where they fail.

The example computes the lattice constant of silicon from seven volumes:

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell

lattice = 5.45 * np.linspace(0.97, 1.03, 7)  # Å
dft = DFT(500.0, kpoints=(8, 8, 8), smearing="fixed")
results = []
for a in lattice:
    silicon = primitive_cell(build_crystal("diamond", a, elements="Si"))
    results.append(electronic_structure(silicon, dft).rpa(mesh=4))

energies = np.array([r.energy for r in results])  # eV per cell
# the minimum of a cubic polynomial in a^-2, the form of Birch and Murnaghan
x = lattice**-2.0
curve = np.polynomial.Polynomial.fit(x, energies, 3)
minima = curve.deriv().roots().real
x0 = minima[curve.deriv(2)(minima) > 0][0]
x0**-0.5  # 5.405 Å
```

![Energy of silicon against its lattice constant](images/rpa-silicon.png)

*Energy of silicon with PBE, with exact exchange alone and with exact exchange and RPA
correlation, each relative to its minimum. Dashed: the lattice constant measured, corrected for
the zero-point motion. The seven volumes took 2 minutes on one V100.*

`rpa` is a method of the `ElectronicStructure` that
[`electronic_structure(system, dft)`](electronic-structure.md) returns. The density and the
bands stay those of the self-consistent field, PBE in the example; only the energy is replaced.
This is often written (EXX+RPA)@PBE.

## What the energies are good for

Compare energies of crystals with the same atoms: lattice constants and bulk moduli, the
order of phases, the distance of layers, the energy of a defect in a small cell. MDAPY does not compute
single atoms in RPA yet, so it gives no cohesive energies.

For four crystals this gives the following lattice constants in Å. The published values are
those of [Harl, Schimka and Kresse (2010)](../reference/references.md#harl2010), who used PAW
with exact exchange between valence and core electrons; the measured ones are corrected for the
zero-point motion, also by them. For aluminum, the lattice constant with exact exchange alone
still falls by 0.01 Å from a mesh of 6 to one of 10, so it is left out:

| | PBE | exact exchange alone | published | with RPA | published | measured |
|---|---:|---:|---:|---:|---:|---:|
| C | 3.573 | 3.545 | 3.540 | **3.573** | 3.572 | 3.553 |
| Si | 5.469 | 5.462 | 5.482 | **5.405** | 5.432 | 5.421 |
| LiF | 4.061 | 4.006 | 3.991 | **3.998** | 3.998 | 3.972 |
| Al | 4.036 | – | 4.104 | **4.002** | 4.037 | 4.018 |
| Al with 2s2p | 4.043 | – | – | **4.034** | 4.033 | 4.018 |

The last row, with a mesh of 6, has the 2s and 2p electrons of aluminum in the valence too, 11
electrons instead of 3. With them the lattice constant agrees with the published one; without them it is 0.9 %
too short. So the missing states in the pseudopotential cause this difference, and not the method:
the [energies agree with ABINIT](verification.md#exact-exchange-and-rpa-energies) for the same
pseudopotential and settings. Silicon comes out 0.5 % shorter than published. Its core has
the same 2s and 2p states, which suggests the same cause, but this was not tested. See [Core electrons](#core-electrons).

The atoms do not get forces or a stress from RPA. Relax them with the functional of the
self-consistent field, and compare the energies of a few volumes or distances.

## Parameters

`rpa(mesh=None, *, exchange_mesh=None, cutoff=None, frequencies=16)`

| Parameter | Default | Meaning |
|---|---|---|
| `mesh` | that of the self-consistent field | numbers of wave vectors along the reciprocal lattice vectors, one number or three. The mesh always contains Γ |
| `exchange_mesh` | twice `mesh` | the same for the exact exchange of an insulator, which converges more slowly but costs little. A metal uses `mesh` for both and refuses this parameter |
| `cutoff` | half of `encut` | the largest kinetic energy in eV of the plane waves of the response, at most two thirds of `encut` |
| `frequencies` | 16 | the number of imaginary frequencies |

**The mesh** decides most of the error. For insulators, 4 × 4 × 4 wave vectors are enough for the lattice constant of
a cell with two atoms: for silicon, 6 × 6 × 6 change it by less than 0.001 Å, although they
change the energy by 0.06 eV. So use the same mesh for all energies that you compare. A
metal needs more. For aluminum, meshes of 6 and 10 along each direction give 4.001 and 4.002 Å, while
the energy of the two differs by 9 meV.

**The cutoff.** The correlation energy converges very slowly with `cutoff`. Therefore MDAPY
computes it with eight cutoffs, from 65 % to 100 % of `cutoff`, and takes the limit.
`error` tells how much this limit changes if only the upper half of them is used. To test it
further, increase `encut`, which also increases the default of `cutoff`.

**The frequencies.** The default is enough for all crystals tested here. Semimetals and
semiconductors with a gap far below 0.1 eV may need more.

**The smearing.** For a metal use `"fermi-dirac"` or `"gaussian"` with a small `sigma`. With a
smearing, `energy` is extrapolated to no smearing, while `DFT` gives the free energy of the
electrons. The two differ by half of `entropy_term`: `energy + entropy_term / 2` is what
belongs to the free energy of `DFT`. For an insulator with `smearing="fixed"` there is no
difference. The extrapolation makes the results depend less on `sigma`. From 0.05 to 0.3 eV the
lattice constant of aluminum changes by 0.003 Å with it and by 0.010 Å without.

## Results

`rpa` returns an `RPAEnergy`. The energies are in eV per cell:

| Attribute | Type | Meaning |
|---|---|---|
| `energy` | float64 | the energy with exact exchange and RPA correlation, [extrapolated to no smearing](#parameters) |
| `error` | float64 | the uncertainty of `correlation` from the cutoff of the response. It contains nothing of the mesh or of `encut` |
| `exchange` | float64 | the exact exchange of the valence electrons |
| `correlation` | float64 | their correlation energy. For a metal it contains the long-wave part of both |
| `semilocal` | float64 | the exchange-correlation energy of the functional that the two replace |
| `entropy_term` | float64 | −TS of the electrons in the self-consistent field, zero with `smearing="fixed"` |
| `cutoffs`, `correlations` | (8,) float64 | the cutoffs in eV and the correlation energy with each |
| `frequencies` | (F,) float64 | the imaginary frequencies, eV |
| `dielectric` | (F, 3, 3) float64 | the dielectric tensor at each of them from the transitions between bands, with local fields |
| `plasma_frequency` | (3, 3) float64 | the squared plasma frequency of the free electrons, eV²; zero for an insulator |
| `mesh`, `exchange_mesh` | (3,) int32 | the meshes used |
| `bands` | int32 | the number of bands, as many as plane waves |

`energy - correlation` is the energy with exact exchange alone.

## Core electrons

A pseudopotential contains only the valence electrons, so exact exchange and RPA act on these.
What the functional gives for the overlap of valence and core electrons stays in the energy.
This is less accurate for elements whose filled shells lie close to the valence electrons. For
aluminum, a pseudopotential with the 2s and 2p states makes the lattice constant with RPA 0.033 Å
longer, and only 0.007 Å with PBE. So for the third row, and for other elements
with such shells, compare with a pseudopotential that contains these semicore states, such as
`Al_ONCV_PBE-1.0.upf` of SG15, and give it with `pseudopotentials`.

These states are costly. Aluminum with 11 electrons needed an `encut` of 1600 eV and
about 20 minutes for each volume on one V100 with a mesh of 6, where 3 electrons and 500 eV take 10 s. Their correlation
energy is not converged with the cutoff: `error` is 0.19 eV. This hardly changes with the
volume, by 1 meV here, as long as `encut` and `cutoff` are the same in eV for all of them.
Do not scale them with the volume.

## Cost

`rpa` computes as many bands as there are plane waves. The time grows with the fourth power of
the number of atoms and about linearly with the number of wave vectors of `mesh` times the
number of those that symmetry leaves. On one V100, silicon with an `encut` of 500 eV takes about 20 s with
a mesh of 4 along each direction and 2 minutes with 6, LiF with 1250 eV 1 minute with 4, and aluminum with 500 eV
2 minutes with 10.

With a calculator that has a [`comm`](gpus.md#many-gpus), the processes share the wave vectors
and the frequencies. If a cell does not fit in the memory of the GPU, `rpa` says so before it
starts, with the memory it needs.

## What it works with

`rpa` works for insulators and metals, without spin or with collinear spins, with
norm-conserving pseudopotentials and LDA or GGA functionals. The following are not supported
yet and raise an `InvalidParameter` before anything is computed:

- ultrasoft pseudopotentials and PAW datasets;
- spinors, that is noncollinear `magmoms`, `spin_orbit` or `spin_spiral`;
- r2SCAN, HSE06, DFT+U (`hubbard`) and an `electron_temperature`;
- `constrain_moments`, `total_magnetization`, `excitation`, `charge` and
  `dipole_correction`.

## Errors

| Exception | When |
|---|---|
| `InvalidParameter` | `mesh`, `exchange_mesh`, `cutoff` or `frequencies` is not positive; `cutoff` is above two thirds of `encut` |
| `InvalidParameter` | a metal with `exchange_mesh`, or with the smearing of Methfessel and Paxton or of Marzari and Vanderbilt, whose occupations rise and fall with the energy |
| `InvalidParameter` | `smearing="fixed"` and the bands have no gap on `mesh` |
| `InvalidParameter` | a setting that is [not supported](#what-it-works-with), or a cell that does not fit in the memory |

## Definition

In hartree atomic units, with $\Omega$ the volume of the cell, $N_k$ the number of wave
vectors, $f$ the occupation of a band from 0 to 1, and for electrons without spin

$$
\rho_{nn'}(\mathbf G) = \langle n\mathbf k | e^{-i(\mathbf q + \mathbf G)\cdot\mathbf r} |
n'\,\mathbf k + \mathbf q\rangle ,
\qquad
\Delta = \varepsilon_{n'\mathbf k + \mathbf q} - \varepsilon_{n\mathbf k} ,
$$

the response of the independent electrons at the imaginary frequency $i\omega$, multiplied on
both sides with the square root of the Coulomb interaction, is

$$
X_{\mathbf G\mathbf G'}(\mathbf q, i\omega) = \frac{4}{N_k\Omega} \sum_{\mathbf k nn'} f_{n\mathbf k}
\frac{\Delta}{\Delta^2 + \omega^2}\,
\frac{4\pi\,\rho_{nn'}(\mathbf G)\,\rho^*_{nn'}(\mathbf G')}{|\mathbf q + \mathbf G|\,|\mathbf q + \mathbf G'|} .
$$

The correlation and the exchange energy of the cell are

$$
E_c = \frac{1}{N_k}\sum_{\mathbf q} \int_0^\infty \frac{d\omega}{2\pi}
\left[\ln\det(1 + X) - \mathrm{tr}\, X\right] ,
\qquad
E_x = -\frac{1}{N_k^2\,\Omega}\sum_{\mathbf q\mathbf k} \sum_{nn'} \min(f_{n\mathbf k}, f_{n'\mathbf k + \mathbf q})
\sum_{\mathbf G} \frac{4\pi}{|\mathbf q + \mathbf G|^2}\, |\rho_{nn'}(\mathbf G)|^2 ,
$$

and the energy is $E - E_{xc}[n] + E_x + E_c$, with $E$ the energy of the self-consistent
field and $n$ the density of the valence electrons
([Harl, Schimka and Kresse 2010](../reference/references.md#harl2010)). With
spins, each spin has its own sums and half of the prefactors.

**Partly filled bands.** In a metal some occupations lie between 0 and 1. The exchange then
contains the smaller of the two occupations, $\min(f, f')$, and not their product. This is what
remains of Eq. (12) of Harl, Schimka and Kresse after the integral over the frequency, and it is
the exchange that belongs to the correlation formula above. They found that the product makes the
energy depend strongly on the smearing and gives jumps in the curve of energy against
volume. For aluminum with a smearing of 0.15 eV, the product raises
the energy by 52 to 63 meV and the lattice constant by 0.012 Å.

**The limit of long waves.** At $\mathbf q = 0$ the Coulomb interaction diverges.

- *Insulators.* The exchange takes the Coulomb interaction cut off at the radius of a sphere with
  the volume of all $N_k$ cells
  ([Spencer and Alavi 2008](../reference/references.md#spencer2008)). The correlation at
  $\mathbf q = 0$ follows from the dielectric tensor, averaged over the directions of
  $\mathbf q$.
- *Metals.* The two divergences cancel in the sum of exchange and correlation. What remains is
  half the plasma frequency of the electrons. MDAPY takes the strength of the free
  electrons from a sum rule: the second derivatives of the bands with respect to the wave vector, less what the transitions
  between the bands account for. Thus both together do not jump where a band crosses the Fermi level.

**The limit of the cutoff.** The lost correlation energy falls as $E^{-3/2}$ with a cutoff $E$.
MDAPY fits a straight line not in this power but in the sum of $|\mathbf q + \mathbf G|^{-6}$
over the plane waves left out, which has the same limit and counts the real number of plane
waves of the crystal. A smooth window over the last fifth of the cutoff
removes the steps of this number.

**The frequencies** are Gauss-Legendre points of $x$ in $\omega = s\,x/(1 - x)$. For an insulator, $s$
is the value with the smallest error for the transitions between the gap and the largest
difference of the bands.
