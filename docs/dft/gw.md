# Quasiparticle energies with GW

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#quasiparticle-energies-with-gw)</p>

LDA and GGA functionals make the band gaps of semiconductors and insulators much too small: PBE
finds 0.6 eV for silicon, where experiments find 1.2 eV. The reason is that their bands are not
meant to be the energies at which a crystal gives up or takes an electron. `gw` computes these
energies, the quasiparticle energies. It replaces the exchange and correlation potential in each
state by a self-energy: the exact exchange, and the response of all other electrons to the electron
that was added or removed, screened by the crystal itself.

Use it for the gap and the bands of a crystal with a gap. Cells of up to about 16 light atoms are practical with a mesh, and of
64 atoms of silicon with Γ alone. It does not work for metals, and it is not meant for
[molecules and slabs](#what-it-works-with). If you need energies, forces or structures, stay with the
functional.

The example computes the gap of silicon and its bands along a path:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell
from mdapy.visualization import plot

silicon = primitive_cell(build_crystal("diamond", 5.431, elements="Si"))
dft = DFT(400.0, kpoints=(6, 6, 6), smearing="fixed")
structure = electronic_structure(silicon, dft)

result = structure.gw()
result.direct_gap  # 3.267 eV, at Γ; PBE gives 2.553
result.energies[0, 0] - result.kohn_sham[0, 0]  # the corrections at Γ, eV

bands = structure.gw_band_structure("fcc")
plot.quasiparticle_bands(bands)
```

![Bands of silicon with PBE in gray and with GW in blue along the path of the fcc lattice](images/gw-bands.png)

*Bands of silicon with PBE (gray) and with GW (blue), each relative to its highest occupied state. GW moves the
empty bands up by about 0.7 eV and hardly changes their shape. On one V100, `gw` took 3 minutes and the
66 wave vectors of the path 8 minutes.*

`gw` is a method of the `ElectronicStructure` that
[`electronic_structure(system, dft)`](electronic-structure.md) returns. It starts from the bands of
the self-consistent field, PBE in the example, and corrects each of them once. This is called
G<sub>0</sub>W<sub>0</sub>@PBE. The states themselves do not change.

## The gap of a crystal { #the-gap-of-a-crystal }

`gap` and `direct_gap` are the smallest gaps among the wave vectors that `gw` computed. By default these are the ones of
`mesh`, and the edge of a band may lie between them. In silicon the lowest empty
state is at 84 % of the way from Γ to X. Find the edges with the bands of the functional, which cost little, and
give them to `gw`:

<!-- skip-test -->
```python
import numpy as np

# the line from Γ to X = (0.5, 0, 0) in this cell; the highest occupied state is at Γ
line = np.linspace(0, 0.5, 101)[:, None] * [1, 0, 0]
bands = structure.energies(line, bands=8)[0]
edge = line[bands[:, 4].argmin()]  # (0.42, 0, 0)

structure.gw([[0, 0, 0], edge], bands=[3, 4]).gap  # 1.234 eV; PBE gives 0.568
```

## Bands along a path

`kpoints` can be any wave vectors. Those that are not on `mesh` are not interpolated. `gw` solves for all bands at each
wave vector that the mesh connects with them, and takes only the response from the mesh.

`gw_band_structure` does this along a path, as in the first example. It takes the same paths as
[`band_structure`](bands.md), a lattice by name or your own lines, and computes a wave vector only once if
the path meets it twice. `points` is the number of wave vectors on each line. With the default of 11 the curves have small corners where bands cross.

`plot.quasiparticle_bands(result, ax=None, color=None)` draws the result over the bands of the functional.

## Which files to use { #pseudopotentials }

The pseudopotential matters more than for other properties, because GW treats the electrons of the
core with the functional. Two rules help you to choose the files:

- **Complete shells.** If a pseudopotential has d or f electrons, it must also have the s and p
  electrons of the same shell, for example 3s, 3p and 3d of gallium. Otherwise the large exchange
  between them is lost and the d states move in the wrong direction. With the *standard* files of PseudoDojo, the 3d states
  of GaAs move up by 2.7 eV, and with complete shells they move down by 1.9 eV.
  [Rohlfing, Krüger and Pollmann (1995)](../reference/references.md#rohlfing1995) found the same for the 4d states of cadmium in CdS: up by 2.2 eV
  with 4d alone, and down by 0.7 eV with 4s and 4p as well. MDAPY refuses a file
  with an incomplete shell. This concerns the *standard* files of Ga, Ge, As, Se, In, Sn, Sb, Te, Tl, Pb, Bi and Po. Take those of the *stringent* table of
  [PseudoDojo](http://www.pseudo-dojo.org) instead. They need an `encut` of about 1600 eV for Ga and As. For Br, I, Hf and Ta both tables
  have incomplete shells.
- **The same functional.** The files should belong to the functional of `DFT`, as for every calculation.

## Parameters

`gw(kpoints=None, bands=None, *, mesh=None, cutoff=None)`

`gw_band_structure(path, *, points=11, bands=None, mesh=None, cutoff=None)`

| Parameter | Default | Meaning |
|---|---|---|
| `kpoints` | all wave vectors of `mesh` that symmetry does not relate | (K, 3) or (3,), fractions of the reciprocal lattice vectors, on `mesh` or not |
| `path` | | a lattice by name, such as `"fcc"`, or lines of special points, as in [`band_structure`](bands.md) |
| `points` | 11 | the number of wave vectors on each line of the path, with its ends |
| `bands` | the four highest occupied and the four lowest empty bands | the first and the last band, counted from 0 |
| `mesh` | that of the self-consistent field | numbers of wave vectors along the reciprocal lattice vectors, one number or three. The mesh always contains Γ |
| `cutoff` | half of `encut` | the largest kinetic energy in eV of the plane waves of the response, at most two thirds of `encut` |

There is no number of bands for the sums and no frequency mesh to choose. `gw` always uses all bands that the plane
waves have, as the two must grow together. With too few bands, the energies seem to converge with the cutoff although
they are still wrong. [Shih et al. (2010)](../reference/references.md#shih2010) showed this for zinc oxide, where earlier calculations had used
about 200 bands and about 3000 were needed.

**The mesh.** A mesh of 4 × 4 × 4 is a good start for a cell with two atoms. With one of 6 the direct gap of silicon changes by 0.004 eV and
that of diamond by 0.06 eV. Away from Γ silicon needs more: at a general wave vector the correction of the gap changes
by 0.05 eV from a mesh of 4 to one of 6, and by 0.01 eV from there to 8. Larger cells need proportionally fewer wave vectors. Some crystals need more: in zinc oxide, the
correction of the gap at Γ is 0.58 eV with a mesh of 4 and 0.88 eV with one of 6. A small `renormalization` is a sign of this, see
[below](#doubtful-energies). [Rangel et al. (2020)](../reference/references.md#rangel2020) describe how the self-energy of this crystal behaves on a coarse mesh.

**The cutoffs.** The energies converge very slowly with `cutoff`. Therefore `gw` computes them with eight
cutoffs, from 65 % to 100 % of `cutoff`, and takes the limit. `errors` tells how much this
limit changes if only the upper half of them is used. To test the calculation, increase
`encut`, which also increases the default of `cutoff`. The gap at Γ changes by 0.017 eV for silicon from
300 to 600 eV, by 0.008 eV for diamond from 800 to 1600 eV, by 0.025 eV for MgO in the same range and by 0.05 eV for GaAs with 3d electrons from 1200
to 2000 eV. These [changes](verification.md#quasiparticle-energies-with-gw) are up to three times as large as `errors`. A single state can
change more, in MgO by 0.07 eV or four times its `errors`.

## Results

`gw` returns a `QuasiparticleEnergies`. S is the number of spins, K that of the wave vectors and B that
of the bands computed. Energies are in eV:

| Attribute | Type | Meaning |
|---|---|---|
| `energies` | (S, K, B) float64 | the quasiparticle energies, relative to `fermi` |
| `errors` | (S, K, B) float64 | their uncertainty from the limit of the cutoff alone. It contains nothing of the mesh, of `encut`, of the pseudopotentials or of the GW approximation |
| `kohn_sham` | (S, K, B) float64 | the energies of the bands of the functional, relative to `fermi` |
| `exchange` | (S, K, B) float64 | the exact exchange |
| `correlation` | (S, K, B) float64 | the correlation part of the self-energy at `energies` |
| `semilocal` | (S, K, B) float64 | the exchange and correlation potential that the two replace. `energies = kohn_sham + exchange + correlation - semilocal` |
| `renormalization` | (S, K, B) float64 | Z, the share of the electron that stays in the quasiparticle, 0.6 to 0.85 for most states near the gap |
| `doubtful` | (S, K, B) bool | the energies that you should [look at](#doubtful-energies) |
| `gap`, `direct_gap` | float64 | the smallest gap among the wave vectors and bands computed, and the smallest at one wave vector |
| `kpoints` | (K, 3) float64 | the wave vectors |
| `bands`, `occupied` | (2,), (S,) int32 | the first and the last band, and the number of occupied bands |
| `fermi` | float64 | the zero of the energies, the same as that of `ElectronicStructure` |
| `dielectric` | (3, 3) float64 | the static dielectric tensor of the electrons in the random-phase approximation |
| `mesh`, `cutoffs` | (3,) int32, (8,) float64 | the mesh and the cutoffs in eV |

`self_energy(kpoint, band, spin=0)` returns the correlation part of a state as two arrays, energies and values,
from at least 4 eV below the energy of its band to at least 4 eV above it. `kpoint` is an index among
`kpoints`, and `band` is the number of the band, counted from 0, as in `bands`.

`gw_band_structure` returns a `QuasiparticleBandStructure`. It has all of this and also

| Attribute | Type | Meaning |
|---|---|---|
| `distances` | (K,) float64 | the distance along the path in 1/Å |
| `labels` | tuple of (float64, str) | the distance and the label of each special point |

**Zero of the energies.** Differences between states have a meaning, in one crystal and between spins. The distance to the
vacuum is not known in a crystal without a surface.

### Doubtful energies

The quasiparticle energy is where the energy of an electron and its self-energy agree. Usually there is exactly one such
energy and `renormalization` is about 0.75. `gw` marks an energy as `doubtful` if
`renormalization` is below 0.6, if several energies solve the equation, or if none does within the
range of `self_energy`. It then takes the solution with the largest `renormalization`, or continues the self-energy as a line
if there is none. For bands beside the gap, and when there is no solution, it also warns.

Beside the gap this is mostly a sign that the mesh is too coarse, so repeat the
calculation with a finer one. In zinc oxide, `renormalization` is 0.56 to 0.62 with a mesh of 4 and 0.67 to
0.77 with one of 6. States more than about 10 eV from the gap are often doubtful, and with good reason: an electron there
excites the plasmon of the crystal and no longer has one sharp energy. Their energies depend on the details of the
calculation, by 0.03 eV for the lowest band of silicon and by 0.1 eV for the 2s states of oxygen in MgO.

## How good the energies are

The direct gap at Γ and the gaps to the lowest empty states at L and X, in eV, compared with those of
[Klimeš, Kaltak and Kresse (2014)](../reference/references.md#klimes2014), who used the same approximation with PAW and a mesh
of 6 as well:

| | Γ, MDAPY | published | L, MDAPY | published | X, MDAPY | published |
|---|---:|---:|---:|---:|---:|---:|
| C | **7.50** | 7.43 | **10.47** | 10.38 | **6.25** | 6.23 |
| SiC | **7.24** | 7.35 | **6.53** | 6.62 | **2.37** | 2.42 |
| Si | **3.27** | 3.25 | **2.22** | 2.14 | **1.38** | 1.28 |
| MgO | **7.33** | 7.55 | **10.73** | 10.80 | **11.93** | 11.82 |

Most values agree within 0.1 eV, and the largest difference is 0.22 eV, for MgO at Γ. Near the gap, MDAPY agrees to 0.01 to 0.02 eV
[with ABINIT](verification.md#quasiparticle-energies-with-gw) when both use the same pseudopotential and settings. The published calculation used other
pseudopotentials and another way to the limit of the cutoff. Which of them causes the differences is not known.

GW gaps depend on the functional of the bands. Starting from PBE, they are mostly within a few tenths of an eV of the measured ones
for crystals bound by s and p electrons, and too small by more than that for zinc oxide and others with flat d bands. For 75 crystals of many kinds,
[van Setten et al. (2017)](../reference/references.md#vansetten2017) found gaps that are on average 0.18 eV below those measured at room temperature, with a
standard deviation of 0.63 eV. They also started from PBE, but used a plasmon-pole model for the frequencies. GW gaps do not contain three
effects: the motion of the atoms, which makes the measured gap of diamond about 0.4 eV smaller
([Klimeš, Kaltak and Kresse 2014](../reference/references.md#klimes2014)), excitons, which let the absorption of light begin below the gap, and
spin-orbit coupling. [Golze, Dvorak and Rinke (2019)](../reference/references.md#golze2019) explain the method and its
variants.

## Cost

The time grows with the fourth power of the number of atoms. It grows linearly with the number of wave vectors of
`mesh` times the number of those that symmetry leaves, and with the number of states computed.
With the default bands and all wave vectors that symmetry leaves:

| Crystal | atoms | `encut`, eV | `mesh` | V100 | MI250X, one of its two halves |
|---|---:|---:|---:|---:|---:|
| Si | 2 | 300 | 4 | 15 s | 12 s |
| Si | 16 | 300 | 2 | 6.5 min | 3 min |
| C | 2 | 800 | 4 | 22 s | 16 s |
| C | 16 | 800 | 2 | 13 min | 5.5 min |
| GaAs with 3s3p3d, at Γ and X | 2 | 1200 | 2 | 8 min | 3.5 min |

**Γ alone.** In a large cell, `kpoints=(1, 1, 1)` in `DFT` or `mesh=1` may be enough. If the mesh and `kpoints` are Γ alone,
the bands are real functions. `gw` then computes in real arithmetic, in half of the memory and, on a V100,
in less than half of the time, with the same energies. Silicon with the two highest occupied and the two lowest empty bands needs:

| atoms | `encut`, eV | V100 | MI250X, one of its two halves | memory |
|---:|---:|---:|---:|---:|
| 16 | 300 | 9 s | 6 s | 2.7 GB |
| 32 | 300 | 1.5 min | 50 s | 9.3 GB |
| 64 | 200 | 3.6 min | 2 min | 11 GB |

**Wave vectors off the mesh** need more bands, and these must be solved. For silicon with 300 eV and a mesh of 4, a path
of 30 wave vectors takes 30 s on a V100 and one of 66 takes 60 s. If the bands do not all fit in the memory, `gw` solves them again whenever it
needs them, which takes longer.

Crystals with 3d states are much more expensive, because they need a high cutoff and have many electrons. GaAs with two atoms, 1600 eV and a mesh of 2 needs
18 GB of GPU memory, and a cell with 16 atoms is out of reach.

If a cell does not fit in the memory of the GPU, `gw` says so before it starts. With a calculator that
has a [`comm`](gpus.md#many-gpus), the processes share the wave vectors.

## What it works with

`gw` works for crystals with a gap, without spin or with collinear spins, with norm-conserving
pseudopotentials and LDA or GGA functionals. The following are not supported and raise an `InvalidParameter`
before anything is computed:

- metals, and crystals that have no gap with the functional, such as germanium with PBE;
- ultrasoft pseudopotentials and PAW datasets, and pseudopotentials with an
  [incomplete shell](#pseudopotentials);
- spinors, that is noncollinear `magmoms`, `spin_orbit` or `spin_spiral`;
- r2SCAN, HSE06, DFT+U (`hubbard`) and an `electron_temperature`;
- `constrain_moments`, `total_magnetization`, `excitation`, `charge` and `dipole_correction`.

Molecules, slabs and sheets run, but their energies converge very slowly with the vacuum, because the electrons of the
repeated images screen each other. Do not use `gw` for them.

## Errors

| Exception | When |
|---|---|
| `InvalidParameter` | `kpoints` are not (K, 3) wave vectors; the path is not one that [`band_structure`](bands.md) takes, or `points` is below 2; `bands` are not two numbers between 0 and the number of plane waves; `mesh` or `cutoff` is not positive; `cutoff` is above two thirds of `encut` |
| `InvalidParameter` | `self_energy` is asked for a state that was not computed |
| `InvalidParameter` | the bands have no gap on `mesh` or at the wave vectors that it connects with `kpoints` |
| `InvalidParameter` | a setting or a pseudopotential that is [not supported](#what-it-works-with), or a cell that does not fit in the memory |

## Definition

In hartree atomic units, for a state $n$ at $\mathbf k$ with the energy $\varepsilon$, the
quasiparticle energy $E$ solves

$$
E = \varepsilon + \Sigma_x + \Sigma_c(E) - \langle v_{xc} \rangle .
$$

$v_{xc}$ is the potential of the density of the valence electrons alone, because $\Sigma_x$ and $\Sigma_c$ also act
between these only. With $N_k$ wave vectors in a cell of volume $\Omega$, and for each band $m$ at $\mathbf k + \mathbf q$ the vector

$$
w_{\mathbf G} = \frac{\sqrt{4\pi}}{|\mathbf q + \mathbf G|}\,
\langle n\mathbf k | e^{-i(\mathbf q + \mathbf G)\cdot\mathbf r} | m\,\mathbf k + \mathbf q\rangle ,
\qquad
M_m(z) = \frac{1}{N_k\Omega}\, w^\dagger\left[\epsilon^{-1}(\mathbf q, z) - 1\right] w ,
$$

the exchange is $-\sum_{\mathbf q m} |w|^2/(N_k\Omega)$ over the occupied $m$, and the correlation part is

$$
\Sigma_c(E) = -\frac{1}{\pi}\int_0^\infty\! d\omega \sum_{\mathbf q m} M_m(i\omega)\,\frac{x}{x^2 + \omega^2}
+ \sum_{\mathbf q m} s_m\, M_m(|x|) ,
\qquad x = E - \varepsilon_m .
$$

$\epsilon = 1 + X$ is the dielectric matrix of the [RPA](rpa.md#definition). $s_m$ is 1 for an empty band below $E$, −1 for an
occupied band above $E$, and 0 for all others. This form of the self-energy is called contour deformation. It is exact, so there is no model of the
frequencies such as a plasmon pole. At the edges of the gap all $s_m$ are zero and only imaginary
frequencies are needed.

**The frequencies.** The integral uses 16 points. For states deeper in the bands, $\epsilon$ is also computed just
above the real axis, in steps from 0.25 eV.

**The limit of long waves.** At $\mathbf q = 0$ the Coulomb interaction diverges. MDAPY takes the difference between the integral
over $\mathbf q$ and the sum over the mesh, as for the lattice of charges in
Ewald's sum, with the dielectric tensor as the metric of space. The rest of the
response at $\mathbf q = 0$ is averaged over the directions of $\mathbf q$
([Freysoldt et al. 2007](../reference/references.md#freysoldt2007)). So the energies are right for an anisotropic crystal in any orientation.

**The limit of the cutoff.** The energies approach their limit as one over the number of plane waves of the response, if all bands are
included ([Klimeš, Kaltak and Kresse 2014](../reference/references.md#klimes2014)). MDAPY uses the fit of
[`rpa`](rpa.md#definition), which has the same limit.
