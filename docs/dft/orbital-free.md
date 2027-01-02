# Orbital-free DFT

<p class="runs-on" markdown>**Runs on** the processor or a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#orbital-free-dft)</p>

Kohn-Sham DFT computes an orbital for every electron, and its time grows with the cube of
the number of atoms. Orbital-free DFT keeps only the density of the electrons. Its time
and memory grow in proportion to the atoms, so that thousands of atoms fit on a
workstation and there are no k-points to converge.

The price is the kinetic energy, which must now be a functional of the density as well.
The known ones are good for a few simple metals and poor for most other materials. Read
[what each functional is good for](#what-each-functional-is-good-for) before you trust a
number.

`OrbitalFreeDFT` is a [calculator](../simulation/potentials/calculators.md), so relaxations,
molecular dynamics and elastic constants use it like any potential. The example computes
a crystal of aluminum, then melts 256 atoms and averages the radial distribution function
of the liquid at 1000 K. It takes four minutes on six threads of an Apple M5. The file of
the [pseudopotential](#pseudopotentials) is one that you download:

<!-- skip-test -->
```python
import numpy as np

from mdapy.analysis import RadialDistributionFunction
from mdapy.build import build_crystal
from mdapy.calculators import OrbitalFreeDFT
from mdapy.simulation import MolecularDynamics
from mdapy.visualization import plot

calculator = OrbitalFreeDFT(600.0, pseudopotentials={"Al": "al.lda.lps"})

crystal = build_crystal("fcc", 4.05, elements="Al")
result = calculator.compute(crystal, ("energy", "forces", "virial"))
result.energy / len(crystal)  # -57.898 eV per atom
result.stress[0, 0]  # 3.68 GPa: the lattice constant is 3.985 Å

liquid = build_crystal("fcc", 4.23, elements="Al", repeat=(4, 4, 4))
with MolecularDynamics(liquid, calculator, timestep=0.002) as md:
    md.velocities(6000.0, seed=1)
    md.run(1000, ensemble="nvt", temperature=3000.0)
    md.run(1500, ensemble="nvt", temperature=(3000.0, 1000.0))
    md.run(3000, ensemble="nvt", temperature=1000.0, save_every=20)
    frames = md.frames

rdf = RadialDistributionFunction(cutoff=8.0, bins=160)
shells = [rdf.compute(frame) for frame in frames]
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(shells[0].r, np.mean([s.g for s in shells], axis=0))
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("g(r)")
    plot.save(fig, "images/orbital-free-aluminium", formats=("png",))
```

![The radial distribution function of liquid aluminum](images/orbital-free-aluminium.png)

*Radial distribution function of liquid aluminum at 1000 K and 2.37 g/cm³, from 6 ps with
`kinetic="wt"`.*

## What each functional is good for

`kinetic` chooses the functional of the kinetic energy:

| `kinetic` | What it is | Electron temperature |
|---|---|---|
| `"wt"` (default) | Wang and Teter: a nonlocal functional with the linear response of the uniform electron gas | no |
| `"ext-wt"` | Sun and Chen: `"wt"` with a reference density that follows from the density itself | no |
| `"wgc"` | Wang, Govind and Carter: the same response, with a kernel that follows the density | no |
| `"lkt"` | Luo, Karasiev and Trickey: a generalized gradient approximation | yes, as LKTF |
| `"tf-vw"` | Thomas and Fermi, plus `gradient_weight` times the term of von Weizsäcker | yes |

We compared them with Kohn-Sham DFT for aluminum. Both used the same local
pseudopotential, so the differences come from the kinetic functional alone. **These
numbers are for aluminum only.** For other elements, make such a comparison yourself, since
[`DFT`](dft.md) reads the same file.

| fcc aluminum, LDA | a (Å) | Bulk modulus (GPa) | Vacancy (eV) | (001) surface (J/m²) |
|---|---:|---:|---:|---:|
| Kohn-Sham | 3.967 | 84 | 0.76 | 1.12 |
| `"wt"` | 3.985 | 85 | 1.34 | 2.73 |
| `"ext-wt"` | 3.988 | 86 | 1.42 | 2.66 |
| `"wgc"` | 3.969 | 81 | 0.79 | 1.32 |
| `"lkt"` | 4.066 | 90 | 2.15 | 2.95 |
| `"tf-vw"` | 4.049 | 111 | 3.29 | 4.16 |

*The vacancy is one of 108 sites, relaxed at constant volume. The surface is that of 9
layers at a = 4.05 Å with 12 Å of vacuum, not relaxed, with the reference density of the
crystal for `"wt"` and `"wgc"`. The Kohn-Sham values of the vacancy (4 × 4 × 4 k-points) and
of the surface were not converged further.*

| Error of the force, root mean square (eV/Å) | Kohn-Sham force | `"wt"` | `"ext-wt"` | `"wgc"` | `"lkt"` | `"tf-vw"` |
|---|---:|---:|---:|---:|---:|---:|
| crystal, 32 atoms, displaced at random by 0.1 Å along each axis | 0.45 | 0.04 | 0.03 | 0.04 | 0.30 | 0.57 |
| by 0.2 Å | 1.17 | 0.13 | 0.09 | 0.18 | 0.57 | 1.09 |
| by 0.3 Å | 2.44 | 0.25 | 0.16 | 0.57 | 0.80 | 1.52 |
| liquid at 1000 K, 64 atoms, five snapshots | 0.64 | 0.12 | 0.12 | 0.21 | 0.43 | 0.76 |

*The snapshots of the liquid come from a simulation with `"wt"`. The Kohn-Sham forces on them
used 600 eV and 3 × 3 × 2 k-points. The mean pressure of the five is −3.0 GPa with Kohn-Sham,
−3.2 with `"wt"`, −3.6 with `"ext-wt"`, −2.5 with `"wgc"`, −1.5 with `"lkt"` and −3.6 with `"tf-vw"`.*

From these numbers:

- **`"wt"` describes bulk aluminum near its normal density.** Its forces are wrong by a tenth
  in the crystal and by a fifth in the liquid, where they are too small by 11 %. Use it for the
  structure and the dynamics of the solid and the liquid.
- **`"ext-wt"` is the one to take when matter expands or the cell holds vacuum**, because it
  needs no [reference density](#vacuum-and-the-reference-density). In bulk aluminum it is close to
  `"wt"`: the forces of the displaced crystals are better by a quarter to a third, those of the
  liquid the same. The lattice constant and the vacancy are slightly worse, and the energy of the
  surface is as far off.
- **`"wgc"` is the best for crystals at rest**, with their vacancies and surfaces. But it has
  [no lowest energy](#where-wgc-fails) where atoms come close, so it is not for liquids or hot
  crystals.
- **`"lkt"` is poor for cold aluminum.** Its forces are wrong by a third to two thirds. It
  becomes useful for [hot electrons](#electrons-at-a-temperature).
- **`"tf-vw"` has force errors about as large as the forces.** It is the simplest model, for
  comparisons and teaching.
- **Only `"wgc"` comes near the energies of the surface and the vacancy.** The others are too
  high by a factor of almost two or more.
- **`"wt"` is wrong when matter expands**, if its reference density is the mean density. At
  a = 8 Å it puts the energy of aluminum at −59.4 eV per atom, below the crystal. See
  [what to do](#vacuum-and-the-reference-density).

## Where `"wgc"` fails { #where-wgc-fails }

The kernel of `"wgc"` depends on the density, and it is computed as an expansion about the
reference density. Where the density rises far above it, the energy of this expansion falls
without end, and there is no ground state to find. `OrbitalFreeDFT` stops with an error as
soon as the density passes 30 times the reference density.

We tried this for aluminum with 108 atoms at 4.05 Å, displaced at random along each axis,
ten times for each size:

| Displacement (Å) | 0.1 | 0.15 | 0.2 | 0.25 | 0.3 |
|---|---:|---:|---:|---:|---:|
| Minimum found | 10 of 10 | 10 of 10 | 8 of 10 | 1 of 10 | 0 of 10 |

In molecular dynamics, 108 atoms of the crystal at 300, 600 and 900 K ran for 4 ps, while
the liquid at 1000 K failed within 0.1 ps. Crystals of silicon, GaAs, InSb, AlAs and AlP
have no minimum even at rest. `"wt"` and `"lkt"` had a minimum in every case we tried, which
does not yet make them accurate there.

## Vacuum and the reference density

`"wt"` and `"wgc"` refer to a uniform gas of a certain density. By default this is the number of
electrons over the volume of the cell, which is right for a bulk solid or liquid. With
vacuum in the cell the mean density no longer means anything. `OrbitalFreeDFT` then stops
with an error where the least density is below a thousandth of the mean, and you have to
pass `reference_density`, the valence electrons per Å³ of the solid:

<!-- skip-test -->
```python
slab_calculator = OrbitalFreeDFT(
    600.0, pseudopotentials={"Al": "al.lda.lps"}, reference_density=12 / 3.985**3
)
```

The limit of a thousandth was chosen for aluminum. A cell that you stretch a lot can be
wrong before it is reached.

`"ext-wt"` needs no such number. It computes its reference density from the density of the
electrons, as an average in which dense regions count more and empty space hardly at all. A slab
and a crystal can then be computed with the same calculator, and `calculator.last` tells you the
reference density that was found:

<!-- skip-test -->
```python
extended = OrbitalFreeDFT(
    600.0, kinetic="ext-wt", pseudopotentials={"Al": "al.lda.lps"}
)
```

The table shows what this changes when fcc aluminum expands until only single atoms are left:

| Energy (eV per atom) | Kohn-Sham | `"ext-wt"` | `"wt"` | `"lkt"` |
|---|---:|---:|---:|---:|
| a = 4.05 Å | −57.91 | −57.90 | −57.90 | −58.02 |
| 5 Å | −56.88 | −56.88 | −56.98 | −56.75 |
| 6 Å | −55.75 | −55.65 | −56.86 | −54.69 |
| 8 Å | −54.51 | −53.75 | −59.41 | −51.80 |
| one atom in a cube of 16 Å | −53.74 | −52.37 | −63.83 | −49.81 |

*All at 600 eV with the same pseudopotential and without spin. `"wt"` has the electrons over the volume
as its reference density, which for the atom had to be passed as `reference_density`.*

**`"ext-wt"` is not entirely independent of empty space either.** Its average still counts very thin
density a little, so the lowest energy has a trace of electrons spread over the vacuum. For a slab
we saw no effect: the surface energy is the same to 0.001 J/m² with 12, 20 and 40 Å of vacuum. For a
single atom of aluminum the energy falls by 0.02 eV when the cube grows from 16 to 24 Å, and by
0.13 eV at 48 Å. Keep the box of atoms and small clusters moderate, and compare energies in the same
box.

Along a vector of the box that is not periodic, at least 10 Å
must be empty, as for [`DFT`](dft.md). `"lkt"` and `"tf-vw"` have no reference density.

The minimization recognizes vacuum by itself, and its preconditioner then follows the
density. A slab of 65 layers with 12 Å of vacuum takes 21 iterations with `"wt"` instead of
91.

## Electrons at a temperature

With `electron_temperature`, the energy is the free energy of electrons at that
temperature, and the forces and the virial are its derivatives. `entropy_term` of the
result is −TS. `"lkt"` then becomes the functional LKTF, and `"tf-vw"` becomes the
Thomas-Fermi free energy with the gradient term of Perrot, whose usual
`gradient_weight` is 1/9:

<!-- skip-test -->
```python
hot = OrbitalFreeDFT(
    900.0,
    kinetic="lkt",
    pseudopotentials={"Al": "al.lda.lps"},
    electron_temperature=23209.0,  # K, k_B T of 2 eV
)
result = hot.compute(crystal, ("energy", "virial"))
result.energy - result.entropy_term  # the internal energy
```

The hotter the electrons, the better the functional. The table compares fcc aluminum at
4.05 Å with Kohn-Sham DFT and the same pseudopotential:

| k<sub>B</sub>T | Pressure, `"lkt"` (GPa) | Kohn-Sham (GPa) | −TS, `"lkt"` (eV per atom) | Kohn-Sham (eV per atom) |
|---|---:|---:|---:|---:|
| 1 eV | 4.8 | 0.05 | −1.17 | −1.26 |
| 2 eV | 15.2 | 12.5 | −4.56 | −4.95 |
| 5 eV | 73.9 | 74.0 | −25.4 | −26.0 |

There is no upper limit of the temperature, but above a few eV real atoms also lose inner
electrons, which a pseudopotential keeps frozen. MDAPY warns once above 5 eV. The
exchange and correlation of the ground state can be replaced by the free energies
`"lda_gdsmfb"` and `"kdt16"`, as [in `DFT`](functionals.md#free-energies-for-hot-electrons).

## Pseudopotentials

Without orbitals there is no angular momentum, so only a **local** pseudopotential can be
used. The [BLPS library](functionals.md#local-pseudopotentials) has them for Li, Mg, Al,
Si, P, Ga, As, In and Sb. That a file exists does not mean that a functional describes the
element well. The files of the folders `LDA/real` and `GGA/real` can be read, and UPF files
without projectors too.

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `encut` | float64 | | eV | the energy of the shortest wave on the grid of the density; see below |
| `kinetic` | str | `"wt"` | | the [functional of the kinetic energy](#what-each-functional-is-good-for) |
| `gradient_weight` | float64 | 1 | | the weight of the gradient term of `"tf-vw"`, only with it |
| `pseudopotentials` | mapping, str or path-like | `MDAPY_PSEUDO_DIR` | | local pseudopotentials by element, or a folder of UPF files |
| `functional` | str | that of the files | | exchange and correlation: `"lda_pw"`, `"lda_pw_mod"`, `"pbe"`, `"pbe_pw"`, `"pbesol"`, `"pbesol_pw"`, and with an electron temperature `"lda_gdsmfb"`, `"kdt16"` |
| `electron_temperature` | float64 | `None` | K | the temperature of the electrons, with `"lkt"` and `"tf-vw"` |
| `reference_density` | float64 | electrons over volume | electrons/Å³ | the [density of the gas](#vacuum-and-the-reference-density) that `"wt"` and `"wgc"` refer to; an error with the others |
| `tolerance` | float64 | 1e-7 | eV per electron | the estimated error of the energy at which the minimization stops |
| `max_iterations` | int32 | 200 | | iterations before it gives up |
| `restart` | bool | `True` | | start from the densities of the last computations |
| `device` | str | `"cpu"` | | `"cuda"` for a GPU |
| `gpu` | int32 | the current one | | the number of the GPU |
| `log` | str, path-like or stream | `None` | | a file or stream that gets one row per iteration |

**The cutoff.** `encut` is not that of `DFT`. The density of a Kohn-Sham calculation holds
waves up to twice the length of its `encut`. Here the grid itself is chosen, so a value of
600 eV means about 0.25 Å between its points. For aluminum, 600 eV is converged to 3e-5 eV
per atom with `"wt"` and `"wgc"`. `"lkt"` needs more: the error is 1e-3 eV per atom at 600
eV and 3e-4 at 900 eV.

**The tolerance.** With the default, the forces are within about 5e-4 eV/Å and the pressure
within 3e-3 GPa of the minimum. Use 1e-8 or less for phonons and elastic constants.

**Restarts.** In molecular dynamics each step starts from the last densities, extrapolated,
which takes about a third of the work. The result then depends on the earlier steps, but
only within the tolerance. With `restart=False` it does not.

The same input gives the same bits at every run on the same device, on the processor for
any number of threads.

## Results

`compute` returns `energy`, `forces`, `virial` and, with an electron temperature,
`entropy_term`. The mean force on the atoms, a small error of the grid, is taken away from
the forces. After a computation, `calculator.density()` returns the density as a
[`VolumetricField`](fields.md) and `calculator.last` holds:

| Name | Unit | Meaning |
|---|---|---|
| `parts` | eV | the parts of the energy: `von_weizsacker`, `local_kinetic`, `nonlocal_kinetic`, `external`, `hartree`, `exchange_correlation`, `ions` |
| `chemical_potential` | eV | the derivative of the energy with the number of electrons |
| `least_density`, `largest_density` | electrons/Å³ | the extremes of the density |
| `reference_density` | electrons/Å³ | the one used with `"wt"` and `"wgc"`, or found with `"ext-wt"` |
| `grid` | | the points along each vector |
| `electrons` | | the valence electrons of the cell |
| `residual` | eV per electron | the estimated error of the energy |
| `iterations`, `transforms` | | iterations and Fourier transforms of the minimization |
| `started_from` | | how many earlier densities it started from, 0 for the atoms |
| `net_force` | eV/Å | the sum of the forces before the mean was taken away |

## Time and memory

Measured for aluminum on an NVIDIA V100 with 32 GB:

| | Atoms | Grid | First calculation (s) | Step of dynamics (s) | GPU memory (GiB) |
|---|---:|---:|---:|---:|---:|
| `"wt"`, 600 eV | 2,048 | 140³ | 0.12 | 0.03 | 0.25 |
| | 16,384 | 270³ | 0.54 | 0.25 | 1.8 |
| | 108,000 | 486³ | 4.3 | 2.4 | 10.3 |
| | 256,000 | 648³ | 20 | | 24.4 |
| `"wgc"`, 600 eV | 2,048 | 140³ | 0.34 | 0.05 | 0.33 |
| | 16,384 | 270³ | 1.1 | 0.42 | 2.4 |
| | 108,000 | 486³ | 8.4 | 4.6 | 13.7 |
| `"lkt"`, 900 eV | 2,048 | 160³ | 0.20 | 0.06 | 0.49 |
| | 16,384 | 320³ | 1.5 | 0.66 | 3.9 |
| | 108,000 | 600³ | 17 | 7.3 | 25.8 |

*Energy, forces and virial of a crystal displaced at random by 0.05 Å along each axis. The step
is the mean of ten steps of 2 fs, started from the crystal with velocities of 900 K.*

The memory is 96 bytes for each point of the grid with `"wt"` and `"ext-wt"` and 128 with `"wgc"` and `"lkt"`, which is
about 0.1 GB for 1000 atoms of aluminum at 600 eV and 0.25 GB with `"lkt"` at 900 eV. On the
processor, four threads of an Apple M5 take 0.14 s for the first calculation of 256 atoms with
`"wt"` at 600 eV, and 1.1 s for 2,048 atoms.
`"ext-wt"` takes as many iterations as `"wt"` there, and 15 to 25 % more time.

## Definition

The density n = φ² minimizes

$$
F[n] = T_s[n] + \int v_\text{ext}\, n + E_H[n] + E_{xc}[n] + E_{II}
$$

at a given number of electrons. The kinetic energies are, with C = (3/10)(3π²)<sup>2/3</sup>
in hartree units,

$$
T_\text{vW} = \tfrac12 \int |\nabla \varphi|^2 , \qquad
T_\text{TF} = C \int n^{5/3} , \qquad
T_\text{LKT} = T_\text{vW} + C \int \frac{n^{5/3}}{\cosh(1.3\, s)} ,
$$

with s = |∇n| / (2 (3π²)<sup>1/3</sup> n<sup>4/3</sup>), and

$$
T_\text{WT} = T_\text{TF} + T_\text{vW} +
\frac{4C}{5} \iint n^{5/6}(\mathbf r)\, G(\mathbf r - \mathbf r')\, n^{5/6}(\mathbf r') ,
\qquad
G(\eta) = \frac{1}{F(\eta)} - 3\eta^2 - 1 ,
$$

where F is the Lindhard function, equal to 1 at η = 0, and η = q / 2k<sub>F</sub> of the
reference density. `"ext-wt"` takes the same expression at the reference density

$$
n^* = \frac{\int n^{\kappa + 1}}{\int n^{\kappa}} , \qquad
\kappa = \frac{1}{2 (4/3)^{1/3} - 1} \approx 0.832 ,
$$

which is the density itself in a uniform gas. Its potential contains the change of n* with the
density, and its virial the change with the strain. For `"wgc"` the nonlocal term is

$$
C \iint n^{\alpha}(\mathbf r)\, w\!\left(\zeta, \mathbf r - \mathbf r'\right) n^{\beta}(\mathbf r') ,
\qquad
\zeta^\gamma = \tfrac12 \left[ k_F^\gamma(\mathbf r) + k_F^\gamma(\mathbf r') \right] ,
$$

with α, β = (5 ± √5)/6 and γ = 2.7. The kernel w solves the differential equation that gives
the uniform gas the response of Lindhard, and it is expanded to the second order in n/n* − 1
about the reference density n*. At a temperature, C n<sup>5/3</sup> becomes the free energy
of the uniform gas and the gradient terms take the coefficients of Perrot, for `"lkt"` as in
the paper of LKTF.

φ lives on all points of the grid, and L-BFGS minimizes the energy at a fixed number of
electrons, preconditioned with the response of the uniform gas. The structure factors and
the electrostatic energy of the ions use B-splines of order 10 on the same grid. The
forces and the virial are the derivatives of the energy that is minimized, and with the
default reference density the virial includes its change with the volume.

## Errors

| Error | When |
|---|---|
| `InvalidParameter` | an argument out of range, or that does not belong to the chosen `kinetic`; no GPU part with `device="cuda"` |
| `InvalidParameter` | a pseudopotential is missing, has projectors or a core charge, or the files of a cell were made with different functionals and `functional` is not given |
| `InvalidParameter` | less than 10 Å are empty along a vector that is not periodic |
| `MissingProperty` | the system has no `element` column |
| `CalculationFailed` | the minimization did not converge in `max_iterations`, or there is vacuum and no `reference_density` |
| `CalculationFailed` | the energy of `"wgc"` [has no minimum](#where-wgc-fails) |

## References

- `"wt"`: [Wang and Teter (1992)](../reference/references.md#wang1992).
- `"ext-wt"`: [Sun and Chen (2026)](../reference/references.md#sun2026).
- `"wgc"`: [Wang, Govind and Carter (1999)](../reference/references.md#wang1999).
- `"lkt"`: [Luo, Karasiev and Trickey (2018)](../reference/references.md#luo2018), at a
  temperature [Luo, Karasiev and Trickey (2020)](../reference/references.md#luo2020).
- The gradient term at a temperature: [Perrot (1979)](../reference/references.md#perrot1979).
- The pseudopotentials: [Huang and Carter (2008)](../reference/references.md#huang2008).
