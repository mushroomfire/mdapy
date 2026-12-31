# Pseudopotentials and functionals

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

Two choices decide how well a [DFT calculation](dft.md) can describe a material: the
pseudopotentials, which stand for the nuclei and the inner electrons, and the functional
of exchange and correlation. The calculator reads pseudopotentials from files and uses
the functional they were made with, unless you choose another one with `functional`. With
`hubbard` you can add a Hubbard U. The equations that MDAPY solves are under
[Definition](#definition) at the end of the page.

## Pseudopotential files

Set `pseudopotentials` to a folder that contains one file for each element, or to a
mapping from each element to its file. In a folder, the file of silicon is named `Si.upf`,
`Si_*.upf`, `Si.*.upf` or `Si-*.upf`, in upper or lower case. If you do not set it, MDAPY
uses the folder in the environment variable `MDAPY_PSEUDO_DIR`:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

dft = DFT(600.0, pseudopotentials="pseudo-dojo/nc-sr-04_pbe_standard")
dft = DFT(
    600.0, pseudopotentials={"Fe": "Fe.pbe-spn-kjpaw_psl.1.0.0.UPF", "O": "O.upf"}
)
```

MDAPY reads these files:

- **UPF 2**, norm-conserving, ultrasoft or PAW. The core charge of the nonlinear core
  correction is used if there is one. Ultrasoft and PAW files must store their
  augmentation charges by angular momentum (`q_with_l`), as the files of a recent `ld1.x`
  or of atompaw do.
- **UPF 1**, norm-conserving or ultrasoft, such as the files of GBRV. Their augmentation
  charges are pseudized inside `rinner` in the same way as in Quantum ESPRESSO.
- **psp8 without projectors**, a [local pseudopotential](#local-pseudopotentials) in the
  format of ABINIT. Name these files by element, because a folder is searched for UPF only.

Every file of SSSP 1.3 can be read, and you can use its folder as `pseudopotentials`. We
tested the norm-conserving tables of PseudoDojo, the ultrasoft and PAW files of pslibrary
1.0.0, the ultrasoft tungsten of GBRV and the lanthanum of atompaw.

### Local pseudopotentials

A local pseudopotential is the same for electrons of every angular momentum, so it has no
projectors. It is accurate for a few simple metals and semiconductors only, but it is what
methods without orbitals need. The [BLPS
library](https://github.com/PrincetonUniversity/BLPSLibrary) has such files for Li, Mg, Al,
Si, P, Ga, As, In and Sb, made from the densities of crystals. Download the file from the
folder `LDA/real` or `GGA/real`. MDAPY does not bring any, because their license does not
allow changed copies:

<!-- skip-test -->
```python
dft = DFT(600.0, pseudopotentials={"Al": "al.lda.lps"})
```

With this file fcc aluminum has a lattice constant of 3.967 Å and a bulk modulus of 84 GPa
(`"lda_pw"`, 600 eV, 16 × 16 × 16 k-points). A psp8 file has no density of the free atom, so
the calculation starts from Gaussian atoms, and [`hirshfeld`](charges.md) is not available.
Files of the same library in the format `.recpot`, and psp8 files with projectors, are
refused. PseudoDojo offers UPF files of the latter.

### Iron with moments

**Use a PAW file for magnetic iron**, such as `Fe.pbe-spn-kjpaw_psl.1.0.0.UPF` of
pslibrary or the iron of SSSP 1.3. The norm-conserving iron of PseudoDojo (nc-sr-04, PBE,
standard) makes the moment of ferromagnetic bcc iron too large, and more so the larger the
volume. It also makes the bulk modulus too small. The table compares both with the
all-electron code Elk, using the same functional (PBE), k-points and smearing, from seven
volumes on 54 × 54 × 54 k-points:

| | Moment at 11.37 Å³ (μ<sub>B</sub> per atom) | at 12.05 Å³ | Volume (Å³ per atom) | Bulk modulus (GPa) |
|---|---:|---:|---:|---:|
| Elk | 2.168 | 2.267 | 11.362 | 192 |
| PAW, the file of SSSP 1.3 | 2.165 | 2.263 | 11.386 | 194 |
| norm-conserving, PseudoDojo standard | 2.248 | 2.449 | 11.460 | 162 |

A higher cutoff does not help, because the moment is the same at 40 and 60 hartree. The
error comes from the radii inside which the file smooths the orbitals. We made files with
the same generator, ONCVPSP, but with all radii near 1.0 bohr instead of 1.20 to 1.55. At
a = 2.84 Å they reproduce the moment of PAW within 0.002 μ<sub>B</sub>, but they need
about 80 hartree. The norm-conserving iron of SG15 has 2.25 μ<sub>B</sub> there, compared
with 2.18 for PAW. The error also depends on the compound: in FeGe the moment is 7 % too
large ([FeGe](verification.md#fege)), in FeCo, FeNi and Ni₃Fe 1 to 2 %.

Some features only work with norm-conserving files, such as [spin
spirals](spin-spirals.md). You can still use the PseudoDojo file for them. The energies of
the spirals [are right](verification.md#iron-with-other-pseudopotentials-and-with-elk),
but quantities that are divided by the moment are not.

## Functionals

By default the functional is the one of the pseudopotentials, as in Quantum ESPRESSO. To
use another one, name it, as in `DFT(600.0, functional="pbesol")`:

| `functional` | What it is |
|---|---|
| `"lda_pw"` | LDA with the correlation of Perdew and Wang, with the constants of their paper. The default for LDA pseudopotentials |
| `"lda_pw_mod"` | the same with more digits in the constants, called `LDA_C_PW_MOD` in libxc |
| `"pbe_pw"` | PBE on the correlation of Perdew and Wang with the constants of their paper, as in Quantum ESPRESSO. The default for PBE pseudopotentials |
| `"pbe"` | PBE on `"lda_pw_mod"`, as in libxc. The two differ by about 1e-6 of the correlation energy, which is 0.01 to 0.25 meV per atom |
| `"pbesol_pw"`, `"pbesol"` | PBEsol, in the same two forms |
| `"r2scan"` | the meta-GGA r2SCAN, [below](#the-r2scan-meta-gga) |
| `"hse"` | the hybrid HSE06, [below](#the-hse06-hybrid) |
| `"lda_gdsmfb"`, `"kdt16"` | free energies for [hot electrons](#free-energies-for-hot-electrons) |

LDA, PBE and PBEsol work with and without spin. You may compute PBEsol with PBE
pseudopotentials, as `input_dft` in Quantum ESPRESSO allows, but pseudopotentials made for
PBEsol are better.

## DFT+U

DFT+U adds an energy that corrects the electrons in a localized orbital, such as the 3d of
nickel. Set `hubbard` to the element, the label of one of its pseudo-orbitals and U in eV,
as in `DFT(600.0, hubbard={"Ni": ("3d", 6.0)})`.

**Do not take a value of U from another code.** U belongs to the projectors it was
determined with. Values fitted with the spheres of VASP's PAW, or with the orthogonalized
orbitals of Quantum ESPRESSO's linear response, do not carry over.

MDAPY uses the form of [Dudarev et al. (1998)](../reference/references.md#dudarev1998),
E_U = Σ (U/2) Tr[n(1 − n)], summed over the atoms with U and over the spins. The
occupations n are those of the pseudo-orbital named in `hubbard`, on the atomic projectors
of Quantum ESPRESSO, which are the pseudo-orbitals as they are, not orthogonalized
([Cococcioni and de Gironcoli 2005](../reference/references.md#cococcioni2005)). With
ultrasoft and PAW pseudopotentials the projectors are S φ, the pseudo-orbitals times the
overlap, also as in Quantum ESPRESSO. The forces and the stress include all these terms,
and with S φ also its change with the projectors of the neighboring atoms.

Two details matter if you compare with Quantum ESPRESSO:

- If the norm of a pseudo-orbital in the file differs from one by more than 1e-6, the
  orbital is divided by it. For ultrasoft and PAW files the norm includes the overlap. The
  3d of the semicore ultrasoft nickel of pslibrary, for example, is divided by 1 + 1.3e-5,
  which enters the occupations twice.
- The occupations start with the majority spin filled first, and are mixed together with
  the density.

With [noncollinear spins](noncollinear.md) the occupations of an orbital form one complex
Hermitian matrix N with 2(2l + 1) rows, which covers both spins, and E_U = (U/2) Tr[N − N
N], again as in Quantum ESPRESSO. Without spin-orbit coupling the energy does not depend
on the axis of the moments. With it, the imaginary parts of N describe the orbital moment.
The orbital of a fully relativistic pseudopotential is then the mean of the ones with j =
l − 1/2 and l + 1/2, ((l + 1) χ<sub>l+1/2</sub> + l χ<sub>l−1/2</sub>) / (2l + 1), on both
spins, as Quantum ESPRESSO does for a magnetized atom. `last["hubbard_occupations"]`
contains N for each atom as (2, 2, 2l + 1, 2l + 1) complex128, where N[s, t] is the block
of the spins s and t. Together with spin-orbit coupling, DFT+U works only with
norm-conserving pseudopotentials for now, because the overlap S of an ultrasoft one would
mix the spins of S φ.

## The r2SCAN meta-GGA

r2SCAN is a meta-GGA by [Furness et al. (2020)](../reference/references.md#furness2020).
Besides the density and its gradient it uses the kinetic energy density of the bands, τ =
½ Σ f |∇ψ|² for each spin. It describes the bonds in solids, their lattices and formation
energies better than PBE, at a few times the cost. It also improves many insulating
magnets. In metallic magnets such as iron, however, it makes the moments too large:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

dft = DFT(800.0, kspacing=0.2, functional="r2scan")
result = dft.compute(system, ("energy", "forces", "virial"))
```

**Pseudopotentials.** Use norm-conserving pseudopotentials or PAW datasets made with PBE,
which is also common practice with Quantum ESPRESSO and VASP, because few files are made
with r2SCAN. An ultrasoft pseudopotential that is not a PAW dataset is refused, because it
contains no kinetic energy density that belongs to its augmentation charges. Use the PAW
dataset of the same library instead.

- *PAW.* In every step MDAPY computes the energy inside the spheres again with r2SCAN,
  from the all-electron and the smooth partial waves and their kinetic energy densities.
  The files do not contain the kinetic energy density of the core either, so MDAPY solves
  the core orbitals again, once for each dataset. The core itself stays the one of the
  free atom with PBE. Use the datasets of pslibrary. The ones of the JTH table are made
  for another way to count the compensation charge, and give errors of about 0.03 Å for
  copper ([the numbers](verification.md#quantum-espresso-on-the-same-input)).
- *Norm-conserving with a core charge.* r2SCAN needs the kinetic energy density of the
  core as well as its density. If the file contains it (`PP_TAUMOD` in UPF), MDAPY uses
  it, as Quantum ESPRESSO does. Most files contain only the density. The two then do not
  match, the calculator warns once, and a PAW dataset is the better choice. For silicon,
  with a pseudopotential made with r2SCAN, the lattice constant is 5.440 Å with this term
  and 5.446 Å without it.

**The grid of the density.** A meta-GGA is more sensitive to this grid than a GGA. If all
atoms move together, the energy changes a little, and the forces add up to a small net
force. MDAPY subtracts it, as for any functional, and stores it in `last["net_force"]`
(4e-7 hartree/bohr for silicon at 400 eV, 1e-7 at 700 eV). A larger `ecutrho` makes the
grid finer.

- *A molecule in vacuum with PAW datasets* needs an `ecutrho` of 12 times `encut` or more,
  because its density changes quickly inside the spheres. For CO in a box at 816 eV,
  compared with a very fine grid, the errors with `ecutrho` at 6 to 10 times `encut` are
  20 to 30 meV/Å in the forces and 9 to 15 meV in the energy. From 12 times on they are 10
  meV/Å and 0.7 meV or less. With PBE they are 1.5 meV/Å and 0.05 meV already at 6 times.
- *Norm-conserving pseudopotentials* can keep the default of 4 times. For CO the errors
  are then 3.7 meV/Å and 0.2 meV, and 0.6 meV/Å and 0.003 meV at 6 times.
- *A surface* needs nothing special. For a slab of aluminum the errors stay within 0.4
  meV/Å and 0.4 meV from 6 times on, with either kind of pseudopotential.

**What works with it.** r2SCAN works without spin and with collinear spins, but not yet
with noncollinear ones. DFT+U, mixed precision and the [electronic
structure](electronic-structure.md) work as with PBE. The bands are computed at the
density and the kinetic energy density of the self-consistent field.

**How it is computed.** The functional is `MGGA_X_R2SCAN` and `MGGA_C_R2SCAN` of libxc,
written again for the GPU. The energy and its derivatives agree with libxc to 1e-11 and
1e-9 at any point. τ is computed from the bands in each step and mixed together with the
density in Pulay's method, as in Quantum ESPRESSO. The Hamiltonian gains the term −½
∇·(V<sub>τ</sub> ∇ψ), where V<sub>τ</sub> is the derivative of the energy with respect to
τ. This costs three more pairs of Fourier transforms for each band. The stress gains the
matching term.

## The HSE06 hybrid

HSE06 is a hybrid functional by [Heyd, Scuseria and Ernzerhof
(2003)](../reference/references.md#heyd2003). It replaces a quarter of the short-range
exchange of PBE by the exact exchange of the bands, screened as erfc(ω r)/r with ω = 0.106
1/bohr. Its band gaps are much closer to experiment than those of PBE, but the calculation
costs much more. It works at Γ alone and on a mesh of k-points, with and without spin:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell: a large System; silicon: a crystal of silicon; both periodic along a, b and c
dft = DFT(500.0, kpoints=(1, 1, 1), functional="hse")
result = dft.compute(cell, ("energy", "forces"))  # a large cell, at Γ

dft = DFT(500.0, kpoints=(4, 4, 4), functional="hse")
result = dft.compute(silicon, ("energy", "virial"))  # the whole mesh, 64 k-points
```

**How it converges.** MDAPY first converges a calculation with PBE and builds the exact
exchange from its bands. The density then converges with this exchange kept fixed, until
its residual is a tenth of the one in the first step. After that the exchange is built
again from the new bands, and so on until bands and exchange agree. With a band gap this
takes some five to eight rounds, which `last["hybrid_steps"]` counts. A metal with few
k-points, or degenerate levels that are partly filled, can take tens of rounds or more,
because each new exchange changes the bands almost as much as the one before.

**If it does not converge.** After three times `max_iterations` steps `CalculationFailed`
is raised with the last energies. Raise `max_iterations`. If `tolerance` is below the
noise of the energy, no number of steps can reach it, so raise `tolerance` instead. The
noise is about 5e-8 eV for an O₂⁻ ion in vacuum. A `tolerance` below about 3e-10 eV (1e-11
hartree) can reach the rounding of the exchange, and then only costs steps.

**Results.** The energy is computed from the last bands with their own exact exchange, and
`last["exchange_energy"]` is the part of the exact exchange in eV. The forces and the
stress are the derivatives of this energy. [Forces and the grid of the
density](convergence.md#forces-and-the-grid-of-the-density) shows how to see the error
that the grid leaves in them.

**The cost with k-points.** Each band at a k-point k exchanges with the occupied bands at
every k' of the mesh, so the cost of the exchange grows with the square of the number of
k-points. The mesh for the exchange is the same as for the bands, like a q mesh of equal
size in Quantum ESPRESSO. With symmetry, MDAPY solves only the irreducible k-points and
obtains the bands at the others by rotating them. Silicon on 3 × 3 × 3 k-points solves 4
of 27 and agrees with the whole mesh to 1e-13 hartree.

**What works with it:**

- *Smearing.* Metals can use `"gaussian"`, `"fermi-dirac"` and `"marzari-vanderbilt"`.
  `"methfessel-paxton"` raises `InvalidParameter`, because its occupations fall to −0.035,
  and a spin without other electrons would then have an exact exchange of the wrong sign.
- *DFT+U and [constrained moments](constraints.md)* work as with PBE.
- *Noncollinear spins and spin-orbit coupling* work on a mesh of k-points with
  norm-conserving pseudopotentials. They solve every k-point of the mesh, and cannot use
  band groups.
- *Ultrasoft pseudopotentials and PAW datasets* work with and without spin, but not yet with
  noncollinear spins, spin-orbit coupling, DFT+U or band groups.
- *Restarts.* With `restart=True`, if the atoms moved by at most 0.03 Å (root mean square)
  since the last calculation, the next one starts from its bands and exchange and skips
  PBE.
- *Several GPUs.* With `comm` the pairs of spin and k-point are shared as for PBE ([many
  GPUs](gpus.md#many-gpus)). For its share of the exchange, each pool of processes keeps
  the occupied bands of every k-point. In a band group the processes share the exchange of
  the bands, but each keeps every occupied band whole.
- *Single precision.* `precision="mixed"` also computes the exact exchange of the first
  steps in single precision. Without it, a calculation at Γ with norm-conserving
  pseudopotentials and a `tolerance` of 3e-8 eV or more still uses single precision for
  the products of the bands and their potentials. The last exchange, the energy and the
  stress are always in double precision, and agree with a calculation in double precision
  alone within the tolerance.

**Compare energies on the same grid.** The part of HSE06 that is not exact exchange
depends on the grid of the density more than PBE does. The energy of silicon changes by
1e-4 to 1e-3 hartree between 30 and 32 points a side, in Quantum ESPRESSO as well. One
difference between the programs remains. The short-range exchange of PBE does not vanish
where the gradient of the density does, at an atom or a center of inversion that lies on a
grid point. MDAPY includes such points. Quantum ESPRESSO skips them, so its HSE06 energy
depends on whether there are any: for diamond silicon on 32 points a side it changes by
9.4e-3 hartree (0.26 eV) per cell when they move off the grid, compared with 4.7e-7
hartree for PBE.

### How the exact exchange is computed

The exact exchange of the occupied bands is built from the products of all pairs of bands
on the grid of the density, and compressed with the method of [Lin
(2016)](../reference/references.md#lin2016). The interaction between bands at k and k' is
the screened one at k − k' + **G**.

- *Symmetry.* The bands at a k' that is not solved are images of the ones at its
  irreducible k-point: rotated and translated on the grid, and conjugated for time
  reversal. Operations that do not map the points of the FFT grid onto each other cannot
  be used here. These are operations whose translation falls between the points, as in
  crystals with atoms off their sites, and operations that mix two cell vectors with
  different numbers of points, as in a centered cell with the vectors (a, 0) and (a/2,
  b/2). Without symmetry, or with `symmetry=False`, every k-point is solved.
- *Spinors.* Two bands exchange through the product of their spinors, summed over both
  components. The whole mesh is solved, because time reversal and the operations of the
  crystal mix the components. Without spin-orbit coupling, moments along any axis give the
  results of collinear spins, to 1e-9 hartree in the energy and 5e-7 hartree/bohr in the
  forces. The small difference comes from the PBE part, which averages over directions,
  because the short-range exchange changes its form inside this average.
- *Ultrasoft and PAW.* The product of two bands gains the augmentation charges of their
  projections, on a sphere of four times the cutoff of the bands around **G** = 0, which
  is the `ecutfock` that Quantum ESPRESSO sets for them. The exchange also changes the
  strengths of the projectors, and the forces and the stress include this. Inside the
  spheres of PAW atoms, the exchange of the valence electrons is computed from the
  all-electron partial waves minus the pseudo ones with the bare Coulomb interaction, as
  in Quantum ESPRESSO, and the one-center terms use the semilocal part of HSE06. These
  calculations use complex bands, also at Γ. What HSE06 adds to PBE agrees with Quantum
  ESPRESSO to 1e-12 hartree for silicon and aluminum, and to 2e-8 hartree for a triplet
  Si₂ molecule with spin.

### HSE06 bands

[`electronic_structure`](electronic-structure.md) works with HSE06 as with any other
functional. It computes bands, densities of states and projections at any wave vector,
whether or not it is on the mesh of the self-consistent field:

<!-- skip-test -->
```python
from mdapy.properties.electronic import electronic_structure

dft = DFT(500.0, kpoints=(6, 6, 6), functional="hse", smearing="fixed")
structure = electronic_structure(silicon, dft)
bands = structure.band_structure("fcc", bands=8)
```

Nothing is interpolated. The occupied bands of the self-consistent field are kept, and
their exact exchange, summed over the whole mesh, acts on the bands at each new wave
vector. The accuracy therefore depends on the mesh of the self-consistent field. For
silicon at 400 eV we compared the lowest eight bands at six wave vectors, measured from
the top of the valence band, with a mesh of 10 × 10 × 10. They agree within 0.07 eV on 4 ×
4 × 4, 0.012 eV on 6 × 6 × 6 and 0.002 eV on 8 × 8 × 8 k-points. On a Tesla V100 the
self-consistent field on 6 × 6 × 6 takes 22 s, and a path of 51 wave vectors another 28 s.

`mesh_error` and `magnetic_anisotropy` raise `InvalidParameter` with HSE06. The bands do
so too if several processes shared the bands of one k-point.

## Free energies for hot electrons

LDA, PBE and the other functionals above describe electrons at zero temperature. Between
[hot electrons](hot-electrons.md) exchange becomes weaker and correlation changes. Two
functionals include this: they are free energies of exchange and correlation at the
`electron_temperature` of the calculator.

| `functional` | What | Spin |
|---|---|---|
| `"lda_gdsmfb"` | the free energy of the uniform electron gas at the density of each point, by [Groth et al. (2017)](../reference/references.md#groth2017), fitted to quantum Monte Carlo simulations of the gas at several spin polarizations | any |
| `"kdt16"` | also uses the gradient of the density, by [Karasiev et al. (2018)](../reference/references.md#karasiev2018); it becomes PBE when the electrons are cold | none |

If you would use PBE for cold electrons, use `"kdt16"` for hot ones:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.phonons import primitive_cell

aluminium = primitive_cell(build_crystal("fcc", 3.91, elements="Al"))  # 3.0 g/cm³
dft = DFT(800.0, kpoints=(12, 12, 12), functional="kdt16",
          electron_temperature=50000.0)  # fmt: skip
result = dft.compute(aluminium, ("energy", "forces", "virial"))
result.entropy_term  # eV: -TS, that of exchange and correlation in it
dft.last["xc_entropy"]  # eV: that part alone
```

This free energy has an entropy of its own, −∂F<sub>xc</sub>/∂T, in addition to the
entropy of the occupations. `entropy_term` contains both, and so do the [internal
energy](warm-dense-matter.md#free-energy-and-internal-energy) and the
[Hugoniot](../properties/shock-hugoniot.md) computed from it.

![The pressure of hot aluminum with a functional of cold and of hot electrons](images/thermal-xc-aluminium.png)

*Left: the pressure of fcc aluminum at 3.0 g/cm³ against the temperature of its
electrons, with PBE and with its free energy. Right: how much the temperature in the
functional changes the pressure, for LDA and GGA. Points are from MDAPY, open ones with an
ultrasoft pseudopotential. Lines are from [Karasiev et al.
(2018)](../reference/references.md#karasiev2018) with PAW, read off the file of their
figure. [Verification](verification.md#exchange-and-correlation-of-hot-electrons) compares
the two.*

How much this matters depends on the ratio of T to the Fermi temperature of the electrons,
which is 135 000 K for aluminum at its normal density. In the picture the pressure is up
to 9 % lower at 60 000 to 70 000 K, and 2 to 5 % higher at 10 000 and 20 000 K. When the
ratio is small, the functionals become the ones of cold electrons. They still differ
slightly from `"lda_pw"` and `"pbe"`, because the uniform gas is fitted differently:
without spin by at most 0.3 mHa per electron at the densities of valence electrons
(r<sub>s</sub> of 2 to 20 bohr), and by 1 mHa at r<sub>s</sub> = 1.

If you subtract energies, such as the state before a shock from the one behind it, compute
all of them with the same functional, the cold ones at a low `electron_temperature`.

Both functionals work with norm-conserving and ultrasoft pseudopotentials and with mixed
precision, and `"lda_gdsmfb"` also with collinear and noncollinear spins. No
pseudopotentials are made for them, so use the ones for LDA or PBE. They do not work with
PAW datasets, the dielectric response, phonons from perturbation theory, the
electron-phonon coupling or `hot_electrons`, whose calculator describes the ground state.

## Definition

- **Plane waves.** At each k-point the bands are expanded in plane waves with a kinetic
  energy up to `encut`. Two k-points related by time reversal are solved once. The bands
  use an FFT grid for four times the cutoff, and the density and the potentials one for
  `ecutrho`. The grids are chosen as in Quantum ESPRESSO: along each vector at least 2 m +
  1 points, where m is the largest Miller index of the sphere, with 2, 3 and 5 as the only
  factors. With symmetry the number is also a multiple of the denominators of the
  fractional translations (4 in diamond). If Γ is the only k-point, as for large cells,
  the bands are real. MDAPY then stores only half of the plane waves, because the other
  half are their complex conjugates, and gets the same results in less time and with half
  the memory.
- **Ultrasoft pseudopotentials** solve H ψ = ε S ψ with the overlap S = 1 + Σ |β⟩ q ⟨β|.
  The strengths of the projectors of each atom follow the potential in every step, and the
  augmentation charges are added to the density.
- **PAW** adds the one-center terms of each atom, on its radial mesh. They consist of the
  all-electron and pseudo densities that belong to the occupations of the projectors,
  their Hartree and exchange-correlation energies, and what these add to the strengths of
  the projectors. The occupations are mixed together with the density, as in Quantum
  ESPRESSO. The energy is the total energy of Quantum ESPRESSO, without the energy of the
  frozen core.
- **The self-consistent field.** The bands are solved with the block Davidson method and
  start from the pseudo-orbitals of the free atoms. The density starts from the free
  atoms, made neutral: if a file contains the density of an ion, such as the Ni of GBRV
  with 16 of its 18 electrons, the missing ones go into its most diffuse s pseudo-orbital.
  The density is mixed with Pulay's method in the metric of Kresse and Furthmüller and
  with Kerker's preconditioner, from the last 8 steps. With noncollinear spins it uses 16
  steps, because their moments turn slowly together. If the calculation does not converge,
  an error is raised.
- **Restarts.** With `restart`, a calculation starts from the bands of the previous one,
  plane wave by plane wave, and from its density. With `restart=True` the free atoms in
  this density are moved to the new positions (`pot_extrapolation='atomic'` in Quantum
  ESPRESSO). With `restart="second_order"` the density minus its free atoms is
  extrapolated from the last three calculations, d(t+1) = d(t) + α (d(t) − d(t−1)) + β
  (d(t−1) − d(t−2)), with α and β fitted to the displacements of the atoms. After one
  calculation it is the same as `True`, and after two α = 1 and β = 0. If the k-points,
  the bands, the spins or the number of atoms changed, or if an atom is more than 0.25 Å
  from its last position, the calculation starts from free atoms. Up to about 0.2 Å a
  restart saves one to four steps, beyond 0.3 Å none, and with spin it could end in
  another solution. If a calculation does not converge from the previous one, it starts
  again from free atoms.
- **Symmetry.** spglib finds the operations of the crystal that keep its atoms, their
  kinds and the starting moments, to 1e-5 bohr. The mesh is reduced to the irreducible
  k-points, where k is equivalent to R^T k and to −k. The output density is averaged over
  its images on the sphere of reciprocal space, so the fractional translations need not
  fit the FFT grid. The occupations of the projectors and the one-center strengths of PAW
  are averaged with the rotations of the real harmonics, and the forces and the stress
  over the operations. A structure without symmetry, like most of a training set, uses the
  mesh with time reversal only.
- **Forces** include Quantum ESPRESSO's correction for a density that is not quite
  self-consistent. Their mean, which comes only from the FFT grid, is subtracted and
  stored in `last["net_force"]`.
- **The dipole correction** adds a sawtooth to the potential of each density, and its
  energy, its forces on the ions and the derivative of its energy under a strain that
  keeps the fractional positions of the charges. With ultrasoft and PAW pseudopotentials,
  the strengths of the projectors and the stress of the augmentation charges include the
  sawtooth as they include the rest of the potential.
- **The virial** is the derivative of the energy under a strain that keeps the Miller
  indices of the plane waves, as the stress is in Quantum ESPRESSO and VASP. Energies at a
  fixed cutoff, like the labels of different volumes, use more plane waves in a larger
  cell. Their derivative therefore differs from the virial by the Pulay stress of the
  incomplete basis ([the Pulay stress](convergence.md#the-pulay-stress)).
