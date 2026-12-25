# Pseudopotentials and functionals

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

The [DFT calculator](dft.md) reads its pseudopotentials from UPF files, takes the
functional of exchange and correlation from them unless `functional` names another, and
adds a Hubbard U where `hubbard` asks for one. The equations it then solves, and how it
gets the forces and the stress, are under [Definition](#definition) at the end.

## Pseudopotential files

`pseudopotentials` is a folder that holds one file of each element, `Si.upf` or one
`Si_*.upf`, or a mapping of each element to its file; without it, the folder of the
variable `MDAPY_PSEUDO_DIR`:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

dft = DFT(600.0, pseudopotentials="pseudo-dojo/nc-sr-04_pbe_standard")
dft = DFT(
    600.0, pseudopotentials={"Fe": "Fe.pbe-spn-kjpaw_psl.1.0.0.UPF", "O": "O.upf"}
)
```

The files are in UPF 2, norm-conserving, ultrasoft or PAW, with
their projectors, the core charge of the nonlinear core correction and,
ultrasoft and PAW, their augmentation charges by angular momentum
(`q_with_l`, as the files of a recent `ld1.x` or of atompaw); and in UPF 1,
norm-conserving or ultrasoft, such as GBRV's, whose augmentation charges are
pseudized inside `rinner` as Quantum ESPRESSO pseudizes them. Every file of
SSSP 1.3 is read, and its folder can be given as `pseudopotentials`. The
tested ones are PseudoDojo's norm-conserving tables, the ultrasoft and PAW
files of pslibrary 1.0.0, GBRV's ultrasoft tungsten and atompaw's lanthanum.

### Iron with moments

**Take a PAW file for magnetic iron**, such as `Fe.pbe-spn-kjpaw_psl.1.0.0.UPF` of
pslibrary or the iron of SSSP 1.3. PseudoDojo's norm-conserving iron (nc-sr-04, PBE,
standard) gives ferromagnetic bcc iron too large a moment, the more so the larger the
volume, and too small a bulk modulus. PBE, seven volumes on 54 × 54 × 54 k-points, against
the all-electron code Elk with the same functional, k-points and smearing:

| | Moment at 11.37 Å³ (μ<sub>B</sub> per atom) | at 12.05 Å³ | Volume (Å³ per atom) | Bulk modulus (GPa) |
|---|---:|---:|---:|---:|
| Elk | 2.168 | 2.267 | 11.362 | 192 |
| PAW, the file of SSSP 1.3 | 2.165 | 2.263 | 11.386 | 194 |
| norm-conserving, PseudoDojo standard | 2.248 | 2.449 | 11.460 | 162 |

A higher cutoff does not help: the moment is the same at 40 and 60 hartree. The radii
inside which the file smooths the orbitals do it. Files made with the same generator, ONCVPSP,
and all radii near 1.0 bohr in place of 1.20 to 1.55 give the moment of PAW within
0.002 μ<sub>B</sub> at a = 2.84 Å, but ask for about 80 hartree. The norm-conserving iron of SG15
has 2.25 μ<sub>B</sub> there, for 2.18 with PAW. In FeGe the excess is 7 %
([FeGe](verification.md#fege)); in FeCo, FeNi and Ni₃Fe it is 1 to 2 %.

What takes norm-conserving files alone, such as [spin spirals](spin-spirals.md), still works
with the PseudoDojo file: the energy of the spiral compared [holds](verification.md#iron-with-other-pseudopotentials-and-with-elk),
though not what is divided by the moment.

## Functionals

The functional is that of the pseudopotentials, as Quantum ESPRESSO takes it, unless
`functional` names another, such as `DFT(600.0, functional="pbesol")`. They are
LDA (Perdew–Wang), PBE and PBEsol, with and
without spin. `"pbe_pw"` is PBE on Perdew and Wang's correlation with the
constants of their paper, as Quantum ESPRESSO's PBE, and the default for PBE
pseudopotentials. `"pbe"` uses those of libxc; the two differ by about 1e-6 of
the correlation energy, 0.01 to 0.25 meV per atom. `"pbesol_pw"` and `"pbesol"`
are PBEsol likewise; a PBEsol run may take PBE
pseudopotentials, as Quantum ESPRESSO's `input_dft` does, but PBEsol ones
are better. `"r2scan"` is the meta-GGA r2SCAN ([below](#the-r2scan-meta-gga)) and `"hse"`
the hybrid HSE06 ([below](#the-hse06-hybrid)). `"lda_gdsmfb"` and `"kdt16"` are
free energies of [hot electrons](#free-energies-for-hot-electrons).

## DFT+U

`hubbard` gives an element the label of one of its pseudo-orbitals and U in eV, as
`DFT(600.0, hubbard={"Ni": ("3d", 6.0)})` for the 3d of nickel. It is DFT+U
of [Dudarev et al. (1998)](../reference/references.md#dudarev1998):
E_U = Σ (U/2) Tr[n(1 − n)] over the Hubbard atoms and spins, n the
occupations of the pseudo-orbital named in `hubbard` on Quantum ESPRESSO's
atomic projectors, the pseudo-orbitals as they are, not orthogonalized
([Cococcioni and de Gironcoli 2005](../reference/references.md#cococcioni2005)).
As Quantum ESPRESSO on reading a pseudopotential, a pseudo-orbital whose norm in the
file (with the overlap of an ultrasoft or PAW one) is off one by more than 1e-6 is
divided by it: the 3d of the semicore ultrasoft nickel of pslibrary by 1 + 1.3e-5,
which the occupations take twice.
The occupations start as Quantum ESPRESSO starts them, the majority spin
filled first, and are mixed with the density; the forces and the stress
include them. U belongs to its projectors: values fitted with those of
other codes, such as the spheres of VASP's PAW or the orthogonalized
orbitals of Quantum ESPRESSO's linear response, do not carry over. With
ultrasoft and PAW pseudopotentials the projectors are S φ, the
pseudo-orbitals times the overlap, as Quantum ESPRESSO's; the forces and the
stress then include the change of S φ with the projectors of the atoms
around.

With [noncollinear spins](noncollinear.md) the occupations are those of the orbital on both
spins, a complex Hermitian matrix N of 2(2l + 1) rows, and E_U = (U/2) Tr[N − N N], as
Quantum ESPRESSO's noncollinear DFT+U: without spin-orbit coupling the energy does not
depend on the axis of the moments. With spin-orbit coupling N holds the orbital moment in
its imaginary parts, and the orbital of a fully relativistic pseudopotential is the mean
of those of j = l − 1/2 and l + 1/2, ((l + 1) χ<sub>l+1/2</sub> + l χ<sub>l−1/2</sub>) /
(2l + 1), on both spins, as Quantum ESPRESSO takes it for a magnetized atom;
`last["hubbard_occupations"]` then gives each atom N as (2, 2, 2l + 1, 2l + 1) complex128,
N[s, t] the block of spins s and t. For now spin-orbit coupling takes DFT+U with
norm-conserving pseudopotentials only, as the overlap S of an ultrasoft one would turn the
spins of S φ.

## The r2SCAN meta-GGA

`functional="r2scan"` takes the meta-GGA r2SCAN of
[Furness et al. (2020)](../reference/references.md#furness2020), which besides the
density and its gradient depends on the kinetic energy density of the bands,
τ = ½ Σ f |∇ψ|² of each spin. It describes the bonds of solids, their lattices and
energies of formation, and magnets better than PBE, at a few times its cost:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

dft = DFT(800.0, kspacing=0.2, functional="r2scan")
result = dft.compute(system, ("energy", "forces", "virial"))
```

The functional is libxc's `MGGA_X_R2SCAN` and `MGGA_C_R2SCAN`, written again for the GPU:
the energy and its derivatives agree with libxc's to 1e-11 and 1e-9 at any point. τ comes
from the bands at each step and is mixed with the density, its residual in the least
squares of Pulay's mixing, as Quantum ESPRESSO mixes it;
the Hamiltonian gains −½ ∇·(V<sub>τ</sub> ∇ψ), V<sub>τ</sub> the derivative of the energy by
τ, which costs three more pairs of Fourier transforms of each band, and the stress gains
the part of V<sub>τ</sub>.

**Pseudopotentials.** Norm-conserving ones and PAW datasets, those made with PBE, as Quantum
ESPRESSO and VASP commonly take them: there are few made with r2SCAN. An ultrasoft
pseudopotential that is not a PAW dataset is refused, because its augmentation charges hold
no kinetic energy density to go with them. Take the PAW dataset of the same library instead.

- *PAW.* The energy inside the spheres is computed again with r2SCAN at every step, from the
  all-electron and the smooth partial waves, whose kinetic energy densities MDAPY makes. That
  of the core is not in the files either: MDAPY solves the core orbitals of the dataset
  again, once for each dataset, and takes it from them. The core stays that of the free atom
  with PBE.
  Take the datasets of pslibrary: those of the JTH table are made for another way to count the
  compensation charge, and give errors of some 0.03 Å for copper ([the
  numbers](verification.md#quantum-espresso-on-the-same-input)).
- *Norm-conserving with a core charge.* r2SCAN needs the kinetic energy density of the core
  with its density. MDAPY takes it from the file when it holds one (`PP_TAUMOD` of UPF, as
  Quantum ESPRESSO). Most files hold the density alone: the two do not belong together then,
  the calculator warns once, and a PAW dataset is the better choice. For silicon with a
  pseudopotential made with r2SCAN the lattice constant is 5.440 Å with it and 5.446 Å
  without.

A meta-GGA feels the grid more than a GGA: moving all the atoms together changes its
energy a little, and the forces then sum to a small net force, which is taken out as for
any functional (`last["net_force"]`; 4e-7 hartree/bohr for silicon at 400 eV, 1e-7 at
700 eV). A larger `ecutrho` makes the grid finer.

This matters for a molecule in vacuum with PAW datasets, whose density changes fast inside
the spheres. For CO in a box, 816 eV, the forces are 20 to 30 meV/Å and the energy 9 to
15 meV off those of a very fine grid with `ecutrho` at 6 to 10 times `encut`, and 10 meV/Å and
0.7 meV or less from 12 times on; with PBE it is 1.5 meV/Å and 0.05 meV at 6 times already. So give
such a molecule an `ecutrho` of 12 times `encut` or more. Norm-conserving pseudopotentials
keep the default of 4 times (3.7 meV/Å and 0.2 meV for CO, 0.6 and 0.003 at 6 times). A
surface needs nothing more: for a slab of aluminum the forces stay within 0.4 meV/Å and the
energy within 0.4 meV from 6 times on, with either kind of pseudopotential.

For now r2SCAN takes collinear spins or none. DFT+U,
adaptive damping and mixed precision take it as they take PBE: τ is mixed along with the
occupations of DFT+U, and the steps in single precision apply −½ ∇·(V<sub>τ</sub> ∇ψ) in
single precision too. The
[electronic structure](electronic-structure.md) takes it too: its bands come
at the density and the kinetic energy density of the field.

## The HSE06 hybrid

`functional="hse"` takes the hybrid HSE06 of
[Heyd, Scuseria and Ernzerhof (2003)](../reference/references.md#heyd2003): a quarter of
the exchange of short range is the exact exchange of the bands, screened as
erfc(ω r)/r with ω = 0.106 1/bohr, and the rest PBE, so that band gaps come much nearer
experiment than those of PBE. It takes Γ alone, real bands, or a mesh of k-points, with
spin or without:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell: a large System; silicon: a crystal of silicon; both periodic along a, b and c
dft = DFT(500.0, kpoints=(1, 1, 1), functional="hse")
result = dft.compute(cell, ("energy", "forces"))  # a large cell, at Γ

dft = DFT(500.0, kpoints=(4, 4, 4), functional="hse")
result = dft.compute(silicon, ("energy", "virial"))  # the whole mesh, 64 k-points
```

The exact exchange of the occupied bands is built from the products of every pair of
them on the grid of the density, compressed as
[Lin (2016)](../reference/references.md#lin2016) does. A first field of PBE starts it.
The density then converges in the field of this exchange, until its residual is a tenth of
that of the first step, and the exchange is built again from the bands, until bands and
exchange agree: some five to eight times with a gap, tens of times or more for a metal
with few k-points and for degenerate levels partly filled, where each exchange changes
the bands by nearly as much as the last; `last["hybrid_steps"]` counts them. A field
that has not converged after three times `max_iterations` steps raises
`CalculationFailed` with its last energies: raise `max_iterations`, or `tolerance` where
it lies below the noise of the energy, some 5e-8 eV for an O₂⁻ ion in vacuum, which no
number of steps reaches. A `tolerance` below about 3e-10 eV (1e-11 hartree) can
reach the rounding of the exchange, and then only costs steps. At Γ with norm-conserving pseudopotentials and a `tolerance` of
3e-8 eV or more the products and their potentials are made in single precision, but in
double precision for the last exchange of the field and for the energy and the stress,
which then agree with those of double precision alone within the tolerance of the field.
With `restart=True` a computation whose atoms moved by at most 0.03 Å (root mean square)
since the last starts from its bands and exchange, without the field of PBE. The energy
is that of the last bands with their own exact exchange, `last["exchange_energy"]` its
share (eV), and the forces
and the stress are its derivatives (how to see the error that the grid leaves in them:
[forces and the grid of the density](convergence.md#forces-and-the-grid-of-the-density)).
On a mesh of k-points each band of k exchanges with
the occupied bands of every k' of the mesh, through the screened interaction at
k − k' + **G** (the q of Quantum ESPRESSO the same mesh), whose cost grows as the square of
its k-points. With the symmetry of the crystal the fields of PBE and HSE06 solve the
irreducible k-points alone, and the exchange takes the bands of each other k' of the mesh
as the images of those of its irreducible one: rotated and moved on the grid by the
operation that relates them, conjugated by time reversal. Silicon on 3 × 3 × 3 solves 4 of
the 27 k-points and agrees with the whole mesh to 1e-13 hartree; without symmetry, or
with `symmetry=False`, every k-point of the mesh is solved. Operations that do not take
the points of the FFT grid to each other are left out there: those whose translation lies
between the points, as crystals with atoms off their sites have, and those that mix two cell
vectors with different numbers of points, as in a centred cell given by (a, 0) and
(a/2, b/2). DFT+U and the
[constraint of the moments](constraints.md) take HSE06 as they take PBE, the occupations of
the orbitals carried from the field of PBE to the next. Noncollinear spins and spin-orbit
coupling take it on a mesh of k-points: each band is a spinor, and two bands exchange
through the product of their spinors summed over both components. Without spin-orbit
coupling the spinors of moments along any axis give the energy, the forces and the stress
of collinear spins, the energy to 1e-9 hartree and the forces to 5e-7 hartree/bohr: the
PBE part of spinors averages over directions, and the short-range exchange switches its
form inside that average. Spinors solve every k-point of the mesh, as time reversal and
the operations of the crystal turn the two components into each other, and they take no
band group. The first steps in single precision (`precision="mixed"`) hold the exact
exchange too, in single precision. Ultrasoft pseudopotentials and PAW datasets take HSE06
with spin or without: the product of two bands gains the augmentation charges of their
projections, on the sphere of four times the cutoff of the bands centred on **G** = 0 (the
`ecutfock` that Quantum ESPRESSO sets for them), and the exchange of each band adds
strengths to its projectors, which the forces and the stress take along with the
augmentation moving with the atoms. Inside the spheres of PAW atoms the exchange of the
valence is that of the all-electron partial waves less the pseudo ones, with the bare
Coulomb interaction as in Quantum ESPRESSO, and the one-center terms take the semilocal
part of HSE06. Silicon and aluminium agree with Quantum ESPRESSO to 1e-12 hartree in what
HSE06 adds to PBE, and a triplet Si₂ molecule with spin to 2e-8 hartree. With symmetry they solve the irreducible k-points, the projections of
the image of each band made at its own wave vector. They solve complex bands, at Γ too,
without spinors, DFT+U or band groups for now. The semilocal part of HSE06 depends on the
grid of the density more than PBE does, in Quantum ESPRESSO alike (silicon moves by
1e-4 to 1e-3 hartree between 30 and 32 points a side): compare energies on the same grid.
The short-range exchange of PBE does not vanish where the gradient of the density does,
at atoms and centres of inversion on points of the grid, and HSE06 keeps it there; Quantum
ESPRESSO skips such points, as it does for the gradient correction of PBE, which vanishes
there, so that its HSE06 energy depends on whether they lie on its grid (diamond silicon on
32 points a side moves by 9.4e-3 hartree off them, against 4.7e-7 for PBE).
A metal takes the smearings `"gaussian"`, `"fermi-dirac"` and `"marzari-vanderbilt"`.
`"methfessel-paxton"` raises `InvalidParameter`: its occupations fall to −0.035, and a spin
that holds no other electrons would have an exact exchange of the wrong sign.
With `comm` the pairs of spin and k-point are shared among pools as for PBE ([many
GPUs](gpus.md#many-gpus)), each pool
holding the occupied bands of every k-point on the grid for the exchange of its own, and
the processes of a band group, as for a large cell at Γ, share the exchange of the bands,
each process that of its part of them, each holding every occupied band whole.

### HSE06 bands

[`electronic_structure`](electronic-structure.md) takes HSE06 as any other functional, and
gives its bands, densities of states and projections at any wave vectors, on the mesh of
the field or off it:

<!-- skip-test -->
```python
from mdapy.properties.electronic import electronic_structure

dft = DFT(500.0, kpoints=(6, 6, 6), functional="hse", smearing="fixed")
structure = electronic_structure(silicon, dft)
bands = structure.band_structure("fcc", bands=8)
```

The occupied bands of the field stay as they are, and their exact exchange, summed over
the whole mesh of the field, acts on the bands of each wave vector. Nothing is interpolated.
The mesh of the field is what they converge with: in silicon (400 eV) the lowest eight bands
at six wave vectors, from the top of the valence band, are within 0.07 eV of those of a mesh
of 10 × 10 × 10 on 4 × 4 × 4, 0.012 eV on 6 × 6 × 6 and 0.002 eV on 8 × 8 × 8. On a Tesla
V100 the field on 6 × 6 × 6 takes 22 s, and a path of 51 wave vectors 28 s more.

Noncollinear spins and spin-orbit coupling take norm-conserving pseudopotentials with HSE06.
`mesh_error` and `magnetic_anisotropy` raise `InvalidParameter` with it, as do the bands where
several processes share those of one k-point.

## Free energies for hot electrons

LDA, PBE and the others are energies of electrons at zero temperature. Between
[hot electrons](hot-electrons.md) exchange weakens and correlation changes with the
temperature. Two functionals take this into account, free energies of exchange and
correlation at the `electron_temperature` of the calculator:

| `functional` | What | Spin |
|---|---|---|
| `"lda_gdsmfb"` | that of the uniform electron gas at the density of each point, by [Groth et al. (2017)](../reference/references.md#groth2017), fitted to quantum Monte Carlo of the gas at several spin polarizations | any |
| `"kdt16"` | with the gradient of the density too, by [Karasiev et al. (2018)](../reference/references.md#karasiev2018); PBE where the electrons are cold | none |

Where PBE would be taken for cold electrons, take `"kdt16"`:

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

The free energy has an entropy of its own, −∂F<sub>xc</sub>/∂T, beside that of the
occupations. `entropy_term` holds both, and so do the
[internal energy](warm-dense-matter.md#free-energy-and-internal-energy) and the
[Hugoniot](../properties/shock-hugoniot.md) made from it.

![The pressure of hot aluminium with a functional of cold and of hot electrons](images/thermal-xc-aluminium.png)

*Left: the pressure of fcc aluminium at 3.0 g/cm³ with the temperature of its electrons, with
PBE and with its free energy. Right: what the temperature in the functional changes, in LDA and GGA
(points, open with an ultrasoft pseudopotential), and the same of
[Karasiev et al. (2018)](../reference/references.md#karasiev2018) with PAW (lines, read off the file of their figure). [Verification](verification.md#exchange-and-correlation-of-hot-electrons)
compares the two.*

What matters is T over the Fermi temperature of the electrons, 135 000 K for aluminium at
its normal density. In the picture the pressure is up to 9 % lower at 60 000 to 70 000 K, and
2 to 5 % higher at 10 000 and 20 000 K. Where the ratio is small the functionals become those of
cold electrons. They differ from `"lda_pw"` and `"pbe"` by the fit of the uniform gas
underneath, by at most 0.3 mHa per electron at the densities of valence electrons
(r<sub>s</sub> of 2 to 20 bohr) and 1 mHa at r<sub>s</sub> = 1, without spin. Take the state before
a shock, and every other energy that is subtracted, with the same functional, at a low
`electron_temperature`.

Both take norm-conserving and ultrasoft pseudopotentials and mixed precision, and
`"lda_gdsmfb"` spin and noncollinear spins. There are no pseudopotentials made with them: those of LDA or PBE are taken.
PAW datasets, the dielectric response, the phonons of perturbation theory, the
electron-phonon coupling and
`hot_electrons`, whose calculator is that of the ground state, do not take them.

## Definition

- **Plane waves** of kinetic energy up to `encut` at each k-point of the mesh;
  k-points related by time reversal count once. The bands live on the FFT grid
  of four times the cutoff, the density and the potentials on that of
  `ecutrho`, chosen as Quantum ESPRESSO chooses them: along each vector at
  least 2 m + 1 points, m the largest Miller index of the sphere, with 2, 3
  and 5 as the only factors, and with the symmetry a multiple of the
  denominators of its fractional translations (4 in diamond). When the mesh is Γ alone, as for
  large cells, the bands are real: they keep half of the plane waves, the
  other half being their complex conjugates, with real Fourier transforms and
  real products of the bands, for the same results in less time and half the
  memory.
- **Ultrasoft pseudopotentials** solve H ψ = ε S ψ with the overlap
  S = 1 + Σ |β⟩ q ⟨β|; the strengths of the projectors of each atom follow the
  potential at every step, and the density adds the augmentation charges.
- **PAW** adds to that the one-center terms of each atom, on its radial mesh:
  the all-electron and pseudo densities of the occupations of its projectors,
  their Hartree and exchange-correlation energies, and the strengths these
  add to the projectors. The occupations are mixed along with the density, as
  Quantum ESPRESSO mixes them. The energy is Quantum ESPRESSO's total energy,
  without the energy of the frozen core.
- **The self-consistent field:** the bands by block Davidson, from the
  pseudo-orbitals of the free atoms at the start, the density from the free atoms made
  neutral (a file that holds the density of an ion, such as GBRV's Ni with 16 of its 18
  electrons, gets the missing ones in its most diffuse s pseudo-orbital) and mixed
  by Pulay's method in the metric of Kresse and Furthmüller with Kerker's
  preconditioner, from the last 8 steps (16 with noncollinear spins, whose moments
  turn slowly together). A run that does not converge raises. With `restart`, a run
  starts from the bands of the last, plane wave by plane wave, and from its
  density with the free atoms moved from where they were to where they are
  (`restart=True`, Quantum ESPRESSO's `pot_extrapolation='atomic'`); with
  `restart="second_order"` the density less its free atoms is extrapolated
  from the last three runs, d(t+1) = d(t) + α (d(t) − d(t−1)) + β (d(t−1) −
  d(t−2)), α and β fitted to the displacements of the atoms (one step: the
  atomic; two: α = 1, β = 0). A run of other k-points, bands, spins or a number of atoms
  starts cold, and so does one with an atom more than 0.25 Å from where it was in the last:
  up to about 0.2 Å a restart takes one to four steps fewer, beyond 0.3 Å none, and with
  spin it can end in another solution. A run that does not converge from the last starts
  again cold.
- **Symmetry:** the operations of the crystal that keep its atoms, their
  kinds and first moments, found by spglib to 1e-5 bohr. The k-points of the
  mesh reduce to the irreducible ones, k equivalent to R^T k and to −k. The
  output density is the average of its images on the sphere of reciprocal
  space, so the fractional translations need not fit the FFT grid; the
  occupations of the projectors and the one-center strengths of PAW are averaged
  with the rotations of the real harmonics, and the forces and the stress over
  the operations. A configuration without symmetry, as most of a training set,
  runs on the mesh with time reversal alone.
- **Forces** with Quantum ESPRESSO's correction for a density not quite
  self-consistent. Their mean, which only the FFT grid leaves, is taken out
  and kept in `last["net_force"]`.
- **The dipole correction** adds the sawtooth to the potential of each density, its
  energy and its forces on the ions, and the derivative of its energy under a strain at
  fixed fractions of the charges; with ultrasoft and PAW pseudopotentials the strengths
  of the projectors and the stress of the augmentation charges see the sawtooth too, as
  they see the rest of the potential.
- **The virial** is the derivative of the energy under a strain that keeps the
  Miller indices of the plane waves, as Quantum ESPRESSO's and VASP's stresses are.
  Energies at a fixed cutoff, as the labels of different volumes are, take more plane
  waves in a larger cell, and their derivative differs from it by the Pulay stress of
  the incomplete basis ([the Pulay stress](convergence.md#the-pulay-stress)).
