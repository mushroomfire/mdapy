---
hide:
  - toc
---

# Density functional theory

<p class="runs-on" markdown>**Runs on** an NVIDIA GPU, or an AMD GPU with ROCm · [How it was checked](verification.md) · [What it needs, and its limits](#what-it-needs-and-its-limits)</p>

This part computes the electrons, by plane-wave density functional theory. The `DFT`
object is a [calculator](../simulation/potentials/calculators.md): it gives energies,
forces and stresses to relaxations, molecular dynamics, phonons and training sets. From
the same ground state, `electronic_structure` gives what the electrons themselves do.

**Start here:** [A first calculation](first.md) goes from installing to the bands of
silicon; [The DFT calculator](dft.md) lists every parameter.

<div class="grid cards overview" markdown>

-   [![The valence density of silicon, on the bonds between neighboring atoms](images/electronic-density.png)](#the-calculator)

    **[The calculator](#the-calculator)**

    Functionals, cutoffs and meshes, a field that converges, logs, many GPUs.

-   [![The magnetization of iron around its atoms, as a surface in the cubic cell](images/electronic-magnetization.png)](#magnetism)

    **[Magnetism](#magnetism)**

    Magnetic states, held moments, spin-orbit coupling, spirals, exchange, anisotropy.

-   [![The bands of silicon along a path of its Brillouin zone, beside its density of states](images/electronic-silicon.png)](#electronic-structure)

    **[Electronic structure](#electronic-structure)**

    Bands and densities of states, bonds, charges, fields on the grid.

-   [![The phonon bands of silicon, beside their density of states](images/electronic-phonons.png)](#phonons-and-response)

    **[Phonons and response](#phonons-and-response)**

    Phonons without a supercell, dielectric tensors, electron-phonon coupling.

-   [![The spin density of the nitrogen-vacancy centre of diamond on the atoms around the vacancy](images/zero-field-nv.png)](#surfaces-and-defects)

    **[Surfaces and defects](#surfaces-and-defects)**

    Work functions, charge states, light absorbed and emitted, magnetic resonance.

-   [![The force on a proton along its path in aluminium, and its stopping power against its energy](images/stopping-power-aluminium.png)](#hot-electrons-and-fast-atoms)

    **[Hot electrons and fast atoms](#hot-electrons-and-fast-atoms)**

    Laser-heated metals, warm dense matter, electronic stopping.

</div>

## The calculator

<div class="features" markdown>

- **[The DFT calculator](dft.md)** Energy, forces and virial of a cell, to label a
  training set, relax a cell or run molecular dynamics. `DFT(encut, ...).compute`
- **[Pseudopotentials and functionals](functionals.md)** Norm-conserving, ultrasoft and
  PAW files; LDA, PBE, PBEsol, r2SCAN and HSE06; DFT+U. `pseudopotentials`, `functional`,
  `hubbard`
- **[Cutoffs, k-points and their errors](convergence.md)** Converge both, correct the
  Pulay stress, estimate the error of the mesh. `encut`, `kspacing`,
  `basis_correction`, `mesh_error`
- **[When the field does not converge](scf.md)** What to change first, and what next.
  `preconditioner`, `mixing`, `rescue`
- **[Logs, labels and restarts](logs.md)** The steps and parameters of each computation in
  a file; a start from an earlier ground state. `log`, `save`, `start`
- **[GPUs, memory and precision](gpus.md)** One cell, or many, shared among several GPUs;
  a large cell fitted in memory. `comm`, `precision`

</div>

## Magnetism

<div class="features" markdown>

- **[Magnetic states and first moments](magnetism.md)** Start a magnet as a ferro-, ferri-
  or antiferromagnet. `magmoms`
- **[Constrained moments](constraints.md)** The moment of each atom held at a value.
  `constrain_moments`
- **[Fixed total moment](fixed-moment.md)** The moment of the cell held at a value:
  fixed-spin-moment curves, spin states of defects. `total_magnetization`
- **[Noncollinear magnetism and spin-orbit coupling](noncollinear.md)** Moments that point
  anywhere, and spins coupled to the motion of the electrons. `magmoms` of vectors, `spin_orbit`
- **[Spin spirals](spin-spirals.md)** The energy of a spiral of any wave vector, in the
  cell of its atoms. `spin_spiral`
- **[Exchange interactions](exchange.md)** Those of a ferromagnet, with its spin waves and
  Curie temperature. `exchange`
- **[Dzyaloshinskii–Moriya interaction](dmi.md)** Of a ferromagnet without inversion
  symmetry. `spiralization`
- **[Magnetic anisotropy](magnetic-anisotropy.md)** The energy of the direction of the
  magnetization. `magnetic_anisotropy`

</div>

## Electronic structure

<div class="features" markdown>

- **[Electronic structure](electronic-structure.md)** What one ground state gives, and
  the energies at any wave vectors. `electronic_structure`, `energies`
- **[Bands and densities of states](bands.md)** Along a path, on a mesh, and the electrons
  at a temperature. `band_structure`, `dos`, `thermal`
- **[Projected densities of states](projections.md)** The share and the electrons of each
  orbital of each atom. `projected_dos`, `populations`
- **[Bonds, COHP and COOP](bonding.md)** How strongly pairs of atoms bond, state by state.
  `cohp`
- **[Unfolded bands](unfolding.md)** The bands of a supercell on the path of its primitive
  cell. `unfold`
- **[Densities and potentials on the grid](fields.md)** The density, the magnetization, the
  potential and the ELF. `density`, `magnetization`, `elf`
- **[Charges and moments of the atoms](charges.md)** By Hirshfeld's weights, by Bader's
  surfaces and by projections on the orbitals. `hirshfeld`, `bader`

</div>

## Phonons and response

<div class="features" markdown>

- **[Phonons by perturbation theory](dfpt.md)** The harmonic phonons of a crystal from its
  own cell. `phonons`
- **[Hessian labels](hessian-labels.md)** The second derivatives of the energy of a frame, and
  the change of its moments, for training a potential. `DFT(hessian=True)`
- **[Dielectric response](dielectric.md)** The high-frequency dielectric tensor and the Born
  effective charges of an insulator. `dielectric`
- **[Optical spectra](dielectric-function.md)** The refractive index, reflectivity and
  absorption of light, of hot metals too. `dielectric_function`
- **[Electron-phonon coupling](electron-phonon.md)** Of a metal: G of the two-temperature
  model, λ and α²F. `electron_phonon`

</div>

## Surfaces and defects

<div class="features" markdown>

- **[Slabs, dipoles and work functions](slabs.md)** The field across the vacuum corrected,
  the work function of each surface. `dipole_correction`, `work_function`
- **[Charged cells](charged-cells.md)** A defect in a charge state: electrons added or
  removed. `charge`
- **[Excited states of defects](excited-states.md)** Absorption, emission and the
  zero-phonon line, with an electron moved to another level. `excitation`
- **[Zero-field splitting](zero-field-splitting.md)** D and E of a spin of 1 or more, from
  the magnetic dipoles of its electrons. `zero_field_splitting`
- **[Hyperfine tensors](hyperfine.md)** Of all nuclei around the spin of a defect or a
  radical, with PAW datasets. `hyperfine`
- **[Charged defects](../properties/charged-defects.md)** In Properties: formation energies
  and transition levels, corrected for the size of the cell. `finite_size_correction`,
  `defect_formation_energy`
- **[Luminescence of defects](../properties/luminescence.md)** In Properties: the
  luminescence and absorption bands, with the phonons. `huang_rhys`

</div>

## Hot electrons and fast atoms

<div class="features" markdown>

- **[Hot electrons](hot-electrons.md)** Electrons far hotter than the atoms: heat capacity,
  pressure, coupling to the atoms. `electron_temperature`, `hot_electrons`
- **[Shocks and warm dense matter](warm-dense-matter.md)** Matter behind a strong shock or
  deep in a planet. `electron_temperature`,
  [`shock_hugoniot`](../properties/shock-hugoniot.md)
- **[Electronic stopping from TDDFT](electronic-stopping.md)** The energy a fast atom loses
  to the electrons, in real time; experimental. `electronic_stopping`

</div>

## A self-consistent field

Each computation, a call of `compute` or of `electronic_structure`, solves one
self-consistent field. The parameters of `DFT` that act on each stage are written beside
it:

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
    In["<b>System</b>: a periodic cell with elements<br/><i>pseudopotentials · functional · encut · ecutrho · kpoints · kspacing · symmetry</i>"]
    In --> Start["<b>first density</b>: the free atoms, and the first moments<br/><i>magmoms · start · restart</i>"]
    Start --> V["<b>potential</b> of the density<br/><i>functional · hubbard · dipole_correction · constrain_moments</i>"]
    V --> B["<b>bands</b> at each k-point, on the GPU<br/><i>bands · precision · kernels · comm</i>"]
    B --> O["<b>occupations</b> and the Fermi level<br/><i>smearing · sigma</i>"]
    O --> N["<b>new density</b> and magnetization, made symmetric<br/><i>symmetry · the moments held for the first steps</i>"]
    N --> M["<b>mixing</b> of the old and the new density<br/><i>mixing · magnetic_mixing · preconditioner · kerker</i>"]
    M --> Q{"changed by less<br/>than <i>tolerance</i>?"}
    Q -- "no" --> V
    Q -- "after max_iterations" --> X["CalculationFailed"]
    Q -- "yes" --> R["<b>energy, forces, stress</b><br/><i>basis_correction · hirshfeld · bader</i>"]
    R --> L["<b>result</b> · <b>last</b> · log · save"]
```

[When the self-consistent field does not converge](scf.md) says which of these parameters to change first. With `comm` several GPUs share the
k-points and spins of one cell, and with more GPUs than those, its bands: see
[Many GPUs](gpus.md#many-gpus).

## What it needs, and its limits

- **A GPU**: NVIDIA from the V100 on, with the GPU part of MDAPY
  (`pip install "mdapy[cuda12]"`), or AMD with ROCm: see
  [Installation](../getting-started/installation.md). It does not run without one.
- **Pseudopotentials** as UPF files, such as those of
  [PseudoDojo](http://www.pseudo-dojo.org) or
  [SSSP](https://www.materialscloud.org/discover/sssp), in a folder that
  `MDAPY_PSEUDO_DIR` or the argument `pseudopotentials` names.
- **Size**: cells of up to a few hundred atoms run on one GPU, and one cell can share
  several ([Performance](../performance/dft.md)).
- **Periodic cells only**: a molecule or a slab is computed with vacuum around it.
- **Excited states** are those of [an electron moved to another level](excited-states.md)
  and the electrons [around a fast atom](electronic-stopping.md) in real time, not GW;
  the [spectra of light](dielectric-function.md) are of independent electrons.
- **Trust**: [Verification](verification.md) compares it with another plane-wave code on
  the same input, and with all-electron codes.

## What comes out

`compute` returns the energy, forces and virial as every calculator does, so a DFT
result goes wherever a potential's does: into [minimization](../simulation/minimize.md),
[molecular dynamics](../simulation/running.md), [properties](../properties/index.md) and
[training sets](../mlip/index.md). The electronic structure gives tables and arrays for
[figures](../analysis/visualization/plots.md), and `VolumetricField` grids for
[isosurfaces](../analysis/isosurface.md) and files. The example
[A potential from DFT](../examples/dft-potential.md) goes from structures to labels to a
trained potential.
