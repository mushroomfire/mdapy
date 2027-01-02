---
hide:
  - toc
---

# Density functional theory

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md) · [What it needs, and its limits](#what-it-needs-and-its-limits)</p>

Density functional theory computes a material from its electrons, without a fitted
potential. Use it when no potential describes your material, when a machine-learned
potential needs a training set, or when you want to know the bands, charges or magnetic
moments. MDAPY has its own implementation, which uses plane waves.

The `DFT` object is a [calculator](../simulation/potentials/calculators.md): it returns
energies, forces and stresses, so relaxations, molecular dynamics and phonons can use it
like any potential. For the electrons, pass the same object to `electronic_structure`.

**Start here:** [A first calculation](first.md) takes you from the installation to the bands
of silicon. [The DFT calculator](dft.md) explains every parameter.

<div class="grid cards overview" markdown>

-   [![The valence density of silicon, on the bonds between neighboring atoms](images/electronic-density.png)](#the-calculator)

    **[The calculator](#the-calculator)**

    Set up a calculation, converge it, and run it on one or several GPUs.

-   [![The magnetization of iron around its atoms, as a surface in the cubic cell](images/electronic-magnetization.png)](#magnetism)

    **[Magnetism](#magnetism)**

    Find the magnetic state of a crystal, and how strongly its moments couple.

-   [![The bands of silicon along a path of its Brillouin zone, beside its density of states](images/electronic-silicon.png)](#electronic-structure)

    **[Electronic structure](#electronic-structure)**

    Bands and densities of states, bonds, and where the electrons are.

-   [![The phonon bands of silicon, beside their density of states](images/electronic-phonons.png)](#phonons-and-response)

    **[Phonons and response](#phonons-and-response)**

    Phonons without a supercell, and the response to electric fields and light.

-   [![The spin density of the nitrogen-vacancy center of diamond on the atoms around the vacancy](images/zero-field-nv.png)](#surfaces-and-defects)

    **[Surfaces and defects](#surfaces-and-defects)**

    Work functions, charged defects, and the optical and magnetic signals of defects.

-   [![The force on a proton along its path in aluminum, and its stopping power against its energy](images/stopping-power-aluminium.png)](#hot-electrons-lasers-and-fast-atoms)

    **[Hot electrons, lasers and fast atoms](#hot-electrons-lasers-and-fast-atoms)**

    Metals heated by a laser, warm dense matter, and fast atoms slowed by electrons.

</div>

## The calculator

<div class="features" markdown>

- **[The DFT calculator](dft.md)** The energy, forces and virial of a cell, for
  relaxations, molecular dynamics and training sets. `DFT(encut, ...).compute`
- **[Pseudopotentials and functionals](functionals.md)** Which files it reads, and how to
  choose LDA, PBE, PBEsol, r2SCAN, HSE06 or DFT+U. `pseudopotentials`, `functional`,
  `hubbard`
- **[Cutoffs, k-points and their errors](convergence.md)** How large they must be for
  the accuracy you need, and how to correct the Pulay stress. `encut`, `kspacing`,
  `basis_correction`, `mesh_error`
- **[When the self-consistent field does not converge](scf.md)** What to change first, and
  what to try next. `preconditioner`, `mixing`, `rescue`
- **[Logs, labels and restarts](logs.md)** Following a calculation in a file, and starting
  from an earlier ground state. `log`, `save`, `start`
- **[GPUs, memory and precision](gpus.md)** Sharing one cell or many among several GPUs, and
  fitting a large cell in memory. `comm`, `precision`
- **[Orbital-free DFT](orbital-free.md)** Thousands of atoms of a simple metal, from the
  density of the electrons alone. `OrbitalFreeDFT`

</div>

## Magnetism

<div class="features" markdown>

- **[Magnetic states and first moments](magnetism.md)** Starting a magnet as a ferro-,
  ferri- or antiferromagnet, to find its magnetic state. `magmoms`
- **[Constrained moments](constraints.md)** The energy of a state in which each atom has a
  given moment. `constrain_moments`
- **[Fixed total moment](fixed-moment.md)** The same for the moment of the whole cell:
  fixed-spin-moment curves, spin states of defects. `total_magnetization`
- **[Noncollinear magnetism and spin-orbit coupling](noncollinear.md)** Moments that point
  in any direction, and spins that feel the motion of the electrons. `magmoms` of vectors,
  `spin_orbit`
- **[Spin spirals](spin-spirals.md)** The energy of a spiral of any wave vector, without a
  supercell. `spin_spiral`
- **[Exchange interactions](exchange.md)** How strongly the moments of a ferromagnet couple,
  its spin waves and its Curie temperature. `exchange`
- **[Exchange between all magnetic atoms](pair-exchange.md)** The same for antiferromagnets, ferrimagnets
  and alloys with several magnetic atoms in the cell, from one calculation. `pair_exchange`
- **[Dzyaloshinskii–Moriya interaction](dmi.md)** What twists the moments of a
  ferromagnet without inversion symmetry. `spiralization`
- **[Magnetic anisotropy](magnetic-anisotropy.md)** How the energy depends on the direction
  of the magnetization. `magnetic_anisotropy`

</div>

## Electronic structure

<div class="features" markdown>

- **[Electronic structure](electronic-structure.md)** What you can get from one ground
  state, and the band energies at any wave vectors. `electronic_structure`, `energies`
- **[Bands and densities of states](bands.md)** Bands along a path, densities of states on a
  mesh, and the electrons at a temperature. `band_structure`, `dos`, `thermal`
- **[Projected densities of states](projections.md)** How much each orbital of each
  atom contributes to a state, and how many electrons it has. `projected_dos`, `populations`
- **[Bonds, COHP and COOP](bonding.md)** How strongly pairs of atoms bond, state by state.
  `cohp`
- **[Unfolded bands](unfolding.md)** The bands of a supercell on the path of its primitive
  cell. `unfold`
- **[Densities and potentials on the grid](fields.md)** The density, the magnetization,
  the potential and the ELF as three-dimensional data. `density`, `magnetization`, `elf`
- **[Charges and moments of the atoms](charges.md)** How many electrons belong to each atom:
  Hirshfeld's weights, Bader's surfaces or projection on orbitals. `hirshfeld`, `bader`
- **[Exact exchange and RPA energies](rpa.md)** A better energy of a small cell than PBE,
  from all its bands, with the attraction between layers. `rpa`
- **[Quasiparticle energies with GW](gw.md)** Band gaps and bands of semiconductors and
  insulators, which LDA and PBE make too small. `gw`

</div>

## Phonons and response

<div class="features" markdown>

- **[Phonons by perturbation theory](dfpt.md)** The harmonic phonons of a crystal from its
  own cell. `phonons`
- **[Hessian labels](hessian-labels.md)** The second derivatives of the energy of a frame,
  and the change of its moments, for training a potential. `DFT(hessian=True)`
- **[Dielectric response](dielectric.md)** The high-frequency dielectric tensor and the Born
  effective charges of an insulator. `dielectric`
- **[Optical spectra](dielectric-function.md)** The refractive index, reflectivity and
  absorption of light, of hot metals too. `dielectric_function`
- **[Energy loss at finite momentum](energy-loss.md)** The plasmons and other losses that EELS
  and inelastic X-ray scattering see, with the electrons responding to each other. `energy_loss`
- **[Electron-phonon coupling](electron-phonon.md)** How fast the electrons of a metal heat
  its atoms: G of the two-temperature model, λ and α²F. `electron_phonon`

</div>

## Surfaces and defects

<div class="features" markdown>

- **[Slabs, dipoles and work functions](slabs.md)** The work function of each surface,
  with the electric field across the vacuum corrected. `dipole_correction`,
  `work_function`
- **[STM images](stm.md)** What a scanning tunneling microscope sees of a surface at a
  voltage, and the density of the states between two energies. `stm`, `local_dos`
- **[Charged cells](charged-cells.md)** Electrons added or removed, for a defect in a charge
  state. `charge`
- **[Excited states of defects](excited-states.md)** Absorption, emission and
  the zero-phonon line, by moving an electron to another level. `excitation`
- **[Zero-field splitting](zero-field-splitting.md)** D and E of a defect with a spin of 1
  or more, from the magnetic dipoles of its electrons. `zero_field_splitting`
- **[Hyperfine tensors](hyperfine.md)** How the spin of a defect or a radical couples to
  the nuclei around it, with PAW datasets. `hyperfine`
- **[Electric field gradients](field-gradients.md)** The quadrupole couplings of the nuclei in
  NMR and the splitting of Mössbauer lines, with PAW datasets. `field_gradients`
- **[Charged defects](../properties/charged-defects.md)** In Properties: formation energies
  and transition levels, corrected for the size of the cell. `finite_size_correction`,
  `defect_formation_energy`
- **[Luminescence of defects](../properties/luminescence.md)** In Properties: the
  luminescence and absorption bands, with the phonons. `huang_rhys`

</div>

## Hot electrons, lasers and fast atoms

<div class="features" markdown>

- **[Hot electrons](hot-electrons.md)** Heat capacity, pressure and coupling to the atoms
  when the electrons are far hotter than the atoms. `electron_temperature`,
  `hot_electrons`
- **[Shocks and warm dense matter](warm-dense-matter.md)** Matter behind a strong
  shock or deep in a planet. `electron_temperature`,
  [`shock_hugoniot`](../properties/shock-hugoniot.md)
- **[Electronic stopping from TDDFT](electronic-stopping.md)** The energy a fast atom
  loses to the electrons, followed in real time (experimental). `electronic_stopping`
- **[Laser pulses from TDDFT](laser-pulses.md)** The energy a crystal absorbs from a
  femtosecond pulse, and the spectrum after a kick, in real time (experimental).
  `laser_excitation`, `kick_spectrum`

</div>

## A self-consistent field

Every call of `compute` or `electronic_structure` solves one self-consistent field. MDAPY
starts from the electron density of free atoms, computes the potential of this density and
the electrons in that potential, and repeats this with an improved density until the change
is smaller than `tolerance`. The diagram shows these stages and, in italics, the parameters
of `DFT` that act on each of them:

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

If the loop does not converge, [When the self-consistent field does not converge](scf.md)
says which of these parameters to change first. With `comm`, several GPUs share the k-points
and spins of one cell; if there are more GPUs than those, they share its bands too ([Many
GPUs](gpus.md#many-gpus)).

## What it needs, and its limits

- **A GPU** and the GPU part of MDAPY. The DFT does not run on the processor alone.
  [Installation](../getting-started/installation.md#on-a-gpu) lists the GPUs that work.
- **Pseudopotentials** as UPF files, such as those of
  [PseudoDojo](http://www.pseudo-dojo.org) or
  [SSSP](https://www.materialscloud.org/discover/sssp). Tell MDAPY their folder with the
  environment variable `MDAPY_PSEUDO_DIR` or the argument `pseudopotentials`.
- **Size.** One GPU can compute cells of up to a few hundred atoms, and several GPUs can
  share one cell. [Performance](../performance/dft.md) shows how long this takes.
- **Periodic cells only.** To compute a molecule or a slab, put vacuum around it.
- **Excited states** in three cases only: [an electron moved to another
  level](excited-states.md), electrons in real time, [around a fast
  atom](electronic-stopping.md) or [in a laser pulse](laser-pulses.md), and the [energy
  loss](energy-loss.md) of fast electrons and X-rays. There is no GW, and
  the [optical spectra](dielectric-function.md) treat the electrons as independent.
- **Accuracy.** [Verification](verification.md) compares the results with those of another
  plane-wave code on the same input, and with all-electron codes.

## What comes out

A DFT result has the same form as the result of a potential, so you can use it in the same
places: [minimization](../simulation/minimize.md), [molecular
dynamics](../simulation/running.md), [properties](../properties/index.md) and [training
sets](../mlip/index.md). The electronic structure comes as tables and arrays that you can
[plot](../analysis/visualization/plots.md), and as `VolumetricField` grids that you can draw
as [isosurfaces](../analysis/isosurface.md) or write to files. The example
[A potential from DFT](../examples/dft-potential.md) goes from structures to labels to a
trained potential.
