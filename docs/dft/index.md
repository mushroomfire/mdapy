# Density functional theory

This part computes the electrons. MDAPY solves the Kohn–Sham equations of a periodic
cell in plane waves on a GPU, with norm-conserving, ultrasoft and PAW pseudopotentials,
spin, noncollinear magnetism and spin-orbit coupling. The same `DFT` object serves two
uses: as a [calculator](../simulation/potentials/calculators.md) it gives energies,
forces and stresses to relaxations, molecular dynamics, phonons, elastic constants and
the labels of training sets; through `electronic_structure` it gives the bands, the
densities of states, the fields on the grid, the charges of the atoms and the magnetic
anisotropy.

Its results are those of Quantum ESPRESSO on the same input:
[How it was checked](verification.md) compares the two feature by feature, and with
all-electron codes.

**What it needs.** An NVIDIA GPU from the V100 on, with the GPU part of MDAPY
(`pip install "mdapy[cuda12]"`), or an AMD GPU with ROCm (see
[Installation](../getting-started/installation.md)); and pseudopotentials as UPF files,
such as those of [PseudoDojo](http://www.pseudo-dojo.org) or
[SSSP](https://www.materialscloud.org/discover/sssp), in a folder that
`MDAPY_PSEUDO_DIR` or the argument `pseudopotentials` names. Cells of up to a few
hundred atoms run on one GPU; one cell can also share several.

**What it does not do.** It does not run without a GPU. A molecule or a slab is
computed in a periodic cell with vacuum around it. Of excited states it computes those of
[an electron moved to another level](excited-states.md) and the electrons
[around a fast atom](electronic-stopping.md) in real time, not GW or optical spectra.

**Start here:** [A first calculation](first.md) goes from installing to the bands of
silicon; [The DFT calculator](dft.md) lists every parameter.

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

[When the self-consistent field does not converge](scf.md)
says which of these parameters to change first. With `comm` several GPUs share the
k-points and spins of one cell, and with more GPUs than those, its bands: see
[Many GPUs](gpus.md#many-gpus).

## What follows from a ground state

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TB
    G["<b>DFT</b><br/>a ground state"]
    G -- "compute" --> C["<b>a calculator</b>"]
    C --> CL["minimization · molecular dynamics · NEB<br/>phonons · elastic constants<br/>equations of state<br/>labels of training sets"]
    G -- "electronic_structure" --> E["<b>ElectronicStructure</b>"]
    E --> EL["<b>energies</b>: bands · DOS · projected DOS<br/>unfolded bands · electrons at a temperature<br/><b>fields</b>: density · magnetization<br/>potential · ELF · work function<br/><b>atoms</b>: Bader · populations · COHP of bonds<br/><b>responses</b>: dielectric tensor · phonons<br/>magnetic anisotropy · zero-field splitting · hyperfine tensors"]
```

The pages: [bands and densities of states](bands.md),
[projected densities of states](projections.md), [bonds](bonding.md), [unfolded bands](unfolding.md),
[fields on the grid](fields.md), [charges and moments of the atoms](charges.md),
[dielectric response](dielectric.md), [phonons by perturbation theory](dfpt.md),
[magnetic anisotropy](magnetic-anisotropy.md), [zero-field splitting](zero-field-splitting.md), [hyperfine tensors](hyperfine.md),
[electron-phonon coupling](electron-phonon.md); the [electronic structure](electronic-structure.md)
gives the whole interface.

## What it can do

| To | Use | Page |
|---|---|---|
| **The calculator** | | |
| compute the energy, forces and virial of a cell; label a training set, relax a cell, run molecular dynamics | `DFT(encut, ...).compute` | [The DFT calculator](dft.md) |
| choose the pseudopotentials and a functional: LDA, PBE, PBEsol, r2SCAN, HSE06; add DFT+U | `pseudopotentials`, `functional`, `hubbard` | [Pseudopotentials and functionals](functionals.md) |
| converge the cutoff and the mesh, correct the Pulay stress, estimate the error of the mesh | `encut`, `kspacing`, `basis_correction`, `mesh_error` | [Cutoffs, k-points and their errors](convergence.md) |
| get a field to converge | `preconditioner`, `mixing` | [When the field does not converge](scf.md) |
| write the steps and the parameters of each computation, start again from a ground state | `log`, `save`, `start` | [Logs, labels and restarts](logs.md) |
| share one cell, or many cells, among several GPUs; fit a cell in memory | `comm`, `precision` | [GPUs, memory and precision](gpus.md) |
| **Magnetism** | | |
| start a magnet in a chosen state: ferro-, ferri-, antiferromagnetic | `magmoms` | [Magnetic states](magnetism.md) |
| hold the moment of each atom at a value | `constrain_moments` | [Constrained moments](constraints.md) |
| hold the moment of the cell at a value: fixed-spin-moment curves, spin states of defects | `total_magnetization` | [Fixed total moment](fixed-moment.md) |
| noncollinear moments and spin-orbit coupling | `magmoms` of vectors, `spin_orbit` | [Noncollinear magnetism](noncollinear.md) |
| the energy of a spin spiral of any wave vector, in the cell of its atoms | `spin_spiral` | [Spin spirals](spin-spirals.md) |
| the exchange interactions of a ferromagnet, its spin waves and Curie temperature | `exchange` | [Exchange interactions](exchange.md) |
| the Dzyaloshinskii–Moriya interaction of a crystal without inversion | `spiralization` | [Dzyaloshinskii–Moriya interaction](dmi.md) |
| the energy of the direction of the magnetization | `magnetic_anisotropy` | [Magnetic anisotropy](magnetic-anisotropy.md) |
| **Surfaces and charges** | | |
| correct the field across the vacuum of a slab; the work functions of its surfaces | `dipole_correction`, `work_function` | [Slabs and work functions](slabs.md) |
| compute a defect in a charge state: a cell with electrons added or removed | `charge` | [Charged cells](charged-cells.md) |
| absorption, emission and the zero-phonon line of a defect: an electron moved to another level | `excitation` | [Excited states](excited-states.md) |
| the luminescence and absorption bands of a defect, with its phonons | `huang_rhys` | [Luminescence of defects](../properties/luminescence.md) |
| the formation energy of a charged defect and its transition levels, corrected for the size of the cell | `finite_size_correction`, `defect_formation_energy` | [Charged defects](../properties/charged-defects.md) |
| the charges and moments of the atoms by Hirshfeld and Bader | `hirshfeld`, `bader` | [Charges and moments](charges.md) |
| **Electronic structure** | | |
| the energies at any wave vectors; what follows from one field | `electronic_structure`, `energies` | [Electronic structure](electronic-structure.md) |
| band structures, densities of states, electrons at a temperature | `band_structure`, `dos`, `thermal` | [Bands and densities of states](bands.md) |
| electrons far hotter than the atoms: their heat capacity, pressure and coupling to the atoms | `electron_temperature`, `hot_electrons` | [Hot electrons](hot-electrons.md) |
| matter behind a shock, or as hot and dense as in a planet | `electron_temperature`, [`shock_hugoniot`](../properties/shock-hugoniot.md) | [Shocks and warm dense matter](warm-dense-matter.md) |
| the energy a fast atom loses to the electrons, by time-dependent DFT in real time: tables for `ElectronicStopping` | `electronic_stopping` | [Electronic stopping](electronic-stopping.md) |
| densities of states and populations of the orbitals of the atoms | `projected_dos`, `populations` | [Projected densities of states](projections.md) |
| the bonds of pairs of atoms: COHP, COOP and their integrals | `cohp` | [Bonds, COHP and COOP](bonding.md) |
| the hyperfine tensors of the nuclei of a defect or a radical | `hyperfine` | [Hyperfine tensors](hyperfine.md) |
| the zero-field splitting of the triplet of a defect or a molecule, D and E in MHz | `zero_field_splitting` | [Zero-field splitting](zero-field-splitting.md) |
| the bands of a supercell unfolded onto a primitive cell | `unfold` | [Unfolded bands](unfolding.md) |
| the density, the magnetization, the potential and the ELF on the grid | `density`, `magnetization`, `elf` | [Densities and potentials](fields.md) |
| the dielectric tensor and Born effective charges of an insulator | `dielectric` | [Dielectric response](dielectric.md) |
| phonons by density-functional perturbation theory | `phonons` | [Phonons by perturbation theory](dfpt.md) |
| how strongly the electrons of a metal couple to its phonons: G of the two-temperature model, λ, α²F | `electron_phonon` | [Electron-phonon coupling](electron-phonon.md) |
| **Checks** | | |
| the comparison with Quantum ESPRESSO and all-electron codes | | [How it was checked](verification.md) |
| its speed | | [Performance](../performance/dft.md) |

## What comes out

`compute` returns the energy, forces and virial as every calculator does, so a DFT
result goes wherever a potential's does: into [minimization](../simulation/minimize.md),
[molecular dynamics](../simulation/running.md), [properties](../properties/index.md) and
[training sets](../mlip/index.md). The electronic structure gives tables and arrays for
[figures](../analysis/visualization/plots.md), and `VolumetricField` grids for
[isosurfaces](../analysis/isosurface.md) and files. The example
[A potential from DFT](../examples/dft-potential.md) goes from structures to labels to a
trained potential.
