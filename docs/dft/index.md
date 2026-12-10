# Density functional theory

This part computes the electrons. MDAPY solves the Kohn–Sham equations of a periodic
cell in plane waves on a GPU, with norm-conserving, ultrasoft and PAW pseudopotentials,
spin, noncollinear magnetism and spin-orbit coupling. The same `DFT` object serves two
uses: as a [calculator](../simulation/potentials/calculators.md) it gives energies,
forces and stresses to relaxations, molecular dynamics, phonons, elastic constants and
the labels of training sets; through `electronic_structure` it gives the bands, the
densities of states, the fields on the grid, the charges of the atoms and the magnetic
anisotropy.

!!! warning "Under development"
    MDAPY's density functional theory is new, and its speed is still being worked on.
    Its results are those of Quantum ESPRESSO on the same input, as
    [How it was checked](verification.md) shows.

**What it needs.** An NVIDIA GPU from the V100 on, with the GPU part of MDAPY
(`pip install "mdapy[cuda12]"`), or an AMD GPU with ROCm (see
[Installation](../getting-started/installation.md)); and pseudopotentials as UPF files,
such as those of [PseudoDojo](http://www.pseudo-dojo.org) or
[SSSP](https://www.materialscloud.org/discover/sssp), in a folder that
`MDAPY_PSEUDO_DIR` or the argument `pseudopotentials` names. Cells of up to a few
hundred atoms run on one GPU; one cell can also share several.

**What it does not do.** It does not run without a GPU. A molecule or a slab is
computed in a periodic cell with vacuum around it. Excited states beyond the dielectric
response, such as GW or time-dependent DFT, are not computed.

**Start here:** [Plane-wave DFT](dft.md) runs a first calculation and lists every
parameter; [Electronic structure](electronic-structure.md) draws the bands of silicon.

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

[When the self-consistent field does not converge](dft.md#when-the-self-consistent-field-does-not-converge)
says which of these parameters to change first.

## What follows from a ground state

```mermaid
flowchart LR
    G["<b>DFT</b><br/>a ground state"]
    G -- "compute" --> C["<b>a calculator</b>"]
    C --> C1["minimization · molecular dynamics · NEB"]
    C --> C2["phonons · elastic constants · equations of state"]
    C --> C3["labels of training sets"]
    G -- "electronic_structure" --> E["<b>ElectronicStructure</b>"]
    E --> E1["<b>energies</b>: bands · DOS · projected DOS<br/>unfolded bands · electrons at a temperature"]
    E --> E2["<b>fields</b>: density · magnetization · potential<br/>ELF · work function"]
    E --> E3["<b>atoms</b>: Bader · populations"]
    E --> E4["<b>responses</b>: dielectric tensor · phonons<br/>magnetic anisotropy"]
```

## What it can do

| To | Use | Page |
|---|---|---|
| **The calculator** | | |
| compute the energy, forces and virial of a cell | `DFT(encut, ...).compute` | [Plane-wave DFT](dft.md) |
| label a training set, relax a cell, run molecular dynamics | `DFT` as any calculator | [Plane-wave DFT](dft.md) |
| choose a functional: LDA, PBE, PBEsol, r2SCAN, HSE06; add DFT+U | `functional`, `hubbard` | [r2SCAN](dft.md#the-r2scan-meta-gga), [HSE06](dft.md#the-hse06-hybrid) |
| share one cell, or many cells, among several GPUs | `comm`, `mpirun` | [Many GPUs](dft.md#many-gpus) |
| write the steps and the parameters of each computation, start again from a ground state | `log`, `save`, `start` | [The log](dft.md#the-log-and-the-parameters-of-each-computation) |
| **Magnetism** | | |
| start a magnet in a chosen state: ferro-, ferri-, antiferromagnetic | `magmoms` | [First moments](dft.md#the-first-moments-and-the-magnetic-state) |
| hold the moment of each atom at a value | `constrain_moments` | [Constraints](dft.md#moments-held-by-a-constraint) |
| noncollinear moments and spin-orbit coupling | `magmoms` of vectors, `spin_orbit` | [Noncollinear](dft.md#noncollinear-magnetism), [spin-orbit](dft.md#spin-orbit-coupling) |
| the energy of the direction of the magnetization | `magnetic_anisotropy` | [Magnetic anisotropy](magnetic-anisotropy.md) |
| **Surfaces and charges** | | |
| correct the field across the vacuum of a slab | `dipole_correction` | [Slabs](dft.md#slabs-and-the-dipole-correction) |
| the work function of a surface | `work_function` | [Work functions](electronic-structure.md#results) |
| the charges and moments of the atoms: Hirshfeld, Bader, orbital populations | `hirshfeld`, `bader`, `populations` | [Charges](dft.md#charges-and-moments-of-the-atoms) |
| **Electronic structure** | | |
| band structures and densities of states | `band_structure`, `dos` | [Electronic structure](electronic-structure.md) |
| densities projected on the orbitals of the atoms | `projected_dos` | [Electronic structure](electronic-structure.md#results) |
| the bands of a supercell unfolded onto a primitive cell | `unfold` | [Electronic structure](electronic-structure.md#results) |
| the density, the magnetization, the potential and the ELF on the grid | `density`, `magnetization`, `elf` | [Electronic structure](electronic-structure.md#results) |
| the dielectric tensor and Born effective charges of an insulator | `dielectric` | [Electronic structure](electronic-structure.md#results) |
| phonons by density-functional perturbation theory | `phonons` | [Electronic structure](electronic-structure.md#results) |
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
