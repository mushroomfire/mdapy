---
hide:
  - navigation
---

# ![MDAPY](assets/mdapy-logo.png#only-light){ width="420" } ![MDAPY](assets/mdapy-logo-dark.png#only-dark){ width="420" } { .logo }

MDAPY is an **all-in-one Python toolkit for atomistic simulation**. It builds
structures, computes their energies and forces with **classical potentials,
machine-learned potentials or its own plane-wave DFT**, **trains
machine-learned potentials ([MIRAP](simulation/potentials/mirap.md))** on the GPU, runs
**molecular dynamics on processors and GPUs**, computes the **properties of materials**, and **analyzes and
draws** the results. **It requires only NumPy, polars, matplotlib, spglib and
seekpath.**

!!! note "MDAPY 2.0 is a complete rewrite"
    It is not compatible with MDAPY 1.x. [From MDAPY 1.x](getting-started/from-1x.md)
    gives the 2.0 way of each common call; the code of 1.x stays on the branch
    [`1.x`](https://github.com/mushroomfire/mdapy/tree/1.x).

## The parts

<div class="grid cards overview" markdown>

-   [![Three polycrystals: the grains, their boundaries alone, and columnar grains from above](structures/build/images/polycrystals.png)](structures/index.md)

    **[Structures](structures/index.md)**

    The `System`, a table of atoms in a box. Crystals, alloys, defects, dislocations and
    polycrystals; eight file formats; systems shared with ASE, OVITO, pymatgen and freud.

-   [![A copper crystal in gray and the atoms that arrived on it](simulation/images/deposition.png)](simulation/index.md)

    **[Simulation](simulation/index.md)**

    Potentials from EAM to MIRAP, and any LAMMPS or ASE calculator; minimization, energy
    paths and Monte Carlo; molecular dynamics on processors and GPUs, with loading, shock,
    films, radiation, spins and path integrals.

-   [![The valence density of silicon, on the bonds between neighboring atoms](dft/images/electronic-density.png)](dft/index.md)

    **[DFT](dft/index.md)**

    Plane-wave density functional theory on NVIDIA and AMD GPUs: labels and relaxations,
    magnetism with spin–orbit coupling, bands, bonds and charges, phonons, and defects.

-   [![The phonon bands of copper beside their density of states](properties/images/phonons.png)](properties/index.md)

    **[Properties](properties/index.md)**

    Defect energies, elastic constants, phonons, thermal conductivity, free energies,
    melting points and phase diagrams, each one call, nearly all with any calculator.

-   [![A copper polycrystal: fcc grains in blue, and the atoms of their boundaries alone](analysis/images/cna.png)](analysis/index.md)

    **[Analysis](analysis/index.md)**

    More than 50 analyses of structure, order, scattering, defects and dynamics;
    ray-traced pictures, movies, plots and fits.

-   [![Candidate frames on a map of their descriptors, the chosen ones far from the training set](mlip/images/selection.png)](mlip/index.md)

    **[MLIP](mlip/index.md)**

    Machine-learned potentials: [MIRAP](simulation/potentials/mirap.md) trained on the GPU;
    training sets made, labelled, checked and chosen; the errors, the uncertainty and the
    validation of a model; active learning.

</div>

## How they fit together

A simulation takes a `System` and a calculator of its energies and forces, a potential or
the DFT; properties and analyses come out of it. MLIP joins the two kinds of calculator:
the DFT labels training sets, and a potential trained on them, a
[MIRAP](simulation/potentials/mirap.md) model above all, comes back as a calculator.

<div class="mdapy-map" markdown>

<div class="map-layer" markdown>
<span class="map-tag">Build</span>

[:gem: **Structures**<small>build · read · convert · crystals, defects, files</small>](structures/index.md){ .map-box }

</div>

<div class="map-down">↓ a System</div>

<div class="map-layer" markdown>
<span class="map-tag">Energies and forces</span>

[:atom: **DFT**<small>plane waves on GPUs</small>](dft/index.md){ .map-box }
<span class="map-link">labels</span>
[:brain: **MLIP**<small>training sets · training · errors</small>](mlip/index.md){ .map-box .map-bridge }
<span class="map-link">model</span>
[:gear: **Potentials**<small>EAM · MIRAP · LAMMPS</small>](simulation/potentials/calculators.md){ .map-box }

</div>

<div class="map-down">↓ a calculator</div>

<div class="map-layer" markdown>
<span class="map-tag">Simulate</span>

[:rocket: **Simulation**<small>minimization · molecular dynamics · NEB, on processors and GPUs</small>](simulation/index.md){ .map-box .map-core }

</div>

<div class="map-down">↓ frames</div>

<div class="map-layer" markdown>
<span class="map-tag">Results</span>

[:triangular_ruler: **Properties**<small>elastic · phonons · heat · melting</small>](properties/index.md){ .map-box }
[:microscope: **Analysis**<small>structures · defects · pictures, of any file too</small>](analysis/index.md){ .map-box }

</div>

</div>

## Where to start

- **New to MDAPY**: the [quick tour](getting-started/quick-tour.md), then the
  [lessons](getting-started/learn/table.md), eight short pages from a first crystal to a
  crystal under load.
- **Analyzing structures and trajectories** from LAMMPS, VASP or elsewhere: lessons
  [1](getting-started/learn/table.md) to [4](getting-started/learn/your-files.md),
  then [Analysis](analysis/index.md).
- **Running simulations**: lessons [5](getting-started/learn/energy.md) to
  [8](getting-started/learn/load.md), then [Simulation](simulation/index.md) and
  [Properties](properties/index.md).
- **DFT**, for training sets, relaxations or electronic structure:
  [DFT](dft/index.md).
- **Machine-learned potentials**: [MIRAP](simulation/potentials/mirap.md),
  [training a model](mlip/training.md), [MLIP](mlip/index.md) and the [examples](examples/crconi.md).

## Molecular dynamics

MDAPY runs molecular dynamics with its own engine, on the processor, entirely on an NVIDIA
or AMD [GPU](simulation/gpu.md), or [over many processes](simulation/processes.md); the
same calls run [in LAMMPS](simulation/in-lammps.md) too. It is made for materials and
machine-learned potentials, and its features serve mechanical and thermal simulations:
[ensembles](simulation/ensembles.md), [groups and controls](simulation/controls.md),
[deformation](simulation/deformation.md), [indentation](simulation/indentation.md),
[shock](simulation/shock.md), thermal conductivity by
[Green–Kubo](properties/green-kubo.md), [HNEMD](properties/hnemd.md) and
[NEMD](properties/nemd.md), [free energies](properties/free-energy.md) and
[melting points](properties/melting-point.md). Molecular force fields, with bonds and
angles, are not its aim.

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Deform

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))
copper = EAM.zhou(["Cu"])  # EAM.zhou(["Cu"], device="cuda") runs on the GPU
with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(300, seed=1)
    md.run(2500, ensemble="npt", temperature=300, pressure=0.0)
    md.run(2500, ensemble="nvt", temperature=300, controls=[Deform(xx=0.02)])
    stress = md.thermo["stress"]  # the stress as copper is stretched along x
```

## Machine-learned potentials

[MIRAP](simulation/potentials/mirap.md) is MDAPY's main machine-learned potential, and
MDAPY supports it natively, from the training to the simulation, without PyTorch and
without another program:

- **Training.** [`train_mirap`](mlip/training.md) trains a model on your own frames,
  entirely on an NVIDIA GPU, with the recipe of
  [mirap](https://github.com/mushroomfire/mirap) ([times](performance/mirap-training.md)).
- **Molecular dynamics.** A model runs on the processor or the GPU, on [several
  GPUs](simulation/processes.md) too, and drives the [Monte Carlo of
  swaps](simulation/swap-monte-carlo.md) that orders an alloy, the [spin-lattice
  dynamics](simulation/spin-lattice.md) of a magnet and the
  calculations of [properties](properties/index.md).
- **Around them.** The [MLIP](mlip/index.md) part makes, labels and chooses the training
  sets, runs the whole loop by itself ([active learning](mlip/active-learning.md)) and
  checks a model against its reference ([validation](mlip/validation.md)).

Universal models of 89 elements, H to Bi and Ac to Pu, in five sizes from the fastest to
the most accurate, are [ready to use](https://github.com/mushroomfire/MIRAP_models).

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP
from mdapy.mlip import train_mirap
from mdapy.simulation import MolecularDynamics

# frames.xyz: your structures with their energies, forces and virials
training = train_mirap("alloy", "frames.xyz", valid=0.1, preset="M")
print(training.errors["valid"])  # the errors on the frames held out

mirap = MIRAP(training.model, device="cuda")
crystal = build_crystal("fcc", 3.6, elements="Ni", repeat=(20, 20, 20))
with MolecularDynamics(crystal, mirap, timestep=0.002) as md:
    md.velocities(300, seed=1)
    md.run(5000, ensemble="npt", temperature=300, pressure=0.0)
    volume = md.thermo["volume"]  # the volume of the crystal at 300 K
```

## Density functional theory

MDAPY's [plane-wave DFT](dft/index.md) runs on a GPU and is a calculator like any other:
it labels training sets, relaxes cells, runs molecular dynamics and computes phonons, and
its self-consistent field gives the [electronic structure](dft/electronic-structure.md).
Its results are those of Quantum ESPRESSO on the same input, feature by feature
([Verification](dft/verification.md)).

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell

silicon = primitive_cell(build_crystal("diamond", 5.431, elements="Si"))
dft = DFT(500.0, kspacing=0.2, smearing="fixed")  # eV, 1/Å
result = dft.compute(silicon, ("energy", "forces", "virial"))
structure = electronic_structure(silicon, dft)
bands = structure.band_structure("fcc", bands=8)  # Γ–X–U|K–Γ–L–W–X
dos = structure.dos(14, bands=8)  # states per eV, 14 × 14 × 14 wave vectors
```

## Why MDAPY

- **All in one.** From the first structure through the simulation and the analysis to the
  last picture, with one `System` and one calculator interface.
- **Its own molecular dynamics and DFT.** Both are written in MDAPY, not wrapped from
  other programs: [molecular dynamics](simulation/index.md) runs on the processor, on
  NVIDIA and AMD GPUs and over many processes, and the [plane-wave DFT](dft/index.md) runs
  whole on NVIDIA and AMD GPUs, with magnetism, spin–orbit coupling and hybrid
  functionals.
- **Machine-learned potentials from end to end.** [MIRAP](simulation/potentials/mirap.md) is
  native: MDAPY [trains](mlip/training.md) a model on the GPU, without PyTorch, runs it in
  its own molecular dynamics on processors and GPUs, and makes, labels and checks the
  [training sets](mlip/index.md).
- **Rich.** More than 50 [analyses](analysis/index.md); defect energies, elastic
  constants, phonons, thermal conductivity, free energies, melting points and phase
  diagrams ([Properties](properties/index.md)); potentials from EAM to MIRAP. Each is one
  call, and nearly every property runs with any calculator.
- **Light.** It requires only [NumPy](https://numpy.org), [polars](https://pola.rs),
  [matplotlib](https://matplotlib.org), [spglib](https://spglib.readthedocs.io) and
  [seekpath](https://seekpath.readthedocs.io); packages such as
  [ASE](https://wiki.fysik.dtu.dk/ase/) are optional, and it carries no third-party code.
- **Robust.** Tests cover more than 99 % of the code and compare each feature with analytic
  results and mature software, on Linux, macOS and Windows; results are the same for any
  number of threads.
- **Fast.** The heavy parts run in C++ on a [parallel engine](structures/parallelism.md)
  of its own, and molecular dynamics and the DFT run whole on the GPU
  ([benchmarks](performance/index.md)).
- **Interoperable.** Systems go to and from [ASE](structures/interop/ase.md),
  [OVITO](structures/interop/ovito.md), [pymatgen](structures/interop/pymatgen.md) and
  [freud](structures/interop/freud.md); the files of LAMMPS, VASP and GPUMD are read and
  written; any [ASE calculator](simulation/potentials/ase-calculators.md) or
  [LAMMPS](simulation/potentials/lammps.md) interaction is a calculator.
- **Predictable.** Names say what the code does, a `System` never changes in place, every
  analysis has the form `compute(system)`, each concept has one name
  ([Glossary](reference/glossary.md)), and one unit system runs through everything
  ([Units and conventions](reference/units.md)).
- **Stable.** Nothing is taken away before 3.0, and a result changes only to fix a bug,
  named in the release notes ([Compatibility](about/compatibility.md)).

## Install

```bash
pip install mdapy
# the GPU part for NVIDIA GPUs (CUDA 12): Linux x86-64 and ARM, Windows x86-64
pip install "mdapy[cuda12]"
# the GPU part for AMD GPUs (ROCm 6): Linux x86-64, Instinct MI200 and MI300 series
pip install "mdapy[rocm6]"
```

[Installation](getting-started/installation.md) describes the other ways to install it,
how to build the GPU part for other AMD GPUs and the optional packages. Code written for
1.x keeps working with `pip install "mdapy<2"`.

## Citing MDAPY

If MDAPY contributes to a publication, please cite
[Wu and Shao (2023)](reference/references.md#wu2023), and the papers that
the pages of the features you use ask to cite.
[Papers citing MDAPY](about/citations.md) lists, by year, the papers that cite it;
the [release notes](about/release-notes.md) say what each release contains.
