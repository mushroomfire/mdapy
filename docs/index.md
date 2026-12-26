---
hide:
  - navigation
---

# ![MDAPY](assets/mdapy-logo.png#only-light){ width="420" } ![MDAPY](assets/mdapy-logo-dark.png#only-dark){ width="420" } { .logo }

MDAPY is a Python package for **atomistic simulation**: you can build a structure, simulate
it, analyze the result and draw it in one script. It has its own **plane-wave density
functional theory (DFT)**, its own **molecular dynamics (MD) engine**, and native support
for the **machine-learned potential (MLIP) [MIRAP](simulation/potentials/mirap.md)**, from
the training set to the simulation. Calculations are accelerated on **GPUs and multi-core
CPUs**.

!!! note "MDAPY 2.0 is a complete rewrite"
    Scripts written for MDAPY 1.x have to be adapted. [From MDAPY 1.x](getting-started/from-1x.md)
    shows how to write each common call now. Until then, `pip install "mdapy<2"` installs
    the old version, whose code is on the branch
    [`1.x`](https://github.com/mushroomfire/mdapy/tree/1.x).

## The parts

<div class="grid cards overview" markdown>

-   [![Three polycrystals: the grains, their boundaries alone, and columnar grains from above](structures/build/images/polycrystals.png)](structures/index.md)

    **[Structures](structures/index.md)**

    Build crystals, alloys, defects and polycrystals, read eight file formats and write
    five of them, or exchange structures with ASE, OVITO, pymatgen and freud.

-   [![The valence density of silicon, on the bonds between neighboring atoms](dft/images/electronic-density.png)](dft/index.md)

    **[DFT](dft/index.md)**

    Compute a material from its electrons with plane waves: energies and forces, magnetism
    with spin–orbit coupling, bands, bonds and charges, phonons, and defects.

-   [![Candidate frames on a map of their descriptors, the chosen ones far from the training set](mlip/images/selection.png)](mlip/index.md)

    **[MLIP](mlip/index.md)**

    Make a training set, train or fine-tune a [MIRAP](simulation/potentials/mirap.md) model
    on it, and find out how far the model can be trusted.

-   [![A copper crystal in gray and the atoms that arrived on it](simulation/images/deposition.png)](simulation/index.md)

    **[Simulation](simulation/index.md)**

    Relax structures, find energy barriers and run MD or Monte Carlo, with a potential of
    MDAPY or any LAMMPS or ASE calculator. Deform a crystal, shock it,
    irradiate it or grow a film.

-   [![The phonon bands of copper beside their density of states](properties/images/phonons.png)](properties/index.md)

    **[Properties](properties/index.md)**

    Get defect energies, elastic constants, phonons, thermal conductivities, free
    energies, melting points and phase diagrams, each with one call.

-   [![A copper polycrystal: fcc grains in blue, and the atoms of their boundaries alone](analysis/images/cna.png)](analysis/index.md)

    **[Analysis](analysis/index.md)**

    More than 50 analyses cover structure, order, scattering, defects and dynamics. Show
    their results in ray-traced pictures, movies and plots.

</div>

## How they fit together

Every calculation starts from two things: a `System`, which holds the atoms and their box,
and a calculator, which gives their energy and forces. The calculator can be a potential or
the DFT, and the rest of the script stays the same. The two also work together: the DFT
labels a training set with energies and forces, and the potential trained on it is again a
calculator.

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

[:rocket: **Simulation**<small>minimization · molecular dynamics · NEB</small>](simulation/index.md){ .map-box .map-core }

</div>

<div class="map-down">↓ frames</div>

<div class="map-layer" markdown>
<span class="map-tag">Results</span>

[:triangular_ruler: **Properties**<small>elastic · phonons · heat · melting</small>](properties/index.md){ .map-box }
[:microscope: **Analysis**<small>structures · defects · pictures, of any file too</small>](analysis/index.md){ .map-box }

</div>

</div>

## Where to start

- **If you are new to MDAPY**, take the [quick tour](getting-started/quick-tour.md), then
  the [lessons](getting-started/learn/table.md): eight short pages that go from a first
  crystal to a crystal under load.
- **If you have trajectories to analyze**, from LAMMPS, VASP or elsewhere, read lessons
  [1](getting-started/learn/table.md) to [4](getting-started/learn/your-files.md),
  then [Analysis](analysis/index.md).
- **If you want to run simulations**, read lessons [5](getting-started/learn/energy.md) to
  [8](getting-started/learn/load.md), then [Simulation](simulation/index.md) and
  [Properties](properties/index.md).
- **If you need DFT**, for training sets, relaxations or electronic structure, start with
  [A first calculation](dft/first.md).
- **If you want an MLIP**, download a ready-made [MIRAP](simulation/potentials/mirap.md)
  model, [fine-tune it](mlip/training.md#starting-from-another-model) on your material, or
  [train one from scratch](mlip/training.md). The example of [CrCoNi](examples/crconi.md)
  shows a model at work.

## Density functional theory

When no potential describes your material, or you need its electrons, MDAPY has its own
[plane-wave DFT](dft/index.md), which needs a GPU. It is a calculator like any potential, so
you can relax a cell with it, run MD, compute phonons or label a training
set. With the same calculator you can also compute bands and other parts of the [electronic
structure](dft/electronic-structure.md). Where an established plane-wave code computes the
same thing, the results agree on the same input; the other features are checked in other
ways ([Verification](dft/verification.md)).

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

## Machine-learned potentials

MDAPY's main MLIP is [MIRAP](simulation/potentials/mirap.md). MDAPY both trains and runs it,
without PyTorch or any other program. There are three ways to get a model:

- **Use a ready-made one.** The [universal
  models](https://github.com/mushroomfire/MIRAP_models) cover 89 elements, H to Bi and Ac to
  Pu, in five sizes from the fastest to the most accurate.
- **[Fine-tune](mlip/training.md#starting-from-another-model) one** on your own data, when
  you have few structures or a universal model is not accurate enough for your material.
- **[Train](mlip/training.md) one from scratch** on your own data.

The last two are both done by `train_mirap`, on an NVIDIA or AMD GPU
([how long it takes](performance/mirap-training.md)). [Active
learning](mlip/active-learning.md) can then extend the training set by itself, and
[validation](mlip/validation.md) checks the model against its reference.

The model works like any other potential in MD and in the calculation of
[properties](properties/index.md). Models of the sizes S, M and L also run [Monte Carlo (MC)
swaps of atoms](simulation/swap-monte-carlo.md), which find the chemical order of an alloy, and
magnetic models run [spin-lattice MD](simulation/spin-lattice.md).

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

## Molecular dynamics

MDAPY has its own MD engine. The same script runs on the processor, on
[a GPU](simulation/gpu.md) or [on many processes](simulation/processes.md), and with a
LAMMPS potential it can run [in LAMMPS](simulation/in-lammps.md).

The engine is written for materials, not for molecular force fields with bonds and angles.
During a run you can choose the [ensemble](simulation/ensembles.md), [hold, push or heat
groups of atoms](simulation/controls.md), [deform](simulation/deformation.md) or
[indent](simulation/indentation.md) the crystal, or send a [shock](simulation/shock.md)
through it. Other functions run the MD for you and return a property: the thermal
conductivity by [Green–Kubo](properties/green-kubo.md), [HNEMD](properties/hnemd.md) or
[NEMD](properties/nemd.md), a [free energy](properties/free-energy.md) or a [melting
point](properties/melting-point.md).

This script brings copper to 300 K, then stretches it along x:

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

## Why MDAPY

- **All in one.** You can go from the first structure to the last picture in one script,
  with one `System` and one kind of calculator.
- **Its own DFT and MD.** Both are written in MDAPY, not wrapped from other programs. The
  MD can run entirely on the GPU, and the DFT always does; it includes
  magnetism, spin–orbit coupling and hybrid functionals.
- **MLIPs from end to end.** You can make the training set, train the
  model, check it and simulate with it, all in MDAPY.
- **Rich.** There are more than 50 [analyses](analysis/index.md), and nearly every
  [property](properties/index.md) works with any calculator.
- **Light.** It requires only [NumPy](https://numpy.org), [polars](https://pola.rs),
  [matplotlib](https://matplotlib.org), [spglib](https://spglib.readthedocs.io) and
  [seekpath](https://seekpath.readthedocs.io). Packages such as
  [ASE](https://wiki.fysik.dtu.dk/ase/) are optional, and MDAPY carries no third-party code.
- **Robust.** Tests cover more than 99 % of the code that runs without a GPU. They compare each
  feature with analytic results and mature software, on Linux, macOS and Windows, and check
  that the number of threads does not change a result.
- **Fast.** The heavy parts are written in C++ and use all the cores of the processor
  through MDAPY's own [parallel engine](structures/parallelism.md). The
  [benchmarks](performance/index.md) show what to expect.
- **Interoperable.** Structures go to and from [ASE](structures/interop/ase.md),
  [OVITO](structures/interop/ovito.md), [pymatgen](structures/interop/pymatgen.md) and
  [freud](structures/interop/freud.md). MDAPY reads and writes the files of LAMMPS, VASP and
  GPUMD, and can take its forces from any [ASE
  calculator](simulation/potentials/ase-calculators.md) or
  [LAMMPS](simulation/potentials/lammps.md) interaction.
- **Predictable.** Names say what the code does, and each concept has one name
  ([Glossary](reference/glossary.md)). A `System` never changes in place, nearly every
  analysis is called as `compute(system)`, and [one set of units](reference/units.md) is
  used everywhere.
- **Stable.** A script written for one 2.x release keeps working in the later ones. At most
  an import has to change, after a warning, and a result changes only when it was wrong
  ([Compatibility](about/compatibility.md)).

## Install

```bash
pip install mdapy
# the GPU part for NVIDIA GPUs (CUDA 12): Linux x86-64 and ARM, Windows x86-64
pip install "mdapy[cuda12]"
# the GPU part for AMD GPUs (ROCm 6): Linux x86-64, Instinct MI200 and MI300 series
pip install "mdapy[rocm6]"
```

The first line is enough for everything that runs on the processor.
[Installation](getting-started/installation.md) covers optional packages, other GPUs and
building from source.

## Citing MDAPY

If MDAPY contributes to a publication, please cite:

> Yong-Chao Wu and Jian-Li Shao, *mdapy: A flexible and efficient analysis software for
> molecular dynamics simulations*, Computer Physics Communications **290**, 108764 (2023).
> [doi:10.1016/j.cpc.2023.108764](https://doi.org/10.1016/j.cpc.2023.108764)

If you use a MIRAP model, please also cite:

> Y. Wu, X. Chang, T. Mäkinen, A. Esfandiarpour, T. Ala-Nissila and M. Alava, *Co-designing
> interatomic potentials with molecular dynamics shifts the accuracy–speed Pareto
> frontier*, [arXiv:2612.16718](https://arxiv.org/abs/2612.16718) (2026).

For other features, the page of each feature names the papers to cite. [Papers citing
MDAPY](about/citations.md) lists the work that has used it so far, and the [release
notes](about/release-notes.md) say what is new in each release.
