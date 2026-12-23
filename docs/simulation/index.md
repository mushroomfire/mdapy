---
hide:
  - toc
---

# Simulation

This part moves atoms: it relaxes them, follows them in time at a temperature and a
pressure, under load, in a shock or in a cascade, and finds the paths and barriers between
their states. The forces come from a [calculator](potentials/calculators.md): a potential
of MDAPY, a machine-learned model, the [plane-wave DFT](../dft/index.md) or LAMMPS.

The engine is MDAPY's own, written for materials: metals, alloys, semiconductors and
other crystals, and glasses and liquids of atoms. Molecular force fields, with bonds,
angles and dihedrals, are not its aim; for those, run LAMMPS or another program and
bring the trajectories to the [analysis](../analysis/index.md).

**Start here:** [Running molecular dynamics](running.md), [Ensembles](ensembles.md) and
[Records and frames](records.md) cover what every run needs.
[Calculators](potentials/calculators.md) says which potential to take.

<div class="grid cards overview" markdown>

-   [![The energy of copper and of nickel against the lattice parameter](potentials/images/eam.png)](#potentials)

    **[Potentials](#potentials)**

    EAM, MEAM, ADP, Tersoff and more, on the processor and the GPU.

-   [![Elastic constants of CrCoNi against temperature with a MIRAP model](../examples/images/crconi-md.png)](#machine-learned-and-other-calculators)

    **[Machine-learned and other calculators](#machine-learned-and-other-calculators)**

    MIRAP, NEP, models of PyTorch, and LAMMPS, VASP and ASE.

-   [![The energy along the path of a vacancy hop, over its barrier](images/neb.png)](#relaxation-paths-and-rates)

    **[Relaxation, paths and rates](#relaxation-paths-and-rates)**

    Minima, barriers, saddle points, and events over long times.

-   [![Half of a copper cluster at 300, 900 and 1500 K, colored by structure](../examples/images/cluster-melting-atoms.png)](#running-molecular-dynamics)

    **[Running molecular dynamics](#running-molecular-dynamics)**

    Ensembles, records and restarts, on processors, GPUs or in LAMMPS.

-   [![The shear stress of copper against its strain, sheared between two walls](images/controls-shear.png)](#acting-on-a-run)

    **[Acting on a run](#acting-on-a-run)**

    Groups held, moved, pushed or heated; the time step; the potential.

-   [![The stress in copper against place and time: a shock, its reflection and the spall](../examples/images/shock-spall-wave.png)](#loading-and-shock)

    **[Loading and shock](#loading-and-shock)**

    Stretch, shear, indent, and shock by three methods.

-   [![A copper crystal in gray and the atoms that arrived on it](images/deposition.png)](#films-and-radiation)

    **[Films and radiation](#films-and-radiation)**

    Atoms that arrive at a surface, and fast atoms among electrons.

-   [![The lattice parameter of lithium hydride of five isotopic compositions, from path integrals](../examples/images/lih-isotopes.png)](#spins-and-quantum-nuclei)

    **[Spins and quantum nuclei](#spins-and-quantum-nuclei)**

    Moments that move with the atoms, and light atoms as quantum particles.

-   [![The chemical order of an alloy against temperature, heated and cooled](images/swap-monte-carlo.png)](#sampling-equilibrium)

    **[Sampling equilibrium](#sampling-equilibrium)**

    The order of alloys by swaps, and small systems with barriers.

</div>

## Potentials

Each of these runs on the processor and, with `device="cuda"`, on the GPU.

<div class="features" markdown>

- **[Calculators](potentials/calculators.md)** Which one to choose, and the calls they all
  share. `compute`
- **[EAM](potentials/eam.md)** Metals and alloys, from LAMMPS files or by the tables of
  Zhou. `EAM`, `EAM.zhou`
- **[MEAM](potentials/meam.md)** Metals, covalent crystals and their alloys, from the files
  of LAMMPS. `MEAM`
- **[ADP](potentials/adp.md)** EAM with dipoles and quadrupoles, for bonds that have a
  direction. `ADP`
- **[Tersoff](potentials/tersoff.md)** Silicon, carbon and other covalent crystals.
  `Tersoff`
- **[Stillinger–Weber](potentials/stillinger-weber.md)** Silicon and other covalent
  crystals. `StillingerWeber`
- **[Pair potentials and ZBL](potentials/pair-potentials.md)** Noble gases, simple models,
  and the repulsion of close atoms. `LennardJones`, `Morse`, `ZBL`
- **[Overlaid potentials](potentials/overlay.md)** The sum of several calculators, such as
  a potential and ZBL. `Overlay`
- **[DFT-D3 dispersion](potentials/d3.md)** Van der Waals forces added to a model or a DFT.
  `D3`

</div>

## Machine-learned and other calculators

<div class="features" markdown>

- **[MIRAP](potentials/mirap.md)** Universal models of 89 elements, or one trained on your
  data; MDAPY's main machine-learned potential. `MIRAP` · *processor · GPU*
- **[NEP](potentials/nep.md)** The neuroevolution potentials of GPUMD, from `nep.txt`.
  `NEP` · *processor · GPU*
- **[Models of PyTorch](potentials/torch.md)** Any model as a compiled package or a module.
  `Torch` · *processor · forces on the GPU*
- **[The LAMMPS calculator](potentials/lammps.md)** Any interaction of LAMMPS. `LAMMPS` ·
  *LAMMPS*
- **[The VASP calculator](potentials/vasp.md)** VASP run for each calculation. `VASP`
- **[ASE calculators](potentials/ase-calculators.md)** Those of ASE in MDAPY, and those of
  MDAPY in ASE. `from_ase_calculator`, `to_ase_calculator`
- **[Writing a calculator](potentials/writing.md)** Your own model as a class, and a check
  of it. `Calculator`, `check_calculator`
- **[The DFT calculator](../dft/dft.md)** In DFT: the electrons by plane waves. `DFT` ·
  *GPU*

</div>

## Relaxation, paths and rates

<div class="features" markdown>

- **[Energy minimization](minimize.md)** The atoms, and the box if wanted, relaxed to the
  nearest minimum. `minimize` · *processor · forces on the GPU*
- **[Minimum energy paths](neb.md)** The path and the barrier between two states, by the
  nudged elastic band. `neb` · *processor · forces on the GPU*
- **[Saddle points from one state](dimer.md)** By the dimer method, without the final
  state. `dimer` · *processor · forces on the GPU*
- **[Rates from transition state theory](transition-rates.md)** From the barrier and the
  vibrations of an event. `vineyard_rate`
- **[Kinetic Monte Carlo](kinetic-monte-carlo.md)** The events out of a state found, and a
  walk from one to the next over long times. `find_events`, `kinetic_monte_carlo` · *processor · forces on the GPU*

</div>

## Running molecular dynamics

<div class="features" markdown>

- **[Running molecular dynamics](running.md)** The object of a run, starting velocities,
  a knock-on atom. `MolecularDynamics`, `velocities`, `set_pka` · *processor · GPU · LAMMPS*
- **[Ensembles](ensembles.md)** Constant energy, temperature or pressure, with their
  thermostats and barostats. `ensemble="nve"`, `"nvt"`, `"npt"`, `"nph"` · *processor · GPU · LAMMPS*
- **[Records and frames](records.md)** The state in a table, a log, the atoms kept or
  streamed. `thermo`, `save_every`, `iterate` · *processor · GPU · LAMMPS*
- **[Restart files](restart.md)** Go on after a crash. `restart`, `load`, `resume` · *processor · GPU*

</div>

## Where it runs

<div class="features" markdown>

- **[On the GPU](gpu.md)** Hundreds of thousands to millions of atoms on one card.
  `device="cuda"`
- **[On many processes](processes.md)** A large system shared by MPI. `mpirun` · *processor · GPU · LAMMPS*
- **[In LAMMPS](in-lammps.md)** The same calls, the steps taken by LAMMPS, with any of its
  potentials. `LAMMPS`

</div>

### What runs where { #what-it-can-do }

The words in italics after a line say where it runs. *GPU*: with a potential put there,
the whole run is on an NVIDIA or AMD GPU, for which MDAPY needs its GPU part (see
[Installation](../getting-started/installation.md)). *Forces on the GPU*: the calculator
computes there, and the steps are taken on the processor. *LAMMPS*: with a
[LAMMPS calculator](potentials/lammps.md) the run is made in LAMMPS; what does not name it
runs in MDAPY only. The page of each feature says more, such as which runs over many
processes.

## Acting on a run

<div class="features" markdown>

- **[Groups and controls](controls.md)** Hold, move or push a group, or keep it at a
  temperature. `Hold`, `Move`, `AddForce`, `Langevin` · *processor · GPU · LAMMPS*
- **[Adaptive time step](adaptive-timestep.md)** Smaller steps while atoms move fast.
  `AdaptiveTimestep` · *processor · GPU · LAMMPS*
- **[Switching between potentials](switching.md)** One potential turned into another
  during a run. `Switch` · *processor · GPU*

</div>

## Loading and shock

<div class="features" markdown>

- **[Deformation](deformation.md)** Stretch, compress or shear the box. `Deform` · *processor · GPU · LAMMPS*
- **[Indentation](indentation.md)** Press a sphere, a cylinder or a plane into the atoms.
  `Indenter` · *processor · GPU · LAMMPS*
- **[Choosing a shock method](shock.md)** The next three compared: what each gives and
  costs.
- **[Walls](walls.md)** A piston that drives a shock, or a still wall that reflects the
  atoms. `Wall` · *processor · GPU · LAMMPS*
- **[Hugoniostat](hugoniostat.md)** States on the Hugoniot of a shock, without the front.
  `ensemble="nphug"` · *processor · GPU · LAMMPS*
- **[Multiscale shock technique](msst.md)** The matter behind a steady shock, in time.
  `ensemble="msst"` · *processor · GPU · LAMMPS*

</div>

## Films and radiation

<div class="features" markdown>

- **[Deposition](deposition.md)** Atoms that arrive at a surface: films, sputtering,
  implantation. `Deposit` · *processor · GPU*
- **[Electronic stopping](electronic-stopping.md)** Fast atoms slowed by the friction of
  the electrons. `ElectronicStopping` · *processor · GPU · LAMMPS*
- **[Two-temperature model](two-temperature.md)** Electrons with a temperature of their
  own, heated by a laser or a cascade. `TwoTemperature` · *processor · GPU · LAMMPS*

</div>

## Spins and quantum nuclei

<div class="features" markdown>

- **[Spin-lattice dynamics](spin-lattice.md)** Magnetic moments that move with the atoms,
  coupled by their exchange. `SpinHamiltonian`, `SpinLangevin` · *processor · GPU*
- **[Path integrals](pimd.md)** Light atoms and cold crystals as quantum particles.
  `beads` · *processor · forces on the GPU*

</div>

## Sampling equilibrium

<div class="features" markdown>

- **[Monte Carlo of swaps](swap-monte-carlo.md)** The order of an alloy, with an EAM, a NEP
  or a MIRAP potential, alone or during molecular dynamics. `swap_monte_carlo`,
  `SwapAtoms` · *processor · GPU*
- **[Parallel tempering](parallel-tempering.md)** A small system with barriers between its
  states, at many temperatures at once. `ParallelTempering` · *processor · GPU*

</div>

## A run of molecular dynamics

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
flowchart TB
    S["<b>System</b><br/>built, read, or the end of a run"] --> MD
    P["<b>calculator</b><br/>EAM · Tersoff · MIRAP · DFT · LAMMPS"] --> MD
    MD["<b>MolecularDynamics</b><br/>system, calculator, time step"]
    subgraph E ["each also over many processes, with mpirun"]
        WL["in LAMMPS"]
        WG["MDAPY on the GPU"]
        WC["MDAPY on the processor"]
    end
    MD -- "a LAMMPS calculator" --> WL
    MD -- "device='cuda'" --> WG
    MD -- "any other" --> WC
    WL --> R
    WG --> R
    WC --> R
    R["<b>md.run</b>(steps, …), once or many times: equilibrate, then load<br/><i>ensemble</i>: nve · nvt · npt · nph · nphug · msst<br/><i>controls</i>: Hold · Move · AddForce · Langevin · Deform<br/>Indenter · Wall · AdaptiveTimestep · Switch · ElectronicStopping<br/>TwoTemperature · SpinLangevin · SwapAtoms · Deposit<br/><i>records</i>: thermo · frames · log · restart"]
    R --> T["<b>md.thermo</b><br/>a table of the state"]
    R --> F["<b>md.frames · md.system</b><br/>the atoms"]
    R --> L["<b>files</b><br/>log · restart"]
    T --> Pr["Properties"]
    F --> A["Analysis and pictures"]
```

A `MolecularDynamics` holds the atoms, the calculator and the time step. The
calculator decides where the steps are taken: [in LAMMPS](in-lammps.md) for a
[LAMMPS calculator](potentials/lammps.md), on the [GPU](gpu.md) for a potential put
there with `device="cuda"`, and otherwise on the processor, which
[`mpirun`](processes.md) spreads over many processes. Each `run` integrates a number of
steps in an [ensemble](ensembles.md); [controls](controls.md) act on groups of atoms,
the box, the time step or the potential while it lasts; and what it gives back is
[recorded](records.md). A study is a sequence of runs on the same object.

A copper crystal brought to 300 K at zero pressure, then stretched along x:

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Deform

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))
copper = EAM.zhou(["Cu"])  # EAM.zhou(["Cu"], device="cuda") runs on the GPU

with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(300, seed=1)
    md.run(2500, ensemble="npt", temperature=300, pressure=0.0)  # a run, an ensemble
    md.run(2500, ensemble="nvt", temperature=300, controls=[Deform(xx=0.02)])
    thermo = md.thermo  # one row per record of both runs
    stretched = md.system  # the atoms at the end
```

## Properties from molecular dynamics

These calculations run the dynamics themselves, one call each, and belong to
[Properties](../properties/index.md); their pages say where they run.

- Thermal conductivity: [Green–Kubo](../properties/green-kubo.md),
  [HNEMD](../properties/hnemd.md) and [NEMD](../properties/nemd.md).
- [Free energy](../properties/free-energy.md),
  [melting point](../properties/melting-point.md),
  [phase diagrams of two elements](../properties/phase-diagram.md) and
  [pressure-temperature diagrams](../properties/pressure-temperature.md).
- [Elastic constants from molecular dynamics](../properties/md-elastic.md),
  [phonons at finite temperature](../properties/thermal-phonons.md) and
  [stacking faults at finite temperature](../properties/stacking-fault-temperature.md).

## What comes out

`md.thermo` is a polars table, one row per record; `md.frames`, `md.iterate` and
`md.system` give `System` objects, which go to every
[analysis](../analysis/index.md) and [picture](../analysis/visualization/rendering.md)
as a structure read from a file does. The examples run whole studies this way:
[a copper cluster melting](../examples/cluster-melting.md),
[radiation damage in tungsten and MoNbTaVW](../examples/radiation-cascade.md) and
[shock and spall in copper](../examples/shock.md).
