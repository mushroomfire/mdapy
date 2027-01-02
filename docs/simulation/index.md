---
hide:
  - toc
---

# Simulation

Here you set atoms in motion. You can relax a structure, follow it in time at a given
temperature and pressure, load it, shock it or irradiate it, and find the paths and barriers
between its states. The forces come from a [calculator](potentials/calculators.md): a
potential of MDAPY, a machine-learned model, the [plane-wave DFT](../dft/index.md) or
LAMMPS.

MDAPY has its own molecular dynamics engine. It is written for materials: metals, alloys,
semiconductors and other crystals, and glasses and liquids made of atoms. It does not aim at
molecular force fields with bonds, angles and dihedrals. For those, run LAMMPS or another
program and bring the trajectories to the [analysis](../analysis/index.md).

**Start here:** [Running molecular dynamics](running.md), [Ensembles](ensembles.md) and
[Records and frames](records.md) cover what every simulation needs.
[Calculators](potentials/calculators.md) helps you to choose a potential.

<div class="grid cards overview" markdown>

-   [![The energy of copper and of nickel against the lattice parameter](potentials/images/eam.png)](#potentials)

    **[Potentials](#potentials)**

    Use EAM, MEAM, ADP, Tersoff and other classical potentials.

-   [![Elastic constants of CrCoNi against temperature with a MIRAP model](../examples/images/crconi-md.png)](#machine-learned-and-other-calculators)

    **[Machine-learned and other calculators](#machine-learned-and-other-calculators)**

    Use MIRAP, NEP or a PyTorch model, or let LAMMPS, VASP or ASE compute the forces.

-   [![The energy along the path of a vacancy hop, over its barrier](images/neb.png)](#relaxation-paths-and-rates)

    **[Relaxation, paths and rates](#relaxation-paths-and-rates)**

    Relax a structure, and find paths, saddle points, barriers and rates.

-   [![Half of a copper cluster at 300, 900 and 1500 K, colored by structure](../examples/images/cluster-melting-atoms.png)](#running-molecular-dynamics)

    **[Running molecular dynamics](#running-molecular-dynamics)**

    Choose an ensemble, record the results and continue after a stop.

-   [![The shear stress of copper against its strain, sheared between two walls](images/controls-shear.png)](#acting-on-a-run)

    **[Acting on a run](#acting-on-a-run)**

    Hold, move, push or heat some of the atoms, or change the time step or the potential on
    the way.

-   [![The stress in copper against place and time: a shock, its reflection and the spall](../examples/images/shock-spall-wave.png)](#loading-and-shock)

    **[Loading and shock](#loading-and-shock)**

    Stretch, shear or indent a crystal, or shock it by one of three methods.

-   [![A copper crystal in gray and the atoms that arrived on it](images/deposition.png)](#films-and-radiation)

    **[Films and radiation](#films-and-radiation)**

    Let atoms land on a surface, follow fast atoms and the electrons they heat, or compute how
    radiation damage grows over years.

-   [![The lattice parameter of lithium hydride of five isotopic compositions, from path integrals](../examples/images/lih-isotopes.png)](#spins-and-quantum-nuclei)

    **[Spins and quantum nuclei](#spins-and-quantum-nuclei)**

    Let magnetic moments move together with the atoms, or treat light atoms as quantum
    particles.

-   [![The chemical order of an alloy against temperature, heated and cooled](images/swap-monte-carlo.png)](#monte-carlo)

    **[Monte Carlo](#monte-carlo)**

    Find the chemical order of an alloy, follow rare events over long times, or sample a small
    system that has several states.

</div>

## Potentials

All of these compute on the processor and, with `device="cuda"`, on the GPU.

<div class="features" markdown>

- **[Calculators](potentials/calculators.md)** Which potential to choose, and the calls that
  all calculators share. `compute`
- **[EAM](potentials/eam.md)** For metals and alloys, from LAMMPS files or from the tables
  of Zhou. `EAM`, `EAM.zhou`
- **[MEAM](potentials/meam.md)** For metals, covalent crystals and their alloys, from the
  files of LAMMPS. `MEAM`
- **[ADP](potentials/adp.md)** EAM with dipole and quadrupole terms, for bonds that have a
  direction. `ADP`
- **[Tersoff](potentials/tersoff.md)** For silicon, carbon and other covalent crystals.
  `Tersoff`
- **[Stillinger–Weber](potentials/stillinger-weber.md)** For silicon and other covalent
  crystals. `StillingerWeber`
- **[Pair potentials and ZBL](potentials/pair-potentials.md)** For noble gases and simple
  models, and for the repulsion of atoms that come very close. `LennardJones`, `Morse`,
  `ZBL`
- **[Overlaid potentials](potentials/overlay.md)** Adds several calculators, such as a
  potential and ZBL. `Overlay`
- **[DFT-D3 dispersion](potentials/d3.md)** Adds van der Waals forces to a model or to DFT.
  `D3`

</div>

## Machine-learned and other calculators

<div class="features" markdown>

- **[MIRAP](potentials/mirap.md)** MDAPY's main machine-learned potential: use a universal
  model of 89 elements, or a model trained on your data. `MIRAP` · *processor · GPU*
- **[NEP](potentials/nep.md)** Runs the neuroevolution potentials of GPUMD from their
  `nep.txt`. `NEP` · *processor · GPU*
- **[Models of PyTorch](potentials/torch.md)** Runs any PyTorch model, given as a compiled
  package or a module. `Torch` · *processor · forces on the GPU*
- **[The LAMMPS calculator](potentials/lammps.md)** Uses any interaction that LAMMPS has.
  `LAMMPS` · *LAMMPS*
- **[The VASP calculator](potentials/vasp.md)** Runs VASP for each calculation. `VASP`
- **[ASE calculators](potentials/ase-calculators.md)** Use ASE calculators in MDAPY, and
  MDAPY calculators in ASE. `from_ase_calculator`, `to_ase_calculator`
- **[Writing a calculator](potentials/writing.md)** Wrap your own model in a class and check
  it. `Calculator`, `check_calculator`
- **[The DFT calculator](../dft/dft.md)** In the DFT part: computes the forces from the
  electrons, with plane waves. `DFT` · *GPU*

</div>

## Relaxation, paths and rates

<div class="features" markdown>

- **[Energy minimization](minimize.md)** Relax the atoms, and the box if you want, to the
  nearest energy minimum. `minimize` · *processor · forces on the GPU*
- **[Minimum energy paths](neb.md)** Find the path and the barrier between two states with
  the nudged elastic band. `neb` · *processor · forces on the GPU*
- **[Saddle points from one state](dimer.md)** Find a saddle point with the dimer method
  when you do not know the final state. `dimer` · *processor · forces on the GPU*
- **[Rates from transition state theory](transition-rates.md)** Compute how often an event
  happens from its barrier and the vibrations. `vineyard_rate`

</div>

## Running molecular dynamics

<div class="features" markdown>

- **[Running molecular dynamics](running.md)** Start a simulation, set the starting
  velocities, or give one atom a kick. `MolecularDynamics`, `velocities`, `set_pka` ·
  *processor · GPU · LAMMPS*
- **[Ensembles](ensembles.md)** Keep the energy, the temperature or the pressure constant.
  `ensemble="nve"`, `"nvt"`, `"npt"`, `"nph"` · *processor · GPU · LAMMPS*
- **[Records and frames](records.md)** Get the thermodynamic state as a table or a log, and
  keep the atoms or write them to a file. `thermo`, `save_every`, `iterate` · *processor ·
  GPU · LAMMPS*
- **[Restart files](restart.md)** Continue a simulation that was stopped. `restart`, `load`,
  `resume` · *processor · GPU*

</div>

## Where it runs

<div class="features" markdown>

- **[On the GPU](gpu.md)** Simulate hundreds of thousands to millions of atoms on one card.
  `device="cuda"`
- **[On many processes](processes.md)** Share a large system among processes with MPI.
  `mpirun` · *processor · GPU · LAMMPS*
- **[In LAMMPS](in-lammps.md)** Use the same calls with any potential of LAMMPS, which then
  moves the atoms. `LAMMPS`

</div>

### What runs where { #what-it-can-do }

The words in italics at the end of a line say where a feature runs:

- *GPU*: when the potential is on the GPU, the whole simulation is. This needs the GPU part
  of MDAPY (see [Installation](../getting-started/installation.md)).
- *Forces on the GPU*: the calculator can compute the forces on the GPU, and the processor
  moves the atoms.
- *LAMMPS*: with a [LAMMPS calculator](potentials/lammps.md), the simulation runs in LAMMPS.
  A feature without this word runs in MDAPY only.

The page of each feature says more, for example whether it runs on many processes.

## Acting on a run

<div class="features" markdown>

- **[Groups and controls](controls.md)** Hold, move or push a group of atoms, or keep it at
  a temperature. `Hold`, `Move`, `AddForce`, `Langevin` · *processor · GPU · LAMMPS*
- **[Adaptive time step](adaptive-timestep.md)** Take smaller steps while atoms move fast.
  `AdaptiveTimestep` · *processor · GPU · LAMMPS*
- **[Switching between potentials](switching.md)** Turn one potential into another during a
  run. `Switch` · *processor · GPU*
- **[Structures from measured scattering](structure-refinement.md)** Find structures of a glass or a
  liquid that agree with a measured S(q) or G(r) and have a low energy. `refine_structure`,
  `MeasuredScattering` · *processor · GPU*

</div>

## Loading and shock

<div class="features" markdown>

- **[Deformation](deformation.md)** Stretch, compress or shear the box. `Deform` ·
  *processor · GPU · LAMMPS*
- **[Indentation](indentation.md)** Press a sphere, a cylinder or a plane into the atoms.
  `Indenter` · *processor · GPU · LAMMPS*
- **[Choosing a shock method](shock.md)** Compare the three methods below: what each one
  computes and what it costs.
- **[Walls](walls.md)** Drive a shock with a piston, or reflect the atoms with a wall that
  stands still. `Wall` · *processor · GPU · LAMMPS*
- **[Hugoniostat](hugoniostat.md)** Reach states on the Hugoniot of a shock without
  simulating the shock front. `ensemble="nphug"` · *processor · GPU · LAMMPS*
- **[Multiscale shock technique](msst.md)** Follow in time the material behind a steady
  shock. `ensemble="msst"` · *processor · GPU · LAMMPS*

</div>

## Films and radiation

<div class="features" markdown>

- **[Deposition](deposition.md)** Let atoms arrive at a surface, for films, sputtering and
  implantation. `Deposit` · *processor · GPU*
- **[Electronic stopping](electronic-stopping.md)** Slow fast atoms by the friction of the
  electrons. `ElectronicStopping` · *processor · GPU · LAMMPS*
- **[Two-temperature model](two-temperature.md)** Give the electrons a temperature of their
  own, for a metal heated by a laser or a cascade. `TwoTemperature` · *processor · GPU ·
  LAMMPS*
- **[Cluster dynamics](cluster-dynamics.md)** Follow the voids and loops that radiation makes
  over hours and years, without atoms. `cluster_dynamics` · *processor*

</div>

## Spins and quantum nuclei

<div class="features" markdown>

- **[Spin-lattice MD](spin-lattice.md)** Simulate magnetic moments and atoms together,
  coupled by the exchange interaction. `SpinHamiltonian`, `SpinLangevin` · *processor · GPU*
- **[Path integrals](pimd.md)** Treat light atoms, or crystals at low temperature, as
  quantum particles. `beads` · *processor · forces on the GPU*

</div>

## Monte Carlo

<div class="features" markdown>

- **[Overview of Monte Carlo](monte-carlo.md)** Which function answers which question, and
  which method gives a time.
- **[Monte Carlo swaps of atoms](swap-monte-carlo.md)** Find the chemical order of an alloy
  with an EAM, a NEP or a MIRAP potential, alone or during molecular dynamics.
  `swap_monte_carlo`, `SwapAtoms` · *processor · GPU*
- **[Monte Carlo changes of element](semi-grand-monte-carlo.md)** Let the composition adjust to
  given chemical potentials, alone or during molecular dynamics, and measure the chemical potential
  at a fraction that is held. `semi_grand_monte_carlo`, `ChangeElements` · *processor · GPU*
- **[Monte Carlo of magnetic moments](spin-monte-carlo.md)** Compute the magnetization, the
  susceptibility and the Curie temperature of a magnet from its exchange interactions, and its
  anisotropy at a temperature. `spin_monte_carlo` · *processor · GPU*
- **[Grand canonical Monte Carlo](grand-canonical-monte-carlo.md)** Let the atoms of one element come
  and go at a given chemical potential, such as that of a gas, on a rigid host or during molecular
  dynamics. `grand_canonical_monte_carlo`, `ExchangeAtoms` · *processor · GPU*
- **[Force-bias Monte Carlo](force-bias.md)** Relax and mix a structure at a temperature by
  random moves drawn towards the forces, alone or during molecular dynamics.
  `force_bias_monte_carlo`, `ForceBias` · *processor · GPU*
- **[Kinetic Monte Carlo](kinetic-monte-carlo.md)** Find the events that lead out of a
  state, and follow them from state to state over long times. `find_events`,
  `kinetic_monte_carlo` · *processor · forces on the GPU*
- **[Kinetic Monte Carlo of a vacancy](vacancy-monte-carlo.md)** Follow how an alloy orders or how
  precipitates grow on a crystal lattice, over billions of jumps, with barriers fitted to a potential.
  `fit_vacancy_jumps`, `vacancy_monte_carlo` · *processor*
- **[Parallel tempering](parallel-tempering.md)** Sample a small system with barriers
  between its states by simulating it at many temperatures at once. `ParallelTempering` ·
  *processor · GPU*

</div>

## A run of molecular dynamics

The diagram shows how the parts of a molecular dynamics simulation fit together:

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
    R["<b>md.run</b>(steps, …), once or many times: equilibrate, then load<br/><i>ensemble</i>: nve · nvt · npt · nph · nphug · msst<br/><i>controls</i>: Hold · Move · AddForce · Langevin · Deform<br/>Indenter · Wall · AdaptiveTimestep · Switch · ElectronicStopping<br/>TwoTemperature · SpinLangevin · SwapAtoms · ChangeElements<br/>ExchangeAtoms · ForceBias · Deposit<br/><i>records</i>: thermo · frames · log · restart"]
    R --> T["<b>md.thermo</b><br/>a table of the state"]
    R --> F["<b>md.frames · md.system</b><br/>the atoms"]
    R --> L["<b>files</b><br/>log · restart"]
    T --> Pr["Properties"]
    F --> A["Analysis and pictures"]
```

You create a `MolecularDynamics` from the atoms, a calculator and a time step. The
calculator decides where the simulation runs, as [Where it runs](running.md#where-it-runs)
explains. Each call of `run` then simulates a number of steps in an
[ensemble](ensembles.md). [Controls](controls.md) can act on groups of atoms, the box, the
time step or the potential during these steps, and MDAPY [records](records.md) the results.
For a whole study, call `run` several times on the same object.

This script brings a copper crystal to 300 K at zero pressure, then stretches it along x:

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

Some functions run the molecular dynamics for you and return a property from one call. They
are in the part [Properties](../properties/index.md), and their pages say where they run:

- thermal conductivity by [Green–Kubo](../properties/green-kubo.md),
  [HNEMD](../properties/hnemd.md) or [NEMD](../properties/nemd.md);
- the [viscosity of liquids](../properties/viscosity.md);
- [free energy](../properties/free-energy.md), [melting
  point](../properties/melting-point.md), [phase diagrams of two
  elements](../properties/phase-diagram.md) and [pressure-temperature
  diagrams](../properties/pressure-temperature.md);
- [elastic constants from molecular dynamics](../properties/md-elastic.md), [phonons at
  finite temperature](../properties/thermal-phonons.md) and [stacking faults at finite
  temperature](../properties/stacking-fault-temperature.md).

## What comes out

`md.thermo` is a polars table with one row per record. `md.frames`, `md.iterate` and
`md.system` return `System` objects, which you can pass to every
[analysis](../analysis/index.md) and [picture](../analysis/visualization/rendering.md) like
a structure read from a file. Three examples show whole studies: [a copper cluster
melting](../examples/cluster-melting.md), [radiation damage in tungsten and
MoNbTaVW](../examples/radiation-cascade.md) and [shock and spall in
copper](../examples/shock.md).
