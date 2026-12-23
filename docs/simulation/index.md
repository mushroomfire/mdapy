# Simulation

This part moves atoms. [Energy minimization](minimize.md) relaxes a structure to the
nearest minimum of the energy, [molecular dynamics](running.md) follows the atoms in
time at a temperature and a pressure, under load, in a shock or in a cascade, and the
[nudged elastic band](neb.md) finds the path and the barrier between two minima, the
[dimer method](dimer.md) a saddle point from one, and
[kinetic Monte Carlo](kinetic-monte-carlo.md) walks from event to event over times far
beyond molecular dynamics. The [Monte Carlo of swaps](swap-monte-carlo.md) brings the
order of an alloy to equilibrium, with an EAM, a NEP or a MIRAP potential, and
[parallel tempering](parallel-tempering.md) a small system with barriers between its
states. The others take any
[calculator](potentials/calculators.md): a potential of MDAPY, a
machine-learned model, the [plane-wave DFT](../dft/index.md) or LAMMPS.

The engine is MDAPY's own, written for materials: metals, alloys, semiconductors and
other crystals, and glasses and liquids of atoms. Molecular force fields, with bonds,
angles and dihedrals, are not its aim; for those, run LAMMPS or another program and
bring the trajectories to the [analysis](../analysis/index.md).

**Start here:** [Running molecular dynamics](running.md), [Ensembles](ensembles.md) and
[Records and frames](records.md) cover what every run needs.
[Choosing a calculator](potentials/calculators.md) says which potential to take.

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

## What it can do

The chapters of this part, in the order of the navigation. ✓ runs there; — does not;
"forces": the calculator computes on the GPU, the steps are taken on the processor; an
empty cell: the row is itself a choice of where to run, or takes no forces at all.
Minimization and the elastic band take the forces of any calculator, a LAMMPS one
included, and take their steps in MDAPY.

| To | Use | Processor | GPU | In LAMMPS |
|---|---|:-:|:-:|:-:|
| **Potentials** | | | | |
| compute energies, forces and the virial of a system | [a calculator](potentials/calculators.md) | ✓ | ✓ | ✓ |
| **Relaxation** | | | | |
| relax the atoms, and the box, to the nearest minimum | [`minimize`](minimize.md) | ✓ | forces | — |
| **Running molecular dynamics** | | | | |
| keep the energy, the temperature or the pressure | [`ensemble="nve"`, `"nvt"`, `"npt"`, `"nph"`](ensembles.md) | ✓ | ✓ | ✓ |
| hold the temperature with friction and noise | [`thermostat="langevin"`](ensembles.md#thermostats) | ✓ | ✓ | ✓ |
| let the box change in every direction, along each axis, in a plane or along one axis | [`barostat`](ensembles.md#barostats) | ✓ | ✓ | ✓ |
| start at a temperature, or give part of the atoms one | [`velocities`, `thermal_velocities`](running.md#starting-velocities) | ✓ | ✓ | ✓ |
| give one atom the energy of a knock-on atom, the start of a cascade | [`set_pka`](running.md#a-knock-on-atom) | ✓ | ✓ | ✓ |
| record the state, write a log, keep or stream the atoms | [`thermo`, `log`, `save_every`, `iterate`](records.md) | ✓ | ✓ | ✓ |
| go on after a crash from a restart file | [`restart`, `load`, `resume`](restart.md) | ✓ | ✓ | — |
| **Where it runs** | | | | |
| run hundreds of thousands to millions of atoms on one card | [`device="cuda"`](gpu.md) | | ✓ | |
| share a large system among many processes with MPI | [`mpirun`](processes.md) | ✓ | ✓ | ✓ |
| use any potential or package of LAMMPS | [a `LAMMPS` calculator](in-lammps.md) | | | ✓ |
| **Acting on a run** | | | | |
| hold, move or push a group of atoms, and record the force on it | [`Hold`, `Move`, `AddForce`](controls.md) | ✓ | ✓ | ✓ |
| keep a group at a temperature, a heat bath | [`Langevin`](controls.md) | ✓ | ✓ | ✓ |
| take smaller steps when atoms move fast | [`AdaptiveTimestep`](adaptive-timestep.md) | ✓ | ✓ | ✓ |
| turn one potential into another | [`Switch`](switching.md) | ✓ | ✓ | — |
| **Mechanical loading** | | | | |
| stretch, compress or shear the box | [`Deform`](deformation.md) | ✓ | ✓ | ✓ |
| press a sphere, a cylinder or a plane into the atoms | [`Indenter`](indentation.md) | ✓ | ✓ | ✓ |
| **Shock compression** | | | | |
| drive a shock with a piston, or reflect the atoms at a still wall | [`Wall`](walls.md) | ✓ | ✓ | ✓ |
| find states on the Hugoniot of a shock | [`ensemble="nphug"`](hugoniostat.md) | ✓ | ✓ | ✓ |
| follow the matter behind a steady shock | [`ensemble="msst"`](msst.md) | ✓ | ✓ | ✓ |
| **Growth of films** | | | | |
| let atoms arrive at a surface: films, sputtering, implantation | [`Deposit`](deposition.md) | ✓ | ✓ | — |
| **Radiation damage** | | | | |
| slow fast atoms by the friction of the electrons | [`ElectronicStopping`](electronic-stopping.md) | ✓ | ✓ | ✓ |
| give the electrons a temperature of their own, heated by a laser or a cascade | [`TwoTemperature`](two-temperature.md) | ✓ | ✓ | ✓ |
| **Magnetism** | | | | |
| move magnetic moments with the atoms, coupled by their exchange | [`SpinHamiltonian`, `SpinLangevin`](spin-lattice.md) | ✓ | ✓ | — |
| **Quantum nuclei** | | | | |
| treat light atoms or cold crystals as quantum particles, with path integrals | [`beads`](pimd.md) | ✓ | forces | — |
| **Paths and barriers** | | | | |
| find the minimum energy path and the barrier between two states | [`neb`](neb.md) | ✓ | forces | — |
| find a saddle point from one state, without the final one | [`dimer`](dimer.md) | ✓ | forces | — |
| turn a barrier and the vibrations into the rate of an event | [`vineyard_rate`](transition-rates.md) | ✓ | | |
| find the events out of a state, and walk from event to event over long times | [`find_events`, `kinetic_monte_carlo`](kinetic-monte-carlo.md) | ✓ | forces | — |
| **Order of alloys** | | | | |
| bring the arrangement of the elements to equilibrium by swaps of atoms | [`swap_monte_carlo`](swap-monte-carlo.md) | ✓ | ✓ | — |
| do so during molecular dynamics, the atoms relaxing between the swaps | [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics) | ✓ | ✓ | — |
| **Equilibrium over barriers** | | | | |
| sample a small system that stays in one state at low temperatures, by many temperatures at once | [`ParallelTempering`](parallel-tempering.md) | ✓ | ✓ | — |

[Shock compression](shock.md) compares the three ways of a shock. The GPU needs the GPU
part of MDAPY: see [Installation](../getting-started/installation.md).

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
