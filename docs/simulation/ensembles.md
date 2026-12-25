# Ensembles

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md) · [LAMMPS](in-lammps.md) as `fix nve`, `nvt`, `npt`, `nph` and `langevin`</p>

`ensemble` of [`run`](running.md#running) says what the dynamics keeps: the energy,
the temperature, the pressure, or for a shock the states behind it. A thermostat holds
the temperature and a barostat the pressure; their targets may change across a run.

Copper heated from 300 K to 900 K in 20 ps at zero pressure, the box free along each
axis: its lattice parameter grows with the temperature, as thermal expansion does.

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))  # 864 atoms
copper = EAM.zhou(["Cu"])

with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(2500, ensemble="npt", temperature=300, pressure=0.0, barostat="aniso")
    start = len(md.thermo)
    md.run(
        10000,
        ensemble="npt",
        temperature=(300, 900),  # from 300 K at the start to 900 K at the end
        pressure=0.0,
        barostat="aniso",
        thermo=100,
    )
    heating = md.thermo[start:]
```

```python
from mdapy.visualization import plot

a = (heating["volume"] / 216) ** (1 / 3)  # lattice parameter of the 6 x 6 x 6 cells
with plot.style():
    fig, ax = plot.figure("single", 70)
    ax.plot(heating["temperature"], a, ".", markersize=3)
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Lattice parameter (Å)")
    plot.save(fig, "images/ensembles", formats=("png",))
```

![Lattice parameter of copper heated at zero pressure](images/ensembles.png)

*Each point is a record of the run: the temperature of the atoms scatters about the
target that rises from 300 K to 900 K, and the box follows it at zero pressure.*

| `ensemble` | Keeps | LAMMPS |
|---|---|---|
| `"nve"` | the energy | `fix nve` |
| `"nvt"` | the temperature, with a thermostat | `fix nvt`, or `fix langevin` with `fix nve` |
| `"npt"` | the temperature and the pressure, with a thermostat and a barostat | `fix npt`, or `fix langevin` with `fix nph` |
| `"nph"` | the pressure, with a barostat alone | `fix nph` |
| `"nphug"` | the pressure, and the energy on the Hugoniot of a reference state: see [Hugoniostat](hugoniostat.md) | `fix nphug` |
| `"msst"` | the stress along an axis on the Rayleigh line of a shock: see [Multiscale shock technique](msst.md) | `fix msst` |

## Thermostats

`thermostat="nose-hoover"`, the default, is a chain of three Nosé–Hoover thermostats:
deterministic, the same run for the same start. `thermostat="langevin"` adds friction
and random forces to every atom, as LAMMPS's `fix langevin` with `fix nve` or `fix nph`,
with the random numbers of `seed`. `thermostat_damping`, 100 time steps by default, is
the time over which the thermostat brings the temperature to its target. A
[`Langevin` control](controls.md) is a heat bath on a group of atoms alone.

The Nosé–Hoover chain only rescales the velocities the atoms have. A crystal that starts at
rest near its equilibrium positions stays near 0 K for many picoseconds, whatever the
target, so give the atoms velocities with
[`md.velocities`](running.md#parameters) first; `run` warns when they are still cold after
ten damping times. Langevin dynamics heats atoms at rest by itself.

`keep_momentum=True` makes the random forces sum to zero, so that the total momentum is
kept, with no atoms held or moved. Each atom gives up a share of their sum by its mass,
which is the velocity that the noise gives the center of mass: the velocities are then
those of the equilibrium at a fixed momentum, whatever the masses. In mixed precision on
the GPU the forces, of single precision, move the momentum a little themselves.

With LAMMPS as the engine this is `fix langevin ... zero yes`, which takes an equal share
from each atom. For equal masses that is the same; for unequal ones the temperature is
too high, by the fraction

$$
\frac{\langle m \rangle \langle 1/m \rangle - 1}{N - 1}
$$

of the target for $N$ atoms, with the means of the masses $m$ and of their inverses over
the atoms: 1.8 % for 32 atoms, half of them four times as heavy as the others, and
0.06 % for 1000.

### Seeds over several runs

In MDAPY's dynamics the random numbers of a `seed` are one sequence over the runs of a
`MolecularDynamics`: a run with a seed goes on where the last run with that seed
stopped, so that `run(300)` then `run(700)` with the same seed is `run(1000)`, and the
noise of a loop of short runs or of an equilibration and the run after it never
repeats, as a fix of LAMMPS that stays defined keeps its random numbers over the runs
of a script. This holds for the `seed` of `run` and for those of the `Langevin`,
`TwoTemperature`, `SpinLangevin`, `SwapAtoms` and `Deposit` controls, on the processor, the GPU and
[many processes](processes.md), and through a [restart file](restart.md), which keeps
how far each seed has come. Each kind of noise counts its own seeds, and a seed that
comes for the first time starts at its first numbers; baths of one seed in the same run
draw the same numbers of the sequence, each for its own atoms. Without a seed every
run draws a new one.

With the LAMMPS engine the sequence does not go on from run to run, as MDAPY defines
the fix of each run anew, but no run draws the numbers of an earlier one again: the
first run with a seed gives LAMMPS the seed itself, and each later run with it another
seed, made from the seed, the kind of noise and the number of the run. The same runs
in the same order give the same atoms; `run(300)` then `run(700)` is not `run(1000)`
there.

## Barostats

`barostat_damping`, 1000 time steps by default, is the time over which the barostat
brings the pressure to its target. `barostat` says how the box may change:

| `barostat` | The box | LAMMPS |
|---|---|---|
| `"iso"` | alike in every direction | `iso` |
| `"aniso"` | along each axis, in a box periodic in every direction | `aniso` |
| `"tri"` | in any way, in a box periodic in every direction | `tri` |
| `"xy"` | alike along its first two vectors, the third kept, in a box periodic along them | `x`, `y`, `couple xy` |
| `"x"`, `"y"`, `"z"` | along that axis alone, the others kept, in a box periodic along it with its first vector along x and its second in the xy plane | `x`, `y` or `z` |

[A sheet](../properties/sheets.md#molecular-dynamics) changes in its plane only.

## How MDAPY integrates

One step of a run, in the order MDAPY takes it ([MSST](msst.md) has its own):

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
flowchart TB
    A["<b>start of the step</b>: a Deposit takes atoms out and puts others in, then the forces again · the weight of a Switch"] --> B
    B["<b>first half of the thermostats</b><br/>Langevin and heat baths: friction and noise for half a step<br/>Nosé–Hoover chains of the barostat and of the atoms; the barostat's velocity"] --> C
    C["<b>half kick</b>: the velocities, by half a step of the forces"] --> D
    D["<b>drift</b>: the positions, by a whole step; the box too under a barostat"] --> E
    E["<b>walls</b> put back the atoms that passed them"] --> F
    F["<b>forces</b>: the calculator, on a neighbor list with a 1 Å skin, rebuilt when atoms move too far<br/>then the Switch's mix · Indenter · ElectronicStopping · AddForce<br/>last Hold and Move set their atoms' velocities"] --> G
    G["<b>half kick</b>"] --> H
    H["<b>second half of the thermostats</b>, in the reverse order"] --> I
    I["<b>end of the step</b>: SwapAtoms trades atoms, then the forces again · Deform changes the box · AdaptiveTimestep sets the next step"] --> R{"a record<br/>due?"}
    R -- "yes" --> W["thermo · frame · log · restart"]
    R -- "no" --> N(["the next step, from the top"])
    W --> N
```

On the [GPU](gpu.md) every box stays on the card; each step copies back only the few
numbers the thermostat and the barostat need. With [path integrals](pimd.md) the forces
are computed for each bead. The [controls](controls.md#how-they-act) act at the boxes
named after them.

MDAPY integrates the equations of motion that LAMMPS's fixes `nve`, `nvt`,
`npt`, `nph`, `nphug` and `msst` integrate, in the same steps: velocity Verlet, a chain of
three Nosé–Hoover thermostats, and the barostat of Martyna, Tobias and Klein
on the lengths and tilts of the box. Its constants of nature are those of
MDAPY (CODATA 2018), which differ from those of LAMMPS's metal units by about
one part in a million. Langevin dynamics adds friction and random forces for
half a step before and after each step. Every step calls the calculator
once; a neighbor list with a skin of 1 Å serves several steps, also while a
barostat or a `Deform` changes the box, until the motion of the atoms and the
strain of the box together could bring a pair that is not in it within the
cutoff. The masses are those of the `mass` column, or of the elements. LAMMPS
takes those of the elements or of the potential's file, such as EAM's, and
`MolecularDynamics` with a `LAMMPS` calculator raises `InvalidParameter` where the `mass`
column differs from them by more than 0.5 %: MDAPY's own dynamics,
`engine="mdapy"`, takes the masses of the column.

## Errors

The ensembles, thermostats and barostats raise what [`run`](running.md#errors) raises
for them.

!!! quote "Please cite"
    For MDAPY's own dynamics:
    [Martyna et al. (1994)](../reference/references.md#martyna1994),
    [Shinoda et al. (2004)](../reference/references.md#shinoda2004)
    and [Tuckerman et al. (2006)](../reference/references.md#tuckerman2006)
    for the thermostats and barostat;
    [Bussi and Parrinello (2007)](../reference/references.md#bussi2007) for
    Langevin dynamics.
