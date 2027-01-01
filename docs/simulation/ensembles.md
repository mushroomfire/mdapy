# Ensembles

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md) · [LAMMPS](in-lammps.md) as `fix nve`, `nvt`, `npt`, `nph` and `langevin`</p>

The ensemble is what a simulation keeps constant: the energy, the temperature, the pressure,
or, for a shock, the state behind the shock front. You choose it with the parameter
`ensemble` of [`run`](running.md#running). A thermostat controls the temperature and a
barostat the pressure, and both targets may change during a run.

This example heats copper from 300 K to 900 K in 20 ps at zero pressure. The box can change
its length along each axis, so the lattice parameter shows the thermal expansion:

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

*The lattice parameter of copper against its temperature while it is heated at zero
pressure. Each point is one record of the run. The temperature of the atoms fluctuates about
the target, which rises from 300 K to 900 K.*

| `ensemble` | Keeps | LAMMPS |
|---|---|---|
| `"nve"` | the energy | `fix nve` |
| `"nvt"` | the temperature, with a thermostat | `fix nvt`, or `fix nve` with `fix langevin` |
| `"npt"` | the temperature and the pressure, with a thermostat and a barostat | `fix npt`, or `fix nph` with `fix langevin` |
| `"nph"` | the pressure, with a barostat and no thermostat | `fix nph` |
| `"nphug"` | the pressure, and the energy that belongs to it on the Hugoniot of a reference state. See [Hugoniostat](hugoniostat.md) | `fix nphug` |
| `"msst"` | the stress along one axis, on the Rayleigh line of a shock. See [Multiscale shock technique](msst.md) | `fix msst` |

## Thermostats

There are two thermostats:

- `thermostat="nose-hoover"`, the default, is a chain of three Nosé–Hoover thermostats. It
  is deterministic: the same start gives the same run.
- `thermostat="langevin"` adds friction and random forces to every atom, like `fix langevin`
  of LAMMPS together with `fix nve` or `fix nph`. The random numbers come from `seed`.

The Nosé–Hoover chain only rescales the velocities that the atoms already have. A crystal
that starts at rest near its equilibrium positions therefore stays near 0 K for many
picoseconds, whatever the target is. Give the atoms velocities with
[`md.velocities`](running.md#parameters) first. `run` warns you when atoms that started at
rest are still cold after ten times `thermostat_damping`. Langevin dynamics heats atoms at
rest by itself.

`thermostat_damping` is the time scale on which the thermostat brings the temperature to its
target. The default is 100 time steps. To heat or cool only a group of atoms, use a
[`Langevin` control](controls.md) instead.

The random forces of Langevin dynamics do not sum to zero, so they push the center of mass
about. With `keep_momentum=True` they do sum to zero. A system that starts without total
momentum, as after `velocities`, then keeps none. This needs a system in which no atoms are
held or moved. MDAPY subtracts from every atom the velocity that the noise would give the
center of mass. The velocities then follow the equilibrium distribution at zero momentum,
whatever the masses of the atoms. In mixed precision on the GPU the forces are in single
precision, and their rounding still changes the momentum a little.

In LAMMPS this option is `fix langevin ... zero yes`, which subtracts an equal share of the
total random force from each atom. For equal masses the result is the same. For unequal
masses the temperature becomes too high, by the fraction

$$
\frac{\langle m \rangle \langle 1/m \rangle - 1}{N - 1}
$$

of the target, where $N$ is the number of atoms and the means of the masses $m$ and of their
inverses are over all atoms. If half of the atoms are four times as heavy as the others,
this is 1.8 % for 32 atoms and 0.06 % for 1000 atoms.

### Seeds over several runs

In MDAPY's own dynamics, a `seed` stands for one sequence of random numbers that continues
over all the runs of a `MolecularDynamics`. A run with a seed goes on where the last run
with the same seed stopped. So `run(300)` followed by `run(700)` with the same seed is the
same as `run(1000)`, and a loop of short runs never repeats its noise. LAMMPS does the same
for a fix that stays defined over the runs of a script.

This holds for the `seed` of `run` and for the seeds of the controls `Langevin`,
`TwoTemperature`, `SpinLangevin`, `SwapAtoms`, `ChangeElements`, `ExchangeAtoms`, `ForceBias` and
`Deposit`. It holds wherever they run, on the processor, the GPU and [many processes](processes.md), and a
[restart file](restart.md) stores how far each seed has come. In detail:

- Each kind of noise counts its own seeds, so the thermostat and a `SwapAtoms` can have the
  same seed without sharing numbers.
- A seed that is used for the first time starts at the beginning of its sequence.
- Two `Langevin` baths with the same seed in one run draw the same part of the sequence,
  each for its own atoms.
- Without a seed, every run draws a new one.

In LAMMPS the sequence does not continue, because MDAPY defines the fixes of each run anew.
No run repeats the numbers of an earlier one, though. The first run with a seed passes the
seed itself to LAMMPS. Each later run passes another seed, computed from the seed, the kind
of noise and the number of the run. The same runs in the same order therefore give the same
atoms, but `run(300)` followed by `run(700)` is not `run(1000)`.

## Barostats

`barostat_damping` is the time scale on which the barostat brings the pressure to its
target. The default is 1000 time steps. `barostat` says how the box may change:

| `barostat` | The box | LAMMPS |
|---|---|---|
| `"iso"` | all lengths change by the same factor | `iso` |
| `"aniso"` | the length along each axis changes on its own | `aniso` |
| `"tri"` | lengths and angles all change on their own | `tri` |
| `"xy"` | the first two vectors change by the same factor, the third vector stays | `x`, `y`, `couple xy` |
| `"x"`, `"y"`, `"z"` | only the length along that axis changes. The first box vector must be along x and the second in the xy plane | `x`, `y` or `z` |

Every barostat needs a box that is periodic in all three directions or a sheet, a box that
is periodic along its first two vectors only. A
[sheet](../properties/sheets.md#molecular-dynamics) changes only in its plane, whichever
barostat you choose, and `"z"` is not possible for it. The ensembles `"nphug"` and `"msst"`
always need a box that is periodic in all three directions.

## How MDAPY integrates

The diagram shows one time step in the order in which MDAPY computes it. [MSST](msst.md) has
an integrator of its own.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
flowchart TB
    A["<b>start of the step</b>: a Deposit takes atoms out and puts others in, then the forces again · the weight of a Switch"] --> B
    B["<b>first half of the thermostats</b><br/>Langevin and heat baths: friction and noise for half a step<br/>TwoTemperature: the atoms exchange heat with the electrons for half a step<br/>Nosé–Hoover chains of the barostat and of the atoms; the barostat's velocity"] --> C
    C["<b>half kick</b>: the velocities, by half a step of the forces"] --> D
    D["<b>drift</b>: the positions, by a whole step; the box too under a barostat<br/>magnetic moments turn before, during or after it, SpinLangevin with them"] --> E
    E["<b>walls</b> put back the atoms that passed them"] --> F
    F["<b>forces</b>: the calculator, on a neighbor list with a 1 Å skin, rebuilt when atoms move too far<br/>then the Switch's mix · Indenter · ElectronicStopping · AddForce<br/>last Hold and Move remove the forces on their atoms"] --> G
    G["<b>half kick</b>"] --> H
    H["<b>second half of the thermostats</b>, in the reverse order<br/>then the electrons of a TwoTemperature conduct heat"] --> I
    I["<b>end of the step</b>: SwapAtoms trades atoms, ChangeElements changes elements, ExchangeAtoms adds and removes atoms and ForceBias moves them, then the forces again · Deform changes the box · AdaptiveTimestep sets the next step"] --> R{"a record<br/>due?"}
    R -- "yes" --> W["thermo · frame · log · restart"]
    R -- "no" --> N(["the next step, from the top"])
    W --> N
```

On the [GPU](gpu.md) all of this happens on the card, and each step copies back only the few
numbers that the thermostat and the barostat need. With [path integrals](pimd.md) the forces
are computed for each bead. The [controls](controls.md#how-they-act) act in the boxes that
name them.

MDAPY integrates the same equations of motion as the fixes `nve`, `nvt`, `npt`, `nph`,
`nphug` and `msst` of LAMMPS, in the same steps. The method is velocity Verlet with a chain
of three Nosé–Hoover thermostats and the barostat of Martyna, Tobias and Klein, which acts
on the lengths and tilts of the box. Langevin dynamics adds friction and random forces for
half a time step at the beginning and at the end of each step.

Two differences from LAMMPS remain. The constants of nature are the CODATA 2018 values of
MDAPY, which differ from the metal units of LAMMPS by about one part in a million. The
masses come from the `mass` column or, without one, from the elements. LAMMPS takes the
masses of the elements, or those of the potential file, as for EAM. If the `mass` column
differs from them by more than 0.5 %, `MolecularDynamics` with a `LAMMPS` calculator raises
`InvalidParameter`. With `engine="mdapy"`, MDAPY moves the atoms and uses the masses of the
column.

MDAPY computes the forces once at the start of each run and once in every step, and once
more when a control has swapped, added or removed atoms. When all [magnetic
moments](spin-lattice.md#the-motion-and-the-time-step) turn together, as with a magnetic
MIRAP model, it also evaluates the potential several more times in each step for their
fields. The neighbor list includes a skin of 1 Å beyond the cutoff, so that one list serves
several steps, also while a barostat or a `Deform` changes the box. MDAPY builds a new list
as soon as the motion of the atoms and the strain of the box together could bring a missing
pair within the cutoff.

## Errors

Invalid ensembles, thermostats and barostats raise the errors listed for
[`run`](running.md#errors).

!!! quote "Please cite"
    For MDAPY's own dynamics:
    [Martyna et al. (1994)](../reference/references.md#martyna1994),
    [Shinoda et al. (2004)](../reference/references.md#shinoda2004)
    and [Tuckerman et al. (2006)](../reference/references.md#tuckerman2006)
    for the thermostats and barostat;
    [Bussi and Parrinello (2007)](../reference/references.md#bussi2007) for
    Langevin dynamics.
