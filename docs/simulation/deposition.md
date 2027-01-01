# Deposition

<p class="runs-on" markdown>**Runs on** the processor, on [many processes](processes.md) too · the [GPU](gpu.md), in one process · not [LAMMPS](in-lammps.md)</p>

!!! tip "With a LAMMPS potential"
    To deposit atoms with a LAMMPS potential, use `MolecularDynamics(..., engine="mdapy")`
    with your LAMMPS calculator. MDAPY then runs the dynamics and LAMMPS computes the
    forces.
    See [A LAMMPS potential in MDAPY's
    dynamics](in-lammps.md#a-lammps-potential-in-mdapys-dynamics).

To grow a film from a vapor or from sputtered atoms, or to simulate sputtering and
implantation, let atoms arrive at a surface with `Deposit`. This [control](controls.md) of
[molecular dynamics](running.md) starts new atoms at regular intervals, at random places on
a plane that lies above the surface and is normal to z. They move down from there. Atoms
that fly up through the plane are removed from the simulation.

In this example, copper that evaporated at 1400 K lands on a (001) surface of copper at 300
K. The bottom layer of the crystal is held in place. The two layers above it are a heat bath
that carries away the energy of the arriving atoms, and all other atoms move freely:

```python
import numpy as np

import mdapy
from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Deposit, Hold, Langevin
from mdapy.visualization import plot, render

copper = EAM.zhou(["Cu"])
a = 3.615
crystal = build_crystal("fcc", a, elements="Cu", repeat=(6, 6, 3))  # 432 atoms
matrix = crystal.box.matrix.copy()
matrix[2, 2] = 32.0  # vacuum; atoms arrive at its upper face
crystal = crystal.with_box(mdapy.Box(matrix, pbc=(True, True, False)))
z = crystal["positions"][:, 2]
bottom, middle = z < 1.0, (z > 1.0) & (z < 5.0)

rng = np.random.default_rng(1)
vapor = rng.gamma(2.0, units.BOLTZMANN * 1400.0, 10_000)  # eV, mean 2 kT
arrivals = Deposit("Cu", every=300, energy=vapor, seed=1, name="film")
layers = [Hold(bottom), Langevin(middle, 300.0, seed=1)]

with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(1000, controls=layers)
    frames = list(md.iterate(45_000, save_every=1500, controls=[*layers, arrivals]))
    thermo, gone = md.thermo, md.departed

film = frames[-1]
len(film), thermo["film_arrived"][-1], gone.height  # 582, 150, 0
```

One layer of this crystal has 72 atoms. To see how the film grows, count the new atoms in
each layer:

```python
def coverage(system):
    new = system["positions"][system["id"] > len(crystal), 2]
    layer = np.round((new - z.max()) / (a / 2)).astype(int)
    return [(layer == k).sum() / 72 for k in (1, 2, 3)]


covered = np.array([coverage(frame) for frame in frames])
arrived = np.arange(len(frames)) * 5 / 72
with plot.style():
    fig, ax = plot.figure("single", 70)
    for k in range(3):
        ax.plot(arrived, covered[:, k], label=f"layer {k + 1}")
    ax.set_xlabel("Atoms arrived (layers)")
    ax.set_ylabel("Coverage")
    ax.legend()
    plot.save(fig, "images/deposition-coverage", formats=("png",))

new = film["id"] > len(crystal)
colors = np.where(new[:, None], (0.78, 0.56, 0.20), (0.58, 0.62, 0.66))
render(film, "images/deposition.png", color=colors, view=(1.0, 2.0, -0.6),
       width=900, height=640)  # fmt: skip
```

![A copper crystal with the atoms that arrived on it](images/deposition.png)

*The crystal (gray) and the 150 atoms that arrived (gold). Some of them are still in
flight.*

![The coverage of the first three layers against the atoms arrived](images/deposition-coverage.png)

*Coverage of the first three new layers against the number of atoms that arrived. The second
layer begins when the first is nearly full.*

## What the simulation leaves out

- **The real growth rate.** Here two layers grow in 90 ps, which is 4 m/s. In experiments
  films grow at 0.1 to 10 nm/s, at least a hundred million times more slowly. The simulated
  atoms find a place where they land, but have no time to diffuse before the next ones
  arrive. [Swaps of atoms](#an-alloy-film) make up for a part of this: they rearrange the
  elements, but do not tell how long that takes. [Force-bias Monte
  Carlo](force-bias.md#between-the-steps-of-molecular-dynamics) between two arrivals relaxes
  the positions, also without a time.
- **The real temperature of the film.** Each atom brings its kinetic energy and its binding
  energy to the surface, about 3.5 eV in copper, and all of this heat has to flow down to
  the bath. At the rates of a simulation the top of the film is therefore hotter than the
  bath. The difference grows with the thickness of the film, and is larger in poor
  conductors such as metallic glasses. Compare two rates to see how much it matters. You can
  also split a long deposition into several runs and give each a `Langevin` for the atoms
  that have grown so far. The masks of a run cover the atoms at its start, `len(md.system)`
  of them.
- **The electric charge.** Ions are treated as neutral atoms.

The `temperature` in `thermo` is not the temperature of the film, because it includes the
atoms in flight, and an atom of 0.2 eV counts as one at 1500 K. To get the temperature of
the film, use the velocities of the atoms that are below the plane and have neighbors.

## The energies and angles

`energy` and `angle` accept a number, or an array of samples from which each arriving atom
draws one. The usual distributions take a line or two each:

```python
u = rng.random(10_000)
vapor = rng.gamma(2.0, units.BOLTZMANN * 1400.0, 10_000)  # evaporated at 1400 K
binding = 3.5  # eV
sputtered = binding * np.sqrt(u) / (1.0 - np.sqrt(u))  # Thompson's distribution
sputtered = sputtered[sputtered < 100.0]  # none has more than the ion gave
cosine = np.degrees(np.arcsin(np.sqrt(rng.random(10_000))))  # from a flat source
```

- **Evaporated atoms.** The mean energy of the atoms that leave a vapor is 2 kT instead of
  3/2 kT, because fast atoms leave more often.
- **Sputtered atoms.** They follow the distribution of [Thompson
  (1968)](../reference/references.md#thompson1968), which is proportional to E / (E +
  U)<sup>3</sup>, where U is the binding energy of the surface of the target.
- **Your own samples.** Samples that you measured, or computed with a program such as SRIM,
  go into the same two parameters.

!!! warning "Energy and angle are drawn independently"
    Each atom draws its energy from all of `energy` and its angle from all of `angle`. If
    fast
    atoms arrive at other angles than slow ones, this relation is lost. Deposit each range
    of
    energies in a run of its own then, with the angles that belong to it.

## Energetic atoms

Above about 10 eV a fixed time step is too long for the impact. Add an
[`AdaptiveTimestep`](adaptive-timestep.md), which shortens the time step as an atom arrives,
and an [`ElectronicStopping`](electronic-stopping.md), which removes the energy that fast
atoms lose to the electrons. Here atoms of 60 eV arrive one at a time:

```python
from mdapy.simulation.controls import AdaptiveTimestep, ElectronicStopping

energies = np.geomspace(1.0, 1000.0, 50)
stopping = ElectronicStopping(
    {"Cu": (energies, 0.12 * np.sqrt(energies))}, min_energy=5.0
)
impacts = Deposit("Cu", every=1000, energy=60.0, seed=1, name="ions")
with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(1000, controls=layers)
    md.run(5000, controls=[*layers, AdaptiveTimestep(0.02), stopping, impacts])
    md.thermo["ions_left"][-1]  # atoms sputtered or reflected
    md.departed  # what they were, and how fast they went
```

- **Time between impacts.** `every` counts steps and not time, so with an adaptive time step
  the time between two arrivals varies. Choose `every` long enough for the crystal to cool
  down between two impacts.
- **A single impact.** Set `every` to the length of the run. Atoms above the plane are also
  removed at the end of a run, so `departed` then contains what this impact sputtered.
- **The potential** must describe atoms that come this close to each other. Many potentials
  are not fitted at such distances. A [ZBL repulsion](potentials/pair-potentials.md) is a
  common addition.
- **The sputtering yield.** Atoms that are still below the plane when the run ends are not
  counted. Make the run long enough for slow atoms to reach the plane, or the yield comes
  out too low.

The yields were compared with those of `fix deposit` and `fix electron/stopping` of LAMMPS.
In both codes, single copper atoms fall straight down on copper (001), 10 000 impacts at
each energy, with the same potential, stopping, rule for the time step, held layer and bath.
This table shows the number of atoms sputtered per impact and its standard error:

| Energy | MDAPY | LAMMPS |
|---|---|---|
| 100 eV | 0.203 ± 0.004 | 0.195 ± 0.004 |
| 200 eV | 0.511 ± 0.007 | 0.503 ± 0.007 |

The crystal is only five cells thick and the stopping is a simple function. The numbers
compare the two codes and do not predict an experiment.

## An alloy film

To deposit an alloy, give `elements` the fraction of each element. The substrate may be
another element, as long as the potential covers all of them. A
[`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics) in the same run lets
neighboring atoms of the film exchange places while it grows. The potential of this example
was fitted to the alloy by [Cheng et al. (2009)](../reference/references.md#cheng2009). [A
metallic glass film](../examples/glass-film.md) says where to get it and grows a film with
it:

<!-- skip-test -->
```python
from mdapy.simulation.controls import SwapAtoms

potential = EAM("ZrCuAl.lammps.eam")
arrivals = Deposit(
    {"Zr": 0.47, "Cu": 0.46, "Al": 0.07}, every=500, energy=vapor, seed=1, name="film"
)
swaps = SwapAtoms(every=100, swaps=2000, temperature=500.0, max_distance=3.6,
                  mask=~bottom, seed=1)  # fmt: skip
with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(200_000, thermo=5000, controls=[*layers, arrivals, swaps],
           restart="film.restart", restart_every=50_000)  # fmt: skip
```

`max_distance` is required here, because without it atoms in flight would exchange places
with atoms of the film. The swaps begin as soon as the film contains two elements that may
be swapped.

## On many processes

Give a `seed` and the same atoms arrive on any number of [processes](processes.md), at the
same steps and with the same elements, energies and angles. At first they also start at the
same places. Later, rounding makes the runs drift apart, as it does for any two runs of the
same atoms. A place that was too close to an atom in one run may then be free in the other.

A film grown on 4 processes agrees statistically with one grown on a single process. In a
test with eight pairs of runs, both runs of a pair had the same 400 arrivals. The number of
atoms that left, the energy per atom, the heat taken by the bath, the thickness and the
energy balance all differed by less than twice the standard errors of the differences.

The next table shows the time of one step in ms, with one thread per process, on two Intel
Xeon Gold 6248. The copper films are 200 Å wide and use the EAM of Zhou et al. Their bottom
is held, with a bath above it, and an atom arrives every 500 steps. `fix deposit` of LAMMPS
ran the same films with a skin of 1 Å, which is the skin of MDAPY, and with its own default
of 2 Å. Each time comes from one run, of 5000 steps for the thin film and 1500 for the thick
one:

| Atoms | Processes | MDAPY, 1 Å | LAMMPS, 1 Å | LAMMPS, 2 Å | faster LAMMPS / MDAPY |
|---:|---:|---:|---:|---:|---:|
| 72 600 | 1 | 80.9 | 94.7 | 107.1 | 1.17 |
| 72 600 | 2 | 41.2 | 48.6 | 54.7 | 1.18 |
| 72 600 | 4 | 21.5 | 24.5 | 27.3 | 1.14 |
| 72 600 | 8 | 11.9 | 12.8 | 14.6 | 1.08 |
| 72 600 | 16 | 6.72 | 6.60 | 7.46 | 0.98 |
| 72 600 | 32 | 4.51 | 3.85 | 4.40 | 0.85 |
| 338 800 | 4 | 103.3 | 130.9 | 148.1 | 1.27 |
| 338 800 | 8 | 57.4 | 68.1 | 76.5 | 1.19 |
| 338 800 | 16 | 31.6 | 34.9 | 39.5 | 1.10 |
| 338 800 | 32 | 18.2 | 19.5 | 22.8 | 1.07 |

MDAPY is faster in eight of the ten rows. With the thin film on up to 8 processes it reaches
1.08 to 1.18 times the speed of LAMMPS, and with the thick film 1.07 to 1.27 times. LAMMPS
is faster with the thin film on 16 and 32 processes, where MDAPY runs at 0.98 and 0.85 of
its speed. The arrivals take 2 to 5 % of MDAPY's time, and 7 % with the thick film on 16
processes.

## Parameters

`Deposit(elements, *, every, energy, atoms=1, angle=0.0, azimuth=None, position=None, seed=None, name=None)`
is passed to `run` or `iterate` as `controls`, one in a run:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `elements` | str or mapping of str to float64 | | | the element of the arriving atoms, or the fraction of each element, from which the element of every atom is drawn. The fractions are normalized to sum to 1 |
| `every` | int32 | | | number of steps between arrivals. The first atoms arrive at the start of the run |
| `energy` | float64 or (K,) float64 | | eV | the kinetic energy of every atom, positive, or samples from which each atom draws one, all equally likely |
| `atoms` | int32 | 1 | | number of atoms that arrive at a time |
| `angle` | float64 or (K,) float64 | 0.0 | degrees | the angle between the velocity and the normal, from 0 to below 90, or samples as for `energy` |
| `azimuth` | float64 | `None` | degrees | the direction of the velocity in the plane, measured from x towards y. By default it is drawn at random for each atom |
| `position` | float64 | `None` | Å | the z of the plane, which must lie above every atom. By default it is the upper face of the box |
| `seed` | int32 | `None` | | seed of the random numbers, positive. With `None` they are different each time. Several runs with the same seed continue [one sequence](ensembles.md#seeds-over-several-runs) |
| `name` | str | `None` | | with a name, `thermo` records the arrivals and departures, see [Results](#results) |

- **The box** must be periodic along two vectors normal to z, and open along the third.
- **The plane** should stay farther above the highest atom of the film than the cutoff of
  the potential. A new atom starts farther than the cutoff from every other atom. If the
  place drawn for it is too close, MDAPY draws another. Near a rough film only places above
  its valleys would be left, and after 100 places without success the run stops with
  `CalculationFailed`. Atoms of the film that rise above the plane are removed like any
  other.
- **The layers.** Hold the bottom layer, because otherwise the momentum of the arriving
  atoms pushes the crystal down. Put the bath below the atoms that the impacts reach, so
  that it does not slow them. `Deposit` works only with `ensemble="nve"`: a thermostat or
  barostat of all the atoms would also slow the atoms in flight.
- **The new atoms** do not belong to any `Hold`, `Move`, `AddForce` or `Langevin` of the
  run. An `ElectronicStopping` acts on them, a `SwapAtoms` may swap them and a
  `ForceBias` moves them, whatever the mask.
- **The cost.** At each arrival MDAPY builds a neighbor list and computes the forces once
  more. This takes as long as two or three steps on the processor and three to six steps on
  the GPU, however many `atoms` arrive together.

## Results

`md.system` contains the atoms that are there now, with the new ones at the end. Its column
`id` (int64) identifies them. The numbers are 1, 2, 3 and so on, or continue from the `id`
that your system already had, and are never used twice. The number of atoms changes from
frame to frame, which trajectories in xyz, LAMMPS dump and MDAPY's own format can store.

In a run with a `Deposit`, `thermo` also records:

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `atoms` | int64 | | the number of atoms |
| `<name>_arrived` | int64 | | atoms that arrived since the run began |
| `<name>_left` | int64 | | atoms removed since the run began |
| `<name>_energy` | float64 | eV | the energy that arrivals and departures added: the kinetic and potential energy of the atoms that arrived, less that of the atoms removed |

You can use `<name>_energy` to check the time step. Without a bath, `total_energy` less
`<name>_energy` stays constant, apart from the error of the time step. With baths, also
subtract the `<name>_energy` of each named `Langevin` and `ForceBias`, and with an
`ElectronicStopping` add `electronic_loss`.

`md.departed` is a `polars.DataFrame` that lists the atoms removed in all the runs:

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `id` | int64 | | the `id` of the atom |
| `element` | the type of `element` in the system | | its element |
| `step` | int64 | | the step after which it was removed: the first arrival after it crossed the plane, or the end of the run |
| `positions` | (3,) float64 | Å | its position when it was removed |
| `velocities` | (3,) float64 | Å/ps | its velocity when it was removed |

A [restart file](restart.md) stores all of this, and the resumed run continues with the same
arrivals.

## Errors

`Deposit` raises `InvalidParameter` for parameters outside the ranges of the table. `run`
and `iterate` raise it when

- the ensemble is not `"nve"`, or the dynamics has the `beads` of [path integrals](pimd.md);
- the box is not periodic along two vectors normal to z and open along the third, or atoms
  lie above the plane;
- the potential has no cutoff, or does not know an element that arrives, or an
  `ElectronicStopping` has no table for it;
- the potential is a [MIRAP](potentials/mirap.md) model with experts, which are merged
  according to the composition;
- the system has no `element` column, or has columns other than `element`, `id`, `mass`,
  `image` and `movable`, such as `type`. New atoms would have no values in the other
  columns, so drop those first;
- the potential has magnetic moments;
- a run has two `Deposit`, or one together with a `Deform`, a `Switch`, a `TwoTemperature`,
  a `SpinLangevin`, the heat field of
  [`thermal_conductivity`](../properties/thermal-conductivity.md), a `SwapAtoms` without
  `max_distance` or a `Wall` on the high side of z;
- several processes use a GPU each, or run a `SwapAtoms`. Use one process for these.
