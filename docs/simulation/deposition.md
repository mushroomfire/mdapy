# Deposition

<p class="runs-on" markdown>**Runs on** the processor, on [many processes](processes.md) too · the [GPU](gpu.md), in one process · not [LAMMPS](in-lammps.md)</p>

!!! tip "With a LAMMPS potential"
    `MolecularDynamics(..., engine="mdapy")` with a LAMMPS calculator runs a `Deposit` in
    MDAPY's dynamics, LAMMPS computing the forces. See [A LAMMPS potential in MDAPY's dynamics](in-lammps.md#a-lammps-potential-in-mdapys-dynamics).

`Deposit`, a [control](controls.md) of a run of [molecular dynamics](running.md), lets
atoms arrive at a surface: for films that grow from a vapour or from sputtered atoms, for
sputtering and for implantation. Every so many steps, atoms start at random places on a
plane above the surface, normal to z, and move down. Atoms above the plane that move up
are taken out.

Copper evaporated at 1400 K on its (001) surface at 300 K. The bottom layer is held, the
two above it are a bath that takes the heat away, and the rest moves freely:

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
vapour = rng.gamma(2.0, units.BOLTZMANN * 1400.0, 10_000)  # eV, mean 2 kT
arrivals = Deposit("Cu", every=300, energy=vapour, seed=1, name="film")
layers = [Hold(bottom), Langevin(middle, 300.0, seed=1)]

with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(1000, controls=layers)
    frames = list(md.iterate(45_000, save_every=1500, controls=[*layers, arrivals]))
    thermo, gone = md.thermo, md.departed

film = frames[-1]
len(film), thermo["film_arrived"][-1], gone.height  # 582, 150, 0
```

A layer of the crystal has 72 atoms. The number of new atoms in each layer shows how
it grows:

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

*The crystal in gray and the 150 atoms that arrived on it. Some still fly.*

![The coverage of the first three layers against the atoms arrived](images/deposition-coverage.png)

*The second layer begins when the first is nearly full.*

## What the simulation leaves out

- **The rate.** Here two layers grow in 90 ps, 4 m/s. Films grow at 0.1 to 10 nm/s in
  experiments, a hundred million times slower or more. The atoms settle where they land,
  but do not diffuse as they would between two arrivals. [Swaps of atoms](#an-alloy-film)
  bring back a part of it: the arrangement of the elements, not the time it takes.
- **The heat.** Each atom brings its kinetic energy and its binding to the surface, some
  3.5 eV in copper, and all of it must flow down to the bath. At these rates the top of a
  film is hotter than the bath, the more so the thicker the film and the worse it
  conducts, as metallic glasses do. Compare two rates. Long depositions can be run in
  parts, each with a `Langevin` for the atoms grown before it: the masks of a run are of
  the atoms at its start, `len(md.system)` of them.
- **The temperature** in `thermo` is that of all the atoms, with those in flight, and an
  atom of 0.2 eV counts as one at 1500 K. For the temperature of the film, take the
  velocities of the atoms below the plane that have neighbors.
- **Charge.** Ions are neutral atoms here.

## The energies and angles

`energy` and `angle` take one number or samples, of which each atom draws one. The usual
distributions are a line each:

```python
u = rng.random(10_000)
vapour = rng.gamma(2.0, units.BOLTZMANN * 1400.0, 10_000)  # evaporated at 1400 K
binding = 3.5  # eV
sputtered = binding * np.sqrt(u) / (1.0 - np.sqrt(u))  # Thompson's distribution
sputtered = sputtered[sputtered < 100.0]  # none has more than the ion gave
cosine = np.degrees(np.arcsin(np.sqrt(rng.random(10_000))))  # from a flat source
```

The mean of the atoms that leave a vapour is 2 kT, not 3/2 kT, as the fast ones leave
more often. The second is the distribution of
[Thompson (1968)](../reference/references.md#thompson1968) of sputtered atoms, proportional to
E / (E + U)<sup>3</sup>, U the binding energy of the surface of the target. Samples from
a program such as SRIM, or measured ones, are given the same way.

!!! warning "Energy and angle are drawn independently"
    Each atom draws its energy from all of `energy` and its angle from all of `angle`. A
    table in which fast atoms have other angles than slow ones loses that relation: give
    one run to each range of energies with its own angles.

## Energetic atoms

Above some 10 eV a fixed time step is too long for the impact. An
[`AdaptiveTimestep`](adaptive-timestep.md) shortens it as an atom arrives, and an
[`ElectronicStopping`](electronic-stopping.md) takes what the atoms lose to the electrons.
Atoms of 60 eV, one at a time:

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

- `every` counts steps, not time: with an adaptive time step the time between arrivals
  changes. Take `every` long enough for the crystal to cool between two impacts.
- One impact in a run: `every` as long as the run. Atoms are also taken out at the end of
  a run, so that `departed` holds what that impact sputtered.
- The potential must describe atoms this close. Many are not fitted there; a
  [ZBL repulsion](potentials/pair-potentials.md) is a common addition.
- Do not take the yield from atoms that leave slowly or after the run: those still
  below the plane at the end are not counted.

Checked against `fix deposit` and `fix electron/stopping` of LAMMPS: single copper atoms
falling straight on copper (001), 10 000 impacts with each code and energy, with the same
potential, stopping, time step rule, held layer and bath. The atoms sputtered per impact,
with their standard errors:

| Energy | MDAPY | LAMMPS |
|---|---|---|
| 100 eV | 0.203 ± 0.004 | 0.195 ± 0.004 |
| 200 eV | 0.511 ± 0.007 | 0.503 ± 0.007 |

The crystal is five cells thick and the stopping a simple function: the numbers compare the
codes and are not the yields of an experiment.

## An alloy film

`elements` takes the fraction of each element. The substrate may be of another one, as
long as the potential has all of them. With [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics)
neighbors of the film trade places while it grows. The potential, that of
[Cheng et al. (2009)](../reference/references.md#cheng2009), is fitted to the alloy;
[A metallic glass film](../examples/glass-film.md) tells where to get it and grows a film
with it:

<!-- skip-test -->
```python
from mdapy.simulation.controls import SwapAtoms

potential = EAM("ZrCuAl.lammps.eam")
arrivals = Deposit(
    {"Zr": 0.47, "Cu": 0.46, "Al": 0.07}, every=500, energy=vapour, seed=1, name="film"
)
swaps = SwapAtoms(every=100, swaps=2000, temperature=500.0, max_distance=3.6,
                  mask=~bottom, seed=1)  # fmt: skip
with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(200_000, thermo=5000, controls=[*layers, arrivals, swaps],
           restart="film.restart", restart_every=50_000)  # fmt: skip
```

`max_distance` is needed: without it, atoms in flight trade places with atoms of the film.
The swaps begin when the film has two elements that may trade.

## On many processes

A film grown on 4 [processes](processes.md) is that of one: over eight pairs of runs of
400 arrivals each, with the same arrivals in a pair, the atoms that left, the energy of an
atom, the heat of the bath, the thickness and the energy balance differ by less than twice
the standard errors of the differences.

The time of a step in ms, one thread a process, for copper films 200 Å wide with the EAM
of Zhou et al., the bottom held, a bath above it and an atom every 500 steps, beside `fix
deposit` of LAMMPS on the same film with a skin of 1 Å, that of MDAPY, and with its
default of 2 Å; 5000 steps of the thin film and 1500 of the thick one, each run once, on
two Intel Xeon Gold 6248:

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

MDAPY is the faster in eight of the ten rows, 1.08 to 1.18 times the speed of LAMMPS with the
thin film on up to 8 processes and 1.07 to 1.27 with the thick one. With the thin film on
16 and 32 processes LAMMPS is the faster: MDAPY runs at 0.98 and 0.85 of its speed. The
arrivals take 2 to 5 % of the time of MDAPY, and 7 % with the thick film on 16 processes.

## Parameters

`Deposit(elements, *, every, energy, atoms=1, angle=0.0, azimuth=None, position=None,
seed=None, name=None)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `elements` | str or mapping of str to float64 | | | the element of the atoms, or the fraction of each, normalized to sum to 1, by which that of each atom is drawn |
| `every` | int32 | | | steps between the arrivals; the first come at the start of the run |
| `energy` | float64 or (K,) float64 | | eV | the kinetic energy of each atom, positive, or samples of which each draws one, all alike |
| `atoms` | int32 | 1 | | atoms that arrive at a time |
| `angle` | float64 or (K,) float64 | 0.0 | degrees | the angle between the velocity and the normal, from 0 to below 90, or samples as for `energy` |
| `azimuth` | float64 | `None` | degrees | the direction of the velocity in the plane, from x towards y; by default drawn for each atom |
| `position` | float64 | `None` | Å | the z of the plane, above every atom; by default the upper face of the box |
| `seed` | int32 | `None` | | seed of the draws, positive; unpredictable when `None`; the runs with a seed draw [one sequence](ensembles.md#seeds-over-several-runs) |
| `name` | str | `None` | | with a name, `thermo` records what is below |

- **The plane** should stay more than the cutoff of the potential above the highest atom
  of the film: an atom starts farther than the cutoff from every other one, at a place
  drawn again until it does. Close to a rough film only the places above its valleys would
  be left. After 100 places the run stops with `CalculationFailed`. An atom
  of the film that rises above the plane is taken out as any other.
- **The box** is periodic along two vectors normal to z, and open along the third.
- **The layers.** Hold the bottom, or the momentum of the arrivals pushes the crystal
  down. The bath belongs below the atoms that the impacts reach, for a bath there would
  brake them. A run with a `Deposit` takes no thermostat or barostat of all the atoms, only
  `ensemble="nve"`: they would brake the atoms in flight.
- **The cost** of an arrival is a neighbor list and the forces once more: the time of two or
  three steps on the processor and of three to six on the GPU, however many `atoms` arrive
  at it.
- **The atoms that arrive** are in no `Hold`, `Move`, `AddForce` or `Langevin` of the run.
  They feel an `ElectronicStopping`, and a `SwapAtoms` moves them, whatever its mask.
- **On [many processes](processes.md)** the same atoms arrive as on one, at the same steps
  with the same elements, energies and angles, for one `seed`. They start at the same places
  too, until the runs have parted by rounding, as two runs of the same atoms do in time:
  then a place that was too close to an atom in one run may be free in the other.

## Results

`md.system` has the atoms there are now, those that arrived after the others. Its `id`
(int64) tells each one: 1, 2, 3 and so on, or going on from the `id` the system had, and
never given twice. Trajectories in xyz, LAMMPS dump and MDAPY's own format hold frames of
different numbers of atoms.

`thermo` records in a run with a `Deposit`:

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `atoms` | int64 | | the number of atoms |
| `<name>_arrived` | int64 | | atoms that arrived since the run began |
| `<name>_left` | int64 | | atoms taken out since the run began |
| `<name>_energy` | float64 | eV | the energy that both added: of those that arrived, kinetic and potential, less that of those taken out |

Without baths, `total_energy` less `<name>_energy` is constant but for the error of the
time step: a check of the time step. With them, take off the `<name>_energy` of each named
`Langevin` too, and add `electronic_loss`.

`md.departed`, a `polars.DataFrame`, lists the atoms taken out in all the runs:

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `id` | int64 | | the atom |
| `element` | the type of `element` in the system | | its element |
| `step` | int64 | | the step after which it was taken out, at the first arrival after it crossed the plane or at the end of the run |
| `positions` | (3,) float64 | Å | where it was |
| `velocities` | (3,) float64 | Å/ps | its velocity |

A [restart file](restart.md) keeps all of it, and the run goes on with the same arrivals.

## Errors

`InvalidParameter` for options out of range; another ensemble than `"nve"`; the `beads` of
[path integrals](pimd.md); an element the potential, or the table of an
`ElectronicStopping`, does not have; a box not as above; atoms above the plane;
a potential without a cutoff, or a [MIRAP](potentials/mirap.md) model with experts, which
are merged by the composition; columns of the system other than `element`, `id`, `mass`, `image` and
`movable`, for which the arrivals would have no value, such as `type`: drop them; magnetic
moments; several processes with a GPU each, or with a `SwapAtoms`: run these in one process;
and a `Deform`, a `Switch`, a `TwoTemperature`, a
`SwapAtoms` without `max_distance` or a high `Wall` across z in the same run.
