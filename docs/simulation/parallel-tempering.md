# Parallel tempering

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md) with a potential there · any calculator · [many processes](processes.md), each with its replicas</p>

A cluster, a small alloy or a defect may have several states with high barriers between
them. At a low temperature molecular dynamics stays in the state it started from, and its
averages are those of this state alone. `mdapy.simulation.ParallelTempering` runs the same
atoms at several temperatures at once, the *replicas*, and lets neighboring temperatures
trade their replicas now and then, each trade accepted by a rule that keeps every
temperature in equilibrium ([Hukushima and Nemoto 1996](../reference/references.md#hukushima1996)).
A replica then crosses the barriers while it is hot and brings what it found to the low
temperatures. The method is also called replica exchange;
[Earl and Deem (2005)](../reference/references.md#earl2005) review it.

!!! warning "Not for large systems, and not for glasses"
    The temperatures have to lie closer the larger the system is, so the number of
    replicas grows as the square root of the number of atoms, and the way from the lowest
    temperature to the highest grows with it. It is a method for some tens to some
    thousands of atoms. For bulk glasses its gain is modest
    ([Berthier and Reichman 2023](../reference/references.md#berthier2023)): a replica
    forgets its structure only at the top, and what it brings down is no better than a
    quench from there. To bring the order of the elements of a glass or an alloy toward
    equilibrium, swap atoms while it cools slowly: [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics).

    Nor is it a way to collect training structures for a machine learning potential. Every
    temperature is sampled as plain dynamics samples it, so the structures are those of plain
    runs at the same temperatures and pressures, and these are cheaper: see
    [generating structures](../mlip/generation.md).

## A cluster that melts

Thirteen argon atoms make an icosahedron, which melts and freezes again and again over a
range of temperatures. Six short runs give the mean energy at some temperatures, from
which `temperature_ladder` finds temperatures that trade equally often:

```python
import numpy as np
from mdapy import Box, System
from mdapy.calculators import LennardJones
from mdapy.simulation import ParallelTempering, temperature_ladder
from mdapy.simulation.controls import Indenter

potential = LennardJones({"Ar": (0.0104, 3.4)}, cutoff=13.6)

# an atom in the middle of twelve at the corners of an icosahedron
golden = (1 + 5**0.5) / 2
corners = [[0, s, t * golden] for s in (1, -1) for t in (1, -1)]
corners = np.vstack([np.roll(corners, k, axis=1) for k in range(3)])
places = np.vstack([[0, 0, 0], 3.67 * corners / np.hypot(1, golden)]) + 25.0
cluster = System(places, Box(50.0, pbc=False), elements=["Ar"] * 13)

# a sphere that no atom leaves
wall = Indenter(center=(25, 25, 25), radius=13.6, side="in", stiffness=0.01)
options = {
    "exchange_every": 50,
    "thermo": 50,
    "thermostat_damping": 0.5,
    "controls": [wall],
}

few = ParallelTempering(
    cluster, potential, [22, 27, 32, 37, 42, 48], timestep=0.01, seed=1
)
few.run(4000, **options)
late = few.thermo.filter(few.thermo["step"] > 1000)
means = [
    late.filter(late["target"] == t)["potential_energy"].mean()
    for t in few.temperatures
]
temperature_ladder(few.temperatures, means, lowest=22, highest=48)
# 22, 27.7, 31.8, 35.6, 40.6 and 48 K
```

Closer temperatures than needed do no harm to so small a system, and draw a smoother
curve. The fluctuations of the energy give the heat capacity at each:

<!-- skip-test -->
```python
from mdapy.units import BOLTZMANN
from mdapy.visualization import plot

temperatures = np.geomspace(22, 48, 10)
with ParallelTempering(
    cluster, potential, temperatures, timestep=0.01, seed=2, log="tempering.log"
) as pt:
    pt.run(1_000_000, **options)

pt.exchanges  # attempted, accepted and acceptance of every two neighbors
pt.round_trips  # of each replica, from the lowest temperature to the highest and back

rows = pt.thermo.filter(pt.thermo["step"] > 100_000)
capacity = []
for t in temperatures:
    energy = rows.filter(rows["target"] == t)["potential_energy"]
    # in kB per atom, 3/2 of it kinetic
    capacity.append(energy.var() / (BOLTZMANN * t) ** 2 / 13 + 1.5)

with plot.style():
    fig, ax = plot.figure("single", 65)
    ax.plot(temperatures, capacity, "o-")
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel(r"Heat capacity ($k_\mathrm{B}$ per atom)")
    plot.save(fig, "images/parallel-tempering", formats=("png",))
```

![The heat capacity of thirteen argon atoms](images/parallel-tempering.png)

*The heat capacity of Ar<sub>13</sub> from one run of ten temperatures: ten million steps in all, at
0.29 ms each on one core of an Apple M5, the time of a step of `MolecularDynamics`.*

The peak near 35 K is the melting of the cluster: over some kelvin it is now an icosahedron,
now a liquid drop. In this run every replica went from the lowest temperature to the highest
and back 17 to 29 times, and 54 to 76 % of the trades were accepted. A second run with
another seed gives capacities that differ by at most 0.3 $k_\mathrm{B}$. The rise at the last
temperature is that of atoms leaving the drop, and depends on the radius of the sphere.

## Reading the results

- `thermo` has a row for **each temperature** every `thermo` steps. `target` is the
  temperature the thermostat holds, `replica` the one that was there. The rows of one
  `target` are a sample of the equilibrium at it, also under `"npt"`.
- **The atoms at one temperature are pieces of different replicas.** They give averages,
  not times: no diffusion, no velocity correlations, no viscosity.
- **Is it long enough?** Every replica should have gone from the lowest temperature to the
  highest and back several times, `round_trips`. That is needed but not enough: the walk
  may be quick while the replicas do not change their state at the top. Run it twice, once
  from the ordered and once from the molten or random state, which `system` takes for each
  temperature: the averages have to agree.
- An acceptance near 0 between two neighbors splits the temperatures into two groups that
  never meet. Put another between them. Much above 0.4 the temperatures are closer than they
  need to be: about 0.2 is found best for the walk where the energies are normally
  distributed ([Earl and Deem 2005](../reference/references.md#earl2005)), and more leaves
  room for where they are not.

## Choosing the temperatures

The highest has to be one at which the system forgets its state within a small part of the
run. The lowest is the one of interest. Those between them:

`temperature_ladder(temperatures, enthalpies, *, lowest, highest, acceptance=0.4)` takes the
mean energies of a few short runs and gives the smallest number of temperatures whose
neighbors trade with at least this probability, the same for every two:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `temperatures` | (K,) float64 | | K | the temperatures of the short runs, two or more, rising |
| `enthalpies` | (K,) float64 | | eV | the mean potential energy of the whole system at each, at constant pressure plus the pressure times the mean volume; without the kinetic energy, which takes no part in the trades; it has to rise |
| `lowest`, `highest` | float64 | | K | the first and the last temperature of the result, within those of the short runs |
| `acceptance` | float64 | 0.4 | | the least probability of a trade |

It returns the temperatures, (M,) float64 in K. The energies are taken as normally
distributed, with the fluctuations that the slope of their mean gives; the mean
acceptance of two temperatures is then $\operatorname{erfc}(\sqrt{m}/2)$, with
$m = (1/k_\mathrm{B}T_1 - 1/k_\mathrm{B}T_2)(H_2 - H_1)$ and the enthalpies $H$. Where the energies are
not in equilibrium, below a glass transition, or at a first-order transition, where they
have two peaks, the real acceptance is another: look at `exchanges` after a short run.

## Parameters

`ParallelTempering(system, potential, temperatures, *, timestep=0.001, seed=None, log=None,
comm=None)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System`, or one for each temperature | | | the atoms every replica starts from, or a system for each temperature, the lowest first, of the same atoms |
| `potential` | `Calculator` | | | the interaction, shared by the replicas |
| `temperatures` | (M,) float64 | | K | two or more temperatures, rising |
| `timestep` | float64 | 0.001 | ps | the time step of every replica; choose it for the highest temperature |
| `seed` | int64 | `None` | | of the velocities, the random forces and the trades; unpredictable when `None` |
| `log` | str, path or stream | `None` | | writes a heading, a row for each temperature every `thermo` steps, and the trades of each run |
| `comm` | communicator of mpi4py | `None` | | the processes that share the replicas; by default every process that MPI started |

`run(steps, *, ...)` runs every replica, and `iterate(steps, *, save_every, ...)` gives the
atoms too, a tuple with a `System` for each temperature every `save_every` steps:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `steps` | int32 | | | steps of each replica |
| `exchange_every` | int32 | 100 | | steps between the trades; the neighbors 0–1, 2–3, … and 1–2, 3–4, … try in turn |
| `ensemble` | str | `"nvt"` | | `"nvt"`, for replicas with one and the same box, or `"npt"` |
| `pressure` | float64 | `None` | GPa | the pressure of `"npt"`, one for every replica |
| `barostat` | str | `"iso"` | | how the box changes, as in [ensembles](ensembles.md); the boxes of the replicas may differ only by what it changes |
| `thermostat` | str | `"langevin"` | | `"langevin"`, whose random forces sum to zero where every atom is free, or `"nose-hoover"` |
| `thermostat_damping` | float64 | `None` | ps | 100 time steps when `None` |
| `barostat_damping` | float64 | `None` | ps | 1000 time steps when `None` |
| `thermo` | int32 | 100 | | records the state of every replica every this many steps |
| `controls` | sequence | `None` | | `SwapAtoms` without a temperature, and `Indenter` that do not move |
| `progress`, `cancel` | | `None` | | as in [`MolecularDynamics.run`](running.md) |
| `restart`, `restart_every` | str or path, int32 | `None`, 1000 | | writes one [restart file](restart.md) of every replica |

What it holds:

| Name | Type | Meaning |
|---|---|---|
| `thermo` | `polars.DataFrame` | the [records](records.md) of molecular dynamics, with `target` (float64, K) and `replica` (int64); a row for each temperature |
| `exchanges` | `polars.DataFrame` | a row for every two neighbors: `lower`, `upper` (float64, K), `attempted`, `accepted` (int64) and `acceptance` (float64) |
| `round_trips` | (M,) int64 | how often each replica went from the lowest temperature to the highest and back |
| `systems` | tuple of `System` | the atoms at each temperature now, the lowest first, with `temperature` and `replica` in `info` |
| `temperatures` | (M,) float64 | in K |
| `step` | int32 | steps run |

`save(path)`, `ParallelTempering.load(path, potential)` and `resume()` work as those of
[molecular dynamics](restart.md), also on another number of processes. A run that goes on
from a file agrees with one that did not stop to rounding, not to the last bit, as its
neighbor lists are built again.

## With swaps of atoms

[`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics) in `controls` swaps the elements
of every replica at the temperature where it is; its counts in `thermo` are those of the
temperature. Swaps that are hardly accepted when cold are made hot and travel down:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation.controls import SwapAtoms

# 108 atoms of Cu3Au, the elements at random
alloy = build_crystal("fcc", 3.8, elements="Cu", repeat=3)
elements = ["Au"] * 27 + ["Cu"] * 81
alloy = alloy.with_columns(element=np.random.default_rng(1).permutation(elements))

with ParallelTempering(
    alloy, EAM.zhou(["Cu", "Au"]), np.geomspace(400, 900, 8), timestep=0.002, seed=1
) as pt:
    pt.run(
        100_000,
        ensemble="npt",
        pressure=0.0,
        controls=[SwapAtoms(every=20, swaps=200, name="swaps")],
    )
```

## On a GPU and on many processes

With a potential on the GPU the replicas run there one after another, between two trades
each, and share the potential. The replicas themselves need little memory. Measured on an
RTX A2000, with one potential for all:

| Atoms in each replica | EAM, for each replica more | NEP, for each replica more |
|---|---|---|
| 2048 | 4 MiB | 2.5 MiB |
| 10 976 | 20 MiB | 16 MiB |

A small system does not fill a GPU, and the replicas do not fill it together, as they take
turns: M replicas take M times as long as one. A step of one replica, on the same GPU and on
four threads of a Core i5-12600K:

| Atoms in each replica | EAM, GPU | EAM, 4 threads | NEP, GPU | NEP, 4 threads |
|---|---|---|---|---|
| 500 | 0.37 ms | 0.82 ms | 0.40 ms | 2.5 ms |
| 2048 | 0.38 ms | 1.8 ms | 0.46 ms | 8.0 ms |
| 10 976 | 0.55 ms | 7.4 ms | 0.87 ms | 39 ms |

With some hundred atoms and an empirical potential a node of processors, every replica on a
few cores of its own, is therefore as good or better. Under MPI every process takes its share
of the replicas, and its own GPU where there are several:

```bash
MDAPY_NUM_THREADS=2 mpirun -np 10 python tempering.py
```

There may be at most as many processes as temperatures, and best a divisor of their number.
The results do not depend on it to the last bit. Every process holds the same records;
read `systems` on all of them.

## Errors

`InvalidParameter` for temperatures that do not rise, systems that are not the same atoms,
atoms held by a `movable` column that are not at the same places in every replica, held
atoms with `"npt"`, boxes that the run would not bring to each other, more processes than
temperatures, magnetic moments, an ensemble other than `"nvt"` and `"npt"`, and controls
other than those above;
`CalculationFailed` if the energy or the forces stop being finite; `Cancelled` if cancelled.
There is no engine of LAMMPS here: a `LAMMPS` calculator gives its forces to MDAPY's
dynamics. LAMMPS has `temper` for its own.

## The method

Two neighbors at the temperatures $T_1$ and $T_2$, with the potential energies $U_1$ and $U_2$ and
the volumes $V_1$ and $V_2$, trade with the probability

$$
\min\left(1, \exp\left[\left(\frac{1}{k_\mathrm{B} T_1} - \frac{1}{k_\mathrm{B} T_2}\right)
\left(U_1 - U_2 + P (V_1 - V_2)\right)\right]\right),
$$

the ratio of the probabilities of the two states after and before. What they trade is the
temperature, a number; the atoms stay where they are, on their processor or GPU.

**The velocities** are multiplied by the square root of the ratio of the temperatures. The
kinetic energy then drops out of the rule. The thermostats and the barostat have kinetic
energies as well: their rates stay and their masses go as the temperature, which does the
same for them ([Mori and Okamoto 2010](../reference/references.md#mori2010)). The energy in
an `Indenter` belongs to $U$.

**Which neighbors try.** The pairs 0–1, 2–3, … and 1–2, 3–4, … in turn. A replica that was
just accepted goes on in the same direction, and crosses the temperatures faster than
with pairs drawn at random ([Syed et al. 2022](../reference/references.md#syed2022)).

**Compared with** the exact probabilities of all 24 assignments of four replicas that do not
move; the exact energies, their fluctuations and the acceptance of atoms on springs; the exact
volume of an ideal gas at constant pressure; runs of `MolecularDynamics`, the same to rounding
where nothing is traded; and `temper` of LAMMPS, for 108 argon atoms at 40, 44, 48.5 and
53.5 K over 80 000 steps: the mean energies differ by at most 2.9 meV in 8.1 eV, 1.6 times their
statistical error, and the acceptances are 0.41, 0.40 and 0.43 here against 0.41, 0.44 and
0.39 ± 0.01 there. The heat capacity of 13 Lennard-Jones atoms, from four runs of 16
temperatures, has its peak at $k_\mathrm{B}T/\varepsilon$ = 0.2867 ± 0.0003 with
9.00 ± 0.05 $k_\mathrm{B}$ per atom; [Frantz (1995)](../reference/references.md#frantz1995)
found 0.2875 ± 0.0007 and 9.06 ± 0.01 by Monte Carlo. Above the peak the numbers depend on
the sphere that holds the atoms, fixed here and around the center of mass there.

!!! quote "Please cite"
    [Hukushima and Nemoto (1996)](../reference/references.md#hukushima1996), and
    [Mori and Okamoto (2010)](../reference/references.md#mori2010) at constant pressure.
