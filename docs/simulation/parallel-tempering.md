# Parallel tempering

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md) with a potential there · any calculator · [many processes](processes.md), each with its replicas</p>

A cluster, a small alloy or a defect may have several states with high barriers between
them. At a low temperature, molecular dynamics stays in the state it started from, and its
averages describe only this state.

`ParallelTempering` solves this by running several copies of the system at once, the
*replicas*, each at a temperature of its own. Now and then, two replicas at neighboring
temperatures exchange their temperatures. A rule decides whether an exchange is accepted,
and it keeps every temperature in equilibrium ([Hukushima and Nemoto
1996](../reference/references.md#hukushima1996)). A replica therefore crosses barriers while
it is hot, and takes the states it finds down to the low temperatures. The method is also
called replica exchange. [Earl and Deem (2005)](../reference/references.md#earl2005) review
it.

!!! warning "When not to use it"
    - **Large systems.** The larger the system, the closer the temperatures must lie. The
      number of replicas grows as the square root of the number of atoms, and so does the
      way
      from the lowest temperature to the highest. Use the method for some tens to some
      thousands of atoms.
    - **Bulk glasses.** Here the gain is modest ([Berthier and Reichman
      2023](../reference/references.md#berthier2023)). A replica forgets its structure only
      at
      the highest temperature, and what it brings down is no better than a quench from
      there.
      To bring the arrangement of the elements in a glass or an alloy closer to equilibrium,
      swap atoms while it cools slowly, with
      [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics).
    - **Training structures** for a machine-learned potential. Every temperature is sampled
      in
      the same way as in plain molecular dynamics, so plain runs at the same temperatures
      and
      pressures produce the same kind of structures at a lower cost. See
      [Generating structures](../mlip/generation.md).

## A cluster that melts

Thirteen argon atoms form an icosahedron. Over a range of temperatures this cluster melts
and freezes again and again. Before the actual simulation, six short runs measure the mean
energy at some temperatures. From these, `temperature_ladder` finds temperatures at which
all neighbors exchange equally often:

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

The system is so small that more temperatures than these cost little, and they make the
curve smoother. The long run therefore uses ten. The heat capacity at each temperature
follows from the fluctuations of the energy:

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

*Heat capacity of Ar<sub>13</sub> from one run with ten temperatures. The peak near 35 K is
the melting of the cluster.*

**Melting.** The peak is a few kelvin wide. In this range the cluster is sometimes an
icosahedron and sometimes a liquid drop. The rise at the last temperature comes from atoms
that leave the drop, and depends on the radius of the sphere.

**Quality of the run.** Every replica went from the lowest temperature to the highest and
back 17 to 29 times, and 54 to 76 % of the exchanges were accepted. A second run with
another seed gives heat capacities that differ by at most 0.3 $k_\mathrm{B}$.

**Cost.** The run made ten million steps in all, at 0.29 ms each on one core of an Apple M5.
This is as fast as a step of `MolecularDynamics`.

## Reading the results

- **`thermo` has one row for each temperature**, every `thermo` steps. `target` is the
  temperature that the thermostat keeps, and `replica` is the replica that was there. All
  rows with the same `target` sample the equilibrium at this temperature, also under
  `"npt"`.
- **Do not compute time-dependent properties.** The atoms at one temperature come from
  different replicas in turn. You can average over them, but they do not form a trajectory,
  so diffusion, velocity correlations and viscosity are out of reach.
- **Check whether the run is long enough.** Every replica should have made several round
  trips from the lowest temperature to the highest and back, which `round_trips` counts.
  This alone is not sufficient, because replicas may move through the temperatures quickly
  without changing their state at the top. Therefore run twice, once from the ordered state
  and once from the molten or random state, and check that the averages agree. `system`
  accepts a starting state for each temperature.
- **Look at the acceptance of each pair in `exchanges`.** If it is near 0 for one pair, the
  temperatures fall into two groups that never mix, so add a temperature between the two. If
  it is much above 0.4, the temperatures are closer than necessary. About 0.2 moves the
  replicas fastest when the energies are normally distributed ([Earl and Deem
  2005](../reference/references.md#earl2005)). A higher value leaves a margin for energies
  that are not.

## Choosing the temperatures

Take the temperature you are interested in as the lowest. At the highest one, the system
should forget its state within a small part of the run. To find the temperatures between
them, make a few short runs and give their mean energies to
`temperature_ladder(temperatures, enthalpies, *, lowest, highest, acceptance=0.4)`. It
returns the smallest number of temperatures whose neighbors exchange with at least the
probability `acceptance`, which is the same for all pairs:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `temperatures` | (K,) float64 | | K | the temperatures of the short runs, two or more, rising |
| `enthalpies` | (K,) float64 | | eV | the mean potential energy of the whole system at each temperature. At constant pressure add the pressure times the mean volume. Leave out the kinetic energy, which plays no role in the exchanges. The values must rise |
| `lowest`, `highest` | float64 | | K | the first and the last temperature of the result, within the range of the short runs |
| `acceptance` | float64 | 0.4 | | the lowest probability of an exchange, between 0 and 1 |

The result is an (M,) float64 array of temperatures in K. The function assumes normally
distributed energies, whose fluctuations follow from the slope of the mean energy. The mean
acceptance between two temperatures is then $\operatorname{erfc}(\sqrt{m}/2)$ with
$m = (1/k_\mathrm{B}T_1 - 1/k_\mathrm{B}T_2)(H_2 - H_1)$, where $H$ are the enthalpies.

This assumption fails below a glass transition, where the energies are not in equilibrium,
and at a first-order transition, where they have two peaks. The real acceptance then
differs, so check `exchanges` after a short run.

## Parameters

`ParallelTempering(system, potential, temperatures, *, timestep=0.001, seed=None, log=None, comm=None)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System`, or one for each temperature | | | the atoms from which every replica starts, or one system for each temperature, the lowest first. All systems must contain the same atoms |
| `potential` | `Calculator` | | | the potential, shared by all replicas |
| `temperatures` | (M,) float64 | | K | two or more temperatures, rising |
| `timestep` | float64 | 0.001 | ps | the time step of every replica. Choose it for the highest temperature |
| `seed` | int64 | `None` | | seed of the velocities, the random forces and the exchanges, positive. `None` means a random seed |
| `log` | str, path or stream | `None` | | a file, which is overwritten, or a stream to write a log to: a heading, a row for each temperature every `thermo` steps, and the exchanges of each run |
| `comm` | communicator of mpi4py | `None` | | the processes that share the replicas, by default all that MPI started |

`run(steps, *, ...)` runs every replica. `iterate(steps, *, save_every, ...)` also returns
the atoms every `save_every` steps, as a tuple with one `System` for each temperature:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `steps` | int32 | | | number of steps of each replica |
| `exchange_every` | int32 | 100 | | number of steps between exchanges. The pairs 0–1, 2–3, … and the pairs 1–2, 3–4, … take turns. With two temperatures there is only one pair, which tries at every exchange |
| `ensemble` | str | `"nvt"` | | `"nvt"`, for which all replicas need the same box, or `"npt"` |
| `pressure` | float64 | `None` | GPa | the pressure for `"npt"`, the same for every replica |
| `barostat` | str | `"iso"` | | how the box changes, see [Ensembles](ensembles.md). The boxes of the replicas may differ only in what the barostat changes |
| `thermostat` | str | `"langevin"` | | `"langevin"` or `"nose-hoover"`. The random forces of `"langevin"` sum to zero when every atom is free |
| `thermostat_damping` | float64 | `None` | ps | damping time of the thermostat. `None` means 100 time steps |
| `barostat_damping` | float64 | `None` | ps | damping time of the barostat. `None` means 1000 time steps |
| `thermo` | int32 | 100 | | number of steps between records of every replica |
| `controls` | sequence | `None` | | `SwapAtoms` without a temperature, and `Indenter` that do not move |
| `progress`, `cancel` | | `None` | | as in [`MolecularDynamics.run`](running.md) |
| `restart`, `restart_every` | str or path, int32 | `None`, 1000 | | writes one [restart file](restart.md) with all replicas every `restart_every` steps and at the end |

The object has these attributes:

| Name | Type | Meaning |
|---|---|---|
| `thermo` | `polars.DataFrame` | the [records](records.md) of molecular dynamics, with one row for each temperature and the additional columns `target` (float64, K) and `replica` (int64) |
| `exchanges` | `polars.DataFrame` | one row for each pair of neighbors: `lower`, `upper` (float64, K), `attempted`, `accepted` (int64) and `acceptance` (float64) |
| `round_trips` | (M,) int64 | how many times each replica went from the lowest temperature to the highest and back |
| `systems` | tuple of `System` | the current atoms at each temperature, the lowest first, with `temperature` and `replica` in `info` |
| `temperatures` | (M,) float64 | the temperatures in K |
| `step` | int32 | number of steps run so far |

`save(path)`, `ParallelTempering.load(path, potential)` and `resume()` work as for
[molecular dynamics](restart.md), and you may continue on another number of processes. The
continued run builds its neighbor lists anew, so it agrees with an uninterrupted run up to
rounding, but not to the last bit.

## With swaps of atoms

A [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics) in `controls` swaps atoms
of different elements in every replica, at the temperature the replica has at that moment.
Swaps that are hardly ever accepted at a low temperature then happen at a high one, and the
new arrangement travels down. The counts of the swaps in `thermo` belong to the temperature,
not to the replica:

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

**Memory of the GPU.** All replicas share one potential, and each needs little memory of its
own. On an RTX A2000, every additional replica takes:

| Atoms in each replica | EAM, for each replica more | NEP, for each replica more |
|---|---|---|
| 2048 | 4 MiB | 2.5 MiB |
| 10 976 | 20 MiB | 16 MiB |

**Speed.** The replicas run on the GPU one after another, so M replicas take M times as long
as one. A small system does not use a GPU fully, and more replicas do not change that. The
next table compares one step of one replica on the same GPU and on four threads of a Core
i5-12600K:

| Atoms in each replica | EAM, GPU | EAM, 4 threads | NEP, GPU | NEP, 4 threads |
|---|---|---|---|---|
| 500 | 0.37 ms | 0.82 ms | 0.40 ms | 2.5 ms |
| 2048 | 0.38 ms | 1.8 ms | 0.46 ms | 8.0 ms |
| 10 976 | 0.55 ms | 7.4 ms | 0.87 ms | 39 ms |

On a node of processors, the replicas can run side by side instead, each on a few cores. For
some hundred atoms and an empirical potential, this is as fast as one GPU or faster. Start
the script under MPI, and every process computes a share of the replicas. With several GPUs,
each process uses one of its own:

```bash
MDAPY_NUM_THREADS=2 mpirun -np 10 python tempering.py
```

You can use at most as many processes as temperatures. The replicas are shared evenly when
the number of processes divides the number of temperatures. The results are the same to the
last bit for any number of processes, and every process has the same records. `systems`
collects the atoms from all processes, so read it on every one of them.

## Errors

`ParallelTempering` raises `InvalidParameter` when

- `temperatures` do not rise, or there are fewer than two;
- the systems are not the same atoms, or atoms held by a `movable` column are at different
  places in different replicas;
- there are more processes than temperatures;
- the potential has magnetic moments.

`run` and `iterate` raise it when

- the ensemble is not `"nvt"` or `"npt"`, or atoms are held under `"npt"`;
- `pressure` is set for `"nvt"`, or is not a single number;
- `thermostat_damping` is infinite;
- the boxes of the replicas differ in more than what the barostat changes;
- `controls` contains anything except a `SwapAtoms` without a temperature and `Indenter`
  that do not move.

They raise `CalculationFailed` when the energy or the forces are no longer finite, and
`Cancelled` when you cancel the run.

With a `LAMMPS` calculator, LAMMPS computes the forces and MDAPY runs the dynamics. For
parallel tempering within LAMMPS itself, use its command `temper`.

## The method

Two neighbors at the temperatures $T_1$ and $T_2$, with the potential energies $U_1$ and
$U_2$ and the volumes $V_1$ and $V_2$, exchange with the probability

$$
\min\left(1, \exp\left[\left(\frac{1}{k_\mathrm{B} T_1} - \frac{1}{k_\mathrm{B} T_2}\right)
\left(U_1 - U_2 + P (V_1 - V_2)\right)\right]\right).
$$

The exponential is the probability of the two states after the exchange divided by the
probability before it. The energy of the atoms in an `Indenter` is part of $U$. Only the
temperature is exchanged, which is a single number. The atoms stay on their processor or
GPU.

**Velocities.** At an exchange, the velocities are multiplied by the square root of the
ratio of the temperatures, so the kinetic energy cancels in the rule. Thermostats and
barostat have kinetic energies as well. Their rates are kept and their masses are scaled
with the temperature, so that these energies cancel too ([Mori and Okamoto
2010](../reference/references.md#mori2010)).

**Order of the pairs.** The pairs 0–1, 2–3, … and the pairs 1–2, 3–4, … take turns. A
replica whose exchange was accepted continues in the same direction, and so crosses the
temperatures faster than with pairs chosen at random ([Syed et al.
2022](../reference/references.md#syed2022)).

### How it was checked

- **Exact results.** Four replicas that do not move reach the exact probabilities of all 24
  assignments to the temperatures. Atoms on springs reproduce the exact energies, their
  fluctuations and the acceptance. An ideal gas at constant pressure reproduces the exact
  volume.
- **`MolecularDynamics`.** Where no exchange happens, the runs are the same up to rounding.
- **`temper` of LAMMPS.** 108 argon atoms ran at 40, 44, 48.5 and 53.5 K over 80 000 steps.
  The mean energies differ by at most 2.9 meV in 8.1 eV, which is 1.6 times their
  statistical error. The acceptances are 0.41, 0.40 and 0.43 in MDAPY, and 0.41, 0.44 and
  0.39 ± 0.01 in LAMMPS.
- **Published values.** Four runs of 13 Lennard-Jones atoms with 16 temperatures place the
  peak of the heat capacity at $k_\mathrm{B}T/\varepsilon$ = 0.2867 ± 0.0003, with 9.00 ±
  0.05 $k_\mathrm{B}$ per atom. [Frantz (1995)](../reference/references.md#frantz1995) found
  0.2875 ± 0.0007 and 9.06 ± 0.01 by Monte Carlo. Above the peak, the numbers depend on the
  sphere that confines the atoms. It is fixed in space here, and centered on the center of
  mass in his work.

!!! quote "Please cite"
    [Hukushima and Nemoto (1996)](../reference/references.md#hukushima1996), and
    [Mori and Okamoto (2010)](../reference/references.md#mori2010) at constant pressure.
