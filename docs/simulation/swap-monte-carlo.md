# Monte Carlo of swaps

<p class="runs-on" markdown>**Runs on** the processor and on the [GPU](gpu.md), with an [EAM](potentials/eam.md), a [NEP](potentials/nep.md) or a [MIRAP](potentials/mirap.md) potential</p>

`mdapy.simulation.swap_monte_carlo(system, calculator, *, temperature, swaps,
pairs=None, mask=None, max_distance=None, record_every=None, seed=0, log=None,
progress=None, cancel=None)` brings the arrangement of the elements of an alloy to equilibrium at a
temperature: atoms of different elements trade places, and each trade is accepted or
rejected by the change of the energy, the rule of
[Metropolis et al. (1953)](../reference/references.md#metropolis1953). The composition
is constant and every place stays where it is. Diffusion does the same work in a
crystal, over times far beyond molecular dynamics; here only the arrangements in
equilibrium have a meaning, not the way to them, which is no path in time.

A random alloy of three copper atoms to one of gold, at 700 K:

```python
import numpy as np
from mdapy.analysis import WarrenCowley
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM
from mdapy.simulation import swap_monte_carlo
from mdapy.visualization import plot

potential = EAM.zhou(["Cu", "Au"])
ordered = build_crystal("l1_2", 3.75, elements=["Cu", "Au"], repeat=(8, 8, 8))
random = random_alloy(ordered, {"Cu": 0.75, "Au": 0.25}, seed=1)

result = swap_monte_carlo(random, potential, temperature=700.0, swaps=200_000, seed=1)
result.system  # the atoms at the end
result.acceptance  # 0.18
result.records["energy"]  # falls from -7567.6 eV to about -7607 eV, then fluctuates
```

The Warren–Cowley parameter of the second shell is 1 in the ordered crystal, where all
second neighbors of gold are gold, and 0 in a random alloy. Heating the ordered crystal
and cooling the random alloy step by step shows where the order is lost:

```python
order = WarrenCowley(num_neighbors=(12, 6))


def sweep(system, temperatures):
    # each temperature starts from the arrangement of the one before
    second = []
    for k, temperature in enumerate(temperatures):
        system = swap_monte_carlo(
            system, potential, temperature=temperature, swaps=200_000, seed=k
        ).system
        second.append(order.compute(system)["Cu", "Au", 1])
    return second


warm = np.arange(250.0, 801.0, 50.0)
heated = sweep(ordered, warm)
cooled = sweep(random, warm[::-1])

with plot.style():
    fig, ax = plot.figure("single", 70)
    ax.plot(warm, heated, "o-", label="heated")
    ax.plot(warm[::-1], cooled, "s-", label="cooled")
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Warren–Cowley parameter, second shell")
    ax.legend()
    plot.save(fig, "images/swap-monte-carlo", formats=("png",))
```

![The order of Cu3Au heated and cooled](images/swap-monte-carlo.png)

*The order of 2048 atoms of Cu<sub>3</sub>Au on a rigid lattice, heated and cooled with
200 000 swaps at each temperature.*

Above 500 K both ways agree: that is equilibrium. Below, they do not: on cooling,
ordered domains form on different sublattices and few swaps are still accepted, so
the run is too short. Starting from both sides is the simplest check that a run is long
enough. The temperature of the transition is that of this potential on a lattice that
neither expands nor vibrates, not a prediction for the alloy.

!!! warning "Swaps drawn and swaps attempted"
    `swaps` is the number of swaps **drawn**. In a large system many are drawn at once,
    and those that overlap an earlier one of their batch are dropped without computing
    their energy: about half are left, 0.62 of them in 6912 atoms and 0.53 in 131 072
    atoms of this alloy; in small systems, as here, all of them. `attempted` gives the
    number of swaps whose energy was computed, the one to compare with the attempts of
    other programs.

## Swaps of neighbors

With `max_distance` only atoms closer than this trade places. The equilibrium is the same;
the way there is another one: atoms no longer jump across the box, so the composition
is conserved locally and moves by diffusion, as when layers mix or precipitates grow. A
layer of gold in copper, on fixed places at 1500 K:

```python
crystal = build_crystal("fcc", 3.75, repeat=(6, 6, 24))
z = crystal["positions"][:, 2]
layer = np.where((z > 33.0) & (z < 56.0), "Au", "Cu")
layered = crystal.with_columns(element=list(layer))
near = {"temperature": 1500.0, "max_distance": 3.2, "seed": 1}  # Å

short = swap_monte_carlo(layered, potential, swaps=20_000, **near)
longer = swap_monte_carlo(layered, potential, swaps=100_000, **near)
far = swap_monte_carlo(layered, potential, temperature=1500.0, swaps=20_000, seed=1)
short.sweeps, longer.sweeps  # 0.88 and 4.4: how often each pair of neighbors was tried


def gold(system):
    # the fraction of gold in slabs of one lattice constant
    slab = (z / 3.75 + 1e-6).astype(int)
    return np.bincount(slab, system["element"] == "Au") / np.bincount(slab)


with plot.style():
    fig, ax = plot.figure("single", 70)
    height = 3.75 * (np.arange(24) + 0.5)
    ax.plot(height, gold(layered), "k:", label="start")
    ax.plot(height, gold(short.system), "o-", label="neighbors, 20 000 swaps")
    ax.plot(height, gold(longer.system), "s-", label="neighbors, 100 000 swaps")
    ax.plot(height, gold(far.system), "^-", label="any distance, 20 000 swaps")
    ax.set_xlabel("z (Å)")
    ax.set_ylabel("Fraction of gold")
    ax.set_ylim(-0.05, 1.45)
    ax.legend()
    plot.save(fig, "images/swap-neighbors", formats=("png",))
```

![A layer of gold in copper spreads by swaps of neighbors](images/swap-neighbors.png)

*The gold spreads from its layer when neighbors swap, and is found everywhere at once
when atoms at any distance do.*

- `max_distance` belongs between the first and the second shell of neighbors, whose
  distances depend on the crystal; there is no default. It is at most the cutoff of the
  potential.
- Every pair of places closer than `max_distance` is drawn as often as any other, whatever
  its atoms. Pairs of elements are then tried as often as they are neighbors, not alike.
  A pair with nothing to swap, two atoms of one element or of a pair not in `pairs`, is
  drawn but not `attempted`. In a dilute alloy that is nearly every draw, 98 of 100 with 1 % of an
  element: where only the equilibrium counts, swap atoms at any distance.
- Compare runs by `sweeps`, not by the swaps drawn: the draws that were not dropped, those
  with nothing to swap too, over the number of pairs. A sweep is no time in seconds.
  Real alloys mostly diffuse by vacancies, over barriers that the swaps do not know.
- `fix neighbor/swap` of LAMMPS draws an atom and then one of its neighbors, with
  weights, a different choice of the pairs, and so it gives other averages.

## Swaps in molecular dynamics

`SwapAtoms`, a [control](controls.md) of a run of [molecular dynamics](running.md), makes
the same swaps every so many steps. Between them the atoms move, relax around their new
neighbors, vibrate, and the box expands: the elements and the positions reach
equilibrium together ([Sadigh et al. 2012](../reference/references.md#sadigh2012)
combine the two so). The same alloy at 600 K and no pressure, from the random and from
the ordered arrangement:

```python
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import SwapAtoms

ordered = build_crystal("l1_2", 3.85, elements=["Cu", "Au"], repeat=(6, 6, 6))
random = random_alloy(ordered, {"Cu": 0.75, "Au": 0.25}, seed=1)
swaps = SwapAtoms(every=10, swaps=200, seed=1, name="swaps")

for start in (random, ordered):
    with MolecularDynamics(start, potential, timestep=0.002) as md:
        md.velocities(600, seed=1)
        md.run(2000, ensemble="npt", temperature=600, pressure=0.0, controls=[swaps])
        order.compute(md.system)["Cu", "Au"]
        # -0.130 and 0.029 from the random, -0.128 and 0.027 from the ordered alloy
        md.thermo["swaps_accepted"]  # those accepted so far, at each record
```

Without the swaps, 4 ps of dynamics leave the two as they were. The configurations of such a
run also give the [difference of the chemical potentials](../properties/chemical-potential.md)
of two elements, and from it the free energy of the alloy.

`SwapAtoms(*, every, swaps, temperature=None, pairs=None, mask=None, max_distance=None,
seed=None, name=None)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `every` | int32 | | | steps between the swaps, which are made at the end of a step |
| `swaps` | int64 | | | number of swaps drawn each time, rounded up to whole batches |
| `temperature` | float64 or (float64, float64) | `None` | K | temperature of the swaps, or its values at the start and the end of the run; by default that of the thermostat of `"nvt"` or `"npt"`, along its ramp too; `"nve"` and `"nph"` need one |
| `pairs` | sequence of (str, str) | `None` | | the pairs of elements that trade places, as below |
| `mask` | (N,) bool | `None` | | the places whose atoms may trade; by default all |
| `max_distance` | float64 | `None` | Å | only atoms closer than this, where they are when the swaps are made, trade places: [swaps of neighbors](#swaps-of-neighbors) |
| `seed` | int32 | `None` | | seed of the draws, positive; unpredictable when `None`; the runs with a seed draw [one sequence](ensembles.md#seeds-over-several-runs) |
| `name` | str | `None` | | with a name, `thermo` records `<name>_attempted` and `<name>_accepted` (int64), the swaps attempted and accepted since the run began, and `<name>_energy` (float64, eV), the potential energy they added; with `max_distance` also `<name>_sweeps` (float64) |

- The two atoms take their masses and velocities along, so that the kinetic energy and
  the momentum do not change, and the forces are computed again: one more computation
  in a step with swaps.
- A row of the system is a place, not an atom: its `element`, `type` and `mass` change
  between frames. An analysis over time that follows atoms by their rows, such as the
  diffusion or the velocity correlation of each element, needs frames of a run without
  swaps.
- With `"nve"` or `"nph"` the swaps exchange heat with the atoms: they are a thermostat,
  and the energy is no longer constant. The temperature they hold lies a little below
  their own, by an error that falls with the square of the time step. In a test of 32
  atoms with masses of 64 and 16 at 900 K it was 16 K at 3 fs, 8 K at 2 fs and 2 K at
  1 fs; at 0.5 fs none was seen within the statistical error of 0.3 K. Use a thermostat,
  or a time step half of the usual one or less; light atoms and stiff bonds, which
  vibrate faster, need a smaller one.
- A temperature of the swaps other than that of the thermostat gives no equilibrium.
- They run in MDAPY's dynamics, in one process; not in LAMMPS, whose own `fix atom/swap`
  a `md.command` defines, nor with `beads`, magnetic moments,
  `"nphug"`, `"msst"`, a `Switch`, an `ElectronicStopping` or a `TwoTemperature`. Atoms
  that are held, moved or not free along some direction must be outside `mask`.

## With a NEP potential

A [`NEP`](potentials/nep.md) is given in place of the EAM potential:

<!-- skip-test -->
```python
from mdapy.calculators import NEP

potential = NEP("nep.txt")  # of chromium, cobalt and nickel
alloy = random_alloy(
    build_crystal("fcc", 3.55, repeat=(10, 10, 10)),
    {"Cr": 1 / 3, "Co": 1 / 3, "Ni": 1 / 3},
)
result = swap_monte_carlo(alloy, potential, temperature=700.0, swaps=200_000)
swaps = SwapAtoms(every=100, swaps=2000, temperature=700.0)
```

A swap costs far more than with EAM: in 55 296 atoms of CrCoNi (cutoffs 6 and 4 Å, 80
neurons) a Xeon Gold 6230 attempts 1100 swaps a second on one thread and 17 000 on 20, where
an EAM potential of nickel and cobalt makes 120 000 and 370 000. The energy and forces of all the
atoms take as long as some 2500 to 3000 attempts there, so that computing the whole energy
for each swap would be thousands of times slower.

In molecular dynamics each round of swaps costs, besides its swaps, what is kept of each
atom and the forces once more: as long as N/14 to N/8 attempts among N atoms on one
thread and N/12 on 20, from 55 296 to 442 368 atoms. Attempt at least some N/10 swaps a
round, which is `swaps` of about N/5, and make rounds less often instead.

## With a MIRAP potential

A [`MIRAP`](potentials/mirap.md) model without message layers, one of mirap's sizes S, M
and L, is given in the same way:

<!-- skip-test -->
```python
from mdapy.calculators import MIRAP

potential = MIRAP("mirap-m-matpes-r2scan.txt.xz")
result = swap_monte_carlo(alloy, potential, temperature=700.0, swaps=20_000)
```

In 32 000 atoms of CrCoNi a Xeon Gold 6248 attempts 630 swaps a second with the size S, 180
with M and 60 with L on one thread, and 11 000, 3900 and 1500 on all its 40 cores, the best
number there. In 4000 atoms, where few swaps are far enough apart to be tried at once, it
is 4800, 1700 and 690 on 20 threads, and more threads help L alone, by a quarter. The energy
and forces of all the atoms take as long as some 500 to 700 attempts in 32 000 atoms, and
35 to 90 in 4000.

A model with message layers, such as the size XL, is refused: through them a swap
reaches atoms twice as far away. So is a [magnetic model](potentials/mirap.md#magnetic-models). The [composition experts](potentials/mirap.md#the-model-of-a-system)
of a model are mixed for the whole box, whose composition the swaps keep.

## On the GPU

A potential on the GPU, such as `EAM.zhou(["Cu", "Au"], device="cuda")` or
`NEP("nep.txt", device="cuda")`, makes the swaps there, of `swap_monte_carlo` and of
`SwapAtoms` alike. They are always computed in double precision, also with a potential in
mixed precision, whose dynamics stay in mixed: with one `seed` the swaps are those of the
processor, but for the rounding of the energy changes, and a run on the GPU repeats itself
to the last bit in a box more than twice the cutoff of the potential wide.

With EAM it pays from some ten thousand atoms. An NVIDIA V100 attempts 0.12 million swaps a
second in 6912 atoms, as many as a Xeon Gold 6248 with up to 20 threads; in 55 296 atoms 0.8
million, four times as many, and in 442 368 atoms 3.7 million, six times. In molecular
dynamics each round of swaps costs, besides the swaps, about as much as four to seven
steps there: make many swaps at a time rather than a few very often.

With NEP it pays from some thousand atoms. For the CrCoNi above a V100 attempts 21 000
swaps a second in 6912 atoms, four times as many as the Xeon Gold 6230 with up to 20
threads; in 55 296 atoms 120 000, seven times, and in 442 368 atoms 290 000, sixteen times.
A round costs, besides its swaps, as much as 7 to 10 steps, or N/40 to N/13 attempts among N
atoms: the `swaps` of about N/5 above are right here too. One million atoms take 3.9 GB of
the GPU's memory in `swap_monte_carlo`, and in mixed molecular dynamics 9.4 GB with the
swaps, 6.6 GB without.

With MIRAP it pays from some thousand atoms too. For a random CrCoNi, the V100 against the
Xeon Gold 6248 with 20 threads, in swaps attempted a second:

| Atoms | S, GPU | S, processor | M, GPU | M, processor | L, GPU | L, processor |
|---|---|---|---|---|---|---|
| 6912 | 8 700 | 5 800 | 4 400 | 2 100 | 2 600 | 820 |
| 55 296 | 54 000 | 9 600 | 26 000 | 3 100 | 12 000 | 990 |
| 442 368 | 120 000 | 8 300 | 41 000 | 2 300 | 17 000 | 570 |

A round costs, besides its swaps, as much as 4 to 7 steps. One million atoms take 2.5 GB of
the GPU's memory with S, 4.6 GB with M and 6.1 GB with L in `swap_monte_carlo`; mixed
molecular dynamics takes 8.9 GB with S, and the swaps add 2.0 GB to it. The first swaps of a potential
read the model again, which takes 0.6 s with S and 2.4 s with L.

## Parameters

Of `swap_monte_carlo`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the atoms, with an `element` column |
| `calculator` | `EAM`, `NEP` or `MIRAP` | | | the potential; with `device="cuda"` it makes the swaps [on the GPU](#on-the-gpu) |
| `temperature` | float64 | | K | the temperature, positive |
| `swaps` | int64 | | | number of swaps drawn, rounded up to whole batches |
| `pairs` | sequence of (str, str) | `None` | | the pairs of elements that trade places, such as `[("Cu", "Au")]`, each drawn as often as any other whatever its number of atoms; by default every two elements of the atoms that may move |
| `mask` | (N,) bool | `None` | | the atoms that may move; by default all |
| `max_distance` | float64 | `None` | Å | only atoms closer than this trade places: [swaps of neighbors](#swaps-of-neighbors) |
| `record_every` | int64 | `None` | | records the energy every this many swaps drawn, rounded up to whole batches; by default as many as there are atoms that may move |
| `seed` | int64 | 0 | | seed of the draws: the same seed, the same swaps, for any number of threads |
| `log` | str, path or stream | `None` | | writes each record to this file, which it overwrites, or to this stream |
| `progress` | callable | `None` | | called as `progress(done, total)` with the swaps drawn |
| `cancel` | `CancelToken` | `None` | | stops the run, which raises `Cancelled` |

## Results

A `SwapMonteCarloResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `system` | `System` | the atoms after the last swap, with their `energy` in `info` |
| `records` | `polars.DataFrame` | the start, then a row every `record_every` swaps drawn: `drawn`, `attempted` and `accepted` (int64, the swaps so far) and `energy` (float64, eV); with `max_distance` also `sweeps` (float64) |
| `drawn` | int64 | number of swaps drawn |
| `attempted` | int64 | number of swaps whose energy change was computed |
| `accepted` | int64 | number of swaps accepted |
| `acceptance` | float64 | `accepted` over `attempted`, NaN if none was attempted |
| `sweeps` | float64 or `None` | with `max_distance`, how often each pair of neighbors was tried in the mean |

A row of `system` is a place: its position and its other columns stay, while `element`,
and `type`, `mass` and `velocities` where the system has them, are those of the atom now
there. Forces, energies and virials per atom of the system given are dropped.

Averages over `records` belong to equilibrium only once the energy no longer drifts:
leave out the rows before.

## Errors

`InvalidParameter` for an option out of range, a potential other than EAM, NEP and
MIRAP, a MIRAP model with message layers or magnetic, an average-atom EAM, an
`Overlay` of potentials, fewer than two elements among the atoms that may move, a pair of
which an element has no atom among them, a `max_distance` beyond the cutoff of the
potential, or no two atoms closer than it;
`MissingProperty` if the system has no elements; `CalculationFailed` if the energy is
not finite; `Cancelled` if cancelled. `SwapAtoms` raises `InvalidParameter` for an
option out of range, and `run` and `iterate` for what it does not go with.

## The method

**One swap.** A pair of elements is drawn, then an atom of each. The swap is accepted
with the probability $\min(1, \exp(-\Delta E / k_\mathrm{B} T))$ and else undone, which
leads to the arrangements with their Boltzmann probabilities at constant composition.
[Kawasaki (1966)](../reference/references.md#kawasaki1966) exchanged the spins of a
lattice at constant magnetization for its dynamics; here the two atoms may be at any
distance and only the equilibrium counts.
Only the atoms within the cutoff of the two change their energy, so an attempt costs the
same in a system of any size.

**Many swaps at once.** Each swap of a batch claims its two atoms and all their
neighbors within the cutoff. A swap that claims an atom claimed by one before it in the
batch is dropped. The energy changes of the others add exactly, so each is accepted or
rejected on its own, on any thread. The number drawn at once depends on the number of
atoms and of their neighbors only, and the swaps dropped are the same after a batch as
before it: every batch keeps detailed balance, and the distribution is that of swaps
made one by one.

**With NEP.** The energy of an atom depends on its element and on those of its neighbors, so
a swap changes the energies of the same atoms as with EAM: the two and their neighbors
within the largest cutoff of the model. The sums over the neighbors that make the
descriptors of each atom, and the inputs of its neurons, are kept: around a swap only the
pairs with its two atoms are computed again, not all those of their neighbors.

**With MIRAP.** The same holds for a model without message layers. Kept of each atom are its
moments and their normalizers, the inputs of its first layer of neurons and its energy.
The two atoms of a swap are computed anew, and of those around them the change by their
pairs with the two. An atom that sees both beyond the angular cutoff keeps its angular
moments, and few of its descriptors change: its neurons are corrected for these alone.
The net takes most of the time, so the threads share the atoms of each swap.

**Swaps of neighbors.** The pairs of places closer than `max_distance` are listed once and
one of them is drawn, all alike. Every draw claims its atoms and their neighbors, also one
with nothing to swap: which swaps are dropped then depends on the draws and the places
only, not on the elements, and the balance holds.

**What is held fixed.** The atoms do not relax around their new neighbors. Elements of
very different size then trade places less often than they would with room to relax, and
order and segregation differ. `SwapAtoms` in molecular dynamics lets them relax;
[`minimize`](minimize.md) relaxes them at the end of a run.

!!! quote "Please cite"
    [Metropolis et al. (1953)](../reference/references.md#metropolis1953), and
    [Sadigh et al. (2012)](../reference/references.md#sadigh2012) for swaps in molecular
    dynamics.
