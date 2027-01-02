# Monte Carlo swaps of atoms

<p class="runs-on" markdown>**Runs on** the processor and the [GPU](gpu.md), with an [EAM](potentials/eam.md), a [NEP](potentials/nep.md) or a [MIRAP](potentials/mirap.md) potential</p>

Which elements sit next to each other in an alloy depends on the temperature. In a crystal
the atoms reach that arrangement by diffusion, over times far beyond molecular dynamics.
`swap_monte_carlo` finds it with Monte Carlo swaps instead: two atoms of different elements
exchange their places, and the change of the energy decides whether the swap is accepted or
rejected, by the rule of [Metropolis et al.
(1953)](../reference/references.md#metropolis1953).

The composition stays constant, and so do the positions: only the elements on them change.
The arrangements have a meaning only in equilibrium. The way to them is not a path in time.

The example starts from a random alloy of three copper atoms to one of gold and brings it to
equilibrium at 700 K:

```python
import numpy as np
from mdapy.analysis import WarrenCowley
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM
from mdapy.simulation.monte_carlo import swap_monte_carlo
from mdapy.visualization import plot

potential = EAM.zhou(["Cu", "Au"])
ordered = build_crystal("l1_2", 3.75, elements=["Cu", "Au"], repeat=(8, 8, 8))
random = random_alloy(ordered, {"Cu": 0.75, "Au": 0.25}, seed=1)

result = swap_monte_carlo(random, potential, temperature=700.0, swaps=200_000, seed=1)
result.system  # the atoms at the end
result.acceptance  # 0.18
result.records["energy"]  # falls from -7567.6 eV to about -7607 eV, then fluctuates
```

Is the alloy ordered? The Warren–Cowley parameter of the second shell tells. It is 1 in the
ordered crystal, where all second neighbors of a gold atom are gold, and 0 in a random
alloy. To see at which temperature the order is lost, heat the ordered crystal step by step
and cool the random alloy in the same way:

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

*Warren–Cowley parameter of the second shell in 2048 atoms of Cu<sub>3</sub>Au on a rigid
lattice, heated and cooled with 200 000 swaps at each temperature.*

Above 500 K both curves agree, so the alloy is in equilibrium there. Below 500 K they
differ. On cooling, ordered domains form on different sublattices and few swaps are still
accepted, so the run is too short. Starting from both sides is the simplest way to check
that a run is long enough.

The transition temperature found here belongs to this potential on a lattice that neither
expands nor vibrates. It is not a prediction for the alloy.

!!! warning "Swaps drawn and swaps attempted"
    `swaps` is the number of swaps **drawn**. In a large system MDAPY draws many swaps at
    once, as a batch, and drops those that overlap an earlier one of the batch without
    computing their energy. About half of them are left: 0.62 in 6912 atoms and 0.53 in
    131 072 atoms of this alloy. In small systems, as here, all of them are left.
    `attempted` is the number of swaps whose energy change was computed. Compare this
    number with the attempts of other programs.

## Swaps of neighbors

With `max_distance` only atoms closer than this distance trade places. The equilibrium is
the same, but the way to it is different. Atoms no longer jump across the box, so the
composition is conserved locally and changes by diffusion, for example when layers mix or
precipitates grow.

The next example follows a layer of gold in copper, on fixed positions at 1500 K:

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

*Fraction of gold along z, at the start and after three runs. When neighbors swap, the gold
spreads from its layer. When atoms at any distance swap, it is everywhere at once.*

- **Choosing `max_distance`.** Put it between the first and the second shell of neighbors.
  Their distances depend on the crystal, so there is no default. It must not exceed the
  cutoff of the potential.
- **What is drawn.** Every pair of places closer than `max_distance` is drawn equally often,
  whatever atoms are on it. A pair of elements is therefore tried as often as it occurs
  among neighbors, and not as often as every other pair of elements. A pair with nothing to
  swap is drawn but not `attempted`: two atoms of one element, or two elements that are not
  in `pairs`. In a dilute alloy this is nearly every draw, 98 of 100 with 1 % of an element.
  If you only need the equilibrium, swap atoms at any distance instead.
- **Comparing runs.** Compare them by `sweeps`, not by the number of swaps drawn. `sweeps`
  counts the draws that were not dropped, including those with nothing to swap, and divides
  them by the number of pairs. A sweep does not correspond to a time in seconds: real alloys
  mostly diffuse by vacancies, over barriers that the swaps do not know. The [kinetic Monte Carlo
  of a vacancy](vacancy-monte-carlo.md) follows an alloy in time.
- **Comparing with LAMMPS.** `fix neighbor/swap` of LAMMPS draws an atom and then one of its
  neighbors, with weights. This is a different choice of the pairs, so its averages differ.

## Swaps in molecular dynamics

`SwapAtoms` is a [control](controls.md) that makes the same swaps during [molecular
dynamics](running.md), once every so many steps. Between the swaps the atoms relax around
their new neighbors and vibrate, and with a barostat the box expands. The elements and the
positions therefore reach equilibrium together. [Sadigh et al.
(2012)](../reference/references.md#sadigh2012) combine Monte Carlo and molecular dynamics in
this way.

Here the same alloy runs at 600 K and zero pressure, once from the random and once from the
ordered arrangement:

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

Without the swaps, 4 ps of dynamics leave both arrangements as they were. From the
configurations of such a run you can also compute the [difference of the chemical
potentials](../properties/chemical-potential.md) of two elements, and from it the free
energy of the alloy.

`SwapAtoms(*, every, swaps, temperature=None, pairs=None, mask=None, max_distance=None, seed=None, name=None)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `every` | int32 | | | steps between the rounds of swaps, which are made at the end of a step |
| `swaps` | int64 | | | number of swaps drawn in each round, rounded up to whole batches |
| `temperature` | float64 or (float64, float64) | `None` | K | temperature of the swaps, or its values at the start and the end of the run. By default it is the temperature of the thermostat of `"nvt"` or `"npt"`, also during a ramp; `"nve"` and `"nph"` need a value |
| `pairs` | sequence of (str, str) | `None` | | the pairs of elements that trade places, as below |
| `mask` | (N,) bool | `None` | | the places whose atoms may trade; by default all |
| `max_distance` | float64 | `None` | Å | only atoms closer than this, at the positions they have when the swaps are made, trade places: [swaps of neighbors](#swaps-of-neighbors) |
| `seed` | int32 | `None` | | seed of the draws, positive; `None` for an unpredictable one. Several runs with the same seed continue [one sequence](ensembles.md#seeds-over-several-runs) |
| `name` | str | `None` | | with a name, `thermo` records `<name>_attempted` and `<name>_accepted` (int64), the swaps attempted and accepted since the run began, and `<name>_energy` (float64, eV), the potential energy they added; with `max_distance` also `<name>_sweeps` (float64) |

- **Cost of a round.** The two atoms take their masses and velocities along, so the kinetic
  energy and the momentum do not change. The forces are then computed again, which makes one
  more computation in a step with swaps.
- **Rows are places, not atoms.** The `element`, `type` and `mass` in a row of the system
  change between frames. An analysis over time that follows atoms by their rows, such as the
  diffusion or the velocity correlation of each element, needs frames of a run without
  swaps.
- **Temperature of the swaps.** If it differs from the temperature of the thermostat, the
  system does not reach equilibrium.
- **Without a thermostat.** With `"nve"` or `"nph"` the swaps exchange heat with the atoms.
  They act as a thermostat, and the energy is no longer constant. The atoms then settle
  slightly below the temperature of the swaps, by an error that falls with the square of the
  time step. In a test of 32 atoms with masses of 64 and 16 at 900 K the error was 16 K at 3
  fs, 8 K at 2 fs and 2 K at 1 fs; at 0.5 fs none was seen within the statistical error of
  0.3 K. Use a thermostat, or at most half of the usual time step. Light atoms and stiff
  bonds vibrate faster and need a smaller one.
- **What it does not run with.** `SwapAtoms` needs MDAPY's dynamics in one process. It does
  not run with `beads`, magnetic moments, `"nphug"`, `"msst"`, a `Switch`, an
  `ElectronicStopping`, a `TwoTemperature` or the heat field of
  [`thermal_conductivity`](../properties/thermal-conductivity.md). With a
  [`Deposit`](deposition.md) it needs `max_distance`. Atoms that are held, moved or not free
  along some direction must be outside `mask`. In LAMMPS you can define its own
  `fix atom/swap` with `md.command`.

## With a NEP potential

To use a [`NEP`](potentials/nep.md), pass it in place of the EAM potential:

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

A swap costs far more with a NEP than with EAM. In 55 296 atoms of CrCoNi (cutoffs 6 and 4
Å, 80 neurons) a Xeon Gold 6230 attempts 1100 swaps a second on one thread and 17 000 on 20.
With an EAM potential of nickel and cobalt it attempts 120 000 and 370 000. The energy and
forces of all these atoms take as long as about 2500 to 3000 attempts. Computing the whole
energy for each swap would therefore be thousands of times slower.

In molecular dynamics a round of swaps has a fixed cost besides the swaps themselves: MDAPY
prepares the values that it keeps for each atom, and computes the forces once more. Among N
atoms this takes as long as N/14 to N/8 attempts on one thread and N/12 on 20, from 55 296
to 442 368 atoms. Attempt at least about N/10 swaps in a round, which means `swaps` of about
N/5, and make the rounds less often instead.

## With a MIRAP potential

A [`MIRAP`](potentials/mirap.md) model without message layers is passed in the same way.
Among the sizes of mirap these are S, M and L:

<!-- skip-test -->
```python
from mdapy.calculators import MIRAP

potential = MIRAP("mirap-m-matpes-r2scan.txt.xz")
result = swap_monte_carlo(alloy, potential, temperature=700.0, swaps=20_000)
```

In 32 000 atoms of CrCoNi a Xeon Gold 6248 attempts 630 swaps a second with the size S, 180
with M and 60 with L on one thread. On all its 40 cores, the best number for this system, it
attempts 11 000, 3900 and 1500. In 4000 atoms few swaps are far enough apart to be tried at
once. There it attempts 4800, 1700 and 690 on 20 threads, and more threads help only L, by a
quarter. The energy and forces of all the atoms take as long as about 500 to 700 attempts in
32 000 atoms, and 35 to 90 in 4000.

A model with message layers, such as the size XL, is refused, because through these layers a
swap reaches atoms twice as far away. A [magnetic
model](potentials/mirap.md#magnetic-models) is refused too. If a model has [composition
experts](potentials/mirap.md#the-model-of-a-system), they are mixed for the whole box, whose
composition the swaps do not change.

## On the GPU

When the potential is on the GPU, for example `EAM.zhou(["Cu", "Au"], device="cuda")` or
`NEP("nep.txt", device="cuda")`, both `swap_monte_carlo` and `SwapAtoms` make the swaps
there. With EAM and NEP they always compute them in double precision, and with a potential in
mixed precision only the dynamics runs in mixed precision. With MIRAP they take the precision of
the potential, which is mixed on the GPU unless you pass `precision="double"`.

In mixed precision the readout and the fitting net of a MIRAP run in single precision, and the
sums that a swap changes are kept in double precision. In 1024 atoms of VTa the energy change of
a swap differs by about 1e-5 eV from that in double precision. The error does not grow with the
number of swaps: after 50 accepted swaps for each atom, the energy of all the atoms is still
right to 2e-5 eV.

With the same `seed` the GPU makes the same swaps as the processor, except where the
rounding of an energy change matters. A run on the GPU repeats itself to the last bit if the
box is wider than twice the cutoff of the potential.

**EAM.** The GPU pays off from some ten thousand atoms. An NVIDIA V100 attempts 0.12 million
swaps a second in 6912 atoms, as many as a Xeon Gold 6248 with up to 20 threads. In 55 296
atoms it attempts 0.8 million, four times as many as the Xeon, and in 442 368 atoms 3.7
million, six times as many. In molecular dynamics a round of swaps costs, besides the swaps,
about as much as four to seven steps. Make many swaps at a time rather than a few very
often.

**NEP.** The GPU pays off from some thousand atoms. For the CrCoNi above, a V100 attempts 21
000 swaps a second in 6912 atoms, four times as many as the Xeon Gold 6230 with up to 20
threads. In 55 296 atoms it attempts 120 000, seven times as many, and in 442 368 atoms 290
000, sixteen times as many. A round costs, besides its swaps, as much as 7 to 10 steps, or
N/40 to N/13 attempts among N atoms, so `swaps` of about N/5 is a good choice here too. For
one million atoms `swap_monte_carlo` needs 3.9 GB of the GPU's memory. Molecular dynamics in
mixed precision needs 9.4 GB with the swaps and 6.6 GB without.

**MIRAP.** The GPU pays off from some thousand atoms too. The table compares the V100 with
the Xeon Gold 6248 on 20 threads, in swaps attempted per second in a random CrCoNi:

| Atoms | Size | GPU, mixed | GPU, double | Processor |
|---|---|---|---|---|
| 6912 | S | 10 000 | 9 300 | 5 800 |
| | M | 5 700 | 4 800 | 2 100 |
| | L | 3 400 | 2 800 | 820 |
| 55 296 | S | 58 000 | 55 000 | 9 600 |
| | M | 34 000 | 28 000 | 3 100 |
| | L | 20 000 | 12 000 | 990 |
| 442 368 | S | 150 000 | 115 000 | 8 300 |
| | M | 56 000 | 39 000 | 2 300 |
| | L | 27 000 | 16 000 | 570 |

Most consumer and workstation GPUs are slow in double precision, and gain more. In 8192 atoms of
VTa an RTX A2000 attempts 12 500 swaps a second with S in mixed precision and 4200 in double, and
5900 against 690 with L.

A round costs, besides its swaps, as much as 4 to 7 steps. For one million atoms
`swap_monte_carlo` in double precision needs 2.5 GB of the GPU's memory with S, 4.6 GB with M
and 6.1 GB with L.
Molecular dynamics in mixed precision needs 8.9 GB with S, and the swaps add 2.0 GB. When a
potential makes its first swaps, MDAPY reads the model again, which takes 0.6 s with S and
2.4 s with L.

## Parameters

`swap_monte_carlo(system, calculator, *, temperature, swaps, pairs=None, mask=None, max_distance=None, record_every=None, seed=0, log=None, progress=None, cancel=None)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the atoms, with an `element` column |
| `calculator` | `EAM`, `NEP` or `MIRAP` | | | the potential; with `device="cuda"` the swaps are made [on the GPU](#on-the-gpu) |
| `temperature` | float64 | | K | the temperature, positive |
| `swaps` | int64 | | | number of swaps drawn, rounded up to whole batches |
| `pairs` | sequence of (str, str) | `None` | | the pairs of elements that trade places, such as `[("Cu", "Au")]`. Each pair is drawn equally often, whatever its number of atoms. By default these are all pairs of the elements among the atoms that may move |
| `mask` | (N,) bool | `None` | | the atoms that may move; by default all |
| `max_distance` | float64 | `None` | Å | only atoms closer than this trade places: [swaps of neighbors](#swaps-of-neighbors) |
| `record_every` | int64 | `None` | | number of swaps drawn between two records of the energy, rounded up to whole batches; by default the number of atoms that may move |
| `seed` | int64 | 0 | | seed of the draws, not negative. The same seed makes the same swaps with any number of threads |
| `log` | str, path or stream | `None` | | file or stream to which each record is written; a file is overwritten |
| `progress` | callable | `None` | | called as `progress(done, total)` with the swaps drawn |
| `cancel` | `CancelToken` | `None` | | stops the run, which then raises `Cancelled` |

## Results

`swap_monte_carlo` returns a `SwapMonteCarloResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `system` | `System` | the atoms after the last swap, with their `energy` in `info` |
| `records` | `polars.DataFrame` | a row for the start, then one every `record_every` swaps drawn: `drawn`, `attempted` and `accepted` (int64, the swaps so far) and `energy` (float64, eV); with `max_distance` also `sweeps` (float64) |
| `drawn` | int64 | number of swaps drawn |
| `attempted` | int64 | number of swaps whose energy change was computed |
| `accepted` | int64 | number of swaps accepted |
| `acceptance` | float64 | `accepted` over `attempted`, NaN if none was attempted |
| `sweeps` | float64 or `None` | with `max_distance`, how often each pair of neighbors was tried on average |

A row of `system` is a place. Its position and its other columns stay as they were, while
`element`, and `type`, `mass` and `velocities` if the system has them, belong to the atom
that is there now. Forces, energies and virials per atom of the original system are dropped.

Averages over `records` describe the equilibrium only when the energy no longer drifts.
Leave out the rows before that.

## Errors

`swap_monte_carlo` raises `InvalidParameter` when

- an option is out of range;
- the potential is not an EAM, a NEP or a MIRAP, for example an `Overlay`;
- the EAM is an average-atom potential, or the MIRAP model has message layers or is
  magnetic;
- there are fewer than two elements among the atoms that may move, or no atom of an element
  that `pairs` names;
- `max_distance` is larger than the cutoff of the potential, or no two atoms that may move
  are closer than it.

It raises `MissingProperty` if the system has no elements, `CalculationFailed` if the energy
is not finite, and `Cancelled` if you cancel it.

`SwapAtoms` raises `InvalidParameter` for an option out of range. `run` and `iterate` raise
it for the potentials above and for [what `SwapAtoms` does not run
with](#swaps-in-molecular-dynamics).

## The method

**One swap.** MDAPY draws a pair of elements, then an atom of each. It accepts the swap with
the probability $\min(1, \exp(-\Delta E / k_\mathrm{B} T))$ and otherwise undoes it. In the
long run each arrangement then appears with its Boltzmann probability at constant
composition. [Kawasaki (1966)](../reference/references.md#kawasaki1966) exchanged the spins
of a lattice at constant magnetization to study its dynamics. Here the two atoms may be at
any distance, and only the equilibrium counts. Only atoms within the cutoff of the two
change their energy, so an attempt costs the same in a system of any size.

**Many swaps at once.** Each swap of a batch claims its two atoms and all their neighbors
within the cutoff. A swap that claims an atom already claimed by an earlier one is dropped.
The energy changes of the remaining swaps add up exactly, so each can be accepted or
rejected on its own, on any thread. The number of swaps drawn at once depends only on the
number of atoms and of their neighbors. The same swaps would be dropped after a batch as
before it. Every batch therefore keeps detailed balance, and the distribution is the same as
with swaps made one by one.

**With a NEP.** The energy of an atom depends on its own element and on those of its
neighbors. A swap therefore changes the energies of the same atoms as with EAM: the two
atoms and their neighbors within the largest cutoff of the model. MDAPY keeps, for each
atom, the sums over the neighbors that make its descriptors, and the inputs of its neurons.
Around a swap it computes only the pairs that contain one of the two atoms, not all the
pairs of their neighbors.

**With a MIRAP.** The same holds for a model without message layers. For each atom MDAPY
keeps the moments and their normalizers, the inputs of the first layer of neurons, and the
energy. It computes the two atoms of a swap anew. For the atoms around them it computes the
change due to their pairs with the two. An atom that sees both beyond the angular cutoff
keeps its angular moments, and few of its descriptors change, so its neurons are corrected
for these alone. The neural network takes most of the time, so the threads share the atoms
of each swap.

**Swaps of neighbors.** MDAPY lists the pairs of places closer than `max_distance` once and
draws from them with equal probability. Every draw claims its atoms and their neighbors,
even if it has nothing to swap. Which swaps are dropped then depends only on the draws and
the places, not on the elements, so detailed balance holds.

**What is held fixed.** In `swap_monte_carlo` the atoms do not relax around their new
neighbors. Elements of very different size then trade places less often than they would with
room to relax, and order and segregation differ. `SwapAtoms` lets the atoms relax between
the swaps, and [`minimize`](minimize.md) relaxes them at the end of a run.

!!! quote "Please cite"
    [Metropolis et al. (1953)](../reference/references.md#metropolis1953), and
    [Sadigh et al. (2012)](../reference/references.md#sadigh2012) for swaps in molecular
    dynamics.
