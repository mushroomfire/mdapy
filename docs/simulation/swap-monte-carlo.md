# Monte Carlo of swaps

<p class="runs-on" markdown>**Runs on** the processor, with an [EAM](potentials/eam.md) potential</p>

`mdapy.simulation.swap_monte_carlo(system, calculator, *, temperature, swaps,
pairs=None, mask=None, record_every=None, seed=0, log=None, progress=None,
cancel=None)` brings the arrangement of the elements of an alloy to equilibrium at a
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

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the atoms, with an `element` column |
| `calculator` | `EAM` | | | the potential, on the processor |
| `temperature` | float64 | | K | the temperature, positive |
| `swaps` | int64 | | | number of swaps drawn, rounded up to whole batches |
| `pairs` | sequence of (str, str) | `None` | | the pairs of elements that trade places, such as `[("Cu", "Au")]`, each drawn as often as any other whatever its number of atoms; by default every two elements of the atoms that may move |
| `mask` | (N,) bool | `None` | | the atoms that may move; by default all |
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
| `records` | `polars.DataFrame` | the start, then a row every `record_every` swaps drawn: `drawn`, `attempted` and `accepted` (int64, the swaps so far) and `energy` (float64, eV) |
| `drawn` | int64 | number of swaps drawn |
| `attempted` | int64 | number of swaps whose energy change was computed |
| `accepted` | int64 | number of swaps accepted |
| `acceptance` | float64 | `accepted` over `attempted` |

A row of `system` is a place: its position and its other columns stay, while `element`,
and `type`, `mass` and `velocities` where the system has them, are those of the atom now
there. Forces, energies and virials per atom of the system given are dropped.

Averages over `records` belong to equilibrium only once the energy no longer drifts:
leave out the rows before.

## Errors

`InvalidParameter` for an option out of range, a potential that is not an EAM one, is an
average-atom one or runs on the GPU, fewer than two elements among the atoms that may
move, or a pair of which an element has no atom among them; `MissingProperty` if the
system has no elements; `CalculationFailed` if the energy is not finite; `Cancelled` if
cancelled.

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

**What is held fixed.** The atoms do not relax around their new neighbors. Elements of
very different size then trade places less often than they would with room to relax, and
order and segregation differ. [`minimize`](minimize.md) relaxes the atoms at the end of
a run.

!!! quote "Please cite"
    [Metropolis et al. (1953)](../reference/references.md#metropolis1953).
