# Kinetic Monte Carlo

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md) with a potential there · any calculator</p>

Molecular dynamics reaches nanoseconds. Thermally activated events, such as the jumps of a
vacancy, are often too rare for that, because the atoms vibrate many times between two of
them. Kinetic Monte Carlo skips the waiting. It moves from state to state, one event at a
time, and advances the time by how long the system stays in each state. With barriers of
half an electronvolt at room temperature, one step covers some ten microseconds.

MDAPY does this in two functions:

- `find_events` finds the events that lead out of a state, without being told what they are.
  It pushes the atoms near a randomly chosen center and starts a [dimer](dimer.md) search
  from there. Minimizations from both sides of the saddle point then show whether it
  connects the state with a new one, the product.
- `kinetic_monte_carlo` makes a whole walk. In each state it finds the events, draws one of
  them according to its rate, and goes on from its product.

This is the adaptive kinetic Monte Carlo of [Henkelman and Jónsson
(2001)](../reference/references.md#henkelman2001).

The example looks for the events of a vacancy in copper at 600 K. The searches start around
the twelve atoms that miss a neighbor:

```python
import numpy as np
from mdapy.analysis import CoordinationNumber
from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import find_events, kinetic_monte_carlo
from mdapy.visualization import plot

copper = EAM.zhou(["Cu"])
a = 3.615
crystal = build_crystal("fcc", a, elements="Cu", repeat=(3, 3, 3))
system = add_vacancies(crystal, atoms=[0])


def around_the_vacancy(state):
    # the twelve atoms with a neighbor missing
    return CoordinationNumber(cutoff=3.0).compute(state).coordination < 12


catalog = find_events(system, copper, temperature=600.0, centers=around_the_vacancy)
catalog.events
# 13 rows: twelve hops of 0.5502 eV to 0.5509 eV, each the same backward, at
# 2.4e-4 per ps, and one of 4.86 eV, beyond the window
catalog.searches, catalog.confidence  # (61, 0.990)
catalog.outcomes
# {'new event': 13, 'known event': 44, 'not converged': 0,
#  'barrier out of range': 0, 'not connected': 4}
```

Each of the twelve neighbors can jump into the empty site, over the barrier that the [nudged
elastic band](neb.md) finds too. The twelve barriers differ by less than 1 meV, which is how
closely the saddle points converge with `max_force` at 0.01 eV/Å. The searches found each
jump several times. They stopped at a confidence of 0.99, after 56 searches had led to one
of the twelve. The event of 4.86 eV is outside the window, so it does not count.

The second part lets the vacancy walk through the crystal for 8 events. `centers` is a
function here, so that the searches follow the vacancy from state to state:

```python
walk = kinetic_monte_carlo(
    system, copper, temperature=600.0, steps=8, centers=around_the_vacancy
)
len(walk.catalogs)  # 6 states, those visited again searched once
walk.times[-1]  # 2858 ps

# the path of the vacancy: at each step, back along the hop of the atom that moved,
# the vector of the lattice nearest it
track = [np.zeros(3)]
for before, after in zip(walk.states[:-1], walk.states[1:]):
    d = system.box.minimum_image(
        walk.catalogs[after].system["positions"]
        - walk.catalogs[before].system["positions"]
    )
    hop = d[np.argmax(np.linalg.norm(d, axis=1))]
    track.append(track[-1] - np.round(hop / (a / 2)) * (a / 2))
squared = (np.array(track) ** 2).sum(axis=1)

# the diffusion of a vacancy of twelve jumps of a / sqrt 2: D = k a^2
rate = catalog.events.filter(catalog.events["relevant"])["rate"].mean()
with plot.style():
    fig, ax = plot.figure("single", 70)
    ax.step(walk.times / 1000.0, squared, where="post", label="walk")
    ax.plot(walk.times / 1000.0, 6.0 * rate * a**2 * walk.times, label="6 D t")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Squared displacement (Å²)")
    ax.legend()
    plot.save(fig, "images/kinetic-monte-carlo", formats=("png",))
```

![The squared displacement of a vacancy in copper](images/kinetic-monte-carlo.png)

*Squared displacement of the vacancy during one walk of 8 events at 600 K. The straight line
follows from its diffusion coefficient, computed from the rate of a jump. Every jump has the
length a / √2.*

The walk takes 2.9 ns, close to the average time of eight jumps at these rates. The vacancy
went back several times, so this walk stays below the line. Only the mean of many walks
follows it.

## Parameters

`mdapy.simulation.find_events(system, calculator, *, temperature, confidence=0.99, centers=None, radius=4.0, magnitude=0.1, window=20.0, max_barrier=20.0, max_searches=1000, prefactor=10.0, distance=0.1, barrier_difference=0.01, max_force=0.01, max_steps=1000, max_step=0.2, seed=0, log=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the state, with a `mass` or an `element` column. It is first relaxed to a minimum of the energy. To keep atoms still along some directions, add a `movable` column, (N, 3) bool, that is False there |
| `calculator` | `Calculator` | | | computes the energy and the forces |
| `temperature` | float64 | | K | the temperature for the rates and the `window` |
| `confidence` | float64 | 0.99 | | the searches stop when the relevant events reach this confidence, see [The method](#the-method) |
| `centers` | (N,) bool or callable | `None` | | the atoms around which searches may start, as a mask or as a function that returns the mask for a relaxed state. `None` means every atom that is free to move |
| `radius` | float64 | 4.0 | Å | all atoms within this distance of the center are pushed |
| `magnitude` | float64 | 0.1 | Å | the standard deviation of the random push, for each coordinate of an atom |
| `window` | float64 | 20.0 | kT | an event is relevant if its barrier is at most this far above the lowest one. Other events do not count in the confidence, and the walk never takes them |
| `max_barrier` | float64 | 20.0 | eV | saddle points higher than this above the state are dropped |
| `max_searches` | int32 | 1000 | | the largest number of searches in one state |
| `prefactor` | float64 | 10.0 | THz | the attempt frequency, the same for every event |
| `distance` | float64 | 0.1 | Å | two configurations are the same when no atom is farther than this from its place in the other |
| `barrier_difference` | float64 | 0.01 | eV | two saddle points belong to the same event when their energies differ by less than this and their configurations are the same |
| `max_force` | float64 | 0.01 | eV/Å | the convergence of the dimer. The state and the products are relaxed to a tenth of it |
| `max_steps` | int32 | 1000 | | the largest number of steps of each search and each minimization |
| `max_step` | float64 | 0.2 | Å | the largest distance that an atom moves along x, y or z in one step of the dimer |
| `seed` | int32 | 0 | | seed of all random numbers. The same seed finds the same events and makes the same walk |
| `log` | str, path or stream | `None` | | a file, which is overwritten, or a stream to write a log to, with a row for each search or each step of the walk. See [The log](#the-log) |

`mdapy.simulation.kinetic_monte_carlo(system, calculator, *, temperature, steps, ...)` has
the same parameters, and `steps` (int32), the number of events in the walk. It searches
every new state in the same way as `find_events`. When the walk returns to a state, it uses
the events found on the first visit.

### The log

A row of `find_events` describes one search:

- `search` is its number;
- `event` is the row of its event among those found so far, or −1 if it found none;
- `barrier` is in eV;
- `events` and `hits` are the number of relevant events and the number of searches that
  found them;
- `confidence`, `computations` and `wall` (s) follow.

The last lines count the searches of each outcome. A row of `kinetic_monte_carlo` describes
one step, with `step`, `time` (ps), `energy` (eV), `barrier` (eV), `state`, `states` (the
number of known states), `computations` and `wall` (s).

## Results

`find_events` returns an `EventCatalog`:

| Attribute | Type | Meaning |
|---|---|---|
| `system` | `System` | the relaxed state from which the searches started, with its `energy` in `info` |
| `energy` | float64 | the energy of this state in eV |
| `temperature` | float64 | the temperature for the rates and the window in K |
| `events` | `polars.DataFrame` | one row for each event, the lowest barrier first: `barrier` and `reverse_barrier` (float64, eV, from the state and from the product up to the saddle point), `rate` (float64, 1/ps), `count` (int32, the number of searches that found it) and `relevant` (bool, whether it is within the window) |
| `saddles` | tuple of `System` | the saddle point of each event, in the order of `events`, with its `energy` in `info` |
| `products` | tuple of `System` | the relaxed state to which each event leads, in the order of `events`, with its `energy` in `info` |
| `confidence` | float64 | the confidence that was reached |
| `searches` | int32 | number of searches |
| `outcomes` | dict | the number of searches with each outcome: `"new event"`, `"known event"`, `"not converged"` (the dimer found no saddle point), `"barrier out of range"` (below 0 or above `max_barrier`) and `"not connected"` (the saddle point does not lead back to the state on exactly one side, or a minimization did not converge) |
| `computations` | int64 | how many times the energy and the forces were computed |

`kinetic_monte_carlo` returns a `KineticMonteCarloResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `system` | `System` | the last state |
| `times` | (steps + 1,) float64 | the time at which each state was reached, in ps |
| `energies` | (steps + 1,) float64 | the energy of each state in eV |
| `barriers` | (steps,) float64 | the barrier crossed in each step in eV |
| `events` | (steps,) int32 | the event of each step, as a row of `events` in the catalog of the state it left |
| `states` | (steps + 1,) int32 | the state after each step, as an index in `catalogs`. A state that is visited again keeps its index |
| `catalogs` | tuple of `EventCatalog` | the events of each distinct state, in the order of the first visits. `catalogs[i].system` is state i |
| `computations` | int64 | how many times the energy and the forces were computed |

## Errors

Both functions raise `InvalidParameter` when a parameter is out of range, `centers` is not
an (N,) bool mask or contains no atom that is free to move, or the calculator does not
compute energies and forces. They raise `MissingProperty` when the system has neither masses
nor elements.

They raise `CalculationFailed` when

- the first state does not relax within `max_steps`;
- an energy or a force is not finite;
- the searches of a state find no event (`kinetic_monte_carlo` only).

## The method

**Searches.** Each search picks one of the centers at random and pushes every atom within
`radius` by a random Gaussian displacement of the size `magnitude`. The [dimer](dimer.md)
starts along this push and climbs to a saddle point. From there, MDAPY moves 0.2 Å to either
side along the unstable direction and minimizes the energy. One of the two minima must be
the state you started from. The other one, the product, must be different. Otherwise the
search counts as "not connected". If the saddle point agrees with a known one within
`distance` and `barrier_difference`, it is the same event, and its `count` increases.

**The window.** Only events within `window` kT of the lowest barrier are relevant. An event
20 kT higher would be drawn once in 500 million steps.

**The confidence** tells how complete the list of events is. Let $N_f$ be the number of
relevant events found, and $N_s$ the number of searches that found one of them. The
confidence is the largest root $C$ of $C = 1 - \exp(-C N_s / N_f)$, as in EON ([Chill et al.
2014](../reference/references.md#chill2014)). The searches therefore stop when
$N_s \ge N_f\,(-\ln(1 - c)) / c$, which is 4.65 $N_f$ for a `confidence` of $c = 0.99$.

!!! warning "An event may still be missing"
    The confidence is the expected share of the relevant events that were found, where each
    event counts by how often a search finds it. It is not the probability that all events
    were found. An event that searches rarely find may still be missing.

**The walk.** In each state, one relevant event is drawn with a probability proportional to
its rate $k_i = \nu \exp(-\Delta E_i / k_\mathrm{B} T)$. The `prefactor` $\nu$ is the same
for all events. The system stays in the state for the time $-\ln u / \sum_i k_i$, where $u$
is a random number in (0, 1] ([Bortz et al. 1975](../reference/references.md#bortz1975)). To
compute the prefactor of one event from its vibrations, use
[`vineyard_rate`](transition-rates.md).

**Limits.** States are compared atom by atom. If two atoms of the same element exchange
their places, MDAPY treats the result as a new state and searches it again. Events with a
low barrier can also slow a walk down. When an atom jumps back and forth between two sites,
most steps are spent on these jumps, because MDAPY does not group such states.

!!! quote "Please cite"
    [Henkelman and Jónsson (2001)](../reference/references.md#henkelman2001),
    [Henkelman and Jónsson (1999)](../reference/references.md#henkelman1999) for the
    dimer, and [Chill et al. (2014)](../reference/references.md#chill2014) for the
    confidence.
