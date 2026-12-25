# Kinetic Monte Carlo

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md) with a potential there · any calculator</p>

`mdapy.simulation.find_events(system, calculator, *, temperature, confidence=0.99,
centers=None, radius=4.0, magnitude=0.1, window=20.0, max_barrier=20.0,
max_searches=1000, prefactor=10.0, distance=0.1, barrier_difference=0.01,
max_force=0.01, max_steps=1000, max_step=0.2, seed=0, log=None)` finds the thermally
activated events out of a state, such as the jumps of a vacancy, without being told
what they are: [dimer](dimer.md) searches from random pushes of the atoms near a
centre, each saddle point joined to the state and to a product by minimizations.
`mdapy.simulation.kinetic_monte_carlo(system, calculator, *, temperature, steps, ...)`
then walks from state to state, one event at a time, drawn by its rate, the time
advancing by the time the system waits in each state: adaptive kinetic Monte Carlo
([Henkelman and Jónsson 2001](../reference/references.md#henkelman2001)). Where
molecular dynamics reaches nanoseconds, each step of a walk over barriers of half an
electronvolt at room temperature lasts some ten microseconds.

The events of a vacancy in copper at 600 K, the searches centred on the twelve atoms
with a neighbor missing:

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

Each of the twelve neighbors hops into the empty site over the same barrier, which the
[nudged elastic band](neb.md) gives too; the searches found each of them a few times and
stopped once the twelve, and the 56 searches that found them, reached the confidence of
0.99. The barriers of the twelve differ by less than a meV, as far as the saddle points
converge at `max_force` of 0.01 eV/Å.

A walk of 8 events, the vacancy wandering through the crystal; the centers, a function
here, follow it from state to state:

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

*The squared displacement of the vacancy along one walk of 8 events at 600 K, each step
a hop of a / √2, and the line of its diffusion coefficient from the rate of a hop. Eight
hops in 2.9 ns are as many as the rates of the twelve make on average; this walk went back
several times and stays below the line, which the mean of many walks follows.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the state, relaxed to a minimum of the energy first; a `mass` or an `element` column; a `movable` column, (N, 3) bool, keeps each atom still along the directions where it is False |
| `calculator` | `Calculator` | | | computes energies and forces |
| `temperature` | float64 | | K | temperature of the rates and of the window |
| `confidence` | float64 | 0.99 | | the searches stop once the relevant events found reach it: see [the method](#the-method) |
| `centers` | (N,) bool or callable | `None` | | the atoms a search may centre on, or a function of the relaxed state that gives them; by default every atom free to move |
| `radius` | float64 | 4.0 | Å | atoms within this distance of the centre are pushed |
| `magnitude` | float64 | 0.1 | Å | standard deviation of the random push of each of their coordinates |
| `window` | float64 | 20.0 | kT | events with barriers more than this above the lowest are not relevant: they do not count in the confidence and the walk never takes them |
| `max_barrier` | float64 | 20.0 | eV | saddle points more than this above the state are dropped |
| `max_searches` | int32 | 1000 | | largest number of searches of a state |
| `prefactor` | float64 | 10.0 | THz | attempt frequency of every event |
| `distance` | float64 | 0.1 | Å | two configurations are the same when no atom is farther than this from its place in the other |
| `barrier_difference` | float64 | 0.01 | eV | two saddle points are of the same event when their energies differ by less than this and they are the same configuration |
| `max_force` | float64 | 0.01 | eV/Å | convergence of the dimer; the state and the products are relaxed to a tenth of it |
| `max_steps` | int32 | 1000 | | largest number of steps of each search and minimization |
| `max_step` | float64 | 0.2 | Å | largest displacement of an atom along x, y or z in one step of the dimer |
| `seed` | int32 | 0 | | seed of the random centres, pushes and draws: the same seed, the same events and walk |
| `log` | str, path or stream | `None` | | writes a row for each search, or each step of the walk, to this file, which it overwrites, or to this stream |

`kinetic_monte_carlo` takes the same parameters and `steps` (int32), the number of
events of the walk; each state new to the walk is searched as `find_events` searches it,
and a state visited again keeps the events found at the first visit.

The log of `find_events` holds, for each search, `search`, `event` (its row in the
events found so far, −1 for none), `barrier` (eV), `events` and `hits` (the relevant
events found and the searches that found them), `confidence`, `computations` and `wall`
(s), and at the end the number of searches of each outcome. That of
`kinetic_monte_carlo` holds, for each step, `step`, `time` (ps), `energy` (eV),
`barrier` (eV), `state`, `states` (the states known), `computations` and `wall` (s).

## Results

`find_events` returns an `EventCatalog`:

| Attribute | Type | Meaning |
|---|---|---|
| `system` | `System` | the state: the minimum the searches started from, with its `energy` in `info` |
| `energy` | float64 | its energy in eV |
| `temperature` | float64 | temperature of the rates and of the window, K |
| `events` | `polars.DataFrame` | one row per event, by rising barrier: `barrier` and `reverse_barrier` (float64, eV, from the state and from the product to the saddle point), `rate` (float64, 1/ps), `count` (int32, searches that found it) and `relevant` (bool, within the window) |
| `saddles` | tuple of `System` | the saddle point of each event, in the order of `events`, with its `energy` in `info` |
| `products` | tuple of `System` | the state each event leads to, a minimum, in the order of `events`, with its `energy` in `info` |
| `confidence` | float64 | the confidence reached |
| `searches` | int32 | number of searches made |
| `outcomes` | dict | number of searches of each outcome: `"new event"`, `"known event"`, `"not converged"` (the dimer found no saddle point), `"barrier out of range"` (below 0 or above `max_barrier`) and `"not connected"` (the saddle point does not lead back to the state on one side and elsewhere on the other) |
| `computations` | int64 | number of energies and forces computed |

`kinetic_monte_carlo` returns a `KineticMonteCarloResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `system` | `System` | the last state |
| `times` | (steps + 1,) float64 | time of each state from the first, ps |
| `energies` | (steps + 1,) float64 | energy of each state, eV |
| `barriers` | (steps,) float64 | barrier of the event of each step, eV |
| `events` | (steps,) int32 | row of the event of each step in the `events` of the catalog of the state it left |
| `states` | (steps + 1,) int32 | index of each state in `catalogs`; a state visited again keeps its index |
| `catalogs` | tuple of `EventCatalog` | the events of each distinct state, in the order of the first visits; `catalogs[i].system` is state i |
| `computations` | int64 | number of energies and forces computed |

## Errors

Both raise `InvalidParameter` for an option out of range, a mask of `centers` of another
shape or type, centers with no atom free to move, or a calculator that does not compute
energies and forces; `MissingProperty` if the system has neither masses nor elements;
and `CalculationFailed` if the first state does not relax within `max_steps` or an
energy or a force is not finite. `kinetic_monte_carlo` raises `CalculationFailed` also
when the searches of a state find no event.

## The method

**Searches.** Each search picks one of the centers at random and pushes every atom
within `radius` of it by a random Gaussian displacement of `magnitude`; the
[dimer](dimer.md), started along the push, climbs to a saddle point. From the saddle
point, a step of 0.2 Å along its unstable direction to either side, minimized, gives two
minima: one must be the state and the other not, else the search is "not connected".
The other is the product. A saddle point within `distance` and `barrier_difference` of
one found before is the same event again, whose `count` grows.

**The window.** Only events within `window` kT of the lowest barrier are relevant: an
event 20 kT higher is drawn once in 500 million steps.

**The confidence.** With $N_f$ relevant events found, and $N_s$ searches that found
them, the searches stop once $N_s \ge N_f\,(-\ln(1 - c)) / c$, 4.65 $N_f$ at
$c = 0.99$: the confidence of EON
([Chill et al. 2014](../reference/references.md#chill2014)), the largest root $C$ of
$C = 1 - \exp(-C N_s / N_f)$. It is the expected share of the relevant events found,
each weighted by how often a search finds it, not the probability that all were found:
an event rarely found may still be missing.

**The walk.** At each step one relevant event of the state is drawn with the
probability of its rate, $k_i = \nu \exp(-\Delta E_i / k_\mathrm{B} T)$ with the same
`prefactor` $\nu$ for all, and the time advances by $-\ln u / \sum_i k_i$ for a random
$u$ in (0, 1], the time the system waits in the state
([Bortz et al. 1975](../reference/references.md#bortz1975)). States are told apart atom
by atom: the same configuration with two atoms of the same element swapped is another
state, searched anew.

Events of low barrier back and forth between two states, such as an atom between two
sites, take most steps of a walk without moving it on: nothing here groups such states.
A prefactor of each event, from its vibrations, comes from
[`vineyard_rate`](transition-rates.md).

!!! quote "Please cite"
    [Henkelman and Jónsson (2001)](../reference/references.md#henkelman2001),
    [Henkelman and Jónsson (1999)](../reference/references.md#henkelman1999) for the
    dimer, and [Chill et al. (2014)](../reference/references.md#chill2014) for the
    confidence.
