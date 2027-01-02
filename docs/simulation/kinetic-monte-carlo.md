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
  them according to its rate, and goes on from its product. Events found in earlier states are
  used again wherever the atoms look the same, so a long walk needs few new searches.

This is the adaptive kinetic Monte Carlo of [Henkelman and Jónsson
(2001)](../reference/references.md#henkelman2001).

If the atoms of an alloy stay on a crystal lattice and move by the jumps of a vacancy, the [kinetic
Monte Carlo of a vacancy](vacancy-monte-carlo.md) makes billions of jumps, with barriers from a
fitted model.

The example looks for the events of a vacancy in copper at 600 K. The searches start around
the twelve atoms that miss a neighbor:

```python
import numpy as np
from mdapy.analysis import CoordinationNumber
from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators import EAM
from mdapy.simulation.monte_carlo import find_events, kinetic_monte_carlo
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

The second part lets the vacancy walk through the crystal for 1000 events. `centers` is a
function here, so that the searches follow the vacancy from state to state:

```python
walk = kinetic_monte_carlo(
    system, copper, temperature=600.0, steps=1000, centers=around_the_vacancy
)
len(walk.catalogs)  # 911 states
sum(c.searches for c in walk.catalogs)  # 61, all of them in the first state
walk.times[-1] / 1000.0  # 350 ns

# the hops of the vacancy: at each step, back along the hop of the atom that moved,
# the vector of the lattice nearest it
hops = []
for before, after in zip(walk.states[:-1], walk.states[1:]):
    d = system.box.minimum_image(
        walk.catalogs[after].system["positions"]
        - walk.catalogs[before].system["positions"]
    )
    hop = d[np.argmax(np.linalg.norm(d, axis=1))]
    hops.append(-np.round(hop / (a / 2)) * (a / 2))
track = np.cumsum([np.zeros(3), *hops], axis=0)

# the mean squared displacement after 1 to 30 hops, over all parts of the walk
lags = np.arange(1, 31)
squared = [((track[n:] - track[:-n]) ** 2).sum(axis=1).mean() for n in lags]
times = np.array([(walk.times[n:] - walk.times[:-n]).mean() for n in lags])

# the diffusion of a vacancy of twelve jumps of a / sqrt 2: D = k a^2
rate = catalog.events.filter(catalog.events["relevant"])["rate"].mean()
with plot.style():
    fig, ax = plot.figure("single", 70)
    ax.plot(times / 1000.0, squared, "o", label="walk")
    ax.plot(times / 1000.0, 6.0 * rate * a**2 * times, label="6 D t")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Mean squared displacement (Å²)")
    ax.legend()
    plot.save(fig, "images/kinetic-monte-carlo", formats=("png",))
```

![The mean squared displacement of a vacancy in copper](images/kinetic-monte-carlo.png)

*Mean squared displacement of the vacancy at 600 K, averaged over all parts of a walk of 1000
events. The straight line follows from the diffusion coefficient, computed from the rate of a
jump. Every jump has the length a / √2.*

The points follow the line within the statistical error of a single walk, which grows with the
time and is about 14 % for the last point.

Only the first state was searched. Every later one is the first state again, with the vacancy
at another site, so its events follow without a search. The walk of 1000 events took 22 s
on an Apple M5.

## Low barriers between a few states { #basins }

Some states are joined by barriers much lower than all others. The walk then jumps back and
forth between them, and almost every step is spent there. Such a group of states is called a
basin. With `basins=5`, MDAPY joins two states to a basin as soon as the walk has crossed between
them five times. From then on, a single step leaves the whole basin.

A magnesium atom beside a vacancy in copper is an example. It changes places with the vacancy over
0.23 eV, while the vacancy needs at least 0.52 eV to get away from it:

```python
elements = np.array(["Mg", *["Cu"] * (len(crystal) - 1)])
beside = add_vacancies(crystal.with_columns(element=elements), atoms=[3])
walk = kinetic_monte_carlo(
    beside,
    EAM.zhou(["Cu", "Mg"]),
    temperature=600.0,
    steps=100,
    centers=around_the_vacancy,
    basins=5,
)
walk.jumps.sum(), walk.jumps.max()  # 2426 events in 100 steps, up to 216 in one
walk.times[-1] / 1000.0  # 23 ns

# the longest step: the event that left the basin, in the state that it left
k = int(walk.jumps.argmax())
walk.catalogs[walk.left[k]].events[int(walk.events[k])]  # 0.57 eV

# the share of the time that the walk spent in each of its 41 states
share = walk.occupation / walk.times[-1]
```

To see what this saves, we let this alloy walk for about 30 000 events twice. Both walks covered about
300 ns:

| | Steps | Events | Time | Computations of the forces | Duration on an Apple M5 | Mean stay at the magnesium atom |
|---|---|---|---|---|---|---|
| `basins=None` | 30 000 | 30 000 | 292 ns | 1.42 million | 409 s | 807 ± 43 ps |
| `basins=5` | 1500 | 32 780 | 318 ns | 0.47 million | 151 s | 773 ± 41 ps |

The rates in the catalogs give a mean stay of 807 ps. The lower the temperature and the barrier, the
greater the gain. A lead atom changes places with the vacancy over 0.05 eV. At 250 K, 200 single events
of this walk cover 0.2 ns, and 200 steps with `basins=5` cover 3 s, which are 3.7 × 10¹² events.

Joining states takes some searches. A step out of a basin can only be drawn correctly when all the ways out are
known, so MDAPY searches each of the states again when it joins them. It does so once for all basins
that look the same. For the first state beside magnesium, this raised the number of searches from 55 to 64.
Beside lead it rose from 80 to 96 at 600 K, and from 18 to 96 at 250 K, where the single state needs
only the lowest event.

This is no approximation. MDAPY draws the last state in the basin, the event that leaves it and the
time together, from the same distribution that single jumps would lead to. When the states
are joined is decided by the past of the walk alone, so it does not change the statistics either.

With basins, a few results mean something more:

- `states` lists only the states in which the steps end. Between two of them the walk may have
  visited any state of the basin. To find the event of step `i`, look in the catalog of the state
  that it left, `walk.catalogs[walk.left[i]].events[int(walk.events[i])]`, and not in that of
  `walk.states[i]`.
- `jumps` counts the events that each step stands for.
- `occupation` is the time that the walk spent in each state, also inside the basins. The
  average of a property over time is
  `(walk.occupation * values).sum() / walk.times[-1]`, with one value for each state.
- The positions and the times after each step are exact, so you can compute a diffusion
  coefficient from them as above. Where the atoms were in the middle of a long step is not
  recorded.

Five is a good value to start with. Each pair of states costs up to that many steps before it is
joined, so a smaller number saves steps, for example when a defect carries its basin along through
the crystal. With a larger number, you see more of the single jumps. The statistics are the
same with any number.

## Parameters

`mdapy.simulation.monte_carlo.find_events(system, calculator, *, temperature, confidence=0.99, centers=None, radius=4.0, magnitude=0.1, window=20.0, max_barrier=20.0, max_searches=1000, prefactor=10.0, prefactor_radius=None, distance=0.1, barrier_difference=0.01, max_force=0.01, max_steps=1000, max_step=0.2, seed=0, parallel=1, log=None)`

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
| `prefactor` | float64 or `"vineyard"` | 10.0 | THz | the attempt frequency, the same for every event. With `"vineyard"`, MDAPY computes that of each relevant event, see [The prefactor](#the-prefactor) |
| `prefactor_radius` | float64 or `None` | `None` | Å | with `prefactor="vineyard"`, only the atoms within this distance of the atom that moves the farthest vibrate, and the others are held. `None` means every atom |
| `distance` | float64 | 0.1 | Å | two configurations are the same when no atom is farther than this from its place in the other |
| `barrier_difference` | float64 | 0.01 | eV | two saddle points belong to the same event when their energies differ by less than this and their configurations are the same |
| `max_force` | float64 | 0.01 | eV/Å | the convergence of the dimer. The state and the products are relaxed to a tenth of it |
| `max_steps` | int32 | 1000 | | the largest number of steps of each search and each minimization |
| `max_step` | float64 | 0.2 | Å | the largest distance that an atom moves along x, y or z in one step of the dimer |
| `seed` | int32 | 0 | | seed of all random numbers. The same seed finds the same events and makes the same walk |
| `parallel` | int32 | 1 | | how many searches run side by side, see [Several searches at once](#several-searches-at-once). The result does not depend on it |
| `log` | str, path or stream | `None` | | a file, which is overwritten, or a stream to write a log to, with a row for each search or each step of the walk. See [The log](#the-log) |

`mdapy.simulation.monte_carlo.kinetic_monte_carlo(system, calculator, *, temperature, steps, ...)` has
the same parameters and three more:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `steps` | int32 | | | the number of events in the walk. With `basins`, a step that leaves a basin counts as one |
| `reuse_radius` | float64 or `None` | 8.0 | Å | the searches around an atom count again in a later state when all atoms within this distance of it are arranged as before, see [Events used again](#events-used-again). It must be larger than `radius`. `None` searches every new state from the start |
| `basins` | int32 or `None` | `None` | | after how many crossings between two states they are joined to a basin, which the walk then leaves in one step, see [Low barriers between a few states](#basins). `None` makes one event a step |

When the walk returns to a state, it uses the events found on the first visit.

### Several searches at once

The searches are independent of each other. With `parallel=8`, MDAPY runs eight of them at a
time, each on one thread. Choose about as many as your processor has cores. The random numbers
belong to each search and its number, so you get the same events, to the last bit, with any
value of `parallel`.

This works with the potentials of MDAPY on the processor. With any other calculator, and on a
GPU, the searches run one after the other. The gain grows with the cost of the potential,
because Python itself runs on one thread at a time. For 107 atoms with MIRAP on an Apple M5,
eight searches side by side took 3.2 s, and one after the other on four threads took 7.5 s. With
EAM, both ways took about the same time.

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
number of known states), `computations` and `wall` (s). With `basins`, the columns `basin` (how many
states the step left together) and `jumps` come before `wall`.

## Results

`find_events` returns an `EventCatalog`:

| Attribute | Type | Meaning |
|---|---|---|
| `system` | `System` | the relaxed state from which the searches started, with its `energy` in `info` |
| `energy` | float64 | the energy of this state in eV |
| `temperature` | float64 | the temperature for the rates and the window in K |
| `events` | `polars.DataFrame` | one row for each event, the lowest barrier first, and after them those that a walk with `basins` found later: `barrier` and `reverse_barrier` (float64, eV, from the state and from the product up to the saddle point), `prefactor` (float64, THz), `rate` (float64, 1/ps), `count` (int32, the number of searches that found it, also in earlier states) and `relevant` (bool, whether it is within the window). With `prefactor="vineyard"`, the prefactor and the rate of an event outside the window are NaN |
| `saddles` | sequence of `System` | the saddle point of each event, in the order of `events`, with its `energy` in `info` |
| `products` | sequence of `System` | the relaxed state to which each event leads, in the order of `events`, with its `energy` in `info` |
| `confidence` | float64 | the confidence that was reached |
| `searches` | int32 | number of searches made in this state |
| `outcomes` | dict | the number of searches with each outcome: `"new event"`, `"known event"`, `"not converged"` (the dimer found no saddle point), `"barrier out of range"` (below 0 or above `max_barrier`) and `"not connected"` (the saddle point does not lead back to the state on exactly one side, or a minimization did not converge) |
| `computations` | int64 | how many times the energy and the forces were computed |
| `reused` | int32 | number of searches in earlier states of a walk that count here. It is 0 for `find_events` |

`kinetic_monte_carlo` returns a `KineticMonteCarloResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `system` | `System` | the last state |
| `times` | (steps + 1,) float64 | the time at which each state was reached, in ps |
| `energies` | (steps + 1,) float64 | the energy of each state in eV |
| `barriers` | (steps,) float64 | the barrier crossed in each step in eV, with `basins` the last one |
| `events` | (steps,) int32 | the event of each step, as a row of `events` in the catalog of the state it left, `catalogs[left[i]]` |
| `states` | (steps + 1,) int32 | the state after each step, as an index in `catalogs`. A state that is visited again keeps its index |
| `catalogs` | tuple of `EventCatalog` | the events of each distinct state, in the order of the first visits. `catalogs[i].system` is state i |
| `computations` | int64 | how many times the energy and the forces were computed |
| `left` | (steps,) int32 | the state that the event of each step left, as an index in `catalogs`. Without `basins` it is `states[:-1]` |
| `jumps` | (steps,) float64 | how many events each step stands for. Without `basins` it is 1 |
| `occupation` | (states,) float64 | the time spent in each state in ps. Together they are the last of `times` |

## Errors

Both functions raise `InvalidParameter` when a parameter is out of range, `basins` is
not a whole number of at least 1, `reuse_radius` is not larger than `radius`, `centers` is not
an (N,) bool mask or contains no atom that is free to move, or the calculator does not
compute energies and forces. They raise `MissingProperty` when the system has neither masses
nor elements.

They raise `CalculationFailed` when

- the first state, or the product of an event, does not relax within `max_steps`;
- an energy or a force is not finite;
- the searches of a state find no event (`kinetic_monte_carlo` only).

With `prefactor="vineyard"`, they give a `RuntimeWarning` when the vibrations of an event
define no prefactor, for example at a saddle point with two unstable directions. The event
then has a prefactor of 10 THz.

## The method

**Searches.** Each search picks one of the centers at random and pushes every atom within
`radius` by a random Gaussian displacement of the size `magnitude`. The [dimer](dimer.md)
starts along this push and climbs to a saddle point. From there, MDAPY moves 0.2 Å to either
side along the unstable direction and minimizes the energy. One of the two minima must be
the state you started from. The other one, the product, must be different. Otherwise the
search counts as "not connected". If the saddle point agrees with a known one within
`distance` and `barrier_difference`, it is the same event, and its `count` increases. Where
the energy is flat, two searches can end farther apart on the way to one saddle point. When
two events have the same product and nearly the same barrier, MDAPY therefore converges both
saddle points further. If they meet, they are one event. If they stay apart, they are two
ways to the same product, and the rates of both count.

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
its rate $k_i = \nu_i \exp(-\Delta E_i / k_\mathrm{B} T)$. The system stays in the state for
the time $-\ln u / \sum_i k_i$, where $u$ is a random number in (0, 1] ([Bortz et al.
1975](../reference/references.md#bortz1975)).

### Events used again

An event changes only the atoms around it. In a new state of a walk, MDAPY therefore looks
for what it knows already:

1. **The whole state is an earlier one**, shifted, turned or mirrored, or with atoms of the
   same element exchanged. Then its events are those of the earlier state, moved in the same
   way. Nothing is searched or converged again. This is the case for a single defect in a
   crystal of one element.
2. **The surroundings of some centers are known.** For each center, MDAPY compares all atoms
   within `reuse_radius` with the surroundings of the centers of earlier states. They must
   agree within `distance`, also after a turn or a mirror image. The searches from the known
   center then count here too. The events they found are converged again in the full new
   state, so their barriers include the effect of everything farther away. If an event does
   not come back, its centers are searched like new ones.
3. **All other centers are new.** MDAPY searches around them until they reach the
   `confidence` on their own.

The centers with known surroundings must reach the `confidence` too, with the searches they
bring along, and otherwise get more. The `confidence` of the catalog is the lower of the two
values, so it means the same as in a state that was searched from the start. An event that
was missed once can, however, stay missing in the later states that rely on those searches.
For a walk with few distinct surroundings, choose a higher `confidence`, such as 0.9999. It
costs twice as many searches, but only where something is new.

What this assumes is that atoms beyond `reuse_radius` do not create a new event nearby. To
test it, repeat a short walk with a larger radius, or with `None`. This way of using saddle
points again was introduced by [Xu and Henkelman
(2008)](../reference/references.md#xu2008).

### The prefactor

With `prefactor="vineyard"`, MDAPY computes the prefactor of each relevant event from the
vibrations of the state and of the saddle point, as [`vineyard_rate`](transition-rates.md)
does. With every atom of a cell of N atoms, this takes 6 N computations of the forces for the
state and 6 N for each event. Events that are used again keep their prefactor.

For cells of more than about a thousand atoms, `prefactor_radius` limits the vibrations to the
atoms near the event. This is an approximation. The table shows the prefactor for the jump of a
vacancy, divided by the value from every atom of the cell:

| `prefactor_radius` | Copper (EAM of Mishin), 863 atoms | Tungsten (EAM of Zhou), 685 atoms |
|---|---|---|
| 4 Å | 0.96 | 0.23 |
| 6 Å | 1.26 | 0.70 |
| 8 Å | 1.30 | 0.90 |
| 10 Å | 1.30 | 0.98 |
| `None` | 1 (4.31 THz) | 1 (37.7 THz) |

In tungsten the value approaches that of the whole cell as the radius grows. In copper it settles
30 % above it, which at 600 K has the same effect on the rate as a barrier lower by 14 meV. This
is because the box keeps its volume. The crystal needs more room at the saddle point, 0.11 atomic
volumes in copper, and in a box of fixed volume all its atoms are compressed a little instead. The
effect on each atom shrinks as the cell grows, but their sum does not. Without the change of
pressure, that is, with the box at zero pressure in both states, the prefactor of copper is
7.6 THz instead of 4.3 THz, in cells of 107, 255 and 499 atoms alike. A small radius leaves out the
atoms far away, and with them a part of this effect.

For the same reason, give the box the lattice constant at the temperature of the walk rather than
that at 0 K. The barrier is then the one of the expanded crystal, which makes up for the
difference between the two prefactors.

### How a basin is left

The draw follows the path factorization of [Athènes and Bulatov
(2014)](../reference/references.md#athenes2014), in continuous time. MDAPY eliminates the states of
the basin one after another from the table of rates. It then goes backwards, and for each state draws
how often the walk came by and how long it stayed. Only sums, products and quotients of positive
numbers occur, so the result stays accurate when the rates differ by thirty orders of magnitude.
Before, [Novotny (1995)](../reference/references.md#novotny1995) had used absorbing Markov chains to
follow the escape from a metastable state, and [Puchala et al.
(2010)](../reference/references.md#puchala2010) had presented an algorithm that finds the states of
a basin.

**The window in a basin.** In a single state, the `window` starts at the lowest barrier. In a
basin this is a jump that stays inside, and the events that lead out may lie beyond the window. For
a state of a basin, the window therefore starts at its lowest event that leaves the basin. When states
are joined, MDAPY goes on searching in each of them until the events that leave reach the `confidence` by
themselves. The step may then take an event that is not `relevant` in the catalog, because this column
always refers to the single state.

**States without a way out.** Some states of a basin lead only to others of the same basin. The
confidence cannot tell when to stop looking for a way out there. MDAPY makes as many further searches as the
events inside need to reach the confidence, which is 4.65 for each of them at a `confidence` of 0.99. If
they find no way out, the state is taken to have none.

**When states are not joined.** The walk goes on with single events between two states, however
often it crosses, when

- the searches of one of them ended at `max_searches`, below the `confidence`;
- there is no known way out of the basin they would form, as when all states of a small system are
  known;
- an atom would move by half the box or more within the basin and the steps out of it. The
  shortest vector between two states of the walk is then always how the atom really moved;
- the basin would have more than 200 states.

**Limits.** Each new basin needs its own crossings first. In a small box, low barriers all the way
through the crystal still slow the walk down, because the basin may not reach across half the box.

!!! quote "Please cite"
    [Henkelman and Jónsson (2001)](../reference/references.md#henkelman2001),
    [Henkelman and Jónsson (1999)](../reference/references.md#henkelman1999) for the
    dimer, [Chill et al. (2014)](../reference/references.md#chill2014) for the confidence,
    [Xu and Henkelman (2008)](../reference/references.md#xu2008) for the events used
    again, and [Athènes and Bulatov (2014)](../reference/references.md#athenes2014) when you use
    `basins`.
