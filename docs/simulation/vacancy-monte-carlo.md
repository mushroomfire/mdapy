# Kinetic Monte Carlo of a vacancy

<p class="runs-on" markdown>**Runs on** the processor, on one thread · the fit also on a [GPU](gpu.md), with any calculator</p>

In a solid alloy most atoms change their places with vacancies. This is how short-range order
appears, how precipitates grow, and how an alloy ages over seconds or years.
`vacancy_monte_carlo` follows this process on a crystal lattice. One vacancy walks through the
alloy, jump by jump. Each jump is drawn according to its rate, and the time advances by how long
the vacancy waited for it. A run of a billion jumps takes minutes.

[Monte Carlo swaps](swap-monte-carlo.md) lead to the equilibrium of the same alloy, but they know
no time. The [off-lattice kinetic Monte Carlo](kinetic-monte-carlo.md) finds the barrier of every jump with
the potential and needs no lattice, but it makes thousands of jumps instead of billions.

The barriers come from a `VacancyJumpModel`. There are two ways to get one:

- `fit_vacancy_jumps` computes barriers with any potential and fits a model to them.
- `VacancyJumpModel(...)` takes [energies that you know](#given-energies), for example from a paper.

The first example lets nickel atoms cluster in copper. It starts with the fit, for a random alloy
of a quarter nickel:

```python
import numpy as np
from mdapy.analysis import WarrenCowley
from mdapy.build import add_vacancies, build_crystal, random_alloy
from mdapy.calculators import EAM
from mdapy.simulation.monte_carlo import fit_vacancy_jumps, vacancy_monte_carlo
from mdapy.visualization import plot

potential = EAM.zhou(["Cu", "Ni"])
crystal = build_crystal("fcc", 3.59, elements="Cu", repeat=(12, 12, 12))
alloy = random_alloy(crystal, {"Cu": 0.75, "Ni": 0.25}, seed=1)

model = fit_vacancy_jumps(alloy, potential, temperature=600.0, jumps=60, parallel=2)
model.fit.error, model.fit.spread  # 0.023 eV and 0.099 eV
```

The fit computes the barriers of 60 jumps with the [nudged elastic band](neb.md), in small crystals
with different arrangements of the atoms. These barriers scatter by 0.099 eV, and the model predicts a
barrier that it has not seen to 0.023 eV. We use only 60 jumps here to keep the example short. Use the
default of 300 for your own work.

Now one atom is taken out, and the vacancy makes a million jumps at 600 K:

```python
start = add_vacancies(alloy, atoms=[0])
model.barrier(start)  # the barriers of the twelve neighbors, 0.56 eV to 0.80 eV

result = vacancy_monte_carlo(
    start, model, temperature=600.0, jumps=1_000_000, vacancy_concentration=1e-8
)
result.time  # 21 s
result.records  # jumps, time, energy and the jumps of each element, 101 rows
result.system  # the atoms where they are now
```

The time is given in seconds. It is inversely proportional to `vacancy_concentration`, so
[that number](#time) matters as much as the barriers.

Nickel gathers near nickel. The [Warren–Cowley parameter](../analysis/warren-cowley.md) of nickel
around nickel shows it: it is 0 in a random alloy and negative when the atoms cluster. A run also accepts
the result of another run in place of a system, and then goes on from there. Here each run is three
times as long as the one before:

```python
order = WarrenCowley(num_neighbors=12)

with plot.style():
    fig, ax = plot.figure("single", 70)
    for temperature in (500.0, 600.0, 800.0):
        state, times, around = start, [], []
        for jumps in 10_000 * 3 ** np.arange(6):
            state = vacancy_monte_carlo(
                state,
                model,
                temperature=temperature,
                jumps=int(jumps),
                vacancy_concentration=1e-8,
            )
            times.append(state.time)
            around.append(order.compute(state.system)["Ni", "Ni"])
        ax.plot(times, around, "o-", label=f"{temperature:.0f} K")
    ax.set_xscale("log")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Warren–Cowley α of Ni around Ni")
    ax.legend()
    plot.save(fig, "images/vacancy-clustering", formats=("png",))
```

![Nickel clusters in copper with time](images/vacancy-clustering.png)

*Warren–Cowley parameter of nickel in the first shell around nickel, in 6911 atoms of
Cu<sub>75</sub>Ni<sub>25</sub> at three temperatures, for 10<sup>−8</sup> vacancies per site. The
hotter alloy changes sooner. The scatter of the points is that of a single small box.*

## Time { #time }

The box holds one vacancy, which is far more than a real alloy of this size has. The time of the walk is
therefore converted to that of an alloy with the concentration of vacancies that you give. How to
give it depends on the alloy:

- **Concentrated alloys.** Leave out `matrix`. `vacancy_concentration` is then the number of vacancies per
  site of the whole alloy. Use this also when you know that number from a measurement, from quenching
  or from irradiation.
- **Dilute alloys.** Name the main element with `matrix`. `vacancy_concentration` is then the
  number of vacancies per site in this pure element. In equilibrium it is
  $\exp(S_f / k_\mathrm{B}) \exp(-E_f / k_\mathrm{B} T)$, where $E_f$ is the [energy to form a
  vacancy](../properties/defect-energies.md) and $S_f$ the entropy. The vacancy often stays at solute
  atoms and precipitates for most of the walk. MDAPY accounts for this: it counts only the time in
  which the vacancy has nothing but atoms of the matrix in all shells of the model. The
  time then does not depend on the size of the box or on how strongly the solutes hold the vacancy.

Equilibrium concentrations are rarely known to better than a factor of ten, and the time has
the same uncertainty.

## Energies that you know { #given-energies }

Papers often list the energies of pairs of atoms on a lattice. A `VacancyJumpModel` takes them as
they are. The next example uses the energies that [Clouet et al.
(2004)](../reference/references.md#clouet2004) give for scandium in aluminum, at 873 K:

```python
from mdapy.analysis import ClusterAnalysis
from mdapy.simulation.monte_carlo import VacancyJumpModel
from mdapy.visualization import render

T = 873.0
energies = VacancyJumpModel(
    "fcc",
    ["Al", "Sc"],
    # eV, for the first and the second shell of neighbors
    pairs={
        ("Al", "Al"): [-0.560, 0.0],
        ("Al", "Sc"): [-0.759 + 21.0e-6 * T, 0.113 - 33.4e-6 * T],
        ("Sc", "Sc"): [-0.650, 0.0],
    },
    vacancy_pairs={"Al": [-0.222, 0.0], "Sc": [-0.757, 0.0]},
    saddles={"Al": -8.219, "Sc": -9.434},  # eV
    prefactors={"Al": 136.0, "Sc": 4000.0},  # THz
)
crystal = build_crystal("fcc", 4.05, elements="Al", repeat=(16, 16, 16))
solution = random_alloy(crystal, {"Al": 0.97, "Sc": 0.03}, seed=1)

aged = vacancy_monte_carlo(
    add_vacancies(solution, atoms=[0]),
    energies,
    temperature=T,
    jumps=100_000_000,
    vacancy_concentration=1e-4,
    matrix="Al",
    save_every=10_000_000,
)
aged.time  # 1.2e-4 s
aged.records["matrix_share"][-1]  # 2e-5: the vacancy is nearly always near scandium

clusters = ClusterAnalysis(cutoff=4.3)  # up to the second shell
for state in aged.states:
    sizes = clusters.compute(state.filter(element="Sc")).sizes
    sizes[0], (sizes > 10).sum()  # from 13 atoms and 7 clusters to 73 and 12

for name, system in (("start", solution), ("aged", aged.system)):
    atoms = system.filter(element="Sc")
    found = clusters.compute(atoms)
    render(
        atoms.with_columns(size=found.sizes[found.cluster]),
        f"images/vacancy-{name}.png",
        color="size",
        value_range=(1, 60),
        radius=1.4,
        width=560,
        height=560,
        legend="atoms in the cluster",
    )
```

![Scandium in aluminum at the start](images/vacancy-start.png){ width="49%" }
![Scandium precipitates after 100 million jumps](images/vacancy-aged.png){ width="49%" }

*The scandium atoms of 16 384 sites with 3 % scandium, at the start (left) and after 100 million jumps
(right). The color is the number of scandium atoms in the same cluster. Aluminum is not drawn.*

The precipitates have the order of Al<sub>3</sub>Sc, in which the scandium atoms are second
neighbors. Such a state can go on to other functions of MDAPY: to [atom probe
tomography](../analysis/atom-probe.md), to see what a measurement would show, or to the [total
scattering](../analysis/total-scattering.md).

The energies can be given in two forms:

- With `saddles`, the barrier is the energy of the jumping atom between the two sites, less the energy
  of all pairs that the atom and the vacancy have before the jump.
- With `barriers`, the barrier is a constant of the element plus half of the change of the energy.

## Alloys with an hcp lattice { #hcp }

Alloys of magnesium, titanium, zirconium or cobalt work in the same way. An atom then has two kinds of
nearest neighbors: six in its basal plane and six out of it. The jumps of the two kinds have different
barriers, so the model gives two numbers for each element:

```python
crystal = build_crystal("hcp", 2.93, c=4.78, elements="Ti", repeat=(8, 8, 5))
titanium = random_alloy(crystal, {"Ti": 0.85, "Al": 0.15}, seed=1)
hexagonal = fit_vacancy_jumps(
    titanium, EAM.zhou(["Ti", "Al"]), temperature=800.0, jumps=60, parallel=2
)
hexagonal.fit.error  # 0.030 eV
hexagonal.barriers  # in the plane and out of it: Ti 0.76 and 0.80 eV, Al 0.45 and 0.46 eV
```

The ratio c/a is taken from `alloy`. It may be between 1.5 and 1.95, which includes zinc and cadmium.

The shells of neighbors need a definition here, because their distances depend on c/a. A shell holds the
neighbors that are alike by symmetry, so it keeps its number and its meaning at every c/a. The
distances in this table are those of the ideal c/a of 1.633:

| Shell | Neighbors | Where | Distance |
|---|---|---|---|
| 1 | 6 | in the basal plane | *a* |
| 2 | 6 | in the two next planes | *a* |
| 3 | 6 | in the two next planes | 1.41 *a* |
| 4 | 2 | along c | 1.63 *a* |
| 5 | 6 | in the basal plane | 1.73 *a* |
| 6 | 12 | in the two next planes | 1.73 *a* |

!!! warning "A good fit does not make the potential right"
    With this potential, aluminum atoms gather in titanium, both in the walk of the vacancy and in [swaps
    with the potential itself](swap-monte-carlo.md). Real alloys of titanium and aluminum order to
    Ti<sub>3</sub>Al instead, where aluminum atoms avoid each other. Check the order that your
    potential gives before you look at times.

## Fitting a model { #fitting }

Three things decide how good a fit is:

- **The alloy.** Pass an alloy with the composition and the volume of the runs to come, in hcp also with
  their c/a. The jumps are
  computed in crystals between the pure main element and twice the content of the others, so the model
  also serves for the regions that become richer or poorer. It is not made for alloys outside
  this range or for another volume.
- **The temperature.** Every second jump is computed in a crystal that [Monte Carlo
  swaps](swap-monte-carlo.md) have brought to the order of `temperature`. This works with an EAM,
  a NEP or a MIRAP. With other calculators all crystals are random.
- **The error.** Always look at `model.fit.error`. An error of 0.03 eV changes one rate by a factor of 1.6
  at 773 K and of 3.2 at 300 K.

The table shows what to expect from 300 jumps and the default shells. The potentials are `EAM.zhou`,
except for Al-Cu and Ni-Al, whose EAM files come with LAMMPS.

| Alloy | Spread of the barriers | Error of the model |
|---|---|---|
| Al with 4 % Cu | 59 meV | 17 meV |
| Cu with 25 % Ni | 96 meV | 19 meV |
| Ti with 15 % Al, hcp | 177 meV | 18 meV |
| Fe with 15 % Cr, bcc | 83 meV | 23 meV |
| Ti with 10 % Al and 10 % Zr, hcp | 186 meV | 48 meV |
| Ni with 15 % Al | 233 meV | 62 meV |
| Cu with 25 % Au | 173 meV | 80 meV |
| Cu with 30 % Ni and 20 % Au | 182 meV | 92 meV |
| Mg with 10 % Al, hcp | 160 meV | 76 meV |
| W with 30 % Ta, bcc | 309 meV | 99 meV |

These fits took half a minute to two minutes each on an Apple M5, with `parallel=2`. Elements of very
different size make larger errors. If the error is too large for your question, more jumps help little. Restrict the
run to a narrower range of compositions, or use the [off-lattice
method](kinetic-monte-carlo.md).

Write the model to a file and read it back, so that you fit only once:

```python
model.write("cuni.json")
model = VacancyJumpModel.read("cuni.json")
```

## Long runs { #long-runs }

- **Duration.** In dilute alloys the walk makes 10 to 30 million jumps a second on an Apple M5, in
  concentrated alloys 3 to 6 million. In hcp with six shells it is about half as fast. A larger box is only a little slower. One vacancy makes one
  jump after the other, so neither more threads nor a GPU would speed up a walk. For better
  statistics, start several runs with different seeds side by side.
- **Interrupted runs.** With `restart="run.restart"` the state is written at every record. Continue
  with `vacancy_monte_carlo(VacancyMonteCarloResult.read("run.restart"), model, ...)`.
- **Seeds.** A run that continues with the same `seed` makes the same jumps as one long run.

## When the vacancy jumps back and forth { #basins }

At low temperatures the vacancy can be caught between a few sites. In nickel with aluminum, for example,
it changes places with the same aluminum atom millions of times before anything else happens. With
`basins=True` a whole stay of this kind is one step:

```python
crystal = build_crystal("fcc", 3.55, elements="Ni", repeat=(12, 12, 12))
nickel = random_alloy(crystal, {"Ni": 0.85, "Al": 0.15}, seed=1)
trapping = fit_vacancy_jumps(
    nickel, EAM.zhou(["Ni", "Al"]), temperature=400.0, jumps=60, parallel=2
)
skipping = vacancy_monte_carlo(
    add_vacancies(nickel, atoms=[0]),
    trapping,
    temperature=400.0,
    jumps=200_000,
    vacancy_concentration=1e-8,
    basins=True,
)
made = skipping.records.select("jumps_Ni", "jumps_Al").row(-1)
sum(made)  # 47 million jumps in 200 000 steps, computed in 0.7 s
```

`jumps` now counts steps. A step is an ordinary jump, or a stay among up to eight states together with the
jump that ends it. `jumps_Ni` and `jumps_Al` count all jumps, with the expected number of those that
were skipped.

It does not always pay. The table shows how much faster the walk makes its jumps, for Ni-Al in the
first ten million of them, on an Apple M5:

| Alloy, random at the start | 300 K | 400 K | 500 K |
|---|---|---|---|
| Ni with 15 % Al | 10<sup>5</sup> to 10<sup>7</sup> times | 850 to 60 000 times | 2 to 1300 times |
| Al with 3 % Sc | 3 to 5 times | 0.8 times | 0.6 times |
| Al with 0.5 % Sc, Cu with 25 % Ni, Fe with 15 % Cr | 0.5 to 0.8 times | 0.5 to 0.9 times | 0.7 to 0.9 times |
| Al with 2 % Cu | 1.0 times | 1.0 times | 1.0 times |

- **Use it** when the run without it makes many jumps but the time and the energy hardly change. In the
  first million jumps of Ni-Al this is the rule.
- **Leave it out** for ordinary diffusion. A step that only replaces a few jumps costs more than these
  jumps. Where no jump takes half of the total rate, nothing is skipped and nothing is lost.
- **Order removes many traps.** The gain in Ni-Al therefore falls during a run. After 500 000 steps with
  basins it was 34 times at 300 K, 8 times at 400 K and 3 times at 500 K, the mean of six crystals. After 80 million
  jumps at 500 K it was only 1.3 to 1.5 times in half of the crystals. If you do not need the history from the random alloy, let the alloy age at a higher
  temperature first, or start from [Monte Carlo swaps](swap-monte-carlo.md).

The chance of every way out of a stay is exact. So are the mean time and the mean numbers of jumps for
each way out. Only the scatter of the time within a single stay is approximate, which does not
change averages over many stays. The states and energies of the result are those after a step, so they do
not show the vacancy inside a trap. Compare a run with basins and one without at the same time, not at the
same number of jumps: the expected number of jumps in a stay is not the number of a single walk.

## What the lattice leaves out { #limits }

- There are vacancies only. Interstitial atoms, pairs of vacancies and sinks of vacancies such as
  grain boundaries do not exist here. Under irradiation this is only half of the picture. [Cluster dynamics](cluster-dynamics.md)
  follows the voids and loops that radiation makes.
- The lattice is rigid. The fitted energies contain the relaxation around an atom, but not the strain
  that precipitates cause over longer distances, and no change of the crystal structure. In aluminum with
  copper, for example, the early clusters can be followed, but not the plates of θ′.
- The attempt frequencies are constants. Every time is inversely proportional to them. The default of 10 THz is a
  common value for metals, and [`vineyard_rate`](transition-rates.md) computes one for your potential.
- At low temperatures the walk may gain little time. Look at how far the time advances before you plan a
  long run, and try [`basins=True`](#basins).

!!! warning "Times have not been compared with experiments"
    The walk was checked against exact solutions: the correlation factors of pure crystals, the closed
    form for a solute that changes the jumps next to it, a solute in an hcp crystal, and the averages of
    Metropolis sampling.
    No measured or published kinetics has been reproduced yet. With the energies of Clouet et
    al. above, the self-diffusion of aluminum agrees with the value in the paper within 1 %. The diffusion coefficients of scandium and zirconium come out 1.8 to 2.1 times as large as
    those to which the paper fitted the energies. We do not know the reason.

## Parameters

`vacancy_monte_carlo(system, model, *, temperature, jumps, vacancy_concentration, matrix=None, record_every=None, save_every=None, basins=False, seed=0, restart=None, log=None, progress=None, cancel=None)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` or `VacancyMonteCarloResult` | | | an fcc, bcc or hcp crystal with an `element` column and exactly one vacant site, which [`add_vacancies`](../structures/build/defects.md) makes. It is periodic in all directions and may be turned or relaxed. Or the result of a run, which then goes on |
| `model` | `VacancyJumpModel` | | | the barriers |
| `temperature` | float64 | | K | the temperature, positive |
| `jumps` | int64 | | | number of jumps of the vacancy, with `basins` of steps |
| `vacancy_concentration` | float64 | | | vacancies per site, between 0 and 1: [of the matrix or of the alloy](#time) |
| `matrix` | str | `None` | | the main element of a dilute alloy |
| `record_every` | int64 | `None` | | jumps between two records, by default a hundredth of `jumps` |
| `save_every` | int64 | `None` | | jumps between two of the `states` that are kept; by default none are |
| `basins` | bool | `False` | | takes a stay in which the vacancy [goes back and forth](#basins) in one step |
| `seed` | int64 | 0 | | seed of the random numbers, not negative |
| `restart` | str or path | `None` | | file to which the run is written at every record |
| `log` | str, path or stream | `None` | | file or stream to which each record is written; a file is overwritten |
| `progress` | callable | `None` | | called as `progress(done, total)` with the jumps |
| `cancel` | `CancelToken` | `None` | | stops the run, which then raises `Cancelled` |

`fit_vacancy_jumps(alloy, calculator, *, temperature, shells=3, jumps=None, prefactor=10.0, seed=0, parallel=1, log=None)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `alloy` | `System` | | | an fcc, bcc or hcp crystal of the alloy, periodic in all directions. Its elements, composition, volume and c/a count, not its size |
| `calculator` | `Calculator` | | | the potential |
| `temperature` | float64 | | K | the temperature of the order in every second crystal |
| `shells` | int32 | `None` | | shells of neighbors whose atoms count: 1 to 5, by default 3; in hcp 2 to 6 [of its own](#hcp), by default 6 |
| `jumps` | int64 | `None` | | number of jumps, by default 300 for two elements and 300 more for each further one |
| `prefactor` | float64 or dict | 10.0 | THz | attempt frequency, one or one for each element; in hcp also two for each |
| `seed` | int64 | 0 | | seed of the draws, not negative |
| `parallel` | int32 | 1 | | jumps computed at the same time, each on one thread |
| `log` | str, path or stream | `None` | | file or stream to which a row for each jump is written |

`VacancyJumpModel(lattice, elements, *, pairs, vacancy_pairs, saddles=None, barriers=None, prefactors=10.0)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `lattice` | `"fcc"`, `"bcc"` or `"hcp"` | | | the lattice |
| `elements` | sequence of str | | | the elements |
| `pairs` | dict of (str, str) to (S,) float64 | | eV | energy of a pair of atoms in each of 1 to 5 shells, in hcp 2 to 6 [of its own](#hcp), negative for a bond; for every two elements and for each with itself |
| `vacancy_pairs` | dict of str to (S,) float64 | | eV | the same for an atom and the vacancy |
| `saddles` | dict of str to float64 | `None` | eV | energy of each element between two sites; in hcp one number or two, in the plane and out of it |
| `barriers` | dict of str to float64 | `None` | eV | instead of `saddles`: the barrier of a jump that does not change the energy; in hcp one number or two |
| `prefactors` | float64 or dict | 10.0 | THz | attempt frequency, one or one for each element; in hcp also two for each |

Its methods are `barrier(system)`, which returns the barriers of all neighbors of the vacancy, and
`write(path)` and `read(path)`.

## Results

`vacancy_monte_carlo` returns a `VacancyMonteCarloResult`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `system` | `System` | | the atoms at the end, in their order at the start. The column `displacements`, (N, 3) float64 in Å, tells how far each has moved, not wrapped into the box |
| `states` | tuple of `System` | | the atoms after every `save_every` jumps |
| `records` | `polars.DataFrame` | | `jumps` (int64), `time_s` (float64, s), `energy` (float64, eV, of the pairs, 0 at the start), with `matrix` also `matrix_share` (float64, the share of the time with only atoms of the matrix around the vacancy), and `jumps_Cu` and so on (float64): counts of the jumps of each element, with `basins` the expected number of the skipped ones |
| `jumps` | int64 | | number of jumps, with `basins` of steps, including earlier runs |
| `time` | float64 | s | the time, including earlier runs |
| `raised` | float64 | | share of the jumps whose barrier was raised to at least 0.02 eV. If it is more than a few percent, as with the Cu-Au potential above, do not rely on the times |

`model.fit` is a `VacancyJumpFit`, or `None` for given energies:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `error` | float64 | eV | root mean square error of barriers that the model was not fitted to |
| `spread` | float64 | eV | standard deviation of the barriers |
| `unconverged` | int64 | | jumps left out because the band did not converge |
| `moved` | int64 | | jumps left out because an atom left its site |
| `bands` | `polars.DataFrame` | | `element`, `barrier`, `reverse` and `fitted` (float64, eV) of each jump |

## Errors

`vacancy_monte_carlo` and `model.barrier` raise `InvalidParameter` when

- an option is out of range;
- the atoms are not one whole crystal of the lattice, for example because of a free surface, an
  interstitial atom, or an atom farther than a quarter of the distance of neighbors from its site;
- there is no vacant site, or more than one;
- the box is so small that a jump would meet its own periodic image. With three shells an fcc box
  needs 4 cubic cells along each edge, and an hcp box needs 6 × 6 × 4 cells with six shells;
- c/a of an hcp crystal is below 1.5 or above 1.95;
- the alloy has an element that the model does not have;
- no site has only atoms of the `matrix` around it. Then leave `matrix` out.

`fit_vacancy_jumps` raises `InvalidParameter` for an alloy of one element or of another lattice, and
`CalculationFailed` when more than half of the jumps had to be left out. Both functions raise
`MissingProperty` if there are no elements.

## The method

**The barrier of a jump.** An atom of element $\alpha$ jumps over the barrier

$$E = Q_\alpha + \sum_{o, \beta} u_{\alpha\beta}^{o}\, n_\beta^{o} + \tfrac{1}{2} \Delta E.$$

$\Delta E$ is the change of the energy of all pairs, with energies for each shell of neighbors. The
second term describes how the atoms around the jump raise or lower the saddle point.
$n_\beta^{o}$ is the number of atoms of element $\beta$ on the sites that have the same pair of shells to
the two ends of the jump, in either order. In hcp, $Q$ and $u$ differ for jumps in the plane and out of it. The first two terms are therefore the same for the jump and
the jump back, and only $\Delta E$ changes its sign. With one attempt frequency for each element,
both rates then have the ratio that the energies of the two states demand. The walk keeps detailed
balance exactly and leads to the equilibrium of these pairs.

If the barrier of a jump or of the jump back would fall below 0.02 eV, both are raised by the same
amount. `raised` tells how often this happened.

**The fit.** Both ends of each jump are relaxed at constant volume, and a climbing band finds the saddle
point. In bcc crystals the path often has a shallow minimum in its middle. A band that does not
converge with 6 images is therefore computed again with 15. The energies of the pairs follow from the
differences between both ends, and the other numbers from the saddle points. To find the
error, a fifth of the jumps is left out, predicted, and compared, five times in turn. The pairs are only a
part of the model for the barriers. They are not made for phase diagrams.

**The walk.** From the rates $k_d$ of all neighbors, MDAPY draws a jump with the probability $k_d / \sum
k$ and a waiting time with the mean $1 / \sum k$, as [Bortz et al.
(1975)](../reference/references.md#bortz1975) do. Where the vacancy moves among atoms of the main
element, the surroundings of no site change. MDAPY keeps the rates of these sites and uses them again when the
vacancy comes back.

**Basins.** With `basins=True`, a state in which one jump takes at least half of the total rate starts a
set. The state behind the most probable way out joins the set as long as this way takes at least half of
all escapes, up to eight states. The jumps between them form a tree, and the walk on it is an
absorbing Markov chain. Its equations are solved exactly with sums, products and quotients of positive
numbers, so the result stays accurate when the rates are thirty orders of magnitude apart. One random number
draws the way out. The time in each state is its mean for this way out, and all of them are multiplied by
the same $-\ln u$, where $u$ is a second random number between 0 and 1. The [off-lattice
walk](kinetic-monte-carlo.md#basins) treats its basins with the same kind of chain.

**The time.** While the vacancy spends the time $\Delta t$ at sites of the matrix, and there are
$N_A$ such sites, the alloy ages by $\Delta t / (N_A c_A)$, where $c_A$ is the concentration in
the pure matrix. Clouet et al. (2004) count the time in the same way, with the first shell only.
MDAPY counts all shells of the model, and the number $N_A$ at every jump. Without `matrix` the alloy of $N$
sites ages by $\Delta t / (N c)$.

!!! quote "Please cite"
    [Bortz et al. (1975)](../reference/references.md#bortz1975), and [Clouet et al.
    (2004)](../reference/references.md#clouet2004) for the time in a dilute alloy.
