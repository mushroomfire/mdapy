# Object kinetic Monte Carlo of radiation defects

<p class="runs-on" markdown>**Runs on** the processor, one thread for each independent run</p>

A fast particle leaves groups of vacancies and interstitials in a crystal. Molecular dynamics shows
how they form in some picoseconds. What happens afterwards takes microseconds to hours: defects
diffuse, recombine, gather in clusters, or reach a surface. `object_monte_carlo` follows this.
It keeps a place for every vacancy, interstitial and cluster, but no atoms, and it moves them by
diffusion until two of them meet.

Use it when the **places** of the defects matter:

- how many defects of a cascade survive, and in which clusters;
- at which temperatures the damage of an electron irradiation anneals;
- how the surfaces of a thin film change the damage.

[`cluster_dynamics`](cluster-dynamics.md) describes the same clusters with the same input, but it
knows only their mean concentrations. It reaches 100 dpa and years within seconds. With a
place for every object, a box of 80 nm needs half a minute for 0.01 dpa, and it is useful only while
it contains enough objects. So take `cluster_dynamics` for voids that grow over years, for high
temperatures with few defects, and whenever all defects are made far from each other. The two also work together: `object_monte_carlo` computes
[what a cascade leaves](#from-a-cascade-to-cluster-dynamics), and `cluster_dynamics` continues from there.

Times are in **seconds** and doses in **displacements per atom (dpa)**. The clusters and the stages
of the history are described by `DefectClusters` and `Stage`, see [their tables](cluster-dynamics.md#parameters).

## What is left of a cascade

The example anneals one cascade of 50 pairs in a metal like iron at 350 K. Clusters of up to four
vacancies or three interstitials move. Larger ones of vacancies are round voids and larger ones of
interstitials are flat loops, and both stay where they are:

```python
import numpy as np
from mdapy.simulation.monte_carlo import DamageEvents, object_monte_carlo
from mdapy.simulation.rate_theory import (
    DefectClusters,
    Stage,
    capillary_law,
    cluster_dynamics,
    loop_law,
)

volume = 11.8  # of an atom, Å³
vacancies = DefectClusters(
    energies=[2.07, 3.84, 5.54, 6.99],  # eV, of 1 to 4 vacancies
    law=capillary_law(1.656, volume),  # and of larger clusters
    prefactors=82.0,  # Å²/ps
    barriers=[0.67, 0.62, 0.35, 0.48],  # eV, of those that move
)
interstitials = DefectClusters(
    energies=[3.77, 6.74, 9.59, 11.72],
    law=loop_law(82.0, 0.29, 2.48, volume, core_radius=2.48),
    shape="loop",
    burgers=2.48,  # Å
    prefactors=82.0,
    barriers=[0.34, 0.42, 0.43],
)
crystal = {
    "volume": volume,
    "contact": 3.7,  # Å
    "recombination_distance": 6.5,  # Å
    "dislocation_density": 1e-6,  # 1/Å², which is 1e14 per m²
    "dislocation_efficiency": (1.0, 1.05),
}

random = np.random.default_rng(1)


def cascade():
    """50 vacancies in the middle of 50 interstitials: places in Å and sizes."""
    places = np.concatenate(
        [random.normal(scale=12, size=(50, 3)), random.normal(scale=30, size=(50, 3))]
    )
    return places, np.repeat([-1, 1], 50)


places, sizes = cascade()
run = object_monte_carlo(
    vacancies,
    interstitials,
    Stage(duration=100.0, temperature=350.0),  # 100 s without irradiation
    box=(240.0, 240.0, 240.0),
    initial=(places + 120.0, sizes),
    times=np.geomspace(1e-10, 100.0, 49)[:-1],
    runs=20,
    **crystal,
)
run.recombined[:, -1].mean() / 50  # 0.61 of the pairs recombined
run.density("vacancies", 2)[-1] * run.box.volume  # 2.4 clusters of vacancies are left
```

Sizes have a sign: n means n interstitials and −n means n vacancies. A cascade is a pair of places
and sizes. Here we drew the places at random. [Below](#a-cascade-from-molecular-dynamics) you find
how to take them from a simulation with atoms.

The start is the same for the 20 runs, and then each follows other random numbers. The results are
averages over the runs, which take 0.1 s on an Apple M5. For the pictures, the result also keeps the
places in the first run at each time. `system` turns them into a system that you can draw or write, and
`loops` returns the loops as rings:

```python
from mdapy.visualization import plot, render, write_png

pictures = []
for index in (0, 20, 49):
    system = run.system(index)
    loop = (system["type"] == 2) & (system["size"] > 1)
    picture = render(
        system,
        atoms=~loop,
        color=np.where(
            system["type"][:, None] == 1, (0.06, 0.4, 0.71), (0.83, 0.17, 0.28)
        ),
        radius=2.5 * system["radius"],
        lines=run.loops(index) or None,
        line_color="#d32b48",
        line_radius=1.5,
        box_radius=0.4,
        view=(1, 0.15, -0.1),
        width=500,
        height=500,
    )
    pictures.append(picture)
write_png("images/object-monte-carlo.png", np.hstack(pictures))
```

![Defects of a cascade at the start, after a microsecond and after 100 seconds](images/object-monte-carlo.png)

*One cascade at 350 K, at the start, after 1 µs and after 100 s. Vacancies and voids are blue, interstitials and
loops red, and the balls have 2.5 times the radius of the defects. In the first microsecond the interstitials move. They
recombine, form loops or leave. The vacancies need seconds, and then only some voids and loops are left.*

## From a cascade to cluster dynamics

What an event leaves when it is annealed alone is the `production` that
[`cluster_dynamics`](cluster-dynamics.md) needs. The method `production` computes it, in clusters
per displaced atom. Defects that the dislocations took during the anneal have escaped the cascade, so
they count too. Here we average over 20 cascades:

```python
from dataclasses import replace

events = [cascade() for _ in range(20)]
left = [
    object_monte_carlo(
        vacancies,
        interstitials,
        Stage(20.0, 350.0),
        box=(800.0, 800.0, 800.0),
        initial=(places + 400.0, sizes),
        times=[],
        runs=10,
        seed=k,
        **crystal,
    ).production(displacements=50.0)
    for k, (places, sizes) in enumerate(events)
]


def mean(arrays):
    return sum(np.pad(a, (0, 28 - len(a))) for a in arrays) / len(arrays)


made_v, made_i = (mean(arrays) for arrays in zip(*left))
stage = Stage(30.0, 350.0, dose_rate=1e-6)  # to 3e-5 dpa
field = cluster_dynamics(
    replace(vacancies, production=made_v),
    replace(interstitials, production=made_i),
    stage,
    **crystal,
)
field.density("vacancies", 2)[-1] * 1e24  # 9.7e16 clusters of vacancies per cm³
```

Anneal until the vacancies have moved away from their cascade too. At 350 K this takes some seconds. After
0.02 s many of them would still meet a cluster of their own cascade, and would be counted as free by mistake.

## Irradiation

To irradiate the crystal, pass the events as a `DamageEvents` and give the `Stage` a dose rate. The
events then come at random times and places. Each is one of those in the list, turned by one of the
24 rotations of a cube. `displacements` is the number of displaced atoms that one event counts for:

```python
run = object_monte_carlo(
    vacancies,
    interstitials,
    stage,
    box=(1000.0, 1000.0, 1000.0),
    source=DamageEvents(events, displacements=50.0),
    **crystal,
)
run.density("vacancies", 2)[-1] * 1e24  # 1.10e17 per cm³
run.density_error("vacancies", 2)[-1] * 1e24  # with a standard error of 7e15
```

This is close to the cluster dynamics above. In our tests the two methods differ by 5 to 20 % for the damage of
cascades up to 1e-4 dpa. The anneal of the cascades is needed for that: with
`production=[1.0]` for both kinds, which makes every defect alone and far from the others,
`cluster_dynamics` finds only 1.6e16 clusters of vacancies and almost no loops.

With `source=None` the function makes the clusters of `production` one by one at random places, as
`cluster_dynamics` does.

## A thin film

With `thickness`, the two faces of the box along z are surfaces that absorb every mobile defect.
`box` then needs only the sides along x and y. Here a film of 150 nm is irradiated at 673 K:

```python
film = object_monte_carlo(
    vacancies,
    interstitials,
    Stage(3.0, 673.0, dose_rate=1e-4),
    box=(500.0, 500.0),
    thickness=1500.0,
    source=DamageEvents(events, displacements=50.0),
    times=[],
    runs=8,
    **crystal,
)
depth = np.concatenate([table["z"] for table in film.final]) / 10  # nm, of all runs
size = np.concatenate([table["size"] for table in film.final])

with plot.style():
    fig, ax = plot.figure("single", 55)
    edges = np.linspace(0, 150, 16)
    cells = 8 * 50 * 50 * 10 * 1e-21  # cm³, of a slice in the eight runs
    for label, here in (("voids", size < -1), ("loops", size > 1)):
        number, _ = np.histogram(depth[here], edges)
        ax.stairs(number / cells / 1e16, edges, baseline=None, label=label)
    ax.set(xlim=(0, 150), ylim=(0, None))
    ax.set_xlabel("Depth (nm)")
    ax.set_ylabel("Clusters (10$^{16}$ cm$^{-3}$)")
    ax.legend()
    plot.save(fig, "images/object-monte-carlo-film", formats=("png",))
```

![Voids and loops against the depth in an irradiated film](images/object-monte-carlo-film.png)

*Voids and loops against the depth in a film after 3e-4 dpa. Within 10 nm of each surface there are only half as many loops,
because many interstitials reach the surface before they meet others.*

The surfaces and the dislocations do not emit defects. At high temperatures, where vacancies in thermal
equilibrium matter, use `cluster_dynamics`, which includes them.

## The recovery after an electron irradiation

Electrons make single pairs. When the metal is heated afterwards, each kind of defect begins to move
at its own temperature, and the damage disappears in steps. The example places 1500 pairs, 7 to 20 Å
wide, and raises the temperature by 3 % every 5 minutes:

```python
vacancy = random.random((1500, 3)) * 800.0
apart = random.normal(size=(1500, 3))
apart *= random.uniform(7, 20, (1500, 1)) / np.linalg.norm(apart, axis=1)[:, None]
temperatures = 80.0 * 1.03 ** np.arange(55)
anneal = object_monte_carlo(
    vacancies,
    interstitials,
    [Stage(300.0, temperature) for temperature in temperatures],
    box=(800.0, 800.0, 800.0),
    initial=(np.concatenate([vacancy, vacancy + apart]), np.repeat([-1, 1], 1500)),
    times=[],
    **(crystal | {"dislocation_density": 0.0}),
)
pairs = (anneal.counts @ np.abs(anneal.sizes)).mean(axis=0) / 3000
lost = -np.diff(pairs) / np.diff(temperatures, prepend=temperatures[0] / 1.03)

with plot.style():
    fig, (a, b) = plot.figure("double", 55, ncols=2)
    a.plot(temperatures, 100 * pairs[1:])
    a.set(xlim=(80, 400), ylim=(0, 100))
    a.set_xlabel("Temperature (K)")
    a.set_ylabel("Defects left (%)")
    b.plot(temperatures[1:], 100 * lost[1:])
    b.set(xlim=(80, 400), ylim=(0, None))
    b.set_xlabel("Temperature (K)")
    b.set_ylabel("Defects lost (% K$^{-1}$)")
    plot.save(fig, "images/object-monte-carlo-recovery", formats=("png",))
```

![Defects left and defects lost against the temperature](images/object-monte-carlo-recovery.png)

*Left: the defects that are left after 5 minutes at each temperature. Right: how many disappear per kelvin.
The peaks are the temperatures at which the defects begin to move.*

At the first peak, near 115 K, interstitials return to their own vacancy. Those that escaped meet
other defects near 130 K. Pairs and triples of interstitials move near 170 K, and vacancies near 270 K. In
electron-irradiated iron these steps are found at 107.5 K, 123 to 144 K, 164 to 185 K and 220 to 278 K, as
[Martin-Bragado et al. (2013)](../reference/references.md#martin-bragado2013) summarize. The
experiments have one more step at 520 to 550 K, above the temperatures of this example. The
temperatures follow from the barriers. The heights of the peaks depend on how wide the pairs are, which
we assumed here.

## A cascade from molecular dynamics { #a-cascade-from-molecular-dynamics }

The [Wigner–Seitz analysis](../analysis/wigner-seitz.md) of a
[cascade](../examples/radiation-cascade.md) finds the empty sites and the sites with more than one atom.
Each extra atom is one interstitial. Defects that touch form a cluster at once, so you need not
group them:

<!-- skip-test -->
```python
from mdapy.analysis import WignerSeitz

# reference: the perfect crystal; damaged: the same atoms after the cascade
found = WignerSeitz(reference).compute(damaged)
count = np.bincount(found.site, minlength=len(reference))  # atoms of each site
sites = np.repeat(np.arange(len(reference)), np.abs(count - 1))
event = reference["positions"][sites], np.where(count[sites] == 0, -1, 1)
```

If the cascade crosses a periodic face of its box, move it to the middle first. An event must be
narrower than the box of `object_monte_carlo`.

## Going on and watching a run

Pass a result as `initial` to continue it, with the same `box` and `runs`. With the same `seed`, the
continued run is exactly the run that was not interrupted, if both save the state at the time of the interruption.
Counts and times of the new result start at 0 again.

`log` writes one row for each saved time: the time, the dose, the temperature, the numbers of vacancies,
interstitials and their clusters in one box, the recombined pairs, the events and the seconds since the start.

A run costs 0.2 to 0.6 µs per event on an Apple M5, and an event is one passage of a defect to the edge of the free
space around it. Defects that find nothing are the expensive ones. Therefore give the crystal
dislocations or surfaces when mobile defects would otherwise wander for seconds. If the log
shows that the number of events explodes, a small cluster with a low barrier is usually the reason.

## Parameters

`mdapy.simulation.monte_carlo.object_monte_carlo(vacancies, interstitials, stages, *, volume, box, contact=0.0, recombination_distance=0.0, dislocation_density=0.0, dislocation_efficiency=(1.0, 1.0), thickness=None, source=None, initial=None, times=None, runs=4, seed=0, log=None, progress=None, cancel=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `vacancies`, `interstitials` | `DefectClusters` or `None` | | | the clusters of each kind, [as for `cluster_dynamics`](cluster-dynamics.md#parameters). `None` leaves out the kind |
| `stages` | `Stage` or a sequence of them | | | the history: durations, temperatures and dose rates |
| `volume` | float64 | | Å³ | the volume of an atom |
| `box` | 3 float64, or 2 with `thickness` | | Å | the sides of the periodic box |
| `contact` | float64 | 0.0 | Å | two objects react when their surfaces are this near |
| `recombination_distance` | float64 | 0.0 | Å | a vacancy and an interstitial this near recombine by themselves. It is the least distance of reaction between objects of opposite kinds |
| `dislocation_density` | float64 | 0.0 | 1/Å² | the length of dislocations in a volume. They have no place and absorb mobile objects anywhere. 10¹⁴ m⁻² is 1e-6 |
| `dislocation_efficiency` | (float64, float64) | (1.0, 1.0) | | how well dislocations absorb vacancies and interstitials |
| `thickness` | float64 or `None` | `None` | Å | the thickness along z of a film with two absorbing surfaces. `None` is periodic along z |
| `source` | `DamageEvents` or `None` | `None` | | the events of damage. `None` uses the `production` of the clusters |
| `initial` | dict, tuple, `ObjectMonteCarloResult` or `None` | `None` | per atom, Å | the objects at the start of each run: numbers per atom by signed size, such as `{-1: 1e-5}`, at random places; or a pair of (K, 3) places and (K,) signed sizes; or a former result. `None` is the perfect crystal |
| `times` | (T,) float64 or `None` | `None` | s | when to keep the state, besides the start and the end of each stage. `None` keeps 60 states in each stage, as `cluster_dynamics` does |
| `runs` | int64 | 4 | | the number of independent runs, each on one thread |
| `seed` | int64 | 0 | | the seed of the random numbers. The same seed gives the same result with any number of threads |
| `log` | str, path, stream or `None` | `None` | | where to write a row for each saved time |
| `progress` | callable or `None` | `None` | | called as `progress(done, total)` |
| `cancel` | `CancelToken` or `None` | `None` | | stops the run, see [Parallelism](../structures/parallelism.md) |

`DamageEvents(events, displacements)`

| Name | Type | Unit | Meaning |
|---|---|---|---|
| `events` | sequence of pairs | Å | for each event the (K, 3) float64 places of its defects and their (K,) signed sizes. The axes are those of the box |
| `displacements` | float64 | | the displaced atoms that one event counts for in the dose, for example by the NRT formula |

## Results

`object_monte_carlo` returns an `ObjectMonteCarloResult`. R is the number of runs, T the number of times and
C the number of different sizes that occurred. All numbers are those in one box.

| Name | Type | Unit | Meaning |
|---|---|---|---|
| `times`, `doses`, `temperatures` | (T,) float64 | s, dpa, K | the saved times, the first is the start |
| `sizes` | (C,) int64 | | the sizes, n for n interstitials and −n for n vacancies |
| `counts` | (R, T, C) int64 | | the objects of each size |
| `absorbed` | (R, T, C) int64 | | the objects of each size that dislocations and surfaces took since the start |
| `produced` | (R, T, 2) int64 | | the vacancies and interstitials made by the irradiation since the start |
| `recombined` | (R, T) int64 | | the recombined pairs since the start |
| `events` | (R,) int64 | | the steps of each run |
| `objects` | tuple of T tables | Å | the objects of the first run at each time, with the columns `x`, `y`, `z` and `size`. When a kind forms loops, `normal_x`, `normal_y` and `normal_z` are the normal of the plane of each loop, 0 for other objects |
| `final` | tuple of R tables | Å | the objects of each run at the end |
| `draws` | (R, 2) int64 | | the state of the random numbers, to continue |
| `box`, `vacancies`, `interstitials`, `volume` | | | the input |

The methods have the names of those of `cluster_dynamics`. `kind` is `"vacancies"` or `"interstitials"`, and
`minimum` is the smallest size counted:

| Method | Returns | Unit |
|---|---|---|
| `density(kind, minimum=1)` | (T,) float64, clusters in a volume, the mean of the runs | 1/Å³ |
| `density_error(kind, minimum=1)` | (T,) float64, its standard error, NaN for one run | 1/Å³ |
| `mean_radius(kind, minimum=2)` | (T,) float64, NaN without clusters | Å |
| `swelling(minimum=2)` | (T,) float64, the volume of the voids over that of the crystal | |
| `distribution(kind, index=-1, bins=20)` | two (B,) float64: the radii, and the clusters per volume and per Å of radius at `times[index]` | Å, 1/Å⁴ |
| `production(displacements)` | two arrays, the clusters of 1, 2, … vacancies and interstitials per displaced atom at the end, with those absorbed | |
| `system(index=-1)` | `System`, the objects of the first run: `type` 1 for vacancies and 2 for interstitials, `size` and `radius`, that of a sphere of their volume | Å |
| `loops(index=-1)` | tuple of (41, 3) float64, the circle of each loop of the first run | Å |

## Errors

`InvalidParameter` is raised for values outside the tables above, and when

- a periodic side of the box is less than eight times the radius of the mobile clusters, with half of the
  distance of reaction added;
- an event is wider than the box, or contains a larger cluster than `largest` or the box allows;
- `source` is given and no stage has a dose rate, or `production` leaves different numbers of vacancies and
  interstitials;
- `initial` is a result with another box or another number of runs.

`CalculationFailed` is raised when a cluster outgrows `largest`, or 100 000 defects, or a quarter of the
box. The message contains the limit of the run.

A warning appears when all boxes together contain fewer than ten objects on average during an irradiation. Then the results
are mostly chance. Take a larger box or more runs, or use `cluster_dynamics`.

## What the method leaves out

- **Gliding loops.** All mobile clusters diffuse in three dimensions. In bcc metals loops of
  interstitials glide along a line. Here they stay where they are, so there are too many of them.
- **Elastic forces.** Two objects do not feel each other before they meet. You can only change their
  distances of reaction.
- **Solutes and gases.** There is no helium, no hydrogen and no trap. You can change a barrier
  to describe traps.
- **Close pairs within the distance of reaction.** They recombine at once. To see them in a
  recovery, the pairs have to be wider than `recombination_distance`.

Programs that move the defects by jumps of a length l absorb less at the same distance R. If you take a
distance from such a program, enter R − 0.298 l.

## The method

Radii, diffusion coefficients, energies and the rate of emission are [those of `cluster_dynamics`](cluster-dynamics.md#the-method).
The larger of two objects absorbs the smaller one at the sum of their radii and
`contact`. For a loop this is the distance from the line of the loop. The product stays at the place of the larger
one, and two equal ones meet in the middle. Two objects react when the gap between them is
below a thousandth of this distance.

A mobile object gets a sphere of free space around it, as large as its neighbors allow. The time at which it
reaches the surface of this sphere and the place there are drawn from the exact solution of the
diffusion equation. So an object crosses a large empty region in a single step. When another object
needs the space, the walk ends early, and its place is drawn from the exact distribution at this time. This is the
first-passage method of [Oppelstrup et al. (2006)](../reference/references.md#oppelstrup2006) and
[Donev et al. (2010)](../reference/references.md#donev2010). They also use spheres around two
objects, which MDAPY does not need because of the small gap.

A cluster emits an object at twice the distance of reaction. From there half of them come back, so MDAPY
emits twice as many as escape. In this way absorption and emission are in balance, and a closed box
reaches the thermal equilibrium of the clusters.

When the temperature changes, MDAPY divides the time into parts in which no rate changes by more than about 20 %, and uses
the mean of each rate over the part.

The tests of MDAPY compare with exact solutions: pairs that meet, targets in a gas of walkers, rings, films, and the
equilibrium of a closed box. With defects made far from each other, the results agree with `cluster_dynamics`.

## References

- [Oppelstrup et al. (2006)](../reference/references.md#oppelstrup2006) and [Donev et al. (2010)](../reference/references.md#donev2010), the first-passage method
- [Martin-Bragado et al. (2013)](../reference/references.md#martin-bragado2013), another program of this kind, with the recovery of iron as an example
