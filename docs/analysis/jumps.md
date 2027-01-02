# Atomic jumps

Atoms in a crystal diffuse by jumps: an atom leaves its site and settles on another one,
usually a vacant neighbor. From the frames of a molecular dynamics run, MDAPY finds the site
of each atom through time and lists every jump. From the list you get the jump rates per
element, which [kinetic Monte Carlo](../simulation/vacancy-monte-carlo.md) needs, the
correlation factors that diffusion studies report, and the paths of the vacancies. The
diffusion coefficient itself comes from the [mean squared displacement](msd.md).

In MDAPY it is the class `AtomicJumps`. The example follows one vacancy in fcc copper at
1250 K, close to the melting point of copper (1358 K in experiment), with an EAM potential.
The run is 120 ps long with a frame every 0.1 ps, and takes about half a minute:

```python
from mdapy.analysis import AtomicJumps
from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics

copper = EAM.zhou(["Cu"])
sites = build_crystal("fcc", 3.737, elements="Cu", repeat=(4, 4, 4))  # 256 sites
with MolecularDynamics(add_vacancies(sites, 1, seed=1), copper, timestep=0.002) as md:
    md.velocities(2500, seed=2)  # half of it turns into potential energy
    md.run(2000, ensemble="nvt", temperature=1250)
    frames = list(
        md.iterate(60000, save_every=50, ensemble="nvt", temperature=1250)
    )  # every 0.1 ps

found = AtomicJumps(sites).compute(frames)
found.jumps  # one row for each jump
found.rates  # per element and neighbor shell
found.correlation_factor, found.correlation_factor_error
found.recrossing, found.returns, found.multiple
```

The reference `sites` is the perfect crystal, with its 256 sites, and the run has 255 atoms.
In this run MDAPY finds 132 jumps, all but two of them into the vacancy; your run may differ a
little. The vacancy jumps about 1.1 times per picosecond. The correlation factor
is 0.85 ± 0.03. For comparison, an infinite fcc lattice with a vacancy that jumps at random
has 0.7815. A run this short has only about 16 jumps in each of its 8 stretches of time,
which alone raises the expected value in a box of this size to about 0.81.

The sites that the vacancy visited are in `vacancy_sites`. To draw the first 12 jumps,
follow them from the site where the vacancy started:

```python
import numpy as np
import mdapy as mp
from mdapy.visualization import colormap, render

hops = found.vacancy_sites.head(12)
x = sites["positions"]
step = x[hops["to"]] - x[hops["from"]]
step -= sites.box.lengths * np.round(step / sites.box.lengths)  # shortest image
path = x[hops["from"][0]] + np.vstack([[0, 0, 0], np.cumsum(step, axis=0)])

# shift the crystal so that the whole path lies inside the box
shift = sites.box.lengths / 2 - (path.min(axis=0) + path.max(axis=0)) / 2
path = path + shift
x = sites.box.wrap(x + shift)[0]

order = colormap(np.arange(12), "viridis")  # the color of each jump
marks = mp.System(np.vstack([x, path[[0, -1]]]), sites.box, elements="Cu")
colors = np.full((len(marks), 3), 0.75)
colors[-2], colors[-1] = order[0][:3], order[-1][:3]
render(
    marks,
    "images/jumps.png",
    color=colors,
    radius=np.r_[np.full(len(x), 0.22), 0.7, 0.7],
    lines=np.stack([path[:-1], path[1:]], axis=1),
    line_radius=0.2,
    line_color=order,
    view=(-1.0, -0.45, -0.35),
    width=700,
    height=700,
)
```

![The path of a vacancy through the sites of fcc copper](images/jumps.png)

*The first 12 jumps of the vacancy, drawn on the 256 sites (gray). Each line is one jump, and
its color runs from dark (first) to yellow (last). The two large spheres are where the path
starts and ends. The path wanders without a direction and closes a small loop, as a random
walk does.*

## Why Wigner–Seitz cells count too many jumps { #why-wigner-seitz-cells-count-too-many-jumps }

The [Wigner–Seitz analysis](wigner-seitz.md) assigns each atom to its nearest site. A hot
atom next to a vacancy often crosses into the cell of the empty site and goes straight back,
without ever settling there. Each such excursion counts as two jumps. De Lorenzi and
Ercolessi (1992) saw this in simulations of gold and removed the jumps that were undone within a short time.

MDAPY instead gives every site a core, a sphere of radius `radius` times the distance to its
nearest neighbor site (0.4 by default). An atom keeps its site until it is inside the core of
another one. Pass `radius=None` to get plain Wigner–Seitz cells and compare:

```python
from mdapy.visualization import plot

plain = AtomicJumps(sites, radius=None).compute(frames)
with plot.style():
    fig, ax = plot.figure("single", 60)
    for result, label in ((plain, "Wigner-Seitz cells"), (found, "core radius 0.4")):
        t = np.sort(result.jumps["time"].to_numpy())
        ax.step(t, np.arange(1, len(t) + 1), where="post", label=label)
    ax.set(xlabel="time (ps)", ylabel="jumps")
    ax.legend()
    plot.save(fig, "images/jumps-count", formats=("png",))
```

![Number of jumps against time with and without cores](images/jumps-count.png)

*The number of jumps found up to each time. Wigner–Seitz cells count 168 jumps and the cores
132. Of the jumps of the plain cells, the next jump of the vacancy undoes 15 %, against
about 8 % for a random walk on an fcc lattice (1/12), and 4 % with the cores. Their
correlation factor, 0.67, is far below that of a random walk, 0.78.*

The price of a core is that a jump is recorded when the atom reaches the new core, and until
then the atom still counts on its old site. So a single frame of plain cells can be closer to
the positions of that moment, while the cores give the better sequence of jumps.

## Choosing the frame interval

Take frames much closer together than the mean time between two jumps, about a tenth of
it. The result `multiple` is the fraction of events with two atoms or more, and MDAPY warns
when it is above 0.1. If it is large, jumps fell into the same frame interval: their order,
the path of the vacancy and the mechanisms are then lost. True concerted jumps raise it too.
The same run of copper, analyzed with frames at different intervals, shows the effect:

| frame interval (ps) | 0.01 | 0.1 | 0.5 | 1 | 2 | 5 |
|---|---|---|---|---|---|---|
| jumps with cores | 138 | 132 | 126 | 126 | 124 | 120 |
| jumps with Wigner–Seitz cells | 192 | 168 | 138 | 132 | 128 | 122 |
| `multiple` with cores | 0.00 | 0.02 | 0.17 | 0.38 | 0.64 | 0.97 |

With cores the number of jumps hardly depends on the interval. With plain cells it depends
on it strongly, because short excursions are seen only by frequent frames.

## Rates and correlation factors

The rate of an element and shell is the number of jumps divided by the time integral of the
number of pairs of an atom of that element and an empty neighbor site. It is the rate of one
atom with one vacant neighbor, so in a pure fcc metal with one vacancy it is a twelfth of the
frequency of the vacancy. Compare it with `prefactor * exp(-barrier / kT)` of a
`VacancyJumpModel`; to get a barrier and a prefactor, run at two or more temperatures and fit
them yourself. The same definition serves a lone interstitial solute, whose pairs are the
empty sites around it. The table also lists the jumps per atom and per vacancy. Its `error`
is the Poisson scatter of the count, and `block_error` is the scatter over stretches of time.

The correlation factor is the mean squared displacement of the atoms from site to site
divided by that of uncorrelated walks with the same jumps, so thermal vibration does not
enter. The collective factor does the same for the sum over all atoms, and is 1 for one
vacancy that walks at random. One window of it scatters by about 100 %, so read it together
with its error. Both are averaged over 8 stretches of time of each run, or over the runs when
there are four or more. Stretches with few jumps bias the factors upward: in a random walk in
the 256-site box of the example, stretches of 16 jumps average 0.81 and stretches of 100 or
more 0.79.

To test whether the waiting times follow an exponential law, use
`np.diff(np.unique(found.jumps["time"]))`.

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `reference` | `System` | | | the sites, usually the perfect crystal, or any list of sites, such as those of an interstitial sublattice |
| `radius` | float64 or None | `0.4` | | the radius of a core, as a fraction of the distance from its site to the nearest other site, above 0 and at most 0.5; `None`: plain Wigner–Seitz cells |
| `shells` | int32 | `1` | | the number of neighbor shells of a site into which a jump counts for the rates |
| `affine` | bool | `True` | | map the atoms into the box of the reference by their fractional coordinates, which removes a change of the box, as in a run at constant pressure |
| `remove_drift` | bool | `True` | | remove the drift of the crystal in each frame |

The drift is the mean displacement of the atoms from their sites, if the atoms fill half of
the sites or more. Otherwise it is the mean motion since the first frame of the atoms that are
not followed, such as the iron atoms of the example below. So in that case the host must sit on
the sites of its reference in the first frame.

`compute(*runs, atoms=None, interval=None, progress=None, cancel=None)` takes one run or
several independent runs of the same atoms.

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `runs` | iterable of `System` | | | the frames of each run, such as a [`Trajectory`](../structures/trajectory.md), a list or `MolecularDynamics.iterate`, read once |
| `atoms` | mask or indices | all | | the atoms of the first frame of each run that live on the sites |
| `interval` | float64 | the `time` of the frames | ps | the time between frames |

The atoms are matched by the `id` column where the first frame has one, and otherwise have
to be in the same order. Their elements are those of the first frame.

To follow a solute on its own sublattice, give its sites as the reference and select its atoms.
For carbon in the octahedral sites of bcc iron, for example:

<!-- skip-test -->
```python
# octahedral_sites: the sites of the carbon atoms, a System
# carbon_mask: (N,) bool, True for the carbon atoms of the first frame
AtomicJumps(octahedral_sites).compute(frames, atoms=carbon_mask)
```

## Results

`compute` returns an `AtomicJumpsResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `jumps` | polars DataFrame | one row for each jump: `run`, `frame`, `time` (ps), `atom`, `element`, `from`, `to` (sites), `x`, `y`, `z` (the vector, Å), `shell` (0 beyond `shells`), `event`, `mechanism`, `atoms` (atoms of the event) |
| `vacancy_sites` | polars DataFrame | `run`, `frame`, `event`, `from`, `to`: the moves of the vacancies, when the sites are at least half full |
| `rates` | polars DataFrame | `element`, `shell`, `count`, `time` (ps, the integral of the pairs), `rate`, `error`, `block_error` (1/ps), `per_atom`, `per_vacancy` (1/ps) |
| `vacancies`, `interstitials` | (T,) int32 | empty sites, and atoms beyond one on a site, in each frame |
| `initial_sites` | (R, N) int32 | the site of each atom in the first frame of each run |
| `atoms` | (N,) int64 | the index in the frames of each atom followed |
| `run_frames` | (R,) int64 | the number of frames of each run |
| `correlation_factor`, `correlation_factor_error` | float64 | the tracer factor and its error; NaN without jumps or without enough stretches |
| `collective_factor`, `collective_factor_error` | float64 | the factor of the sum over the atoms and its error |
| `partial_correlation_factor`, `partial_correlation_factor_error` | dict | the tracer factor of each element |
| `crossings` | int64 | changes of the nearest site of an atom |
| `recrossing` | float64 | 1 − jumps / `crossings` |
| `returns` | float64 | the fraction of jumps that the next jump at one of their two sites undoes |
| `multiple` | float64 | the fraction of events with two atoms or more |
| `outside` | float64 | the fraction of atoms, over all frames, that are outside every core |
| `num_frames`, `time` | int64, float64 | the number of frames, and the time of the runs (ps) |

`result.sites_at(frame, run=0)` returns the (N,) int32 sites of the atoms in a frame.

An event is the set of jumps within one frame interval that share a site. Its `mechanism` is
`vacancy` when one atom, or a chain of atoms, moves into an empty neighbor site, `exchange`
when two or more atoms move in a closed cycle, and `unknown` otherwise, for example for a
Frenkel pair. A solute that hops between interstitial sites gets `vacancy` too, since it moves
into an empty site. Each jump of an event carries the same label.

`recrossing` measures how much this analysis differs from plain cells. It grows as the
frames get closer together and is not the transmission coefficient of transition state theory.

## Errors

`AtomicJumps` raises `InvalidParameter` when the reference has fewer than two sites or two
sites at one place, or when `radius` or `shells` is out of range. `compute` raises it when
there are no frames, a run has one frame only, the atoms or the periodic directions change,
the frames are not equally apart in time or have no time and no `interval` is given, there
are more atoms than sites, or more than a tenth of the atoms of the first frame are outside
every core, which means the reference does not fit. It raises `Cancelled` when cancelled.

MDAPY warns when more than a tenth of the atoms are outside every core, because the crystal
may be melting.

## Limits

- **Self-interstitials are not followed.** In a dumbbell each atom sits about 0.4 of the
  neighbor distance from the site, at the edge of the core, so the analysis would misplace
  it. With more atoms than sites, `compute` refuses; use the [Wigner–Seitz
  analysis](wigner-seitz.md) for single frames. A Frenkel pair that appears during a run is
  counted in `interstitials`, and its jumps are `unknown`.
- Interstitial solutes on a sublattice of their own, such as carbon in iron, work.
- The sites must be given. Finding them from the trajectory, as for ion conductors or
  glasses, is not done.
- An atom that moves two sites within one frame interval appears as one jump into a farther
  shell.
- Where several vacancies meet in one event, the jumps of the atoms are listed, but which
  vacancy went where is not decided.

## See also

- [Kinetic Monte Carlo of a vacancy](../simulation/vacancy-monte-carlo.md) uses jump rates.
- [Mean squared displacement](msd.md) for the diffusion coefficient.
- [Self Van Hove function](van-hove.md) for the distribution of the displacements.

!!! quote "Please cite"
    [De Lorenzi and Ercolessi (1992)](../reference/references.md#delorenzi1992) analyzed
    vacancy jumps from molecular dynamics with Wigner–Seitz cells and removed the quick
    returns.
