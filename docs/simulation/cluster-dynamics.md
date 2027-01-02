# Cluster dynamics of radiation defects

<p class="runs-on" markdown>**Runs on** the processor, on one core</p>

Radiation makes vacancies and interstitials, which move, recombine and gather in voids and
dislocation loops. Molecular dynamics shows how a cascade makes them, in picoseconds, but the
voids grow over hours and years. To follow this growth, `cluster_dynamics` forgets the positions
of the atoms and counts the clusters of each size. It computes how the numbers change with time,
from the energies of the clusters and from how fast the small ones diffuse. This method is also
called rate theory. It works for irradiation at a constant or changing temperature, and for
annealing.

The time here is in **seconds** and the dose in **displacements per atom (dpa)**. The other
quantities have the usual units of MDAPY, such as Å, eV and Å²/ps.

The example irradiates a metal like iron at 575 K and follows its voids to 100 dpa. Single
vacancies and single interstitials move. The vacancies form voids, whose energy comes from a
surface energy of 1.656 J/m², while the interstitials do not cluster:

```python
import numpy as np
from mdapy.simulation.rate_theory import (
    DefectClusters,
    Stage,
    capillary_law,
    cluster_dynamics,
)
from mdapy.visualization import plot

volume = 11.8  # of an atom, Å³
vacancies = DefectClusters(
    energies=[1.73],  # eV, of a single vacancy; the law continues from here
    law=capillary_law(1.656, volume),
    prefactors=10.0,  # Å²/ps
    barriers=[0.67],  # eV, only single vacancies move
    production=[1.0],  # one vacancy from each displaced atom
    largest=30_000_000,
)
interstitials = DefectClusters(
    energies=[4.0], prefactors=10.0, barriers=[0.34], production=[1.0]
)
crystal = {
    "volume": volume,
    "contact": 3.7,  # Å
    "dislocation_density": 5e-7,  # 1/Å², which is 5e13 per m²
    "dislocation_efficiency": (1.36, 1.43),
}
irradiation = Stage(duration=1e5, temperature=575.0, dose_rate=1e-3)
times = np.geomspace(1.0, 1e5, 51)  # s
run = cluster_dynamics(vacancies, interstitials, irradiation, **crystal, times=times)

run.doses[-1]  # 100 dpa
run.density("vacancies", 2)[-1]  # 1.40e-8 voids per Å³, 1.4e22 per m³
2 * run.mean_radius("vacancies")[-1]  # a mean diameter of 231 Å
run.swelling()[-1]  # 0.104, a swelling of 10.4 %

with plot.style():
    fig, (a, b) = plot.figure("double", 65, ncols=2)
    a.loglog(run.doses[1:], run.density("vacancies", 2)[1:] * 1e24)
    a.set(xlim=(1e-3, 100), ylim=(1e13, 1e17))
    a.set_xlabel("Dose (dpa)")
    a.set_ylabel("Voids (cm$^{-3}$)")
    for dose in (0.1, 1.0, 10.0, 100.0):
        index = np.argmin(abs(run.doses - dose))
        radii, density = run.distribution("vacancies", index)
        b.plot(radii / 5.0, density * 5e24, label=f"{dose:g} dpa")
    b.set(xlim=(0, 32), yscale="log", ylim=(1e12, 1e16))
    b.set_xlabel("Diameter (nm)")
    b.set_ylabel("Voids per diameter (cm$^{-3}$ nm$^{-1}$)")
    b.legend()
    plot.save(fig, "images/cluster-dynamics", formats=("png",))
```

![The density of voids against the dose, and the distribution of their diameters at four doses](images/cluster-dynamics.png)

*Left: the number of voids in a volume, of two or more vacancies, against the dose. Right: how the diameters of the voids are
distributed at four doses. The voids grow because the dislocations absorb a few more interstitials
than vacancies, so some vacancies are left over for the voids.*

The run takes about 0.3 s on an Apple M5. The energies, the diffusion and the other numbers are those of
table 2 of [Kohnert, Wirth and Capolungo (2018)](../reference/references.md#kohnert2018). That
table does not say how near to a dislocation a vacancy is captured. We assumed 3.7 Å, the value of
`contact`, which makes the efficiency 1.36 by the [formula below](#the-efficiency-of-dislocations).
The efficiency for interstitials is 5 % larger. So this is an example of a run and not a prediction
for iron.

## How much the input matters

The results depend exponentially on the energies. Change each uncertain input by its error and look
at what happens:

```python
from dataclasses import replace

for barrier in (0.62, 0.72):
    other = replace(vacancies, barriers=[barrier])
    run_2 = cluster_dynamics(other, interstitials, irradiation, **crystal)
    run_2.density("vacancies", 2)[-1], 2 * run_2.mean_radius("vacancies")[-1]
# 0.62 eV: 4.8e-9 per Å³ and 385 Å; 0.72 eV: 3.7e-8 per Å³ and 142 Å
```

With a barrier 0.05 eV lower, there are only a third of the voids. The energies of the smallest
clusters matter most, because they decide how many voids form. So compute these clusters one by one
and use the law only for larger ones. The distances of reaction and the efficiencies are often
assumed, as here, so vary them too.

## Annealing and several stages

Pass a list of stages to change the temperature or to switch the beam off. Two temperatures in a
`Stage` mean a linear change from the first to the second. With `initial`, a new run continues from
the end of a former one. Here the irradiated metal is heated from 575 K to 1100 K in half an hour
and then held for an hour:

```python
anneal = [Stage(1800.0, (575.0, 1100.0)), Stage(3600.0, 1100.0)]
after = cluster_dynamics(vacancies, interstitials, anneal, initial=run, **crystal)
after.density("vacancies", 2)[-1], 2 * after.mean_radius("vacancies")[-1]
# 2.7e-9 per Å³, 333 Å: small voids dissolve, and large ones grow
```

`initial` may also be a dictionary of the clusters per atom by size. A positive size means
interstitials and a negative one vacancies. So `{-1: 1e-5}` is a quenched metal with one vacancy for
every 100 000 atoms, and the result of a cascade can be entered in the same way. To leave out one
kind of defect, pass `None` for it.

## Where the input comes from

| Input | In MDAPY |
|---|---|
| energy of a single defect | [`vacancy_formation_energy` and `interstitial_formation_energy`](../properties/defect-energies.md) |
| energies of small clusters | remove or add atoms, [`minimize`](minimize.md), and subtract the energy of as many atoms in the perfect crystal |
| surface energy for `capillary_law` | [`surface_energy`](../properties/defect-energies.md) |
| barriers | the [nudged elastic band](neb.md) or the [dimer method](dimer.md) |
| diffusion prefactors | the [mean squared displacement](../analysis/msd.md), or the jump rate from [`vineyard_rate`](transition-rates.md) times the squared jump length times the number of neighbors over 6 |
| density of dislocations | the [dislocation analysis](../analysis/dislocations.md), the length of the lines over the volume |
| clusters per displaced atom | the [Wigner–Seitz analysis](../analysis/wigner-seitz.md) of a [cascade](../examples/radiation-cascade.md), then an [anneal](object-monte-carlo.md#from-a-cascade-to-cluster-dynamics) |

If you know binding energies instead, the energy of a cluster is that of its single defects minus
all binding energies up to its size: `F = n * F1 - np.cumsum([0, E2, E3, ...])`, with `n` from 1.

## Parameters

`mdapy.simulation.rate_theory.cluster_dynamics(vacancies, interstitials, stages, *, volume, contact=0.0, recombination_distance=0.0, dislocation_density=0.0, dislocation_efficiency=(1.0, 1.0), grain_size=None, thickness=None, initial=None, times=None, tolerance=1e-4, group_width=0.03, progress=None, cancel=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `vacancies`, `interstitials` | `DefectClusters` or `None` | | | the clusters of each kind, see the next table. `None` leaves out the kind |
| `stages` | `Stage` or a sequence of them | | | the history, see below |
| `volume` | float64 | | Å³ | the volume of an atom |
| `contact` | float64 | 0.0 | Å | two clusters react when their surfaces are this near |
| `recombination_distance` | float64 | 0.0 | Å | a vacancy and an interstitial this near recombine by themselves. It is the least distance of reaction between clusters of opposite kinds |
| `dislocation_density` | float64 | 0.0 | 1/Å² | the length of dislocations in a volume. 10¹⁴ m⁻² is 1e-6 |
| `dislocation_efficiency` | (float64, float64) | (1.0, 1.0) | | how well dislocations absorb vacancies and interstitials |
| `grain_size` | float64 or `None` | `None` | Å | the diameter of the grain, whose boundary absorbs defects |
| `thickness` | float64 or `None` | `None` | Å | the thickness of a foil, whose two surfaces absorb defects |
| `initial` | dict, `RateTheoryResult` or `None` | `None` | per atom | the clusters at the start, by signed size, or a former result with the same classes of sizes. `None` is the perfect crystal |
| `times` | (T,) float64 or `None` | `None` | s | when to keep the state, besides the start and the end of each stage. `None` keeps 60 states in each stage: in equal ratios of the time from a millionth of the stage on, or in equal steps when the temperature changes |
| `tolerance` | float64 | 1e-4 | | the relative error that one step in time may make |
| `group_width` | float64 | 0.03 | | the width of the classes of large clusters over their size, see [The method](#the-method) |
| `progress` | callable or `None` | `None` | | called as `progress(done, total)` |
| `cancel` | `CancelToken` or `None` | `None` | | stops the run, see [Parallelism](../structures/parallelism.md) |

`DefectClusters(energies, prefactors, barriers, law=None, production=(), shape="sphere", burgers=None, efficiency=(1.0, 1.0), largest=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `energies` | (K,) float64 | | eV | the formation energies of the clusters of 1, 2, …, K defects |
| `prefactors` | float64 or (M,) float64 | | Å²/ps | the prefactors of the diffusion coefficients, one for all mobile sizes or one for each. 1 Å²/ps is 10⁻⁸ m²/s |
| `barriers` | (M,) float64 | | eV | the migration energies of the clusters of 1, …, M defects. Larger clusters do not move |
| `law` | callable or `None` | `None` | eV | the energies of larger clusters, `law(sizes)`. It gets a float64 array of sizes, which are not always whole numbers, and returns as many energies. MDAPY adds a constant so that it joins `energies` |
| `production` | (J,) float64 | none | | how many clusters of 1, …, J defects one displaced atom leaves behind |
| `shape` | str | `"sphere"` | | `"sphere"`, or `"loop"` for flat dislocation loops of two or more defects |
| `burgers` | float64 or `None` | `None` | Å | the length of the Burgers vector, needed for loops |
| `efficiency` | (float64, float64) | (1.0, 1.0) | | factors on how well clusters of two or more defects absorb vacancies and interstitials |
| `largest` | int64 or `None` | `None` | | the largest cluster. `None` means 1 000 000 with a `law`, or else K. With 1, the defects do not cluster |

`Stage(duration, temperature, dose_rate=0.0)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `duration` | float64 | | s | how long the stage lasts |
| `temperature` | float64 or (float64, float64) | | K | constant, or the first and the last temperature of a linear change |
| `dose_rate` | float64 | 0.0 | dpa/s | the displacements per atom in a second. 0 is annealing |

Two laws are ready to use. Any other function of the sizes works too:

- `capillary_law(surface_energy, volume)` is the energy of the surface of a round void, with the
  surface energy in J/m².
- `loop_law(shear_modulus, poisson_ratio, burgers, volume, core_radius, fault_energy=0.0)` is the
  energy of a circular prismatic loop in an isotropic crystal. The shear modulus is in GPa, the
  lengths are in Å and the energy of the stacking fault is in J/m². Fit `core_radius` to the
  energies of loops that you computed with atoms.

## Results

`cluster_dynamics` returns a `RateTheoryResult`. Its concentrations are numbers of clusters per atom
of the crystal. Small sizes stand alone. Larger ones form classes, each with a first and a last size.

| Name | Type | Unit | Meaning |
|---|---|---|---|
| `times` | (T,) float64 | s | the times, from the start |
| `doses` | (T,) float64 | dpa | the doses |
| `temperatures` | (T,) float64 | K | the temperatures |
| `smallest`, `largest` | (C,) int64 | | the first and the last size of each class, n for n interstitials and −n for n vacancies |
| `numbers` | (T, C) float64 | per atom | the clusters of each class |
| `contents` | (T, C) float64 | per atom | the vacancies or interstitials in them |
| `produced` | (T, 2) float64 | per atom | the vacancies and interstitials made by the irradiation |
| `absorbed` | (T, 2) float64 | per atom | those lost at dislocations and surfaces. It is negative when these emitted more than they absorbed |
| `outgrown` | (T, 2) float64 | per atom | those in clusters that became larger than `largest` |
| `negative_share` | (T,) float64 | | the part of the immobile clusters whose number is negative, an error of too wide classes |
| `vacancies`, `interstitials`, `volume` | | | the input |

Its methods compute what an experiment measures. `kind` is `"vacancies"` or `"interstitials"`, and
`minimum` is the smallest size counted. Use the size that a microscope can just see for it:

| Method | Returns | Unit |
|---|---|---|
| `density(kind, minimum=1)` | (T,) float64, clusters in a volume | 1/Å³ |
| `mean_radius(kind, minimum=2)` | (T,) float64, NaN without clusters | Å |
| `swelling(minimum=2)` | (T,) float64, the volume of the voids over that of the crystal | |
| `distribution(kind, index=-1)` | two (K,) float64: the radii, and the clusters per volume and per Å of radius at `times[index]` | Å, 1/Å⁴ |

## Errors

`InvalidParameter` is raised for values outside the tables above, and when

- `production` leaves different numbers of vacancies and interstitials, by more than 0.1 %, under
  irradiation;
- the energy of a mobile cluster is not positive, so that the crystal would fill with them;
- `law` does not return a finite energy for each size;
- `initial` is a result with other classes of sizes.

`CalculationFailed` is raised when

- more than 0.1 % of the content of the clusters outgrew `largest`. Increase it, which costs little;
- a stage needs more than 200 000 steps, or the steps become too small. The message says which time
  was reached. Usually two energies make a cluster that falls apart at once.

A warning appears when more than 0.5 % of the clusters have a negative number. Then reduce
`group_width`.

## What the method leaves out

- **Places.** Every cluster meets the mean concentration of the others. The close pairs that an
  electron makes, and the crowded center of a cascade, recombine more than that. Anneal the cascade
  first with [object kinetic Monte Carlo](object-monte-carlo.md#from-a-cascade-to-cluster-dynamics),
  and use the clusters that are left. Concentrations do not depend on the depth below a surface either.
- **Small volumes.** The numbers are averages. If the volume you think of contains less than about
  one cluster, chance decides, and you need [object kinetic Monte Carlo](object-monte-carlo.md).
- **Gliding loops.** All mobile clusters diffuse in three dimensions. Loops that glide along a line
  react at other rates.
- **Large clusters that meet.** Two immobile voids or loops never join, and the dislocation density
  does not change.
- **Solutes, helium and stress.** You can change a barrier to describe traps, but there is no second
  element. How solutes order and precipitate by vacancies follows from the [kinetic Monte Carlo of a
  vacancy](vacancy-monte-carlo.md).
- **Crowded voids.** When voids are dense, each one absorbs a little more than it would alone. In the
  example at 100 dpa this lowers the density of voids by at most about 27 %, raises their diameter by
  at most about 9 % and lowers the swelling by at most about 7 %. Below 0.1 dpa the effect is smaller than 5 %.

## The method

Sizes have a sign here: x = n for n interstitials, x = −n for n vacancies, and x = 0 for the perfect
crystal. \(c_x\) is the number of clusters per atom, with \(c_0 = 1\), and \(F_x\) their formation
energy. Every reaction of a mobile cluster m with a cluster x has the rate

\[
R = \frac{K}{\Omega}\left[c_m c_x - c_{m+x}\,
e^{-(F_m + F_x - F_{m+x})/k_\mathrm{B}T}\right]\frac{1}{1+\delta_{mx}},
\]

where Ω is the volume of an atom. The first term is the meeting of two clusters and the second the
emission of m from the larger one. Recombination, growth, shrinkage and the formation of a pair
all follow from this one formula. As a result, without irradiation every concentration goes to the
equilibrium \(e^{-F_x/k_\mathrm{B}T}\) if there are dislocations or surfaces.

The rate constant K adds the diffusion of both partners:

\[
K = 4\pi\,\left[D_m\,Z\,C(x; m) + D_x\,Z\,C(m; x)\right],\qquad D = D_0\,e^{-E/k_\mathrm{B}T},
\]

with the `efficiency` Z of the cluster that absorbs. C is the radius of a sphere that would absorb
as much. For a round cluster it is the sum of the two radii and `contact`. For a loop MDAPY uses a
ring with the radius of the loop, whose thickness is the radius of the mobile cluster plus
`contact`.

### The efficiency of dislocations { #the-efficiency-of-dislocations }

A dislocation that captures a defect at the distance \(r\), in a crystal with the density ρ of
dislocations, has the efficiency

\[
Z = \frac{2\pi\,(1-h^2)}{\ln(1/h) - 3/4 + h^2(4-h^2)/4},\qquad h = r\sqrt{\pi\rho}.
\]

Interstitials distort the crystal more and are captured from farther away than vacancies. This
difference makes voids grow, so the swelling depends on it strongly.

### Foils and grains

The surfaces of a foil and the boundary of a grain absorb \(D k^2 c\) in a second, where c is the
**mean** concentration in the body. When nothing else absorbs the defects, a foil of the thickness l
has \(k^2 = 12/l^2\), and a grain of the diameter d has \(k^2 = 60/d^2\), or \(15/R^2\) with its radius.
When clusters and dislocations absorb them too, the concentration is flatter inside and \(k^2\) is
larger. MDAPY computes this at every moment. You may also find \(8/l^2\) and \(6/R^2\). These belong to the
**largest** concentration, in the middle of the body, and must not be used with the mean.

Recombination uses the product of two mean concentrations. When the surface is the only thing that
absorbs defects, this is too small by a factor of up to 1.2 in a foil and 1.43 in a grain.

### Large sizes and steps in time

The single sizes up to 16 have an equation each, or more when larger clusters move. Above that, sizes
form classes whose width is `group_width` times the size. Each class has two unknowns, the number of
clusters and their mean size. This is the grouping of [Golubov et
al. (2001)](../reference/references.md#golubov2001), extended to mobile clusters of any size. It
keeps the number of vacancies and interstitials exactly. Under irradiation the width hardly matters.
When large clusters grow at the expense of small ones during annealing, keep the width at 0.03 or
below.

The time advances with RODAS4, an implicit method of order 4 that chooses its steps by `tolerance`.
[Jourdan et al. (2014)](../reference/references.md#jourdan2014) describe the equations and how to
solve them for many sizes.

The tests of MDAPY compare the rates with a program that writes out each reaction, and its solution
with another method of integration. They also compare with exact solutions for clusters that
coagulate and grow, with the laws by which voids and loops coarsen, with diffusion to foils and
grains on a grid, and with runs in which every size has its own equation.

## References

- [Kohnert, Wirth and Capolungo (2018)](../reference/references.md#kohnert2018), a review of the method
- [Golubov et al. (2001)](../reference/references.md#golubov2001), classes with two unknowns
- [Jourdan et al. (2014)](../reference/references.md#jourdan2014), efficient solution with mobile clusters
