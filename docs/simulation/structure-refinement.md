# Structures from measured scattering

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md), in one process · not [LAMMPS](in-lammps.md)</p>

X-ray or neutron scattering measures the structure factor of a glass or a liquid, but not where
its atoms are. A simulation knows where the atoms are, but its potential may be wrong and it
cools much faster than the sample did. `refine_structure` combines the two: it runs molecular
dynamics with the potential and adds an energy that grows with the distance between the
scattering of the atoms and the measured curve. The result is a set of structures that agree with
the measurement and have a low energy.

The structures are those of **hybrid reverse Monte Carlo**, which accepts or rejects moves of
single atoms by the same sum of energies. MDAPY samples them with forces instead, as proposed by
[Tóth and Baranyai (2001)](../reference/references.md#toth2001) and used with machine-learned
potentials by [Zarrouk and Caro (2025)](../reference/references.md#zarrouk2025).

## An example { #an-example }

This example has no real measurement. It computes the curves of a Zr–Cu glass that was simulated
with an EAM potential, and uses them as if they had been measured:

```python
import numpy as np
from mdapy.analysis import TotalScattering
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM, LennardJones, MeasuredScattering, ScatteringData
from mdapy.simulation import MolecularDynamics, refine_structure
from mdapy.visualization import plot


def quench(potential, seed):
    # a liquid at 3000 K, and ten frames at 300 K after its quench
    crystal = build_crystal("fcc", 4.16, elements="Cu", repeat=(5, 5, 5))
    alloy = random_alloy(crystal, {"Zr": 0.5, "Cu": 0.5}, seed=seed)  # 500 atoms
    md = MolecularDynamics(alloy, potential, timestep=0.002)
    md.velocities(3000.0, seed=seed)
    options = {"ensemble": "nvt", "thermostat": "langevin", "seed": seed}
    md.run(1500, temperature=3000.0, **options)
    liquid = md.system
    md.run(4000, temperature=(2000.0, 300.0), **options)
    md.run(900, temperature=300.0, save_every=100, **options)
    return liquid, md.frames


def curve(frames, radiation):
    # the mean structure factor of the frames from 0.5 1/Å on, as data
    total = TotalScattering(radiation, 15.0, 300, method="debye", cutoff=40.0)
    found = [total.compute(frame) for frame in frames]
    s = np.mean([f.s for f in found], axis=0)
    return ScatteringData(found[0].q[10:], s[10:], radiation=radiation, error=0.01)


_, sample = quench(EAM.zhou(["Zr", "Cu"]), seed=1)
xray, neutron = curve(sample, "xray"), curve(sample, "neutron")
```

With your own measurement you only need the last step, for example
`ScatteringData(*np.loadtxt("xray.dat").T, radiation="xray", error=0.02)`.

Now suppose that the only potential at hand is a poor one, a Lennard-Jones potential with atoms of
the wrong sizes. It makes the liquid to start from, and then `refine_structure` cools this liquid
three times together with the two curves:

```python
poor = LennardJones({"Zr": (0.35, 2.80), "Cu": (0.35, 2.55)}, 6.5, shift=True)
liquid, without = quench(poor, seed=2)

result = refine_structure(
    liquid,
    poor,
    [xray, neutron],
    weight=0.1,  # eV per atom
    temperature=(2000.0, 300.0),
    steps=3000,
    cutoff=10.0,  # at most half the box
    models=3,
)
result.systems  # the three structures
result.comparison.misfit  # below 1: on average they agree within the error
result.comparison.sets[0].model  # the mean S(q) of the three, for X-rays
```

`MeasuredScattering.compare` also measures how far any other structure is from the data. Here it
shows what the poor potential does alone. Without the data the liquid even crystallizes:

```python
measured = MeasuredScattering([xray, neutron], weight=0.1, cutoff=10.0)
measured.compare(without).misfit  # about 1000
```

The next figure compares the curves and the distances between Zr atoms, and repeats the
refinement with smaller weights:

```python
from mdapy.analysis import RadialDistributionFunction


def zirconium(frames):
    rdf = RadialDistributionFunction(8.0, 100)
    found = [rdf.compute(frame) for frame in frames]
    return found[0].r, np.mean([f.pair("Zr", "Zr") for f in found], axis=0)


energies, misfits = [], []
for weight in (0.001, 0.003, 0.01, 0.03, 0.1):
    scan = refine_structure(
        liquid,
        poor,
        [xray, neutron],
        weight=weight,
        temperature=(2000.0, 300.0),
        steps=2000,
        cutoff=10.0,
        models=1,
    )
    last = scan.records.tail(5)  # at 300 K, nearly
    energies.append(last["energy"].mean() / len(liquid))
    misfits.append(last["misfit"].mean())

with plot.style():
    fig, axes = plot.figure("double", 60, ncols=3)
    plot.scattering_fit(result.comparison.sets[0], ax=axes[0])
    alone = measured.compare(without).sets[0]
    axes[0].plot(alone.q, alone.model, "--", color="#0072b2", label="potential alone")
    axes[0].set_xlim(1, 10)
    axes[0].legend()
    axes[1].plot(*zirconium(sample), color="#000000", label="sample")
    axes[1].plot(*zirconium(result.systems), color="#d55e00", label="with the data")
    axes[1].plot(*zirconium(without), "--", color="#0072b2", label="potential alone")
    axes[1].set_xlabel("r (Å)")
    axes[1].set_ylabel("g(r) of Zr–Zr")
    axes[1].legend()
    axes[2].semilogx(misfits, energies, "o-", color="#d55e00")
    axes[2].set_xlabel("Misfit")
    axes[2].set_ylabel("Energy of the potential (eV/atom)")
    plot.save(fig, "images/structure-refinement", formats=("png",))
```

![S(q) of X-rays, g(r) of Zr–Zr and energy against misfit](images/structure-refinement.png)

*Left: the X-ray structure factor of the sample (points, and smoothed as [explained
below](#the-box-and-the-cutoff)), of the refined structures and of the potential alone. Middle:
the distances between Zr atoms. They were not part of the data, but come close to those of the
sample, while the potential alone gives the sharp peaks of a crystal. Right: energy of the
potential against misfit, one run for each weight, from 0.001 eV per atom on the right to 0.1 on
the left.*

## The measured data { #the-measured-data }

`ScatteringData` takes a total structure factor S(q) that tends to 1 at large q, in the
normalization of Faber and Ziman. [Total scattering](../analysis/total-scattering.md) defines it
and computes it for any structure. The data need

- **an error**, one number or one for each point. It says how well you know the curve, including
  the corrections and the normalization, and not only the counting statistics. For S(q) it is often
  0.01 to 0.03. The errors also decide how much each point and each curve counts.
- **small wave vectors**. A curve should start well before its first peak. MDAPY continues it below
  the first point with the mean of the first three points. If S(q) already changes there, MDAPY
  warns and leaves out the first 2π/`cutoff` of the curve. For a metallic glass with its peak at
  2.65 1/Å this happens when the data start above about 1.95 1/Å.
- **points close together**, at most π/`cutoff` apart, which is 0.21 1/Å for 15 Å.

**Several curves.** Give X-rays and neutrons together whenever you have both, since they weigh the
elements differently. The misfit is the mean over all points of all curves. A curve with twice as
many points therefore counts twice, and splitting one curve into two changes nothing.

**An uncertain normalization.** With `scale=True` and `offset=True` MDAPY compares the data with
a S(q) + b and finds the best a and b in every step. Leave both off if you trust your data: a wrong
density of the simulated box also looks like a wrong scale. `compare` warns when a differs from
1 by more than 5 %.

**A pair distribution function.** If you only have G(r), use `ScatteringData.from_pdf` and say how
it was made. MDAPY then applies the same transform to the structure, and compares up to
1 Å below `cutoff`:

```python
r = np.arange(2.0, 9.0, 0.02)
total = TotalScattering("xray", 15.0, 300, method="debye", cutoff=40.0)
g = np.mean([total.compute(f).transform(r, lorch=True) for f in sample], axis=0)

pdf = ScatteringData.from_pdf(
    r, g, radiation="xray", q_range=(0.0, 15.0), lorch=True, error=0.05
)
MeasuredScattering(pdf, weight=0.1, cutoff=10.0).compare(sample).misfit  # below 1
```

If the instrument had a limited resolution in q, peaks at large r are damped. Give its width as
`q_damp`, and the model is damped in the same way.

## The box and the cutoff { #the-box-and-the-cutoff }

The box must be periodic in every direction, have the density of the sample, and be at least twice
as wide as `cutoff`. The density stays as it is, because S(q) fixes it only weakly.

`cutoff` is the longest distance between two atoms that counts for the scattering. A finite
distance broadens the sharp peaks of S(q). To compare like with like, MDAPY smooths the
measured curve in exactly the same way. This is why `smoothed` and not `measured` is the
curve to compare with the model in the results. In a Zr–Cu–Al glass the first peak is 3.84 high. Seen with
pairs up to 10, 15 and 20 Å it is 2.44, 2.92 and 3.21 high. The structure beyond `cutoff` comes from
the potential alone. The computing time grows with the third power of `cutoff`.

The last 2π/`cutoff` of a measured S(q) is not compared, because the smoothing of these points would
need data beyond the end.

## Choosing the weight { #choosing-the-weight }

`weight` is the only parameter that has no natural value. It says how many eV per atom the potential
may lose for a better fit. Run several weights, each ten times the last, and plot the energy
against the misfit as above. A good weight is where the misfit is near 1, or where it
hardly falls any more while the energy goes on rising. Beyond this point the structure fits the noise of the
data.

The next table shows such a scan for a metallic glass. The "measured" curves came from a simulated
Zr<sub>50</sub>Cu<sub>45</sub>Al<sub>5</sub> glass of 2048 atoms. The potential of the refinement was
deliberately wrong: it took copper for nickel. Each row is a single run of 8 ps from 1500 to 300 K
with a cutoff of 12 Å and an error of 0.02, averaged over 8 frames. Differences of a few meV and
of 0.01 between rows can be chance.

| Potential | `weight` (eV) | Energy (eV/atom) | S(q), X-rays | S(q), neutrons | Zr–Zr | Zr–Cu | Cu–Cu | Zr–Al | Cu–Al |
|---|---|---|---|---|---|---|---|---|---|
| wrong | no data | −5.7463 | 0.045 | 0.043 | 0.113 | 0.133 | 0.113 | 0.108 | 0.111 |
| wrong | 0.001 | −5.7510 | 0.030 | 0.029 | 0.108 | 0.105 | 0.092 | 0.102 | 0.121 |
| wrong | 0.01 | −5.7474 | 0.009 | 0.009 | 0.055 | 0.066 | 0.076 | 0.101 | 0.104 |
| wrong | 0.1 | −5.7442 | 0.0025 | 0.0018 | 0.042 | 0.050 | 0.073 | 0.118 | 0.121 |
| wrong | 1 | −5.7402 | 0.0006 | 0.0008 | 0.040 | 0.045 | 0.065 | 0.105 | 0.104 |
| wrong, X-rays only | 0.01 | −5.7469 | 0.009 | 0.010 | 0.047 | 0.060 | 0.077 | 0.094 | 0.093 |
| right | no data | | 0.018 | 0.018 | 0.044 | 0.061 | 0.055 | 0.088 | 0.107 |

*Root mean square difference from the sample, of S(q) and of g(r) for five pairs of elements.*

The data bring the distances between Zr and Cu atoms as close to the sample as the right
potential does, and this costs at most a few meV per atom. They do nothing for the pairs with Al,
which is rare and light and hardly scatters. **A good fit does not show that every distance is right.**

If the start is far from the data and the weight is large, the forces of the first steps are too
strong and the run breaks down. `refine_structure` then raises `CalculationFailed`. Use a smaller
weight first, and start the next refinement from its result.

In papers on hybrid reverse Monte Carlo the sum of the energy over $k_\mathrm{B} T$ and of half of
χ² decides about a move. This corresponds to `weight` = $k_\mathrm{B} T M / N$, with $M$ data points
and $N$ atoms. At 1500 K, 222 points and 2048 atoms it is 0.014 eV.

## How far to trust the structures { #how-far-to-trust-the-structures }

Many structures have the same S(q), so a single refined structure proves little.

- Start from a liquid made with the potential, and never from atoms at random places.
- Make several models, five by default, and compute what you want to know for each of them. What
  differs between the models is not fixed by the data.
- Cool the same liquid without data, too. What does not change came from the potential.
- At the end, continue for a short time with the potential alone. If the structure moves away from
  the data, the potential and the data contradict each other.
- If you have two measurements, fit one of them and predict the other.

## In your own simulation { #in-your-own-simulation }

`refine_structure` is a short loop around `MeasuredScattering`, which is a calculator like any other.
Add it to a potential with an [`Overlay`](potentials/overlay.md) to use it with other ensembles,
[controls](controls.md) or [minimization](minimize.md):

```python
from mdapy.calculators import Overlay
from mdapy.simulation import minimize

both = Overlay([poor, MeasuredScattering([xray, neutron], weight=0.1, cutoff=10.0)])
md = MolecularDynamics(result.systems[0], both, timestep=0.002)
md.run(200, ensemble="nvt", temperature=300.0)
relaxed = minimize(md.system, both, max_force=0.05).system
```

The virial is complete, so a [barostat](ensembles.md) works as well. Neither the LAMMPS engine nor a
[run on many processes](processes.md) takes measured data.

## On the GPU { #on-the-gpu }

Give `refine_structure` a potential with `device="cuda"`, and the whole run moves to an NVIDIA or AMD GPU,
the scattering included. In an `Overlay` of your own, both parts need the device:

<!-- skip-test -->
```python
potential = EAM.zhou(["Zr", "Cu"], device="cuda")
measured = MeasuredScattering([xray, neutron], weight=0.1, device="cuda")
both = Overlay([potential, measured])
```

The potential must be one that an [`Overlay` takes on the GPU](potentials/overlay.md#how-it-acts), and it
must name its elements. `LennardJones({"Cu": (0.4, 2.3)}, 4.0)` does, `LennardJones((0.4, 2.3), 4.0)`
does not. MIRAP cannot be used there yet.

The time of a step in ms for a Zr-Cu-Al glass with an EAM potential, two curves of 291 points and a cutoff
of 15 Å, on 6 threads of a Xeon E5-2698 v4 and on an NVIDIA V100 in mixed precision. In double precision the
V100 takes about 1.1 to 1.2 times as long with the data.

| Atoms | Processor, EAM alone | Processor, with the data | V100, EAM alone | V100, with the data |
|---|---|---|---|---|
| 10,976 | 18.4 | 86.4 | 0.44 | 2.56 |
| 87,808 | 157 | 720 | 0.88 | 15.8 |
| 351,232 | | | 3.57 | 63.3 |

## Parameters { #parameters }

`refine_structure(system, potential, data, *, weight, temperature, steps, timestep=0.002, cutoff=15.0, models=5, record_every=100, seed=0, log=None, progress=None, cancel=None)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the atoms to start from, with an `element` column |
| `potential` | `Calculator` | | | the potential, on the processor or [on the GPU](#on-the-gpu) |
| `data` | `ScatteringData` or a sequence | | | the measured curves |
| `weight` | float64 | | eV/atom | the [weight](#choosing-the-weight) of the data, positive |
| `temperature` | float64 or (float64, float64) | | K | one temperature, or the first and the last: then a tenth of the steps at the first, and even cooling in the others |
| `steps` | int64 | | | steps of each model, at least 10 |
| `timestep` | float64 | 0.002 | ps | the time step |
| `cutoff` | float64 | 15.0 | Å | the longest distance that counts for the scattering |
| `models` | int32 | 5 | | the number of models, each from other velocities |
| `record_every` | int64 | 100 | | steps between two records |
| `seed` | int64 | 0 | | seed of the velocities and of the Langevin thermostat |
| `log` | str, path or stream | `None` | | where the records are also written; a file is overwritten |
| `progress`, `cancel` | | `None` | | see [Progress and cancellation](../structures/parallelism.md) |

`MeasuredScattering(data, weight, cutoff=15.0, *, device="cpu", precision=None)` takes the same three
parameters. Here `weight` may be 0, to compare only. `device` and `precision` are those of the
[potentials on the GPU](gpu.md#potentials).

`ScatteringData(q, s, *, radiation, error, weights=None, scale=False, offset=False, q_damp=None)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `q` | (M,) float64 | | 1/Å | the wave vectors, increasing; for X-rays at most 75.4 |
| `s` | (M,) float64 | | | the total structure factor |
| `radiation` | str | | | `"xray"` or `"neutron"` |
| `error` | float64 or (M,) float64 | | | the standard error of `s` |
| `weights` | dict | `None` | | scattering lengths or form factors that replace those of some elements, as for [total scattering](../analysis/total-scattering.md) |
| `scale`, `offset` | bool | `False` | | whether to fit a factor and a constant |
| `q_damp` | float64 | `None` | 1/Å | width of the resolution of the instrument: the pairs at r are damped by exp(−(r `q_damp`)²/2) |

`ScatteringData.from_pdf(r, g, *, radiation, q_range, error, lorch=False, weights=None, scale=False, q_damp=None)`
takes G(r) = 4πρr(g(r) − 1) in 1/Å² and its distances in Å. `q_range` is the smallest and the largest
q of the transform that made it, and `lorch` tells whether the transform used the function of Lorch.

## Results { #results }

`refine_structure` returns a `StructureRefinementResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `systems` | tuple of `System` | the models at the end of their runs |
| `comparison` | `ScatteringComparison` | the data beside the mean of the models |
| `records` | `polars.DataFrame` | every `record_every` steps of each model: `model`, `step`, `temperature` (K), `energy` of the potential alone (eV), `misfit`, and `misfit_0`, `misfit_1`, ... for each curve |

`MeasuredScattering.compare` takes one structure or several and returns a `ScatteringComparison`:

| Attribute | Type | Meaning |
|---|---|---|
| `misfit` | float64 | the mean over all points of the squared difference between data and mean structure, divided by the squared error |
| `energies` | (frames,) float64 | the energy in eV that the data add to each structure |
| `sets` | tuple | one `FittedScattering` for each curve |

Each `FittedScattering` contains only the points that are compared:

| Attribute | Type | Meaning |
|---|---|---|
| `q` or `r` | (M,) float64 | the wave vectors in 1/Å of an S(q) or the distances in Å of a G(r); the other one is `None` |
| `measured` | (M,) float64 | the data as given |
| `smoothed` | (M,) float64 | the data as the model is compared with them |
| `model` | (M,) float64 | the mean over the structures, times `scale` plus `offset` |
| `scatter` | (M,) float64 | the standard deviation among the structures |
| `scale`, `offset` | float64 | the fitted factor and constant, or 1 and 0 |
| `misfit` | float64 | the misfit of this curve |

`mdapy.visualization.plot.scattering_fit` draws one of them.

## Errors { #errors }

`InvalidParameter` is raised when a parameter is out of range, when the box is not periodic
in every direction or is narrower than twice `cutoff`, when the points of S(q) are too far apart, when fewer than
10 points can be compared, and when a potential on the GPU cannot be added to the data. `MissingProperty` is raised when
the system has no elements. `CalculationFailed` is raised when a fitted scale is not positive, which
means that the structure does not resemble the data at all, and when a run breaks down.

## The method { #the-method }

**The energy.** For $N$ atoms and the $M$ points $D_i$ of all curves, with the errors $\sigma_i$ and the
`weight` $w$,

$$
U = \frac{w N}{2 M} \sum_{i=1}^{M} \frac{\left( a S_i + b - D_i \right)^2}{\sigma_i^2} .
$$

$U$ is proportional to the number of atoms, so a larger box needs no other weight. At the temperature $T$
the simulation visits structures with the probability $\exp(-(E + U) / k_\mathrm{B} T)$, where $E$ is
the energy of the potential.

**The structure factor** is the sum over the pairs of atoms closer than the cutoff $R$, with the
scattering $w_i$ of their elements,

$$
S(q) = 1 + \frac{2}{N \langle w \rangle^2} \sum_{i<j} w_i w_j \, j(q, r_{ij})
- 4 \pi \rho \int_0^R r^2 j(q, r) \, \mathrm{d}r , \qquad
j(q, r) = \frac{\sin qr}{qr} \, \frac{\sin(\pi r / R)}{\pi r / R} .
$$

This is the Debye method of [total scattering](../analysis/total-scattering.md). The last factor of $j$
removes the ripples that the cut at $R$ would make. The measured curve gets the same factor: it is
transformed to distances, multiplied by the factor and transformed back. For a G(r) pairs count fully up to $R$ − 1 Å
and fade out from there to $R$.

**The forces.** The derivative of $U$ with the distance of a pair depends on the distance and on the two
elements only. The data therefore act as a pair potential, which MDAPY computes anew in every
step. The pairs are counted on cubic B-splines and the forces come from the same splines, so they are the
exact derivatives of $U$. The best $a$ and $b$ make $U$ a minimum, so they add nothing to the forces.

!!! quote "Please cite"
    [Tóth and Baranyai (2001)](../reference/references.md#toth2001) and
    [Zarrouk and Caro (2025)](../reference/references.md#zarrouk2025).
