# Self Van Hove function

`SelfVanHove` gives how far the atoms of a trajectory go in given times: the distribution of
their displacements, where the [mean squared displacement](msd.md) is only its mean. It tells atoms
that all diffuse a little from a few that jump while the others stay, as in a supercooled liquid or a
glass, and the non-Gaussian parameter puts a number on the difference.

Liquid argon at 90 K, near its melting point:

```python
import numpy as np

from mdapy.analysis import SelfVanHove
from mdapy.build import build_crystal
from mdapy.calculators import LennardJones
from mdapy.simulation import MolecularDynamics

liquid = build_crystal("fcc", 5.75, elements="Ar", repeat=(5, 5, 5))  # 500 atoms
argon = LennardJones((0.0104, 3.40), 8.5)
with MolecularDynamics(liquid, argon, timestep=0.005) as md:
    md.velocities(400, seed=1)
    md.run(
        2000,
        ensemble="nvt",
        temperature=90,
        thermostat="langevin",
        keep_momentum=True,  # the liquid must not drift
        seed=1,
    )
    frames = list(md.iterate(12000, save_every=10))  # 60 ps, every 0.05 ps

few = SelfVanHove([0.5, 2, 8], r_max=6).compute(frames)
few.r, few.density  # Å, and (times, distances) in 1/Å

many = SelfVanHove(np.geomspace(0.05, 20, 16)).compute(frames)
many.times, many.non_gaussian
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    plot.van_hove(few, ax=a, gaussian=True)
    b.semilogx(many.times, many.non_gaussian, "o-")
    b.axhline(0, color="0.75", lw=0.5)
    b.set(xlabel="time (ps)", ylabel="non-Gaussian parameter")
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/van-hove", formats=("png",))
```

![The distribution of the displacements of the atoms of liquid argon after three times, and the non-Gaussian parameter against time](images/van-hove.png)

*a: After 2 ps more atoms than in a Gaussian motion of the same mean squared displacement
(dashed) are still near their start, and more have gone far. b: The non-Gaussian parameter is 0 while
the atoms fly freely, highest at about 2 ps, when some have left the cage of their neighbors and others
have not, and falls again as all of them diffuse.*

## Parameters

`SelfVanHove(times, r_max=10.0, bins=200, *, unwrap=True)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `times` | float64 or (T,) float64 | | ps | the times, each taken to the nearest multiple of the time between frames; those that fall on the same one count once |
| `r_max` | float64 | `10.0` | Å | the largest displacement of the bins |
| `bins` | int32 | `200` | | the number of bins |
| `unwrap` | bool | `True` | | follow the atoms through the periodic boundaries, as for the [mean squared displacement](msd.md#parameters), or take the positions as they are, already unwrapped |

`compute(*runs, atoms=None, interval=None, progress=None, cancel=None)` takes the frames of a run or of
several, some of the atoms, and the time between frames, as
[`VelocityAutocorrelation`](velocity-autocorrelation.md#parameters) does. The box may change. Every
frame is a time origin. A run must be longer than the longest time; ten times that gives a tail
worth reading.

The positions of as many frames as the longest time holds are kept: 0.24 GB for 10,000 atoms and
1000 frames. For more, take some atoms with `atoms`, or the frames of the long times further apart.
Ten thousand atoms take about 0.25 ms for each time and frame.

## Results

A `SelfVanHoveResult`, for T times and B bins:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `times` | (T,) float64 | ps | the times, the shortest first, multiples of that between frames |
| `r` | (B,) float64 | Å | the middles of the bins |
| `density` | (T, B) float64 | 1/Å | the distribution of the displacements, 4πr² G<sub>s</sub>(r, t); its integral is the fraction of the atoms that went less than `r_max` |
| `msd` | (T,) float64 | Å² | the mean squared displacement, of any length |
| `non_gaussian` | (T,) float64 | | the non-Gaussian parameter α₂; NaN where no atom moved |
| `partial_density`, `partial_msd`, `partial_non_gaussian` | dict | | those of the atoms of each element |
| `num_frames` | int32 | | the frames read |

A drift of the whole system counts as a displacement: keep the momentum in the run, as above, or
take the drift out with [`remove_drift`](drift.md).

## Errors

| Raised | When |
|---|---|
| `InvalidParameter` | a time, `r_max` or `bins` is not positive; a time is shorter than half that between frames; a run is not longer than the longest time; there are no frames or atoms; the frames have no time and no `interval` is given, or are not equally apart; the runs have other atoms |
| `Cancelled` | the calculation was cancelled |

## Definition

The self part of the function of [Van Hove (1954)](../reference/references.md#vanhove1954) and the
non-Gaussian parameter of [Rahman (1964)](../reference/references.md#rahman1964) are

$$
G_s(\mathbf r, t) = \frac 1N \Big\langle \sum_j \delta\big(\mathbf r - \mathbf r_j(t_0 + t) + \mathbf r_j(t_0)\big) \Big\rangle ,
\qquad
\alpha_2(t) = \frac{3 \langle r^4 \rangle}{5 \langle r^2 \rangle^2} - 1 .
$$

For atoms that move freely, for a harmonic crystal whose sites are all alike and of cubic symmetry, and for isotropic
diffusion over long times
$G_s$ is a Gaussian and α₂ is 0. When a fraction c of the atoms jumps by one distance and the others
stay, α₂ = 3 / (5c) − 1. The Fourier transform of $G_s$ is the self intermediate scattering function,
`incoherent_f` of the [dynamic structure factor](dynamic-structure-factor.md).

## See also

- [Mean squared displacement](msd.md): the mean, at every time.
- [Dynamic structure factor](dynamic-structure-factor.md): the same at wave vectors, and of pairs of atoms.
