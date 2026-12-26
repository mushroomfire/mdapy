# Self Van Hove function

The self Van Hove function is the distribution of the distances that atoms move in a given
time. The [mean squared displacement](msd.md) is only one average over this distribution.
The full distribution also shows whether all atoms diffuse a little, or whether a few jump
while the others stay in place, as in a supercooled liquid or a glass. The non-Gaussian
parameter measures this difference with one number.

In MDAPY it is the class `SelfVanHove`. The example analyzes liquid argon at 90 K, near
its melting point:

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

*Displacements in liquid argon. a: The distribution after three times. The dashed lines
show Gaussian motion with the same mean squared displacement. Compared with it, after 2 ps
more atoms are still near their start, and more atoms have moved far. b: The non-Gaussian
parameter is 0 while the atoms fly freely. It is highest at about 2 ps, when some atoms
have left the cage of their neighbors and others have not, and it falls again as all of
them diffuse.*

## Parameters

`SelfVanHove(times, r_max=10.0, bins=200, *, unwrap=True)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `times` | float64 or (T,) float64 | | ps | the times after which the displacements are measured. Each is rounded to the nearest multiple of the time between frames, and times that round to the same multiple count once |
| `r_max` | float64 | `10.0` | Å | the upper end of the bins of the displacement |
| `bins` | int32 | `200` | | the number of bins |
| `unwrap` | bool | `True` | | `True`: follow the atoms through the periodic boundaries, as for the [mean squared displacement](msd.md#parameters); `False`: take the positions as they are, already unwrapped |

`compute(*runs, atoms=None, interval=None, progress=None, cancel=None)` takes the frames
of one run or of several, a selection of the atoms, and the time between frames, as
[`VelocityAutocorrelation`](velocity-autocorrelation.md#parameters) does. The box may
change during the run.

**Length of a run.** Every frame is a time origin. A run must be longer than the longest
time. With ten times that length the tail of the distribution becomes reliable.

**Memory and time.** MDAPY keeps the positions of all frames within the longest time,
which is 0.24 GB for 10,000 atoms and 1000 frames. To use less, select some atoms with
`atoms`, or analyze the long times with frames further apart. For 10,000 atoms the
computation takes about 0.25 ms for each time and frame.

**Drift.** A drift of the whole system counts as a displacement. Conserve the momentum in
the run, as in the example, or remove the drift with [`remove_drift`](drift.md).

## Results

`compute` returns a `SelfVanHoveResult`, here for T times and B bins:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `times` | (T,) float64 | ps | the times in increasing order, as multiples of the time between frames |
| `r` | (B,) float64 | Å | the centers of the bins |
| `density` | (T, B) float64 | 1/Å | the distribution of the displacements, 4πr² G<sub>s</sub>(r, t); its integral is the fraction of the atoms that moved less than `r_max` |
| `msd` | (T,) float64 | Å² | the mean squared displacement, which includes displacements beyond `r_max` |
| `non_gaussian` | (T,) float64 | | the non-Gaussian parameter α₂; NaN where no atom moved |
| `partial_density`, `partial_msd`, `partial_non_gaussian` | dict | | the same quantities for the atoms of each element |
| `num_frames` | int32 | | the number of frames read |

## Errors

The constructor raises `InvalidParameter` when a time, `r_max` or `bins` is not positive.
`compute` raises it

- when there are no frames, or `atoms` selects no atom;
- when a time is shorter than half the time between frames;
- when a run is not longer than the longest time;
- when the frames have no time and you give no `interval`;
- when the frames are not equally spaced in time;
- when the atoms of the runs differ.

## Definition

The self part of the function of [Van Hove (1954)](../reference/references.md#vanhove1954)
and the non-Gaussian parameter of [Rahman (1964)](../reference/references.md#rahman1964)
are

$$
G_s(\mathbf r, t) = \frac 1N \Big\langle \sum_j \delta\big(\mathbf r - \mathbf r_j(t_0 + t) + \mathbf r_j(t_0)\big) \Big\rangle ,
\qquad
\alpha_2(t) = \frac{3 \langle r^4 \rangle}{5 \langle r^2 \rangle^2} - 1 .
$$

$G_s$ is a Gaussian, and α₂ is 0, in three cases: for atoms that move freely, for a
harmonic crystal whose sites are all alike and have cubic symmetry, and for isotropic
diffusion over long times. When a fraction c of the atoms jumps by one distance and the
others stay, α₂ = 3 / (5c) − 1. The Fourier transform of $G_s$ is the self intermediate
scattering function, which is `incoherent_f` of the [dynamic structure
factor](dynamic-structure-factor.md).

## See also

- [Mean squared displacement](msd.md) computes the mean at every time.
- [Dynamic structure factor](dynamic-structure-factor.md) describes the same motion at
  wave vectors, and that of pairs of atoms.
