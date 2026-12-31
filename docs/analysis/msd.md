# Mean squared displacement

The mean squared displacement (MSD) tells how far the atoms of a trajectory move in a
given time. In a solid it soon stops growing, because the atoms vibrate about their sites.
In a liquid it grows linearly with the time, and the slope gives the diffusion
coefficient. In MDAPY it is the class `MeanSquaredDisplacement`:

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import MeanSquaredDisplacement

# 100 frames of 50 atoms on a random walk in a 10 Å box, positions wrapped
rng = np.random.default_rng(0)
box = mp.Box(10.0)
walk = np.cumsum(rng.normal(scale=0.1, size=(100, 50, 3)), axis=0)
frames = [mp.System(box.wrap(x)[0], box, elements="Ar") for x in walk]

result = MeanSquaredDisplacement().compute(frames)  # or a Trajectory
result.lag, result.msd  # lag in frames, MSD in Å²
dt = 0.1  # ps between frames
slope = np.polyfit(result.lag[1:50] * dt, result.msd[1:50], 1)[0]
diffusion = slope / 6  # Å²/ps, about 0.05
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    plot.msd(result, timestep=dt, ax=ax, fit=(1, 50))
    plot.save(fig, "images/msd", formats=("png",))
```

![Mean squared displacement](images/msd.png)

*The mean squared displacement of the random walk grows linearly with the time. The legend
gives the diffusion coefficient, which is the slope of the fitted line divided by 6.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `window` | bool | `True` | | `True`: average over every time origin; `False`: measure from the first frame only |
| `unwrap` | bool | `True` | | `True`: follow the atoms through the periodic boundaries; `False`: take the positions as they are, already unwrapped |

`compute(frames)` takes a sequence of systems with the same atoms in every frame, such as
a list or a [`Trajectory`](../structures/trajectory.md).

**Order of the atoms.** If the first frame has an `id` column, as a LAMMPS dump has, every
frame needs one. The atoms are then matched by their ids, so each frame may list them in
another order. Without ids, the atoms must be in the same order in every frame.

**Atoms that cross a periodic boundary.** With `unwrap=True`, MDAPY follows each atom from
frame to frame through the periodic boundaries:

- If two consecutive frames both have image flags, it uses them. They are the `image`
  column, or `ix iy iz` in a LAMMPS dump.
- Otherwise it takes the periodic image that is nearest to the position in the previous
  frame. Every atom must then move less than half the box between two frames.

With `unwrap=False`, MDAPY uses the positions as they are. Choose this for positions that
are already unwrapped. A LAMMPS dump with `xu yu zu` does not need it, because MDAPY gives its
frames [image flags of zero](../reference/formats/lammps-dump.md#columns).

**Boxes that change.** The box may change from frame to frame. With image flags, the
unwrapped position of an atom is its position plus its flags times the box vectors of that
frame, as in LAMMPS and OVITO. An atom that has crossed the box several times therefore
moves by that many times the change of the box, even if it does not diffuse.

**Diffusion in a small box.** A periodic box slows the diffusion in a liquid, by 10 % or more
for a few hundred atoms. The [viscosity](../properties/viscosity.md#diffusion) of the liquid
gives the correction.

## From molecular dynamics

The frames of [`MolecularDynamics`](../simulation/records.md) have the `image` column,
which counts how often each atom has crossed the box. The count goes on from the image
flags of the system that the run began with. This holds for runs in MDAPY, on the GPU and
in LAMMPS. The atoms are therefore followed exactly, however far they move between two
frames. Only in LAMMPS is there a limit: between two rows of `thermo`, an atom may cross the
box at most 511 times.

```python
from mdapy.build import build_crystal
from mdapy.calculators import LennardJones
from mdapy.simulation import MolecularDynamics

liquid = build_crystal("fcc", 5.26, elements="Ar", repeat=(3, 3, 3))
argon = LennardJones((0.0104, 3.40), 8.0)
with MolecularDynamics(liquid, argon, timestep=0.005) as md:
    md.velocities(600, seed=1)
    md.run(2000, save_every=50, ensemble="nvt", temperature=600)
    result = MeanSquaredDisplacement().compute(md.frames)  # lag in frames of 0.25 ps
```

[`mdapy.io.write`](../structures/io.md) keeps the `image` column in extended XYZ files, in
LAMMPS dumps (as `ix iy iz`) and in MDAPY's own format. You can therefore write the frames
of a long run to a file with [`iterate`](../simulation/records.md#frames-in-files) and
read them back with [`read_trajectory`](../structures/trajectory.md). The displacement is
the same.

## Results

`compute` returns a `DisplacementResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `lag` | (T,) int64 | the lag $m$ in frames, from 0 to T − 1; the lag time is $m$ times the time between frames |
| `msd` | (T,) float64 | the mean squared displacement in Å² for each lag |
| `components` | (T, 3) float64 | its x, y and z parts in Å² |

## Errors

`compute` raises `InvalidParameter`

- when there are no frames, or the frames have no atoms;
- when the frames have different numbers of atoms;
- when the first frame has repeated ids;
- when the first frame has ids and a later frame has none, or has other ids.

## Definition

Let $\mathbf r_i(k)$ be the unwrapped position of atom $i$ in frame $k$, for $N$ atoms and
$T$ frames. With `window=True`, the mean squared displacement is averaged over every time
origin:

$$
\text{MSD}(m) = \frac{1}{N} \sum_i \frac{1}{T - m} \sum_{k=0}^{T-m-1}
\lvert \mathbf r_i(k + m) - \mathbf r_i(k) \rvert^2 ,
$$

MDAPY computes it with fast Fourier transforms, as described by [Calandrini et al.
(2011)](../reference/references.md#calandrini2011). With `window=False`, it is measured
from the first frame only:

$$
\text{MSD}(m) = \frac{1}{N} \sum_i \lvert \mathbf r_i(m) - \mathbf r_i(0) \rvert^2 .
$$

The average over every origin is smoother. The largest lags have few origins, however:
there are $T - m$ of them for the lag $m$, and only one for $m = T - 1$. Do not use these
lags for a fit.

For atoms that diffuse with the coefficient $D$, the mean squared displacement tends to
$6 D t$ at long times $t$, and each of its three components tends to $2 D t$.

!!! quote "Please cite"
    With `window=True`, [Calandrini et al. (2011)](../reference/references.md#calandrini2011).

## See also

- The [self Van Hove function](van-hove.md) shows the distribution of the displacements
  behind the mean.
- LAMMPS [`compute msd`](https://docs.lammps.org/compute_msd.html) gives the same as
  `window=False`.
- In OVITO, use [Calculate
  displacements](https://docs.ovito.org/reference/pipelines/modifiers/displacement_vectors.html)
  after [Unwrap
  trajectories](https://docs.ovito.org/reference/pipelines/modifiers/unwrap_trajectories.html).
