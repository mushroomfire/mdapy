# Velocity autocorrelation and vibrational density of states

`VelocityAutocorrelation` follows how the velocities of the atoms of a trajectory lose
their memory. From it come the vibrational density of states at the temperature of the
run, of all the atoms and of each element, and the diffusion coefficient.

Aluminium at 300 K, in four independent runs, beside the
[phonons](../properties/phonons.md) of the crystal at rest:

```python
import numpy as np

from mdapy.analysis import VelocityAutocorrelation
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import phonons, primitive_cell
from mdapy.simulation import MolecularDynamics

potential = EAM.zhou(["Al"])
crystal = build_crystal("fcc", 4.07, elements="Al", repeat=(8, 8, 8))  # 2048 atoms

runs = []
for seed in (1, 2, 3, 4):
    with MolecularDynamics(crystal, potential, timestep=0.002) as md:
        md.velocities(300, seed=seed)
        md.run(
            1000,
            ensemble="nvt",
            temperature=300,
            thermostat="langevin",
            keep_momentum=True,
            seed=seed,
        )  # a thermostat sets the temperature, then none disturbs the motion
        runs.append(list(md.iterate(2500, save_every=10)))  # 5 ps, every 0.02 ps

result = VelocityAutocorrelation(resolution=0.5).compute(*runs)
result.frequencies, result.dos  # THz, 1/THz per atom
result.temperature  # K

cell = primitive_cell(build_crystal("fcc", 4.07, elements="Al"))
width = 0.5 / np.sqrt(8 * np.log(2))  # the same broadening
rest = phonons(cell, potential).dos(20, frequencies=result.frequencies, sigma=width)
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    plot.velocity_autocorrelation(result, ax=a)
    a.set_xlim(0, 2)
    plot.vibrational_dos(result, ax=b)
    b.plot(rest.frequencies, rest.dos, "k--", lw=0.8, label="phonons, at rest")
    b.set_xlim(0, 12)
    b.legend()
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/velocity-autocorrelation", formats=("png",))
```

![The velocity autocorrelation of aluminium at 300 K, and its vibrational density of states beside that of its phonons](images/velocity-autocorrelation.png)

*a: The velocities turn back within 0.1 ps, as atoms in a crystal do; after 0.6 ps a
twentieth of the correlation is left. b: The density of states of the moving atoms has the two
peaks of the phonons at rest, lower and wider, as the vibrations at 300 K have a finite life.*

## Diffusion in a liquid

A third of the integral of the correlation tends to the diffusion coefficient. Liquid
argon, with the [mean squared displacement](msd.md) of the same frames:

```python
from mdapy.analysis import MeanSquaredDisplacement
from mdapy.calculators import LennardJones

liquid = build_crystal("fcc", 5.70, elements="Ar", repeat=(5, 5, 5))
argon = LennardJones((0.0104, 3.40), 8.5)
with MolecularDynamics(liquid, argon, timestep=0.005) as md:
    md.velocities(300, seed=1)
    md.run(
        2000,
        ensemble="nvt",
        temperature=120,
        thermostat="langevin",
        keep_momentum=True,  # the liquid must not drift
        seed=1,
    )
    frames = list(md.iterate(12000, save_every=8))  # 60 ps, every 0.04 ps

flow = VelocityAutocorrelation(resolution=0.5).compute(frames)
msd = MeanSquaredDisplacement().compute(frames)
slope = (msd.msd[200] - msd.msd[50]) / (150 * 0.04) / 6  # Å²/ps

flow.diffusion[-1], flow.diffusion_error[-1], slope
```

```python
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(flow.times, flow.diffusion, label="velocities")
    ax.fill_between(
        flow.times,
        flow.diffusion - flow.diffusion_error,
        flow.diffusion + flow.diffusion_error,
        alpha=0.3,
        lw=0,
    )
    ax.axhline(slope, color="k", ls="--", lw=0.8, label="slope of the MSD / 6")
    ax.set(xlabel="time (ps)", ylabel="D (Å²/ps)", ylim=(0, None))
    ax.legend()
    plot.save(fig, "images/velocity-diffusion", formats=("png",))
```

![The integral of the velocity autocorrelation of liquid argon, which levels off at the diffusion coefficient of the mean squared displacement](images/velocity-diffusion.png)

*Take the value where the curve is level: before it the integral still grows, and long
after it adds only noise. Here it gives 0.272 ± 0.005 Å²/ps at 3 ps, and the mean squared
displacement 0.276. The band is the standard error.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `resolution` | float64 | `0.2` | THz | the full width at half maximum of the Gaussian that broadens the density of states; the correlation reaches lags of 1.5 / `resolution`, 7.5 ps for 0.2 THz |

`compute(*runs, atoms=None, interval=None, progress=None, cancel=None)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `*runs` | iterables of `System` | | | the frames of a run: a list, a [`Trajectory`](../structures/trajectory.md), or [`iterate`](../simulation/records.md) of a run as it goes; or several independent runs of the same atoms. Each frame has `velocities`, and an `element` or a `mass` |
| `atoms` | (N,) bool or (M,) int64 | all | | the atoms to take, a mask or indices of the first frame of each run |
| `interval` | float64 | | ps | the time between frames; by default that of `info["time"]`, which MDAPY's dynamics writes. A LAMMPS dump has none: give it |
| `progress` | callable | | | called as `progress(done, total)` with the frames read, total 0 when unknown |
| `cancel` | `CancelToken` | | | stops the calculation |

The atoms are matched by the `id` column where the first frame has one. The box may change.

- **Time between frames.** The highest frequency is half the number of frames in a ps, and
  a faster motion shows at a false, lower one. Take at least four frames in the shortest
  period: 0.02 ps for metals, 0.002 ps for bonds with hydrogen.
- **Length of a run.** It must be longer than 1.5 / `resolution`; ten times that gives errors
  worth having.
- **Size of the box.** A small crystal has few frequencies, which show as separate peaks
  that a longer run does not remove: with 500 atoms of aluminium at a resolution of 0.3 THz.
  Take a larger box or a wider resolution.
- **Ensemble.** Record at constant energy. A Langevin thermostat damps the velocities:
  it adds 1 / (2π × its damping time) to the width of every line and changes the diffusion.
- **Drift.** A Langevin thermostat leaves the whole system a small velocity V, which adds
  V²t / 3 to the diffusion at a lag t, several percent for 500 atoms. Equilibrate with
  `keep_momentum=True`, as above, or with the default thermostat.
- **Several runs.** In a cold crystal the vibrations hardly exchange energy: each keeps what it
  had at the start, one run gives the lines in their places but with heights that are
  not those of the temperature, and its errors do not show it. Give several runs with other seeds.

## Results

A `VelocityAutocorrelationResult`, with L lags after the first:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `times` | (L + 1,) float64 | ps | the lags |
| `correlation` | (L + 1,) float64 | Å²/ps² | the mean of **v**(t) · **v**(0) |
| `frequencies`, `energies` | (L + 1,) float64 | THz, meV | ν, not 2πν, and hν |
| `dos` | (L + 1,) float64 | 1/THz | the vibrational density of states per atom; it integrates to 3, as that of [phonons](../properties/phonons.md) |
| `diffusion` | (L + 1,) float64 | Å²/ps | a third of the integral of the correlation up to each lag; 1 Å²/ps is 10⁻⁸ m²/s |
| `correlation_error`, `dos_error`, `diffusion_error` | (L + 1,) float64 or None | | their standard errors |
| `partial_correlation`, `partial_dos`, `partial_diffusion` | dict | | those of each element, per atom of it |
| `temperature` | float64 | K | that of the kinetic energy |
| `num_frames`, `num_blocks` | int32 | | the frames read, and the blocks behind the errors |

The errors come from the scatter of 16 to 32 blocks of the time, or with four runs or more
from that of the runs; they are `None` below four blocks. They are standard errors of
correlated data, themselves known to 15 to 20 %, and somewhat small at ν = 0, whose
fluctuations are the slowest.

The memory is that of the velocities of twice as many frames as lags, whatever the number of
frames: 0.36 GB for 10,000 atoms and 750 lags. For more atoms take some of them, drawn
at random, with `atoms`.

## Errors

| Raised | When |
|---|---|
| `MissingProperty` | the frames have no `velocities`, or neither `element` nor `mass` |
| `InvalidParameter` | `resolution` or `interval` is not positive; there are no frames or atoms; the frames have no time and no `interval` is given, or are not equally apart; a run is shorter than the longest lag; the runs have other atoms; the atoms do not move |
| `Cancelled` | the calculation was cancelled |

## Definition

With every frame as a time origin, the density of states per atom is

$$
g(\nu) = \frac{12}{C(0)} \int_0^\infty C(t) \cos(2\pi\nu t)\, w(t)\, dt , \qquad
C(t) = \Big\langle \sum_j m_j\, \mathbf v_j(t_0 + t) \cdot \mathbf v_j(t_0) \Big\rangle ,
$$

$w(t) = \exp(-(\pi\, \Delta\nu\, t)^2 / 4 \ln 2)$ broadens it by a Gaussian of full width
$\Delta\nu$, the `resolution`. The correlation is given without $w$. In a harmonic crystal
$g$ is the phonon density of states
[(Dickey and Paskin 1969)](../reference/references.md#dickey1969). In a liquid it does not
vanish at zero: $g(0) = 12\, m D / k_B T$
[(Lin et al. 2003)](../reference/references.md#lin2003). The motion is classical.

## See also

- [Dynamic structure factor](dynamic-structure-factor.md): the same at each wave vector.
- [Phonons at finite temperature](../properties/thermal-phonons.md): force constants from
  a run, with every branch.
