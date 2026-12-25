# Velocity autocorrelation and vibrational density of states

The velocity autocorrelation function measures how long the atoms of a simulation remember
their velocities. Two important quantities follow from it. Its Fourier transform is the
vibrational density of states at the temperature of the run, for all atoms and for each
element. Its integral is the diffusion coefficient.

In MDAPY it is the class `VelocityAutocorrelation`. The example uses four independent runs
of aluminium at 300 K, and compares the density of states with that of the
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

*Aluminium at 300 K. a: The velocities reverse within 0.1 ps, as is usual for atoms in a
crystal. After 0.6 ps a twentieth of the correlation is left. b: The density of states of
the moving atoms has the same two peaks as that of the phonons at rest. The peaks are
lower and wider, because the vibrations at 300 K have a finite lifetime.*

## Diffusion in a liquid

One third of the integral of the correlation tends to the diffusion coefficient. The
example computes it for liquid argon, and also from the [mean squared
displacement](msd.md) of the same frames:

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

*The diffusion coefficient of liquid argon from the integral up to each time, with its
standard error as a band. Read the value where the curve is flat. Before that the integral
still grows, and long after it only noise is added. Here it is 0.272 ± 0.005 Å²/ps at 3
ps, and the mean squared displacement yields 0.276.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `resolution` | float64 | `0.2` | THz | the full width at half maximum of the Gaussian that broadens the density of states; the correlation is computed up to a lag of 1.5 / `resolution`, which is 7.5 ps for 0.2 THz |

`compute(*runs, atoms=None, interval=None, progress=None, cancel=None)`:

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `*runs` | iterables of `System` | | | the frames of a run: a list, a [`Trajectory`](../structures/trajectory.md), or [`iterate`](../simulation/records.md) of a run in progress. You can also give several independent runs of the same atoms. Each frame needs `velocities`, and an `element` or a `mass` |
| `atoms` | (N,) bool or (M,) int64 | all | | the atoms to use, as a mask or as indices in the first frame of each run |
| `interval` | float64 | | ps | the time between frames; by default from `info["time"]`, which the dynamics of MDAPY writes. A LAMMPS dump has no such time, so give the interval |
| `progress` | callable | | | called as `progress(done, total)` with the number of frames read; the total is 0 when it is unknown |
| `cancel` | `CancelToken` | | | stops the calculation |

If the first frame has an `id` column, the atoms are matched by their ids. The box may
change during the run.

### How to run { #how-to-run }

- **Time between frames.** The highest frequency in the spectrum is half the number of
  frames per ps. A faster motion appears at a lower, wrong frequency. Save at least four
  frames in the shortest period: every 0.02 ps for metals, and every 0.002 ps for bonds
  with hydrogen.
- **Length of a run.** A run must be longer than 1.5 / `resolution`. With ten times that
  length the errors become acceptably small.
- **Size of the box.** A small crystal has few frequencies. They appear as separate peaks,
  which a longer run does not remove, for example for 500 atoms of aluminium at a
  resolution of 0.3 THz. Use a larger box or a wider resolution.
- **Ensemble.** Record at constant energy. A Langevin thermostat damps the velocities. It
  adds 1 / (2π × its damping time) to the width of every line and changes the diffusion.
- **Drift.** A Langevin thermostat leaves the whole system with a small velocity V. This
  adds V²t / 3 to the diffusion at a lag t, which is several percent for 500 atoms.
  Equilibrate with `keep_momentum=True`, as in the examples, or with the default
  thermostat.
- **Several runs.** In a cold crystal the vibrations hardly exchange energy, and each one
  keeps the energy that it had at the start. A single run then has its lines at the right
  frequencies, but their heights do not correspond to the temperature, and the errors do
  not show this. Use several runs with different seeds.

## Results

`compute` returns a `VelocityAutocorrelationResult`, here for L lags after the first one:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `times` | (L + 1,) float64 | ps | the lags |
| `correlation` | (L + 1,) float64 | Å²/ps² | the mean of **v**(t) · **v**(0) |
| `frequencies`, `energies` | (L + 1,) float64 | THz, meV | the frequency ν, not 2πν, and the energy hν |
| `dos` | (L + 1,) float64 | 1/THz | the vibrational density of states per atom, whose integral is 3, as for [phonons](../properties/phonons.md) |
| `diffusion` | (L + 1,) float64 | Å²/ps | one third of the integral of the correlation up to each lag; 1 Å²/ps is 10⁻⁸ m²/s |
| `correlation_error`, `dos_error`, `diffusion_error` | (L + 1,) float64 or None | | the standard errors of these three |
| `partial_correlation`, `partial_dos`, `partial_diffusion` | dict | | the same quantities for each element, per atom of that element |
| `temperature` | float64 | K | the temperature that corresponds to the kinetic energy |
| `num_frames`, `num_blocks` | int32 | | the number of frames read, and the number of blocks used for the errors |

**Errors of the results.** MDAPY divides the time of the runs into blocks, 16 to 32 of
them in long runs, and computes the errors from the scatter of the blocks. With four or
more runs it uses the scatter of the runs. With fewer than four blocks the errors are
`None`. These standard errors take the correlation of the data into account, and are
themselves accurate to 15 to 20 %. At ν = 0 they are somewhat too small, because the
fluctuations there are the slowest.

**Memory.** The analysis stores the velocities of twice as many frames as there are lags,
no matter how many frames you give. For 10,000 atoms and 750 lags this is 0.36 GB. For
more atoms, use `atoms` to select some of them at random.

## Errors

The constructor raises `InvalidParameter` when `resolution` is not positive. `compute`
raises `MissingProperty` when the frames have no `velocities`, or neither an `element` nor
a `mass`. It raises `InvalidParameter`

- when there are no frames, or `atoms` selects no atom;
- when `interval` is not positive;
- when the frames have no time and you give no `interval`;
- when the frames are not equally spaced in time;
- when a run is shorter than the longest lag;
- when the atoms of the runs differ;
- when the atoms do not move.

## Definition

Every frame is a time origin. The density of states per atom is

$$
g(\nu) = \frac{12}{C(0)} \int_0^\infty C(t) \cos(2\pi\nu t)\, w(t)\, dt , \qquad
C(t) = \Big\langle \sum_j m_j\, \mathbf v_j(t_0 + t) \cdot \mathbf v_j(t_0) \Big\rangle ,
$$

where $w(t) = \exp(-(\pi\, \Delta\nu\, t)^2 / 4 \ln 2)$ broadens it by a Gaussian of full
width $\Delta\nu$, which is the `resolution`. The result `correlation` does not contain
$w$.

In a harmonic crystal $g$ is the phonon density of states [(Dickey and Paskin
1969)](../reference/references.md#dickey1969). In a liquid it does not vanish at zero
frequency: $g(0) = 12\, m D / k_B T$ [(Lin et al.
2003)](../reference/references.md#lin2003). The motion is classical.

## See also

- [Dynamic structure factor](dynamic-structure-factor.md) resolves the motion by wave
  vector.
- [Phonons at finite temperature](../properties/thermal-phonons.md) fits force constants
  to a run and computes every branch.
