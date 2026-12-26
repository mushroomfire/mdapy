# NEMD conductivity

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](../simulation/gpu.md) with a potential there · [LAMMPS](../simulation/in-lammps.md)</p>

`nemd` computes the thermal conductivity of a crystal in the way one would measure it
(nonequilibrium molecular dynamics, NEMD). A hot and a cold bath drive heat through the
crystal between them. The conductivity is the heat flux divided by the temperature gradient
that develops. The method works with every potential, and it shows how the conductivity
depends on the length of a crystal.

!!! warning "Crystals only"
    The baths act on the atoms that are in their slabs at the start. In a liquid these atoms
    diffuse away, and the result is meaningless. In liquid argon and silicon it was four
    times too large. For a liquid, use [Green–Kubo](green-kubo.md), or [HNEMD](hnemd.md)
    with `convective=True`.

The example is solid argon at 40 K in a box 8.4 nm long and 4.2 nm wide, with baths at 45
and 35 K:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import LennardJones
from mdapy.properties.transport import nemd

argon = LennardJones({"Ar": (0.0104, 3.405)}, 8.5, shift=True)
crystal = build_crystal("fcc", 5.28, elements="Ar", repeat=(8, 8, 16))  # 4096 atoms

result = nemd(
    crystal,
    argon,
    40.0,
    difference=10.0,
    timestep=0.004,
    equilibration=2500,
    relaxation=50000,
    production=250000,
    every=50,
)
result  # NEMD(0.6024 ± 0.018 W/(m K) at 40.0055 K over 84.48 Å)
result.flux, result.gradient  # eV/(ps Å²) and K/Å
```

The 302 500 steps, which are 1.2 ns, take 8 minutes on 8 cores. Plot the temperature along
the box and the heat that the baths exchanged, to see whether the gradient is linear and the
flow steady:

<!-- skip-test -->
```python
import numpy as np
from mdapy.visualization import plot

x, t = result.positions / 10, result.temperatures  # nm, K
half = len(t) // 2
with plot.style():
    fig, (a, b) = plot.figure("double", 60, ncols=2)
    a.plot(x, t, marker="o", markersize=4, lw=0)
    for part in (np.arange(2, half - 1), np.arange(half + 2, len(t) - 1)):
        line = np.polyfit(x[part], t[part], 1)
        a.plot(x[part], np.polyval(line, x[part]), color="0.5", lw=1)
    a.set(xlabel="Position along z (nm)", ylabel="Temperature (K)")
    time = result.times - result.times[0]
    b.plot(time, result.hot - result.hot[0], label="given by the hot bath")
    b.plot(time, -(result.cold - result.cold[0]), "--", label="taken by the cold bath")
    b.set(xlabel="Time of the measurement (ps)", ylabel="Heat (eV)")
    b.legend()
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/nemd", formats=("png",))
```

![The temperature of the slabs of solid argon between a cold and a hot bath, and the heat the baths exchanged](images/nemd.png)

*a: Temperature of the slabs along the box. The cold bath is at the ends of the box and the
hot one in the middle. Between them the temperature changes linearly, by 0.11 K/Å on both
sides. The lines are fits to all slabs except the baths and those next to them, which
deviate from the lines by 0.1 to 0.3 K. b: Heat that the hot bath gave and the cold bath
took during the measurement. Both grow at the same constant rate of 0.152 eV/ps, so the flow
was already steady after the 200 ps of `relaxation`.*

The heat leaves the hot bath in both directions. The flux is therefore the rate divided by
twice the cross section of the box.

## Parameters

`nemd(system, potential, temperature, *, difference=None, axis=2, bins=20, damping=0.1, timestep=0.001, equilibration=10000, relaxation=50000, production=200000, every=100, blocks=5, seed=1, progress=None, cancel=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the crystal, with an `element` column, in a box that is periodic and long along `axis`. The box is not changed, so it must have the size that belongs to the temperature |
| `potential` | `Calculator` | | | any calculator of energies and forces. The dynamics run in MDAPY, on the processor or the GPU, or in LAMMPS with a [LAMMPS calculator](../simulation/potentials/lammps.md) |
| `temperature` | float64 | | K | the mean temperature of the two baths |
| `difference` | float64 | a fifth of `temperature` | K | how much hotter the hot bath is than the cold one |
| `axis` | int32 | 2 | | the box vector along which heat flows |
| `bins` | int32 | 20 | | into how many slabs the box is divided along `axis`, an even number of at least 10 |
| `damping` | float64 | 0.1 | ps | the damping time of the baths, which are [`Langevin`](../simulation/controls.md) thermostats |
| `timestep` | float64 | 0.001 | ps | the time step |
| `equilibration` | int32 | 10000 | | the number of steps in which the whole crystal is brought to the temperature |
| `relaxation` | int32 | 50000 | | the number of steps with the baths before the measurement, in which the flow becomes steady |
| `production` | int32 | 200000 | | the number of steps of the measurement |
| `every` | int32 | 100 | | the temperatures and the heat are recorded every so many steps |
| `blocks` | int32 | 5 | | into how many parts the measurement is divided to estimate the error, at least 2 |
| `seed` | int32 | 1 | | the seed of the starting velocities and of the baths |
| `progress` | callable | `None` | | called as `progress(done, total)` with the steps run |
| `cancel` | `CancelToken` | `None` | | stops the calculation, which raises `Cancelled` |

**The slabs.** The first slab along the axis is the cold bath and the slab in the middle the
hot one. All other atoms move without a thermostat. The atoms of a slab are chosen at the
start and stay the same, for the baths and for the temperatures. This way, an atom of a bath
that vibrates across the edge of its slab does not change the temperature of the next one.

**The temperature difference.** A larger `difference` gives a smaller error, as long as the
temperature still changes linearly between the baths.

### The length of the box

Phonons that would travel further than the distance between the baths cannot do so, and
carry less heat than in a large crystal. The conductivity therefore grows with the length of
the box. For solid argon at 40 K in a box 4.2 nm wide, the means of three runs of 1 ns on a
GPU are:

| Length | κ (W/(m K)) |
|---|---|
| 4.2 nm | 0.40 ± 0.01 |
| 8.4 nm | 0.58 ± 0.01 |
| 16.9 nm | 0.69 ± 0.02 |
| 33.8 nm | 0.76 ± 0.02 |

To get the value of a large crystal, plot 1/κ against 1/L and extend the line to 1/L = 0.
Here this gives 0.90 ± 0.03 W/(m K).

The error of a single run from its blocks, here 0.015 to 0.025 W/(m K), agrees with the
spread between runs. The three runs at 8.4 nm gave 0.566 to 0.597 W/(m K), and the example
above 0.602 W/(m K). Average over several runs with different seeds.
[Green–Kubo](green-kubo.md) and [HNEMD](hnemd.md) do not need this extrapolation.

## Results

`nemd` returns an `NEMD`. All arrays are read-only.

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `temperature` | float64 | K | the mean temperature of all atoms during the measurement |
| `kappa` | float64 | W/(m K) | the conductivity along the axis |
| `error` | float64 | W/(m K) | its standard error, from the blocks |
| `flux` | float64 | eV/(ps Å²) | the heat flux through each half of the box |
| `gradient` | float64 | K/Å | the temperature gradient, averaged over the two halves |
| `positions` | (B,) float64 | Å | the mean position along the axis of the atoms of each slab at the start |
| `temperatures` | (B,) float64 | K | the mean temperature of the atoms of each slab |
| `times` | (S,) float64 | ps | the time of each record of the measurement, starting at 0 |
| `hot`, `cold` | (S,) float64 | eV | the heat that the hot and the cold bath gave since the measurement began. That of the cold bath becomes negative |
| `length` | float64 | Å | the length of the box perpendicular to the slabs |
| `area` | float64 | Å² | the area of the slabs |

## Errors

`nemd` raises `InvalidParameter` when

- the box is not periodic along the axis, or `axis` is not 0, 1 or 2;
- the temperature is not positive, or `difference` is not between zero and twice the
  temperature;
- `bins` is odd or below 10, or a slab has no atoms;
- a number of steps, `damping` or `seed` is not positive;
- `blocks` is below 2, or there are fewer than two records for each block;
- `potential` is not a calculator.

It also raises the errors of [`MolecularDynamics`](../simulation/running.md), and
`Cancelled` when it is cancelled.

## Definition

The heat flux through each half of the box is

$$
J = \frac{1}{2A}\,\frac{1}{2}\left(\frac{dQ_\mathrm{hot}}{dt} - \frac{dQ_\mathrm{cold}}{dt}\right),
$$

where $A$ is the area of the slabs, and $Q_\mathrm{hot}$ and $Q_\mathrm{cold}$ are the heat
that the baths gave. Their slopes are fitted over the measurement. The conductivity is
$\kappa = J / |dT/dz|$. The gradient $dT/dz$ is the mean of the slopes of the temperature in
the two halves, without the baths and the slabs next to them. The temperature of a slab with
$N$ atoms is $\sum_i m_i v_i^2 / (3 N k_B)$, where $m_i$ and $v_i$ are the masses and
velocities of its atoms and $k_B$ is the Boltzmann constant.
