# Time series

`TimeSeries` computes a quantity in every frame of a trajectory, so that you can plot it
against the time. The quantity is either a column of the atoms, which is reduced to one
number per frame as with [`reduce`](reduce.md), or anything that a function computes from
a frame.

The example heats copper from 300 K to 1200 K and computes the spread of one velocity
component and the temperature in each frame:

```python
import numpy as np
from mdapy.analysis import TimeSeries
from mdapy.build import build_crystal

# copper heated from 300 K to 1200 K over 20 frames 1000 steps apart:
# velocities in Å/ps of the Maxwell-Boltzmann distribution of each temperature
copper = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))
mass, kB, unit = 63.546, 8.617333e-5, 1.0364269e-4  # amu, eV/K, eV per amu Å²/ps²
rng = np.random.default_rng(3)
frames = []
for k, T in enumerate(np.linspace(300, 1200, 20)):
    sigma = np.sqrt(kB * T / mass / unit)
    v = rng.normal(0, sigma, (len(copper), 3))
    frames.append(copper.with_columns(velocities=v).with_info(timestep=1000 * k))


def temperature(frame):
    """The kinetic temperature in K of a frame."""
    v2 = (frame["velocities"] ** 2).sum(axis=1).mean()
    return mass * unit * v2 / (3 * kB)


spread = TimeSeries("velocities.x", "std").compute(frames)
heated = TimeSeries(temperature).compute(frames)
heated.timestep, heated.values  # (20,) each
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(heated.timestep, heated.values, "o-")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Temperature (K)")
    plot.save(fig, "images/time-series", formats=("png",))
```

![The temperature of each frame](images/time-series.png)

*The kinetic temperature of 2048 atoms in each frame. It follows the ramp from 300 K to
1200 K, within the statistical scatter of a sample of this size.*

## Parameters

`TimeSeries(quantity, operation="mean")`

| Name | Type | Default | Meaning |
|---|---|---|---|
| `quantity` | str or callable | | a column of numbers, a component such as `"positions.z"`, or an expression over the columns, which `operation` reduces in each frame; or a function that takes a frame and returns a number, or an array with the same shape in every frame. Positions are taken as they are in the frame and are not followed across periodic boundaries |
| `operation` | str | `"mean"` | for a column, one of the [operations of `reduce`](reduce.md#parameters) |

`compute(frames)` takes an iterable of systems, such as a
[`Trajectory`](../structures/trajectory.md) or a slice of one, and reads one frame at a
time. `trajectory[::10]` selects every tenth frame.

## Results

`compute` returns a `TimeSeriesResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `frame` | (F,) int64 | the position of each frame in the sequence that you gave, from 0 |
| `values` | (F,) or (F, k) float64 | the quantity in each frame, with one column per component or value |
| `timestep` | (F,) int64 or None | the timestep of each frame; `None` unless every frame has one in its information |
| `name` | str or `None` | the name of the column, or `None` for a function |

## Errors

The constructor raises `InvalidParameter` when `quantity` is neither a name nor a
function, or when the operation is unknown. `compute` raises it when there are no frames,
when the result of the function changes its shape, and in the same cases as
[`reduce`](reduce.md#errors).

## See also

- [Time averages](time-average.md) computes the mean over the frames.
- OVITO has the same analysis as [Time
  series](https://docs.ovito.org/reference/pipelines/modifiers/time_series.html).
