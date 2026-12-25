# Time averages

In a hot crystal the thermal vibrations hide the structure. The average of the positions
over many frames removes them. `TimeAverage` computes such means over the frames of a
trajectory: of a column of the atoms, such as their positions, of the box, or of anything
that a function computes from a frame, such as a radial distribution function.

The example averages the positions and the radial distribution function of vibrating
copper atoms over 20 frames:

```python
import numpy as np
from mdapy.analysis import RadialDistributionFunction, TimeAverage
from mdapy.build import build_crystal
from mdapy.identify import CommonNeighborAnalysis

# copper whose atoms vibrate about their sites, 0.18 Å along each axis
copper = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))
copper = copper.with_columns(id=np.arange(1, len(copper) + 1))
rng = np.random.default_rng(0)
frames = [
    copper.with_columns(
        positions=copper["positions"] + rng.normal(0, 0.18, (len(copper), 3))
    )
    for _ in range(20)
]

positions = TimeAverage("positions").compute(frames)  # (N, 3)
averaged = frames[0].with_columns(positions=positions.value)
rdf = TimeAverage(lambda f: RadialDistributionFunction(6.0).compute(f).g)
mean_g = rdf.compute(frames).value  # the mean g(r) over the frames
```

The next example compares the common neighbor analysis of one frame with that of the
averaged positions:

```python
from mdapy.visualization import render, write_png

cna = CommonNeighborAnalysis()
one, mean = cna.compute(frames[0]), cna.compute(averaged)
options = dict(view="iso", width=500, height=500)
write_png(
    "images/time-average.png",
    np.hstack(
        [
            render(frames[0], color=one, **options, legend=True),
            render(averaged, color=mean, **options, legend=True),
        ]
    ),
)
```

![Common neighbor analysis of one frame and of the averaged positions](images/time-average.png)

*Common neighbor analysis of vibrating copper. Left: in one frame the analysis does not
recognize half of the atoms (white), and finds the others to be fcc (blue). Right: in the
positions averaged over 20 frames all atoms are fcc.*

## Parameters

`TimeAverage(quantity, *, unwrap=True)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `quantity` | str or callable | | | the quantity to average: a column of numbers of the atoms, such as `"positions"` or `"csp"`, a component such as `"positions.z"`, or an expression over the columns; `"box"` for the lattice vectors; or a function that takes a frame and returns a number, or an array with the same shape in every frame |
| `unwrap` | bool | `True` | | only for positions, their components and expressions that contain them. `True`: follow the atoms through the periodic boundaries; `False`: average the positions as they are. An expression that also reads the `image` column always takes the positions as they are |

`compute(frames)` takes an iterable of systems, such as a
[`Trajectory`](../structures/trajectory.md) or a slice of one, and reads one frame at a
time. For a column, the atoms are matched, and the positions unwrapped, as for the [mean
squared displacement](msd.md#parameters).

## Results

`compute` returns a `TimeAverageResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `value` | float64 | the mean: for a column, that of each atom in the order of the first frame; for the box, (3, 3); for a function, with the shape of its result |
| `num_frames` | int32 | the number of frames |
| `name` | str or `None` | the name of the column, or `None` for the box and for a function |

For a column, `system.with_columns(result)` adds the mean under the name of the column
followed by `_average`. Dots become underscores, so `positions.z` becomes
`positions_z_average`.

## Errors

The constructor raises `InvalidParameter` when `quantity` is neither a name nor a
function. `compute` raises `MissingProperty` when a frame does not have the column. It
raises `InvalidParameter`

- when there are no frames;
- when the frames do not have the same atoms, as for the [mean squared
  displacement](msd.md#errors);
- when the column does not contain numbers;
- when the result of the function changes its shape in a later frame.

## See also

- [Time series](time-series.md) computes a quantity in every frame.
- OVITO has the same analysis as its time averaging modifier. It takes the atoms in the
  order in which they come, and needs positions that are already unwrapped.
