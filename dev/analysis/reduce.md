# Reductions

`reduce` computes one number from the values of a column of the atoms, such as their mean,
their sum, or the atom with the highest value. To compute such a number in every frame of
a trajectory, use [`TimeSeries`](time-series.md).

```python
import numpy as np
from mdapy.analysis import reduce
from mdapy.build import build_crystal

copper = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))
rng = np.random.default_rng(2)
copper = copper.with_columns(
    velocities=rng.normal(0, 2.0, (len(copper), 3)),
    charge=rng.normal(0, 0.1, len(copper)),
)

reduce(copper, "charge", "sum")  # the total charge
reduce(copper, "velocities", "mean")  # (3,) the mean of each component
reduce(copper, "velocities.z", "max")  # the fastest along z
fastest = reduce(
    copper, "velocities.x**2 + velocities.y**2 + velocities.z**2", "argmax"
)
reduce(copper, "charge", "std", atoms=copper.where("positions.z > 10"))
```

`fastest` is the index of the fastest atom among all atoms of the system. The index also
refers to all atoms when `atoms` selects only some of them.

## Parameters

`reduce(system, column, operation="mean", *, atoms=None)`

| Name | Type | Default | Meaning |
|---|---|---|---|
| `system` | `System` | | the atoms |
| `column` | str | | a column of numbers, a component such as `"positions.z"`, or an expression over the columns |
| `operation` | str | `"mean"` | one of `OPERATIONS`, listed below |
| `atoms` | (N,) bool or indices | `None` | the atoms to use, as a boolean mask or indices, such as those of [`System.where`](../structures/selecting.md#masks); all by default |

| Operation | Result |
|---|---|
| `"mean"` | the mean |
| `"sum"` | the sum, which is 0 when there are no values |
| `"min"`, `"max"` | the lowest and the highest value |
| `"median"` | the median; for an even number of values, the mean of the two middle ones |
| `"variance"`, `"std"` | the variance and the standard deviation of a sample, which divide by the number of values minus one |
| `"nonzero"` | the number of values that are not zero |
| `"argmin"`, `"argmax"` | the index of the atom with the lowest and with the highest value; among equal values, that of the first atom |

All operations ignore NaN values. If there are no values, the mean, the extremes and the
median are NaN. The variance and the standard deviation are NaN for fewer than two values.

## Results

`reduce` returns a `float64`, or an `int64` for `"nonzero"`, `"argmin"` and `"argmax"`.
For a column with several components, such as `"velocities"`, it returns an array with one
value per component.

## Errors

`reduce` raises `InvalidParameter`

- when the operation is unknown;
- when the column contains text;
- when the mask does not fit the system;
- when `"argmin"` or `"argmax"` is used and there are no values.

## See also

- [Histograms](histogram.md) shows the distribution of the values.
- OVITO has the same function as [Reduce
  property](https://docs.ovito.org/reference/pipelines/modifiers/reduce_property.html).
