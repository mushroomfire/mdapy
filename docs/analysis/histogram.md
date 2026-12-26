# Histograms

`Histogram` shows how the values of a property are distributed over the atoms. It counts
the values of a column in bins of equal width. The column can also be a component, such as
`"velocities.x"`, or an expression over the columns, and you can restrict the count to
some of the atoms.

The example counts the velocities of copper atoms at 300 K:

```python
import numpy as np
from mdapy.analysis import Histogram
from mdapy.build import build_crystal

# copper at 300 K: velocities in Å/ps of the Maxwell-Boltzmann distribution
copper = build_crystal("fcc", 3.615, elements="Cu", repeat=(10, 10, 10))
kT, mass = 0.025852, 63.546  # eV, amu
sigma = np.sqrt(kT / mass / 1.0364269e-4)  # (Å/ps)², from eV/amu
rng = np.random.default_rng(1)
copper = copper.with_columns(velocities=rng.normal(0, sigma, (len(copper), 3)))

histogram = Histogram("velocities.x", bins=40).compute(copper)
histogram.center, histogram.counts  # bin centers, atoms in each bin
fast = Histogram("velocities.x", bins=40, range=(-10, 10)).compute(
    copper, atoms=copper.where("velocities.y > 0")
)
```

The next code draws the distribution of one component together with the Gaussian that it
follows:

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    width = histogram.edges[1] - histogram.edges[0]
    ax.bar(histogram.center, histogram.density, width=width, color="#9ec5e8")
    v = np.linspace(histogram.edges[0], histogram.edges[-1], 200)
    ax.plot(v, np.exp(-0.5 * (v / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi)), "k")
    ax.set_xlabel("$v_x$ (Å/ps)")
    ax.set_ylabel("Density (ps/Å)")
    plot.save(fig, "images/histogram", formats=("png",))
```

![Histogram of a velocity component](images/histogram.png)

*4000 values of $v_x$ in 40 bins, normalized as a density. The line is the Gaussian of
variance $k_BT/m$, where $k_B$ is the Boltzmann constant, $T$ = 300 K, and $m$ is the mass
of a copper atom.*

## Parameters

`Histogram(column, bins=50, range=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `column` | str | | | a column of numbers, a component such as `"positions.z"`, or an expression over the columns |
| `bins` | int32 | 50 | | the number of bins of equal width |
| `range` | (float64, float64) | `None` | that of the column | the lower and upper end of the bins; values outside are not counted. By default the bins reach from the lowest to the highest finite value. If all values are equal, they reach from this value to one unit above it |

`compute(system, *, atoms=None)` counts the atoms that you select with a boolean mask or
indices, such as those of [`System.where`](../structures/selecting.md#masks), or all atoms
by default. NaN and infinite values are not included in the histogram, and are counted
separately.

## Results

`compute` returns a `HistogramResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `center` | (bins,) float64 | the centers of the bins |
| `edges` | (bins + 1,) float64 | the edges of the bins; the last bin includes its upper edge |
| `counts` | (bins,) int64 | the number of values in each bin |
| `frequency` | (bins,) float64 | the counts divided by the total number of values counted |
| `density` | (bins,) float64 | the frequency divided by the width of a bin |
| `nonfinite` | int64 | the number of values that are NaN or infinite |
| `name` | str | the name of the column |

## Errors

The constructor raises `InvalidParameter` when there is less than one bin, or when the
range does not increase. `compute` raises it

- when the column contains text;
- when the column has several components; choose one of them;
- when the mask does not fit the system.

## See also

- [Reductions](reduce.md) computes one number from a column.
- [Spatial binning](spatial-binning.md) shows how a column varies along the box.
- OVITO has the same analysis as
  [Histogram](https://docs.ovito.org/reference/pipelines/modifiers/histogram.html).
