# 3. From numbers to figures

The analyses of the last lesson gave one value for each atom. Others describe the whole
system, for example with a curve. In this lesson you compute such a curve, the radial
distribution function of copper, and draw it for a crystal whose atoms are displaced as if
it were hot.

## A crystal and a shaken crystal

In a hot crystal the atoms move around their sites. Random displacements are a rough
picture of that. `with_columns` can replace the positions like any other column:

```python
import numpy as np
from mdapy.build import build_crystal

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(12, 12, 12))
rng = np.random.default_rng(1)
shaken = crystal.with_columns(
    positions=crystal["positions"] + rng.normal(0, 0.15, (len(crystal), 3))
)
```

## A result for the whole system

The steps are the same as before: first the parameters, then `compute`. This time there is
no column to add, because the result is one curve for all atoms. `r` contains the
distances and `g` the values:

```python
from mdapy.analysis import RadialDistributionFunction

analysis = RadialDistributionFunction(cutoff=8.0, bins=200)
cold = analysis.compute(crystal)
hot = analysis.compute(shaken)
print(cold.r.shape, cold.g.shape)
print(f"first peak at {hot.r[hot.g.argmax()]:.2f} Å")
```

```text
(200,) (200,)
first peak at 2.58 Å
```

The first peak is close to the distance between nearest neighbors in fcc, a/√2 = 2.556 Å.

## A figure

`hot.r` and `hot.g` are NumPy arrays, so you can draw them with any plotting library.
`mdapy.visualization.plot` prepares matplotlib for figures in journals.
`plot.figure("single")` makes a figure as wide as one column of a journal, and `plot.save`
saves it:

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(hot.r, hot.g, label="shaken by 0.15 Å")
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("g(r)")
    ax.legend()
    plot.save(fig, "images/rdf", formats=("png",))
```

![The radial distribution function of shaken copper](images/rdf.png)

*The radial distribution function of the shaken crystal. Its peaks are at the distances
between the sites of fcc, and the displacements make them broad.*

## Ready-made plots

For common results there is a function that draws the plot with its labels. A figure can
also have several panels:

```python
from mdapy.identify import CommonNeighborAnalysis

structures = CommonNeighborAnalysis().compute(shaken)

with plot.style():
    fig, (left, right) = plot.figure("double", nrows=1, ncols=2)
    plot.rdf(hot, ax=left)
    plot.structure_counts(structures, ax=right)
    plot.panel_label(left, "a")
    plot.panel_label(right, "b")
    plot.save(fig, "images/panels", formats=("png",))
```

![The radial distribution function and the counts of structures](images/panels.png)

*a: the radial distribution function of the shaken crystal. b: the number of its atoms in
each structure.*

## The distribution of a column

`Histogram` counts how many atoms have a value of a column in each interval. This example computes how far
each atom was moved, from the positions of the two systems, and draws the distribution:

```python
from mdapy.analysis import Histogram

moved = shaken.with_columns(
    moved=np.linalg.norm(shaken["positions"] - crystal["positions"], axis=1)
)
histogram = Histogram("moved", bins=40).compute(moved)

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(histogram.center, histogram.counts)
    ax.set_xlabel("Distance moved (Å)")
    ax.set_ylabel("Atoms")
    plot.save(fig, "images/moved", formats=("png",))
```

![The distances the atoms moved](images/moved.png)

*The number of atoms against the distance moved. It is the distribution of the length of a
random step in three dimensions, whose components are Gaussian.*

## Try it

1. Shake the crystal by 0.3 Å and draw both curves in one figure. What happens to the
   height of the first peak?
2. Save the curve to a text file with `np.savetxt("rdf.txt", np.c_[hot.r, hot.g])`.

??? note "An answer"

    ```python
    harder = crystal.with_columns(
        positions=crystal["positions"] + rng.normal(0, 0.3, (len(crystal), 3))
    )
    hotter = analysis.compute(harder)
    with plot.style():
        fig, ax = plot.figure("single")
        ax.plot(hot.r, hot.g, label="0.15 Å")
        ax.plot(hotter.r, hotter.g, label="0.3 Å")
        ax.legend()
        plot.save(fig, "images/two", formats=("png",))
    ```

    The first peak drops to about half its height, becomes wider and merges with the
    second. The number of neighbors in it stays the same.

Next: [your own files](your-files.md). [Figures with MDAPY](../../examples/plotting.md)
shows how to change the size of the text, the lines and the colors. See also
[Plots](../../analysis/visualization/plots.md), [Radial distribution
function](../../analysis/rdf.md) and [Histograms](../../analysis/histogram.md).
