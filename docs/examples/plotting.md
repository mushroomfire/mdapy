# Figures with MDAPY

`mdapy.visualization.plot` turns the results of MDAPY into figures for papers and talks.
It provides a style, figures as wide as a column of a journal, plots of common results,
and saving to PDF, SVG and PNG. This page draws figures with `plot` and with the axes that
it returns, and changes their look, from the size of the text to the colors of the lines.
You do not need to import matplotlib for any of it.
[Plots](../analysis/visualization/plots.md) describes every function.

## The data

The figures show the radial distribution function of copper. The atoms are displaced at
random from their sites by 0.05, 0.10 and 0.15 Å (the standard deviation along each axis),
as thermal vibrations would do:

```python
import numpy as np
from mdapy.analysis import RadialDistributionFunction
from mdapy.build import build_crystal

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(10, 10, 10))
rng = np.random.default_rng(1)
shakes = (0.05, 0.10, 0.15)
rdfs = []
for shake in shakes:
    shaken = crystal.with_columns(
        positions=crystal["positions"] + rng.normal(0, shake, (len(crystal), 3))
    )
    rdfs.append(RadialDistributionFunction(cutoff=6.0, bins=240).compute(shaken))
```

## A first figure

The style applies to every figure made inside `with plot.style():`. `plot.figure` creates
a figure that is one journal column wide (88 mm) and returns it with its axes. You then
draw with the methods of the axes:

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    for shake, rdf in zip(shakes, rdfs):
        ax.plot(rdf.r, rdf.g, label=f"{shake:.2f} Å")
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("g(r)")
    ax.legend(title="shaken by")
    plot.save(fig, "images/plotting-first", formats=("png",))
```

![The radial distribution function of copper shaken by three amounts](images/plotting-first.png)

*The three radial distribution functions in the default style. The text has 7 points and
the lines have 1 point, there are no lines at the top and the right, and the colors are
those of Okabe and Ito, which readers with color blindness can tell apart.*

The width of `plot.figure` is `"single"` (88 mm), `"double"` (180 mm) or a number in mm.
You can also give a height in mm, which is 3/4 of the width by default. Each line
automatically takes the next color.

## The look of a figure

The options of `style` change the size of the text, the width of the lines and the colors
that the lines take in turn. For example, a slide needs larger text and thicker lines on a
wider figure:

```python
with plot.style(font_size=12, line_width=2.0, colors=["#1b9e77", "#d95f02", "#7570b3"]):
    fig, ax = plot.figure(160, 90)
    for shake, rdf in zip(shakes, rdfs):
        ax.plot(rdf.r, rdf.g, label=f"{shake:.2f} Å")
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("g(r)")
    ax.legend(title="shaken by")
    plot.save(fig, "images/plotting-slide", formats=("png",))
```

![The same figure for a slide, with larger text, thicker lines and other colors](images/plotting-slide.png)

*The same data on a figure of 160 mm by 90 mm, with text of 12 points, lines of 2 points
and three colors of our own.*

| Option | Default | Changes |
|---|---|---|
| `font_size` | 7 | the size of the text in points: labels and titles have this size, tick labels and legends 6/7 of it |
| `line_width` | 1 | the width of the data lines in points; the axes keep their thin lines |
| `colors` | `plot.COLORS` | the colors that lines and points take in turn: one color, such as `"black"`, or several, as names (`"tab:red"`), hexadecimal (`"#d95f02"`) or shades of gray (`"0.5"`) |
| `settings` | | any other setting, by matplotlib's name for it |

`plot.COLORS` contains the eight default colors, so `colors=plot.COLORS[3:]` starts from
the fourth.

## Anything else by its name

Every other part of the look has a setting in matplotlib, and `settings` accepts these
settings by name. The following figure has ticks inside on all four sides, a grid and a
frame around the legend:

```python
with plot.style(
    settings={
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": True,
        "grid.linewidth": 0.3,
        "legend.frameon": True,
    }
):
    fig, ax = plot.figure("single")
    for shake, rdf in zip(shakes, rdfs):
        ax.plot(rdf.r, rdf.g, label=f"{shake:.2f} Å")
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("g(r)")
    ax.legend(title="shaken by")
    plot.save(fig, "images/plotting-settings", formats=("png",))
```

![The figure with ticks inside, a grid and a frame around the legend](images/plotting-settings.png)

*The same data with these settings. If a setting and another option of `style` disagree,
the setting wins.*

These settings are changed often:

| Setting | Example | Does |
|---|---|---|
| `font.family` | `"serif"` | the typeface: `"sans-serif"` (the default, Arial or Helvetica), `"serif"` |
| `xtick.direction`, `ytick.direction` | `"in"` | ticks inside the axes |
| `xtick.top`, `ytick.right` | `True` | ticks on the top and right sides too |
| `axes.spines.top`, `axes.spines.right` | `True` | the top and right lines of the frame |
| `axes.linewidth` | `0.8` | the width of the frame in points |
| `axes.grid` | `True` | a grid |
| `lines.markersize` | `5` | the size of markers in points |
| `legend.frameon` | `True` | a frame around the legend |
| `savefig.dpi` | `300` | the resolution of pictures saved with `fig.savefig`; `plot.save` writes PNG at 300 dots per inch |

The [matplotlib
documentation](https://matplotlib.org/stable/users/explain/customizing.html) lists them
all. An unknown name or value raises `InvalidParameter` with matplotlib's message.

## One line differently

A style applies to every line. To change one line only, give the options in the call that
draws it. The methods of the axes change the rest of the figure:

```python
fit = rdfs[2]
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(fit.r, fit.g, color="0.6", linewidth=2.5, label="0.15 Å")
    ax.plot(rdfs[0].r, rdfs[0].g, linestyle="--", label="0.05 Å")
    peaks = [3.615 / np.sqrt(2), 3.615, 3.615 * np.sqrt(1.5)]
    for d in peaks:
        ax.axvline(d, color="black", linewidth=0.5, linestyle=":")
    ax.annotate("a/√2", (peaks[0], 9.5), xytext=(4, 0), textcoords="offset points")
    ax.set_xlim(2.0, 5.0)
    ax.set_ylim(0, 11)
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("g(r)")
    ax.legend(loc="upper right")
    plot.save(fig, "images/plotting-lines", formats=("png",))
```

![One line gray and wide, another dashed, the distances of the shells marked](images/plotting-lines.png)

*Two of the functions, one as a wide gray line and one as a dashed line. The dotted lines
mark the first three neighbor shells of fcc, at a/√2, a and a√(3/2).*

| To change | Call |
|---|---|
| color, width, dash, markers of one line | `ax.plot(x, y, color="0.6", linewidth=2.5, linestyle="--", marker="o")` |
| points | `ax.scatter(x, y, s=10)` |
| the range of an axis | `ax.set_xlim(2, 5)`, `ax.set_ylim(0, 11)` |
| a logarithmic axis | `ax.set_yscale("log")` |
| labels and title | `ax.set_xlabel("r (Å)")`, `ax.set_title("Copper")` |
| the place and columns of the legend | `ax.legend(loc="upper right", ncols=2)` |
| a line across | `ax.axhline(1.0)`, `ax.axvline(2.556)` |
| a note | `ax.annotate("a/√2", (2.556, 9.5))`, `ax.text(x, y, "text")` |
| a band | `ax.fill_between(x, low, high, alpha=0.3)` |
| tick positions | `ax.set_xticks([2, 3, 4, 5])` |

## Several panels

`plot.figure` creates several panels with `nrows` and `ncols`, and the plots of MDAPY can
draw on any of them. This figure has three panels: the partial radial distribution
functions of a CuNi alloy, the structures that common neighbor analysis finds in the
shaken copper, and the number of neighbors of each atom in a nanoparticle against its
distance from the center.

```python
from mdapy.analysis import CoordinationNumber
from mdapy.build import random_alloy
from mdapy.identify import CommonNeighborAnalysis


def shake(system, amount):
    moved = system["positions"] + rng.normal(0, amount, (len(system), 3))
    return system.with_columns(positions=moved)


alloy = random_alloy(
    build_crystal("fcc", 3.6, repeat=(6, 6, 6)), {"Cu": 1, "Ni": 1}, seed=1
)
partial = RadialDistributionFunction(cutoff=6.0, bins=120).compute(shake(alloy, 0.1))
structures = CommonNeighborAnalysis().compute(shaken)
center = crystal.box.matrix.sum(axis=0) / 2
distance = np.linalg.norm(crystal["positions"] - center, axis=1)
particle = shake(crystal.filter(distance < 14), 0.1)
particle = particle.with_columns(
    **CoordinationNumber(cutoff=3.0).compute(particle).columns(),
    distance=np.linalg.norm(particle["positions"] - center, axis=1),
)

with plot.style():
    fig, (left, middle, right) = plot.figure("double", 55, nrows=1, ncols=3)
    plot.rdf(partial, ax=left, partial=True)
    plot.structure_counts(structures, ax=middle)
    plot.scatter(particle, "distance", "coordination", ax=right)
    right.set_xlabel("distance from the center (Å)")
    for ax, label in zip((left, middle, right), "abc"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/plotting-panels", formats=("png",))
```

![Three panels: partial radial distribution functions, structure counts and coordination against distance](images/plotting-panels.png)

*a: the partial radial distribution functions of CuNi. b: the structures in the copper
with displacements of 0.15 Å. Most atoms (83 %) are still recognized as fcc, and the
others have too distorted surroundings. c: the coordination in the nanoparticle. Atoms
inside have 12 neighbors, and atoms at the surface have fewer.*

With `sharex=True` or `sharey=True` in `plot.figure`, the panels share one axis.
`plot.panel_label` writes a bold letter at the top left of a panel. Each plot of MDAPY
sets its labels and returns its axes, so you can add your own lines on top, as in the
other figures.

## Saving

`plot.save(fig, "figure")` writes `figure.pdf`, `figure.svg` and `figure.png`. In PDF and
SVG, the text stays text, so you can edit it in Illustrator or Inkscape, and the fonts are
embedded as TrueType, as journals ask. PNG has 300 dots per inch. Use `formats` to write
only some of the three, and `fig.savefig("figure.tiff", dpi=600)` to write any other
format.

The style is active only inside `with plot.style():`, so create the figure, change it and
save it there. In a notebook, the figure appears when the `with` block ends.

## See also

- [Plots](../analysis/visualization/plots.md).
- [Radial distribution function](../analysis/rdf.md), [Coordination
  number](../analysis/coordination.md) and [Common neighbor analysis](../analysis/cna.md).
- [Crystals](../structures/build/crystals.md) and [Random
  alloys](../structures/build/alloys.md).

Back to [the examples](index.md).
