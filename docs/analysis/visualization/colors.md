# Coloring atoms

Three functions color the atoms of a system and keep the colors in its
`color` column, which [`render`](rendering.md) draws by default and the next
coloring starts from:

| Function | Colors | As OVITO's |
|---|---|---|
| `color_coding(system, column, *, colormap="rainbow", value_range=None, atoms=None)` | by the values of a column through a colormap | color coding |
| `color_by_type(system, column, *, atoms=None)` | one color for each value of a column | color by type |
| `assign_color(system, color, *, atoms=None)` | in one color | assign color |

Each colors all atoms, or those given as `atoms`, a mask such as
[`System.where`](../../structures/selecting.md#masks) gives, or indices;
the others keep the colors they had.

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.visualization import (
    assign_color,
    atom_colors,
    atom_radii,
    color_by_type,
    color_coding,
    render,
)

alloy = build_crystal("fcc", 3.6, elements="Cu", repeat=(8, 8, 8))
rng = np.random.default_rng(7)
alloy = alloy.with_columns(element=rng.choice(["Cu", "Ni", "Al"], size=len(alloy)))

by_height = color_coding(alloy, "positions.z")  # rainbow from bottom to top
by_element = color_by_type(alloy, "element")
layer = alloy.where("positions.z > 12 and positions.z < 16")
marked = assign_color(by_element, "#222222", atoms=layer)
```

The three systems drawn, each with a legend. A color column holds colors only,
so the legend is told what they mean: a bar needs the values and the colormap,
and colors of types a mapping of names to colors:

```python
from mdapy.visualization import write_png

element = np.asarray(alloy["element"])
kinds = {kind: by_element["color"][element == kind][0] for kind in np.unique(element)}
options = dict(view="iso", width=520, height=400)
write_png(
    "images/colors.png",
    np.hstack(
        [
            render(
                by_height,
                color=alloy["positions.z"],
                colormap="rainbow",
                legend="z (Å)",
                **options,
            ),
            render(by_element, legend=kinds, **options),
            render(marked, legend=kinds | {"the layer": "#222222"}, **options),
        ]
    ),
)
```

![Atoms colored by height, by element, and a layer in one color](images/colors.png)

*Left: rainbow from the lowest to the highest z, drawn from the values with the
same colormap. Middle: one color for each of Al, Cu and Ni. Right: a layer in dark
gray over the colors by element.*

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `column` | str | | for `color_coding`, a column of numbers, a component such as `"velocities.z"` or an expression; for `color_by_type`, a column of one component, such as `"element"`, `"type"` or `"cluster"`, or an expression |
| `colormap` | str | `"rainbow"` | one of [`COLORMAPS`](rendering.md#colormaps) |
| `value_range` | (float64, float64) | finite range | the values at the ends of the colormap; by default the lowest and highest finite value of the atoms colored; values beyond take the color of their end |
| `color` | color | | `"#rrggbb"`, a name such as `"red"`, or three numbers from 0 to 1 |
| `atoms` | mask or indices | all | the atoms colored |

`color_by_type` gives the values, in increasing order, the colors of
`LABEL_COLORS` in turn: twelve distinct colors, the thirteenth value taking
the first again.

## Results

Each returns the system with the (N, 3) colors from 0 to 1 in its `color`
column; its other columns as they are.

## The colors and radii of atoms

`atom_colors(system, color=None, *, colormap="viridis",
value_range=None, elements=None)` gives the (N, 3) colors `render` draws:
those of `color` as [`render`](rendering.md#parameters) takes it, by default
the `color` column, or without one the colors of the elements, those given
in `elements`, such as `{"Cu": "#d4875a"}`, in place of their own.
`atom_radii(system, kind="display", *, elements=None, scale=1.0)` gives
the (N,) radii in Å: the `radius` column, or without one those of the
elements of that kind (`"display"`, `"covalent"` or `"vdw"`), those given in `elements`
in place of their own; each times `scale`.

A system with a `type` column and no `element` column, as a LAMMPS dump of
`id type x y z`, has its atom types in place of the elements, named `Type 1`,
`Type 2` and so on: each in a color of its own, type k taking
`TYPE_COLORS[(k - 1) % 9]`, and all of one radius, as types say nothing of
their sizes. `elements` takes those names, such as `{"Type 2": "#222222"}`;
`atom_names(system)` gives the name of each atom, atoms of the element X
named after their type too.

To give the types their elements, read the file with
[`elements=`](../../reference/formats/lammps-dump.md): the colors and radii are
then those of the elements, and files written from it hold them.

```python
from mdapy.io import read_trajectory, write
from mdapy.visualization import atom_names

typed = alloy.with_columns(type=np.arange(len(alloy)) % 2 + 1).drop("element")
write("types.dump", typed)
frames = read_trajectory("types.dump", elements=["Cu", "X"])
print(sorted(set(atom_names(frames[0]))))  # ['Cu', 'Type 2']
```

```python
colors = atom_colors(alloy, elements={"Al": "#9ecae1"})
radii = atom_radii(alloy, elements={"Al": 1.0}, scale=0.8)
picture = render(alloy, color=colors, radius=radii, width=400, height=400)
```

## The colors of elements

Each element has a color of its own, of the same tones as those of the structures:

```python
import numpy as np
from mdapy.elements import SYMBOLS
from mdapy.visualization import element_colors, plot


def place(z):  # the column and the row in the periodic table
    if 57 <= z <= 70 or 89 <= z <= 102:
        return 3 + (z - 57) % 32, 8.4 + (z > 70)
    last = np.array([0, 2, 10, 18, 36, 54, 86, 118])  # the noble gases
    row = np.searchsorted(last, z)
    first, k = z - last[row - 1], z - last[row]
    return (first if first <= (1 if row == 1 else 2) else 18 + k), row


symbols = SYMBOLS[1:104]
with plot.style():
    fig, ax = plot.figure("double", 95)
    for z, (symbol, color) in enumerate(zip(symbols, element_colors(symbols)), 1):
        x, y = place(z)
        dark = color @ [0.3, 0.6, 0.1] < 0.55
        ax.scatter(x, y, s=330, color=color, edgecolor="0.4", linewidth=0.4)
        ax.text(x, y, symbol, ha="center", va="center", color="w" if dark else "k")
    ax.set(xlim=(0.4, 18.6), ylim=(10.1, 0.4))
    ax.axis("off")
    plot.save(fig, "images/element-colors", formats=("png",))
```

![The colors of the elements in the periodic table](images/element-colors.png)

An element has the hue it usually has where there is one: oxygen red, nitrogen blue,
carbon dark gray, sulfur yellow, copper, gold and rust for iron. Elements that meet in
alloys and compounds, such as Al, Zr and Cu, Cr, Co and Ni, or W, Mo, Ta, Nb and V, are
told apart by readers with red-green color blindness too. With 103 elements some that
seldom meet look alike; those from Rf on share a gray. `elements=` gives an element
another color.

## The colors of structures

A structure has the same color in every analysis that finds it:

| Structure | Color | |
|---|---|---|
| `other` | white | `#f1ede4` |
| `fcc` | light blue | `#7bb4f5` |
| `hcp` | red | `#d32b48` |
| `bcc` | amber | `#f3aa02` |
| `ico` | green | `#50c697` |
| `sc` | violet | `#9a7cf0` |
| `cubic_diamond` | teal | `#1b9db1` |
| `hexagonal_diamond` | orange | `#ed733f` |
| `graphene` | slate | `#5c6b82` |

They are told apart by readers with red-green color blindness too. The
[neighbors of diamond](../diamond.md#results), the [ices](../chill-plus.md#definition),
the [orderings](../ptm.md), the [planar faults](../planar-faults.md) and the
[dislocation lines](../dislocations.md) take these colors, or lighter and darker tones
of them.

Each analysis holds its colors as `COLORS`, in the order of its `NAMES`, and its result as
`colors`. To draw with others, give the color of each atom and the legend:

```python
from mdapy.identify import CommonNeighborAnalysis

found = CommonNeighborAnalysis().compute(alloy)
mine = np.array(found.colors)
mine[found.names.index("fcc")] = [0.6, 0.8, 0.6]
picture = render(
    alloy,
    color=mine[found.structure],
    legend=dict(zip(found.names, mine)),
    width=400,
    height=400,
)
```

## Errors

`InvalidParameter` for an unknown colormap or color, a column of text for
`color_coding`, a column of several components, or a wrong mask.

## See also

- OVITO [Color coding](https://docs.ovito.org/reference/pipelines/modifiers/color_coding.html),
  [Color by type](https://docs.ovito.org/reference/pipelines/modifiers/color_by_type.html)
  and [Assign color](https://docs.ovito.org/reference/pipelines/modifiers/assign_color.html).
