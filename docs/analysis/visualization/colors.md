# Coloring atoms

Colors show a property of the atoms in a picture. Three functions compute colors and store
them in the `color` column of the system. [`render`](rendering.md) draws the atoms in
these colors by default, and you can change them step by step with further calls:

| Function | Colors the atoms | In OVITO |
|---|---|---|
| `color_coding(system, column, *, colormap="rainbow", value_range=None, atoms=None)` | by the values of a column, through a colormap | color coding |
| `color_by_type(system, column, *, atoms=None)` | with one color for each value of a column | color by type |
| `assign_color(system, color, *, atoms=None)` | with a single color | assign color |

Each function colors all atoms, or only those that you select with `atoms`, as a mask from
[`System.where`](../../structures/selecting.md#masks) or as indices. The other atoms keep
their colors.

The example colors an alloy by height, by element, and then one layer of it in a single
color:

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

The next code draws the three systems with a legend. A `color` column contains only colors
and not their meaning, so you describe the meaning to the legend. A color bar needs the
values and the colormap, and colors of types need a mapping of names to colors:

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

*An alloy of Al, Cu and Ni in three colorings. Left: by z, with the rainbow colormap from
the lowest to the highest value. Middle: by element. Right: by element, with one layer in
dark gray.*

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `column` | str | | for `color_coding`: a column of numbers, a component such as `"velocities.z"`, or an expression. For `color_by_type`: a column with one component, such as `"element"`, `"type"` or `"cluster"`, or an expression |
| `colormap` | str | `"rainbow"` | one of [`COLORMAPS`](rendering.md#colormaps) |
| `value_range` | (float64, float64) | finite range | the values at the two ends of the colormap, by default the lowest and the highest finite value of the atoms that are colored. Values beyond an end have the color of that end |
| `color` | color | | `"#rrggbb"`, a name such as `"red"`, or three numbers from 0 to 1 |
| `atoms` | mask or indices | all | the atoms to color |

`color_by_type` assigns the twelve distinct colors of `LABEL_COLORS` to the values in
increasing order. The thirteenth value has the first color again.

## Results

Each function returns the system with (N, 3) colors from 0 to 1 in its `color` column. The
other columns do not change.

## The colors and radii of atoms

Two functions return the colors and radii that `render` uses, so that you can change them:

- `atom_colors(system, color=None, *, colormap="viridis", value_range=None, elements=None)`
  returns (N, 3) colors. `color` is as in [`render`](rendering.md#colors-of-the-atoms). By
  default the colors come from the `color` column, or without it from the elements.
  `elements` replaces the colors of some elements, as in `{"Cu": "#d4875a"}`.
- `atom_radii(system, kind="display", *, elements=None, scale=1.0)` returns (N,) radii in
  Å. They come from the `radius` column, or without it from the elements, where `kind` is
  `"display"`, `"covalent"` or `"vdw"`. `elements` replaces the radii of some elements,
  and `scale` multiplies all radii.

```python
colors = atom_colors(alloy, elements={"Al": "#9ecae1"})
radii = atom_radii(alloy, elements={"Al": 1.0}, scale=0.8)
picture = render(alloy, color=colors, radius=radii, width=400, height=400)
```

**Systems with types and no elements.** A LAMMPS dump with the columns `id type x y z` has
a `type` column and no `element` column. MDAPY then uses the types in place of the
elements and names them `Type 1`, `Type 2` and so on. Type k has the color
`TYPE_COLORS[(k - 1) % 9]`. All types have the same radius, because a type contains no
information about the size. `elements` accepts these names, as in `{"Type 2": "#222222"}`.
`atom_names(system)` returns the name of each atom. Atoms of the unknown element X are
also named after their type.

To assign elements to the types, read the file with
[`elements=`](../../reference/formats/lammps-dump.md). The atoms then have the colors and
radii of these elements, and files that you write from the system contain the elements:

```python
from mdapy.io import read_trajectory, write
from mdapy.visualization import atom_names

typed = alloy.with_columns(type=np.arange(len(alloy)) % 2 + 1).drop("element")
write("types.dump", typed)
frames = read_trajectory("types.dump", elements=["Cu", "X"])
print(sorted(set(atom_names(frames[0]))))  # ['Cu', 'Type 2']
```

## The colors of elements

Each element has its own color, in the same tones as the colors of the structures:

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

Where an element has a customary color, MDAPY uses its hue: red for oxygen, blue for
nitrogen, dark gray for carbon, yellow for sulfur, copper and gold for these two metals,
and rust for iron. Elements that occur together in alloys and compounds have colors that
readers with red-green color blindness can also distinguish. Examples are Al, Zr and Cu;
Cr, Co and Ni; and W, Mo, Ta, Nb and V. With 103 elements, some that seldom occur together
look alike. The elements from Rf on share one gray. Use `elements=` to give an element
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

Readers with red-green color blindness can also distinguish these colors. The [neighbors
of diamond](../diamond.md#results), the [ices](../chill-plus.md#definition), the
[orderings](../ptm.md), the [planar faults](../planar-faults.md) and the [dislocation
lines](../dislocations.md) use the same colors, or lighter and darker tones of them.

The class of each analysis has its colors in `COLORS`, in the order of its `NAMES`, and
its result has them in `colors`. To draw with other colors, give `render` the color of
each atom and a legend:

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

The functions raise `InvalidParameter`

- when a colormap or a color is unknown;
- when `color_coding` is used with a column of text;
- when the column has several components;
- when `atoms` is not a valid mask or indices.

## See also

- OVITO has the same functions as [Color
  coding](https://docs.ovito.org/reference/pipelines/modifiers/color_coding.html), [Color
  by type](https://docs.ovito.org/reference/pipelines/modifiers/color_by_type.html) and
  [Assign color](https://docs.ovito.org/reference/pipelines/modifiers/assign_color.html).
