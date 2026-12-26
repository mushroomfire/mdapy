# Space group

`SpaceGroup` finds the space group of a crystal with
[spglib](https://spglib.readthedocs.io). The result contains the number and the symbol of
the group, its symmetry operations, and which atoms are equivalent by symmetry. MDAPY uses
the same operations to save work: [phonons](../properties/phonons.md) and [elastic
constants](../properties/elastic-constants.md) skip the displacements and strains that
symmetry relates to others.

```python
from mdapy.analysis import SpaceGroup
from mdapy.build import build_crystal

cell = build_crystal("l1_2", 3.75, elements=("Cu", "Au"))
result = SpaceGroup().compute(cell)
result.number, result.symbol  # 221, 'Pm-3m'
len(result.rotations)  # 48 operations
result.equivalent  # the Au corner on its own, the three Cu face centers together
```

## The point group

The point group of the crystal consists of the rotational parts of the operations, without
their translations: rotations about axes, mirrors, the inversion and their products. After
such an operation, the crystal looks the same in every direction as before.

You can find the axes and mirrors from the matrices. A rotation of order $n$ turns by
$360°/n$, and its trace is $1 + 2\cos(360°/n)$. A mirror has the determinant $-1$ and the
trace 1. The axis of a rotation is the eigenvector with the eigenvalue 1, and the normal
of a mirror is the eigenvector with the eigenvalue $-1$:

```python
import numpy as np


def symmetry_elements(result):
    """The axes of the rotations with their largest order, and the mirrors."""
    axes, mirrors = {}, set()
    for rotation in result.rotations:
        values, vectors = np.linalg.eig(rotation)
        proper = np.linalg.det(rotation) > 0
        if proper and not np.allclose(rotation, np.eye(3)):
            vector = vectors[:, np.argmin(np.abs(values - 1))]
            cosine = np.clip((np.trace(rotation) - 1) / 2, -1, 1)
            order = round(2 * np.pi / np.arccos(cosine))
        elif not proper and np.isclose(np.trace(rotation), 1):
            vector, order = vectors[:, np.argmin(np.abs(values + 1))], 0
        else:
            continue  # the identity, the inversion and the rotoinversions
        vector = np.real(vector) / np.linalg.norm(vector)
        vector *= np.sign(vector[np.flatnonzero(np.abs(vector) > 1e-6)[0]])
        key = tuple(np.round(vector, 6))
        if order:
            axes[key] = max(axes.get(key, 0), order)
        else:
            mirrors.add(key)
    return axes, mirrors


axes, mirrors = symmetry_elements(result)
sorted(axes.values())  # 6 two-fold, 4 three-fold and 3 four-fold axes
len(mirrors)  # 9 mirrors: the point group m-3m
```

This example draws the axes through an Au atom in the middle of the crystal:

```python
from mdapy.transform import replicate
from mdapy.visualization import element_colors, render

ORDERS = {6: "#9467bd", 4: "#d62728", 3: "#1f77b4", 2: "#2ca02c"}
crystal = replicate(cell, (2, 2, 2))
middle = crystal.box.matrix.sum(axis=0) / 2  # an Au atom
reach = 0.6 * np.linalg.norm(crystal.box.matrix.sum(axis=0))
legend = dict(zip(["Au", "Cu"], element_colors(["Au", "Cu"])))
render(
    crystal,
    "images/space-group-axes.png",
    radius=0.6,
    lines=[np.array([middle - reach * np.array(a), middle + reach * np.array(a)]) for a in axes],
    line_color=[ORDERS[order] for order in axes.values()],
    line_radius=0.05,
    view=[1, 0.6, 0.45],
    legend=legend | {f"{n}-fold axes": ORDERS[n] for n in (4, 3, 2)},
    width=760,
    height=600,
)  # fmt: skip
```

![The rotation axes of Cu3Au](images/space-group-axes.png)

*The rotation axes of Cu<sub>3</sub>Au, in a crystal of 2 × 2 × 2 cubic cells. The three
four-fold axes run along the edges of the cube, the four three-fold axes along its
diagonals, and the six two-fold axes along the diagonals of its faces.*

The usual picture of a point group is its stereogram. A sphere about the crystal cuts each
axis and each mirror, and the upper half of the sphere is projected from the south pole
onto the equator. A mirror becomes a line or an arc. An axis becomes a point, drawn with
the symbol of its order. This example draws the stereograms of Cu<sub>3</sub>Au and of hcp
magnesium, whose operations include the screw axis 6<sub>3</sub>:

```python
from mdapy.visualization import plot

SYMBOLS = {6: "h", 4: "s", 3: "^", 2: "o"}


def stereogram(ax, axes, mirrors):
    turn = np.linspace(0, 2 * np.pi, 361)
    ax.plot(np.cos(turn), np.sin(turn), color="black", lw=0.8)
    for normal in map(np.array, mirrors):
        u = np.cross(normal, [0, 0, 1.0] if abs(normal[2]) < 0.9 else [1.0, 0, 0])
        u /= np.linalg.norm(u)
        circle = np.outer(np.cos(turn), u) + np.outer(np.sin(turn), np.cross(normal, u))
        circle[circle[:, 2] < -1e-9] = np.nan  # the upper half only
        ax.plot(*(circle[:, :2].T / (1 + circle[:, 2])), color="0.4", lw=0.8)
    for axis, order in axes.items():
        for end in (np.array(axis), -np.array(axis)):
            if end[2] > -1e-9:
                ax.plot(
                    *(end[:2] / (1 + end[2])),
                    SYMBOLS[order],
                    color=ORDERS[order],
                    ms=7 if order > 2 else 4.5,
                    zorder=3,
                )
    ax.set_aspect("equal")
    ax.set_axis_off()


magnesium = build_crystal("hcp", 3.21, c=5.21, elements="Mg")
with plot.style():
    fig, panels = plot.figure("double", 82, ncols=2)
    for ax, crystal, title in zip(
        panels, (cell, magnesium), ("Cu$_3$Au, Pm-3m: m-3m", "Mg, P6$_3$/mmc: 6/mmm")
    ):
        stereogram(ax, *symmetry_elements(SpaceGroup().compute(crystal)))
        ax.set_title(title)
    for n in (6, 4, 3, 2):
        ax.plot([], [], SYMBOLS[n], color=ORDERS[n], label=f"{n}-fold axis")
    ax.plot([], [], color="0.4", label="mirror")
    fig.legend(loc="outside right center")
    plot.save(fig, "images/space-group", formats=("png",))
```

![Stereograms of the point groups m-3m and 6/mmm](images/space-group.png)

*Stereograms of two point groups. Left: m-3m with 48 operations, the point group of
Cu<sub>3</sub>Au and of the fcc and bcc metals. It has nine mirrors: three normal to the
edges of the cube, one of which is the equator, and six normal to the diagonals of its
faces. Right: 6/mmm with 24 operations, the point group of hcp. It has a six-fold axis
along c, a mirror at the equator, and six mirrors and six two-fold axes about the six-fold
axis.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `tolerance` | float64 | 1e-5 | Å | two atoms closer than this count as images of each other |

`compute(system)` takes the cell of a crystal, which must be periodic in every direction
and have at most 2000 atoms. Give it a small cell: spglib compares the atoms pair by pair,
which takes milliseconds for a unit cell but would take minutes for 100,000 atoms.

Atoms of different elements count as different. Without an `element` column, atoms of
different types do. Without either, all atoms are alike. Magnetic moments and masses are
not taken into account.

The default tolerance suits relaxed crystals, which keep their symmetry to well below it.
If the atoms have moved more, as in a crystal at a temperature, you need a larger
tolerance to find the symmetry of the lattice.

## Results

`compute` returns a `SpaceGroupResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `number` | int32 | the number of the space group in the International Tables, 1 to 230 |
| `symbol` | str | its Hermann–Mauguin symbol, such as `"Fm-3m"` |
| `rotations` | (K, 3, 3) float64 | the rotations of the K symmetry operations, on Cartesian column vectors |
| `translations` | (K, 3) float64 | their translations in Å: operation k moves the point **r** to `rotations[k] @ r + translations[k]` |
| `equivalent` | (N,) int64 | for each atom, the first atom that is equivalent to it by symmetry |

A supercell has more operations than its primitive cell, because the translations of the
lattice inside it count too. The cubic cell of fcc, for example, has 192 operations, four
times the 48 of its primitive cell.

## Errors

The constructor raises `InvalidParameter` when the tolerance is not positive. `compute`
raises it

- when the box is not periodic in every direction;
- when the system has no atoms or more than 2000;
- when spglib finds no symmetry, for example because atoms overlap.

## Definition

The space group contains all rotations, reflections and translations that map the crystal
onto itself, each atom onto an atom of the same kind. spglib ([Togo et al.
2024](../reference/references.md#togo2024)) finds it from the lattice and the positions,
within the tolerance.
