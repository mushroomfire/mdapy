# Crystals

`build_crystal` builds a perfect crystal in a periodic box. The crystal can consist of one
element or have different elements on its sublattices, and you can choose which crystal
directions lie along the box.

```python
from mdapy.build import build_crystal

copper = build_crystal("fcc", 3.615, elements="Cu", repeat=(10, 10, 10))

# x along [110], y along [-112], z along [1-11]
oriented = build_crystal(
    "fcc", 3.615, elements="Cu", orientation=[(1, 1, 0), (-1, 1, 2), (1, -1, 1)]
)

salt = build_crystal("rocksalt", 5.64, elements=("Na", "Cl"), repeat=(4, 4, 4))

# hcp in an orthogonal box: x along [10-10], y along [-12-10], z along [0001]
magnesium = build_crystal(
    "hcp",
    3.21,
    c=5.21,
    elements="Mg",
    orientation=[(1, 0, -1, 0), (-1, 2, -1, 0), (0, 0, 0, 1)],
    repeat=(6, 10, 6),
)
```

This draws eight of the structures with the
[renderer](../../analysis/visualization/rendering.md):

```python
import numpy as np
from mdapy.visualization import element_radii, render, write_png

crystals = [
    build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3)),
    build_crystal("bcc", 2.87, elements="Fe", repeat=(4, 4, 4)),
    build_crystal("hcp", 3.21, elements="Mg", repeat=(4, 4, 3)),
    build_crystal("diamond", 5.43, elements="Si", repeat=(2, 2, 2)),
    build_crystal("rocksalt", 5.64, elements=("Na", "Cl"), repeat=(2, 2, 2)),
    build_crystal("perovskite", 3.9, elements=("Sr", "Ti", "O"), repeat=(3, 3, 3)),
    build_crystal("wurtzite", 3.25, c=5.21, elements=("Zn", "O"), repeat=(4, 4, 3)),
    build_crystal("graphite", 2.46, c=6.7, elements="C", repeat=(6, 6, 2)),
]
pictures = [
    render(
        c,
        radius=0.75 * element_radii(c["element"]),
        view=(1, 0.45, 0.25),  # along the body diagonal, atoms hide those behind them
        zoom=0.82,  # room for the legend
        width=400,
        height=400,
        legend=True,
    )
    for c in crystals
]
write_png(
    "images/crystals.png", np.vstack([np.hstack(pictures[:4]), np.hstack(pictures[4:])])
)
```

![Eight crystal structures](images/crystals.png)

*Top: fcc copper, bcc iron, hcp magnesium and diamond silicon. Bottom: rocksalt NaCl,
perovskite SrTiO<sub>3</sub>, wurtzite ZnO and graphite. The spheres have three quarters
of the display radii, so that you can also see the inner atoms.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `structure` | str | | | one of the structures below |
| `a` | float64 | | Å | the lattice constant |
| `c` | float64 | `None` | Å | the lattice constant $c$ of a hexagonal structure. The default is the ideal value $\sqrt{8/3}\,a$; graphite and graphene have no default, so you must give it |
| `elements` | str or sequence of str | `"X"` | | the element of every atom, or one element for each sublattice, in the order of the table |
| `orientation` | three directions | `None` | | the crystal directions along the three box vectors. By default the box is the cell listed below |
| `repeat` | int32 or (3,) int32 | (1, 1, 1) | | the number of periods along each box vector, or along all three |

These structures are available. If you give a single element, it fills every sublattice:

| Structure | Cell | Atoms | Sublattices |
|---|---|---|---|
| `"sc"` | cubic | 1 | |
| `"bcc"` | cubic | 2 | corner, center: with two elements CsCl |
| `"fcc"` | cubic | 4 | the planes $z = 0$ and $z = a/2$: with two elements L1<sub>0</sub> |
| `"diamond"` | cubic | 8 | the two fcc lattices: with two elements zincblende |
| `"cscl"` | cubic | 2 | (Cs, Cl) |
| `"rocksalt"` | cubic | 8 | (Na, Cl) |
| `"zincblende"` | cubic | 8 | (Zn, S) |
| `"fluorite"` | cubic | 12 | (Ca, F) |
| `"l1_2"` | cubic | 4 | (Ni, Al) of Ni<sub>3</sub>Al |
| `"perovskite"` | cubic | 5 | (A, B, O) of ABO<sub>3</sub>, B at the corners |
| `"hcp"` | hexagonal | 2 | the two layers |
| `"wurtzite"` | hexagonal | 4 | (Zn, O) |
| `"lonsdaleite"` | hexagonal | 4 | |
| `"graphite"` | hexagonal | 4 | the two sites of each layer: with two elements like hexagonal BN, unlike atoms above each other |
| `"graphene"` | hexagonal | 2 | the two sites: with two elements hexagonal BN |

The cubic cell has the lattice vectors $a\,\mathbf x$, $a\,\mathbf y$ and $a\,\mathbf z$.
The hexagonal cell has $\mathbf a_1 = a\,\mathbf x$,
$\mathbf a_2 = a(-\tfrac12\,\mathbf x + \tfrac{\sqrt3}{2}\,\mathbf y)$ and
$\mathbf c = c\,\mathbf z$, so its box is not orthogonal.

### Orientation

In a cubic crystal, a direction of `orientation` is three integers $[hkl]$. In a hexagonal
crystal it is three integers $[uvw]$ or four integers $[hkil]$ with $h + k + i = 0$, and
$[hkil]$ means $[uvw] = [2h + k,\; h + 2k,\; l]$. MDAPY divides each direction by its
common factors, so $[220]$ is the same as $[110]$.

- **Cubic crystals.** The three directions must be orthogonal. The box is orthogonal too,
  with the first direction along x, the second along y and the third along z. If the
  directions are left-handed, you get the mirror image of the crystal, which is the same
  crystal.
- **Hexagonal crystals.** The directions only have to be linearly independent. The first
  lies along x and the second in the xy plane. The box is orthogonal only if the
  directions are.

Along each direction, the length of the box is the shortest translation that moves every
atom onto an atom of the same element. In fcc and bcc crystals of one element this is, for
example, $\tfrac12[110]$ and $\tfrac12[111]$. In CsCl it is the whole $[111]$, because
half of it would move Cs onto Cl.

## Results

`build_crystal` returns a [`System`](../system.md) with an `element` column, in a box that
is periodic in every direction. The atoms are ordered by z, then y, then x, that is, plane
by plane and row by row. Rounding does not disturb this order: atoms of one plane or row
are recognized even if their coordinates differ in the last digits.

## Errors

`build_crystal` raises `InvalidParameter` when

- the structure or an element is unknown, or the structure does not take this number of
  elements;
- a lattice constant is not positive, `c` is given for a cubic structure, or `c` is
  missing for graphite or graphene;
- `orientation` is not three directions of integers, or one of them is zero;
- the directions are not orthogonal in a cubic crystal, or are linearly dependent in a
  hexagonal one;
- a hexagonal direction of four integers has $h + k + i \ne 0$;
- `repeat` is not a positive integer or three of them.

## See also

- atomsk [`--create`](https://atomsk.univ-lille.fr/doc/en/mode_create.html) builds the
  same crystals. The two differ for bcc with two elements along $[hkl]$ with $h$, $k$ and
  $l$ all odd: atomsk takes $\tfrac12[hkl]$ as the period, which puts one element onto the
  other, while `build_crystal` keeps the CsCl order, as with `"cscl"`.
- LAMMPS [`lattice`](https://docs.lammps.org/lattice.html) with `orient` does the same in
  a LAMMPS script.
- [Surfaces and slip systems](slip-systems.md) lists the orientations of the common
  surfaces and slip planes.
