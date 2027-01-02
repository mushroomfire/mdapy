# Crystals

`build_crystal` builds a perfect crystal in a periodic box. The crystal can consist of one
element or have different elements on its sublattices, and you can choose which crystal
directions lie along the box. For a structure that is not in its list,
[`build_from_space_group`](#space-group) builds the crystal from its space group.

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

And these are eight of the ordered and more complex structures:

```python
more = [
    build_crystal("l2_1", 5.95, elements=("Cu", "Mn", "Al"), repeat=(2, 2, 2)),
    build_crystal("a15", 4.56, elements=("Cr", "Si"), repeat=(3, 3, 3)),
    build_crystal("c15", 7.05, elements=("Mg", "Cu"), repeat=(2, 2, 2)),
    build_crystal("spinel", 8.08, elements=("Mg", "Al", "O")),
    build_crystal("d0_22", 3.85, elements=("Al", "Ti"), repeat=(3, 3, 2)),
    build_crystal("d0_19", 5.29, elements=("Ni", "Sn"), repeat=(3, 3, 3)),
    build_crystal("c14", 5.22, elements=("Mg", "Zn"), repeat=(3, 3, 2)),
    build_crystal("omega", 4.6, elements="Ti", repeat=(3, 3, 5)),
]
pictures = [
    render(
        c,
        radius=0.75 * element_radii(c["element"]),
        view=(1, 0.45, 0.25),
        zoom=0.82,
        width=400,
        height=400,
        legend=True,
    )
    for c in more
]
write_png(
    "images/crystals-more.png",
    np.vstack([np.hstack(pictures[:4]), np.hstack(pictures[4:])]),
)
```

![Eight ordered and complex crystal structures](images/crystals-more.png)

*Top: the Heusler alloy Cu<sub>2</sub>MnAl, Cr<sub>3</sub>Si of type A15, the Laves phase
MgCu<sub>2</sub> and the spinel MgAl<sub>2</sub>O<sub>4</sub>. Bottom: Al<sub>3</sub>Ti,
Ni<sub>3</sub>Sn, the Laves phase MgZn<sub>2</sub> and the omega phase of titanium.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `structure` | str | | | one of the structures below |
| `a` | float64 | | Å | the lattice constant |
| `c` | float64 | `None` | Å | the lattice constant $c$ of a tetragonal or hexagonal structure. The default is the ideal value in the tables below; bct, graphite and graphene have no default, so you must give it |
| `elements` | str or sequence of str | `"X"` | | the element of every atom, or one element for each sublattice, in the order of the table |
| `orientation` | three directions | `None` | | the crystal directions along the three box vectors. By default the box is the cell listed below |
| `repeat` | int32 or (3,) int32 | (1, 1, 1) | | the number of periods along each box vector, or along all three |

These structures are available. If you give a single element, it fills every sublattice.
The names in parentheses are the elements of a typical compound, in the order in which you give
them:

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
| `"d0_3"` | cubic | 16 | (Fe, Al) of Fe<sub>3</sub>Al; one element gives bcc |
| `"l2_1"` | cubic | 16 | (Cu, Mn, Al) of the Heusler alloy Cu<sub>2</sub>MnAl |
| `"a15"` | cubic | 8 | (Cr, Si) of Cr<sub>3</sub>Si; one element gives β-W |
| `"c15"` | cubic | 24 | (Mg, Cu) of the Laves phase MgCu<sub>2</sub> |
| `"spinel"` | cubic | 56 | (Mg, Al, O) of MgAl<sub>2</sub>O<sub>4</sub> |
| `"hcp"` | hexagonal | 2 | the two layers |
| `"wurtzite"` | hexagonal | 4 | (Zn, O) |
| `"lonsdaleite"` | hexagonal | 4 | |
| `"graphite"` | hexagonal | 4 | the two sites of each layer: with two elements like hexagonal BN, unlike atoms above each other |
| `"graphene"` | hexagonal | 2 | the two sites: with two elements hexagonal BN |

The tetragonal and the further hexagonal structures have a default $c/a$ of their own:

| Structure | Cell | Atoms | Default $c/a$ | Sublattices |
|---|---|---|---|---|
| `"l1_0"` | tetragonal | 4 | 1 | (Cu, Au) of CuAu, in layers along $z$ |
| `"d0_22"` | tetragonal | 8 | 2 | (Al, Ti) of Al<sub>3</sub>Ti |
| `"bct"` | tetragonal | 2 | none | corner, center |
| `"d0_19"` | hexagonal | 8 | $\sqrt{2/3}$ | (Ni, Sn) of Ni<sub>3</sub>Sn |
| `"c14"` | hexagonal | 12 | $\sqrt{8/3}$ | (Mg, Zn) of the Laves phase MgZn<sub>2</sub> |
| `"c36"` | hexagonal | 24 | $\sqrt{32/3}$ | (Mg, Ni) of the Laves phase MgNi<sub>2</sub> |
| `"nias"` | hexagonal | 4 | $\sqrt{8/3}$ | (Ni, As) of NiAs, type B8<sub>1</sub> |
| `"omega"` | hexagonal | 3 | $\sqrt{3/8}$ | the atom at the corner, the two atoms of the honeycomb |

Where the symmetry leaves an internal coordinate free, as in the Laves phases `"c14"` and
`"c36"`, in D0<sub>19</sub> and for the oxygen of spinel, the structure takes the ideal
value, at which the nearest neighbors of a kind are equally far. Real compounds differ a
little from it. To use the measured values, build the crystal
[from its space group](#space-group).

The cubic cell has the lattice vectors $a\,\mathbf x$, $a\,\mathbf y$ and $a\,\mathbf z$,
and the tetragonal cell $a\,\mathbf x$, $a\,\mathbf y$ and $c\,\mathbf z$.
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
- **Tetragonal and hexagonal crystals.** The directions only have to be linearly
  independent. The first lies along x and the second in the xy plane. The box is orthogonal
  only if the directions are. A tetragonal direction is three integers $[uvw]$ in units of
  the cell vectors, so $[101]$ is not normal to the plane $(101)$.

Along each direction, the length of the box is the shortest translation that moves every
atom onto an atom of the same element. In fcc and bcc crystals of one element this is, for
example, $\tfrac12[110]$ and $\tfrac12[111]$. In CsCl it is the whole $[111]$, because
half of it would move Cs onto Cl.

## From a space group { #space-group }

Any crystal is fixed by its space group, its lattice parameters and the positions of its
inequivalent atoms, which papers and databases list. `build_from_space_group` returns the
conventional cell of such a crystal:

```python
from mdapy.build import build_from_space_group

# rutile TiO2: Ti on 2a, O on 4f with x = 0.3048
rutile = build_from_space_group(
    "P4_2/mnm", ["Ti", "O"], [(0, 0, 0), (0.3048, 0.3048, 0)], a=4.594, c=2.959
)
assert len(rutile) == 6

# corundum Al2O3 in hexagonal axes, by the number of its group
corundum = build_from_space_group(
    167, ["Al", "O"], [(0, 0, 0.3522), (0.3064, 0, 0.25)], a=4.759, c=12.991
)
assert len(corundum) == 30
```

The positions are fractional coordinates of one atom of each set of equivalent atoms. MDAPY
applies the operations of the space group, which come from the database of spglib, and counts
images closer than `tolerance` as one atom. So a special position given with rounded digits,
such as 0.3333 for 1/3, becomes one atom. Use [`replicate`](transform.md) for a larger box.

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `space_group` | int32 or str | | | the number, 1 to 230, or the Hermann-Mauguin symbol, such as `"Fm-3m"` or `"P6_3/mmc"` |
| `elements` | str or sequence of str | | | the element of each position, or of all of them |
| `positions` | (N, 3) float64 | | | the fractional coordinates of the inequivalent atoms |
| `a`, `b`, `c` | float64 | `None` | Å | the lattice constants; `a` is always needed |
| `alpha`, `beta`, `gamma` | float64 | `None` | degrees | the angles of the cell |
| `setting` | str | `None` | | the choice of the setting, see below |
| `tolerance` | float64 | 0.01 | Å | the distance within which atoms are on the same place |

You can leave out the lattice parameters that the crystal system fixes. A cubic group needs
only `a`, a tetragonal or hexagonal one `a` and `c`, an orthorhombic one `a`, `b` and `c`, and
a monoclinic one also the angle of its unique axis, `beta` by default. A triclinic group needs
all six.

### Settings { #settings }

Many space groups can be described in more than one way, and the same coordinates then mean
different crystals. By default MDAPY takes the standard setting of the International Tables:

- **Origin choice 2**, at a center of inversion, where a group has two origins. For example,
  silicon in `Fd-3m` is at (1/8, 1/8, 1/8). Databases and programs do not agree on this, and
  pymatgen takes origin choice 1 for `Fd-3m`, so check the origin of your source.
- **Hexagonal axes** for the rhombohedral groups.
- **Unique axis b** for the monoclinic groups.

Give `setting` to choose another one, with the name that spglib uses: `"1"` for the first origin,
`"R"` for rhombohedral axes, where you give `a` and `alpha`, or `"c1"` for a unique axis c.
The symbol of another setting, such as `"Pbnm"` for `"Pnma"`, also selects that setting.

```python
diamond = build_from_space_group(227, "Si", (0, 0, 0), a=5.43, setting="1")
assert len(diamond) == 8
```

## Results

`build_crystal` and `build_from_space_group` return a [`System`](../system.md) with an
`element` column, in a box that is periodic in every direction. The box of
`build_from_space_group` has the vector $a$ along x and $b$ in the xy plane. The atoms are ordered by z, then y, then x, that is, plane
by plane and row by row. Rounding does not disturb this order: atoms of one plane or row
are recognized even if their coordinates differ in the last digits.

## Errors

`build_crystal` raises `InvalidParameter` when

- the structure or an element is unknown, or the structure does not take this number of
  elements;
- a lattice constant is not positive, `c` is given for a cubic structure, or `c` is
  missing for bct, graphite or graphene;
- `orientation` is not three directions of integers, or one of them is zero;
- the directions are not orthogonal in a cubic crystal, or are linearly dependent in a
  tetragonal or hexagonal one;
- a hexagonal direction of four integers has $h + k + i \ne 0$;
- `repeat` is not a positive integer or three of them.

`build_from_space_group` raises `InvalidParameter` when

- the space group, the setting or an element is unknown;
- a lattice parameter that the crystal system needs is missing, or one contradicts it, for
  example `b` differs from `a` in a cubic group;
- no cell has the angles that you gave;
- two positions are on the same place, or equivalent by symmetry.

It warns when atoms lie closer than 0.5 Å, which usually means that a special position has too
few digits.

## See also

- atomsk [`--create`](https://atomsk.univ-lille.fr/doc/en/mode_create.html) builds the
  same crystals. The two differ for bcc with two elements along $[hkl]$ with $h$, $k$ and
  $l$ all odd: atomsk takes $\tfrac12[hkl]$ as the period, which puts one element onto the
  other, while `build_crystal` keeps the CsCl order, as with `"cscl"`.
- LAMMPS [`lattice`](https://docs.lammps.org/lattice.html) with `orient` does the same in
  a LAMMPS script.
- [Surfaces and slip systems](slip-systems.md) lists the orientations of the common
  surfaces and slip planes.
