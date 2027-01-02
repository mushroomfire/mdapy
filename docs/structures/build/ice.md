# Ice

`build_ice` builds ice whose hydrogen atoms are disordered, as in the ice that forms from
water. The oxygen atoms sit on a regular lattice, while the directions of the molecules are
random. They still obey the **ice rules**: each molecule donates two hydrogen bonds and
accepts two, and each hydrogen bond has exactly one hydrogen atom
([Bernal and Fowler 1933](../../reference/references.md#bernal1933),
[Pauling 1935](../../reference/references.md#pauling1935)). The cell has no net dipole.
`build_ice` builds only the geometry, without any potential or simulation.

```python
import mdapy as mp
from mdapy.build import build_ice
from mdapy.io import write

# hexagonal ice: 4 x 3 x 3 cells of 8 molecules, with TIP3P charges, bonds and angles
ice = build_ice("Ih", repeat=(4, 3, 3), water="TIP3P", seed=1)
write("ice.data", ice)  # a LAMMPS data file with atom_style full

# cubic ice in its measured geometry, without charges
cubic = build_ice("Ic", repeat=3, seed=1)
```

To start a melting or freezing simulation, you often need ice next to liquid water. Double
the box along z and let [`pack_molecules`](molecules.md) fill the empty half:

```python
import polars as pl
from mdapy.build import Block, pack_molecules
from mdapy.transform import unwrap

whole = unwrap(ice)  # no molecule cut by the faces of the box
lengths = whole.box.matrix.diagonal()
both = pack_molecules(
    whole.with_box(mp.Box(lengths * [1, 1, 2])),
    "TIP3P",
    density=1.0,
    region=Block(z=(lengths[2], None)),
    seed=1,
)
# the liquid has its own types of bonds and angles; give all water the same type
one = pl.lit(1, dtype=pl.Int32)
topology = both.topology
both = both.with_topology(
    mp.Topology(
        bonds=topology.bonds.with_columns(type=one),
        angles=topology.angles.with_columns(type=one),
    )
)
```

This draws the three structures:

```python
import numpy as np
from mdapy.transform import wrap
from mdapy.visualization import render, write_png

pictures = [
    render(
        system,
        representation="ball_and_stick",
        view=view,
        box_radius=0.08,
        width=width,
        height=450,
    )
    for system, view, width in (
        (ice, (0, 0, -1), 450),
        (cubic, (-1, -1, 0), 450),
        (wrap(both), (0, 1, 0), 350),
    )
]
write_png("images/ice.png", np.hstack(pictures))
```

![Hexagonal ice, cubic ice and ice next to liquid water](images/ice.png)

*Hexagonal ice seen along its c axis (left), cubic ice seen along a face diagonal (middle),
and hexagonal ice below liquid water (right). The two kinds of ice stack rings of six molecules
in different ways.*

The result is a starting structure. Relax it and equilibrate it with a potential of your
choice before you measure anything.

## Structures and cells

| `structure` | Ice | Oxygen lattice | Cell of 8 molecules |
|---|---|---|---|
| `"Ih"` | hexagonal | lonsdaleite | orthogonal, a × √3 a × c, with the c axis along z |
| `"Ic"` | cubic | diamond | cubic, edge a |

The default cell of ice Ih is a = 4.51842 Å and c = 7.35556 Å, measured at 250 K
([Röttger et al. 1994](../../reference/references.md#rottger1994)). Its density is
0.920 g/cm³. Ice Ic gets a = 6.3835 Å by default, which gives it the same density. For
another temperature or pressure, pass `a` and `c`, or `density`.

## Parameters

`build_ice(structure="Ih", repeat=(1, 1, 1), *, water="water", a=None, c=None, density=None, seed=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `structure` | str | `"Ih"` | | `"Ih"` or `"Ic"` |
| `repeat` | int32 or 3 int32 | `(1, 1, 1)` | | the number of cells along x, y and z |
| `water` | str | `"water"` | | the molecule: `"water"` in its measured geometry, or the model `"SPC/E"` or `"TIP3P"`, which also sets charges. See [Packing molecules](molecules.md#molecules) |
| `a` | float64 | see above | Å | the lattice constant |
| `c` | float64 | see above | Å | the lattice constant c of ice Ih. If you give only `a`, c/a stays |
| `density` | float64 | | g/cm³ | instead of `a` and `c`. c/a stays |
| `seed` | int64 or `numpy.random.Generator` | | | sets the directions of the molecules. The same seed gives the same structure |

## Results

`build_ice` returns a periodic `System` with 8 molecules in each cell, every molecule in the
order O, H, H.

- `molecule` numbers the molecules from 1, and the topology contains two bonds and one angle
  for each molecule.
- `charge` is present for `"SPC/E"` and `"TIP3P"`. A LAMMPS data file then uses atom_style
  `full`, and otherwise `molecular`.
- The atoms are wrapped into the box. `image` tells how to put together the molecules that
  the box cuts, for example with [`unwrap`](transform.md).
- The oxygen atoms are on the sites of the lattice, and the molecules are rigid, with the
  bond length and the angle of `water`. Each molecule lies in the plane of the two hydrogen
  bonds that it donates, and its bisector is along theirs. The H–O–H angle of `"water"` and
  `"TIP3P"` is smaller than the angle between two hydrogen bonds, so each O–H bond points
  about 2.5° off its hydrogen bond. The angle of `"SPC/E"` is that of regular tetrahedra.
- The dipole moments of the molecules add up to zero, to rounding.

For ice Ih with another c/a than that of regular tetrahedra, √(8/3), the molecules are oriented
as for regular tetrahedra. With the default cell the difference is about 0.1°.

You can check the oxygen lattice with [CHILL+](../../analysis/chill-plus.md):

```python
from mdapy.identify import ChillPlus

oxygen = ice.filter("element == 'O'")
types = ChillPlus().compute(oxygen).structure  # hexagonal_ice for every molecule
```

## How it works

The oxygen atoms and the hydrogen bonds form a network in which every site has four bonds.
A hydrogen atom close to one end of a bond gives the bond a direction, and the ice rules ask
for two bonds that point away from each site and two that point towards it. MDAPY starts
from a repeated pattern of one cell without a dipole. It then reverses random closed loops of
bonds that all point the same way round, which keeps the ice rules
([Rahman and Stillinger 1972](../../reference/references.md#rahman1972)). To find a loop, it
follows random outgoing bonds from a random molecule until the path meets itself
([Barkema and Newman 1998](../../reference/references.md#barkema1998)).

A loop and its reverse are equally likely to be chosen. After many loops, every configuration
that the moves can reach is therefore equally probable. Only loops that wind around the
periodic box change the dipole, and MDAPY returns a structure only when the dipole is zero.

- Up to 1000 molecules, the moves may pass through configurations with a dipole. For a cell
  of 16 molecules of ice Ih, a brute-force search finds 380 configurations without a dipole,
  and `build_ice` returns each of them equally often within the statistical noise.
- Above 1000 molecules, MDAPY refuses loops that would create a dipole. We have not proven
  that every configuration without a dipole can then be reached.

MDAPY draws two loops for each molecule, and at least 5000. On an Apple M5, 100 000
molecules take about 1.4 s.

## Errors

`build_ice` raises `InvalidParameter` when

- `structure` or `water` is unknown, or `repeat` is not a positive integer or three of them;
- `a`, `c` or `density` is not a positive number;
- `c` is given for ice Ic, or `density` together with `a` or `c`.

## See also

- [Packing molecules](molecules.md) builds liquid water.
- [Crystals](crystals.md) builds the lonsdaleite and diamond lattices themselves.
- [Topology](../topology.md) describes bonds and angles.
