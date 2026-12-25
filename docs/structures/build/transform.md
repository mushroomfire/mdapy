# Periodic copies and images

Three functions of `mdapy.transform` deal with the periodic box. `replicate` repeats a
system along its periodic directions, as LAMMPS `replicate` does. `wrap` moves atoms that
are outside the box back into it, and `unwrap` does the reverse: it puts atoms where they
would be if they had never been wrapped.

```python
import mdapy as mp
from mdapy.transform import replicate, unwrap, wrap

box = mp.Box([[4.0, 0, 0], [1.0, 4.0, 0], [0, 0, 4.0]])
system = mp.System([[0.5, 0.5, 0.5], [3.9, 2.0, 2.0]], box, elements="Cu")
system = system.with_columns(id=[1, 2], image=[[0, 0, 0], [-1, 0, 0]])

bigger = replicate(system, (2, 3, 1))  # 12 atoms, ids 1 to 12
bigger.box.matrix  # rows 2a, 3b and c
inside = wrap(system)  # fractional coordinates in [0, 1), image flags updated
moved = unwrap(system)  # the second atom at x = -0.1, image flags zero
```

`replicate` numbers the copies along **a** first. To show this, the next example repeats a
cell of graphene with two atoms 4 × 3 times and colors each copy by its number:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.visualization import render

cell = build_crystal("graphene", 2.46, c=10.0, elements="C")
sheet = replicate(cell, (4, 3, 1))
copy = np.arange(len(sheet)) // len(cell)  # the copy of each atom
render(
    sheet,
    "images/replicate.png",
    color=copy,
    colormap="labels",
    representation="ball_and_stick",
    view="top",
    legend="copy",
    width=900,
    height=560,
)
```

![Copies of a graphene cell](images/replicate.png)

*The sheet seen from above, with one color for each copy. Copy 0 is at the origin, the
next copies follow to its right along **a**, and the next rows lie above along **b**.*

## Parameters

| Function | Name | Type | Meaning |
|---|---|---|---|
| `replicate(system, repeat)` | `repeat` | int32 or (3,) int32 | the number of copies along **a**, **b** and **c**, at least 1. It can be above 1 only along periodic directions |
| `wrap(system)` | | | |
| `unwrap(system)` | | | needs an `image` column |

Each function returns a new `System`.

## Results

### replicate

The new box has the lattice vectors $n_a\mathbf a$, $n_b\mathbf b$ and $n_c\mathbf c$ and
the same origin, where $n_a$, $n_b$ and $n_c$ are the numbers of copies (`repeat`).

- **Order of the atoms.** Let $N$ be the number of atoms in the original. The copy that is
  the $i$-th along **a**, the $j$-th along **b** and the $l$-th along **c**, counted from
  0, has the number $k = i + n_a (j + n_b l)$. Its atoms are the rows $kN$ to
  $kN + N - 1$, in the order of the original.
- **Positions.** The atoms of a copy are moved by $i\mathbf a + j\mathbf b + l\mathbf c$.
  Without an `image` column they are not wrapped. With one, MDAPY starts from the
  unwrapped positions, wraps the moved atoms into the new box and sets their new image
  flags. A molecule whose unwrapped positions are in one piece is therefore in one piece
  in every copy.
- **Ids and molecules.** The `id` of an atom in copy $k$ is that of the original plus $k$
  times the largest `id`. `molecule` numbers above 0 change in the same way, and 0, which
  means no molecule, stays 0.
- **Topology.** With an `image` column, the bonds, angles, dihedrals and impropers of copy
  $k$ join atoms of copy $k$. The image flags must then place bonded atoms next to each
  other. In a crystal with bonds across the boundary they usually do not, so drop the
  `image` column first. Without this column, each atom of a term is taken where it is
  nearest to the first atom of the term. If a bond crosses a periodic boundary of the
  original box, it therefore joins atoms of two neighboring copies.
- **Everything else.** Other columns are copied. `info` is kept, except for `energy`,
  `virial` and `entropy_term`, which describe the original system as a whole.

### wrap and unwrap

`wrap` moves each atom by whole lattice vectors, so that its fractional coordinates along
the periodic directions are in $[0, 1)$. If there is an `image` column, it is updated, so
the unwrapped positions stay the same.

`unwrap` adds the image flags times the lattice vectors to each position and sets the
image flags to zero.

Neither of them changes the topology.

## Errors

`replicate` raises
[`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter) when
`repeat` is not one or three positive integers, or when it is above 1 along a direction
that is not periodic. `unwrap` raises
[`MissingProperty`](../../reference/api/utilities.md#mdapy.errors.MissingProperty) when
there is no `image` column.

## See also

- LAMMPS [replicate](https://docs.lammps.org/replicate.html) does the same in a LAMMPS
  script.
