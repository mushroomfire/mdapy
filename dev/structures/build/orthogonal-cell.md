# Orthogonal cells

Some programs and methods need a box with right angles. `mdapy.transform.orthogonal_cell`
finds such a box for a crystal, with its vectors along x, y and z. For example, the
hexagonal cell of a metal, with 120° between **a** and **b**, becomes a rectangular one.
Along each axis the function takes the shortest combination of the lattice vectors of the
box that lies along it, as atomsk's orthogonal cell does.

```python
from mdapy.build import build_crystal
from mdapy.transform import orthogonal_cell, replicate

magnesium = build_crystal("hcp", 3.21, c=5.21, elements="Mg")  # 2 atoms
cell = orthogonal_cell(magnesium)
len(cell)  # 4
cell.box.lengths  # Å, [3.21, 5.56, 5.21]: a, a √3 and c

many = replicate(magnesium, (2, 2, 1))
len(orthogonal_cell(many))  # 16: the box of 2 × 2 cells gives 2a and 2a √3
len(orthogonal_cell(many, minimal=True))  # 4: from the primitive cell
```

This draws the hexagonal and the orthogonal cell, each repeated 3 × 3 times:

```python
import numpy as np
from mdapy.visualization import render, write_png

pictures = [
    render(replicate(system, (3, 3, 1)), width=500, height=500, view="top")
    for system in (magnesium, cell)
]
write_png("images/orthogonal-cell.png", np.hstack(pictures))
```

![A hexagonal and an orthogonal cell of magnesium](images/orthogonal-cell.png)

*Magnesium seen along z. Left: 3 × 3 hexagonal cells of two atoms. Right: 3 × 3 orthogonal
cells of four atoms.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | a crystal in a box periodic in every direction |
| `minimal` | bool | `False` | | whether to start from the [primitive cell](../../properties/phonons.md) of the crystal, which gives the smallest orthogonal cell. By default the function starts from the box, as atomsk does, so a box of several periods gives a larger cell |
| `max_search` | int32 | 20 | | the largest multiple of each lattice vector in the combinations that are tried |
| `tolerance` | float64 | 1e-6 | Å | how far a combination may lie from an axis |

Not every crystal has an orthogonal cell in the x, y and z directions: it needs a lattice
vector along each of them. A crystal built along its axes has these vectors, but one that
was turned by an arbitrary angle does not.

## Results

The function returns a `System` whose box has its three vectors along x, y and z and the
origin of the original box. It is filled with copies of the original atoms, or of those of
the primitive cell with `minimal`, and every column is copied. If the box it starts from
is already orthogonal along x, y and z, that system is returned as it is: the original
crystal, or its primitive cell with `minimal`.

- **Ids and molecules.** The `id`s of each copy, and its `molecule` numbers above 0, are
  offset by the largest one of the original, as in [`replicate`](transform.md#results).
- **Image flags.** With an `image` column, the atoms are placed by their unwrapped
  positions and get the image flags of the new box.
- **Topology.** Each bond, angle, dihedral and improper joins atoms that lie next to each
  other. The image flags say which they are. Without an `image` column, or where the flags
  make a bond longer than the nearest periodic image would, each atom of a term is taken at
  the image nearest to its first atom, as in [`replicate`](transform.md#replicate). The
  primitive cell of `minimal` cannot hold terms that join
  atoms of different primitive cells, and the function then raises an error. Without
  `minimal` they are kept.
- **Global values.** `info` is kept, except for `energy`, `virial` and `entropy_term`,
  which describe the original system as a whole.

## Errors

`orthogonal_cell` raises
[`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter) when

- the box is not periodic in every direction;
- no combination of lattice vectors within `max_search` lies along one of the axes;
- `max_search` is not a positive integer, or `tolerance` is not positive;
- `minimal` is used and a bond or another term of the topology joins atoms of different
  primitive cells.

## See also

- [Periodic copies and images](transform.md) repeats a box along its own vectors.
- atomsk has the same [orthogonal
  cell](https://atomsk.univ-lille.fr/doc/en/option_orthocell.html).
