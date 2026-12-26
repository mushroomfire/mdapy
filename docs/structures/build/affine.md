# Affine transformation

With `mdapy.transform.affine` you can move, rotate, shear or scale a system, as with
OVITO's affine transformation modifier. The transformation applies to the atoms, to their
vectors such as velocities, and to the box.

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.transform import affine

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))
shear = [[1.0, 0.3, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
sheared = affine(crystal, shear)  # x gains 0.3 y; the box shears with the atoms
angle = np.radians(45)
turn = [
    [np.cos(angle), -np.sin(angle), 0],
    [np.sin(angle), np.cos(angle), 0],
    [0, 0, 1],
]
turned = affine(crystal, turn, translation=(10.0, 0.0, 0.0))  # about z, then moved
top = crystal["positions"][:, 2] > 10
moved = affine(crystal, np.eye(3), (0.0, 0.0, 3.0), box=False, atoms=top)
```

This draws the crystal as it was built, sheared and turned:

```python
from mdapy.visualization import render, write_png

pictures = [
    render(system, width=500, height=500, view="top")
    for system in (crystal, sheared, turned)
]
write_png("images/affine.png", np.hstack(pictures))
```

![A crystal, sheared and turned](images/affine.png)

*Copper seen along z. Left: as built. Middle: sheared in x by 0.3 times y. Right: turned
by 45° about z. The box follows the atoms.*

## Parameters

`affine(system, matrix, translation=(0, 0, 0), *, box=True, vectors=("velocities", "forces", "displacement"), atoms=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the system to transform |
| `matrix` | (3, 3) float64 | | | the linear part $M$, which is applied to Cartesian column vectors |
| `translation` | (3,) float64 | zero | Å | the translation $\mathbf t$ |
| `box` | bool | `True` | | whether the box is transformed too |
| `vectors` | sequence of str | `velocities`, `forces`, `displacement` | | the columns of vectors that $M$ is applied to. Columns that the system does not have are skipped |
| `atoms` | (N,) bool or indices | all atoms | | the atoms that move, with their vectors |

## Results

`affine` returns a new `System`:

- The position $\mathbf x$ of each atom that moves becomes $M\mathbf x + \mathbf t$.
- Each vector $\mathbf v$ of these atoms, in the columns of `vectors`, becomes
  $M\mathbf v$. The translation does not change it.
- With `box=True`, the lattice vectors become $M\mathbf a$, $M\mathbf b$ and $M\mathbf c$,
  and the origin becomes $M\mathbf o + \mathbf t$. This happens even if only some of the
  atoms move. The atoms that move keep their fractional coordinates, and their image flags
  stay valid.
- The other columns, the topology and `info` do not change.

After a rotation, magnetic moments in the column `magmoms` turn too if you name it in
`vectors`, as in `vectors=("velocities", "forces", "displacement", "magmoms")`. A `stress` or
`virial` in `info` and columns of tensors stay in the old axes.

If you know the new box instead of the matrix, use
`system.with_box(box, scale_positions=True)`. The atoms then keep their fractional
coordinates in the box you give.

## Errors

`affine` raises
[`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter) when

- `matrix` is not (3, 3) or not finite, or it is singular and the box is transformed too;
- `translation` is not three finite numbers;
- `atoms` is not a mask or indices of the system;
- a column of `vectors` does not have three numbers per atom.

## See also

- OVITO's [affine
  transformation](https://www.ovito.org/manual/reference/pipelines/modifiers/affine_transformation.html)
  is the corresponding modifier.
- [Periodic copies and images](transform.md) moves atoms by whole lattice vectors.
