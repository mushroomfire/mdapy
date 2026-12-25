# Simulation box

A `Box` consists of three lattice vectors, the position of one corner, and whether each
direction is periodic. A box never changes. Operations that would change it return a new
one.

```python
import numpy as np
from mdapy import Box

box = Box([10.0, 10.0, 12.0])  # orthogonal box
hexagonal = Box.from_lengths_angles(2.5, 2.5, 4.0, gamma=120.0)
slab = Box(np.diag([10.0, 10.0, 30.0]), pbc=[True, True, False])

positions = np.array([[11.0, -1.0, 5.0], [3.0, 4.0, 25.0]])
wrapped, image = box.wrap(positions)
# wrapped: [[1, 9, 5], [3, 4, 1]]   image: [[1, -1, 0], [0, 0, 2]]
box.minimum_image([[9.0, 0.0, 0.0]])  # [[-1, 0, 0]]
```

## Creating a box

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `matrix` | float64, (3,) float64 or (3, 3) float64 | | Å | The size and shape of the box. One number makes a cube, and three numbers make an orthogonal box. A (3, 3) array makes a general box; its **rows** are the lattice vectors **a**, **b**, **c**. |
| `origin` | (3,) float64 | (0, 0, 0) | Å | The corner from which the lattice vectors start. |
| `pbc` | bool or (3,) bool | `True` | | Whether the box is periodic along **a**, **b** and **c**. |

You can also create a box in one of these ways:

| Constructor | Meaning |
|---|---|
| `Box.from_lengths_angles(a, b, c, alpha=90, beta=90, gamma=90, origin, pbc)` | From the edge lengths in Å and the angles in degrees (alpha between **b** and **c**, beta between **a** and **c**, gamma between **a** and **b**). **a** lies along x and **b** in the xy plane. |
| `Box.from_lammps(lo, hi, tilt=(0, 0, 0), pbc)` | From the LAMMPS bounds `(xlo, ylo, zlo)`, `(xhi, yhi, zhi)` and the tilt factors `(xy, xz, yz)`. |
| `Box.enclosing(positions, padding=1.0)` | A non-periodic orthogonal box around a set of positions, for molecules and clusters. |

`Box` raises
[`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter) when the
lattice vectors are not finite, have the wrong shape or are linearly dependent, and when
`origin` or `pbc` is invalid.

## Properties

| Name | Type | Unit | Meaning |
|---|---|---|---|
| `matrix` | (3, 3) float64 | Å | The lattice vectors, one per row. |
| `origin` | (3,) float64 | Å | The corner of the box from which the vectors start. |
| `pbc` | (3,) bool | | Whether each direction is periodic. |
| `inverse` | (3, 3) float64 | 1/Å | The inverse of `matrix`. |
| `volume` | float64 | Å³ | The volume. |
| `lengths` | (3,) float64 | Å | The lengths of **a**, **b**, **c**. |
| `angles` | (3,) float64 | degree | The angles alpha, beta, gamma. |
| `thickness` | (3,) float64 | Å | The distance between each pair of opposite faces. |
| `is_orthogonal` | bool | | Whether the lattice vectors lie along +x, +y, +z. |

The arrays are read-only. Two boxes are equal under `==` only when all their values are
identical. To compare them within a tolerance, use `box.allclose(other)`.

## Coordinates

| Method | Returns |
|---|---|
| `to_fractional(positions)` | The coordinates in units of the lattice vectors, relative to `origin`. |
| `to_cartesian(fractional)` | The positions in Å. |
| `wrap(positions)` | `(wrapped, image)`: the positions moved into the box along periodic directions, and the integer image flags. |
| `minimum_image(vectors)` | The shortest periodic image of each displacement vector. |
| `to_lammps()` | The box in the restricted triclinic form of LAMMPS, and the rotation to apply to positions and other vectors. |

## Conventions

The lattice vectors are the rows of the matrix \(H\). A position \(\mathbf r\) then has
the fractional coordinates \(\mathbf s = (\mathbf r - \mathbf r_0) H^{-1}\), where
\(\mathbf r_0\) is the origin.

**Wrapping** moves a position into the box along the periodic directions. The image flags
\(\mathbf n = \lfloor \mathbf s \rfloor\) say in which periodic image of the box the
position was, and are zero along the other directions. Along the periodic directions, the
wrapped position has \(0 \le s_i < 1\). The original position is
\(\mathbf r = \mathbf r_\text{wrapped} + \mathbf n H\), up to rounding.

The **minimum image** of a vector is its shortest periodic image. `minimum_image` finds it
in a box of any shape, however strongly it is tilted.

The **thickness** along lattice vector \(i\) is the distance between the two faces that
the other two vectors span.

**LAMMPS form.** LAMMPS needs **a** along +x, **b** in the xy plane and positive diagonal
entries: \(H' = \begin{pmatrix} l_x & 0 & 0\\ xy & l_y & 0\\ xz & yz & l_z
\end{pmatrix}\). `to_lammps()` rotates the box into this form, \(H' = HQ\). The result has
the bounds `lo` and `hi`, the tilt factors `tilt` and the matrix \(Q\) as `rotation`.
Rotate positions, velocities and all other vectors in the same way: \(\mathbf v\) becomes
\(\mathbf v Q\).

A box that already has this form is not rotated, and \(Q\) is the identity. LAMMPS rejects
left-handed lattice vectors, so `to_lammps()` first swaps **b** and **c** to make them
right-handed. They still describe the same lattice.
