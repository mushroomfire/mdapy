# Atomic displacement

The atomic displacement tells how far and in which direction each atom has moved from its
position in a reference configuration, such as the first frame of a run. It shows which
atoms moved in a deformation, near a sliding surface or around a defect. In MDAPY it is
the class `AtomicDisplacement`, which matches the atoms by their ids and takes the nearest
image across a periodic boundary:

```python
import numpy as np
from mdapy.analysis import AtomicDisplacement
from mdapy.build import build_crystal

reference = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 16))
reference = reference.with_columns(id=np.arange(1, len(reference) + 1))

# the crystal twisted about z: each layer turned by an angle that grows with z
center = reference.box.matrix.diagonal()[:2] / 2
x = reference["positions"]
angle = 0.2 * x[:, 2] / reference.box.matrix[2, 2]
c, s = np.cos(angle), np.sin(angle)
turned = x.copy()
turned[:, 0] = center[0] + c * (x[:, 0] - center[0]) - s * (x[:, 1] - center[1])
turned[:, 1] = center[1] + s * (x[:, 0] - center[0]) + c * (x[:, 1] - center[1])
twisted = reference.with_columns(positions=turned)

result = AtomicDisplacement(reference).compute(twisted)
result.displacement  # (N, 3) Å
result.magnitude  # Å, largest at the top, far from the axis
twisted = twisted.with_columns(result)  # displacement, displacement_magnitude
```

```python
from mdapy.visualization import render

render(
    twisted,
    "images/displacement.png",
    color="displacement_magnitude",
    colormap="plasma",
    view=[1, -1, 0.6],
    width=500,
    height=600,
    legend="displacement (Å)",
)
```

![Displacements of a twisted crystal](images/displacement.png)

*The twisted crystal, colored by the length of the displacements. It is zero at the bottom
and grows with the height and with the distance from the axis.*

## Parameters

`AtomicDisplacement(reference, *, minimum_image=True, affine=False)`

| Name | Type | Default | Meaning |
|---|---|---|---|
| `reference` | `System` | | the reference configuration |
| `minimum_image` | bool | `True` | along each periodic direction, take the periodic image of the reference position that is nearest to the atom |
| `affine` | bool | `False` | map the current positions into the reference box first, which removes the homogeneous deformation of the box |

`compute(system)` takes the current configuration. If both systems have an `id` column,
the atoms are matched by it and may be in any order. The system may then hold only some of
the atoms of the reference. Without ids, both systems must have the same atoms in the same
order.

With `minimum_image=True`, an atom must have moved less than half the box, because only
the nearest image is considered. For longer paths, use unwrapped positions and
`minimum_image=False`.

## Results

`compute` returns an `AtomicDisplacementResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `displacement` | (N, 3) float64 | the displacement of each atom in Å, in the order of the system; its column `displacement` |
| `magnitude` | (N,) float64 | its length in Å; its column `displacement_magnitude` |

## Errors

`compute` raises `InvalidParameter`

- when the id of an atom is not in the reference; this error is also a
  [`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty), as in the
  other analyses with a reference;
- when an id repeats in one of the two systems;
- when the two systems have different numbers of atoms and are not matched by ids.

## Definition

The displacement of an atom is $\mathbf u = \mathbf x - \mathbf x_0$, where $\mathbf x$ is
its current position and $\mathbf x_0$ its position in the reference.

With `affine`, the current position is first mapped into the reference box:
$\mathbf x \to (\mathbf x - \mathbf o) H^{-1} H_0 + \mathbf o_0$. Here $H$ and $H_0$ are
the matrices with the vectors of the current and of the reference box as rows, and
$\mathbf o$ and $\mathbf o_0$ are the origins of the two boxes.

With `minimum_image`, the fractional coordinates of $\mathbf u$ along the periodic vectors
are rounded to the nearest integers, and these integers are subtracted.

## See also

- OVITO has the same analysis as [Displacement
  vectors](https://docs.ovito.org/reference/pipelines/modifiers/displacement_vectors.html),
  also with the minimum image and the affine mapping as options.
- The [mean squared displacement](msd.md) averages the displacements over the atoms of a
  trajectory.
- The [atomic strain](atomic-strain.md) measures the deformation around each atom relative
  to a reference.
