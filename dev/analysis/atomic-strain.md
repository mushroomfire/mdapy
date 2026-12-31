# Atomic strain

The atomic strain measures how much the surroundings of each atom are deformed between a
reference configuration and the current one. It shows where a material yields: slip
planes, shear bands and the regions around defects stand out by their shear strain. In
MDAPY it is the class `AtomicStrain`.

It computes the von Mises shear strain and the volumetric strain of each atom. If you ask
for them, it also computes the strain tensor and the non-affine displacement
$D^2_\text{min}$, which measures the part of the motion that no uniform deformation
explains:

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import AtomicStrain
from mdapy.build import build_crystal

a = 3.615
reference = build_crystal("fcc", a, elements="Cu", repeat=(4, 4, 4))

# the crystal sheared by 2 % with its box
shear = np.array([[1, 0.02, 0], [0, 1, 0], [0, 0, 1]])
current = reference.with_box(
    mp.Box(reference.box.matrix @ shear.T), scale_positions=True
)

strain = AtomicStrain(reference, cutoff=3.0)
result = strain.compute(current)
result.shear  # von Mises shear strain, the same for every atom here
current = current.with_columns(result)  # shear_strain, volumetric_strain

# also the strain tensor and the non-affine displacement
result = AtomicStrain(reference, 3.0, strain_tensor=True, d2min=True).compute(current)
result.strain_tensor[0]  # (3, 3) of the first atom

# many frames against one reference: find its neighbors once
neighbors = mp.NeighborList.build(reference, 3.0)
strain = AtomicStrain(reference, cutoff=3.0, neighbors=neighbors)
```

In a copper rod twisted about its axis, the shear strain grows with the distance from the
axis:

```python
from mdapy.build import build_crystal
from mdapy.visualization import render

crystal = build_crystal("fcc", a, elements="Cu", repeat=(10, 10, 20))
center = crystal.box.matrix.diagonal() / 2
p = crystal["positions"] - center
rod = crystal.filter(np.hypot(p[:, 0], p[:, 1]) < 15)
rod = rod.with_box(mp.Box(crystal.box.matrix, pbc=False))

p = rod["positions"] - center
angle = 0.004 * p[:, 2]  # radians, growing along the axis
twisted = rod.with_columns(positions=center + np.column_stack([
    p[:, 0] * np.cos(angle) - p[:, 1] * np.sin(angle),
    p[:, 0] * np.sin(angle) + p[:, 1] * np.cos(angle),
    p[:, 2],
]))  # fmt: skip
shear = AtomicStrain(rod, cutoff=3.0).compute(twisted).shear
render(twisted, "images/atomic-strain.png", atoms=p[:, 1] < 0, color=shear, colormap="plasma",
       box=False, view=(0.5, -1, -0.3), width=900, height=600, legend="shear strain")  # fmt: skip
```

![Shear strain in a twisted rod](images/atomic-strain.png)

*The rod cut open along its axis, colored by the von Mises shear strain. The strain grows
from zero on the axis (dark) to nearly 0.03 at the surface (yellow). It is half the twist
of 0.004 rad/Å times the distance from the axis.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `reference` | `System` | | | the reference configuration, with the same atoms as the systems to compare: matched by the `id` column where both have one, else in the same order |
| `cutoff` | float64 | | Å | the neighbors closer than it in the reference define the neighbor vectors |
| `affine` | bool | `False` | | measure the current vectors in the reference box, which removes the homogeneous deformation of the box |
| `strain_tensor` | bool | `False` | | also give the strain tensor of each atom |
| `d2min` | bool | `False` | | also compute the non-affine squared displacement of each atom |
| `neighbors` | `NeighborList` | `None` | | a neighbor list of the reference with at least `cutoff`, used for every configuration; without it, every `compute` searches the neighbors again |

`compute(system, *, progress=None, cancel=None)` takes the current configuration, with the
same atoms as the reference. Its positions may be wrapped back into the box, but each atom
must have moved by less than half the box since the reference.

## Results

`compute` returns a `StrainResult`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `shear` | (N,) float64 | | the von Mises shear strain $\eta_\text{s}$, NaN where the reference neighbors do not span three dimensions; its column `shear_strain` |
| `volumetric` | (N,) float64 | | the volumetric strain $\operatorname{tr}\eta / 3$, NaN for the same atoms; its column `volumetric_strain` |
| `strain_tensor` | (N, 3, 3) float64 | | the Green–Lagrange strain $\eta$, with `strain_tensor`, else `None` |
| `d2min` | (N,) float64 | Å² | the non-affine squared displacement $D^2_\text{min}$, with `d2min`, else `None`; its column `d2min` |

## Errors

The constructor raises `InvalidParameter` when `cutoff` is not positive, or when the
neighbor list does not belong to the reference or is shorter than `cutoff`. `compute`
raises

- `InvalidParameter` when the system and the reference differ in the number of atoms or in
  the periodic directions;
- `InvalidParameter` when the atoms have to be matched by their ids and an id is repeated;
- [`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty) when the
  id of an atom is not in the reference; this error is also an `InvalidParameter`.

## Definition

The neighbors of atom $i$ are the atoms, including periodic images, that are closer to it
than the cutoff in the reference. There they are at the vectors $\mathbf d^0_j$ from atom
$i$. Their current vectors $\mathbf d_j$ follow from the displacements of the atoms. Each
displacement is taken to the nearest periodic image in fractional coordinates, and is
measured in the current box or, with `affine`, in the reference box.

The deformation gradient $F$ is the matrix that maps the old vectors best onto the new
ones. It minimizes $\sum_j |\mathbf d_j - F \mathbf d^0_j|^2$:

$$
F = \Big(\sum_j \mathbf d_j \mathbf d^{0\,T}_j\Big)\Big(\sum_j \mathbf d^0_j \mathbf d^{0\,T}_j\Big)^{-1},
\qquad
\eta = \tfrac{1}{2}(F^T F - I),
$$

Here $I$ is the identity and $\eta$ the Green–Lagrange strain tensor, with the components
$\eta_{xx}, \eta_{xy}, \dots$ along the axes. The von Mises shear strain $\eta_\text{s}$
and the non-affine squared displacement $D^2_\text{min}$ are

$$
\eta_\text{s} = \sqrt{\eta_{xy}^2 + \eta_{xz}^2 + \eta_{yz}^2
+ \tfrac{1}{6}\big[(\eta_{xx}-\eta_{yy})^2 + (\eta_{yy}-\eta_{zz})^2 + (\eta_{xx}-\eta_{zz})^2\big]},
\qquad
D^2_\text{min} = \sum_j |\mathbf d_j - F\mathbf d^0_j|^2 .
$$

## See also

- The [elastic strain](elastic-strain.md) measures the strain of the lattice at each atom
  without a reference configuration.
- OVITO has the same analysis as [Atomic
  strain](https://docs.ovito.org/reference/pipelines/modifiers/atomic_strain.html).

!!! quote "Please cite"
    [Shimizu et al. (2007)](../reference/references.md#shimizu2007); for $D^2_\text{min}$, [Falk and Langer (1998)](../reference/references.md#falk1998).
