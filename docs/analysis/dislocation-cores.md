# Dislocation cores

This page describes three ways to look at the core of a straight dislocation:

- `DifferentialDisplacement` shows how the columns of atoms around the line have moved
  against each other.
- `NyeTensor` shows where the Burgers vector lies.
- `disregistry` shows how the slip spreads over the glide plane.

To find the dislocations of a system in the first place, use the [dislocation
analysis](dislocations.md).

The first example relaxes a screw dislocation in iron and in tungsten and draws their
differential displacements:

```python
import numpy as np
from mdapy.analysis import DifferentialDisplacement, NyeTensor, disregistry
from mdapy.build import build_crystal, dislocation_cylinder
from mdapy.calculators import EAM
from mdapy.simulation import minimize
from mdapy.visualization import plot, render


def screw(element, a, elastic):
    """The relaxed core of a 1/2<111> screw dislocation, and its map."""
    model = ("bcc screw", a, elastic, 35.0)
    core = dislocation_cylinder(*model, elements=element)
    perfect = dislocation_cylinder(*model, elements=element, displaced=False)
    # moved a little at random, or a core of high symmetry would stay as built
    kick = np.random.default_rng(1).normal(0, 0.05, (len(core), 3)) * core["movable"]
    core = core.with_columns(positions=core["positions"] + kick)
    core = minimize(core, EAM.zhou([element]), max_force=1e-3).system
    burgers = [0, 0, -a * np.sqrt(3) / 2]
    result = DifferentialDisplacement(perfect, burgers, cutoff=1.2 * a).compute(core)
    return perfect, result


iron = screw("Fe", 2.866, (229.6, 135.5, 116.7))
tungsten = screw("W", 3.165, (522.0, 204.0, 161.0))
iron[1].screw  # Å, one for each pair of columns
np.abs(iron[1].screw).max() / (2.866 * np.sqrt(3) / 2)  # 0.333, a third of b

with plot.style():
    fig, axes = plot.figure("double", ncols=2)
    for ax, (perfect, result), title in zip(axes, (iron, tungsten), ("Fe", "W")):
        plot.differential_displacement(result, ax=ax)
        x, y, _ = perfect.box.origin + perfect.box.matrix.sum(axis=0) / 2
        ax.set(xlim=(x - 9, x + 9), ylim=(y - 7, y + 7), title=title)
    plot.save(fig, "images/differential-displacements", formats=("png",))
```

![Differential displacements of screw dislocations](images/differential-displacements.png)

*The cores of 1/2⟨111⟩ screw dislocations, seen along the line, with the potentials of
Zhou et al. Each arrow shows how far two neighboring columns of atoms have moved against
each other along the line. It reaches from one column to the other where this displacement
is a third of the Burgers vector. Around any closed path the arrows add up to 0, or to the
Burgers vector if the path encloses the line. Left: the compact core of iron, which looks
the same in six directions. Right: the degenerate core that this potential gives for
tungsten, spread in three arms, as [Cereceda et al.
(2013)](../reference/references.md#cereceda2013) found. Their reference calculations with
density functional theory give a compact core.*

The second example computes the Nye tensor and the disregistry of an edge dislocation in
nickel, which splits into two partials:

```python
a, elastic = 3.5197, (243.9, 145.8, 123.9)
model = ("fcc edge", a, elastic, 50.0)
options = {"elements": "Ni", "dissociation": 24.0}
core = dislocation_cylinder(*model, **options)
perfect = dislocation_cylinder(*model, **options, displaced=False)
core = minimize(core, EAM.zhou(["Ni"]), max_force=1e-3).system
burgers = np.array([-a / np.sqrt(2), 0, 0])

# a unit cell turned as the crystal is enough as the perfect crystal
cell = build_crystal("fcc", a, orientation=[(1, -1, 0), (1, 1, 1), (-1, -1, 2)])
nye = NyeTensor(cell, cutoff=0.85 * a).compute(core)
nye.tensor[:, 0, 2]  # 1/Å, the Burgers vector along x of the lines along z
center = core.box.origin + core.box.matrix.sum(axis=0) / 2
nye.burgers(center, 30.0)  # Å, about (-2.49, 0, 0): the whole dislocation
nye.burgers(center + [12.5, 0, 0], 8.0)  # Å, about (-1.19, 0, -0.71): one partial

slip = disregistry(core, perfect, burgers)
slip.width  # Å, about 25: the distance between the partials

near = np.linalg.norm((core["positions"] - center)[:, :2] / [1, 0.6], axis=1) < 26
render(core, "images/nye-tensor.png", atoms=near, color=nye.tensor[:, 0, 2],
       colormap="coolwarm", value_range=(-0.06, 0.06), view="top", box=False,
       width=780, height=460, legend="Nye tensor, xz (1/Å)")  # fmt: skip
with plot.style():
    fig, ax = plot.figure("single")
    plot.disregistry(slip, ax=ax)
    plot.save(fig, "images/disregistry", formats=("png",))
```

![Nye tensor of a split edge dislocation](images/nye-tensor.png)

*The component of the Nye tensor for the Burgers vector along x and the line along z. It
is concentrated in the two partials (blue). The stacking fault between them has almost
none.*

![Disregistry of a split edge dislocation](images/disregistry.png)

*The slip across the glide plane, divided by the Burgers vector. It grows by one half at
each partial and stays near one half along the stacking fault.*

## Parameters

### DifferentialDisplacement

`DifferentialDisplacement(reference, burgers, cutoff, *, line="z")`, `compute(system)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `reference` | `System` | | | the perfect crystal with the same atoms as the systems, matched by `id` where both have it, else in the same order |
| `burgers` | (3,) float64 | | Å | the Burgers vector; whole multiples of it are subtracted from the displacements |
| `cutoff` | float64 | | Å | atoms closer than this in the reference are neighbors |
| `line` | int32 or str | `"z"` | | the Cartesian axis along the dislocation line |

[`dislocation_cylinder` and `dislocation_quadrupole`](../structures/build/dislocations.md)
return the reference when you call them with `displaced=False`. For `insert_dislocation`,
the reference is the system that you gave it.

### NyeTensor

`NyeTensor(perfect, cutoff)`, `compute(system, *, progress=None, cancel=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `perfect` | `System` | | | the perfect crystal, with the orientation and the lattice constant of the crystal in the systems; a unit cell is enough, and its atoms need not match those of the systems |
| `cutoff` | float64 | | Å | the neighbors closer than this are matched to those of the perfect crystal; choose a distance between two of its shells |

These cutoffs suit the common crystals:

| Crystal | `cutoff` | Neighbors |
|---|---|---|
| fcc | 0.85 a | 12 |
| bcc | 1.2 a | 8 + 6 |
| hcp | 1.2 a | 12 |
| diamond | 0.77 a | 4 + 12 |
| hexagonal diamond | 1.09 a | 4 + 12 + 1 |

Any other crystal works with a cutoff between two of its shells. Do not include more
shells than in the table. Neighbors farther away do not match well across a stacking
fault, and the fault would then show a strain that is not there.

### disregistry

`disregistry(system, reference, burgers, *, line="z", normal="y", height=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the atoms around one dislocation, not wrapped back into the box; `minimize` returns them so |
| `reference`, `burgers`, `line` | | | | as for `DifferentialDisplacement`; the Burgers vector is the one that the dislocation analysis finds along +`line` |
| `normal` | int32 or str | `"y"` | | the Cartesian axis normal to the glide plane |
| `height` | float64 | middle of the box | Å | a position along `normal` in the reference: the nearest planes of atoms above and below it are compared; in diamond it chooses between the glide and the shuffle set |

## Results

`DifferentialDisplacement.compute` returns a `DifferentialDisplacementResult`, with one
row for each pair of neighboring columns:

| Attribute | Type | Meaning |
|---|---|---|
| `start`, `end` | (P, 3) float64 | the positions in the reference of one atom of each column in Å |
| `displacement` | (P, 3) float64 | how far the column at `end` moved relative to the one at `start` in Å, the mean over the equivalent pairs of atoms |
| `screw` | (P,) float64 | its component along the line in Å |
| `edge` | (P,) float64 | its component along the edge part of the Burgers vector in Å; for a pure screw, along the first axis across the line, which is x for a line along z |
| `burgers`, `line` | (3,) float64, int32 | the Burgers vector and the axis of the line, as you gave them |
| `spacing` | float64 | the distance between the atoms of a column in Å |

`NyeTensor.compute` returns a `NyeTensorResult`:

| Attribute or method | Type | Meaning |
|---|---|---|
| `tensor` | (N, 3, 3) float64 | the Nye tensor of each atom in 1/Å. Component [i, j] is the Burgers vector along i of lines along j. NaN where the neighbors do not determine it, as for a single atom; its column `nye_tensor` |
| `correspondence` | (N, 3, 3) float64 | the matrix that maps the vectors to the neighbors onto those of the perfect crystal, the inverse of the elastic deformation gradient |
| `matched` | (N,) int32 | the number of neighbors matched; its column `nye_matched` |
| `burgers(center, radius, *, line="z")` | (3,) float64 | the Burgers vector in Å of the dislocations that pass through a circle around `center` normal to `line`, with the sign of the dislocation analysis |

**Measuring a Burgers vector.** Use `burgers`, not a sum of the tensor over the atoms. In
a core the crystal changes from one atom to the next, so the tensor there only shows where
the Burgers vector lies. For the cores of the models, its sum misses the Burgers vector by
up to 16 %. `burgers` uses only the crystal along the circle. In the elastic fields of
`DISLOCATIONS` it finds the Burgers vector within 1.5 % at 12 Å from the line. The circle
may cross a stacking fault, but not a core.

**Thermal noise.** Heat has little effect on the tensor. In crystals of copper and
tungsten at 300 K, its components scatter by 0.001 and 0.0002 1/Å, and by at most 0.01
1/Å. In a core they are 0.05 to 0.2 1/Å. In these crystals, which contain no dislocation,
a circle of 8 to 16 Å gives up to 2 % of a Burgers vector.

`disregistry` returns a `DisregistryResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `x` | (M,) float64 | the positions of the rows of atoms across the line in Å, along `normal` × `line` |
| `disregistry` | (M, 3) float64 | the displacement of the plane above relative to the plane below in Å, from about 0 to about the Burgers vector |
| `burgers` | (3,) float64 | the Burgers vector, as you gave it |
| `width` | float64 | the distance in Å between the places where the disregistry reaches a quarter and three quarters of the Burgers vector: twice the half-width of a compact core, or the distance between the partials of a split one |

To draw the results, use [`plot.differential_displacement` and
`plot.disregistry`](visualization/plots.md).

## Errors

`DifferentialDisplacement` and `disregistry` raise `InvalidParameter`

- when the Burgers vector is zero or does not have three numbers;
- when an axis is unknown;
- when the system and the reference have different numbers of atoms;
- when an id repeats in one of them.

They raise `MissingProperty` when the reference does not contain the `id` of an atom.

`DifferentialDisplacement` also raises `InvalidParameter` when the cutoff is not positive,
or so small that it joins no two columns.

`disregistry` also raises it

- when `normal` is the axis of the line;
- when there is no plane of atoms on one side of `height`, or the planes have fewer than
  two rows of atoms;
- when the disregistry grows across the crystal by less than half or more than one and a
  half Burgers vectors. This happens when there is no dislocation between the planes, when
  the Burgers vector has the wrong sign, or when another dislocation of the opposite sign
  lies between the same planes, as in a dipole or quadrupole;
- when the atoms are wrapped into the box. It recognizes this when neighboring rows of a
  plane have moved apart by more than three quarters of a Burgers vector.

`NyeTensor` raises `InvalidParameter` when the cutoff is not positive or contains no
neighbors, and when the atoms of `perfect` have more than 64 different surroundings. The
method `burgers` of its result raises it

- when the radius is not positive;
- when the box is periodic along the line, but its vector there is not parallel to `line`;
- when the circle leaves the crystal. In a periodic box, keep the radius below half the
  box;
- when the circle passes an atom without a correspondence.

## Definition

**Differential displacements.** For two neighbors $i$ and $j$ at $\mathbf X$ in the
reference and at $\mathbf x$ in the system,

$$
\mathbf d_{ij} = (\mathbf x_j - \mathbf x_i) - (\mathbf X_j - \mathbf X_i) - n \mathbf b ,
$$

where each pair is taken with its nearest periodic image in its own box. $\mathbf b$ is
the Burgers vector, and $n$ is the whole number nearest to
$\mathbf d_{ij} \cdot \mathbf b / b^2$ before the subtraction.

**Nye tensor.** The neighbors of an atom are at the vectors $\mathbf q$, and those of a
site of the perfect crystal at the vectors $\mathbf p$. MDAPY matches each $\mathbf q$ to
a $\mathbf p$ in the same direction, within 0.45 of the smallest angle between two
$\mathbf p$ (27° in fcc). A crystal can have several sites with different neighbors, such
as two in hcp and in diamond. An atom then takes the site that matches the most of its
neighbors, and among equal ones the closest.

The correspondence $H$ minimizes $\sum |\mathbf p - H \mathbf q|^2$. Its derivatives
$\partial_k H$ follow in the same way from the differences between the $H$ of the atom and
of its neighbors. The Nye tensor is the curl of the rows of $H$,

$$
\alpha_{ij} = \sum_{kl} \epsilon_{jkl}\, \partial_k H_{il} ,
$$

where $\epsilon$ is the permutation symbol. It is zero in a perfect or evenly strained
crystal.

By the theorem of Stokes, the integral of the tensor over an area normal to $j$ equals the
integral of $H$ around the edge of this area:

$$
b_i = \oint \sum_l H_{il}\, dx_l .
$$

`burgers` computes this integral counterclockwise about +`line`. At each point it takes
$H$ from the nearest atom and its derivatives, and it averages over eight heights along
the line.

With the neighbors of the table (without the last one of hexagonal diamond),
$\tfrac12(I - H^T H)$ is the [elastic strain](elastic-strain.md) up to the square of the
strain, where all neighbors match.

**Disregistry.** It is the mean displacement of the rows of atoms in the plane above the
glide plane minus that of the plane below. Between the rows of each plane the
displacements are interpolated linearly. Whole Burgers vectors are subtracted, so that it
starts near zero at the first row.

Because the crystal is finite, a part of the Burgers vector lies in the tails beyond its
ends. For the width, this part is divided equally between the two ends.

## See also

- [Dislocations](../structures/build/dislocations.md) explains how to build these cores.
- The [Peierls–Nabarro model](../properties/peierls-nabarro.md) computes the disregistry
  from the gamma surface and the elastic constants.
- The [stacking fault energies](../properties/defect-energies.md) determine the distance
  between partials.
- [atomman](https://www.ctcms.nist.gov/potentials/atomman/) also computes the Nye tensor.
  Its tensor is minus the transpose of this one, because it uses the other sign of the
  Burgers vector and the line as the first index.

!!! quote "Please cite"
    For differential displacements [Vitek, Perrin and Bowen (1970)](../reference/references.md#vitek1970), for the Nye tensor of atoms [Hartley and Mishin (2005)](../reference/references.md#hartley2005).
