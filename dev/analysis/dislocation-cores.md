# Dislocation cores

`DifferentialDisplacement`, `NyeTensor` and `disregistry` show the core of a
straight dislocation: how the columns of atoms around it moved against each other,
where the Burgers vector lies, and how the slip spreads over the glide plane. Where the
dislocations of a system are, the [dislocation analysis](dislocations.md) tells.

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
Zhou et al. Each arrow is the displacement along the line between two columns of atoms, and
joins them where it is a third of the Burgers vector; the arrows around any closed path add
up to 0, or to the Burgers vector where it holds the line. Left: the compact core of iron,
the same in six directions. Right: this potential gives tungsten the degenerate core, spread
in three arms, as
[Cereceda et al. (2013)](../reference/references.md#cereceda2013) found; their
density functional theory references give a compact one.*

The Nye tensor and the disregistry of an edge dislocation of nickel, which splits into two
partials:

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

*The component of the Nye tensor for the Burgers vector along x and the line along z: the
two partials (blue) hold it, and the stacking fault between them almost none.*

![Disregistry of a split edge dislocation](images/disregistry.png)

*The slip across the glide plane, over the Burgers vector: it grows by half of it at each
partial, and stays near a half along the stacking fault.*

## Parameters

`DifferentialDisplacement(reference, burgers, cutoff, *, line="z")`, `compute(system)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `reference` | `System` | | | the perfect crystal with the atoms of the systems, matched by `id` where both have it, else in the same order; [`dislocation_cylinder` and `dislocation_quadrupole`](../structures/build/dislocations.md) give it with `displaced=False`, and for `insert_dislocation` it is the system it was given |
| `burgers` | (3,) float64 | | Å | the Burgers vector; displacements are taken less whole multiples of it |
| `cutoff` | float64 | | Å | atoms closer than this in the reference are neighbors |
| `line` | int32 or str | `"z"` | | the Cartesian axis along the dislocation line |

`NyeTensor(perfect, cutoff)`, `compute(system, *, progress=None, cancel=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `perfect` | `System` | | | the perfect crystal, turned as the crystal of the systems and of its lattice constant; a unit cell is enough, and its atoms need not match those of the systems |
| `cutoff` | float64 | | Å | the neighbors matched to those of the perfect crystal: a distance between two of its shells |

| Crystal | `cutoff` | Neighbors |
|---|---|---|
| fcc | 0.85 a | 12 |
| bcc | 1.2 a | 8 + 6 |
| hcp | 1.2 a | 12 |
| diamond | 0.77 a | 4 + 12 |
| hexagonal diamond | 1.09 a | 4 + 12 + 1 |

Any other crystal works with a cutoff between two of its shells. Take no more shells than
these: farther neighbors do not match well across a stacking fault, which gives the fault
a false strain.

`disregistry(system, reference, burgers, *, line="z", normal="y", height=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the atoms around one dislocation, not wrapped back into the box: `minimize` leaves them so |
| `reference`, `burgers`, `line` | | | | as for `DifferentialDisplacement`; the Burgers vector is the one the dislocation analysis finds along +`line` |
| `normal` | int32 or str | `"y"` | | the Cartesian axis normal to the glide plane |
| `height` | float64 | middle of the box | Å | the planes of atoms nearest above and below this position along `normal`, in the reference, are taken; it chooses between the glide and the shuffle set of diamond |

## Results

A `DifferentialDisplacementResult`, one row for each pair of neighboring columns:

| Attribute | Type | Meaning |
|---|---|---|
| `start`, `end` | (P, 3) float64 | the positions in the reference of an atom of each column, in Å |
| `displacement` | (P, 3) float64 | how far the column at `end` moved relative to that at `start`, in Å, the mean over the pairs of atoms at the same place |
| `screw` | (P,) float64 | its part along the line, in Å |
| `edge` | (P,) float64 | its part along the edge part of the Burgers vector, in Å; of a pure screw, along the first axis across the line (x for a line along z) |
| `burgers`, `line` | (3,) float64, int32 | the Burgers vector and the axis of the line, as given |
| `spacing` | float64 | the distance between the atoms of a column, in Å |

A `NyeTensorResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `tensor` | (N, 3, 3) float64 | the Nye tensor of each atom in 1/Å, component [i, j] of the Burgers vector along i of lines along j; NaN where the neighbors do not tell, as for an atom alone; its column `nye_tensor` |
| `correspondence` | (N, 3, 3) float64 | the matrix that takes the vectors to the neighbors to those of the perfect crystal, the inverse of the elastic deformation gradient |
| `matched` | (N,) int32 | the number of neighbors matched; its column `nye_matched` |
| `burgers(center, radius, *, line="z")` | (3,) float64 | the Burgers vector in Å of the dislocations through a circle about `center` normal to `line`, with the sign of the dislocation analysis |

Take a Burgers vector from `burgers`, not from a sum of the tensor over the atoms: the tensor
is a picture of the core, where the crystal changes from one atom to the next, and its sum
misses the Burgers vector by up to 16 % in the cores of the models. The circle needs only the
crystal it runs through. In the elastic fields of `DISLOCATIONS` it gives the Burgers vector
within 1.5 % at 12 Å from the line; it may cross a stacking fault, but not a core.

Heat shows little in the tensor: in crystals of copper and tungsten at 300 K its components
scatter by 0.001 and 0.0002 1/Å, at most by 0.01, against 0.05 to 0.2 in a core; a circle of
8 to 16 Å in them gives up to 2 % of a Burgers vector where there is none.

A `DisregistryResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `x` | (M,) float64 | the positions of the rows of atoms across the line in Å, along `normal` × `line` |
| `disregistry` | (M, 3) float64 | the displacement of the plane above relative to that below, in Å, from about 0 to about the Burgers vector |
| `burgers` | (3,) float64 | the Burgers vector, as given |
| `width` | float64 | the distance in Å between the places where a quarter and three quarters of the Burgers vector are reached: twice the half-width of a compact core, the distance between the partials of a split one |

[`plot.differential_displacement` and `plot.disregistry`](visualization/plots.md) draw them.

## Errors

`DifferentialDisplacement` and `disregistry` raise `InvalidParameter` for a Burgers vector
that is zero or not of three numbers, an unknown axis and another number of atoms than the
reference; the first for a cutoff that joins no two columns, the second for a `normal` along
the line, no plane of atoms on one side of `height`, and a disregistry that grows by less
than half or more than one and a half Burgers vectors across the crystal: without a
dislocation, with a Burgers vector of the wrong sign, or with another dislocation of the
opposite sign between the same planes, as in a dipole or quadrupole. It also refuses atoms
wrapped into the box, which it knows by neighboring rows of one plane moved apart by more than
three quarters of a Burgers vector. An
atom whose `id` the reference does not have raises `MissingProperty`.

`NyeTensor` raises `InvalidParameter` for a cutoff that is not positive or holds no neighbors,
and for a `perfect` whose atoms have more than 64 different surroundings; `burgers` for a
circle that leaves the crystal or half a periodic box, or that passes an atom without a
correspondence.

## Definition

**Differential displacements.** Of two neighbors $i$, $j$ of the reference, at
$\mathbf X$ there and $\mathbf x$ in the system,

$$
\mathbf d_{ij} = (\mathbf x_j - \mathbf x_i) - (\mathbf X_j - \mathbf X_i) - n \mathbf b ,
$$

each with the periodic image of the pair in its own box, $\mathbf b$ the Burgers vector and
$n$ the whole number nearest $\mathbf d_{ij} \cdot \mathbf b / b^2$ before.

**Nye tensor.** The neighbors of an atom, at the vectors $\mathbf q$, are matched to the
vectors $\mathbf p$ of a site of the perfect crystal along the same directions, within 0.45
of the smallest angle between two $\mathbf p$ (27° in fcc). Of the sites with neighbors of
their own, two in hcp and diamond, an atom takes the one that matches the most neighbors,
then the closest. The correspondence $H$ minimizes $\sum |\mathbf p - H \mathbf q|^2$, and its
derivatives $\partial_k H$ the same way the differences of $H$ to the neighbors. The Nye
tensor is the curl of its rows,

$$
\alpha_{ij} = \sum_{kl} \epsilon_{jkl}\, \partial_k H_{il} ,
$$

with $\epsilon$ the permutation symbol: in a perfect or evenly strained crystal it is zero. By
the theorem of Stokes its integral over an area normal to $j$ is that of $H$ around its edge,

$$
b_i = \oint \sum_l H_{il}\, dx_l ,
$$

which `burgers` takes counterclockwise about +`line`, with $H$ at each point from the nearest
atom and its derivatives, the mean of eight heights along the line. With the neighbors of the
table (without the last of hexagonal diamond) $\tfrac12(I - H^T H)$ is the
[elastic strain](elastic-strain.md) up to the square of the strain, where all neighbors match.

**Disregistry.** The mean displacements of the rows of atoms of the plane above the glide plane
less those of the plane below, each taken linear between its rows, less the whole Burgers
vectors at the first row. The width counts from the ends: the part of the Burgers
vector that lies in the tails beyond the finite crystal is divided equally between them.

## See also

- [Dislocations](../structures/build/dislocations.md), which builds these cores.
- [Peierls–Nabarro model](../properties/peierls-nabarro.md), which gives the disregistry
  from the gamma surface and the elastic constants.
- [Stacking fault energies](../properties/defect-energies.md), which set the distance between
  partials.
- [atomman](https://www.ctcms.nist.gov/potentials/atomman/), whose Nye tensor is minus the
  transpose of this one: another sign of the Burgers vector and the line as the first index.

!!! quote "Please cite"
    For differential displacements
    [Vitek, Perrin and Bowen (1970)](../reference/references.md#vitek1970), for the Nye tensor
    of atoms [Hartley and Mishin (2005)](../reference/references.md#hartley2005).
