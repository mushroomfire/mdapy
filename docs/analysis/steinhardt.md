# Steinhardt parameters

The Steinhardt parameters $q_l$ describe how the bonds of an atom to its neighbors are
arranged in space. They do not depend on the orientation of the crystal, and each crystal
structure has its own values. They therefore help to tell crystals, liquids and glasses
apart. In MDAPY they are the class `SteinhardtParameters`:

```python
import numpy as np
from mdapy.analysis import SteinhardtParameters
from mdapy.build import build_crystal

# fcc copper of 3 x 3 x 3 cubic cells
system = build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3))

result = SteinhardtParameters(degrees=(4, 6), num_neighbors=12).compute(system)
result[6]  # q6 of each atom: 0.574524 in fcc
averaged = SteinhardtParameters(cutoff=3.0, average=True).compute(system)
weighted = SteinhardtParameters(voronoi=True, weighted=True).compute(system)
system = system.with_columns(result)  # columns q4 and q6
```

The class has these options:

- The neighbors are chosen by number, by distance or by Voronoi cell. Voronoi neighbors
  can be weighted by the areas of the faces.
- `average` averages over each atom and its neighbors, which separates the crystal
  structures better when the atoms vibrate.
- `solid` tells solid-like atoms from liquid-like ones, by comparing the surroundings of
  bonded atoms.

In this example the atoms of three crystals are displaced at random by 0.15 Å along each
axis (standard deviation). The averaged parameters still tell the structures apart:

```python
from mdapy.build import build_crystal
from mdapy.visualization import plot

rng = np.random.default_rng(0)
crystals = {
    "fcc": build_crystal("fcc", 3.615, elements="Cu", repeat=(5, 5, 5)),
    "hcp": build_crystal("hcp", 3.21, elements="Mg", repeat=(6, 6, 4)),
    "bcc": build_crystal("bcc", 2.87, elements="Fe", repeat=(6, 6, 6)),
}
with plot.style():
    fig, ax = plot.figure("single")
    for name, crystal in crystals.items():
        shaken = crystal.with_columns(
            positions=crystal["positions"] + rng.normal(0, 0.15, (len(crystal), 3))
        )
        neighbors = 14 if name == "bcc" else 12  # bcc: the first two shells
        q = SteinhardtParameters(
            degrees=(4, 6), num_neighbors=neighbors, average=True
        ).compute(shaken)
        ax.scatter(q[4], q[6], s=2, alpha=0.6, label=name)
    ax.set_xlabel(r"$\bar q_4$")
    ax.set_ylabel(r"$\bar q_6$")
    ax.legend(frameon=False, markerscale=4)
    plot.save(fig, "images/steinhardt", formats=("png",))
```

![Averaged Steinhardt parameters of shaken crystals](images/steinhardt.png)

*The averaged parameters of the shaken crystals, with one point for each atom. The atoms
of fcc, hcp and bcc lie in three separate clouds, as in [Lechner and Dellago
(2008)](../reference/references.md#lechner2008).*

With `solid`, MDAPY counts the solid-like bonds of each atom. A bond is solid-like when
the surroundings of its two atoms are oriented nearly alike, as measured with the
harmonics of degree 6. An atom with at least 7 such bonds is solid-like. In this example
the upper half of a copper crystal is disordered like a liquid, and the lower half is
shaken as at a high temperature:

```python
from mdapy.visualization import render

melt = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 12))
upper = melt["positions"][:, 2] > 22.0
shake = (
    rng.normal(0, 0.1, (len(melt), 3))
    + rng.normal(0, 0.6, (len(melt), 3)) * upper[:, None]
)
melt = melt.with_columns(positions=melt["positions"] + shake)

phases = SteinhardtParameters(solid=True).compute(melt)
phases.solid  # True for the solid-like atoms
phases.solid_bonds  # their solid-like bonds, of 12
melt = melt.with_columns(phases)  # columns q4, q6, solid and solid_bonds

side = [0, -1, 0.15]
render(
    melt,
    "images/steinhardt-solid.png",
    color=phases.solid_bonds,
    value_range=(0, 12),
    view=side,
    legend="solid bonds",
)
```

![Solid-like and liquid-like atoms](images/steinhardt-solid.png)

*The number of solid-like bonds of each atom, from 0 (dark) to 12 (yellow). Inside the
crystal every atom has 12. In the disordered half most atoms have none. The outermost
layer of the crystal at each of the two interfaces lies in between, with 6 to 11. The
lower interface lies at the periodic boundary.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `degrees` | sequence of int32 | (4, 6) | | the degrees $l$, from 0 to 20 |
| `num_neighbors` | int32 | `None` | | the number of nearest neighbors; 12 when neither it, `cutoff` nor `voronoi` is given |
| `cutoff` | float64 | `None` | Å | instead, the neighbors are the atoms closer than this |
| `voronoi` | bool | `False` | | instead, the neighbors are the atoms that share a face of the [Voronoi cell](voronoi.md) |
| `weighted` | bool | `False` | | with `voronoi`, weight each neighbor by the area of its face |
| `average` | bool | `False` | | average the $q_{lm}$ over the atom and its neighbors |
| `solid` | bool | `False` | | also count the solid-like bonds of each atom and tell the solid-like atoms |
| `solid_degree` | int32 | 6 | | with `solid`, the degree $l$ of the harmonics of the bonds |
| `bond_threshold` | float64 | 0.7 | | with `solid`, a bond is solid-like when the normalized product of the harmonics of its atoms exceeds it |
| `min_solid_bonds` | int32 | 7 | | with `solid`, an atom is solid-like with at least so many solid-like bonds |

`compute(system, *, neighbors=None, progress=None, cancel=None)` takes the [arguments of
every analysis](index.md#parameters). If you pass a neighbor list, it must match the
choice of the neighbors:

- With `num_neighbors`, it must contain that many nearest neighbors of every atom.
- With `cutoff`, its cutoff must be at least that large.
- With `voronoi`, it must be a list of [Voronoi
  neighbors](../structures/neighbor.md#voronoi-neighbors). The thresholds of the list then
  decide which faces count. Without a list, every face of a cell counts.

The walls of a box that is not periodic are never neighbors.

## Results

`compute` returns a `SteinhardtResult`:

| Attribute or method | Type | Meaning |
|---|---|---|
| `degrees` | tuple of int32 | the degrees |
| `q` | (N, degrees) float64 | $q_l$ of each atom, one column per degree; 0 for an atom without neighbors |
| `average` | bool | whether the parameters are averaged |
| `result[l]` | (N,) float64 | the parameter of degree $l$ |
| `solid_bonds` | (N,) int32 | with `solid`, the number of solid-like bonds of each atom; else `None` |
| `solid` | (N,) bool | with `solid`, whether each atom is solid-like; else `None` |

The columns are named `q4`, `q6` and so on. The options are added to the names in this
order: `q6_average`, `q6_voronoi`, `q6_average_voronoi`, `q6_voronoi_weighted`. With
`solid` there are also the columns `solid` and `solid_bonds`.

## Errors

The constructor raises `InvalidParameter`

- when `degrees` is empty or a degree is not from 0 to 20;
- when you give more than one of `num_neighbors`, `cutoff` and `voronoi`;
- when `num_neighbors` is smaller than 1 or `cutoff` is not positive;
- when `weighted` is used without `voronoi`;
- when `solid_degree` is not an integer from 0 to 20;
- when `bond_threshold` is not from −1 to 1;
- when `min_solid_bonds` is not an integer of at least 0.

`compute` raises `InvalidParameter`

- when the neighbor list does not fit;
- when, with `num_neighbors`, the system has no periodic direction and no more atoms than
  `num_neighbors`;
- when, with `voronoi`, two atoms are at the same position.

`result[l]` raises it when the degree $l$ was not computed.

## Definition

Atom $i$ has $N_b(i)$ neighbors $j$. With the direction $\hat{\mathbf r}_{ij}$ from $i$ to
$j$ and the spherical harmonics $Y_{lm}$, its parameters are

$$
q_{lm}(i) = \frac{1}{N_b(i)} \sum_{j} Y_{lm}(\hat{\mathbf r}_{ij}), \qquad
q_l(i) = \sqrt{\frac{4\pi}{2l + 1} \sum_{m=-l}^{l} \lvert q_{lm}(i) \rvert^2 } .
$$

**Weights.** With `weighted`, each neighbor counts by the area $A_{ij}$ of the face that
it shares with atom $i$. A tiny displacement can create or remove a small face, and with
the weights such a face changes the result only a little:

$$
q_{lm}(i) = \frac{1}{\sum_j A_{ij}} \sum_{j} A_{ij}\, Y_{lm}(\hat{\mathbf r}_{ij}) .
$$

**Average.** With `average`, the $q_{lm}$ of each atom are first averaged over the atom
and its neighbors, without weights. $\bar q_l$ then follows from $\bar q_{lm}$ as $q_l$
follows from $q_{lm}$:

$$
\bar q_{lm}(i) = \frac{1}{N_b(i) + 1} \Big( q_{lm}(i) + \sum_{j} q_{lm}(j) \Big),
$$

These are the values of $q_l$ for perfect lattices:

| Lattice | Neighbors | $q_4$ | $q_6$ |
|---|---|---|---|
| fcc | 12, or Voronoi | 0.190941 | 0.574524 |
| hcp | 12, or Voronoi | 0.097222 | 0.484762 |
| bcc | 8 | 0.509175 | 0.628539 |
| bcc | 14, or Voronoi | 0.036370 | 0.510688 |
| bcc | Voronoi, weighted | 0.224025 | 0.566940 |
| icosahedron | 12 | 0 | 0.663325 |

**Solid-like atoms.** With `solid`, MDAPY compares the harmonics of the degree $l$ =
`solid_degree` of atom $i$ and its neighbor $j$. The bond is solid-like when they are
nearly parallel:

$$
d_l(i, j) = \frac{\operatorname{Re} \sum_{m=-l}^{l} q_{lm}(i)\, q_{lm}(j)^*}
{\sqrt{\sum_m \lvert q_{lm}(i) \rvert^2} \sqrt{\sum_m \lvert q_{lm}(j) \rvert^2}}
> d_c ,
$$

Here $d_c$ is `bond_threshold`. The $q_{lm}$ are those of the neighbors and weights chosen
above, never the averaged ones. An atom is solid-like when it has at least
`min_solid_bonds` such bonds ([ten Wolde et al.
1996](../reference/references.md#tenwolde1996)).

In a perfect fcc or hcp crystal $d_6 = 1$ for every bond, and in bcc as well with
`num_neighbors=14`. For $l = 6$ and $d_c = 0.7$, a minimum of 6 to 8 bonds suits fcc and
bcc crystals ([Filion et al. 2010](../reference/references.md#filion2010)). An atom
without neighbors has no bonds.

## See also

- The [bond-orientational correlation](bond-orientational-correlation.md) shows how far
  the orientations of the bonds stay alike.
- OVITO has the same parameters as [Steinhardt
  parameters](https://docs.ovito.org/reference/pipelines/modifiers/steinhardt_parameters.html).
- LAMMPS has them as
  [`compute orientorder/atom`](https://docs.lammps.org/compute_orientorder_atom.html).
- freud finds the same solid-like bonds and atoms with
  [`SolidLiquid`](https://freud.readthedocs.io/en/latest/modules/order.html#freud.order.SolidLiquid).

!!! quote "Please cite"
    [Steinhardt et al. (1983)](../reference/references.md#steinhardt1983); with `average`, also [Lechner and Dellago (2008)](../reference/references.md#lechner2008); with `weighted`, also [Mickel et al. (2013)](../reference/references.md#mickel2013); with `solid`, also [ten Wolde et al. (1996)](../reference/references.md#tenwolde1996).
