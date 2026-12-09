# Sublattice order

`SublatticeOrder` measures the long-range chemical order of a bcc crystal
on its two simple-cubic sublattices, the corners and the centers of the
cubic cells: the order of the B2 (CsCl) structure. Two groups of elements
are given. The order is +1 with the first group all on the corners and the
second all on the centers, −1 the other way round, the two variants of the
structure, and near 0 in a random alloy. Averaged over a cube around each
site, the same order maps the antiphase domains of the two variants.

```python
from mdapy.analysis import SublatticeOrder
from mdapy.build import build_crystal

# CsCl-ordered MoTa: Mo on the corners, Ta on the centers
b2 = build_crystal("cscl", 3.24, elements=["Mo", "Ta"], repeat=(6, 6, 6))
result = SublatticeOrder("Mo", "Ta", 3.24).compute(b2)
result.order  # 1.0
result.excess  # [1.0, -1.0]: of Mo and Ta, those on the corners less those on the centers
SublatticeOrder("Ta", "Mo", 3.24).compute(b2).order  # -1.0, the other variant
```

An equiatomic NbMoTaW crystal in B2 domains of both variants, Mo and W
against Nb and Ta, with a tenth of the atoms at random. The domains partly
cancel in the global order; the local order in cubes of half edge 5 Å finds
them, and the correlation of the spins, through
[`SpatialCorrelation`](spatial-correlation.md), their size:

```python
import numpy as np
from mdapy.analysis import SpatialCorrelation
from mdapy.visualization import plot, render

a = 3.24
crystal = build_crystal("bcc", a, repeat=20)
x = np.asarray(crystal["positions"])
rng = np.random.default_rng(0)
# each atom takes the variant of the nearest of eight random centers
centers = rng.random((8, 3)) * crystal.box.lengths
step = x[:, None, :] - centers
step -= np.round(step / crystal.box.lengths) * crystal.box.lengths
variant = np.argmin((step**2).sum(axis=-1), axis=1) % 2 == 0
corner = np.rint(x[:, 0] / (a / 2)).astype(int) % 2 == 0
element = np.where(
    variant == corner,
    rng.choice(["Mo", "W"], len(x)),
    rng.choice(["Nb", "Ta"], len(x)),
)
noise = rng.random(len(x)) < 0.1
element[noise] = rng.choice(["Nb", "Mo", "Ta", "W"], noise.sum())
alloy = crystal.with_columns(element=element)

result = SublatticeOrder(("Mo", "W"), ("Nb", "Ta"), a, radius=5.0).compute(alloy)
result.order  # the variants partly cancel
result.fractions  # of the atoms in domains +1, -1 and between
result.compositions  # rows +1, -1 and between; columns result.elements

marked = alloy.with_columns(result)  # sublattice, sublattice_spin, ...
render(
    marked,
    "images/sublattice-order.png",
    color="sublattice_order",
    colormap="coolwarm",
    value_range=(-1, 1),
    width=600,
    height=600,
)

# every atom has a spin here, so correlation / rdf is the mean product of
# the spins of two atoms r apart; it falls to 1/e of its value at the
# nearest neighbors over the size of the domains
spins = SpatialCorrelation("sublattice_spin", grid_spacing=a / 2).compute(marked)
paired = spins.rdf > 0
r = spins.r[paired]
correlation = spins.correlation[paired] / spins.rdf[paired]
below = np.flatnonzero(correlation < correlation[0] / np.e)[0]
size = np.interp(
    correlation[0] / np.e,
    correlation[[below, below - 1]],
    r[[below, below - 1]],
)
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(r, correlation, "o-")
    ax.axhline(correlation[0] / np.e, color="0.6", lw=0.8)
    ax.axvline(size, color="0.6", lw=0.8)
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("correlation of the spins")
    plot.save(fig, "images/sublattice-order-correlation", formats=("png",))
```

![Antiphase B2 domains in NbMoTaW](images/sublattice-order.png){ width="49%" }
![Correlation of the sublattice spins](images/sublattice-order-correlation.png){ width="49%" }

*Left: the local order of each atom, red in domains of Mo and W on the
corners, blue in those of the other variant, white at the antiphase
boundaries. Right: the correlation of the spins falls to 1/e of its value
at the nearest neighbors, the gray lines, at about 18 Å.*

## Parameters

`SublatticeOrder(plus, minus, a, *, lattice="bcc", origin=None, radius=None, threshold=0.5)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `plus` | str or sequence of str | | | the elements that a positive order puts on the corners of the cubic cells |
| `minus` | str or sequence of str | | | the elements that a positive order puts on the centers |
| `a` | float64 | | Å | the lattice constant, approximate: along each axis the box holds the whole number of cubic cells nearest its length over `a`, and the sites are spaced by the box over the cells |
| `lattice` | str | `"bcc"` | | the lattice, one of `LATTICES`, which holds only bcc |
| `origin` | (3,) float64 | the origin of the box | Å | a site of the first sublattice, a corner |
| `radius` | float64 | `None` | Å | half the edge of the cube around each site over which the local order is the mean spin; without, no local order |
| `threshold` | float64 | 0.5 | | the local order above which an atom is in a domain of the first variant, +1, and below minus which in one of the second, −1; from 0 to below 1 |

`compute(system)` takes atoms with an `element` column in a box periodic
along x, y and z, its edges along the cubic axes. Each atom must lie within
0.45 of half the lattice constant of its site along every axis, and no two
on one site; sites may be empty. Thermal vibrations at moderate
temperatures stay within; for atoms that move farther, such as those of
Monte Carlo runs that relax the atoms, give the positions of the ideal
sites, those of the starting crystal, with the elements of the snapshot.

## Results

A `SublatticeOrderResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `elements` | tuple of str | the elements, by atomic number |
| `cells` | (3,) int64 | the number of cubic cells along x, y and z |
| `sublattice` | (N,) int8 | +1 for an atom on a corner of the cubic cells, −1 on a center |
| `spin` | (N,) int8 | the sublattice for an atom of the plus elements, minus it for one of the minus elements, 0 for the others |
| `order` | float64 | the mean spin of the atoms of the plus and minus elements |
| `excess` | (elements,) float64 | of each element, its atoms on the corners less those on the centers, over all its atoms |
| `local_order` | (N,) float64 or `None` | the mean spin of the atoms of the plus and minus elements in the cube around each atom's site, 0 where it holds none; with `radius` |
| `domain` | (N,) int8 or `None` | +1 where the local order is above the threshold, −1 where it is below minus it, 0 between; with `radius` |
| `fractions` | (3,) float64 or `None` | the fractions of the atoms in the domains +1, −1 and 0; with `radius` |
| `compositions` | (3, elements) float64 or `None` | the fraction of each element among the atoms of the domains +1, −1 and 0, a row of zeros for a domain without atoms; with `radius` |

`system.with_columns(result)` adds the columns `sublattice` and
`sublattice_spin`, and with a radius `sublattice_order` and
`sublattice_domain`. Where some atoms are of neither group, the mean
product of the spins of two atoms r apart is the correlation of
`"sublattice_spin"` over that of `"abs(sublattice_spin)"`.

## Errors

The constructor raises `InvalidParameter` for `plus` or `minus` without an
element, with an unknown element or one in both, an `a` or a `radius` that
is not a positive finite number, a lattice not in `LATTICES`, an origin that is not three
finite numbers, and a threshold outside 0 to below 1. `compute` raises it
for a system of no atoms or no atom of the plus or minus elements, a box
that is not periodic along x, y and z, not along them, or shorter than half
a cubic cell, an atom farther from its site than 0.45 of half the lattice
constant, not on a site of the bcc lattice or on the site of another; and
`MissingProperty` without an `element` column.

## Definition

Along each axis $e$ the box of length $L_e$ holds
$n_e = \operatorname{round}(L_e / a)$ cubic cells, and the sites lie on the
points of a grid of spacing $h_e = L_e / 2n_e$ from the origin $\mathbf o$.
The site of atom $i$ at $\mathbf x_i$ has the indices

$$
g_{ie} = \operatorname{round}\!\left(\frac{x_{ie} - o_e}{h_e}\right) \bmod 2n_e,
$$

all three even on the corners and all three odd on the centers. With
$p_i = +1$ on a corner and $-1$ on a center, and $\sigma_i = +1$ for the
plus elements, $-1$ for the minus ones and 0 for the others, the spin of
atom $i$ is $s_i = \sigma_i p_i$, and

$$
\eta = \frac{\sum_i s_i}{\sum_i |s_i|},
\qquad
d_X = \frac{N_X^{c} - N_X^{b}}{N_X},
$$

the order and the excess of element $X$, of whose $N_X$ atoms $N_X^c$ are on
corners and $N_X^b$ on centers. For an equiatomic alloy AB, with A plus and B
minus, $\eta$ is the long-range order parameter of Bragg and Williams. The
local order of atom $i$ is $\eta$ over the atoms $j$ whose sites lie in the
cube $|g_{je} - g_{ie}| \le m_e$ along every axis, with
$m_e = \operatorname{round}(R / h_e)$ for the radius $R$, counted once for
each of their periodic images in it, and 0 where it holds no atom of a plus
or minus element.

!!! quote "Please cite"
    [Bragg and Williams (1934)](../../reference/references.md#bragg1934).

## See also

- [Warren–Cowley parameters](warren-cowley.md), the short-range order.
- [Spatial correlation function](spatial-correlation.md).
