# Sublattice order

A bcc crystal consists of two simple cubic sublattices: the corners and the centers of its
cubic cells. In an alloy with B2 (CsCl) order, one group of elements prefers the corners
and another group the centers. The sublattice order measures how complete this long-range
order is.

In MDAPY it is the class `SublatticeOrder`. You name the two groups of elements. The order
is +1 when the first group is entirely on the corners and the second entirely on the
centers. It is −1 the other way round, and near 0 in a random alloy. These two
arrangements are the two variants of the B2 structure:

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

A real alloy often contains domains of both variants, which meet at antiphase boundaries.
Their contributions to the global order partly cancel. To find the domains, give a
`radius`. MDAPY then also computes a local order, averaged over a cube around each site.

The example is an equiatomic NbMoTaW crystal with domains of both variants. Mo and W form
one group, Nb and Ta the other, and the elements of a tenth of the atoms are chosen at
random. The local order in cubes with half an edge of 5 Å finds the domains. Their size
follows from the correlation of the spins, which are +1 or −1 for an atom that follows the
first or the second variant, computed with [`SpatialCorrelation`](spatial-correlation.md):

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

*Left: the local order of each atom. Domains with Mo and W on the corners are red, those
of the other variant are blue, and the antiphase boundaries between them are white. Right:
the correlation of the spins against the distance. The gray lines mark where it has fallen
to 1/e of its value at the nearest neighbors, at about 18 Å.*

## Parameters

`SublatticeOrder(plus, minus, a, *, lattice="bcc", origin=None, radius=None, threshold=0.5)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `plus` | str or sequence of str | | | the elements that a positive order puts on the corners of the cubic cells |
| `minus` | str or sequence of str | | | the elements that a positive order puts on the centers |
| `a` | float64 | | Å | the approximate lattice constant; along each axis MDAPY divides the box into the whole number of cubic cells that is nearest to its length divided by `a` |
| `lattice` | str | `"bcc"` | | the lattice, one of `LATTICES`, which holds only bcc |
| `origin` | (3,) float64 | the origin of the box | Å | the position of a site of the first sublattice, that is, a corner of a cubic cell |
| `radius` | float64 | `None` | Å | half the edge of the cube around each site over which the local order is averaged; without it, no local order is computed |
| `threshold` | float64 | 0.5 | | an atom is in a domain of the first variant, +1, when its local order is above this value, and in one of the second, −1, when it is below minus this value; from 0 to below 1 |

`compute(system)` takes atoms with an `element` column. The box must be periodic along x,
y and z, with its edges along these axes, which are also the cubic axes of the crystal.
Some sites may be empty, but two atoms must not be on the same site.

**Displaced atoms.** Each atom must lie close to its site: along every axis, its distance
from the site must be at most 0.45 of half the lattice constant. Thermal vibrations at
moderate temperatures stay within this limit. If the atoms move farther, for example in
Monte Carlo runs that relax the atoms, use the positions of the ideal sites instead. These
are the positions of the starting crystal, combined with the elements of the snapshot.

## Results

`compute` returns a `SublatticeOrderResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `elements` | tuple of str | the elements, by atomic number |
| `cells` | (3,) int64 | the number of cubic cells along x, y and z |
| `sublattice` | (N,) int8 | +1 for an atom on a corner of the cubic cells, −1 on a center |
| `spin` | (N,) int8 | `sublattice` for an atom of the plus elements, −`sublattice` for one of the minus elements, 0 for the others |
| `order` | float64 | the mean spin of the atoms of the plus and minus elements |
| `excess` | (elements,) float64 | for each element, the number of its atoms on the corners minus the number on the centers, divided by the number of all its atoms |
| `local_order` | (N,) float64 or `None` | the mean spin of the atoms of the plus and minus elements in the cube around the site of each atom, 0 where the cube contains none; with `radius` |
| `domain` | (N,) int8 or `None` | +1 where the local order is above the threshold, −1 where it is below minus it, 0 between; with `radius` |
| `fractions` | (3,) float64 or `None` | the fractions of the atoms in the domains +1, −1 and 0; with `radius` |
| `compositions` | (3, elements) float64 or `None` | the fraction of each element among the atoms of the domains +1, −1 and 0, a row of zeros for a domain without atoms; with `radius` |

`system.with_columns(result)` adds the columns `sublattice` and `sublattice_spin`. With
`radius` it also adds `sublattice_order` and `sublattice_domain`.

The example computes the mean product of the spins of two atoms at the distance r as
`correlation / rdf`, because every atom has a spin of +1 or −1. If some atoms belong to
neither group, divide the correlation of `"sublattice_spin"` by the correlation of
`"abs(sublattice_spin)"` instead.

## Errors

The constructor raises `InvalidParameter`

- when `plus` or `minus` contains no element or an unknown one, or when both contain the
  same element;
- when `a` or `radius` is not a positive finite number;
- when `lattice` is not in `LATTICES`;
- when `origin` is not three finite numbers;
- when `threshold` is not at least 0 and below 1.

`compute` raises `MissingProperty` when the system has no `element` column. It raises
`InvalidParameter`

- when the system has no atoms, or none of the plus or minus elements;
- when the box is not periodic along x, y and z, or its edges are not along these axes;
- when the box is so short along an axis that its length divided by `a` rounds to zero;
- when an atom is farther from the nearest site along an axis than 0.45 of half the
  lattice constant;
- when an atom is not on a site of the bcc lattice, or two atoms are on the same site.

## Definition

**The sites.** Along each axis $e$, the box of length $L_e$ contains
$n_e = \operatorname{round}(L_e / a)$ cubic cells. The sites lie on the points of a grid
with the spacing $h_e = L_e / 2n_e$ from the origin $\mathbf o$. The site of atom $i$ at
$\mathbf x_i$ has the indices

$$
g_{ie} = \operatorname{round}\!\left(\frac{x_{ie} - o_e}{h_e}\right) \bmod 2n_e,
$$

The three indices are all even on the corners and all odd on the centers.

**The order.** Let $p_i$ be $+1$ on a corner and $-1$ on a center. Let $\sigma_i$ be $+1$
for the plus elements, $-1$ for the minus elements and 0 for the others. The spin of atom
$i$ is $s_i = \sigma_i p_i$. The order $\eta$ and the excess $d_X$ of element $X$ are

$$
\eta = \frac{\sum_i s_i}{\sum_i |s_i|},
\qquad
d_X = \frac{N_X^{c} - N_X^{b}}{N_X},
$$

Here $N_X$ is the number of atoms of element $X$, of which $N_X^c$ are on corners and
$N_X^b$ on centers. For an equiatomic alloy AB with A as plus and B as minus, $\eta$ is
the long-range order parameter of Bragg and Williams.

**The local order.** The local order of atom $i$ is $\eta$ computed only over the atoms
$j$ whose sites lie in the cube $|g_{je} - g_{ie}| \le m_e$ along every axis. Here
$m_e = \operatorname{round}(R / h_e)$ for the radius $R$. If the cube is larger than the
box, an atom counts once for each of its periodic images in the cube. The local order is 0
when the cube contains no atom of a plus or minus element.

!!! quote "Please cite"
    [Bragg and Williams (1934)](../reference/references.md#bragg1934).

## See also

- The [Warren–Cowley parameters](warren-cowley.md) measure the short-range order.
- The [spatial correlation function](spatial-correlation.md) gives the size of the
  domains, as in the example.
