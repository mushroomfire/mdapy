# Diffuse scattering

`mdapy.analysis.DiffuseScattering(a, radiation=None, *, weights=None,
center=(0, 0, 0), half_width=0.5, subtract_mean=True, laue=False,
symmetrize=None, tolerance=1e-6)` gives the intensity that a crystal scatters
in a cube of reciprocal space around a point, between and around its Bragg
peaks: the diffuse scattering of chemical short-range order, of antiphase
domains and of the displacements of the atoms from their sites. Its points
are the wave vectors of the periodic box, in reciprocal lattice units of the
cubic cells it holds. The atoms are weighted by their X-ray form factors, their
neutron scattering lengths, or weights given for the elements, as +1 and −1
for the two kinds of atoms of an order; the [total scattering](total-scattering.md)
of the same atoms averages over the directions of q instead.

An equiatomic NbMoTaW crystal in B2 domains of both variants, Mo and W
against Nb and Ta, scatters around H = (1 0 0), where the B2 order puts its
superstructure peak:

```python
import numpy as np
from mdapy.analysis import DiffuseScattering
from mdapy.build import build_crystal

a = 3.24
crystal = build_crystal("bcc", a, repeat=24)
x = np.asarray(crystal["positions"])
rng = np.random.default_rng(0)
# each atom takes the variant of the nearest of 80 random centers
centers = rng.random((80, 3)) * crystal.box.lengths
step = x[:, None, :] - centers
step -= np.round(step / crystal.box.lengths) * crystal.box.lengths
variant = np.argmin((step**2).sum(axis=-1), axis=1) % 2 == 0
corner = np.rint(x[:, 0] / (a / 2)).astype(int) % 2 == 0
element = np.where(
    variant == corner,
    rng.choice(["Mo", "W"], len(x)),
    rng.choice(["Nb", "Ta"], len(x)),
)
alloy = crystal.with_columns(element=element)

# the B2 order, Mo and W +1, Nb and Ta -1, in a cube of half width 0.5 around H
spin = {"Mo": 1.0, "W": 1.0, "Nb": -1.0, "Ta": -1.0}
analysis = DiffuseScattering(
    a, weights=spin, center=(1, 0, 0), laue=True, symmetrize="cubic"
)
order = analysis.compute(alloy)
order.method  # "fft": the atoms are on their sites
order.at(1, 0, 0)  # 1.1: the domains cancel at H
distance, shell = order.radial()  # the mean on spherical shells around H
_, along_100 = order.directional([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
_, along_111 = order.directional([[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1]])

# the atoms moved off their sites at random, 0.1 Å along each axis
moved = alloy.with_columns(positions=x + rng.normal(scale=0.1, size=x.shape))
displaced = analysis.compute(moved)
displaced.method  # "nufft"
_, displaced_shell = displaced.radial()
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, (left, right) = plot.figure("double", 65, ncols=2)
    image = left.imshow(
        np.log10(order.section("l", 0.0).T),
        origin="lower",
        extent=(order.h[0], order.h[-1], order.k[0], order.k[-1]),
        vmin=-1,
    )
    left.set_xlabel("h (r.l.u.)")
    left.set_ylabel("k (r.l.u.)")
    fig.colorbar(image, ax=left, label="log$_{10}$ I (Laue units)")
    right.semilogy(distance, shell, label="shell")
    right.semilogy(distance, along_100, label=r"$\langle 100 \rangle$")
    right.semilogy(distance, along_111, label=r"$\langle 111 \rangle$")
    right.semilogy(distance, displaced_shell, "--", label="shell, displaced")
    right.set_xlabel("|q − H| (r.l.u.)")
    right.set_ylabel("I (Laue units)")
    right.legend()
    plot.save(fig, "images/diffuse-scattering", formats=("png",))
```

![The diffuse scattering of B2 domains around H](images/diffuse-scattering.png)

*Left: the (h k 0) plane through H. Right: the mean intensity on shells
around H, and along ⟨100⟩ and ⟨111⟩, within 15° of the directions. At H the
intensity is N η², η the order of the whole crystal, which the domains of
both variants cancel; around H their antiphase boundaries spread it over
about a / d = 0.18 r.l.u., d = 18 Å the size of a domain, the cube root of
the box over 80. Moved at random, the atoms scatter less near
H by the Debye–Waller factor exp(−|H|² σ²) = 0.963, |H| = 2π/a and σ = 0.1 Å,
and farther out add the scattering of their displacements.*

X-rays hardly see this order: Mo and W have one electron more than Nb and Ta,
their neighbors in the periodic table, and `DiffuseScattering(a, "xray", ...)`
finds about 1 Laue unit, the scattering of Mo against W and Nb against Ta,
which the domains leave at random, with a trace of the domains near H.

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `a` | float64 | | Å | lattice constant, approximate: the box holds the whole number of cubic cells nearest its length over `a` along each axis |
| `radiation` | str | `None` | | `"xray"`, the form factors of neutral atoms at \|q\|, or `"neutron"`, the coherent scattering lengths of the natural elements; `None`, every element weighted by `weights` |
| `weights` | dict of str to float64 | `None` | | weights that replace those of the radiation for some elements, or of all without a radiation |
| `center` | (3,) float64 | (0, 0, 0) | r.l.u. | the point at the center of the cube; times the cells along each axis a whole number |
| `half_width` | float64 | 0.5 | r.l.u. | half the edge of the cube, rounded to whole steps along each axis |
| `subtract_mean` | bool | `True` | | whether the mean weight is subtracted from each atom's, [as below](#definition) |
| `laue` | bool | `False` | | whether the intensity is in Laue units, over the variance of the weights |
| `symmetrize` | str | `None` | | `"cubic"`, the mean over the 48 rotations and reflections of the cube; the box holds the same number of cells along each axis |
| `tolerance` | float64 | 1e-6 | | relative tolerance of the non-uniform transform, from 1e-14 to 0.1 |

`compute(system, *, progress=None, cancel=None)` takes the arguments of
[every analysis](overview.md#parameters); the system needs an `element`
column and a box periodic along x, y and z with its edges along them, the
cubic axes.

## Results

A `DiffuseScatteringResult`:

| Attribute or method | Type | Meaning |
|---|---|---|
| `h`, `k`, `l` | (2m + 1,) float64 | the coordinates of the points of the cube along each axis in r.l.u., m the steps of the half width |
| `intensity` | (len(h), len(k), len(l)) float64 | the intensity per atom at each point, in the squared units of the weights or in Laue units |
| `center` | (3,) float64 | the center in r.l.u. |
| `cells` | (3,) int64 | the cubic cells of the box along x, y and z; the points are one over them apart |
| `a` | (3,) float64 | the lattice constant along each axis, the length of the box over its cells, in Å |
| `method` | str | `"fft"` for atoms on their sites, `"nufft"` otherwise, [as below](#computation) |
| `at(h, k, l)` | float64 | the intensity at a point of the cube |
| `section(axis, value)` | 2D float64 | the plane of the cube normal to `"h"`, `"k"` or `"l"` at a value, over the other two axes in order |
| `radial(width=None)` | two (bins,) float64 | the middles of spherical shells around the center, `width` apart from 0 to the half width (default one step), and the mean intensity in each, NaN in empty ones |
| `directional(directions, within=15.0, width=None)` | two (bins,) float64 | the same, of the points within `within` degrees of one of the directions or its opposite |

## Errors

`DiffuseScattering` raises `InvalidParameter` for an `a`, `half_width`,
`tolerance` or weight that is not a finite number in its range, an unknown
`radiation` or `symmetrize`, and a `center` that is not three finite numbers.
`compute` raises `MissingProperty` without an `element` column, and
`InvalidParameter` for no atoms, an element without a weight, a box that is
not periodic or not along x, y and z or holds no cubic cell, a center not on
the grid of the box, cubic symmetry with different numbers of cells along the
axes, Laue units of weights that are all the same, and X-rays beyond the
75.40 1/Å of their form factors. The methods of the result raise
`InvalidParameter` for points and planes off the grid of the cube, shells
wider than its half width, and zero directions.

## Definition

A box of lengths $L_x, L_y, L_z$ holds $n_e = \mathrm{round}(L_e / a)$ cubic
cells along each axis, of lattice constants $a_e = L_e / n_e$. Its wave
vectors are

$$
\mathbf q = 2\pi \left( \frac{h}{a_x}, \frac{k}{a_y}, \frac{l}{a_z} \right),
\qquad h n_x,\; k n_y,\; l n_z \text{ whole numbers},
$$

(h, k, l) in reciprocal lattice units (r.l.u.), one over the cells apart.
With $w_j(q)$ the weight of atom $j$ at $q = |\mathbf q|$, a form factor
$f(q)$ of [Waasmaier and Kirfel (1995)](../../reference/references.md#waasmaier1995),
a scattering length $b$ of [Rauch and Waschkowski (2003)](../../reference/references.md#rauch2003)
or a weight given, $x_a$ the fraction of element $a$ and
$\langle w \rangle = \sum_a x_a w_a$, the intensity per atom of $N$ atoms at
$\mathbf r_j$ is

$$
I(\mathbf q) = \frac{1}{N} \Big| \sum_{j=1}^{N} \big[ w_j(q) - \langle w \rangle(q) \big]\,
e^{-i \mathbf q \cdot \mathbf r_j} \Big|^2
$$

with `subtract_mean`, and with $w_j$ alone in the sum without. In Laue
units, with `laue`, it is divided by
$\sigma^2(q) = \sum_a x_a \big[w_a(q) - \langle w \rangle(q)\big]^2$, so that
atoms of random kinds on the sites of a lattice scatter 1 on average. For
atoms on a grid of spacing $a_e / 2$, at most one on each point, and weights
that do not depend on q, the mean of $I / \sigma^2$ over a period of the
grid, h, k and l each over a range of 2, is exactly 1 with `subtract_mean`,
whatever the order of the atoms.

The sum without the mean is that of the average atom and that of the
differences, $\langle w \rangle S_0 + S_1$, with
$S_0 = \sum_j e^{-i\mathbf q\cdot\mathbf r_j}$ and
$S_1 = \sum_j (w_j - \langle w \rangle) e^{-i\mathbf q\cdot\mathbf r_j}$:

$$
N I = \langle w \rangle^2 |S_0|^2 + |S_1|^2
+ 2 \langle w \rangle\, \mathrm{Re}\big(S_0^* S_1\big).
$$

The first term holds the Bragg peaks of the average lattice, weakened by the
displacements of the atoms, and around them the Huang and thermal diffuse
scattering of those displacements; the second, the chemical order, the
scattering of the differences between the atoms at their positions; the
third, the size effect of displacements that depend on the kinds of atoms,
which makes the diffuse peaks asymmetric
([Warren, Averbach and Roberts 1951](../../reference/references.md#warren1951)).
`subtract_mean=True` keeps the second term alone, `False` all three, as an
experiment measures them. On the sites of a full lattice $S_0$ is zero at
every wave vector of the box but the Bragg peaks, and the two agree there.

With `symmetrize="cubic"` the intensity at each point is the mean over its
images by the 48 rotations and reflections of the cube, the permutations of
(h, k, l) with any signs:

$$
I_\text{sym}(\mathbf q) = \frac{1}{48} \sum_{g} I(g\,\mathbf q).
$$

The images of the center are computed once each up to sign, as real weights
scatter alike at $\mathbf q$ and $-\mathbf q$: three cubes for H = (1 0 0).
The shells of `radial` hold the points at $i w \le |\mathbf q - \mathbf q_c|
< (i + 1) w$ in r.l.u., $\mathbf q_c$ the center, for $i$ from 0 while
$(i + 1) w$ is within the half width of the cube; `directional` keeps those
whose angle from $\pm\mathbf d$, one of the directions, is below `within`.

## Computation

With the atoms within $10^{-9}$ steps of the grid of spacing $a_e / 2$, as
on the sites of a bcc, fcc or simple cubic crystal, the sums are the
discrete Fourier transform of the weights on that grid, of
$2n_x \times 2n_y \times 2n_z$ points, by `numpy.fft`: exact up to rounding,
at any wave vector of the box. Otherwise they are a type-1 non-uniform fast
Fourier transform of the fractional coordinates $\mathbf s_j$ of the atoms,
at the offsets $\mathbf m$ from the center $\mathbf k_0 = (h n_x, k n_y,
l n_z)$ of the cube,
$F(\mathbf m) = \sum_j c_j e^{-2\pi i \mathbf k_0\cdot\mathbf s_j}\,
e^{-2\pi i \mathbf m\cdot\mathbf s_j}$, as finufft computes it
([Barnett, Magland and af Klinteberg 2019](../../reference/references.md#barnett2019)).
Each strength, times its phase, is spread onto a periodic grid of at least
twice the points of the cube along each axis by the kernel

$$
\phi(z) = e^{\beta \left(\sqrt{1 - z^2} - 1\right)}, \qquad |z| \le 1,
$$

over $w = \max\big(2, \lceil \log_{10}(10 / \text{tolerance}) \rceil\big)$
points along each axis, $z$ the distance over half of them and
$\beta = 2.30\, w$ (2.20, 2.26 and 2.38 for w = 2, 3 and 4). The grid is
Fourier transformed by `numpy.fft` and divided at each mode by the transform
of the kernel along each axis, which Gauss–Legendre quadrature gives. The
amplitudes are then within about `tolerance` of the sums, relative to the
largest. The spreading runs in parallel over slabs of the grid along x, those
two apart at once, each its atoms in a fixed order, so that the result is the
same for any number of threads.

X-rays weigh each element by its form factor at each $|\mathbf q|$, so their
sums are one transform per element; weights that do not depend on q, of
neutrons or given, take one transform for the whole system. For 9.8 million
atoms of four elements, a cube of half width 0.5 r.l.u. of 171³ points around
H and cubic symmetry, on 10 threads: on the sites 1.4 s, at displaced
positions 3.4 s (three transforms), X-rays at displaced positions 14 s, with
at most 3.3 GB of memory.

!!! quote "Please cite"
    [Barnett, Magland and af Klinteberg (2019)](../../reference/references.md#barnett2019)
    for the non-uniform transform, and for the weights
    [Waasmaier and Kirfel (1995)](../../reference/references.md#waasmaier1995) or
    [Rauch and Waschkowski (2003)](../../reference/references.md#rauch2003).
