# Diffuse scattering

`mdapy.analysis.DiffuseScattering(a, radiation=None, *, weights=None,
center=(0, 0, 0), half_width=0.5, subtract_mean=True, laue=False,
symmetrize=None, tolerance=1e-6, anomalous=None, partials=False)` gives the intensity that a crystal scatters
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

## Powder patterns

A cube around the origin holds every wave vector of the box up to its half
width, the Bragg peaks with the rest: `powder()` averages it over the
directions, as a powder does, into the mean intensity on spherical shells
between the Bragg peaks and the sum over each family of Bragg peaks, and
`pattern()` turns that into the powder pattern of a wavelength in the units of
[`PowderDiffraction`](powder-diffraction.md). The pattern needs the full
intensity, computed with `subtract_mean=False` and without `laue`; the shells
of the intensity without the mean are a profile of the short-range order
alone. With `partials=True` the cube keeps the amplitudes of each element, and
`weighted()` gives the profile of another radiation, the full intensity,
without computing the cube again. The amplitudes take one complex128 cube per
element, 16 B times the points of the cube times the elements, besides the
intensity, 8 B per point: 0.65 GB and 0.08 GB for the 217³ points and four
elements below.

```python
from mdapy.analysis import PowderDiffraction

# every wave vector up to |h| = 4.5 r.l.u., the Bragg peaks with the rest,
# and the amplitudes of each element
cube = DiffuseScattering(
    a, "xray", half_width=4.5, subtract_mean=False, partials=True
).compute(moved)
profile = cube.powder()  # shells of 1/24 r.l.u., families of Bragg peaks
lab = profile.pattern(1.5406, (20, 120), 5000, broadening=0.05)

# 30 keV synchrotron X-rays, with f' and f'' of Henke et al. (1993), and
# neutrons, from the same partial profiles
synchrotron = profile.weighted(
    "xray",
    anomalous={"Nb": (0.10, 1.75), "Mo": (0.04, 1.89),
               "Ta": (-0.44, 2.63), "W": (-0.46, 2.72)},
).pattern(0.413, (5, 33), 5000, polarization=None, broadening=0.01)  # fmt: skip
neutrons = profile.weighted("neutron").pattern(1.5406, (20, 120), 5000,
                                               broadening=0.05)  # fmt: skip

check = PowderDiffraction(1.5406, (20, 120), 5000, broadening=0.05).compute(moved)
lab.intensity.sum() / check.intensity.sum()  # 0.99999
```

```python
with plot.style():
    fig, ax = plot.figure("double", 60)
    top = check.intensity.max()
    ax.semilogy(check.two_theta, check.intensity / top, color="0.7", lw=2,
                label="PowderDiffraction")  # fmt: skip
    ax.semilogy(lab.two_theta, lab.intensity / top, label="powder().pattern()")
    ax.semilogy(lab.two_theta, lab.diffuse / top, "--", label="its diffuse part")
    ax.set_xlabel("2θ (degrees)")
    ax.set_ylabel("Intensity / max")
    ax.set_ylim(1e-6, 2)
    ax.legend(loc="lower right")
    plot.save(fig, "images/diffuse-powder", formats=("png",))
```

![The powder pattern of the moved B2 domains](images/diffuse-powder.png)

*The domains with their atoms moved, Cu Kα1 X-rays: the pattern of the
profile and that of `PowderDiffraction`, which sums over each wave vector of
the box. Their totals agree to 1e-5. Between the peaks `PowderDiffraction`
counts the wave vectors that fall in each bin, which scatters around the mean;
the profile takes the mean intensity of each shell times the number of wave
vectors the shell holds on average, the pattern of a large crystal. The Bragg
peaks are Gaussians at their exact angles, and the part between them is
broadened as by `PowderDiffraction`. 217³ points and four elements:
the cube 6 s on 4 threads, at most 2.0 GB, the profile 0.8 s, each pattern a
few milliseconds.*

`PowderDiffraction` gives the same pattern from any box, without the
amplitudes; the profile serves many wavelengths, radiations and lattice
constants at once, and shows the diffuse part of the pattern apart from the
peaks. The B2 superstructure peaks (100), whose family sum is 7e-7 of that of
(110) for X-rays here, fall under the diffuse scattering of the domains.

`powder(width=None)` returns a `PowderProfile`:

| Attribute or method | Type | Meaning |
|---|---|---|
| `h` | (bins,) float64 | the middles of the shells, `width` apart from 0 to the half width of the cube (default one step), in r.l.u. |
| `diffuse` | (bins,) float64 | the mean intensity per atom of the points of each shell that are not Bragg peaks, NaN in shells without them |
| `counts` | (bins,) int64 | the number of those points |
| `families` | (F,) int64 | h² + k² + l² of each family of Bragg peaks, h, k and l whole numbers, up to the outer edge of the last shell |
| `multiplicity` | (F,) int64 | the number of Bragg peaks of each family |
| `bragg` | (F,) float64 | the sum of the intensity per atom over the peaks of each family |
| `cells`, `a` | (3,) int64, (3,) float64 | the cells and lattice constants of the box |
| `radiation` | str or None | `"xray"`, `"neutron"`, or `None` for weights given for every element |
| `subtract_mean`, `laue` | bool | whether the intensity is without the mean weight and in Laue units, as the cube was computed; `False` from `weighted` |
| `partial_diffuse`, `partial_bragg` | dict or None | `diffuse` and `bragg` of the partial intensity of each pair of elements `(s, t)`, `s` not after `t` by atomic number, from the amplitudes; `None` without them |
| `weighted(radiation=None, *, weights=None, anomalous=None)` | `PowderProfile` | the profile of another radiation from the partial profiles, the full intensity, the weights at the middle of each shell and of each family |
| `pattern(wavelength=1.5406, two_theta=(10, 90), bins=1600, *, lattice_constant=None, lorentz=True, polarization="unpolarized", broadening=None)` | `PowderDiffractionResult` | the powder pattern of the full intensity, with its parts `diffuse` and `bragg`, in the units of `PowderDiffraction`, [as below](#definition) |

`pattern` takes the angles from `lattice_constant` when given, as a measured
one, |q| = 2π |h| / a, and from the mean lattice constant of the box
otherwise; the profile and its weights stay those of the box. Its `broadening`
is the full width at half maximum in degrees of a Gaussian that each family of
Bragg peaks takes at its exact angle, and over which the part between the
peaks is spread bin by bin as by `PowderDiffraction`: the two describe the
same instrument. Normalizing to a peak, subtracting a reference and the like
are left to the user. The shells and families take one lattice constant, so
`powder` needs cubic cells; `PowderDiffraction` takes boxes of any shape.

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
| `symmetrize` | str | `None` | | `"cubic"`, the mean over the 48 rotations and reflections of the cube; the box holds the same number of cells along each axis. The images hold q and −q, so the mean leaves no difference between them, which anomalous terms make |
| `tolerance` | float64 | 1e-6 | | relative tolerance of the non-uniform transform, from 1e-14 to 0.1 |
| `anomalous` | dict of str to tuple of float64 | `None` | electrons | the anomalous terms f′ and f″ of some elements, which their X-ray form factors take as f(q) + f′ + i f″; X-rays only, for elements without a weight. Tables such as those of [Henke, Gullikson and Davis (1993)](../reference/references.md#henke1993) give them by energy, their f₁ being Z + f′ |
| `partials` | bool | `False` | | whether the result keeps the amplitudes of each element, for the partial intensities of pairs and for `PowderProfile.weighted`; not with `symmetrize` |

`compute(system, *, progress=None, cancel=None)` takes the arguments of
[every analysis](index.md#parameters); the system needs an `element`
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
| `radiation` | str or None | `"xray"`, `"neutron"`, or `None` for weights given for every element |
| `amplitudes` | dict of str to 3D complex128, or None | with `partials`, the sum of $e^{i\mathbf q\cdot\mathbf r_j}$ over the atoms of each element at each point, over $\sqrt N$; `None` otherwise |
| `subtract_mean`, `laue` | bool | as the intensity was computed |
| `at(h, k, l)` | float64 | the intensity at a point of the cube |
| `section(axis, value)` | 2D float64 | the plane of the cube normal to `"h"`, `"k"` or `"l"` at a value, over the other two axes in order |
| `radial(width=None)` | two (bins,) float64 | the middles of spherical shells around the center, `width` apart from 0 to the half width (default one step), and the mean intensity in each, NaN in empty ones |
| `directional(directions, within=15.0, width=None)` | two (bins,) float64 | the same, of the points within `within` degrees of one of the directions or its opposite |
| `partial(s, t)` | 3D float64 | the partial intensity of elements `s` and `t`, Re(A<sub>s</sub> A<sub>t</sub>\*) of their amplitudes, [as below](#definition) |
| `powder(width=None)` | `PowderProfile` | the powder average of a cube around the origin, [above](#powder-patterns) |

## Errors

`DiffuseScattering` raises `InvalidParameter` for an `a`, `half_width`,
`tolerance` or weight that is not a finite number in its range, an unknown
`radiation` or `symmetrize`, a `center` that is not three finite numbers,
anomalous terms that are not two finite numbers, are not of X-rays or are of
an element with a weight, and `partials` with `symmetrize`.
`compute` raises `MissingProperty` without an `element` column, and
`InvalidParameter` for no atoms, an element without a weight, a box that is
not periodic or not along x, y and z or holds no cubic cell, a center not on
the grid of the box, cubic symmetry with different numbers of cells along the
axes, Laue units of weights that are all the same, and X-rays beyond the
75.40 1/Å of their form factors. The methods of the result raise
`InvalidParameter` for points and planes off the grid of the cube, shells
wider than its half width, zero directions, `partial` without amplitudes or of
an element not in the system, and `powder` of a cube not around the origin
or of cells whose lattice constants differ by more than 1e-3 of their mean,
for which `PowderDiffraction` takes the box. `PowderProfile.weighted` raises
`InvalidParameter` without partial profiles and for weights as
`DiffuseScattering`; `pattern`, for a profile of the intensity without the
mean weight or in Laue units, which needs the cube computed with
`subtract_mean=False, laue=False`, for a wavelength, number of bins, lattice
constant or broadening that is not positive, a range of 2θ outside 0 to 180 or
not increasing, an unknown polarization, and angles beyond the shells of the
profile.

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
$f(q)$ of [Waasmaier and Kirfel (1995)](../reference/references.md#waasmaier1995),
a scattering length $b$ of [Rauch and Waschkowski (2003)](../reference/references.md#rauch2003)
or a weight given, $x_a$ the fraction of element $a$ and
$\langle w \rangle = \sum_a x_a w_a$, the intensity per atom of $N$ atoms at
$\mathbf r_j$ is

$$
I(\mathbf q) = \frac{1}{N} \Big| \sum_{j=1}^{N} \big[ w_j(q) - \langle w \rangle(q) \big]\,
e^{i \mathbf q \cdot \mathbf r_j} \Big|^2
$$

with `subtract_mean`, and with $w_j$ alone in the sum without. Real weights
scatter alike at $\mathbf q$ and $-\mathbf q$; with anomalous terms,
$w = f(q) + f' + i f''$, a crystal without a center of symmetry scatters them
differently, and the sign of the exponent is that of crystallography. In Laue
units, with `laue`, it is divided by
$\sigma^2(q) = \sum_a x_a \big|w_a(q) - \langle w \rangle(q)\big|^2$, so that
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
([Warren, Averbach and Roberts 1951](../reference/references.md#warren1951)).
`subtract_mean=True` keeps the second term alone, `False` all three, as an
experiment measures them. On the sites of a full lattice $S_0$ is zero at
every wave vector of the box but the Bragg peaks, and the two agree there.

With `symmetrize="cubic"` the intensity at each point is the mean over its
images by the 48 rotations and reflections of the cube, the permutations of
(h, k, l) with any signs:

$$
I_\text{sym}(\mathbf q) = \frac{1}{48} \sum_{g} I(g\,\mathbf q).
$$

The images of the center are computed once each up to sign, the sums of
each element at $\mathbf q$ giving those at $-\mathbf q$: three cubes for
H = (1 0 0).

With `partials` the amplitudes of each element are
$A_s(\mathbf q) = \sum_{j \in s} e^{i\mathbf q\cdot\mathbf r_j} / \sqrt N$,
and the partial intensities $P_{st} = \mathrm{Re}(A_s A_t^*)$. Without the
mean, the intensity of weights $w_s$ is

$$
\frac{I(\mathbf q) + I(-\mathbf q)}{2} = \sum_{s,t} \mathrm{Re}(w_s w_t^*)\, P_{st}(\mathbf q),
$$

$I(\mathbf q)$ itself for real weights. Complex ones add
$-\sum_{s,t} \mathrm{Im}(w_s w_t^*)\, \mathrm{Im}(A_s A_t^*)$ to $I(\mathbf q)$,
which changes sign from $\mathbf q$ to $-\mathbf q$ and cancels in a powder,
whose shells and families hold both.

`powder` puts the points of a cube around the origin that are not Bragg
peaks, h, k and l not all whole numbers, in shells $i w \le |\mathbf h| <
(i + 1) w$, and the Bragg peaks in families of the same
$m = h^2 + k^2 + l^2 > 0$ with $\sqrt m$ up to the outer edge of the last
shell, which no h, k or l of the family passes; `weighted` sums the partial
profiles as above, the weights at the middle $|\mathbf h|$ of each shell and
at $\sqrt m$, at
$q = 2\pi |\mathbf h| / a$, a the mean lattice constant. `pattern` gives
each bin of 2θ, of width $\Delta$ and middle $2\theta$ with
$|\mathbf h| = 2a \sin\theta / \lambda$, the mean $\bar I$ of the shells
there, interpolated linearly in 2θ between the middles of the shells, times
the points of the box in it on average,

$$
I_\text{bin} = \bar I(|\mathbf h|)\, n_x n_y n_z\, 4\pi |\mathbf h|^2 \frac{d|\mathbf h|}{d(2\theta)}\, \Delta\, L(\theta) P(\theta),
$$

$n_x n_y n_z$ the points per r.l.u.³, convolved with the Gaussian of the
broadening as `PowderDiffraction` does, and each family its sum $I_m$ times
$L P$ at its angle, in its bin or as that Gaussian of area $I_m L P$, with
$L = 1/(\sin^2\theta\cos\theta)$ and $P = 1 + \cos^2 2\theta$ as
`PowderDiffraction` takes them: the sum over the bins is that of
`PowderDiffraction` but for the count of points in each shell, which a large
box averages away.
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
([Barnett, Magland and af Klinteberg 2019](../reference/references.md#barnett2019)).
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
largest. A cube of more than 191 points along an axis is computed in tiles
of at most 191 points along each, each tile its own transform around its
middle, so that the grid of a tile takes at most 0.9 GB. Both transforms sum
$e^{-i\mathbf q\cdot\mathbf r_j}$ where the definition has
$e^{i\mathbf q\cdot\mathbf r_j}$; with the conjugates of the weights they give
the conjugates of the sums of the definition, whose squares are the same. The
spreading runs in parallel over slabs of the grid along x, first every other
slab and then those between, each its atoms in a fixed order, so that the result is the
same for any number of threads.

X-rays weigh each element by its form factor at each $|\mathbf q|$, so their
sums are one transform per element, as with `partials`; weights that do not
depend on q, of neutrons or given, take one transform for the whole system. For 9.8 million
atoms of four elements, a cube of half width 0.5 r.l.u. of 171³ points around
H and cubic symmetry, on 10 threads: on the sites 1.4 s, at displaced
positions 3.4 s (three transforms), X-rays at displaced positions 14 s, with
at most 3.3 GB of memory.

!!! quote "Please cite"
    [Barnett, Magland and af Klinteberg (2019)](../reference/references.md#barnett2019)
    for the non-uniform transform, and for the weights
    [Waasmaier and Kirfel (1995)](../reference/references.md#waasmaier1995) or
    [Rauch and Waschkowski (2003)](../reference/references.md#rauch2003), and
    the tables of the anomalous terms used, as
    [Henke, Gullikson and Davis (1993)](../reference/references.md#henke1993).
