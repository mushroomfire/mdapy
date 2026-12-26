# Diffuse scattering

Between and around its Bragg peaks a crystal also scatters, more weakly, wherever it
departs from a perfect lattice. This diffuse scattering shows the chemical short-range
order of an alloy, its antiphase domains, and the displacements of the atoms from their
sites.

In MDAPY the class `DiffuseScattering` computes the scattered intensity in a cube of
reciprocal space around a point that you choose. The points of the cube are the wave
vectors of the periodic box. Their coordinates (h, k, l) are in reciprocal lattice units
(r.l.u.) of the cubic cells in the box. The atoms are weighted by their X-ray form
factors, by their neutron scattering lengths, or by weights that you give for each
element, such as +1 and −1 for the two kinds of atoms in an ordered alloy. If you need
only the average over all directions of q, use [total scattering](total-scattering.md).

The example is an equiatomic NbMoTaW crystal with domains of both variants of the B2
structure. Mo and W prefer one sublattice, Nb and Ta the other. The B2 order has a
superstructure peak at H = (1 0 0), and the example computes the scattering around it:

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

*Left: the intensity in the (h k 0) plane through H. Right: the mean intensity on
spherical shells around H, and along ⟨100⟩ and ⟨111⟩, within 15° of these directions. At H
the intensity is N η², where η is the order of the whole crystal. It is small, because the
domains of the two variants cancel. The antiphase boundaries between them spread the
intensity around H, over about a / d = 0.18 r.l.u. Here d = 18 Å is the size of a domain,
the cube root of the volume of the box divided by 80. When the atoms are displaced at
random, the intensity near H falls by the Debye–Waller factor exp(−|H|² σ²) = 0.963,
with |H| = 2π/a and σ = 0.1 Å. Farther out, the displacements add scattering of their
own.*

X-rays hardly see this order, because Mo and W have only one electron more than their
neighbors in the periodic table, Nb and Ta. `DiffuseScattering(a, "xray", ...)` finds
about 1 Laue unit. This is the scattering of Mo against W and of Nb against Ta, which are
mixed at random in the domains, with a trace of the domains near H.

## Powder patterns

A cube around the origin contains every wave vector of the box up to its half width,
including the Bragg peaks. From such a cube you can compute the diffraction pattern of a
powder in two steps:

1. `powder()` averages the intensity over all directions, as a powder does. It returns a
   profile with the mean intensity on spherical shells between the Bragg peaks, and with
   the sum over each family of Bragg peaks.
2. `pattern()` turns this profile into the powder pattern for a wavelength, in the same
   units as [`PowderDiffraction`](powder-diffraction.md).

The pattern needs the full intensity, so compute the cube with `subtract_mean=False` and
without `laue`. If you subtract the mean, the shells of the profile show only the
short-range order.

With `partials=True` the result also stores the amplitudes of each element. `weighted()`
then gives the profile for another radiation, always for the full intensity, without
computing the cube again.

**Memory.** The intensity takes 8 B for each point of the cube. The amplitudes take 16 B
for each point and element. For the 217³ points and four elements of the next example,
these are 0.08 GB and 0.65 GB.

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

*The powder pattern for Cu Kα1 X-rays of the domains with displaced atoms, from the
profile and from `PowderDiffraction`, which sums over each wave vector of the box. The
totals of the two agree to 1e-5. Between the peaks, `PowderDiffraction` counts the wave
vectors that fall into each bin, and this number scatters around its mean. The profile
instead multiplies the mean intensity of each shell by the average number of wave vectors
in it, which gives the pattern of a large crystal. The Bragg peaks are Gaussians at their
exact angles, and the part between them is broadened as in `PowderDiffraction`.*

For this cube of 217³ points and four elements, the computation took 6 s on 4 threads and
at most 2.0 GB of memory. The profile took 0.8 s, and each pattern a few milliseconds.

**Which one to use.** `PowderDiffraction` gives the same pattern for a box of any shape,
and needs no amplitudes. The profile is useful when you want many wavelengths, radiations
or lattice constants, or the diffuse part of the pattern apart from the peaks. In this
example the B2 superstructure peaks (100) disappear under the diffuse scattering of the
domains. For X-rays, the sum over their family is only 7e-7 of the sum over (110).

`powder(width=None)` returns a `PowderProfile`:

| Attribute or method | Type | Meaning |
|---|---|---|
| `h` | (bins,) float64 | the middles of the shells in r.l.u., `width` apart from 0 to the half width of the cube; the default width is one step of the grid |
| `diffuse` | (bins,) float64 | the mean intensity per atom of the points in each shell that are not Bragg peaks; NaN in a shell without such points |
| `counts` | (bins,) int64 | the number of these points |
| `families` | (F,) int64 | h² + k² + l² of each family of Bragg peaks, where h, k and l are whole numbers, up to the outer edge of the last shell |
| `multiplicity` | (F,) int64 | the number of Bragg peaks in each family |
| `bragg` | (F,) float64 | the sum of the intensity per atom over the peaks of each family |
| `cells`, `a` | (3,) int64, (3,) float64 | the number of cells and the lattice constants of the box |
| `radiation` | str or None | `"xray"`, `"neutron"`, or `None` when you gave a weight for every element |
| `subtract_mean`, `laue` | bool | whether the mean weight was subtracted and whether the intensity is in Laue units, as for the cube; `False` from `weighted` |
| `partial_diffuse`, `partial_bragg` | dict or None | `diffuse` and `bragg` for the partial intensity of each pair of elements `(s, t)`, `s` not after `t` by atomic number; `None` without amplitudes |
| `weighted(radiation=None, *, weights=None, anomalous=None)` | `PowderProfile` | the profile of the full intensity for another radiation, from the partial profiles, with the weights at the middle of each shell and at each family |
| `pattern(wavelength=1.5406, two_theta=(10, 90), bins=1600, *, lattice_constant=None, lorentz=True, polarization="unpolarized", broadening=None)` | `PowderDiffractionResult` | the powder pattern of the full intensity in the units of `PowderDiffraction`, with its parts `diffuse` and `bragg`, as described [below](#definition) |

The arguments of `pattern` are those of `PowderDiffraction`, except for these two:

- `lattice_constant` sets the angles, |q| = 2π |h| / a, for example to a measured lattice
  constant. Without it, the mean lattice constant of the box is used. The profile and its
  weights do not change.
- `broadening` is the full width at half maximum of a Gaussian in degrees. Each family of
  Bragg peaks becomes such a Gaussian at its exact angle. The part between the peaks is
  spread bin by bin, as in `PowderDiffraction`. Both describe the same instrument.

MDAPY does not normalize the pattern to a peak or subtract a background. `powder` needs
cubic cells, because the shells and families use a single lattice constant.

## Parameters

`DiffuseScattering(a, radiation=None, *, weights=None, center=(0, 0, 0), half_width=0.5, subtract_mean=True, laue=False, symmetrize=None, tolerance=1e-6, anomalous=None, partials=False)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `a` | float64 | | Å | the approximate lattice constant; along each axis MDAPY divides the box into the whole number of cubic cells that is nearest to its length divided by `a` |
| `radiation` | str | `None` | | `"xray"` for the form factors of neutral atoms at \|q\|, `"neutron"` for the coherent scattering lengths of the natural elements, or `None` to weight every element by `weights` |
| `weights` | dict of str to float64 | `None` | | weights that replace those of the radiation for some elements, or the weights of all elements when there is no radiation |
| `center` | (3,) float64 | (0, 0, 0) | r.l.u. | the point at the center of the cube; multiplied by the number of cells along each axis it must give whole numbers |
| `half_width` | float64 | 0.5 | r.l.u. | half the edge of the cube, rounded to whole steps along each axis |
| `subtract_mean` | bool | `True` | | subtract the mean weight from the weight of each atom, as described [below](#definition) |
| `laue` | bool | `False` | | give the intensity in Laue units, that is, divided by the variance of the weights |
| `symmetrize` | str | `None` | | `"cubic"` averages over the 48 rotations and reflections of the cube; the box must then have the same number of cells along each axis. The average includes q and −q, so it removes the difference between them that anomalous terms cause |
| `tolerance` | float64 | 1e-6 | | the relative tolerance of the non-uniform transform, from 1e-14 to 0.1 |
| `anomalous` | dict of str to tuple of float64 | `None` | electrons | the anomalous terms f′ and f″ of some elements, whose form factor becomes f(q) + f′ + i f″; only for X-rays, and only for elements without a weight. Tables such as those of [Henke, Gullikson and Davis (1993)](../reference/references.md#henke1993) list them by energy, where f₁ is Z + f′ |
| `partials` | bool | `False` | | also store the amplitudes of each element, for the partial intensities of pairs and for `PowderProfile.weighted`; not together with `symmetrize` |

`compute(system, *, progress=None, cancel=None)` takes `progress` and `cancel` as [every
analysis](index.md#parameters) does. The system needs an `element` column. The box must be
periodic along x, y and z, with its edges along these axes, which are also the cubic axes
of the crystal.

## Results

`compute` returns a `DiffuseScatteringResult`:

| Attribute or method | Type | Meaning |
|---|---|---|
| `h`, `k`, `l` | (2m + 1,) float64 | the coordinates of the points of the cube along each axis in r.l.u., where m is the number of steps in the half width |
| `intensity` | (len(h), len(k), len(l)) float64 | the intensity per atom at each point, in the squared units of the weights or in Laue units |
| `center` | (3,) float64 | the center in r.l.u. |
| `cells` | (3,) int64 | the number of cubic cells of the box along x, y and z; neighboring points are 1 divided by this number apart |
| `a` | (3,) float64 | the lattice constant along each axis in Å, the length of the box divided by the number of cells |
| `method` | str | `"fft"` when the atoms are on their sites, else `"nufft"`, as described [below](#computation) |
| `radiation` | str or None | `"xray"`, `"neutron"`, or `None` when you gave a weight for every element |
| `amplitudes` | dict of str to 3D complex128, or None | with `partials`, for each element the sum of $e^{i\mathbf q\cdot\mathbf r_j}$ over its atoms at each point, divided by $\sqrt N$; else `None` |
| `subtract_mean`, `laue` | bool | the options with which the intensity was computed |
| `at(h, k, l)` | float64 | the intensity at a point of the cube |
| `section(axis, value)` | 2D float64 | the intensity in the plane of the cube normal to `"h"`, `"k"` or `"l"` at the given value, over the other two axes in order |
| `radial(width=None)` | two (bins,) float64 | the middles of spherical shells around the center, `width` apart from 0 to the half width (default one step), and the mean intensity in each; NaN in an empty shell |
| `directional(directions, within=15.0, width=None)` | two (bins,) float64 | the same, but only over the points within `within` degrees of one of the directions or its opposite |
| `partial(s, t)` | 3D float64 | the partial intensity of the elements `s` and `t`, Re(A<sub>s</sub> A<sub>t</sub>\*) of their amplitudes, as described [below](#definition) |
| `powder(width=None)` | `PowderProfile` | the powder average of a cube around the origin, as described [above](#powder-patterns) |

## Errors

The constructor raises `InvalidParameter`

- when `a` or `half_width` is not a positive finite number, or `tolerance` is not from
  1e-14 to 0.1;
- when `radiation` or `symmetrize` is unknown;
- when `center` is not three finite numbers, or a weight is not a finite number;
- when anomalous terms are not two finite numbers, or are given without X-rays or for an
  element that also has a weight;
- when `partials` is used together with `symmetrize`.

`compute` raises `MissingProperty` when the system has no `element` column. It raises
`InvalidParameter`

- when the system has no atoms, or an element has no weight;
- when the box is not periodic along x, y and z, when its edges are not along these axes,
  or when it is too short for one cubic cell;
- when `center` is not on the grid of the box;
- when `symmetrize="cubic"` is used and the numbers of cells along the axes differ;
- when `laue` is used and the weights of all atoms are the same;
- when the cube reaches beyond 75.40 1/Å for X-rays, where their form factors end.

The methods of the result raise `InvalidParameter`

- when a point or a plane is not on the grid of the cube;
- when a shell is wider than the half width of the cube;
- when a direction is zero, or `within` is not above 0 and at most 90 degrees;
- when `partial` is called without amplitudes, or for an element that is not in the
  system;
- when `powder` is called for a cube that is not around the origin, or for cells whose
  lattice constants differ by more than 1e-3 of their mean. For such a box use
  `PowderDiffraction`.

`PowderProfile.weighted` raises it when there are no partial profiles, and when the
weights are not allowed for `DiffuseScattering` either. `PowderProfile.pattern` raises it

- when the mean weight was subtracted or the intensity is in Laue units; compute the cube
  with `subtract_mean=False, laue=False`;
- when the wavelength, the number of bins, the lattice constant or the broadening is not
  positive;
- when the range of 2θ is not increasing or not within 0 to 180 degrees, or reaches beyond
  the shells of the profile;
- when the polarization is unknown.

## Definition

**The wave vectors.** A box with the lengths $L_x, L_y, L_z$ contains
$n_e = \mathrm{round}(L_e / a)$ cubic cells along each axis $e$, with the lattice
constants $a_e = L_e / n_e$. Its wave vectors are

$$
\mathbf q = 2\pi \left( \frac{h}{a_x}, \frac{k}{a_y}, \frac{l}{a_z} \right),
\qquad h n_x,\; k n_y,\; l n_z \text{ whole numbers},
$$

where (h, k, l) are in reciprocal lattice units. Neighboring points along an axis are 1
divided by the number of cells apart.

**The intensity.** Let $w_j(q)$ be the weight of atom $j$ at $q = |\mathbf q|$. It is a
form factor $f(q)$ of [Waasmaier and Kirfel
(1995)](../reference/references.md#waasmaier1995), a scattering length $b$ of [Rauch and
Waschkowski (2003)](../reference/references.md#rauch2003), or a weight that you gave. With
the fraction $x_a$ of element $a$, the mean weight is
$\langle w \rangle = \sum_a x_a w_a$. With `subtract_mean`, the intensity per atom of $N$
atoms at $\mathbf r_j$ is

$$
I(\mathbf q) = \frac{1}{N} \Big| \sum_{j=1}^{N} \big[ w_j(q) - \langle w \rangle(q) \big]\,
e^{i \mathbf q \cdot \mathbf r_j} \Big|^2
$$

Without `subtract_mean`, the sum contains $w_j$ alone.

Real weights give the same intensity at $\mathbf q$ and $-\mathbf q$. With anomalous terms
the weight is $w = f(q) + f' + i f''$, and a crystal without a center of symmetry scatters
differently at the two. The sign of the exponent is the one used in crystallography.

**Laue units.** With `laue`, the intensity is divided by
$\sigma^2(q) = \sum_a x_a \big|w_a(q) - \langle w \rangle(q)\big|^2$. Atoms placed at
random on the sites of a lattice then scatter 1 on average. For atoms on a grid of spacing
$a_e / 2$, with at most one atom on each point, and for weights that do not depend on q,
there is an exact rule. With `subtract_mean`, the mean of $I / \sigma^2$ over a period of
the grid, in which h, k and l each cover a range of 2, is exactly 1, whatever the order of
the atoms.

**What the mean contains.** Without `subtract_mean`, the sum over the atoms splits into
the scattering of the average atom and that of the differences,
$\langle w \rangle S_0 + S_1$, with $S_0 = \sum_j e^{-i\mathbf q\cdot\mathbf r_j}$ and
$S_1 = \sum_j (w_j - \langle w \rangle) e^{-i\mathbf q\cdot\mathbf r_j}$. The intensity
then has three terms:

$$
N I = \langle w \rangle^2 |S_0|^2 + |S_1|^2
+ 2 \langle w \rangle\, \mathrm{Re}\big(S_0^* S_1\big).
$$

- The first term contains the Bragg peaks of the average lattice, weakened by the
  displacements of the atoms. Around them it contains the Huang and thermal diffuse
  scattering that these displacements cause.
- The second term is the chemical order: the scattering of the differences between the
  atoms at their positions.
- The third term is the size effect, which arises when the displacements depend on the
  kinds of atoms. It makes the diffuse peaks asymmetric ([Warren, Averbach and Roberts
  1951](../reference/references.md#warren1951)).

`subtract_mean=True` keeps only the second term. `subtract_mean=False` keeps all three, as
an experiment measures them. When the atoms fill the sites of a lattice, $S_0$ is zero at
every wave vector of the box except the Bragg peaks, and the two choices agree everywhere
else.

**Cubic symmetry.** With `symmetrize="cubic"`, the intensity at each point is the mean
over its images under the 48 rotations and reflections of the cube, which are the
permutations of (h, k, l) with any signs:

$$
I_\text{sym}(\mathbf q) = \frac{1}{48} \sum_{g} I(g\,\mathbf q).
$$

MDAPY computes a cube around each image of the center, but only one for each pair of
opposite images, because the sums of each element at $\mathbf q$ also give those at
$-\mathbf q$. For H = (1 0 0) these are three cubes.

**Partial intensities.** With `partials`, the amplitude of each element is
$A_s(\mathbf q) = \sum_{j \in s} e^{i\mathbf q\cdot\mathbf r_j} / \sqrt N$, and the
partial intensities are $P_{st} = \mathrm{Re}(A_s A_t^*)$. When the mean is not
subtracted, the intensity for the weights $w_s$ is

$$
\frac{I(\mathbf q) + I(-\mathbf q)}{2} = \sum_{s,t} \mathrm{Re}(w_s w_t^*)\, P_{st}(\mathbf q),
$$

For real weights this is $I(\mathbf q)$ itself. Complex weights add
$-\sum_{s,t} \mathrm{Im}(w_s w_t^*)\, \mathrm{Im}(A_s A_t^*)$ to $I(\mathbf q)$. This term
changes its sign from $\mathbf q$ to $-\mathbf q$, so it cancels in a powder, whose shells
and families contain both.

**The powder profile.** `powder` sorts the points of a cube around the origin into two
groups. Points where h, k and l are not all whole numbers go into the shells
$i w \le |\mathbf h| < (i + 1) w$. The others are the Bragg peaks. They go into families
with the same $m = h^2 + k^2 + l^2 > 0$, with $\sqrt m$ up to the outer edge of the last
shell. No h, k or l of these families reaches beyond the cube.

`weighted` sums the partial profiles as in the formula above. It takes the weights at
$q = 2\pi |\mathbf h| / a$, where $a$ is the mean lattice constant, and $|\mathbf h|$ is
the middle of each shell or $\sqrt m$ of each family.

**The powder pattern.** `pattern` computes each bin of 2θ, with the width $\Delta$ and the
middle $2\theta$, at $|\mathbf h| = 2a \sin\theta / \lambda$. Let $\bar I$ be the mean
intensity of the shells there, interpolated linearly in 2θ between their middles. It is
multiplied by the average number of points of the box in the bin:

$$
I_\text{bin} = \bar I(|\mathbf h|)\, n_x n_y n_z\, 4\pi |\mathbf h|^2 \frac{d|\mathbf h|}{d(2\theta)}\, \Delta\, L(\theta) P(\theta),
$$

Here $n_x n_y n_z$ is the number of points per r.l.u.³. $L = 1/(\sin^2\theta\cos\theta)$
and $P = 1 + \cos^2 2\theta$ are the factors that `PowderDiffraction` uses. This part is
convolved with the Gaussian of the broadening, as in `PowderDiffraction`. Each family adds
its sum $I_m$ times $L P$ at its angle, either in the bin of that angle or as a Gaussian
of the area $I_m L P$.

The sum over the bins is that of `PowderDiffraction`, except that `PowderDiffraction`
counts the actual points in each shell. In a large box this difference averages out.

**Shells around the center.** The shells of `radial` contain the points with
$i w \le |\mathbf q - \mathbf q_c| < (i + 1) w$ in r.l.u., where $\mathbf q_c$ is the
center. The index $i$ runs from 0 as long as $(i + 1) w$ is within the half width of the
cube. `directional` keeps only the points whose angle to $\pm\mathbf d$, for one of the
directions, is smaller than `within`.

## Computation

MDAPY chooses between two methods.

**Atoms on their sites.** When all atoms are within $10^{-9}$ steps of the grid of spacing
$a_e / 2$, as on the sites of a bcc, fcc or simple cubic crystal, the sums are the
discrete Fourier transform of the weights on this grid of $2n_x \times 2n_y \times 2n_z$
points. `numpy.fft` computes it, exact up to rounding, at any wave vector of the box.

**Displaced atoms.** Otherwise MDAPY uses a type-1 non-uniform fast Fourier transform, as
finufft does ([Barnett, Magland and af Klinteberg
2019](../reference/references.md#barnett2019)). With the fractional coordinates
$\mathbf s_j$ of the atoms, it computes the sums at the offsets $\mathbf m$ from the
center $\mathbf k_0 = (h n_x, k n_y, l n_z)$ of the cube,
$F(\mathbf m) = \sum_j c_j e^{-2\pi i \mathbf k_0\cdot\mathbf s_j}\, e^{-2\pi i \mathbf m\cdot\mathbf s_j}$.

Each strength, times its phase, is first spread onto a periodic grid that has at least
twice as many points as the cube along each axis. The kernel is

$$
\phi(z) = e^{\beta \left(\sqrt{1 - z^2} - 1\right)}, \qquad |z| \le 1,
$$

It covers $w = \max\big(2, \lceil \log_{10}(10 / \text{tolerance}) \rceil\big)$ points
along each axis. Here $z$ is the distance divided by half of this width, and
$\beta = 2.30\, w$ (2.20, 2.26 and 2.38 for w = 2, 3 and 4). Then `numpy.fft` transforms
the grid, and each mode is divided by the transform of the kernel along each axis, which
Gauss–Legendre quadrature gives. The amplitudes are then within about `tolerance` of the
sums, relative to the largest one.

A cube of more than 191 points along an axis is computed in tiles of at most 191 points
along each axis. Each tile has its own transform around its middle, so the grid of a tile
takes at most 0.9 GB.

Both methods sum $e^{-i\mathbf q\cdot\mathbf r_j}$, while the definition has
$e^{i\mathbf q\cdot\mathbf r_j}$. MDAPY therefore uses the conjugates of the weights. This
gives the conjugates of the sums in the definition, whose squares are the same.

The spreading runs in parallel over slabs of the grid along x, first over every other slab
and then over those between. Within a slab the atoms have a fixed order, so the result is
the same for any number of threads.

**Cost.** X-rays need one transform for each element, because each element has its own
form factor at each $|\mathbf q|$. `partials` needs one for each element too. Weights that
do not depend on q, of neutrons or your own, need one transform for the whole system.
These times are for 9.8 million atoms of four elements on 10 threads, and a cube of half
width 0.5 r.l.u. with 171³ points around H and cubic symmetry:

| Atoms | Weights | Time |
|---|---|---|
| on their sites | not depending on q | 1.4 s |
| displaced | not depending on q | 3.4 s (three transforms) |
| displaced | X-rays | 14 s |

They took at most 3.3 GB of memory.

!!! quote "Please cite"
    [Barnett, Magland and af Klinteberg (2019)](../reference/references.md#barnett2019) for the non-uniform transform, and for the weights [Waasmaier and Kirfel (1995)](../reference/references.md#waasmaier1995) or [Rauch and Waschkowski (2003)](../reference/references.md#rauch2003). With anomalous terms, also the tables that they come from, such as [Henke, Gullikson and Davis (1993)](../reference/references.md#henke1993).

## See also

- [Powder diffraction](powder-diffraction.md) computes the powder pattern of a box of any
  shape.
- [Total scattering](total-scattering.md) averages over the directions of q.
- [Sublattice order](sublattice-order.md) finds the B2 domains of an alloy in real space.
