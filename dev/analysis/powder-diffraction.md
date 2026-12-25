# Powder diffraction

`mdapy.analysis.PowderDiffraction(wavelength=1.5406, two_theta=(10, 90),
bins=1600, *, radiation="xray", debye_waller=None, broadening=None,
weights=None, anomalous=None, lorentz=True, polarization="unpolarized",
method="auto", tolerance=1e-6)` gives the X-ray or neutron powder diffraction
pattern of a periodic system: the scattering of every wave vector of its box,
each atom weighted by its form factor or scattering length, at the angle 2θ
where a powder sends it, λ = 2d sin θ. A crystal gives its reflections; atoms
that move, as in molecular dynamics, weaken them and spread intensity between
them; defects, strains and amorphous regions show in the pattern as they would
in an experiment.

Copper at 300 K against the perfect crystal:

```python
import numpy as np
from mdapy.analysis import PowderDiffraction
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.visualization import plot

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))
with MolecularDynamics(crystal, EAM.zhou(["Cu"]), timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(2000, ensemble="npt", temperature=300, pressure=0.0)
    md.run(1000, ensemble="nvt", temperature=300, save_every=100)
    frames = md.frames[1:]

a = frames[-1].box.matrix[0, 0] / 6  # the lattice constant at 300 K
perfect = build_crystal("fcc", a, elements="Cu", repeat=(6, 6, 6))
# B = 8π²<u²>/3 of the displacements from the sites, the drift taken away
u = []
for frame in frames:
    d = frame["positions"] - perfect["positions"]
    d -= np.round(d / (6 * a)) * 6 * a
    u.append(d - d.mean(axis=0))
b = 8 * np.pi**2 * np.mean(np.sum(np.concatenate(u) ** 2, axis=1)) / 3

pattern = PowderDiffraction(two_theta=(30, 140), bins=2200, broadening=0.2)
hot = np.mean([pattern.compute(frame).intensity for frame in frames], axis=0)
still = pattern.compute(perfect)
damped = PowderDiffraction(two_theta=(30, 140), bins=2200, broadening=0.2,
                           debye_waller=b).compute(perfect)  # fmt: skip
print(f"B = {b:.2f} Å²")  # B = 0.64 Å²

with plot.style():
    fig, ax = plot.figure("double", 60)
    ax.plot(still.two_theta, still.intensity / still.intensity.max(),
            color="0.7", label="perfect crystal")  # fmt: skip
    ax.plot(still.two_theta, hot / still.intensity.max(), label="300 K")
    for hkl in (
        (1, 1, 1),
        (2, 0, 0),
        (2, 2, 0),
        (3, 1, 1),
        (2, 2, 2),
        (4, 0, 0),
        (3, 3, 1),
    ):
        angle = 2 * np.degrees(np.arcsin(1.5406 * np.linalg.norm(hkl) / (2 * a)))
        ax.annotate("".join(map(str, hkl)), (angle, 1.03), ha="center")
    ax.set_xlabel("2θ (degrees)")
    ax.set_ylabel("Intensity")
    ax.legend(loc="center right")
    plot.save(fig, "images/powder-diffraction", formats=("png",))
```

![The powder pattern of copper, perfect and at 300 K](images/powder-diffraction.png)

*Copper with Cu Kα1 X-rays, the perfect crystal and ten frames at 300 K, each
bin spread over 0.2°. The thermal motion weakens the reflections the more the
higher the angle: by 7 % at (111) and 36 % at (331). Their heights fall as the
Debye–Waller factor with B = 0.64 Å², from the mean squared displacement of the
same atoms, says, to within 1 %; the intensity they lose spreads around them as
thermal diffuse scattering.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `wavelength` | float64 | 1.5406 | Å | wavelength of the radiation, by default Cu Kα1 |
| `two_theta` | tuple of float64 | (10, 90) | degrees | range of 2θ, within 0 to 180 |
| `bins` | int32 | 1600 | | number of bins of 2θ |
| `radiation` | str | `"xray"` | | `"xray"`, the form factors of neutral atoms, or `"neutron"`, the coherent scattering lengths |
| `debye_waller` | float64 | `None` | Å² | multiply by $e^{-2B (\sin\theta / \lambda)^2}$, for a crystal without thermal motion; atoms of molecular dynamics carry their own |
| `broadening` | float64 | `None` | degrees | full width at half maximum of a Gaussian each bin is spread over, keeping its intensity |
| `weights` | dict of str to float64 | `None` | electrons or fm | weights that replace those of the radiation for some elements |
| `anomalous` | dict of str to tuple of float64 | `None` | electrons | the anomalous terms f′ and f″ of some elements, which their form factors take as f(q) + f′ + i f″; X-rays only, for elements without a weight |
| `lorentz` | bool | True | | multiply by the Lorentz factor of a powder, $1 / (\sin^2\theta \cos\theta)$ |
| `polarization` | str | `"unpolarized"` | | `"unpolarized"`, multiply X-rays by the polarization factor of an unpolarized beam, $1 + \cos^2 2\theta$; `None`, none, as for synchrotron X-rays polarized normal to the plane of scattering; neutrons take none |
| `method` | str | `"auto"` | | `"direct"`, the sums over the atoms at each wave vector; `"nufft"`, a non-uniform fast Fourier transform within `tolerance`; `"auto"`, a fast Fourier transform for atoms on a grid of the box, `"nufft"` otherwise. [As below](#computation) |
| `tolerance` | float64 | 1e-6 | | relative tolerance of the non-uniform transform, from 1e-14 to 0.1, of the scattering of atoms at random, [as below](#computation) |
| `lorentz_polarization` | bool | | | deprecated since 2.4, use `lorentz` and `polarization`: `True` sets both, `False` neither, with a `DeprecationWarning`, and it refuses `lorentz` or `polarization` other than their defaults; it goes in 3.0 |

`compute(system, *, progress=None, cancel=None)` needs an `element` column and
a box periodic in every direction, of any shape.

## Results

A `PowderDiffractionResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `two_theta` | (bins,) float64 | bin centers in degrees |
| `intensity` | (bins,) float64 | intensity of each bin per atom, in electrons² or fm², with the factors asked for |
| `wavelength` | float64 | wavelength in Å |
| `radiation` | str | `"xray"` or `"neutron"` |
| `diffuse`, `bragg` | (bins,) float64 or None | the parts of `intensity` between and of the Bragg peaks, from [`PowderProfile.pattern`](diffuse-scattering.md#powder-patterns); `None` here |

## Errors

`PowderDiffraction` raises `InvalidParameter` for a wavelength, a number of bins
or a broadening that is not positive, a range of 2θ outside 0 to 180 or not
increasing, an unknown radiation, polarization or method, a negative
`debye_waller`, a `tolerance` outside 1e-14 to 0.1, anomalous terms that are
not two finite numbers, are of neutrons or are of an element with a weight,
`lorentz_polarization` with `lorentz` or `polarization` other than their
defaults, and, for X-rays, a range that reaches beyond the form factors,
$\sin\theta / \lambda > 6$ 1/Å;
`compute` raises `MissingProperty` without an `element` column and
`InvalidParameter` for a box that is not periodic or an element without a
weight.

## Definition

Each wave vector $\mathbf q = h\mathbf b_1 + k\mathbf b_2 + l\mathbf b_3$ of the
box, with integers $h$, $k$, $l$ and $\mathbf b$ its reciprocal vectors, and
$0 < |\mathbf q| \le q_\text{max}$, scatters

$$
I(\mathbf q) = \frac{1}{N} \Big| \sum_j w_j(|\mathbf q|)\, e^{i\mathbf q \cdot
\mathbf r_j} \Big|^2 L(\theta) P(\theta)\, e^{-2B s^2},
\qquad \sin\theta = \frac{|\mathbf q| \lambda}{4\pi}, \quad s = \frac{\sin\theta}{\lambda},
$$

with $w_j$ the form factor of atom $j$ at $|\mathbf q|$
([Waasmaier and Kirfel 1995](../reference/references.md#waasmaier1995)) or
its scattering length
([Rauch and Waschkowski 2003](../reference/references.md#rauch2003)), with
anomalous terms $f(q) + f' + i f''$; $L = 1/(\sin^2\theta\cos\theta)$ with
`lorentz` and $P = 1 + \cos^2 2\theta$ for X-rays with `polarization`. The
intensity of a bin is the sum over the vectors whose 2θ falls in it, each vector
and its opposite, which together scatter

$$
I(\mathbf q) + I(-\mathbf q) = \frac{2}{N} \sum_{s,t} \mathrm{Re}(w_s w_t^*)\,
\mathrm{Re}(\rho_s \rho_t^*)\, L P\, e^{-2Bs^2}, \qquad
\rho_s = \sum_{j \in s} e^{i\mathbf q\cdot\mathbf r_j},
$$

over the pairs of elements: the imaginary parts of complex weights cancel
between them. A reflection $(hkl)$ of a crystal thus counts its multiplicity.
The cube of reciprocal space that [`DiffuseScattering`](diffuse-scattering.md#powder-patterns)
computes around the origin gives the same pattern from its mean on shells,
with the diffuse part apart from the Bragg peaks. LAMMPS's `compute xrd` sums over the same vectors with the form
factors of the International Tables; the two agree to 0.3 %.

## Computation

The wave vectors of any periodic box are $\mathbf q = 2\pi\, \mathbf m B$,
$\mathbf m$ three integers and $B$ the inverse of the matrix of the box, so
that $\mathbf q \cdot \mathbf r_j = 2\pi\, \mathbf m \cdot \mathbf s_j$
with $\mathbf s_j$ the fractional coordinates of atom $j$. `method="direct"`
sums over the atoms at each vector of the half space within $q_\text{max} =
4\pi \sin(\theta_\text{max}) / \lambda$, about $q_\text{max}^3 V /
(12\pi^2)$ vectors for a box of volume $V$, each costing the number of atoms;
MDAPY 2.3 did the same, and the results agree to the last digit. The transforms take the modes
$\mathbf m$ of the box instead, in tiles of at most 191 along each axis that
cover the half space of the vectors, those beyond $q_\text{max}$ left out:

- atoms within $10^{-9}$ steps of a grid of the box through the first atom, as
  the sites of a crystal without displacements, give the discrete Fourier
  transform of that grid, by `numpy.fft`, exact up to rounding;
- otherwise a type-1 non-uniform fast Fourier transform, as that of
  [diffuse scattering](diffuse-scattering.md#computation)
  ([Barnett, Magland and af Klinteberg 2019](../reference/references.md#barnett2019)),
  gives the sums of each tile, its kernel set to `tolerance` over $\sqrt N$:
  the amplitudes are then within about `tolerance` $\sqrt N$ of the sums, so
  that between the Bragg peaks, where the atoms scatter about as they would at
  random, each bin is within twice `tolerance` of the direct sums, and a bin
  of a peak within twice `tolerance` over $\sqrt N$.

X-rays take one transform per element, weights that do not depend on q one
for the whole system. For 65,536 atoms of four elements at displaced
positions, X-rays of 0.413 Å from 5 to 40.2° (|h| up to 5.4 r.l.u. of a =
3.24 Å) on 8 threads, `"direct"` takes 242 s and 2.0 GB, `"auto"`, here the
non-uniform transform, 14 s and 1.4 GB, the bins between the Bragg peaks
within 3e-9 of their level from the direct sums.

!!! quote "Please cite"
    [Waasmaier and Kirfel (1995)](../reference/references.md#waasmaier1995) for
    X-rays, [Rauch and Waschkowski (2003)](../reference/references.md#rauch2003)
    for neutrons, the tables of the anomalous terms used, as
    [Henke, Gullikson and Davis (1993)](../reference/references.md#henke1993),
    and [Barnett, Magland and af Klinteberg (2019)](../reference/references.md#barnett2019)
    for the non-uniform transform.
