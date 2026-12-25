# Powder diffraction

A powder diffraction experiment measures the intensity that a sample of many small
crystals scatters at each angle 2θ. This analysis computes the X-ray or neutron pattern of
a periodic system, so that you can compare a simulation with such an experiment. A perfect
crystal has sharp reflections. The motion of the atoms weakens them and spreads intensity
between them, and defects, strains and amorphous regions change the pattern as they would
in an experiment.

In MDAPY it is the class `PowderDiffraction`. It sums the scattering of every wave vector
of the box. Each atom is weighted by its form factor or its scattering length, and each
wave vector counts at the angle at which a powder scatters it, λ = 2d sin θ.

The example compares copper at 300 K with the perfect crystal:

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

*The pattern of copper for Cu Kα1 X-rays, for the perfect crystal and averaged over ten
frames at 300 K. Each bin is spread over 0.2°. The thermal motion weakens the reflections,
the more the higher the angle: by 7 % at (111) and by 36 % at (331). The heights follow
the Debye–Waller factor within 1 %, with B = 0.64 Å² from the mean squared displacement of
the same atoms. The intensity that the reflections lose spreads around them as thermal
diffuse scattering.*

## Parameters

`PowderDiffraction(wavelength=1.5406, two_theta=(10, 90), bins=1600, *, radiation="xray", debye_waller=None, broadening=None, weights=None, anomalous=None, lorentz=True, polarization="unpolarized", method="auto", tolerance=1e-6)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `wavelength` | float64 | 1.5406 | Å | the wavelength of the radiation, by default that of Cu Kα1 |
| `two_theta` | tuple of float64 | (10, 90) | degrees | the range of 2θ, within 0 to 180 |
| `bins` | int32 | 1600 | | the number of bins of 2θ |
| `radiation` | str | `"xray"` | | `"xray"` for the form factors of neutral atoms, `"neutron"` for the coherent scattering lengths |
| `debye_waller` | float64 | `None` | Å² | B in the factor $e^{-2B (\sin\theta / \lambda)^2}$, which multiplies the intensity; for a crystal without thermal motion. Atoms from molecular dynamics already move, so do not use it for them |
| `broadening` | float64 | `None` | degrees | the full width at half maximum of a Gaussian over which each bin is spread, keeping its intensity |
| `weights` | dict of str to float64 | `None` | electrons or fm | weights that replace those of the radiation for some elements |
| `anomalous` | dict of str to tuple of float64 | `None` | electrons | the anomalous terms f′ and f″ of some elements, whose form factor becomes f(q) + f′ + i f″; only for X-rays, and only for elements without a weight |
| `lorentz` | bool | True | | multiply by the Lorentz factor of a powder, $1 / (\sin^2\theta \cos\theta)$ |
| `polarization` | str | `"unpolarized"` | | `"unpolarized"` multiplies X-rays by the polarization factor of an unpolarized beam, $1 + \cos^2 2\theta$; `None` leaves it out, as for synchrotron X-rays polarized normal to the plane of scattering. Neutrons have no such factor |
| `method` | str | `"auto"` | | `"direct"` sums over the atoms at each wave vector; `"nufft"` uses a non-uniform fast Fourier transform within `tolerance`; `"auto"` uses a fast Fourier transform for atoms on a grid of the box, and `"nufft"` otherwise, as described [below](#computation) |
| `tolerance` | float64 | 1e-6 | | the tolerance of the non-uniform transform, from 1e-14 to 0.1, relative to the scattering of atoms at random positions, as described [below](#computation) |
| `lorentz_polarization` | bool | | | deprecated since 2.4 in favor of `lorentz` and `polarization`, and removed in 3.0: `True` turns both on and `False` turns both off, with a `DeprecationWarning`; it cannot be combined with other than the default `lorentz` and `polarization` |

`compute(system, *, progress=None, cancel=None)` takes `progress` and `cancel` as [every
analysis](index.md#parameters) does. The system needs an `element` column. The box may
have any shape, but it must be periodic in every direction.

## Results

`compute` returns a `PowderDiffractionResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `two_theta` | (bins,) float64 | the bin centers in degrees |
| `intensity` | (bins,) float64 | the intensity of each bin per atom, in electrons² or fm², multiplied by the factors that you chose |
| `wavelength` | float64 | the wavelength in Å |
| `radiation` | str | `"xray"` or `"neutron"` |
| `diffuse`, `bragg` | (bins,) float64 or None | the parts of `intensity` between the Bragg peaks and in them; only [`PowderProfile.pattern`](diffuse-scattering.md#powder-patterns) computes them, so they are `None` here |

## Errors

The constructor raises `InvalidParameter`

- when the wavelength, the number of bins or the broadening is not positive;
- when the range of 2θ is not increasing, or not within 0 to 180 degrees;
- when `radiation`, `polarization` or `method` is unknown;
- when `debye_waller` is negative, or `tolerance` is not from 1e-14 to 0.1;
- when anomalous terms are not two finite numbers, or are given for neutrons or for an
  element that also has a weight;
- when `lorentz_polarization` is combined with a `lorentz` or `polarization` other than
  the default;
- when, for X-rays, the range reaches beyond the form factors, that is,
  $\sin\theta / \lambda > 6$ 1/Å.

`compute` raises `MissingProperty` when the system has no `element` column. It raises
`InvalidParameter` when the box is not periodic in every direction, or when an element has
no weight.

## Definition

The wave vectors of the box are $\mathbf q = h\mathbf b_1 + k\mathbf b_2 + l\mathbf b_3$,
where $\mathbf b$ are its reciprocal vectors and $h$, $k$ and $l$ are integers. Each one
with $0 < |\mathbf q| \le q_\text{max}$ scatters

$$
I(\mathbf q) = \frac{1}{N} \Big| \sum_j w_j(|\mathbf q|)\, e^{i\mathbf q \cdot
\mathbf r_j} \Big|^2 L(\theta) P(\theta)\, e^{-2B s^2},
\qquad \sin\theta = \frac{|\mathbf q| \lambda}{4\pi}, \quad s = \frac{\sin\theta}{\lambda},
$$

Here $w_j$ is the weight of atom $j$ at $|\mathbf q|$: its form factor ([Waasmaier and
Kirfel 1995](../reference/references.md#waasmaier1995)) or its scattering length ([Rauch
and Waschkowski 2003](../reference/references.md#rauch2003)). With anomalous terms it is
$f(q) + f' + i f''$. $B$ is `debye_waller`. The factor $L = 1/(\sin^2\theta\cos\theta)$ is
used with `lorentz`, and $P = 1 + \cos^2 2\theta$ for X-rays with `polarization`.
Otherwise they are 1.

The intensity of a bin is the sum over all vectors whose 2θ falls into it. A reflection
$(hkl)$ of a crystal therefore counts with its multiplicity. Each vector and its opposite
together scatter

$$
I(\mathbf q) + I(-\mathbf q) = \frac{2}{N} \sum_{s,t} \mathrm{Re}(w_s w_t^*)\,
\mathrm{Re}(\rho_s \rho_t^*)\, L P\, e^{-2Bs^2}, \qquad
\rho_s = \sum_{j \in s} e^{i\mathbf q\cdot\mathbf r_j},
$$

where the sum is over the pairs of elements. The imaginary parts of complex weights cancel
between the two vectors.

**Other ways to the same pattern.** You can also compute the pattern from a cube of
reciprocal space around the origin with
[`DiffuseScattering`](diffuse-scattering.md#powder-patterns). It uses the mean intensity
on shells, and it gives the diffuse part apart from the Bragg peaks. `compute xrd` of
LAMMPS sums over the same vectors as MDAPY, but with the form factors of the International
Tables. The two agree to 0.3 %.

## Computation

The wave vectors of a periodic box of any shape are $\mathbf q = 2\pi\, \mathbf m B$,
where $\mathbf m$ are three integers and $B$ is the inverse of the matrix of the box. With
the fractional coordinates $\mathbf s_j$ of atom $j$,
$\mathbf q \cdot \mathbf r_j = 2\pi\, \mathbf m \cdot \mathbf s_j$.

**The direct sum.** `method="direct"` sums over the atoms at each vector of half the space
within $q_\text{max} = 4\pi \sin(\theta_\text{max}) / \lambda$. A box of volume $V$ has
about $q_\text{max}^3 V / (12\pi^2)$ such vectors, and the time for each is proportional
to the number of atoms. MDAPY 2.3 used this method, and the results agree to the last
digit.

**The transforms.** The other methods compute the sums for many integers $\mathbf m$ at
once, in tiles of at most 191 along each axis that cover half the space. Vectors beyond
$q_\text{max}$ are left out. There are two transforms:

- **Atoms on a grid.** The atoms are within $10^{-9}$ steps of a grid of the box through
  the first atom, like the sites of a crystal without displacements. The sums are then the
  discrete Fourier transform of this grid. `numpy.fft` computes it, exact up to rounding.
- **Any other positions.** MDAPY uses a type-1 non-uniform fast Fourier transform, as for
  [diffuse scattering](diffuse-scattering.md#computation) ([Barnett, Magland and af
  Klinteberg 2019](../reference/references.md#barnett2019)), with its kernel set to
  `tolerance` divided by $\sqrt N$.

**Accuracy.** The amplitudes of the non-uniform transform are within about `tolerance`
$\sqrt N$ of the sums. Between the Bragg peaks the atoms scatter about as strongly as
atoms at random positions, so each bin there is within twice `tolerance` of the direct
sums. A bin that contains a peak is within twice `tolerance` divided by $\sqrt N$.

**Cost.** X-rays need one transform for each element. Weights that do not depend on q need
one for the whole system. These times are for 65,536 atoms of four elements at displaced
positions on 8 threads, with X-rays of 0.413 Å from 5 to 40.2°, that is, |h| up to 5.4
r.l.u. of a = 3.24 Å:

| `method` | Time | Memory |
|---|---|---|
| `"direct"` | 242 s | 2.0 GB |
| `"auto"`, here the non-uniform transform | 14 s | 1.4 GB |

The bins between the Bragg peaks differed from the direct sums by at most 3e-9 of their
level.

!!! quote "Please cite"
    [Waasmaier and Kirfel (1995)](../reference/references.md#waasmaier1995) for X-rays, [Rauch and Waschkowski (2003)](../reference/references.md#rauch2003) for neutrons, and [Barnett, Magland and af Klinteberg (2019)](../reference/references.md#barnett2019) for the non-uniform transform. With anomalous terms, also the tables that they come from, such as [Henke, Gullikson and Davis (1993)](../reference/references.md#henke1993).

## See also

- [Diffuse scattering](diffuse-scattering.md) shows the intensity between the Bragg peaks
  in reciprocal space.
- [Total scattering](total-scattering.md) computes S(q) and the pair distribution function
  of a glass, a liquid or a disordered crystal.
- [Electron diffraction](electron-diffraction.md) computes the pattern of an electron
  microscope.
